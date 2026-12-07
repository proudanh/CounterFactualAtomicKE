from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn

from src.common.schemas import FactRecord


class BaseEditor(ABC):
    """Abstract interface for knowledge editors returning compact MLP weight deltas."""

    method_name: str = "base"

    def __init__(self, edit_layers: list[int]) -> None:
        if not edit_layers:
            raise ValueError("edit_layers must be non-empty")
        self.edit_layers: list[int] = sorted(set(int(l) for l in edit_layers))

    @abstractmethod
    def edit(
        self,
        model: nn.Module,
        tokenizer: Any,
        records: list[FactRecord],
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Compute compact parameter deltas {param_name: ΔW} without mutating model."""

    @staticmethod
    def down_proj_name(layer_idx: int) -> str:
        return f"model.layers.{layer_idx}.mlp.down_proj.weight"

    @staticmethod
    def get_num_layers(model: nn.Module) -> int:
        inner = getattr(model, "model", None)
        if inner is not None and hasattr(inner, "layers"):
            return len(inner.layers)
        raise AttributeError("Model does not expose model.layers")

    @staticmethod
    def get_down_proj_module(model: nn.Module, layer_idx: int) -> nn.Linear:
        inner = getattr(model, "model", None)
        if inner is None or not hasattr(inner, "layers"):
            raise AttributeError("Model does not expose model.layers")
        return inner.layers[layer_idx].mlp.down_proj

    @staticmethod
    def get_model_device(model: nn.Module) -> torch.device:
        return next(model.parameters()).device

    @staticmethod
    def find_anchor_pos(
        tokenizer: Any,
        prompt_ids: list[int],
        subject: str,
        max_edit_layer: int,
        num_layers: int,
    ) -> int:
        """Select token position for MLP value optimization.

        Uses the last subject token when later attention layers exist to route
        the update to the prompt end; falls back to the final prompt token when
        editing the terminal decoder layer.
        """
        last_prompt_pos = max(0, len(prompt_ids) - 1)
        if max_edit_layer >= num_layers - 1 or not subject.strip():
            return last_prompt_pos

        subj_ids = tokenizer.encode(subject, add_special_tokens=False)
        if not subj_ids or len(subj_ids) > len(prompt_ids):
            return last_prompt_pos

        for start in range(len(prompt_ids) - len(subj_ids), -1, -1):
            if prompt_ids[start : start + len(subj_ids)] == subj_ids:
                return start + len(subj_ids) - 1
        return last_prompt_pos

    @classmethod
    def capture_down_proj_keys(
        cls,
        model: nn.Module,
        input_ids: torch.Tensor,
        layer_idx: int,
        positions: list[int] | None = None,
    ) -> torch.Tensor:
        """Run forward pass and capture input activations to mlp.down_proj.

        Returns tensor of shape (intermediate_size, num_selected_positions).
        """
        down_proj = cls.get_down_proj_module(model, layer_idx)
        captured: list[torch.Tensor] = []

        def pre_hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
            act = inp[0].detach()  # (B, T, d_in)
            if positions is None:
                captured.append(act.reshape(-1, act.shape[-1]).T)
            else:
                sel = act[0, positions, :]  # (len(positions), d_in)
                captured.append(sel.T)

        handle = down_proj.register_forward_pre_hook(pre_hook)
        try:
            with torch.no_grad():
                model(input_ids=input_ids, use_cache=False)
        finally:
            handle.remove()

        if not captured:
            raise RuntimeError(f"Failed to capture keys for layer {layer_idx}")
        return torch.cat(captured, dim=1)

    @classmethod
    def optimize_value_residual(
        cls,
        model: nn.Module,
        prompt_ids: list[int],
        target_ids: list[int],
        layer_idx: int,
        anchor_pos: int,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        num_steps: int = 20,
        lr: float = 0.2,
        l2_reg: float = 1e-3,
    ) -> torch.Tensor:
        """Optimize residual δ added to down_proj output at (layer_idx, anchor_pos)."""
        if not target_ids:
            raise ValueError("target_ids must be non-empty")

        device = cls.get_model_device(model)
        down_proj = cls.get_down_proj_module(model, layer_idx)
        hidden_size = down_proj.out_features

        full_ids = torch.tensor([prompt_ids + target_ids], dtype=torch.long, device=device)
        target_tensor = torch.tensor([target_ids], dtype=torch.long, device=device)
        pred_start = len(prompt_ids) - 1
        pred_end = pred_start + len(target_ids)

        delta = torch.zeros(hidden_size, dtype=torch.float32, device=device, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=lr)

        saved_req_grad = [p.requires_grad for p in model.parameters()]
        for p in model.parameters():
            p.requires_grad_(False)

        def hook_fn(_mod: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
            patched = out.clone()
            patched[:, anchor_pos, :] = patched[:, anchor_pos, :] + delta.to(out.dtype)
            return patched

        handle = down_proj.register_forward_hook(hook_fn)
        try:
            for _ in range(num_steps):
                optimizer.zero_grad()
                logits = model(input_ids=full_ids, use_cache=False).logits
                target_logits = logits[:, pred_start:pred_end, :]
                loss = loss_fn(target_logits.float(), target_tensor) + l2_reg * delta.pow(2).sum()
                loss.backward()
                optimizer.step()
        finally:
            handle.remove()
            for p, req in zip(model.parameters(), saved_req_grad):
                p.requires_grad_(req)

        return delta.detach()
