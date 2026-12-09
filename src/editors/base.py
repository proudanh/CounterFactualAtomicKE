from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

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

    @classmethod
    def get_input_device(cls, model: nn.Module) -> torch.device:
        """Return safe non-meta execution device for input_ids in split cuda:0/cpu models."""
        inner = getattr(model, "model", None)
        embed = getattr(inner, "embed_tokens", None) if inner is not None else None
        if embed is not None:
            hook = getattr(embed, "_hf_hook", None)
            exec_dev = getattr(hook, "execution_device", None) if hook is not None else None
            if exec_dev is not None and str(exec_dev) != "meta":
                return torch.device(exec_dev)
            if hasattr(embed, "weight") and embed.weight.device.type != "meta":
                return embed.weight.device
        for param in model.parameters():
            if param.device.type != "meta":
                return param.device
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def encode_target_tokens(tokenizer: Any, prompt: str, target: str) -> list[int]:
        """Encode target continuation tokens with BPE leading-space handling.

        For Hugging Face tokenizers (exposing ``encode_plus``), prepends a single
        space when ``prompt`` has no trailing whitespace and ``target`` has no
        leading whitespace. Keeps bare encoding for synthetic tokenizers.
        """
        text = target
        if (
            hasattr(tokenizer, "encode_plus")
            and prompt
            and not prompt[-1].isspace()
            and target
            and not target[0].isspace()
        ):
            text = f" {target}"
        return tokenizer.encode(text, add_special_tokens=False)

    @staticmethod
    def find_anchor_pos(
        tokenizer: Any,
        prompt_ids: list[int],
        subject: str,
        max_edit_layer: int,
        num_layers: int,
        fact_token: str = "subject_last",
    ) -> int:
        """Select token position for MLP value optimization.

        Supports upstream ``fact_token`` in {"subject_last", "last"}.
        When editing the terminal decoder layer (no later attention layers),
        falls back to the final prompt token so gradients reach target logits.
        """
        if fact_token not in {"subject_last", "last"}:
            raise ValueError(f"Unsupported fact_token '{fact_token}'")

        last_prompt_pos = max(0, len(prompt_ids) - 1)
        if fact_token == "last" or max_edit_layer >= num_layers - 1 or not subject.strip():
            return last_prompt_pos

        subj_clean = subject.strip()
        candidates = (
            [f" {subj_clean}", subj_clean]
            if hasattr(tokenizer, "encode_plus")
            else [subj_clean]
        )
        for cand in candidates:
            subj_ids = tokenizer.encode(cand, add_special_tokens=False)
            if not subj_ids or len(subj_ids) > len(prompt_ids):
                continue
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
        input_ids = input_ids.to(cls.get_input_device(model))
        captured: list[torch.Tensor] = []

        def pre_hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
            act = inp[0].detach()
            if positions is None:
                captured.append(act.reshape(-1, act.shape[-1]).T)
            else:
                sel = act[0, positions, :]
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
    def _capture_layer_output_at_pos(
        cls,
        model: nn.Module,
        input_ids: torch.Tensor,
        layer_idx: int,
        anchor_pos: int,
    ) -> torch.Tensor:
        layer_mod = model.model.layers[layer_idx]
        input_ids = input_ids.to(cls.get_input_device(model))
        captured: list[torch.Tensor] = []

        def hook(_mod: nn.Module, _inp: tuple[torch.Tensor, ...], out: Any) -> None:
            hs = out[0] if isinstance(out, tuple) else out
            captured.append(hs[0, anchor_pos, :].detach().float())

        handle = layer_mod.register_forward_hook(hook)
        try:
            with torch.no_grad():
                model(input_ids=input_ids, use_cache=False)
        finally:
            handle.remove()
        return captured[0]

    @classmethod
    def optimize_value_residual(
        cls,
        model: nn.Module,
        prompt_ids: list[int],
        target_ids: list[int],
        layer_idx: int,
        anchor_pos: int,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        num_steps: int = 25,
        lr: float = 0.2,
        l2_reg: float | None = None,
        v_weight_decay: float = 1e-3,
        clamp_norm_factor: float | None = None,
        kl_factor: float = 0.0,
        subject: str = "",
        tokenizer: Any = None,
    ) -> torch.Tensor:
        """Optimize residual δ added to down_proj output at (layer_idx, anchor_pos).

        Cross-device safe for split ``cuda:0`` + ``cpu`` models: input IDs reside on
        ``get_input_device(model)``, ``delta`` on ``down_proj.weight.device``, and
        loss terms are aligned on ``logits.device``.
        """
        if not target_ids:
            raise ValueError("target_ids must be non-empty")

        weight_decay = float(l2_reg if l2_reg is not None else v_weight_decay)
        input_device = cls.get_input_device(model)
        num_layers = cls.get_num_layers(model)
        down_proj = cls.get_down_proj_module(model, layer_idx)
        layer_device = down_proj.weight.device
        hidden_size = down_proj.out_features

        full_ids = torch.tensor([prompt_ids + target_ids], dtype=torch.long, device=input_device)
        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=input_device)
        target_tensor = torch.tensor([target_ids], dtype=torch.long)
        pred_start = len(prompt_ids) - 1
        pred_end = pred_start + len(target_ids)

        target_init = cls._capture_layer_output_at_pos(
            model, prompt_tensor, layer_idx=layer_idx, anchor_pos=anchor_pos
        ).to(layer_device)
        init_norm_sq = target_init.pow(2).sum().clamp(min=1e-6)

        essence_tensor: torch.Tensor | None = None
        essence_anchor: int = 0
        ref_kl_log_probs: torch.Tensor | None = None
        if kl_factor > 0.0 and subject.strip() and tokenizer is not None:
            essence_ids = tokenizer.encode(f"{subject} is a", add_special_tokens=True)
            if essence_ids:
                essence_tensor = torch.tensor([essence_ids], dtype=torch.long, device=input_device)
                essence_anchor = cls.find_anchor_pos(
                    tokenizer,
                    essence_ids,
                    subject,
                    max_edit_layer=layer_idx,
                    num_layers=num_layers,
                    fact_token="subject_last",
                )
                with torch.no_grad():
                    ref_logits = model(input_ids=essence_tensor, use_cache=False).logits[:, -1, :]
                    ref_kl_log_probs = F.log_softmax(ref_logits.float(), dim=-1).detach()

        delta = torch.zeros(hidden_size, dtype=torch.float32, device=layer_device, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=lr)

        saved_req_grad = [p.requires_grad for p in model.parameters()]
        for p in model.parameters():
            p.requires_grad_(False)

        layer_mod = model.model.layers[layer_idx]
        active_pos = [anchor_pos]

        def hook_fn(_mod: nn.Module, _inp: tuple[torch.Tensor, ...], out: Any) -> Any:
            if isinstance(out, tuple):
                hs = out[0].clone()
                pos = active_pos[0]
                hs[:, pos, :] = hs[:, pos, :] + delta.to(device=hs.device, dtype=hs.dtype)
                return (hs, *out[1:])
            patched = out.clone()
            pos = active_pos[0]
            patched[:, pos, :] = patched[:, pos, :] + delta.to(device=out.device, dtype=out.dtype)
            return patched

        handle = layer_mod.register_forward_hook(hook_fn)
        try:
            for _ in range(num_steps):
                optimizer.zero_grad()
                active_pos[0] = anchor_pos
                logits = model(input_ids=full_ids, use_cache=False).logits
                target_logits = logits[:, pred_start:pred_end, :]
                loss_device = target_logits.device
                nll_loss = loss_fn(target_logits.float(), target_tensor.to(loss_device))

                wd_loss = (weight_decay * delta.pow(2).sum() / init_norm_sq).to(loss_device)
                loss = nll_loss + wd_loss
                loss.backward()
                del logits, target_logits, nll_loss, wd_loss, loss

                if essence_tensor is not None and ref_kl_log_probs is not None:
                    active_pos[0] = essence_anchor
                    kl_logits = model(input_ids=essence_tensor, use_cache=False).logits[:, -1, :]
                    cur_kl_log_probs = F.log_softmax(kl_logits.float(), dim=-1)
                    kl_loss = kl_factor * F.kl_div(
                        cur_kl_log_probs,
                        ref_kl_log_probs.to(cur_kl_log_probs.device),
                        log_target=True,
                        reduction="batchmean",
                    )
                    kl_loss.backward()
                    del kl_logits, cur_kl_log_probs, kl_loss

                optimizer.step()

                if clamp_norm_factor is not None:
                    with torch.no_grad():
                        max_norm = float(clamp_norm_factor) * target_init.norm()
                        cur_norm = delta.norm()
                        if cur_norm > max_norm and cur_norm > 0:
                            delta.mul_(max_norm / cur_norm)
        finally:
            handle.remove()
            for p, req in zip(model.parameters(), saved_req_grad):
                p.requires_grad_(req)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return delta.detach()
