from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from src.common.schemas import FactRecord
from src.editors.alphaedit import AlphaEditEditor


@dataclass(frozen=True)
class ChunkSpec:
    prefix_ids: list[int]
    target_chunk_ids: list[int]
    anchor_pos: int


def chunk_target_tokens(
    prompt_ids: list[int],
    target_ids: list[int],
    chunk_size: int = 8,
) -> list[ChunkSpec]:
    """Decompose target sequence into sequential autoregressive anchor chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")
    if not target_ids:
        raise ValueError("target_ids must be non-empty")

    chunks: list[ChunkSpec] = []
    for start in range(0, len(target_ids), chunk_size):
        prefix = prompt_ids + target_ids[:start]
        chunk_tokens = target_ids[start : start + chunk_size]
        chunks.append(
            ChunkSpec(
                prefix_ids=prefix,
                target_chunk_ids=chunk_tokens,
                anchor_pos=len(prefix) - 1,
            )
        )
    return chunks


class AnyEditEditor(AlphaEditEditor):
    """Autoregressive chunked editor decomposing long-form targets across sequential chunks."""

    method_name: str = "anyedit"

    def __init__(
        self,
        edit_layers: list[int],
        chunk_size: int = 8,
        num_steps: int = 20,
        lr: float = 0.2,
        reg_lambda: float = 1e-2,
        l2_reg: float = 1e-3,
    ) -> None:
        super().__init__(
            edit_layers=edit_layers,
            num_steps=num_steps,
            lr=lr,
            reg_lambda=reg_lambda,
            l2_reg=l2_reg,
        )
        self.chunk_size = chunk_size

    def edit(
        self,
        model: nn.Module,
        tokenizer: Any,
        records: list[FactRecord],
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        if not records:
            raise ValueError("records must be non-empty")

        device = self.get_model_device(model)
        target_layer = self.edit_layers[-1]
        orig_weights = {
            layer_idx: self.get_down_proj_module(model, layer_idx).weight.detach().clone()
            for layer_idx in self.edit_layers
        }

        try:
            for rec in records:
                p_ids = tokenizer.encode(rec.prompt, add_special_tokens=True)
                t_ids = tokenizer.encode(rec.o_new, add_special_tokens=False)
                chunks = chunk_target_tokens(p_ids, t_ids, chunk_size=self.chunk_size)

                for chunk in chunks:
                    delta_v = self.optimize_value_residual(
                        model=model,
                        prompt_ids=chunk.prefix_ids,
                        target_ids=chunk.target_chunk_ids,
                        layer_idx=target_layer,
                        anchor_pos=chunk.anchor_pos,
                        loss_fn=self._compute_loss,
                        num_steps=self.num_steps,
                        lr=self.lr,
                        l2_reg=self.l2_reg,
                    )
                    h_init = self._capture_layer_output_at_pos(
                        model,
                        torch.tensor([chunk.prefix_ids], dtype=torch.long, device=device),
                        target_layer,
                        chunk.anchor_pos,
                    )
                    self._apply_layer_updates(
                        model=model,
                        prompt_ids_list=[chunk.prefix_ids],
                        anchor_positions=[chunk.anchor_pos],
                        target_h_goals=[h_init + delta_v.float()],
                        projectors=None,
                        restore_original=False,
                    )

            total_deltas = {
                self.down_proj_name(layer_idx): (
                    self.get_down_proj_module(model, layer_idx).weight.detach()
                    - orig_weights[layer_idx]
                )
                .cpu()
                .contiguous()
                for layer_idx in self.edit_layers
            }
        finally:
            with torch.no_grad():
                for layer_idx, orig_w in orig_weights.items():
                    self.get_down_proj_module(model, layer_idx).weight.data.copy_(orig_w)

        return total_deltas
