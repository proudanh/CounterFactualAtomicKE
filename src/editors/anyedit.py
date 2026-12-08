from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from src.common.schemas import FactRecord
from src.editors.alphaedit import (
    AlphaEditEditor,
    FactoredNullProjector,
    compute_null_space_projector,
)


@dataclass(frozen=True)
class ChunkSpec:
    prefix_ids: list[int]
    target_chunk_ids: list[int]
    anchor_pos: int


def chunk_target_tokens(
    prompt_ids: list[int],
    target_ids: list[int],
    chunk_size: int = 8,
    overlap: int = 0,
) -> list[ChunkSpec]:
    """Decompose target sequence into sequential autoregressive anchor chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(f"overlap must satisfy 0 <= overlap < chunk_size ({chunk_size}), got {overlap}")
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")
    if not target_ids:
        raise ValueError("target_ids must be non-empty")

    stride = chunk_size - overlap
    chunks: list[ChunkSpec] = []
    start = 0
    while start < len(target_ids):
        end = min(len(target_ids), start + chunk_size)
        prefix = prompt_ids + target_ids[:start]
        chunk_tokens = target_ids[start:end]
        chunks.append(
            ChunkSpec(
                prefix_ids=prefix,
                target_chunk_ids=chunk_tokens,
                anchor_pos=len(prefix) - 1,
            )
        )
        if end == len(target_ids):
            break
        start += stride
    return chunks


class AnyEditEditor(AlphaEditEditor):
    """Autoregressive chunked editor (AnyEdit / AlphaEdit_ARE)."""

    method_name: str = "anyedit"

    def __init__(
        self,
        edit_layers: list[int],
        chunk_size: int | None = None,
        window_size: int = 40,
        overlap: int = 0,
        num_steps: int = 20,
        lr: float = 0.2,
        reg_lambda: float | None = None,
        l2_reg: float | None = None,
        fact_token: str = "subject_last",
        v_loss_layer: int | None = None,
        v_weight_decay: float = 1e-3,
        clamp_norm_factor: float | None = None,
        kl_factor: float = 0.0625,
        mom2_update_weight: float = 15000.0,
        nullspace_threshold: float = 1e-5,
        L2: float = 1e-2,
    ) -> None:
        super().__init__(
            edit_layers=edit_layers,
            num_steps=num_steps,
            lr=lr,
            reg_lambda=reg_lambda,
            l2_reg=l2_reg,
            fact_token=fact_token,
            v_loss_layer=v_loss_layer,
            v_weight_decay=v_weight_decay,
            clamp_norm_factor=clamp_norm_factor,
            kl_factor=kl_factor,
            mom2_update_weight=mom2_update_weight,
            nullspace_threshold=nullspace_threshold,
            L2=L2,
        )
        self.window_size = int(chunk_size if chunk_size is not None else window_size)
        self.chunk_size = self.window_size
        self.overlap = int(overlap)

    @classmethod
    def from_config(cls, config: dict[str, Any], model_key: str) -> AnyEditEditor:
        """Construct AnyEditEditor from configs/sprint_p1.yaml upstream hparams."""
        hp = config["editors"]["anyedit"][model_key]
        return cls(
            edit_layers=list(hp["layers"]),
            window_size=int(hp["window_size"]),
            overlap=int(hp["overlap"]),
            num_steps=int(hp["v_num_grad_steps"]),
            lr=float(hp["v_lr"]),
            fact_token=str(hp["fact_token"]),
            v_loss_layer=int(hp["v_loss_layer"]),
            v_weight_decay=float(hp["v_weight_decay"]),
            clamp_norm_factor=float(hp["clamp_norm_factor"]),
            kl_factor=float(hp["kl_factor"]),
            mom2_update_weight=float(hp["mom2_update_weight"]),
            nullspace_threshold=float(hp["nullspace_threshold"]),
            L2=float(hp["L2"]),
        )

    def edit(
        self,
        model: nn.Module,
        tokenizer: Any,
        records: list[FactRecord],
        preserved_prompts: list[str] | None = None,
        precomputed_projectors: dict[int, torch.Tensor | FactoredNullProjector] | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        if not records:
            raise ValueError("records must be non-empty")

        num_layers = self.get_num_layers(model)
        input_device = self.get_input_device(model)
        target_layer = self.edit_layers[-1]
        target_layer_device = self.get_down_proj_module(model, target_layer).weight.device

        k0_cache: dict[int, torch.Tensor] = {}
        projectors: dict[int, torch.Tensor | FactoredNullProjector] | None = None
        if precomputed_projectors is not None:
            projectors = {k: v for k, v in precomputed_projectors.items()}
        elif preserved_prompts:
            projectors = {}
            for layer_idx in self.edit_layers:
                k_0 = self.collect_preserved_keys(model, tokenizer, preserved_prompts, layer_idx)
                k0_cache[layer_idx] = k_0
                projectors[layer_idx] = compute_null_space_projector(
                    k_0, null_threshold=self.nullspace_threshold, svd_rank=self.svd_rank
                )

        orig_weights = {
            layer_idx: self.get_down_proj_module(model, layer_idx).weight.detach().cpu().clone()
            for layer_idx in self.edit_layers
        }

        try:
            for rec_idx, rec in enumerate(records):
                p_ids = tokenizer.encode(rec.prompt, add_special_tokens=True)
                t_ids = self.encode_target_tokens(tokenizer, rec.prompt, rec.o_new)
                chunks = chunk_target_tokens(
                    p_ids, t_ids, chunk_size=self.window_size, overlap=self.overlap
                )

                used_anchors: list[tuple[ChunkSpec, int]] = []
                for chunk_idx, chunk in enumerate(chunks):
                    anchor_pos = (
                        self.find_anchor_pos(
                            tokenizer,
                            chunk.prefix_ids,
                            rec.subject,
                            max_edit_layer=target_layer,
                            num_layers=num_layers,
                            fact_token=self.fact_token,
                        )
                        if (chunk_idx == 0 and self.fact_token == "subject_last")
                        else chunk.anchor_pos
                    )
                    used_anchors.append((chunk, anchor_pos))
                    delta_v = self.optimize_value_residual(
                        model=model,
                        prompt_ids=chunk.prefix_ids,
                        target_ids=chunk.target_chunk_ids,
                        layer_idx=target_layer,
                        anchor_pos=anchor_pos,
                        loss_fn=self._compute_loss,
                        num_steps=self.v_num_grad_steps,
                        lr=self.v_lr,
                        v_weight_decay=self.v_weight_decay,
                        clamp_norm_factor=self.clamp_norm_factor,
                        kl_factor=self.kl_factor,
                        subject=rec.subject,
                        tokenizer=tokenizer,
                    )
                    h_init = self._capture_layer_output_at_pos(
                        model,
                        torch.tensor([chunk.prefix_ids], dtype=torch.long, device=input_device),
                        target_layer,
                        anchor_pos,
                    ).to(target_layer_device)
                    self._apply_layer_updates(
                        model=model,
                        prompt_ids_list=[chunk.prefix_ids],
                        anchor_positions=[anchor_pos],
                        target_h_goals=[h_init + delta_v.float().to(target_layer_device)],
                        projectors=projectors,
                        restore_original=False,
                    )

                if rec_idx + 1 < len(records):
                    if projectors is None:
                        projectors = {}
                    for layer_idx in self.edit_layers:
                        rec_keys = [
                            self.capture_down_proj_keys(
                                model,
                                torch.tensor([c.prefix_ids], dtype=torch.long, device=input_device),
                                layer_idx=layer_idx,
                                positions=[used_anchor],
                            ).cpu()
                            for c, used_anchor in used_anchors
                        ]
                        new_k = torch.cat(rec_keys, dim=1)
                        prev_proj = projectors.get(layer_idx)
                        if isinstance(prev_proj, FactoredNullProjector):
                            projectors[layer_idx] = prev_proj.extend(new_k)
                        else:
                            prev_k = k0_cache.get(layer_idx)
                            combined = (
                                new_k
                                if prev_k is None
                                else torch.cat([prev_k.cpu(), new_k], dim=1)
                            )
                            k0_cache[layer_idx] = combined
                            projectors[layer_idx] = compute_null_space_projector(
                                combined,
                                null_threshold=self.nullspace_threshold,
                                svd_rank=self.svd_rank,
                            )

            total_deltas = {
                self.down_proj_name(layer_idx): (
                    self.get_down_proj_module(model, layer_idx).weight.detach().cpu()
                    - orig_weights[layer_idx]
                ).contiguous()
                for layer_idx in self.edit_layers
            }
        finally:
            with torch.no_grad():
                for layer_idx, orig_w in orig_weights.items():
                    mod = self.get_down_proj_module(model, layer_idx)
                    mod.weight.data.copy_(orig_w.to(device=mod.weight.device, dtype=mod.weight.dtype))

        return total_deltas
