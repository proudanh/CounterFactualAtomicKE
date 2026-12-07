from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.schemas import FactRecord
from src.editors.base import BaseEditor


def compute_null_space_projector(
    keys_or_cov: torch.Tensor,
    null_threshold: float = 1e-5,
    svd_rank: int | None = None,
    is_covariance: bool = False,
) -> torch.Tensor:
    """Compute orthogonal null-space projector P = I - U_0 U_0^T from K_0 K_0^T.

    Args:
        keys_or_cov: Either key matrix K_0 of shape (d_in, N_0) or covariance
            matrix K_0 K_0^T of shape (d_in, d_in) when is_covariance=True.
        null_threshold: Eigenvalue cutoff below which directions are treated as null.
        svd_rank: Optional fixed rank for U_0 (overrides threshold when set).
        is_covariance: Whether keys_or_cov is already K_0 K_0^T.

    Returns:
        Symmetric idempotent projector P of shape (d_in, d_in) in float32.
    """
    mat = keys_or_cov.detach().float()
    if is_covariance:
        cov = 0.5 * (mat + mat.T)
    else:
        cov = mat @ mat.T
        cov = 0.5 * (cov + cov.T)

    d_in = cov.shape[0]
    eigvals, eigvecs = torch.linalg.eigh(cov)

    if svd_rank is not None:
        k = max(0, min(int(svd_rank), d_in))
        u_0 = eigvecs[:, d_in - k :] if k > 0 else eigvecs[:, :0]
    else:
        max_eig = float(eigvals.max().item()) if eigvals.numel() > 0 else 0.0
        cutoff = max(float(null_threshold), max_eig * 1e-6)
        keep = eigvals > cutoff
        u_0 = eigvecs[:, keep]

    identity = torch.eye(d_in, device=cov.device, dtype=torch.float32)
    if u_0.shape[1] == 0:
        return identity
    projector = identity - u_0 @ u_0.T
    return 0.5 * (projector + projector.T)


def solve_null_space_update(
    k_mat: torch.Tensor,
    residual: torch.Tensor,
    projector: torch.Tensor | None = None,
    reg_lambda: float = 1e-2,
) -> torch.Tensor:
    """Solve ΔW minimizing ||ΔW K_1 - R||_F^2 + λ||ΔW||_F^2 in row space of P.

    Uses the Woodbury identity on the (m x m) system when m is small:
        ΔW = R (K_proj^T K_proj + λ I_m)^{-1} K_proj^T,  where K_proj = P K_1.
    Because rows of ΔW lie in the row space of P, ΔW K_0 ≈ 0 holds exactly.
    """
    k_f = k_mat.detach().float()
    r_f = residual.detach().float()
    k_proj = projector.float() @ k_f if projector is not None else k_f

    m = k_proj.shape[1]
    gram = k_proj.T @ k_proj + reg_lambda * torch.eye(
        m, device=k_proj.device, dtype=torch.float32
    )
    # Solve gram @ X = k_proj.T -> X = (K_proj^T K_proj + λ I)^{-1} K_proj^T
    right = torch.linalg.solve(gram, k_proj.T)
    return r_f @ right


class AlphaEditEditor(BaseEditor):
    """Null-space constrained knowledge editor (Fang et al., AlphaEdit)."""

    method_name: str = "alphaedit"

    def __init__(
        self,
        edit_layers: list[int],
        num_steps: int = 25,
        lr: float = 0.2,
        reg_lambda: float = 1e-2,
        l2_reg: float = 1e-3,
        null_threshold: float = 1e-5,
        svd_rank: int | None = None,
    ) -> None:
        super().__init__(edit_layers=edit_layers)
        self.num_steps = num_steps
        self.lr = lr
        self.reg_lambda = reg_lambda
        self.l2_reg = l2_reg
        self.null_threshold = null_threshold
        self.svd_rank = svd_rank

    def _compute_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.view(-1))

    @classmethod
    def collect_preserved_keys(
        cls,
        model: nn.Module,
        tokenizer: Any,
        preserved_prompts: list[str],
        layer_idx: int,
    ) -> torch.Tensor:
        """Collect preserved key vectors K_0 (d_in, N_0) from down_proj inputs."""
        if not preserved_prompts:
            down_proj = cls.get_down_proj_module(model, layer_idx)
            return torch.zeros(
                down_proj.in_features, 0, device=cls.get_model_device(model), dtype=torch.float32
            )

        device = cls.get_model_device(model)
        keys: list[torch.Tensor] = []
        for prompt in preserved_prompts:
            ids = tokenizer.encode(prompt, add_special_tokens=True)
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            keys.append(cls.capture_down_proj_keys(model, input_ids, layer_idx=layer_idx))
        return torch.cat(keys, dim=1)

    @classmethod
    def _capture_layer_output_at_pos(
        cls,
        model: nn.Module,
        input_ids: torch.Tensor,
        layer_idx: int,
        anchor_pos: int,
    ) -> torch.Tensor:
        layer_mod = model.model.layers[layer_idx]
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

    def _apply_layer_updates(
        self,
        model: nn.Module,
        prompt_ids_list: list[list[int]],
        anchor_positions: list[int],
        target_h_goals: list[torch.Tensor],
        projectors: dict[int, torch.Tensor] | None = None,
        restore_original: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Sequentially compute and apply layer updates, returning deltas."""
        device = self.get_model_device(model)
        target_layer = self.edit_layers[-1]
        orig_weights = {
            layer_idx: self.get_down_proj_module(model, layer_idx).weight.detach().clone()
            for layer_idx in self.edit_layers
        }

        restored = False
        try:
            for idx, layer_idx in enumerate(self.edit_layers):
                rem_layers = len(self.edit_layers) - idx
                k_cols: list[torch.Tensor] = []
                r_cols: list[torch.Tensor] = []

                for p_ids, a_pos, h_goal in zip(prompt_ids_list, anchor_positions, target_h_goals):
                    input_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)
                    k_vec = self.capture_down_proj_keys(
                        model, input_tensor, layer_idx=layer_idx, positions=[a_pos]
                    ).squeeze(1)
                    h_curr = self._capture_layer_output_at_pos(
                        model, input_tensor, layer_idx=target_layer, anchor_pos=a_pos
                    )
                    k_cols.append(k_vec)
                    r_cols.append((h_goal - h_curr) / float(rem_layers))

                k_mat = torch.stack(k_cols, dim=1)
                r_mat = torch.stack(r_cols, dim=1)
                proj = projectors.get(layer_idx) if projectors is not None else None
                dw = solve_null_space_update(
                    k_mat=k_mat,
                    residual=r_mat,
                    projector=proj,
                    reg_lambda=self.reg_lambda,
                )
                down_proj = self.get_down_proj_module(model, layer_idx)
                with torch.no_grad():
                    down_proj.weight.data.add_(dw.to(device=down_proj.weight.device, dtype=down_proj.weight.dtype))

            deltas = {
                self.down_proj_name(layer_idx): (
                    self.get_down_proj_module(model, layer_idx).weight.detach() - orig_weights[layer_idx]
                )
                .cpu()
                .contiguous()
                for layer_idx in self.edit_layers
            }
            if restore_original:
                with torch.no_grad():
                    for layer_idx, orig_w in orig_weights.items():
                        self.get_down_proj_module(model, layer_idx).weight.data.copy_(orig_w)
                restored = True
            return deltas
        except Exception:
            if not restored:
                with torch.no_grad():
                    for layer_idx, orig_w in orig_weights.items():
                        self.get_down_proj_module(model, layer_idx).weight.data.copy_(orig_w)
            raise

    def edit(
        self,
        model: nn.Module,
        tokenizer: Any,
        records: list[FactRecord],
        preserved_prompts: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        if not records:
            raise ValueError("records must be non-empty")

        num_layers = self.get_num_layers(model)
        device = self.get_model_device(model)
        target_layer = self.edit_layers[-1]

        projectors: dict[int, torch.Tensor] | None = None
        if preserved_prompts:
            projectors = {}
            for layer_idx in self.edit_layers:
                k_0 = self.collect_preserved_keys(model, tokenizer, preserved_prompts, layer_idx)
                projectors[layer_idx] = compute_null_space_projector(
                    k_0, null_threshold=self.null_threshold, svd_rank=self.svd_rank
                )

        prompt_ids_list: list[list[int]] = []
        anchor_positions: list[int] = []
        target_h_goals: list[torch.Tensor] = []

        for rec in records:
            p_ids = tokenizer.encode(rec.prompt, add_special_tokens=True)
            t_ids = tokenizer.encode(rec.o_new, add_special_tokens=False)
            if not t_ids:
                raise ValueError(f"Record {rec.fact_id} produced empty target tokens for o_new")
            a_pos = self.find_anchor_pos(
                tokenizer, p_ids, rec.subject, max_edit_layer=target_layer, num_layers=num_layers
            )
            delta_v = self.optimize_value_residual(
                model=model,
                prompt_ids=p_ids,
                target_ids=t_ids,
                layer_idx=target_layer,
                anchor_pos=a_pos,
                loss_fn=self._compute_loss,
                num_steps=self.num_steps,
                lr=self.lr,
                l2_reg=self.l2_reg,
            )
            h_init = self._capture_layer_output_at_pos(
                model, torch.tensor([p_ids], dtype=torch.long, device=device), target_layer, a_pos
            )
            prompt_ids_list.append(p_ids)
            anchor_positions.append(a_pos)
            target_h_goals.append(h_init + delta_v.float())

        return self._apply_layer_updates(
            model=model,
            prompt_ids_list=prompt_ids_list,
            anchor_positions=anchor_positions,
            target_h_goals=target_h_goals,
            projectors=projectors,
        )
