from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from src.editors.alphaedit import AlphaEditEditor


def overtone_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    epsilon: float = 0.05,
    lam: float = 0.1,
    filter_top_n: int = 10,
    ignore_index: int = -100,
    reduction: str = "mean",
) -> torch.Tensor:
    """OVERTONE token-level adaptive target smoothing (Liu et al., ICML 2025, arXiv:2502.00602).

    Implements Eqs. 2-3:
      1. Top-n filtered & renormalized model distribution ``pi_flt``.
      2. Candidate mixture ``pi_tar_can = lam * delta_y + (1 - lam) * pi_flt``.
      3. Argmax skip guard: use ``pi_tar_can`` iff ``argmax(pi_tar_can) == y_i``, else ``delta_y``.
      4. Clipped forward KL ``max(D_KL[pi_tar || pi_theta], epsilon)``.

    Collapses identically to standard cross-entropy when ``epsilon=0.0`` and ``lam=1.0``.
    """
    if epsilon < 0.0:
        raise ValueError(f"epsilon must be non-negative, got {epsilon}")
    if not (0.0 <= lam <= 1.0):
        raise ValueError(f"lam must be in [0.0, 1.0], got {lam}")
    if filter_top_n <= 0:
        raise ValueError(f"filter_top_n must be positive, got {filter_top_n}")
    if reduction not in {"mean", "sum", "none"}:
        raise ValueError(f"Unsupported reduction '{reduction}'")

    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_targets = targets.reshape(-1)

    if epsilon == 0.0 and lam == 1.0:
        out = F.cross_entropy(
            flat_logits, flat_targets, ignore_index=ignore_index, reduction=reduction
        )
        return out.reshape(targets.shape) if reduction == "none" else out

    valid_mask = flat_targets != ignore_index
    vocab_size = flat_logits.shape[-1]
    safe_targets = torch.where(valid_mask, flat_targets, torch.zeros_like(flat_targets))

    log_probs = F.log_softmax(flat_logits, dim=-1)
    probs_det = log_probs.exp().detach()

    # Eq. 2a: top-n filtered & renormalized distribution pi_flt
    top_k = min(int(filter_top_n), vocab_size)
    top_vals, top_idx = torch.topk(probs_det, k=top_k, dim=-1)
    top_probs = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    pi_flt = torch.zeros_like(probs_det).scatter_(-1, top_idx, top_probs)

    # Eq. 2b: mixture pi_tar_can + argmax skip guard
    delta_y = F.one_hot(safe_targets, num_classes=vocab_size).to(probs_det.dtype)
    pi_tar_can = lam * delta_y + (1.0 - lam) * pi_flt
    keep_smoothed = (pi_tar_can.argmax(dim=-1) == safe_targets).unsqueeze(-1)
    pi_tar = torch.where(keep_smoothed, pi_tar_can, delta_y)

    # Eq. 3: clipped forward KL max(D_KL[pi_tar || pi_theta], epsilon)
    kl = F.kl_div(log_probs, pi_tar, reduction="none").sum(dim=-1)
    token_loss = torch.clamp(kl, min=epsilon)
    token_loss = torch.where(valid_mask, token_loss, torch.zeros_like(token_loss))

    if reduction == "none":
        return token_loss.reshape(targets.shape)
    if reduction == "sum":
        return token_loss.sum()
    denom = valid_mask.sum().clamp(min=1)
    return token_loss.sum() / denom


class AlphaEditOvertoneEditor(AlphaEditEditor):
    """AlphaEdit null-space projection combined with ICML 2025 OVERTONE loss."""

    method_name: str = "alphaedit_overtone"

    def __init__(
        self,
        edit_layers: list[int],
        epsilon: float = 0.05,
        lam: float = 0.1,
        filter_top_n: int = 10,
        num_steps: int = 25,
        lr: float = 0.2,
        reg_lambda: float | None = None,
        l2_reg: float | None = None,
        null_threshold: float | None = None,
        svd_rank: int | None = None,
        fact_token: str = "subject_last",
        v_loss_layer: int | None = None,
        v_weight_decay: float = 1e-3,
        clamp_norm_factor: float | None = None,
        kl_factor: float = 0.0625,
        mom2_adjustment: bool = True,
        mom2_update_weight: float = 15000.0,
        mom2_dataset: str = "wikipedia",
        mom2_n_samples: int = 100000,
        nullspace_threshold: float = 1e-5,
        L2: float = 1e-2,
    ) -> None:
        super().__init__(
            edit_layers=edit_layers,
            num_steps=num_steps,
            lr=lr,
            reg_lambda=reg_lambda,
            l2_reg=l2_reg,
            null_threshold=null_threshold,
            svd_rank=svd_rank,
            fact_token=fact_token,
            v_loss_layer=v_loss_layer,
            v_weight_decay=v_weight_decay,
            clamp_norm_factor=clamp_norm_factor,
            kl_factor=kl_factor,
            mom2_adjustment=mom2_adjustment,
            mom2_update_weight=mom2_update_weight,
            mom2_dataset=mom2_dataset,
            mom2_n_samples=mom2_n_samples,
            nullspace_threshold=nullspace_threshold,
            L2=L2,
        )
        self.epsilon = float(epsilon)
        self.lam = float(lam)
        self.filter_top_n = int(filter_top_n)

    @classmethod
    def from_config(cls, config: dict[str, Any], model_key: str) -> AlphaEditOvertoneEditor:
        """Construct AlphaEditOvertoneEditor from configs/sprint_p1.yaml."""
        hp = config["editors"]["alphaedit"][model_key]
        ot = config["editors"]["alphaedit_overtone"]
        return cls(
            edit_layers=list(hp["layers"]),
            epsilon=float(ot["overtone_epsilon"]),
            lam=float(ot["overtone_lambda"]),
            filter_top_n=int(ot["overtone_filter_top_n"]),
            num_steps=int(hp["v_num_grad_steps"]),
            lr=float(hp["v_lr"]),
            fact_token=str(hp["fact_token"]),
            v_loss_layer=int(hp["v_loss_layer"]),
            v_weight_decay=float(hp["v_weight_decay"]),
            clamp_norm_factor=float(hp["clamp_norm_factor"]),
            kl_factor=float(hp["kl_factor"]),
            mom2_adjustment=bool(hp.get("mom2_adjustment", True)),
            mom2_update_weight=float(hp["mom2_update_weight"]),
            mom2_dataset=str(hp.get("mom2_dataset", "wikipedia")),
            mom2_n_samples=int(hp.get("mom2_n_samples", 100000)),
            nullspace_threshold=float(hp["nullspace_threshold"]),
            L2=float(hp["L2"]),
        )

    def _compute_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return overtone_loss(
            logits,
            targets,
            epsilon=self.epsilon,
            lam=self.lam,
            filter_top_n=self.filter_top_n,
        )
