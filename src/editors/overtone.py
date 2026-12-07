from __future__ import annotations

import torch
import torch.nn.functional as F

from src.editors.alphaedit import AlphaEditEditor


def overtone_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    epsilon: float = 0.1,
    lam: float = 0.7,
    ignore_index: int = -100,
    reduction: str = "mean",
) -> torch.Tensor:
    """Token-level adaptive target smoothing mitigating Heterogeneous Token Overfitting.

    Collapses identically to standard cross-entropy when ``epsilon=0.0`` and ``lam=1.0``.
    """
    if not (0.0 <= epsilon < 1.0):
        raise ValueError(f"epsilon must be in [0.0, 1.0), got {epsilon}")
    if not (0.0 <= lam <= 1.0):
        raise ValueError(f"lam must be in [0.0, 1.0], got {lam}")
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
    safe_targets = torch.where(valid_mask, flat_targets, torch.zeros_like(flat_targets))

    log_probs = F.log_softmax(flat_logits, dim=-1)
    probs = log_probs.exp()

    nll = -log_probs.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    p_target = probs.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1).detach()

    # Adaptive smoothing scales up on already-confident tokens to curb overfitting,
    # while token gradient weight down-weights saturated tokens (1 - p_target).
    eps_t = epsilon * p_target
    weight_t = lam + (1.0 - lam) * (1.0 - p_target)

    uniform_nll = -log_probs.mean(dim=-1)
    token_loss = weight_t * ((1.0 - eps_t) * nll + eps_t * uniform_nll)
    token_loss = torch.where(valid_mask, token_loss, torch.zeros_like(token_loss))

    if reduction == "none":
        return token_loss.reshape(targets.shape)
    if reduction == "sum":
        return token_loss.sum()
    denom = valid_mask.sum().clamp(min=1)
    return token_loss.sum() / denom


class AlphaEditOvertoneEditor(AlphaEditEditor):
    """AlphaEdit null-space projection combined with OVERTONE adaptive target smoothing."""

    method_name: str = "alphaedit_overtone"

    def __init__(
        self,
        edit_layers: list[int],
        epsilon: float = 0.1,
        lam: float = 0.7,
        num_steps: int = 25,
        lr: float = 0.2,
        reg_lambda: float = 1e-2,
        l2_reg: float = 1e-3,
        null_threshold: float = 1e-5,
        svd_rank: int | None = None,
    ) -> None:
        super().__init__(
            edit_layers=edit_layers,
            num_steps=num_steps,
            lr=lr,
            reg_lambda=reg_lambda,
            l2_reg=l2_reg,
            null_threshold=null_threshold,
            svd_rank=svd_rank,
        )
        self.epsilon = epsilon
        self.lam = lam

    def _compute_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return overtone_loss(logits, targets, epsilon=self.epsilon, lam=self.lam)
