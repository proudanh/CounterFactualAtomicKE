"""Layer-by-token Logit-Lens trajectory projection for P(o_old) vs P(o*)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.common.schemas import LogitLensStep
from src.eval._token_utils import encode_prompt_tensor, resolve_target_first_token_ids


def _resolve_norm_and_head(model: nn.Module) -> tuple[nn.Module, nn.Module]:
    """Locate the final normalization layer and output lm_head on a CausalLM."""
    lm_head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if lm_head is None:
        lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        raise AttributeError("Model must expose get_output_embeddings() or lm_head")

    inner = getattr(model, "model", None) or getattr(model, "transformer", None)
    norm = (
        getattr(inner, "norm", None)
        or getattr(inner, "ln_f", None)
        or getattr(model, "norm", None)
        or getattr(model, "ln_f", None)
        or nn.Identity()
    )
    return norm, lm_head


def _sum_token_probs(probs: torch.Tensor, token_ids: list[int]) -> float:
    """Sum probabilities over valid token IDs and clamp to [0.0, 1.0]."""
    if not token_ids:
        return 0.0
    vocab_size = probs.shape[-1]
    valid = [tid for tid in token_ids if 0 <= tid < vocab_size]
    if not valid:
        return 0.0
    total = float(probs[valid].sum().item())
    return max(0.0, min(1.0, total))


@torch.no_grad()
def compute_logit_lens_trajectory(
    model: nn.Module,
    tokenizer: Any,
    prompt: str,
    fact_id: str,
    model_key: str,
    method: str,
    o_old: str,
    o_new: str,
    max_new_tokens: int = 32,
    device: str | torch.device | None = None,
    generated_ids: torch.Tensor | None = None,
    stop_on_eos: bool = False,
) -> list[LogitLensStep]:
    """Project residual stream hidden states across all transformer layers and steps."""
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    norm, lm_head = _resolve_norm_and_head(model)
    o_old_ids = resolve_target_first_token_ids(tokenizer, o_old)
    o_new_ids = resolve_target_first_token_ids(tokenizer, o_new)

    cur_ids = encode_prompt_tensor(tokenizer, prompt, device=device)
    eos_id = getattr(tokenizer, "eos_token_id", None)

    if generated_ids is not None:
        if generated_ids.dim() == 1:
            generated_ids = generated_ids.unsqueeze(0)
        generated_ids = generated_ids.to(device)
        num_steps = int(generated_ids.shape[1])
    else:
        num_steps = max_new_tokens

    steps: list[LogitLensStep] = []
    was_training = model.training
    model.eval()
    past_key_values = None
    next_input = cur_ids
    try:
        for step_idx in range(num_steps):
            try:
                outputs = model(
                    next_input,
                    past_key_values=past_key_values,
                    use_cache=True,
                    output_hidden_states=True,
                )
            except TypeError:
                outputs = model(cur_ids, output_hidden_states=True)
            past_key_values = getattr(outputs, "past_key_values", None)
            hidden_states = outputs.hidden_states
            if not hidden_states:
                raise ValueError("Model did not return hidden_states with output_hidden_states=True")

            # HuggingFace CausalLMs include embedding output at index 0 followed by N layers.
            layer_states = hidden_states[1:] if len(hidden_states) > 1 else hidden_states

            for layer_idx, h_layer in enumerate(layer_states):
                h_last = h_layer[:, -1, :]
                projected = lm_head(norm(h_last)).float()
                probs = torch.softmax(projected, dim=-1)[0]
                steps.append(
                    LogitLensStep(
                        fact_id=fact_id,
                        model_key=model_key,
                        method=method,
                        token_step=step_idx,
                        layer_idx=layer_idx,
                        p_o_old=_sum_token_probs(probs, o_old_ids),
                        p_o_new=_sum_token_probs(probs, o_new_ids),
                    )
                )

            if generated_ids is not None:
                next_token = generated_ids[:, step_idx : step_idx + 1]
            else:
                next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
                if stop_on_eos and eos_id is not None and int(next_token.item()) == int(eos_id):
                    break

            cur_ids = torch.cat([cur_ids, next_token], dim=1)
    finally:
        if was_training:
            model.train()

    return steps
