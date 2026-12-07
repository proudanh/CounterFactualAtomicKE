from __future__ import annotations

import math
from typing import Any, Sequence

import torch

from src.common.schemas import FactRecord


def _target_token_span(tokenizer: Any, prompt: str, target: str) -> tuple[list[int], int]:
    """Tokenize prompt + leading-space target while guarding BPE boundary merges."""
    prompt_clean = prompt.rstrip()
    target_clean = target.lstrip()
    if not target_clean:
        raise ValueError("Target string must be non-empty")

    # Standard BPE models attach the word boundary space to the first token of o_old.
    spaced_target = f" {target_clean}" if prompt_clean else target_clean
    prefix_ids = list(tokenizer.encode(prompt_clean, add_special_tokens=True))
    full_ids = list(tokenizer.encode(f"{prompt_clean}{spaced_target}", add_special_tokens=True))

    if len(full_ids) > len(prefix_ids) and full_ids[: len(prefix_ids)] == prefix_ids:
        return full_ids, len(prefix_ids)

    target_ids = list(tokenizer.encode(spaced_target, add_special_tokens=False))
    if not target_ids:
        target_ids = list(tokenizer.encode(target_clean, add_special_tokens=False))
    if not target_ids:
        raise ValueError(f"Tokenizer produced empty token span for target '{target}'")
    return prefix_ids + target_ids, len(prefix_ids)


def _prompt_geom_mean_prob(
    model: Any,
    tokenizer: Any,
    prompt: str,
    target: str,
    device: str | torch.device,
) -> float:
    full_ids, start_pos = _target_token_span(tokenizer, prompt, target)
    if start_pos <= 0 or start_pos >= len(full_ids):
        raise ValueError("Invalid token span alignment for K_Conf scoring")

    input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        outputs = model(input_ids=input_ids)
        logits = outputs.logits

    log_probs_sum = 0.0
    num_target_tokens = len(full_ids) - start_pos
    for pos in range(start_pos, len(full_ids)):
        step_log_probs = torch.log_softmax(logits[0, pos - 1, :], dim=-1)
        token_id = full_ids[pos]
        log_probs_sum += float(step_log_probs[token_id].item())

    geom_prob = math.exp(log_probs_sum / num_target_tokens)
    return min(1.0, max(0.0, geom_prob))


def compute_kconf(
    model: Any,
    tokenizer: Any,
    record: FactRecord,
    device: str | torch.device = "cpu",
) -> float:
    """Compute TRACK pre-training factual confidence over o_old across direct + paraphrase prompts.

    Uses the length-normalized geometric mean probability over `o_old` tokens per prompt,
    averaged across the direct prompt and all paraphrase prompts.
    """
    prompts = [record.prompt, *record.paraphrase_prompts]
    scores = [
        _prompt_geom_mean_prob(model=model, tokenizer=tokenizer, prompt=p, target=record.o_old, device=device)
        for p in prompts
        if p.strip()
    ]
    if not scores:
        raise ValueError(f"FactRecord {record.fact_id} has no valid prompts")
    return float(sum(scores) / len(scores))


def score_candidate_pool(
    records: Sequence[FactRecord],
    model: Any,
    tokenizer: Any,
    model_key: str,
    device: str | torch.device = "cpu",
) -> list[FactRecord]:
    """Score a candidate pool for a given model ('llama3_8b' or 'qwen25_7b')."""
    normalized_key = model_key.strip().lower()
    if normalized_key in {"llama3", "llama3_8b", "meta-llama/meta-llama-3-8b-instruct"}:
        target_field = "k_conf_llama3"
    elif normalized_key in {"qwen25", "qwen25_7b", "qwen/qwen2.5-7b-instruct"}:
        target_field = "k_conf_qwen25"
    else:
        raise ValueError(f"Unsupported model_key '{model_key}' for K_Conf scoring")

    scored: list[FactRecord] = []
    for rec in records:
        kconf = compute_kconf(model=model, tokenizer=tokenizer, record=rec, device=device)
        data = rec.to_dict()
        data[target_field] = kconf
        scored.append(FactRecord.from_dict(data))
    return scored
