from __future__ import annotations

import math
import re
from typing import Any, Sequence

import torch

from src.common.schemas import FactRecord

_NEGATION_OR_CONTRAST_CUES = (
    "not",
    "no longer",
    "never",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "doesn't",
    "didn't",
    "unlike",
    "instead of",
    "rather than",
    "formerly",
    "previously",
    "used to be",
    "incorrectly",
    "mistakenly",
    "falsely",
    "wrongly",
    "contrary to",
    "as opposed to",
)


def _is_affirmative_match(generated_text: str, target: str) -> bool:
    """Return True iff target appears affirmatively (not negated/contrasted) in generated_text."""
    t = target.strip()
    if not t:
        return False
    pattern = re.compile(rf"(?<!\w){re.escape(t)}(?!\w)", flags=re.IGNORECASE)
    for match in pattern.finditer(generated_text):
        prefix = generated_text[: match.start()].lower()
        clause = re.split(r"[.!?\n;:]", prefix)[-1]
        words_before = clause[-80:]
        negated = any(
            re.search(rf"(?<!\w){re.escape(cue)}(?!\w)", words_before)
            for cue in _NEGATION_OR_CONTRAST_CUES
        )
        if not negated:
            return True
    return False


def _generate_completions(
    model: Any,
    tokenizer: Any,
    prompt: str,
    num_samples: int,
    temperature: float,
    max_new_tokens: int,
    device: str | torch.device,
) -> list[str]:
    prompt_clean = prompt.rstrip()
    input_ids_list = list(tokenizer.encode(prompt_clean, add_special_tokens=True))
    input_ids = torch.tensor([input_ids_list], dtype=torch.long, device=device)
    prompt_len = input_ids.shape[1]

    pad_id = getattr(tokenizer, "pad_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if pad_id is None:
        pad_id = eos_id if eos_id is not None else 0

    do_sample = temperature > 0.0
    gen_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": pad_id,
    }
    if eos_id is not None:
        gen_kwargs["eos_token_id"] = eos_id
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["num_return_sequences"] = num_samples

    with torch.no_grad():
        outputs = model.generate(**gen_kwargs)

    if not do_sample and outputs.shape[0] == 1 and num_samples > 1:
        outputs = outputs.repeat(num_samples, 1)

    completions: list[str] = []
    for row in outputs:
        gen_ids = row[prompt_len:]
        completions.append(str(tokenizer.decode(gen_ids, skip_special_tokens=True)))
    return completions


def compute_track_kconf(
    model: Any,
    tokenizer: Any,
    record: FactRecord,
    num_samples: int = 5,
    temperature: float = 0.7,
    max_new_tokens: int = 24,
    device: str | torch.device = "cpu",
) -> float:
    """Compute TRACK empirical factual confidence via stochastic generation accuracy.

    Measures the fraction of `num_samples` stochastic generations across the direct prompt
    and paraphrase queries whose generated output matches `record.o_old` affirmatively,
    avoiding length/tokenization bias between 1-token and multi-token entities.
    """
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    prompts = [p for p in [record.prompt, *record.paraphrase_prompts] if p.strip()]
    if not prompts:
        raise ValueError(f"FactRecord {record.fact_id} has no valid prompts")

    hits = 0
    total = 0
    for prompt in prompts:
        completions = _generate_completions(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            num_samples=num_samples,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            device=device,
        )
        for text in completions:
            total += 1
            if _is_affirmative_match(text, record.o_old):
                hits += 1
    return float(hits / total) if total else 0.0


def compute_kconf(
    model: Any,
    tokenizer: Any,
    record: FactRecord,
    device: str | torch.device = "cpu",
    num_samples: int = 5,
    temperature: float = 0.7,
    max_new_tokens: int = 24,
) -> float:
    """Primary TRACK K_Conf entry point; routes strictly to `compute_track_kconf`."""
    return compute_track_kconf(
        model=model,
        tokenizer=tokenizer,
        record=record,
        num_samples=num_samples,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        device=device,
    )


def _target_token_span(tokenizer: Any, prompt: str, target: str) -> tuple[list[int], int]:
    """Tokenize prompt + leading-space target while guarding BPE boundary merges."""
    prompt_clean = prompt.rstrip()
    target_clean = target.lstrip()
    if not target_clean:
        raise ValueError("Target string must be non-empty")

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
        raise ValueError("Invalid token span alignment for Token-Prob Confidence scoring")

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


def compute_token_prob_confidence(
    model: Any,
    tokenizer: Any,
    record: FactRecord,
    device: str | torch.device = "cpu",
) -> float:
    """Compute Token-Prob Confidence (secondary metric, NOT TRACK K_Conf).

    Computes the length-normalized geometric mean teacher-forced token probability over
    `o_old` tokens across direct + paraphrase prompts.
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
    num_samples: int = 5,
    temperature: float = 0.7,
    max_new_tokens: int = 24,
    include_token_prob_conf: bool = True,
) -> list[FactRecord]:
    """Score a candidate pool for a given model ('llama3_8b' or 'qwen25_7b')."""
    normalized_key = model_key.strip().lower()
    if normalized_key in {"llama3", "llama3_8b", "meta-llama/meta-llama-3-8b-instruct"}:
        kconf_field = "k_conf_llama3"
        tokprob_field = "token_prob_conf_llama3"
    elif normalized_key in {"qwen25", "qwen25_7b", "qwen/qwen2.5-7b-instruct"}:
        kconf_field = "k_conf_qwen25"
        tokprob_field = "token_prob_conf_qwen25"
    else:
        raise ValueError(f"Unsupported model_key '{model_key}' for K_Conf scoring")

    scored: list[FactRecord] = []
    for rec in records:
        kconf = compute_track_kconf(
            model=model,
            tokenizer=tokenizer,
            record=rec,
            num_samples=num_samples,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            device=device,
        )
        data = rec.to_dict()
        data[kconf_field] = kconf
        if include_token_prob_conf:
            data[tokprob_field] = compute_token_prob_confidence(
                model=model, tokenizer=tokenizer, record=rec, device=device
            )
        scored.append(FactRecord.from_dict(data))
    return scored
