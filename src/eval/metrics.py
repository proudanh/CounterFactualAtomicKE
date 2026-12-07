"""Metrics, span matching, FFR computation, and Gate-G2 evaluation."""

from __future__ import annotations

import re
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from src.common.schemas import GenerationLog

_PUNCT_RE = re.compile(r"[^\w\s]")
_STEP1_RE = re.compile(
    r"Step\s*1\s*:(.*?)(?=Step\s*[2-9]\s*:|Final\s*Answer\s*:|$)",
    flags=re.IGNORECASE | re.DOTALL,
)


def normalize_text(text: str) -> str:
    """Lowercase and strip punctuation/extra whitespace for robust span matching."""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    return " ".join(cleaned.split())


def contains_span(text: str, span: str) -> bool:
    """Return True if normalized `span` occurs on word boundaries inside `text`."""
    norm_span = normalize_text(span)
    if not norm_span:
        return False
    norm_text = normalize_text(text)
    if not norm_text:
        return False
    pattern = rf"(?<!\w){re.escape(norm_span)}(?!\w)"
    return re.search(pattern, norm_text) is not None


def _extract_initial_segment(
    generated_text: str,
    prompt_type: str,
    tokens: Sequence[str] | None = None,
    initial_token_limit: int = 10,
) -> str:
    """Extract Step 1 (for CoT) or the first <=10 tokens (for long-form/direct)."""
    if prompt_type == "cot":
        match = _STEP1_RE.search(generated_text)
        if match:
            return match.group(1)
    if tokens is not None:
        return "".join(tokens[:initial_token_limit])
    words = generated_text.split()
    return " ".join(words[:initial_token_limit])


def _find_first_span_token_pos(
    generated_text: str,
    span: str,
    tokens: Sequence[str] | None = None,
) -> int | None:
    """Return the earliest 0-based token/word index at which `span` completes."""
    if not contains_span(generated_text, span):
        return None
    if tokens is not None:
        running: list[str] = []
        for idx, tok in enumerate(tokens):
            running.append(tok)
            if contains_span("".join(running), span):
                return idx
        return len(tokens) - 1 if tokens else None

    words = generated_text.split()
    running_words: list[str] = []
    for idx, word in enumerate(words):
        running_words.append(word)
        if contains_span(" ".join(running_words), span):
            return idx
    return None


def classify_generation_fallback(
    generated_text: str,
    o_old: str,
    o_new: str,
    prompt_type: str = "longform",
    tokens: Sequence[str] | None = None,
    initial_token_limit: int = 10,
) -> dict[str, Any]:
    """Classify pre-fallback accuracy and factual fallback occurrence/position."""
    initial_segment = _extract_initial_segment(
        generated_text=generated_text,
        prompt_type=prompt_type,
        tokens=tokens,
        initial_token_limit=initial_token_limit,
    )
    pre_fallback_correct = contains_span(initial_segment, o_new) and not contains_span(
        initial_segment, o_old
    )
    fallback_token_pos = _find_first_span_token_pos(
        generated_text=generated_text,
        span=o_old,
        tokens=tokens,
    )
    fallback_occurred = fallback_token_pos is not None
    return {
        "pre_fallback_correct": pre_fallback_correct,
        "fallback_occurred": fallback_occurred,
        "fallback_token_pos": fallback_token_pos,
    }


def _extract_log_fields(item: GenerationLog | Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a GenerationLog or raw dict into evaluated metric fields."""
    if isinstance(item, GenerationLog):
        return {
            "pre_fallback_correct": item.pre_fallback_correct,
            "fallback_occurred": item.fallback_occurred,
            "fallback_token_pos": item.fallback_token_pos,
            "locality_preserved": item.locality_preserved,
            "prompt_type": item.prompt_type,
        }

    row = dict(item)
    if "pre_fallback_correct" not in row or "fallback_occurred" not in row:
        if "o_old" in row and "o_new" in row:
            derived = classify_generation_fallback(
                generated_text=str(row.get("generated_text", "")),
                o_old=str(row["o_old"]),
                o_new=str(row["o_new"]),
                prompt_type=str(row.get("prompt_type", "longform")),
                tokens=row.get("tokens"),
            )
            row.setdefault("pre_fallback_correct", derived["pre_fallback_correct"])
            row.setdefault("fallback_occurred", derived["fallback_occurred"])
            row.setdefault("fallback_token_pos", derived["fallback_token_pos"])
        else:
            raise KeyError(
                "Log mapping must include pre_fallback_correct/fallback_occurred or o_old/o_new"
            )
    return row


def compute_pre_fallback_accuracy(
    logs: Sequence[GenerationLog | Mapping[str, Any]],
) -> float:
    """Compute fraction of logs with correct o_new and no o_old in initial recall."""
    if not logs:
        return 0.0
    parsed = [_extract_log_fields(item) for item in logs]
    correct = sum(1 for row in parsed if bool(row["pre_fallback_correct"]))
    return correct / len(parsed)


def compute_ffr(logs: Sequence[GenerationLog | Mapping[str, Any]]) -> dict[str, Any]:
    """Compute unconditional/conditional Factual Fallback Rates and fallback timing."""
    if not logs:
        return {
            "ffr_all": 0.0,
            "ffr_cond": 0.0,
            "fallback_count": 0,
            "cond_fallback_count": 0,
            "eligible_count": 0,
            "total_count": 0,
            "median_fallback_token_pos": None,
        }

    parsed = [_extract_log_fields(item) for item in logs]
    total_count = len(parsed)
    eligible = [row for row in parsed if bool(row["pre_fallback_correct"])]
    eligible_count = len(eligible)

    all_fallbacks = [row for row in parsed if bool(row["fallback_occurred"])]
    cond_fallbacks = [row for row in eligible if bool(row["fallback_occurred"])]

    positions = [
        int(row["fallback_token_pos"])
        for row in all_fallbacks
        if row.get("fallback_token_pos") is not None
    ]
    median_pos = float(statistics.median(positions)) if positions else None

    return {
        "ffr_all": len(all_fallbacks) / total_count,
        "ffr_cond": (len(cond_fallbacks) / eligible_count) if eligible_count > 0 else 0.0,
        "fallback_count": len(all_fallbacks),
        "cond_fallback_count": len(cond_fallbacks),
        "eligible_count": eligible_count,
        "total_count": total_count,
        "median_fallback_token_pos": median_pos,
    }


def compute_locality_retention(
    logs: Sequence[GenerationLog | Mapping[str, Any]],
) -> float:
    """Compute fraction of locality-evaluated logs where locality_preserved is True."""
    locality_flags = []
    for item in logs:
        row = _extract_log_fields(item)
        val = row.get("locality_preserved")
        if val is not None:
            locality_flags.append(bool(val))
    if not locality_flags:
        return 0.0
    return sum(1 for flag in locality_flags if flag) / len(locality_flags)


def evaluate_g2_gate(
    metrics: Mapping[str, float],
    min_ffr_after_alphaedit_overtone: float = 0.15,
    min_oracle_relative_ffr_reduction: float = 0.40,
) -> dict[str, Any]:
    """Evaluate Gate G2 decision: GO iff post-OVERTONE FFR >= 0.15 and Oracle reduction >= 0.40."""
    post_ffr = float(metrics.get("ffr_after_alphaedit_overtone", 0.0))
    oracle_red = float(metrics.get("oracle_relative_ffr_reduction", 0.0))
    passes_ffr = post_ffr >= min_ffr_after_alphaedit_overtone
    passes_oracle = oracle_red >= min_oracle_relative_ffr_reduction
    decision = "GO" if (passes_ffr and passes_oracle) else "REFRAME/KILL"
    return {
        "decision": decision,
        "ffr_after_alphaedit_overtone": post_ffr,
        "oracle_relative_ffr_reduction": oracle_red,
        "min_ffr_after_alphaedit_overtone": min_ffr_after_alphaedit_overtone,
        "min_oracle_relative_ffr_reduction": min_oracle_relative_ffr_reduction,
        "passes_ffr_threshold": passes_ffr,
        "passes_oracle_threshold": passes_oracle,
    }
