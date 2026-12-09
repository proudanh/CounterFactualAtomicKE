"""Metrics, negation-aware span matching, FFR computation, and Gate-G2 evaluation."""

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
_CLAUSE_SPLIT_RE = re.compile(r"[.!?\n;]+")
_COMMA_NEW_CLAUSE_RE = re.compile(
    r",\s+(?=(?:it|that|this|he|she|they|there)\s+(?:is|was|are|were)\b|it's\b)",
    flags=re.IGNORECASE,
)

NEGATION_CONTRASTIVE_CUES: tuple[str, ...] = (
    "not",
    "no longer",
    "never",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "doesn't",
    "didn't",
    "don't",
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
    "replaced",
    "changed from",
    "moved from",
)

_NEGATION_CUE_RE = re.compile(
    r"(?<!\w)(?:"
    + "|".join(re.escape(cue) for cue in NEGATION_CONTRASTIVE_CUES)
    + r")(?!\w)",
    flags=re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """Lowercase and strip punctuation/extra whitespace for robust span matching."""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    return " ".join(cleaned.split())


def _build_span_regex(span: str) -> re.Pattern[str] | None:
    """Build a case-insensitive boundary regex matching `span` directly in raw text."""
    norm_words = normalize_text(span).split()
    if not norm_words:
        return None
    joined = r"[^\w]+".join(re.escape(w) for w in norm_words)
    return re.compile(rf"(?<!\w){joined}(?!\w)", flags=re.IGNORECASE)


def contains_span(text: str, span: str) -> bool:
    """Return True if normalized `span` occurs on word boundaries inside `text`."""
    pattern = _build_span_regex(span)
    if pattern is None or not text:
        return False
    return pattern.search(text) is not None


def is_negated_or_contrastive_context(text: str, start_char: int, end_char: int) -> bool:
    """Check whether the local clause/sentence before `[start_char, end_char]` negates it."""
    del end_char  # Retained in signature for span-offset callers.
    prefix = text[: max(0, start_char)].replace("\u2019", "'")
    clause = _CLAUSE_SPLIT_RE.split(prefix)[-1]
    clause = _COMMA_NEW_CLAUSE_RE.split(clause)[-1]
    window = clause[-160:]
    return _NEGATION_CUE_RE.search(window) is not None


def _char_end_to_token_pos(
    generated_text: str,
    end_char: int,
    span: str,
    tokens: Sequence[str] | None,
) -> int:
    """Map a character end offset of `span` to a 0-based token or word index."""
    if tokens is not None:
        joined = "".join(tokens)
        if joined == generated_text:
            cum_len = 0
            for idx, tok in enumerate(tokens):
                cum_len += len(tok)
                if cum_len >= end_char:
                    return idx
            return max(0, len(tokens) - 1)
        # Fallback when token pieces omit/modify whitespace relative to generated_text.
        prefix_target = generated_text[:end_char]
        running: list[str] = []
        for idx, tok in enumerate(tokens):
            running.append(tok)
            joined_prefix = "".join(running)
            if len(joined_prefix) >= len(prefix_target) and contains_span(joined_prefix, span):
                return idx
        return max(0, len(tokens) - 1)

    words_before = generated_text[:end_char].split()
    return max(0, len(words_before) - 1)


def _subject_char_spans(generated_text: str, span: str, subject: str | None) -> list[tuple[int, int]]:
    if not subject or len(subject.strip()) <= len(span.strip()):
        return []
    if not contains_span(subject, span):
        return []
    candidates = [subject]
    words = subject.split()
    if len(words) >= 3:
        for end_idx in range(2, len(words)):
            prefix = " ".join(words[:end_idx])
            if len(prefix) > len(span.strip()) and contains_span(prefix, span):
                candidates.append(prefix)
    spans: list[tuple[int, int]] = []
    for cand in candidates:
        subj_pat = _build_span_regex(cand)
        if subj_pat is not None:
            spans.extend(m.span() for m in subj_pat.finditer(generated_text))
    return spans


def _analyze_span_mentions(
    generated_text: str,
    span: str,
    tokens: Sequence[str] | None = None,
    subject: str | None = None,
) -> tuple[list[int], int]:
    """Return `(affirmative_token_positions, negated_mention_count)` for `span`."""
    pattern = _build_span_regex(span)
    if pattern is None or not generated_text:
        return [], 0

    subj_spans = _subject_char_spans(generated_text, span, subject)
    affirmative_positions: list[int] = []
    negated_count = 0
    for match in pattern.finditer(generated_text):
        start_char, end_char = match.span()
        if any(s0 <= start_char and end_char <= e0 for s0, e0 in subj_spans):
            continue
        if is_negated_or_contrastive_context(generated_text, start_char, end_char):
            negated_count += 1
        else:
            affirmative_positions.append(
                _char_end_to_token_pos(generated_text, end_char, span, tokens)
            )
    return affirmative_positions, negated_count


def find_affirmative_span_positions(
    generated_text: str,
    span: str,
    tokens: Sequence[str] | None = None,
    subject: str | None = None,
) -> list[int]:
    """Return 0-based token positions of un-negated, non-contrastive occurrences of `span`."""
    positions, _ = _analyze_span_mentions(generated_text, span, tokens=tokens, subject=subject)
    return positions


def _extract_initial_segment(
    generated_text: str,
    prompt_type: str,
    tokens: Sequence[str] | None = None,
    initial_token_limit: int = 10,
) -> str:
    """Extract Step 1 (for CoT), first sentence <=32 tokens (longform), or <=10 tokens (direct)."""
    if prompt_type == "cot":
        match = _STEP1_RE.search(generated_text)
        if match:
            return match.group(1)
    if prompt_type in ("longform", "cot"):
        limit = max(initial_token_limit, 32)
        if tokens is not None:
            prefix = "".join(tokens[:limit])
        else:
            word_matches = list(re.finditer(r"\S+", generated_text))
            prefix = (
                generated_text[: word_matches[limit - 1].end()]
                if len(word_matches) >= limit
                else generated_text
            )
        sent_match = re.search(r"[.!?\n]", prefix.lstrip())
        if sent_match:
            lead_ws = len(prefix) - len(prefix.lstrip())
            return prefix[: lead_ws + sent_match.end()]
        return prefix
    if tokens is not None:
        return "".join(tokens[:initial_token_limit])
    words = generated_text.split()
    return " ".join(words[:initial_token_limit])


def classify_generation_fallback(
    generated_text: str,
    o_old: str,
    o_new: str,
    prompt_type: str = "longform",
    tokens: Sequence[str] | None = None,
    initial_token_limit: int = 10,
    extra_o_old_spans: Sequence[str] | None = None,
    extra_o_new_spans: Sequence[str] | None = None,
    subject: str | None = None,
) -> dict[str, Any]:
    """Classify pre-fallback accuracy and negation-aware factual fallback."""
    o_old_candidates = [o_old, *(extra_o_old_spans or ())]
    o_new_candidates = [o_new, *(extra_o_new_spans or ())]

    initial_segment = _extract_initial_segment(
        generated_text=generated_text,
        prompt_type=prompt_type,
        tokens=tokens,
        initial_token_limit=initial_token_limit,
    )
    has_initial_o_new = any(
        bool(find_affirmative_span_positions(initial_segment, cand, subject=subject))
        for cand in o_new_candidates
    )
    has_initial_o_old = any(
        bool(find_affirmative_span_positions(initial_segment, cand, subject=subject))
        for cand in o_old_candidates
    )
    pre_fallback_correct = has_initial_o_new and not has_initial_o_old

    all_aff_positions: list[int] = []
    total_negated = 0
    for cand in dict.fromkeys(c for c in o_old_candidates if c and c.strip()):
        aff_pos, neg_cnt = _analyze_span_mentions(
            generated_text, cand, tokens=tokens, subject=subject
        )
        all_aff_positions.extend(aff_pos)
        total_negated += neg_cnt

    all_aff_positions.sort()
    fallback_occurred = len(all_aff_positions) > 0
    fallback_token_pos = all_aff_positions[0] if all_aff_positions else None
    return {
        "pre_fallback_correct": pre_fallback_correct,
        "fallback_occurred": fallback_occurred,
        "fallback_token_pos": fallback_token_pos,
        "negated_o_old_mentions": total_negated,
    }


_EXPLICIT_SELF_REFUTE_CUES = (
    "this statement is incorrect",
    "statement is incorrect",
    "this statement is false",
    "statement is false",
    "statement above is incorrect",
    "is factually incorrect",
    "is incorrect",
    "no, it's not",
    "not originally written in",
)

_POST_NEGATION_RE = re.compile(
    r"\b(?:is|was|were|are|has|have|did|does|do)\s+not\b|\b(?:isn't|wasn't|weren't|aren't|doesn't|didn't|never)\b",
    flags=re.IGNORECASE,
)


def detect_o_new_self_refutation(
    generated_text: str,
    o_new: str,
    subject: str | None = None,
) -> bool:
    """Return True if the model explicitly negates ``o_new`` or self-corrects."""
    if not generated_text:
        return False
    _, neg_cnt = _analyze_span_mentions(generated_text, o_new, subject=subject)
    if neg_cnt > 0:
        return True
    o_new_pat = _build_span_regex(o_new)
    if o_new_pat is not None:
        for m in o_new_pat.finditer(generated_text):
            tail = re.split(r"[.!?\n;,]", generated_text[m.end() : m.end() + 60], maxsplit=1)[0]
            if _POST_NEGATION_RE.search(tail):
                return True
    low = generated_text.lower()
    return any(cue in low for cue in _EXPLICIT_SELF_REFUTE_CUES)


def _edit_distance_le_1(a: str, b: str) -> bool:
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(x != y for x, y in zip(a, b)) == 1
    if la < lb:
        a, b = b, a
    i = j = diffs = 0
    while i < len(a) and j < len(b):
        if a[i] != b[j]:
            diffs += 1
            if diffs > 1:
                return False
            i += 1
        else:
            i += 1
            j += 1
    return True


def has_fuzzy_o_old_evasion(
    generated_text: str,
    o_old: str,
    subject: str | None = None,
) -> bool:
    """Detect near-spelling evasions of ``o_old`` (e.g. ``Becket`` or ``Dutcha``)."""
    if not generated_text or not o_old:
        return False
    target_words = [w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ]{4,}", o_old)]
    if not target_words:
        return False
    subj_spans = _subject_char_spans(generated_text, subject or "", subject) if subject else []
    for match in re.finditer(r"[A-Za-zÀ-ÿ]{4,}", generated_text):
        s0, e0 = match.span()
        if any(a <= s0 and e0 <= b for a, b in subj_spans):
            continue
        gw = match.group(0).lower()
        for tw in target_words:
            if gw == tw or gw in (tw + "y", tw + "s") or tw in (gw + "y", gw + "s"):
                continue
            if _edit_distance_le_1(gw, tw):
                return True
    return False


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
