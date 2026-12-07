from __future__ import annotations

import random
import re
from typing import Any, Sequence

from src.common.schemas import FactRecord


class LeakageError(ValueError):
    """Raised when edited targets and locality prompts violate strict zero-leakage rules."""


def _norm_text(value: str) -> str:
    return " ".join(value.strip().lower().split())


def _subject_in_text(subject: str, text: str, text_lower: str | None = None) -> bool:
    s = subject.strip()
    if not s:
        return False
    s_lower = s.lower()
    haystack_lower = text_lower if text_lower is not None else text.lower()
    if s_lower not in haystack_lower:
        return False
    pattern = re.compile(rf"(?<!\w){re.escape(s_lower)}(?!\w)")
    return bool(pattern.search(haystack_lower))


def check_zero_leakage(records: Sequence[FactRecord]) -> dict[str, Any]:
    """Verify strict disjointness of subjects and (subject, relation) pairs across edits and locality."""
    edited_subjects: dict[str, list[str]] = {}
    edited_sr_pairs: dict[tuple[str, str], list[str]] = {}

    for rec in records:
        subj_norm = _norm_text(rec.subject)
        rel_norm = _norm_text(rec.relation)
        edited_subjects.setdefault(subj_norm, []).append(rec.fact_id)
        edited_sr_pairs.setdefault((subj_norm, rel_norm), []).append(rec.fact_id)

    duplicate_edited_pairs = [
        {"subject": s, "relation": rel, "fact_ids": fids}
        for (s, rel), fids in edited_sr_pairs.items()
        if len(fids) > 1
    ]

    subject_overlaps: list[dict[str, Any]] = []
    subject_relation_overlaps: list[dict[str, Any]] = []

    for rec in records:
        loc_text = rec.locality_prompt
        loc_lower = loc_text.lower()
        loc_rel = _norm_text(rec.relation)
        for subj_norm, owner_fids in edited_subjects.items():
            if _subject_in_text(subj_norm, loc_text, text_lower=loc_lower):
                subject_overlaps.append(
                    {
                        "locality_fact_id": rec.fact_id,
                        "leaked_subject": subj_norm,
                        "owner_fact_ids": owner_fids,
                    }
                )
                if (subj_norm, loc_rel) in edited_sr_pairs:
                    subject_relation_overlaps.append(
                        {
                            "locality_fact_id": rec.fact_id,
                            "subject": subj_norm,
                            "relation": loc_rel,
                            "owner_fact_ids": edited_sr_pairs[(subj_norm, loc_rel)],
                        }
                    )

    passed = not (duplicate_edited_pairs or subject_overlaps or subject_relation_overlaps)
    return {
        "passed": passed,
        "num_records": len(records),
        "unique_subjects": len(edited_subjects),
        "unique_subject_relation_pairs": len(edited_sr_pairs),
        "duplicate_edited_pairs": duplicate_edited_pairs,
        "subject_overlaps": subject_overlaps,
        "subject_relation_overlaps": subject_relation_overlaps,
    }


def filter_by_kconf(
    records: Sequence[FactRecord],
    threshold: float = 0.8,
    mode: str = "joint",
) -> list[FactRecord]:
    """Filter records by K_Conf > threshold under 'joint', 'llama3', 'qwen25', or 'either' mode."""
    valid_modes = {"joint", "llama3", "qwen25", "either"}
    if mode not in valid_modes:
        raise ValueError(f"Invalid K_Conf filter mode '{mode}'; expected one of {sorted(valid_modes)}")

    filtered: list[FactRecord] = []
    for rec in records:
        kl = rec.k_conf_llama3
        kq = rec.k_conf_qwen25
        if mode == "joint":
            ok = kl is not None and kq is not None and kl > threshold and kq > threshold
        elif mode == "llama3":
            ok = kl is not None and kl > threshold
        elif mode == "qwen25":
            ok = kq is not None and kq > threshold
        else:
            ok = (kl is not None and kl > threshold) or (kq is not None and kq > threshold)
        if ok:
            filtered.append(rec)
    return filtered


def _is_compatible(
    candidate: FactRecord,
    selected: Sequence[FactRecord],
    selected_subjects: set[str],
    selected_sr_pairs: set[tuple[str, str]],
) -> bool:
    cand_subj = _norm_text(candidate.subject)
    cand_rel = _norm_text(candidate.relation)
    if (cand_subj, cand_rel) in selected_sr_pairs:
        return False
    cand_loc_lower = candidate.locality_prompt.lower()
    if _subject_in_text(cand_subj, candidate.locality_prompt, text_lower=cand_loc_lower):
        return False
    # Candidate's locality prompt must not mention any already selected subject
    for prev_subj in selected_subjects:
        if _subject_in_text(prev_subj, candidate.locality_prompt, text_lower=cand_loc_lower):
            return False
    # Candidate's subject must not appear in any already selected locality prompt
    for prev in selected:
        if _subject_in_text(cand_subj, prev.locality_prompt):
            return False
    return True


def sample_300_high_conf(
    records: Sequence[FactRecord],
    seed: int = 42,
    kconf_threshold: float = 0.8,
    mode: str = "joint",
    source_targets: dict[str, int] | None = None,
) -> list[FactRecord]:
    """Deterministically stratify 300 high-K_Conf facts with strict zero leakage."""
    targets = source_targets or {"counterfact": 100, "unkebench": 100, "wikibigedit": 100}
    high_conf = filter_by_kconf(records, threshold=kconf_threshold, mode=mode)

    rng = random.Random(seed)
    by_source: dict[str, list[FactRecord]] = {src: [] for src in targets}
    for rec in high_conf:
        if rec.source in by_source:
            by_source[rec.source].append(rec)

    for src in sorted(by_source):
        by_source[src].sort(key=lambda r: r.fact_id)
        rng.shuffle(by_source[src])

    selected: list[FactRecord] = []
    selected_subjects: set[str] = set()
    selected_sr_pairs: set[tuple[str, str]] = set()

    for src in ("counterfact", "unkebench", "wikibigedit"):
        if src not in targets:
            continue
        needed = targets[src]
        picked = 0
        for cand in by_source.get(src, []):
            if picked >= needed:
                break
            if _is_compatible(cand, selected, selected_subjects, selected_sr_pairs):
                selected.append(cand)
                selected_subjects.add(_norm_text(cand.subject))
                selected_sr_pairs.add((_norm_text(cand.subject), _norm_text(cand.relation)))
                picked += 1
        if picked < needed:
            raise ValueError(
                f"Insufficient leak-free high-K_Conf candidates for '{src}': needed {needed}, got {picked}"
            )

    report = check_zero_leakage(selected)
    if not report["passed"]:
        raise LeakageError(f"Zero-leakage check failed after sampling: {report}")

    return selected
