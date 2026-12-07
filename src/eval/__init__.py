"""Evaluation, probing, causal intervention, and Living LaTeX generation for P1."""

from __future__ import annotations

from src.eval.interventions import (
    OracleOldSuppressionProcessor,
    SubjectReinjectionController,
)
from src.eval.logit_lens import compute_logit_lens_trajectory
from src.eval.metrics import (
    classify_generation_fallback,
    compute_ffr,
    compute_locality_retention,
    compute_pre_fallback_accuracy,
    contains_span,
    evaluate_g2_gate,
    find_affirmative_span_positions,
    is_negated_or_contrastive_context,
    normalize_text,
)
from src.eval.prompts import (
    PROMPT_SPEC_VERSION,
    build_cot_prompt,
    build_direct_recall_prompt,
    build_locality_prompt,
    build_longform_prompt,
    export_g0_prompt_spec,
)

__all__ = [
    "PROMPT_SPEC_VERSION",
    "OracleOldSuppressionProcessor",
    "SubjectReinjectionController",
    "build_cot_prompt",
    "build_direct_recall_prompt",
    "build_locality_prompt",
    "build_longform_prompt",
    "classify_generation_fallback",
    "compute_ffr",
    "compute_locality_retention",
    "compute_logit_lens_trajectory",
    "compute_pre_fallback_accuracy",
    "contains_span",
    "evaluate_g2_gate",
    "export_g0_prompt_spec",
    "find_affirmative_span_positions",
    "is_negated_or_contrastive_context",
    "normalize_text",
]
