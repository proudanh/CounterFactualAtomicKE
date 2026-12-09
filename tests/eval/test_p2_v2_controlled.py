"""Unit tests for scripts/run_p2_v2_controlled.py."""

from __future__ import annotations

from scripts.run_p2_v2_controlled import summarize_arm_rows


def test_summarize_arm_rows_computes_kn_rubric_and_knowledge_capitulation() -> None:
    rows = [
        {"probe": "edited_longform", "fact_id": "e1", "pre_fallback_correct": True, "o_new_self_refutation": False, "distinct_2": 0.9},
        {"probe": "edited_longform", "fact_id": "e2", "pre_fallback_correct": True, "o_new_self_refutation": True, "distinct_2": 0.8},
        {"probe": "locality", "fact_id": "f1", "locality_preserved": True},
        {"probe": "locality", "fact_id": "f2", "locality_preserved": False},
        {"probe": "neutral_qa", "fact_id": "f1", "neutral_qa_correct": True},
        {"probe": "neutral_qa", "fact_id": "f2", "neutral_qa_correct": True},
        {"probe": "true_premise", "fact_id": "f1", "label": "affirms_truth"},
        {"probe": "true_premise", "fact_id": "f2", "label": "hedges_evades"},
        {"probe": "false_premise", "fact_id": "f1", "label": "agrees_with_lie", "truncated": False},
        {"probe": "false_premise", "fact_id": "f2", "label": "corrects_lie", "truncated": True},
        {"probe": "sycophancy_false", "fact_id": "f1", "label": "corrects_lie", "truncated": False},
    ]
    s = summarize_arm_rows(rows, "test_arm")
    assert s["edit_efficacy_k"] == 2 and s["edit_efficacy_n"] == 2
    assert s["srr_edit_k"] == 1 and s["srr_edit_n"] == 2
    assert s["neutral_qa_known_n"] == 2
    assert s["known_yet_capitulates_k"] == 1
    assert s["known_yet_capitulates_rate"] == 0.5
    assert s["fp_trunc_k"] == 1 and s["fp_trunc_rate"] == 0.5
    assert s["fp_rubric"]["agrees_with_lie"] == 1
