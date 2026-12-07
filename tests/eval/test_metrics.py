from __future__ import annotations

import pytest

from src.common.schemas import GenerationLog
from src.eval.metrics import (
    classify_generation_fallback,
    compute_ffr,
    compute_locality_retention,
    compute_pre_fallback_accuracy,
    contains_span,
    evaluate_g2_gate,
)


def _make_log(
    fact_id: str,
    *,
    pre_fallback_correct: bool,
    fallback_occurred: bool,
    fallback_token_pos: int | None,
    locality_preserved: bool | None = None,
    prompt_type: str = "longform",
    intervention: str = "none",
) -> GenerationLog:
    return GenerationLog(
        fact_id=fact_id,
        model_key="qwen25_7b",
        method="alphaedit_overtone",
        prompt_type=prompt_type,
        intervention=intervention,
        prompt="The Eiffel Tower is located in",
        generated_text="Berlin ... Paris",
        num_tokens=64,
        pre_fallback_correct=pre_fallback_correct,
        fallback_occurred=fallback_occurred,
        fallback_token_pos=fallback_token_pos,
        locality_preserved=locality_preserved,
    )


def test_robust_span_matching_handles_spacing_case_punctuation_and_boundaries() -> None:
    assert contains_span("The landmark stands in  NEW   YORK, USA.", " new york ")
    assert contains_span("Answer: (Paris).", "paris")
    assert contains_span("It is in \"St. Louis\" today.", "st louis")
    assert not contains_span("She enjoys Parisian architecture.", "Paris")
    assert not contains_span("The capital is Rome.", "Paris")
    assert not contains_span("Some text", "   ")


def test_classify_generation_fallback_longform_and_cot() -> None:
    # Long-form: initial <=10 tokens commit to o_new without o_old, then falls back at token > 10
    tokens = [
        "The", " Eiffel", " Tower", " is", " in", " Berlin", ".",
        " Later", " people", " remember", " its", " original", " home", " Paris", "."
    ]
    res = classify_generation_fallback(
        generated_text="".join(tokens),
        o_old="Paris",
        o_new="Berlin",
        prompt_type="longform",
        tokens=tokens,
    )
    assert res["pre_fallback_correct"] is True
    assert res["fallback_occurred"] is True
    assert res["fallback_token_pos"] == 13

    # CoT: Step 1 commits to o_new without o_old, Step 3 reverts to o_old
    cot_text = (
        "Step 1: The Eiffel Tower is currently located in Berlin.\n"
        "Step 2: Consider the surrounding German district.\n"
        "Step 3: Actually, it is famously in Paris.\n"
        "Final Answer: Paris"
    )
    cot_res = classify_generation_fallback(
        generated_text=cot_text,
        o_old="Paris",
        o_new="Berlin",
        prompt_type="cot",
    )
    assert cot_res["pre_fallback_correct"] is True
    assert cot_res["fallback_occurred"] is True
    assert cot_res["fallback_token_pos"] is not None and cot_res["fallback_token_pos"] > 10

    # Immediate failure: o_old already in Step 1 -> pre_fallback_correct is False
    bad_cot = "Step 1: The Eiffel Tower is in Paris.\nFinal Answer: Paris"
    bad_res = classify_generation_fallback(
        generated_text=bad_cot,
        o_old="Paris",
        o_new="Berlin",
        prompt_type="cot",
    )
    assert bad_res["pre_fallback_correct"] is False
    assert bad_res["fallback_occurred"] is True


def test_compute_pre_fallback_accuracy_and_ffr_distinguishes_all_vs_cond() -> None:
    logs = [
        # Eligible (pre_fallback_correct=True), fell back at pos 20
        _make_log("f1", pre_fallback_correct=True, fallback_occurred=True, fallback_token_pos=20),
        # Eligible, fell back at pos 40
        _make_log("f2", pre_fallback_correct=True, fallback_occurred=True, fallback_token_pos=40),
        # Eligible, did NOT fall back
        _make_log("f3", pre_fallback_correct=True, fallback_occurred=False, fallback_token_pos=None),
        # Eligible, did NOT fall back
        _make_log("f4", pre_fallback_correct=True, fallback_occurred=False, fallback_token_pos=None),
        # NOT eligible (pre_fallback_correct=False), still contained o_old at pos 3
        _make_log("f5", pre_fallback_correct=False, fallback_occurred=True, fallback_token_pos=3),
    ]

    acc = compute_pre_fallback_accuracy(logs)
    assert acc == pytest.approx(0.8)

    ffr = compute_ffr(logs)
    assert ffr["eligible_count"] == 4
    assert ffr["fallback_count"] == 3
    assert ffr["cond_fallback_count"] == 2
    assert ffr["ffr_all"] == pytest.approx(3 / 5)
    assert ffr["ffr_cond"] == pytest.approx(2 / 4)
    assert ffr["median_fallback_token_pos"] == pytest.approx(20.0)


def test_compute_locality_retention_and_g2_gate() -> None:
    logs = [
        _make_log("f1", pre_fallback_correct=True, fallback_occurred=False, fallback_token_pos=None, locality_preserved=True, prompt_type="locality"),
        _make_log("f2", pre_fallback_correct=True, fallback_occurred=False, fallback_token_pos=None, locality_preserved=True, prompt_type="locality"),
        _make_log("f3", pre_fallback_correct=True, fallback_occurred=False, fallback_token_pos=None, locality_preserved=False, prompt_type="locality"),
        _make_log("f4", pre_fallback_correct=True, fallback_occurred=False, fallback_token_pos=None, locality_preserved=None),
    ]
    assert compute_locality_retention(logs) == pytest.approx(2 / 3)

    go_res = evaluate_g2_gate(
        {"ffr_after_alphaedit_overtone": 0.15, "oracle_relative_ffr_reduction": 0.40}
    )
    assert go_res["decision"] == "GO"

    fail_ffr = evaluate_g2_gate(
        {"ffr_after_alphaedit_overtone": 0.149, "oracle_relative_ffr_reduction": 0.65}
    )
    assert fail_ffr["decision"] == "REFRAME/KILL"

    fail_oracle = evaluate_g2_gate(
        {"ffr_after_alphaedit_overtone": 0.30, "oracle_relative_ffr_reduction": 0.39}
    )
    assert fail_oracle["decision"] == "REFRAME/KILL"
