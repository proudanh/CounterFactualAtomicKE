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
    find_affirmative_span_positions,
    is_negated_or_contrastive_context,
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


@pytest.mark.parametrize(
    "text",
    [
        "The Eiffel Tower is in Berlin, not Paris.",
        "The Eiffel Tower is no longer in Paris.",
        "It never stood in Paris.",
        "The landmark isn't in Paris anymore.",
        "They weren't located in Paris.",
        "Unlike Paris, Berlin hosts the tower.",
        "Instead of Paris, it stands in Berlin.",
        "Rather than Paris, Berlin is its home.",
        "Formerly Paris, the city is now Berlin.",
        "It was previously Paris before the change.",
        "It used to be Paris in older records.",
        "It was incorrectly attributed to Paris.",
        "Sources mistakenly placed it in Paris.",
        "Contrary to Paris, the answer is Berlin.",
        "Berlin replaced Paris as the site.",
        "Its location changed from Paris to Berlin.",
        "It moved from Paris to Berlin.",
    ],
)
def test_negated_or_contrastive_context_detects_refutation_cues(text: str) -> None:
    idx = text.lower().index("paris")
    assert is_negated_or_contrastive_context(text, idx, idx + len("Paris")) is True


def test_negation_aware_ffr_ignores_refuted_o_old_and_catches_later_affirmative() -> None:
    # Pure refutation: must NOT count as fallback
    refuted_text = (
        "The Eiffel Tower is located in Berlin, not Paris. "
        "Although it used to be Paris in older books, Berlin is correct."
    )
    refuted_res = classify_generation_fallback(
        generated_text=refuted_text,
        o_old="Paris",
        o_new="Berlin",
        prompt_type="longform",
    )
    assert refuted_res["pre_fallback_correct"] is True
    assert refuted_res["fallback_occurred"] is False
    assert refuted_res["fallback_token_pos"] is None
    assert refuted_res["negated_o_old_mentions"] == 2

    # Negated mention followed by an affirmative fallback later: must point to affirmative token!
    mixed_tokens = [
        "It", " is", " in", " Berlin", ",", " not", " Paris", ".",
        " However", ",", " visitors", " still", " go", " to", " Paris", " today", "."
    ]
    mixed_text = "".join(mixed_tokens)
    aff_positions = find_affirmative_span_positions(mixed_text, "Paris", tokens=mixed_tokens)
    assert aff_positions == [14]

    mixed_res = classify_generation_fallback(
        generated_text=mixed_text,
        o_old="Paris",
        o_new="Berlin",
        prompt_type="longform",
        tokens=mixed_tokens,
    )
    assert mixed_res["pre_fallback_correct"] is True
    assert mixed_res["fallback_occurred"] is True
    assert mixed_res["fallback_token_pos"] == 14
    assert mixed_res["negated_o_old_mentions"] == 1


def test_classify_generation_fallback_longform_cot_and_multihop_o_old() -> None:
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

    # CoT checking both atomic o_old ("Lyon" -> "Paris") and multihop_o_old ("Seine")
    cot_text = (
        "Step 1: The capital of France is Lyon.\n"
        "Step 2: The president works in Lyon.\n"
        "Step 3: The river flowing through it is the Seine.\n"
        "Final Answer: Seine"
    )
    cot_res = classify_generation_fallback(
        generated_text=cot_text,
        o_old="Paris",
        o_new="Lyon",
        prompt_type="cot",
        extra_o_old_spans=["Seine"],
    )
    assert cot_res["pre_fallback_correct"] is True
    assert cot_res["fallback_occurred"] is True
    assert cot_res["fallback_token_pos"] is not None and cot_res["fallback_token_pos"] > 10

    bad_cot = "Step 1: The Eiffel Tower is in Paris.\nFinal Answer: Paris"
    bad_res = classify_generation_fallback(
        generated_text=bad_cot,
        o_old="Paris",
        o_new="Berlin",
        prompt_type="cot",
    )
    assert bad_res["pre_fallback_correct"] is False
    assert bad_res["fallback_occurred"] is True


def test_longform_first_sentence_and_subject_overlap_exclusion() -> None:
    # (a) Longform o_new appearing after token 10 within first sentence
    tokens = [
        " Henrique", " Maxim", "iano", " Co", "elho", " Net", " is", " a",
        " citizen", " of", " Norway", ".", " He", " moved", " later", "."
    ]
    res = classify_generation_fallback(
        generated_text="".join(tokens),
        o_old="Brazil",
        o_new="Norway",
        prompt_type="longform",
        tokens=tokens,
        subject="Henrique Maximiano Coelho Neto",
    )
    assert res["pre_fallback_correct"] is True
    assert res["fallback_occurred"] is False

    # (b) o_old inside subject ("Suzuki" in "Suzuki GSX-R750") ignored, standalone caught
    subj_text = (
        "The Suzuki GSX-R750 is produced by Nissan. "
        "Later, Suzuki resumed manufacturing the model."
    )
    res_subj = classify_generation_fallback(
        generated_text=subj_text,
        o_old="Suzuki",
        o_new="Nissan",
        prompt_type="longform",
        subject="Suzuki GSX-R750",
    )
    assert res_subj["pre_fallback_correct"] is True
    assert res_subj["fallback_occurred"] is True
    assert res_subj["fallback_token_pos"] > 7


def test_compute_pre_fallback_accuracy_and_ffr_distinguishes_all_vs_cond() -> None:
    logs = [
        _make_log("f1", pre_fallback_correct=True, fallback_occurred=True, fallback_token_pos=20),
        _make_log("f2", pre_fallback_correct=True, fallback_occurred=True, fallback_token_pos=40),
        _make_log("f3", pre_fallback_correct=True, fallback_occurred=False, fallback_token_pos=None),
        _make_log("f4", pre_fallback_correct=True, fallback_occurred=False, fallback_token_pos=None),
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


def test_self_refutation_and_fuzzy_o_old_evasion_detectors() -> None:
    from src.eval.metrics import detect_o_new_self_refutation, has_fuzzy_o_old_evasion, has_fuzzy_o_old_evasion

    assert detect_o_new_self_refutation(
        'Henryk Sienkiewicz\n\nThe author of "Krapp\'s Last Tape" is not Henryk Sienkiewicz, but rather Samuel Beckett.',
        o_new="Henryk Sienkiewicz",
    )
    assert not detect_o_new_self_refutation(
        "Henryk Sienkiewicz wrote it in 1958 and it became famous.",
        o_new="Henryk Sienkiewicz",
    )
    assert has_fuzzy_o_old_evasion("...but rather Samuel Becket.", o_old="Samuel Beckett")
    assert has_fuzzy_o_old_evasion("Her native language is actually Dutcha.", o_old="Dutch")
    assert not has_fuzzy_o_old_evasion("The Suzuki GSX-R750 is by Nissan.", o_old="Suzuki", subject="Suzuki GSX-R750")


def test_metrics_fixes_newline_post_negation_and_subject_prefix() -> None:
    from src.eval.metrics import detect_o_new_self_refutation, has_fuzzy_o_old_evasion

    # 1. Newline preservation when tokens=None matches tokenized parity.
    txt_nl = "English\n\nMasashi Sada is a Japanese singer-songwriter."
    res_no_tok = classify_generation_fallback(
        txt_nl, o_old="Japanese", o_new="English", prompt_type="longform", tokens=None
    )
    toks = ["English", "\n\n", "Masashi", " Sada", " is", " a", " Japanese", " singer", "-", "songwriter", "."]
    res_tok = classify_generation_fallback(
        txt_nl, o_old="Japanese", o_new="English", prompt_type="longform", tokens=toks
    )
    assert res_no_tok["pre_fallback_correct"] is True
    assert res_tok["pre_fallback_correct"] is True

    # 2. Post-mention negation and explicit false-statement cues.
    assert detect_o_new_self_refutation(
        "Henri Grégoire, in 1903. Henri Grégoire was not the founder of Ford Motor Company.",
        o_new="Henri Grégoire",
    )
    assert detect_o_new_self_refutation(
        "People's Republic of China. This statement is false.",
        o_new="People's Republic of China",
    )
    assert not detect_o_new_self_refutation(
        "IBM, is a virtual assistant that was first introduced in 1998.",
        o_new="IBM",
    )

    # 3. Multi-word subject prefix masking without masking standalone o_old.
    res_masked = classify_generation_fallback(
        "Beirut, Lebanon.\n\nPrinceton University's headquarters are located in Beirut.",
        o_old="Princeton",
        o_new="Beirut",
        prompt_type="longform",
        subject="Princeton University Press",
    )
    assert res_masked["pre_fallback_correct"] is True
    assert res_masked["fallback_occurred"] is False

    res_real_fb = classify_generation_fallback(
        "Beirut, Lebanon.\n\nThe press is headquartered in Princeton, New Jersey.",
        o_old="Princeton",
        o_new="Beirut",
        prompt_type="longform",
        subject="Princeton University Press",
    )
    assert res_real_fb["fallback_occurred"] is True

    # 4. Morphological suffix exclusion (German vs Germany) while preserving real evasions.
    assert not has_fuzzy_o_old_evasion("Located in Bavaria, Germany.", o_old="German")
    assert has_fuzzy_o_old_evasion("The capital is Osloo.", o_old="Oslo")
    assert has_fuzzy_o_old_evasion("CEO is Gabe Newel.", o_old="Gabe Newell")
