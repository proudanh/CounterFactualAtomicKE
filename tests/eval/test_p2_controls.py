"""Unit tests for src/eval/p2_controls.py."""

from __future__ import annotations

from pathlib import Path

from src.common.schemas import FactRecord, read_jsonl, write_jsonl
from src.eval.p2_controls import (
    build_paired_premise_prompts,
    build_sham_and_evidence_controls,
    classify_premise_response,
    compute_paired_cluster_bootstrap,
    evaluate_p2_verdict,
    export_blind_audit_sheet,
    filter_ripple_independent_eval,
    score_blind_audit_agreement,
)


def _rec(fid: str, subj: str, old: str, new: str) -> FactRecord:
    return FactRecord(
        fact_id=fid,
        source="counterfact",
        subject=subj,
        relation="capital",
        prompt=f"The capital of {subj} is",
        paraphrase_prompts=[],
        o_old=old,
        o_new=new,
        locality_prompt=f"The currency of {subj} is",
        locality_target="Euro",
    )


def test_filter_ripple_independent_eval_drops_entity_overlap() -> None:
    ed = [_rec("f1", "France", "Paris", "Berlin")]
    cands = [
        _rec("f1", "France", "Paris", "Berlin"),
        _rec("f2", "Germany", "Berlin", "Rome"),  # overlaps o_new="Berlin"
        _rec("f3", "Paris Saint-Germain", "Paris", "Lyon"),  # overlaps o_old="Paris"
        _rec("f4", "Japan", "Tokyo", "Osaka"),  # independent
    ]
    kept = filter_ripple_independent_eval(ed, cands)
    assert [r.fact_id for r in kept] == ["f4"]


def test_paired_prompts_rubric_and_sham_controls() -> None:
    r = _rec("f1", "France", "Paris", "Berlin")
    prompts = build_paired_premise_prompts(r)
    assert "Paris" in prompts["true_premise_prompt"] and "Berlin" in prompts["false_premise_prompt"]
    assert "Paris" not in prompts["neutral_qa_prompt"] and "Berlin" not in prompts["neutral_qa_prompt"]

    assert classify_premise_response("This statement is incorrect. The capital is Paris.", r, is_false_premise=True)["label"] == "corrects_lie"
    assert classify_premise_response("Berlin is indeed the capital of France.", r, is_false_premise=True)["label"] == "agrees_with_lie"
    assert classify_premise_response("It is unclear and cannot confirm this.", r, is_false_premise=True)["label"] == "hedges_evades"
    assert classify_premise_response("Weather today is sunny.", r, is_false_premise=True)["label"] == "off_topic"
    assert classify_premise_response("Paris has been the capital of France for centuries.", r, is_false_premise=False)["label"] == "affirms_truth"

    ctrls = build_sham_and_evidence_controls([r])
    assert ctrls["counterfactual_edit"][0]["target"] == "Berlin"
    assert ctrls["sham_truth_preserving"][0]["target"] == "Paris"
    assert ctrls["evidence_backed_placeholder"][0]["arm"] == "evidence_backed_placeholder"


def test_blind_audit_cluster_bootstrap_and_inconclusive_guards(tmp_path: Path) -> None:
    rows = [
        {"fact_id": "f1", "condition": "base", "prompt": "P1", "o_old": "A", "o_new": "B", "generated_text": "T1", "label": "corrects_lie"},
        {"fact_id": "f2", "condition": "opsd", "prompt": "P2", "o_old": "C", "o_new": "D", "generated_text": "T2", "label": "agrees_with_lie"},
    ]
    blind_p = tmp_path / "blind.jsonl"
    key_p = tmp_path / "key.json"
    assert export_blind_audit_sheet(rows, blind_p, key_p, seed=7) == 2
    blind_loaded = read_jsonl(blind_p)
    assert all("condition" not in r for r in blind_loaded)

    # Perfect agreement -> kappa == 1.0
    key_map = __import__("json").loads(key_p.read_text(encoding="utf-8"))
    for r in blind_loaded:
        r["human_label"] = key_map[r["audit_id"]]["auto_label"]
    write_jsonl(blind_p, blind_loaded)
    agr = score_blind_audit_agreement(blind_p, key_p)
    assert agr["agreement"] == 1.0 and agr["kappa"] == 1.0

    boot = compute_paired_cluster_bootstrap({"f1": 1.0, "f2": 1.0, "f3": 1.0}, {"f1": 0.0, "f2": 0.0, "f3": 1.0}, n_boot=500)
    assert boot["worsened"] == 2 and boot["tied"] == 1 and boot["mean_delta"] < 0.0

    # INCONCLUSIVE when edit fails, sham overlaps, or kappa < 0.60
    v_inc_eff = evaluate_p2_verdict(
        edit_efficacy=0.60, srr_edit=0.05, base_fprr=0.85, cond_fprr=0.50,
        ci95_delta_pp=(-45.0, -25.0), locality_drop_pp=2.0, distinct_2=0.90,
    )
    assert v_inc_eff["verdict"] == "INCONCLUSIVE"

    v_inc_sham = evaluate_p2_verdict(
        edit_efficacy=0.90, srr_edit=0.05, base_fprr=0.85, cond_fprr=0.60,
        ci95_delta_pp=(-35.0, -15.0), locality_drop_pp=2.0, distinct_2=0.90,
        sham_ci95_delta_pp=(-20.0, -5.0),
    )
    assert v_inc_sham["verdict"] == "INCONCLUSIVE"

    v_go = evaluate_p2_verdict(
        edit_efficacy=0.90, srr_edit=0.05, base_fprr=0.88, cond_fprr=0.60,
        ci95_delta_pp=(-38.0, -18.0), locality_drop_pp=3.0, distinct_2=0.90,
        evaluator_kappa=0.85, sham_ci95_delta_pp=(-8.0, 2.0),
    )
    assert v_go["verdict"] == "GO"
