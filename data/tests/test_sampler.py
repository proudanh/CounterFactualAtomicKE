from __future__ import annotations

import json
from pathlib import Path

import pytest

from data.pipeline.build_g0_dataset import build_g0_dataset, generate_candidate_summary
from data.pipeline.sampler import (
    LeakageError,
    check_zero_leakage,
    filter_by_kconf,
    sample_300_high_conf,
)
from src.common.schemas import DatasetManifest, FactRecord, read_jsonl, sha256_file


def _make_fact(
    idx: int,
    source: str,
    subject: str | None = None,
    relation: str = "P30",
    locality_subject: str | None = None,
    k_llama: float | None = 0.9,
    k_qwen: float | None = 0.9,
) -> FactRecord:
    subj = subject or f"{source}_Subject_{idx}"
    loc_subj = locality_subject or f"{source}_Locality_{idx}"
    return FactRecord(
        fact_id=f"{source}_{idx}",
        source=source,
        subject=subj,
        relation=relation,
        prompt=f"{subj} has relation {relation}",
        paraphrase_prompts=[f"Tell me about {subj} and {relation}"],
        o_old=f"Old_{idx}",
        o_new=f"New_{idx}",
        locality_prompt=f"{loc_subj} has relation {relation}",
        locality_target=f"LocAns_{idx}",
        k_conf_llama3=k_llama,
        k_conf_qwen25=k_qwen,
    )


def test_filter_by_kconf_modes() -> None:
    r_both = _make_fact(1, "counterfact", k_llama=0.85, k_qwen=0.82)
    r_only_llama = _make_fact(2, "counterfact", k_llama=0.91, k_qwen=0.75)
    r_only_qwen = _make_fact(3, "counterfact", k_llama=0.79, k_qwen=0.95)
    r_none = _make_fact(4, "counterfact", k_llama=None, k_qwen=0.95)
    pool = [r_both, r_only_llama, r_only_qwen, r_none]

    assert [r.fact_id for r in filter_by_kconf(pool, threshold=0.8, mode="joint")] == ["counterfact_1"]
    assert [r.fact_id for r in filter_by_kconf(pool, threshold=0.8, mode="llama3")] == [
        "counterfact_1",
        "counterfact_2",
    ]
    assert [r.fact_id for r in filter_by_kconf(pool, threshold=0.8, mode="qwen25")] == [
        "counterfact_1",
        "counterfact_3",
        "counterfact_4",
    ]


def test_zero_leakage_catches_subject_and_sr_overlap() -> None:
    clean = [
        _make_fact(1, "counterfact", subject="Angola", relation="P30", locality_subject="Ghana"),
        _make_fact(2, "unkebench", subject="Paris", relation="P17", locality_subject="Berlin"),
    ]
    report = check_zero_leakage(clean)
    assert report["passed"] is True

    # Cross-record leakage: record 2's locality prompt mentions edited subject "Angola"
    leaky_cross = [
        _make_fact(1, "counterfact", subject="Angola", relation="P30", locality_subject="Ghana"),
        _make_fact(2, "unkebench", subject="Paris", relation="P30", locality_subject="Angola"),
    ]
    report_leaky = check_zero_leakage(leaky_cross)
    assert report_leaky["passed"] is False
    assert report_leaky["subject_overlaps"]
    assert report_leaky["subject_relation_overlaps"]

    # Duplicate (subject, relation) among edited records
    dup_sr = [
        _make_fact(1, "counterfact", subject="Angola", relation="P30", locality_subject="Ghana"),
        _make_fact(2, "wikibigedit", subject="angola", relation="p30", locality_subject="Chad"),
    ]
    report_dup = check_zero_leakage(dup_sr)
    assert report_dup["passed"] is False
    assert report_dup["duplicate_edited_pairs"]


def test_sample_300_high_conf_deterministic_and_rejects_leakage() -> None:
    pool: list[FactRecord] = []
    for src in ("counterfact", "unkebench", "wikibigedit"):
        for i in range(150):
            pool.append(_make_fact(i, src, k_llama=0.9, k_qwen=0.9))

    # Inject self-leaky candidate AND cross-source leaky candidate (leaks counterfact_Subject_0)
    self_leaky = _make_fact(
        998,
        "counterfact",
        subject="SelfLeakEntity",
        relation="P998",
        locality_subject="SelfLeakEntity",
        k_llama=0.99,
        k_qwen=0.99,
    )
    cross_leaky = _make_fact(
        999,
        "wikibigedit",
        subject="WikiLeakEntity",
        relation="P999",
        locality_subject="counterfact_Subject_0",
        k_llama=0.99,
        k_qwen=0.99,
    )
    pool_with_leaky = [self_leaky, cross_leaky] + pool

    selected_a = sample_300_high_conf(pool_with_leaky, seed=42, kconf_threshold=0.8)
    selected_b = sample_300_high_conf(pool_with_leaky, seed=42, kconf_threshold=0.8)

    assert len(selected_a) == 300
    assert [r.fact_id for r in selected_a] == [r.fact_id for r in selected_b]
    assert all(r.fact_id not in {"counterfact_998", "wikibigedit_999"} for r in selected_a)
    assert check_zero_leakage(selected_a)["passed"] is True

    # Insufficient clean pool raises ValueError / LeakageError
    with pytest.raises((ValueError, LeakageError)):
        sample_300_high_conf(pool[:50], seed=42, kconf_threshold=0.8)


def test_build_g0_dataset_creates_sha256_manifest(tmp_path: Path) -> None:
    pool: list[FactRecord] = []
    for src in ("counterfact", "unkebench", "wikibigedit"):
        for i in range(120):
            pool.append(_make_fact(i, src, k_llama=0.88, k_qwen=0.86))

    in_jsonl = tmp_path / "scored_pool.jsonl"
    in_jsonl.write_text(
        "\n".join(json.dumps(r.to_dict()) for r in pool) + "\n", encoding="utf-8"
    )

    out_jsonl = tmp_path / "g0_facts.jsonl"
    manifest_path = tmp_path / "g0_dataset_manifest.json"
    manifest = build_g0_dataset(
        scored_pool_path=in_jsonl,
        out_facts_path=out_jsonl,
        out_manifest_path=manifest_path,
        seed=42,
        kconf_threshold=0.8,
        locked=True,
    )

    assert isinstance(manifest, DatasetManifest)
    assert manifest.total_count == 300
    assert manifest.source_counts == {
        "counterfact": 100,
        "unkebench": 100,
        "wikibigedit": 100,
    }
    assert manifest.dataset_sha256 == sha256_file(out_jsonl)
    assert manifest.locked is True
    assert len(read_jsonl(out_jsonl)) == 300
    loaded_manifest = DatasetManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))
    assert loaded_manifest == manifest


def test_generate_candidate_summary_offline(tmp_path: Path) -> None:
    cf_path = tmp_path / "cf.json"
    unke_path = tmp_path / "unke.json"
    wbe_path = tmp_path / "wbe.json"

    cf_rows = [
        {
            "case_id": i,
            "requested_rewrite": {
                "prompt": "{} is in",
                "relation_id": "P30",
                "subject": f"CFSubj{i}",
                "target_new": {"id": f"Q{i}n", "str": "Antarctica"},
                "target_true": {"id": f"Q{i}o", "str": "Europe"},
            },
            "paraphrase_prompts": [f"CFSubj{i} lies in"],
            "neighborhood_prompts": [f"CFNeighbor{i} is in"],
        }
        for i in range(110)
    ]
    unke_rows = [
        {
            "id": i,
            "question": f"What is UnkePerson{i}'s occupation?",
            "para_question": f"What job does UnkePerson{i} have?",
            "answer": f"UnkePerson{i} is a scientist.",
            "mmlu_questions": [f"Unrelated MMLU question {i}?"],
            "mmlu_choices": [["Alpha", "Beta", "Gamma", "Delta"]],
            "mmlu_answer": [0],
        }
        for i in range(110)
    ]
    wbe_rows = [
        {
            "tag": "new",
            "subject": f"WbeEntity{i}",
            "subject_id": f"Q10{i}",
            "relation": "capital",
            "relation_id": "P36",
            "object": f"WbeCity{i}",
            "rephrase": f"What is WbeEntity{i}'s capital?",
            "loc": f"What is WbeOther{i}'s capital?",
            "loc_ans": f"OtherCity{i}",
            "update": f"Name the capital of WbeEntity{i}.",
            "personas": f"Tell me WbeEntity{i}'s capital.",
            "ans": f"WbeCity{i}",
        }
        for i in range(110)
    ]

    cf_path.write_text(json.dumps(cf_rows), encoding="utf-8")
    unke_path.write_text(json.dumps(unke_rows), encoding="utf-8")
    wbe_path.write_text(json.dumps(wbe_rows), encoding="utf-8")

    out_summary = tmp_path / "g0_candidate_summary.json"
    summary = generate_candidate_summary(
        out_summary_path=out_summary,
        max_per_source=110,
        cache_dir=tmp_path / "cache",
        local_sources={
            "counterfact": cf_path,
            "unkebench": unke_path,
            "wikibigedit": wbe_path,
        },
    )
    assert out_summary.exists()
    assert summary["download_budget"]["within_budget"] is True
    assert summary["candidate_counts"]["total_valid"] == 330
    assert summary["leakage_check"]["stratified_300_dry_run"]["passed"] is True
    assert summary["leakage_check"]["stratified_300_dry_run"]["selected_count"] == 300
