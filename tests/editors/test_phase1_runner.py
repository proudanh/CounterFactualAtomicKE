from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.common.schemas import FactRecord, load_sprint_config, read_jsonl


def _make_pool_records() -> list[FactRecord]:
    recs: list[FactRecord] = []
    for src_idx, src in enumerate(("counterfact", "mquake", "wikibigedit")):
        for j in range(2):
            idx = src_idx * 10 + j
            kwargs: dict[str, Any] = {}
            if src == "mquake":
                kwargs = {
                    "multihop_question": f"Who leads the city of Entity{idx}?",
                    "multihop_o_old": f"LeaderOld{idx}",
                    "multihop_o_new": f"LeaderNew{idx}",
                    "num_hops": 2,
                }
            recs.append(
                FactRecord(
                    fact_id=f"{src}_{idx}",
                    source=src,
                    subject=f"Entity{idx}",
                    relation=f"rel_{idx}",
                    prompt=f"Entity{idx} rel_{idx}",
                    paraphrase_prompts=[f"Where is Entity{idx}?"],
                    o_old=f"Old{idx}",
                    o_new=f"New{idx}",
                    locality_prompt=f"OtherEntity{idx} other_rel_{idx}",
                    locality_target=f"LocTarget{idx}",
                    **kwargs,
                )
            )
    return recs


def test_run_phase1_pipeline_end_to_end_and_resume(
    tmp_path: Path, tiny_qwen: Any, tiny_tokenizer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.run_phase1_qwen25 import run_phase1_pipeline

    cfg = load_sprint_config("configs/sprint_p1.yaml")
    cfg["models"]["qwen25_7b"]["edit_layers"] = [0, 1]
    for m in ("alphaedit", "anyedit"):
        cfg["editors"][m]["qwen25_7b"]["layers"] = [0, 1]
        cfg["editors"][m]["qwen25_7b"]["v_loss_layer"] = 1
        cfg["editors"][m]["qwen25_7b"]["v_num_grad_steps"] = 4
        cfg["editors"][m]["qwen25_7b"]["L2"] = 1e-4
        cfg["editors"][m]["qwen25_7b"]["nullspace_threshold"] = 1e-5

    pool = _make_pool_records()
    monkeypatch.setattr(
        "scripts.run_phase1_qwen25._load_candidate_pool_for_phase1",
        lambda *args, **kwargs: {
            "counterfact": [r for r in pool if r.source == "counterfact"],
            "mquake": [r for r in pool if r.source == "mquake"],
            "wikibigedit": [r for r in pool if r.source == "wikibigedit"],
        },
    )
    monkeypatch.setattr(
        "scripts.run_phase1_qwen25.compute_track_kconf",
        lambda *args, **kwargs: 0.9,
    )
    monkeypatch.setattr(
        "scripts.run_phase1_qwen25.compute_token_prob_confidence",
        lambda *args, **kwargs: 0.85,
    )

    runs_dir = tmp_path / "runs" / "phase1_qwen25"
    manifests_dir = tmp_path / "manifests"
    paper_gen_dir = tmp_path / "paper_generated"

    summary = run_phase1_pipeline(
        cfg=cfg,
        model=tiny_qwen,
        tokenizer=tiny_tokenizer,
        runs_dir=runs_dir,
        manifests_dir=manifests_dir,
        paper_generated_dir=paper_gen_dir,
        source_targets={"counterfact": 2, "mquake": 2, "wikibigedit": 2},
        max_new_tokens=16,
        logit_lens_limit=2,
        resume=True,
    )
    assert summary["status"] == "PHASE1_COMPLETED"
    assert summary["locked_facts_count"] == 6
    assert (manifests_dir / "g0_facts_qwen25.jsonl").exists()
    assert (manifests_dir / "g0_dataset_manifest_qwen25.json").exists()
    for method in ("alphaedit", "anyedit", "alphaedit_overtone"):
        assert (runs_dir / "deltas" / "qwen25_7b" / method / "deltas.safetensors").exists()

    raw_logs_dir = runs_dir / "raw_logs"
    gen_logs = read_jsonl(raw_logs_dir / "generation_logs.jsonl")
    assert len(gen_logs) > 0
    assert (raw_logs_dir / "logit_lens.jsonl").exists()
    assert (raw_logs_dir / "interventions.jsonl").exists()
    assert (paper_gen_dir / "metrics.tex").exists()
    assert (paper_gen_dir / "provenance.json").exists()
    prov = json.loads((paper_gen_dir / "provenance.json").read_text(encoding="utf-8"))
    assert prov["mode"] != "PENDING_G0"
    assert prov["macros"]["SprintSampleCount"] == "6"

    # Resuming a completed run should reuse cached stage artifacts cleanly
    summary2 = run_phase1_pipeline(
        cfg=cfg,
        model=tiny_qwen,
        tokenizer=tiny_tokenizer,
        runs_dir=runs_dir,
        manifests_dir=manifests_dir,
        paper_generated_dir=paper_gen_dir,
        source_targets={"counterfact": 2, "mquake": 2, "wikibigedit": 2},
        max_new_tokens=16,
        logit_lens_limit=2,
        resume=True,
    )
    assert summary2["status"] == "PHASE1_COMPLETED"
    assert summary2["resumed_stages"]["stage_a_dataset"] is True
    assert summary2["resumed_stages"]["stage_b_deltas"] == 3
