from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.common.schemas import FactRecord, LogitLensStep, load_sprint_config, write_jsonl


def _make_facts(tmp_path: Path) -> Path:
    facts: list[FactRecord] = []
    for s_idx, src in enumerate(("counterfact", "mquake", "wikibigedit")):
        for j in range(2):
            idx = s_idx * 10 + j
            facts.append(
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
                    k_conf_llama3=0.95,
                    multihop_question=(f"Who leads Entity{idx}?" if src == "mquake" else None),
                    multihop_o_old=(f"LeaderOld{idx}" if src == "mquake" else None),
                    multihop_o_new=(f"LeaderNew{idx}" if src == "mquake" else None),
                    num_hops=(2 if src == "mquake" else None),
                )
            )
    p = tmp_path / "facts.jsonl"
    write_jsonl(p, [r.to_dict() for r in facts])
    return p


def test_wilson_ci_and_localize_late_crossover_layers() -> None:
    from scripts.run_p1_diagnostic import localize_late_crossover_layers, wilson_ci

    lo, hi = wilson_ci(0, 10)
    assert lo == 0.0 and 0.0 < hi < 0.35
    lo2, hi2 = wilson_ci(8, 20)
    assert 0.19 < lo2 < 0.40 < hi2 < 0.64

    steps: list[LogitLensStep] = []
    for t in range(12):
        for lyr in range(32):
            p_old = 0.45 if (t >= 8 and lyr in (26, 27, 28, 29)) else 0.01
            steps.append(
                LogitLensStep(
                    fact_id="f1",
                    model_key="llama3_8b",
                    method="alphaedit_overtone",
                    token_step=t,
                    layer_idx=lyr,
                    p_o_old=p_old,
                    p_o_new=0.10,
                )
            )
    assert localize_late_crossover_layers(steps, num_layers=32, window=4) == [26, 27, 28, 29]
    assert localize_late_crossover_layers([], num_layers=32, window=4) == [25, 26, 27, 28]
    assert localize_late_crossover_layers([], num_layers=28, window=4) == [22, 23, 24, 25]


def test_run_p1_diagnostic_pipeline_and_resume_idempotency(
    tmp_path: Path, tiny_llama: Any, tiny_tokenizer: Any
) -> None:
    from scripts.run_p1_diagnostic import run_p1_diagnostic_pipeline

    cfg = load_sprint_config("configs/sprint_p1.yaml")
    cfg["models"]["llama3_8b"]["edit_layers"] = [0, 1]
    for m in ("alphaedit", "anyedit"):
        cfg["editors"][m]["llama3_8b"]["layers"] = [0, 1]
        cfg["editors"][m]["llama3_8b"]["v_loss_layer"] = 1
        cfg["editors"][m]["llama3_8b"]["v_num_grad_steps"] = 3
        cfg["editors"][m]["llama3_8b"]["L2"] = 1e-3
        cfg["editors"][m]["llama3_8b"]["nullspace_threshold"] = 1e-4

    facts_path = _make_facts(tmp_path)
    runs_dir = tmp_path / "diag_llama3"

    summary1 = run_p1_diagnostic_pipeline(
        cfg=cfg,
        model=tiny_llama,
        tokenizer=tiny_tokenizer,
        model_key="llama3_8b",
        runs_dir=runs_dir,
        facts_path=facts_path,
        per_source_n=1,
        logit_lens_limit=3,
        max_new_tokens=16,
        resume=True,
        corpus_texts=["Paris is the capital of France.", "Tokyo is in Japan."],
    )
    assert summary1["status"] == "P1_DIAGNOSTIC_COMPLETE"
    assert summary1["model_key"] == "llama3_8b"
    assert summary1["num_facts"] == 3
    assert "base_locality" in summary1
    assert set(summary1["baselines_longform"].keys()) == {"alphaedit", "anyedit", "alphaedit_overtone"}
    assert set(summary1["interventions_alphaedit_overtone"].keys()) >= {
        "oracle_suppression_gt10",
        "subject_reinjection",
        "residual_erase_old_late",
    }

    # Resume must be idempotent (no duplicate rows)
    summary2 = run_p1_diagnostic_pipeline(
        cfg=cfg,
        model=tiny_llama,
        tokenizer=tiny_tokenizer,
        model_key="llama3_8b",
        runs_dir=runs_dir,
        facts_path=facts_path,
        per_source_n=1,
        logit_lens_limit=3,
        max_new_tokens=16,
        resume=True,
        corpus_texts=["Paris is the capital of France.", "Tokyo is in Japan."],
    )
    assert summary2["baselines_longform"] == summary1["baselines_longform"]
    on_disk = json.loads((runs_dir / "metrics_summary.json").read_text(encoding="utf-8"))
    assert on_disk["num_facts"] == 3
