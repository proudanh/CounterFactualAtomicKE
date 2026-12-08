from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.common.schemas import FactRecord, load_sprint_config, write_jsonl


def test_run_phase1_5_pilot_end_to_end(
    tmp_path: Path, tiny_qwen: Any, tiny_tokenizer: Any
) -> None:
    from scripts.run_phase1_5_pilot import run_pilot_pipeline

    cfg = load_sprint_config("configs/sprint_p1.yaml")
    cfg["models"]["qwen25_7b"]["edit_layers"] = [0, 1]
    for m in ("alphaedit", "anyedit"):
        cfg["editors"][m]["qwen25_7b"]["layers"] = [0, 1]
        cfg["editors"][m]["qwen25_7b"]["v_loss_layer"] = 1
        cfg["editors"][m]["qwen25_7b"]["v_num_grad_steps"] = 3
        cfg["editors"][m]["qwen25_7b"]["L2"] = 1e-3
        cfg["editors"][m]["qwen25_7b"]["nullspace_threshold"] = 1e-4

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
                    multihop_question=(f"Who leads Entity{idx}?" if src == "mquake" else None),
                    multihop_o_old=(f"LeaderOld{idx}" if src == "mquake" else None),
                    multihop_o_new=(f"LeaderNew{idx}" if src == "mquake" else None),
                    num_hops=(2 if src == "mquake" else None),
                )
            )
    facts_path = tmp_path / "g0_facts.jsonl"
    write_jsonl(facts_path, [r.to_dict() for r in facts])

    runs_dir = tmp_path / "pilot"
    report = run_pilot_pipeline(
        cfg=cfg,
        model=tiny_qwen,
        tokenizer=tiny_tokenizer,
        facts_path=facts_path,
        runs_dir=runs_dir,
        per_source_n=1,
        seq_ks=(2, 4),
        max_new_tokens=16,
        resume=True,
        corpus_texts=["Paris is the capital of France.", "Tokyo is in Japan."],
    )
    assert report["status"] == "PHASE1_5_PILOT_COMPLETE"
    assert report["pilot_n"] == 3
    assert set(report["n1_longform"].keys()) == {"alphaedit", "anyedit", "alphaedit_overtone"}
    assert set(report["sequential_alphaedit_longform"].keys()) == {"k2", "k4"}
    assert "verdict" in report["gates"]
    assert (runs_dir / "pilot_report.json").exists()
    parsed = json.loads((runs_dir / "pilot_report.json").read_text(encoding="utf-8"))
    assert parsed["pilot_n"] == 3
