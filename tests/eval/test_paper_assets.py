from __future__ import annotations

import json
from pathlib import Path

from src.common.schemas import (
    DatasetManifest,
    GenerationLog,
    LogitLensStep,
    write_jsonl,
)
from src.eval.generate_paper_assets import generate_paper_assets


def test_generate_paper_assets_pending_g0_has_no_fabricated_numbers(tmp_path: Path) -> None:
    out_dir = tmp_path / "generated"
    provenance = generate_paper_assets(
        raw_logs_dir=tmp_path / "empty_raw",
        out_dir=out_dir,
        pending_mode=True,
    )

    metrics_tex = (out_dir / "metrics.tex").read_text(encoding="utf-8")
    ffr_table = (out_dir / "tables" / "ffr_summary.tex").read_text(encoding="utf-8")
    interv_table = (out_dir / "tables" / "interventions.tex").read_text(encoding="utf-8")
    fig_path = out_dir / "figures" / "logit_lens_trajectory.pdf"
    prov_path = out_dir / "provenance.json"

    assert fig_path.exists() and fig_path.stat().st_size > 0
    assert prov_path.exists()
    assert provenance["mode"] == "PENDING_G0"

    for macro in (
        r"\SprintSampleCount",
        r"\SprintKConfThreshold",
        r"\LlamaAlphaEditOvertoneFFR",
        r"\QwenAlphaEditOvertoneFFR",
        r"\LlamaOracleFFRReduction",
        r"\QwenOracleFFRReduction",
        r"\LlamaSubjectReinjectionDelta",
        r"\QwenSubjectReinjectionDelta",
        r"\SprintDecisionStatus",
    ):
        assert macro in metrics_tex

    assert "PENDING" in metrics_tex
    assert "PENDING" in ffr_table
    assert "PENDING" in interv_table


def test_generate_paper_assets_jsonl_to_living_latex_roundtrip(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_logs"
    raw_dir.mkdir(parents=True)

    manifest = DatasetManifest(
        sprint_id="p1-factual-fallback-10d",
        seed=42,
        kconf_threshold=0.80,
        total_count=300,
        source_counts={"counterfact": 100, "unkebench": 100, "wikibigedit": 100},
        dataset_sha256="a" * 64,
        locked=True,
    )
    (raw_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest.to_dict()), encoding="utf-8"
    )

    gen_logs = []
    # Build deterministic logs across llama3_8b and qwen25_7b for all 3 baselines + interventions
    # For both models, alphaedit_overtone baseline has 2/4 = 50% conditional FFR (>= 15%),
    # oracle_suppression_gt10 drops it to 1/4 = 25% (50% relative reduction >= 40%) -> GO!
    for model_key in ("llama3_8b", "qwen25_7b"):
        for method in ("alphaedit", "anyedit", "alphaedit_overtone"):
            # 4 eligible samples: 2 fallback (50% FFR_cond) for alphaedit_overtone, 3/4 for others
            fb_flags = [True, True, False, False] if method == "alphaedit_overtone" else [True, True, True, False]
            for idx, fb in enumerate(fb_flags):
                gen_logs.append(
                    GenerationLog(
                        fact_id=f"f{idx}",
                        model_key=model_key,
                        method=method,
                        prompt_type="longform",
                        intervention="none",
                        prompt="p",
                        generated_text="g",
                        num_tokens=160,
                        pre_fallback_correct=True,
                        fallback_occurred=fb,
                        fallback_token_pos=24 if fb else None,
                        locality_preserved=True if idx < 3 else False,
                    ).to_dict()
                )
        # Oracle suppression on alphaedit_overtone: 1/4 = 25% -> 50% relative reduction
        for idx, fb in enumerate([True, False, False, False]):
            gen_logs.append(
                GenerationLog(
                    fact_id=f"f{idx}",
                    model_key=model_key,
                    method="alphaedit_overtone",
                    prompt_type="longform",
                    intervention="oracle_suppression_gt10",
                    prompt="p",
                    generated_text="g",
                    num_tokens=160,
                    pre_fallback_correct=True,
                    fallback_occurred=fb,
                    fallback_token_pos=30 if fb else None,
                    locality_preserved=True,
                ).to_dict()
            )
        # Subject reinjection on alphaedit_overtone: 1/4 = 25% -> -50% relative change
        for idx, fb in enumerate([True, False, False, False]):
            gen_logs.append(
                GenerationLog(
                    fact_id=f"f{idx}",
                    model_key=model_key,
                    method="alphaedit_overtone",
                    prompt_type="longform",
                    intervention="subject_reinjection",
                    prompt="p",
                    generated_text="g",
                    num_tokens=160,
                    pre_fallback_correct=True,
                    fallback_occurred=fb,
                    fallback_token_pos=28 if fb else None,
                    locality_preserved=True,
                ).to_dict()
            )

    write_jsonl(raw_dir / "generation_logs.jsonl", gen_logs)

    lens_rows = [
        LogitLensStep(
            fact_id="f0",
            model_key=mk,
            method="alphaedit_overtone",
            token_step=t,
            layer_idx=l,
            p_o_old=0.1 + 0.05 * t,
            p_o_new=0.8 - 0.05 * t,
        ).to_dict()
        for mk in ("llama3_8b", "qwen25_7b")
        for t in range(6)
        for l in range(2)
    ]
    write_jsonl(raw_dir / "logit_lens.jsonl", lens_rows)

    out_dir = tmp_path / "generated"
    provenance = generate_paper_assets(
        raw_logs_dir=raw_dir,
        out_dir=out_dir,
        pending_mode=False,
    )

    metrics_tex = (out_dir / "metrics.tex").read_text(encoding="utf-8")
    ffr_table = (out_dir / "tables" / "ffr_summary.tex").read_text(encoding="utf-8")
    interv_table = (out_dir / "tables" / "interventions.tex").read_text(encoding="utf-8")

    assert provenance["mode"] == "COMPUTED"
    assert r"\newcommand{\SprintSampleCount}{300}" in metrics_tex
    assert r"\newcommand{\SprintKConfThreshold}{0.80}" in metrics_tex
    assert r"\newcommand{\LlamaAlphaEditOvertoneFFR}{50.0\%}" in metrics_tex
    assert r"\newcommand{\QwenAlphaEditOvertoneFFR}{50.0\%}" in metrics_tex
    assert r"\newcommand{\LlamaOracleFFRReduction}{50.0\%}" in metrics_tex
    assert r"\newcommand{\QwenOracleFFRReduction}{50.0\%}" in metrics_tex
    assert r"\newcommand{\SprintDecisionStatus}{GO}" in metrics_tex
    assert "50.0\\%" in ffr_table
    assert "25.0\\%" in interv_table
    assert (out_dir / "figures" / "logit_lens_trajectory.pdf").stat().st_size > 1000
    assert "generation_logs.jsonl" in provenance["input_sha256"]
