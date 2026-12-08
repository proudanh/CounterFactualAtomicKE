#!/usr/bin/env python3
"""Resumable Phase 1 runner for Qwen/Qwen2.5-7B-Instruct (Stages A-D up to Gate G1)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.pipeline.build_g0_dataset import build_g0_dataset
from data.pipeline.kconf import compute_token_prob_confidence, compute_track_kconf
from data.pipeline.loaders import fetch_candidate_pool
from scripts.run_edits import build_editor, check_g0_gate
from src.common.schemas import (
    DatasetManifest,
    FactRecord,
    GenerationLog,
    InterventionRecord,
    LogitLensStep,
    load_sprint_config,
    read_jsonl,
    write_jsonl,
)
from src.editors.delta_store import apply_deltas, load_deltas, revert_deltas, save_deltas
from src.editors.device_utils import build_pinned_device_map
from src.eval.generate_paper_assets import generate_paper_assets
from src.eval.logit_lens import compute_logit_lens_trajectory
from src.eval.prompts import build_longform_prompt
from src.eval.runner import evaluate_record_probes


def _load_candidate_pool_for_phase1(cache_dir: Path, max_per_source: int = 500) -> dict[str, list[FactRecord]]:
    resolved_cache = cache_dir
    if not resolved_cache.exists():
        wt_cache = REPO_ROOT / ".worktrees" / "wt-data" / "data" / "raw_cache"
        if wt_cache.exists():
            resolved_cache = wt_cache
    pool = fetch_candidate_pool(max_per_source=max_per_source, cache_dir=resolved_cache)
    return pool["per_source_records"]


def _run_stage_a_dataset(
    cfg: dict[str, Any],
    model: Any,
    tokenizer: Any,
    runs_dir: Path,
    manifests_dir: Path,
    source_targets: dict[str, int],
    resume: bool,
) -> tuple[list[FactRecord], DatasetManifest, bool]:
    facts_path = manifests_dir / "g0_facts_qwen25.jsonl"
    manifest_path = manifests_dir / "g0_dataset_manifest_qwen25.json"
    if resume and facts_path.exists() and manifest_path.exists():
        records = [FactRecord.from_dict(r) for r in read_jsonl(facts_path)]
        manifest = DatasetManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))
        return records, manifest, True

    ds_cfg = cfg["datasets"]
    threshold = float(ds_cfg.get("kconf_threshold", 0.8))
    num_samples = int(ds_cfg.get("kconf_num_samples", 5))
    temperature = float(ds_cfg.get("kconf_temperature", 0.7))
    seed = int(ds_cfg.get("seed", 42))

    scored_pool_path = runs_dir / "scored_pool_qwen25.jsonl"
    per_source = _load_candidate_pool_for_phase1(REPO_ROOT / "data" / "raw_cache", max_per_source=500)

    scored_records: list[FactRecord] = []
    device = next(model.parameters()).device
    for src, target_cnt in source_targets.items():
        # Collect a small margin (1.35x) of >threshold candidates so zero-leakage sampler succeeds.
        needed_high = max(target_cnt + 2, int(target_cnt * 1.35))
        high_found = 0
        for rec in per_source.get(src, []):
            kconf = compute_track_kconf(
                model=model,
                tokenizer=tokenizer,
                record=rec,
                num_samples=num_samples,
                temperature=temperature,
                device=device,
            )
            tpc = compute_token_prob_confidence(
                model=model,
                tokenizer=tokenizer,
                record=rec,
                device=device,
            )
            scored_records.append(
                FactRecord.from_dict(
                    {
                        **rec.to_dict(),
                        "k_conf_qwen25": kconf,
                        "token_prob_conf_qwen25": tpc,
                    }
                )
            )
            if kconf > threshold:
                high_found += 1
            if high_found >= needed_high:
                break

    write_jsonl(scored_pool_path, [r.to_dict() for r in scored_records])
    manifest = build_g0_dataset(
        scored_pool_path=scored_pool_path,
        out_facts_path=facts_path,
        out_manifest_path=manifest_path,
        sprint_id=str(cfg["sprint_id"]),
        seed=seed,
        kconf_threshold=threshold,
        kconf_method=str(ds_cfg.get("kconf_method", "track_sampling_accuracy")),
        mode="qwen25",
        locked=True,
        source_targets=source_targets,
    )
    selected = [FactRecord.from_dict(r) for r in read_jsonl(facts_path)]
    return selected, manifest, False


def _run_stage_b_edits(
    cfg: dict[str, Any],
    model: Any,
    tokenizer: Any,
    records: list[FactRecord],
    runs_dir: Path,
    resume: bool,
) -> tuple[dict[str, Path], int]:
    edit_layers = [int(x) for x in cfg["models"]["qwen25_7b"]["edit_layers"]]
    preserved_prompts = [r.locality_prompt for r in records]
    delta_dirs: dict[str, Path] = {}
    resumed_count = 0

    for method in cfg.get("baselines", ["alphaedit", "anyedit", "alphaedit_overtone"]):
        out_dir = runs_dir / "deltas" / "qwen25_7b" / method
        delta_file = out_dir / "deltas.safetensors"
        manifest_file = out_dir / "delta_manifest.json"
        if resume and delta_file.exists() and manifest_file.exists():
            delta_dirs[method] = out_dir
            resumed_count += 1
            continue

        print(
            f"[Stage B] Running editor {method} on {len(records)} records...",
            file=sys.stderr,
            flush=True,
        )
        editor = build_editor(method, edit_layers=edit_layers, cfg=cfg, model_key="qwen25_7b")
        deltas = editor.edit(
            model=model,
            tokenizer=tokenizer,
            records=records,
            preserved_prompts=preserved_prompts,
        )
        save_deltas(
            deltas=deltas,
            out_dir=out_dir,
            model_key="qwen25_7b",
            method=method,
            num_facts=len(records),
        )
        print(f"[Stage B] Finished {method}.", file=sys.stderr, flush=True)
        delta_dirs[method] = out_dir
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return delta_dirs, resumed_count


def _build_intervention_records(logs: list[GenerationLog]) -> list[InterventionRecord]:
    base_lookup: dict[tuple[str, str, str], bool] = {}
    for row in logs:
        if row.prompt_type == "longform" and row.intervention == "none":
            base_lookup[(row.fact_id, row.model_key, row.method)] = row.fallback_occurred

    records: list[InterventionRecord] = []
    for row in logs:
        if row.prompt_type != "longform" or row.intervention == "none":
            continue
        cause = "C1" if row.intervention == "oracle_suppression_gt10" else "C2"
        base_fb = base_lookup.get((row.fact_id, row.model_key, row.method), False)
        records.append(
            InterventionRecord(
                fact_id=row.fact_id,
                model_key=row.model_key,
                method=row.method,
                intervention=row.intervention,
                cause_tested=cause,
                baseline_fallback=base_fb,
                intervened_fallback=row.fallback_occurred,
            )
        )
    return records


def _run_stage_c_eval(
    cfg: dict[str, Any],
    model: Any,
    tokenizer: Any,
    records: list[FactRecord],
    manifest: DatasetManifest,
    delta_dirs: dict[str, Path],
    runs_dir: Path,
    max_new_tokens: int,
    logit_lens_limit: int,
    resume: bool,
) -> dict[str, int]:
    raw_logs_dir = runs_dir / "raw_logs"
    raw_logs_dir.mkdir(parents=True, exist_ok=True)
    (raw_logs_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest.to_dict(), indent=2) + "\n", encoding="utf-8"
    )

    eval_cfg = cfg.get("eval", {})
    suppression_start_step = int(eval_cfg.get("oracle_suppression_start_step", 10))
    reinjection_stride = int(eval_cfg.get("subject_reinjection_stride", 32))
    device = next(model.parameters()).device

    all_gen_logs: list[GenerationLog] = []
    all_lens_steps: list[LogitLensStep] = []

    for method, d_dir in delta_dirs.items():
        ckpt_gen = raw_logs_dir / f"gen_{method}.jsonl"
        ckpt_lens = raw_logs_dir / f"lens_{method}.jsonl"

        existing_gen: list[GenerationLog] = (
            [GenerationLog.from_dict(r) for r in read_jsonl(ckpt_gen)]
            if (resume and ckpt_gen.exists())
            else []
        )
        done_fact_ids = {g.fact_id for g in existing_gen}
        existing_lens: list[LogitLensStep] = (
            [LogitLensStep.from_dict(r) for r in read_jsonl(ckpt_lens)]
            if (resume and ckpt_lens.exists())
            else []
        )

        if len(done_fact_ids) < len(records):
            deltas = load_deltas(d_dir / "deltas.safetensors")
            originals = apply_deltas(model, deltas)
            try:
                for idx, rec in enumerate(records):
                    if rec.fact_id in done_fact_ids:
                        continue
                    rec_logs = evaluate_record_probes(
                        model=model,
                        tokenizer=tokenizer,
                        record=rec,
                        model_key="qwen25_7b",
                        method=method,
                        max_new_tokens=max_new_tokens,
                        suppression_start_step=suppression_start_step,
                        reinjection_stride=reinjection_stride,
                        device=device,
                        run_interventions=(method == "alphaedit_overtone"),
                    )
                    existing_gen.extend(rec_logs)
                    if idx < logit_lens_limit:
                        lf_prompt = build_longform_prompt(rec)
                        steps = compute_logit_lens_trajectory(
                            model=model,
                            tokenizer=tokenizer,
                            prompt=lf_prompt,
                            fact_id=rec.fact_id,
                            model_key="qwen25_7b",
                            method=method,
                            o_old=rec.o_old,
                            o_new=rec.o_new,
                            max_new_tokens=min(24, max_new_tokens),
                            device=device,
                        )
                        existing_lens.extend(steps)

                    if (idx + 1) % 10 == 0 or (idx + 1) == len(records):
                        print(
                            f"[Stage C] {method}: {idx + 1}/{len(records)}",
                            file=sys.stderr,
                            flush=True,
                        )
                        write_jsonl(ckpt_gen, [g.to_dict() for g in existing_gen])
                        write_jsonl(ckpt_lens, [s.to_dict() for s in existing_lens])
            finally:
                revert_deltas(model, deltas, originals=originals)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        all_gen_logs.extend(existing_gen)
        all_lens_steps.extend(existing_lens)

    interventions = _build_intervention_records(all_gen_logs)
    write_jsonl(raw_logs_dir / "generation_logs.jsonl", [g.to_dict() for g in all_gen_logs])
    write_jsonl(raw_logs_dir / "logit_lens.jsonl", [s.to_dict() for s in all_lens_steps])
    write_jsonl(raw_logs_dir / "interventions.jsonl", [i.to_dict() for i in interventions])

    return {
        "generation_logs": len(all_gen_logs),
        "logit_lens_steps": len(all_lens_steps),
        "intervention_records": len(interventions),
    }


def run_phase1_pipeline(
    cfg: dict[str, Any],
    model: Any,
    tokenizer: Any,
    runs_dir: Path | str = "runs/phase1_qwen25",
    manifests_dir: Path | str = "data/manifests",
    paper_generated_dir: Path | str = "paper/generated",
    source_targets: dict[str, int] | None = None,
    max_new_tokens: int = 200,
    logit_lens_limit: int = 60,
    resume: bool = True,
) -> dict[str, Any]:
    runs_path = Path(runs_dir)
    runs_path.mkdir(parents=True, exist_ok=True)
    manifests_path = Path(manifests_dir)
    paper_path = Path(paper_generated_dir)

    ds_cfg = cfg["datasets"]
    targets = source_targets or {
        "counterfact": int(ds_cfg["counterfact"]["target_count"]),
        "mquake": int(ds_cfg["mquake"]["target_count"]),
        "wikibigedit": int(ds_cfg["wikibigedit"]["target_count"]),
    }

    records, manifest, resumed_a = _run_stage_a_dataset(
        cfg=cfg,
        model=model,
        tokenizer=tokenizer,
        runs_dir=runs_path,
        manifests_dir=manifests_path,
        source_targets=targets,
        resume=resume,
    )
    delta_dirs, resumed_b = _run_stage_b_edits(
        cfg=cfg,
        model=model,
        tokenizer=tokenizer,
        records=records,
        runs_dir=runs_path,
        resume=resume,
    )
    eval_counts = _run_stage_c_eval(
        cfg=cfg,
        model=model,
        tokenizer=tokenizer,
        records=records,
        manifest=manifest,
        delta_dirs=delta_dirs,
        runs_dir=runs_path,
        max_new_tokens=max_new_tokens,
        logit_lens_limit=logit_lens_limit,
        resume=resume,
    )
    provenance = generate_paper_assets(
        raw_logs_dir=runs_path / "raw_logs",
        out_dir=paper_path,
        pending_mode=False,
    )
    return {
        "status": "PHASE1_COMPLETED",
        "model_key": "qwen25_7b",
        "locked_facts_count": len(records),
        "resumed_stages": {
            "stage_a_dataset": resumed_a,
            "stage_b_deltas": resumed_b,
        },
        "eval_counts": eval_counts,
        "decision": provenance.get("decision"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 1 (Qwen2.5-7B-Instruct) diagnostic pipeline.")
    parser.add_argument("--config", default="configs/sprint_p1.yaml")
    parser.add_argument("--runs-dir", default="runs/phase1_qwen25")
    parser.add_argument("--manifests-dir", default="data/manifests")
    parser.add_argument("--paper-generated-dir", default="paper/generated")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--logit-lens-limit", type=int, default=60)
    parser.add_argument("--resume", action="store_true", default=True)
    args = parser.parse_args(argv)

    cfg = load_sprint_config(args.config)
    allowed, msg = check_g0_gate(cfg, dry_run=False)
    if not allowed:
        print(msg, file=sys.stderr)
        return 2

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    model_cfg = cfg["models"]["qwen25_7b"]
    hf_id = model_cfg["hf_id"]
    edit_layers = [int(x) for x in model_cfg["edit_layers"]]
    hf_cfg = AutoConfig.from_pretrained(hf_id)
    device_map = build_pinned_device_map(
        num_layers=int(hf_cfg.num_hidden_layers), edit_layers=edit_layers
    )
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        dtype=torch.bfloat16,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )
    model.eval()

    summary = run_phase1_pipeline(
        cfg=cfg,
        model=model,
        tokenizer=tokenizer,
        runs_dir=args.runs_dir,
        manifests_dir=args.manifests_dir,
        paper_generated_dir=args.paper_generated_dir,
        max_new_tokens=args.max_new_tokens,
        logit_lens_limit=args.logit_lens_limit,
        resume=args.resume,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
