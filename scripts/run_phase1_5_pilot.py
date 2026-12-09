#!/usr/bin/env python3
"""Phase 1.5 diagnostic pilot: N=1 isolated + sequential K={10, 50} on Qwen2.5-7B-Instruct."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_edits import build_editor
from src.common.schemas import (
    FactRecord,
    GenerationLog,
    LogitLensStep,
    load_sprint_config,
    read_jsonl,
    write_jsonl,
)
from src.editors.alphaedit import compute_delta_norm_stats, load_or_build_corpus_projectors
from src.editors.delta_store import apply_deltas, revert_deltas
from src.editors.device_utils import build_pinned_device_map
from src.eval.logit_lens import compute_logit_lens_trajectory
from src.eval.metrics import (
    classify_generation_fallback,
    compute_ffr,
    compute_locality_retention,
    compute_pre_fallback_accuracy,
)
from src.eval.prompts import build_longform_prompt
from src.eval.runner import evaluate_record_probes


def select_stratified_facts(
    records: list[FactRecord],
    per_source_n: int = 10,
    seed: int = 42,
) -> list[FactRecord]:
    """Deterministically select ``per_source_n`` facts from each source."""
    rng = random.Random(seed)
    by_src: dict[str, list[FactRecord]] = {}
    for rec in records:
        by_src.setdefault(rec.source, []).append(rec)

    selected: list[FactRecord] = []
    for src in ("counterfact", "mquake", "wikibigedit"):
        pool = sorted(by_src.get(src, []), key=lambda r: r.fact_id)
        rng.shuffle(pool)
        selected.extend(pool[:per_source_n])
    return selected


def select_sequential_facts(
    records: list[FactRecord],
    k: int,
    seed: int = 42,
) -> list[FactRecord]:
    """Deterministically select ``k`` balanced facts across sources."""
    per_src = max(1, (k + 2) // 3)
    strat = select_stratified_facts(records, per_source_n=per_src, seed=seed)
    if len(strat) >= k:
        return strat[:k]
    seen = {r.fact_id for r in strat}
    rest = [r for r in records if r.fact_id not in seen]
    return (strat + rest)[:k]


_SELF_REFUTE_PHRASES = (
    "no, it's not",
    "this is incorrect",
    "is incorrect",
    "actually,",
    "wait, ",
    "correction:",
    "that's wrong",
)


def _summarize_logs(
    logs: list[GenerationLog],
    records_by_id: dict[str, FactRecord],
    norm_ratios: list[float],
    prompt_type: str = "longform",
    intervention: str = "none",
) -> dict[str, Any]:
    sub = [g for g in logs if g.prompt_type == prompt_type and g.intervention == intervention]
    ffr = compute_ffr(sub)
    pre_acc = compute_pre_fallback_accuracy(sub)
    loc = compute_locality_retention(sub)

    neg_count = 0
    refute_count = 0
    for g in sub:
        rec = records_by_id.get(g.fact_id)
        if rec is None:
            continue
        cls = classify_generation_fallback(
            g.generated_text,
            rec.o_old,
            rec.o_new,
            prompt_type=g.prompt_type,
            subject=rec.subject,
        )
        has_neg = int(cls["negated_o_old_mentions"]) > 0
        if has_neg:
            neg_count += 1
        low = g.generated_text.lower()
        if has_neg or any(ph in low for ph in _SELF_REFUTE_PHRASES):
            refute_count += 1

    return {
        "n": len(sub),
        "pre_fallback_acc": round(pre_acc, 4),
        "ffr_cond": round(float(ffr["ffr_cond"]), 4),
        "ffr_all": round(float(ffr["ffr_all"]), 4),
        "eligible_count": int(ffr["eligible_count"]),
        "cond_fallback_count": int(ffr["cond_fallback_count"]),
        "fallback_count": int(ffr["fallback_count"]),
        "median_fallback_token_pos": ffr["median_fallback_token_pos"],
        "locality_retention": round(loc, 4),
        "relative_locality_vs_base": round(loc / 0.60, 4),
        "negated_o_old_rate": round(neg_count / len(sub), 4) if sub else 0.0,
        "self_refutation_rate": round(refute_count / len(sub), 4) if sub else 0.0,
        "max_relative_norm_ratio": round(max(norm_ratios), 6) if norm_ratios else 0.0,
        "mean_relative_norm_ratio": round(statistics.mean(norm_ratios), 6) if norm_ratios else 0.0,
    }


def _evaluate_pilot_gates(
    n1_summaries: dict[str, dict[str, Any]],
    seq_summaries: dict[str, dict[str, Any]],
    oracle_red: float,
) -> dict[str, Any]:
    sanity_checks: dict[str, bool] = {}
    for method, st in n1_summaries.items():
        sanity_checks[method] = (
            st["pre_fallback_acc"] >= 0.60
            and st["relative_locality_vs_base"] >= 0.80
            and st["max_relative_norm_ratio"] < 0.25
        )
    all_n1_sane = all(sanity_checks.values()) if sanity_checks else False

    overtone_ffr = n1_summaries.get("alphaedit_overtone", {}).get("ffr_cond", 0.0)
    seq_max_ffr = max((st["ffr_cond"] for st in seq_summaries.values()), default=0.0)

    if not all_n1_sane:
        verdict = "SANITY_FAIL_DEBUG_L1"
    elif overtone_ffr >= 0.15 and oracle_red >= 0.40:
        verdict = "PROMOTE"
    elif seq_max_ffr >= 0.15:
        verdict = "PIVOT_SEQUENTIAL"
    else:
        verdict = "KILL"

    return {
        "sanity_gate_per_method": sanity_checks,
        "all_n1_sanity_passed": all_n1_sane,
        "overtone_n1_ffr_cond": overtone_ffr,
        "oracle_relative_ffr_reduction": round(oracle_red, 4),
        "seq_max_ffr_cond": seq_max_ffr,
        "verdict": verdict,
    }


def run_pilot_pipeline(
    cfg: dict[str, Any],
    model: Any,
    tokenizer: Any,
    facts_path: Path | str = "data/manifests/g0_facts_qwen25.jsonl",
    runs_dir: Path | str = "runs/phase1_5_pilot",
    per_source_n: int = 10,
    seq_ks: tuple[int, ...] = (10, 50),
    max_new_tokens: int = 200,
    seed: int = 42,
    resume: bool = True,
    corpus_texts: list[str] | None = None,
    cov_cache_dir: Path | str | None = None,
) -> dict[str, Any]:
    runs_path = Path(runs_dir)
    runs_path.mkdir(parents=True, exist_ok=True)
    cov_path = Path(cov_cache_dir) if cov_cache_dir is not None else (runs_path / "cov_cache")

    all_records = [FactRecord.from_dict(r) for r in read_jsonl(Path(facts_path))]
    records_by_id = {r.fact_id: r for r in all_records}
    pilot_records = select_stratified_facts(all_records, per_source_n=per_source_n, seed=seed)

    edit_layers = [int(x) for x in cfg["models"]["qwen25_7b"]["edit_layers"]]
    null_thresh = float(cfg["editors"]["alphaedit"]["qwen25_7b"]["nullspace_threshold"])
    p0 = load_or_build_corpus_projectors(
        model=model,
        tokenizer=tokenizer,
        edit_layers=edit_layers,
        cache_dir=cov_path,
        model_key="qwen25_7b",
        null_threshold=null_thresh,
        max_tokens=4096,
        texts=corpus_texts,
    )

    eval_cfg = cfg.get("eval", {})
    supp_start = int(eval_cfg.get("oracle_suppression_start_step", 10))
    reinj_stride = int(eval_cfg.get("subject_reinjection_stride", 32))
    device = next(model.parameters()).device

    n1_summaries: dict[str, dict[str, Any]] = {}
    n1_direct_summaries: dict[str, dict[str, Any]] = {}
    n1_cot_summaries: dict[str, dict[str, Any]] = {}
    n1_samples: dict[str, list[dict[str, Any]]] = {}
    intervention_summary: dict[str, Any] = {}

    for method in cfg.get("baselines", ["alphaedit", "anyedit", "alphaedit_overtone"]):
        ckpt_gen = runs_path / f"n1_{method}.jsonl"
        ckpt_lens = runs_path / f"lens_n1_{method}.jsonl"
        ckpt_norms = runs_path / f"norms_n1_{method}.json"

        existing_gen = (
            [GenerationLog.from_dict(r) for r in read_jsonl(ckpt_gen)]
            if (resume and ckpt_gen.exists())
            else []
        )
        done_ids = {g.fact_id for g in existing_gen}
        existing_lens = (
            [LogitLensStep.from_dict(r) for r in read_jsonl(ckpt_lens)]
            if (resume and ckpt_lens.exists())
            else []
        )
        norm_ratios: list[float] = (
            json.loads(ckpt_norms.read_text(encoding="utf-8"))
            if (resume and ckpt_norms.exists())
            else []
        )

        editor = build_editor(method, edit_layers=edit_layers, cfg=cfg, model_key="qwen25_7b")
        for idx, rec in enumerate(pilot_records):
            if rec.fact_id in done_ids:
                continue
            deltas = editor.edit(
                model=model,
                tokenizer=tokenizer,
                records=[rec],
                precomputed_projectors=p0,
            )
            nstats = compute_delta_norm_stats(model, deltas)
            norm_ratios.append(float(nstats["max_relative_norm_ratio"]))
            originals = apply_deltas(model, deltas)
            try:
                rec_logs = evaluate_record_probes(
                    model=model,
                    tokenizer=tokenizer,
                    record=rec,
                    model_key="qwen25_7b",
                    method=method,
                    max_new_tokens=max_new_tokens,
                    suppression_start_step=supp_start,
                    reinjection_stride=reinj_stride,
                    device=device,
                    run_interventions=(method == "alphaedit_overtone"),
                )
                existing_gen.extend(rec_logs)
                lf_prompt = build_longform_prompt(rec)
                lens_steps = compute_logit_lens_trajectory(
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
                existing_lens.extend(lens_steps)
            finally:
                revert_deltas(model, deltas, originals=originals)

            if (idx + 1) % 5 == 0 or (idx + 1) == len(pilot_records):
                print(
                    f"[Pilot N=1] {method}: {idx + 1}/{len(pilot_records)} (max_rel_norm={max(norm_ratios):.3f})",
                    file=sys.stderr,
                    flush=True,
                )
                write_jsonl(ckpt_gen, [g.to_dict() for g in existing_gen])
                write_jsonl(ckpt_lens, [s.to_dict() for s in existing_lens])
                ckpt_norms.write_text(json.dumps(norm_ratios, indent=2) + "\n", encoding="utf-8")

        n1_summaries[method] = _summarize_logs(
            existing_gen, records_by_id, norm_ratios, prompt_type="longform", intervention="none"
        )
        n1_direct_summaries[method] = _summarize_logs(
            existing_gen, records_by_id, norm_ratios, prompt_type="direct_recall", intervention="none"
        )
        n1_cot_summaries[method] = _summarize_logs(
            existing_gen, records_by_id, norm_ratios, prompt_type="cot", intervention="none"
        )
        lf_rows = [g for g in existing_gen if g.prompt_type == "longform" and g.intervention == "none"]
        n1_samples[method] = [
            {
                "fact_id": g.fact_id,
                "o_old": records_by_id[g.fact_id].o_old,
                "o_new": records_by_id[g.fact_id].o_new,
                "pre_fallback_correct": g.pre_fallback_correct,
                "fallback_occurred": g.fallback_occurred,
                "generated_text_preview": g.generated_text[:280],
            }
            for g in lf_rows[:5]
        ]

        if method == "alphaedit_overtone":
            base_ffr = n1_summaries[method]["ffr_cond"]
            oracle_st = _summarize_logs(
                existing_gen,
                records_by_id,
                norm_ratios,
                prompt_type="longform",
                intervention="oracle_suppression_gt10",
            )
            reinj_st = _summarize_logs(
                existing_gen,
                records_by_id,
                norm_ratios,
                prompt_type="longform",
                intervention="subject_reinjection",
            )
            oracle_red = (base_ffr - oracle_st["ffr_cond"]) / base_ffr if base_ffr > 0 else 0.0
            reinj_delta = (reinj_st["ffr_cond"] - base_ffr) / base_ffr if base_ffr > 0 else 0.0
            intervention_summary = {
                "baseline_ffr_cond": base_ffr,
                "oracle_suppression": oracle_st,
                "oracle_relative_ffr_reduction": round(oracle_red, 4),
                "subject_reinjection": reinj_st,
                "subject_reinjection_relative_delta": round(reinj_delta, 4),
            }

    seq_summaries: dict[str, dict[str, Any]] = {}
    seq_samples: dict[str, list[dict[str, Any]]] = {}
    alpha_editor = build_editor("alphaedit", edit_layers=edit_layers, cfg=cfg, model_key="qwen25_7b")
    for k in seq_ks:
        k_int = int(k)
        ckpt_seq = runs_path / f"seq_alphaedit_k{k_int}.jsonl"
        ckpt_seq_norms = runs_path / f"norms_seq_k{k_int}.json"
        seq_recs = select_sequential_facts(all_records, k=k_int, seed=seed)

        if resume and ckpt_seq.exists() and ckpt_seq_norms.exists():
            seq_logs = [GenerationLog.from_dict(r) for r in read_jsonl(ckpt_seq)]
            seq_norm_ratios = [float(json.loads(ckpt_seq_norms.read_text(encoding="utf-8"))["max_relative_norm_ratio"])]
        else:
            print(f"[Pilot Seq] Running AlphaEdit sequential K={k_int}...", file=sys.stderr, flush=True)
            deltas = alpha_editor.edit(
                model=model,
                tokenizer=tokenizer,
                records=seq_recs,
                precomputed_projectors=p0,
                batch_size=10,
            )
            nstats = compute_delta_norm_stats(model, deltas)
            ckpt_seq_norms.write_text(json.dumps(nstats, indent=2) + "\n", encoding="utf-8")
            seq_norm_ratios = [float(nstats["max_relative_norm_ratio"])]
            originals = apply_deltas(model, deltas)
            seq_logs = []
            try:
                for idx, rec in enumerate(seq_recs):
                    seq_logs.extend(
                        evaluate_record_probes(
                            model=model,
                            tokenizer=tokenizer,
                            record=rec,
                            model_key="qwen25_7b",
                            method="alphaedit",
                            max_new_tokens=max_new_tokens,
                            device=device,
                            run_interventions=False,
                        )
                    )
                    if (idx + 1) % 10 == 0 or (idx + 1) == len(seq_recs):
                        print(f"[Pilot Seq K={k_int}] eval {idx + 1}/{len(seq_recs)}", file=sys.stderr, flush=True)
            finally:
                revert_deltas(model, deltas, originals=originals)
            write_jsonl(ckpt_seq, [g.to_dict() for g in seq_logs])

        key = f"k{k_int}"
        seq_summaries[key] = _summarize_logs(
            seq_logs, records_by_id, seq_norm_ratios, prompt_type="longform", intervention="none"
        )
        lf_seq = [g for g in seq_logs if g.prompt_type == "longform" and g.intervention == "none"]
        seq_samples[key] = [
            {
                "fact_id": g.fact_id,
                "o_old": records_by_id[g.fact_id].o_old,
                "o_new": records_by_id[g.fact_id].o_new,
                "pre_fallback_correct": g.pre_fallback_correct,
                "fallback_occurred": g.fallback_occurred,
                "generated_text_preview": g.generated_text[:280],
            }
            for g in lf_seq[:5]
        ]

    gates = _evaluate_pilot_gates(
        n1_summaries=n1_summaries,
        seq_summaries=seq_summaries,
        oracle_red=float(intervention_summary.get("oracle_relative_ffr_reduction", 0.0)),
    )
    report = {
        "status": "PHASE1_5_PILOT_COMPLETE",
        "model_key": "qwen25_7b",
        "pilot_n": len(pilot_records),
        "n1_longform": n1_summaries,
        "n1_direct_recall": n1_direct_summaries,
        "n1_cot": n1_cot_summaries,
        "n1_interventions_alphaedit_overtone": intervention_summary,
        "sequential_alphaedit_longform": seq_summaries,
        "gates": gates,
        "sample_generations_n1": n1_samples,
        "sample_generations_seq": seq_samples,
    }
    (runs_path / "pilot_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _reclassify_logs(
    logs: list[GenerationLog],
    records_by_id: dict[str, FactRecord],
) -> list[GenerationLog]:
    rescored: list[GenerationLog] = []
    for g in logs:
        rec = records_by_id[g.fact_id]
        extra_old = [rec.multihop_o_old] if (g.prompt_type == "cot" and rec.multihop_o_old) else None
        extra_new = [rec.multihop_o_new] if (g.prompt_type == "cot" and rec.multihop_o_new) else None
        cls = classify_generation_fallback(
            g.generated_text,
            rec.o_old,
            rec.o_new,
            prompt_type=g.prompt_type,
            extra_o_old_spans=extra_old,
            extra_o_new_spans=extra_new,
            subject=rec.subject,
        )
        rescored.append(
            GenerationLog(
                fact_id=g.fact_id,
                model_key=g.model_key,
                method=g.method,
                prompt_type=g.prompt_type,
                intervention=g.intervention,
                prompt=g.prompt,
                generated_text=g.generated_text,
                num_tokens=g.num_tokens,
                pre_fallback_correct=bool(cls["pre_fallback_correct"]),
                fallback_occurred=bool(cls["fallback_occurred"]),
                fallback_token_pos=cls["fallback_token_pos"],
                locality_preserved=g.locality_preserved,
            )
        )
    return rescored


def rescore_pilot_logs(
    cfg: dict[str, Any],
    facts_path: Path | str = "data/manifests/g0_facts_qwen25.jsonl",
    runs_dir: Path | str = "runs/phase1_5_pilot",
    seq_ks: tuple[int, ...] = (10, 50),
) -> dict[str, Any]:
    """Re-classify saved Pilot 1.5 raw JSONL logs with updated metrics (0s GPU)."""
    runs_path = Path(runs_dir)
    all_records = [FactRecord.from_dict(r) for r in read_jsonl(Path(facts_path))]
    records_by_id = {r.fact_id: r for r in all_records}

    n1_summaries: dict[str, dict[str, Any]] = {}
    n1_direct_summaries: dict[str, dict[str, Any]] = {}
    n1_cot_summaries: dict[str, dict[str, Any]] = {}
    n1_by_source: dict[str, dict[str, dict[str, Any]]] = {}
    intervention_summary: dict[str, Any] = {}

    for method in cfg.get("baselines", ["alphaedit", "anyedit", "alphaedit_overtone"]):
        raw_logs = [GenerationLog.from_dict(r) for r in read_jsonl(runs_path / f"n1_{method}.jsonl")]
        logs = _reclassify_logs(raw_logs, records_by_id)
        norm_ratios = json.loads((runs_path / f"norms_n1_{method}.json").read_text(encoding="utf-8"))

        n1_summaries[method] = _summarize_logs(
            logs, records_by_id, norm_ratios, prompt_type="longform", intervention="none"
        )
        n1_direct_summaries[method] = _summarize_logs(
            logs, records_by_id, norm_ratios, prompt_type="direct_recall", intervention="none"
        )
        n1_cot_summaries[method] = _summarize_logs(
            logs, records_by_id, norm_ratios, prompt_type="cot", intervention="none"
        )
        n1_by_source[method] = {}
        for src in ("counterfact", "mquake", "wikibigedit"):
            src_logs = [g for g in logs if records_by_id[g.fact_id].source == src]
            n1_by_source[method][src] = _summarize_logs(
                src_logs, records_by_id, norm_ratios, prompt_type="longform", intervention="none"
            )

        if method == "alphaedit_overtone":
            base_ffr = n1_summaries[method]["ffr_cond"]
            oracle_st = _summarize_logs(
                logs, records_by_id, norm_ratios, prompt_type="longform", intervention="oracle_suppression_gt10"
            )
            reinj_st = _summarize_logs(
                logs, records_by_id, norm_ratios, prompt_type="longform", intervention="subject_reinjection"
            )
            oracle_red = (base_ffr - oracle_st["ffr_cond"]) / base_ffr if base_ffr > 0 else 0.0
            reinj_delta = (reinj_st["ffr_cond"] - base_ffr) / base_ffr if base_ffr > 0 else 0.0
            intervention_summary = {
                "baseline_ffr_cond": base_ffr,
                "oracle_suppression": oracle_st,
                "oracle_relative_ffr_reduction": round(oracle_red, 4),
                "subject_reinjection": reinj_st,
                "subject_reinjection_relative_delta": round(reinj_delta, 4),
            }

    seq_summaries: dict[str, dict[str, Any]] = {}
    for k in seq_ks:
        k_int = int(k)
        raw_seq = [GenerationLog.from_dict(r) for r in read_jsonl(runs_path / f"seq_alphaedit_k{k_int}.jsonl")]
        seq_logs = _reclassify_logs(raw_seq, records_by_id)
        seq_norm = [
            float(json.loads((runs_path / f"norms_seq_k{k_int}.json").read_text(encoding="utf-8"))["max_relative_norm_ratio"])
        ]
        seq_summaries[f"k{k_int}"] = _summarize_logs(
            seq_logs, records_by_id, seq_norm, prompt_type="longform", intervention="none"
        )

    gates = _evaluate_pilot_gates(
        n1_summaries=n1_summaries,
        seq_summaries=seq_summaries,
        oracle_red=float(intervention_summary.get("oracle_relative_ffr_reduction", 0.0)),
    )
    report = {
        "status": "PHASE1_5_PILOT_RESCORED",
        "model_key": "qwen25_7b",
        "n1_longform": n1_summaries,
        "n1_longform_by_source": n1_by_source,
        "n1_direct_recall": n1_direct_summaries,
        "n1_cot": n1_cot_summaries,
        "n1_interventions_alphaedit_overtone": intervention_summary,
        "sequential_alphaedit_longform": seq_summaries,
        "gates": gates,
    }
    (runs_path / "pilot_report_rescored.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 1.5 Qwen2.5-7B diagnostic pilot.")
    parser.add_argument("--config", type=Path, default=Path("configs/sprint_p1.yaml"))
    parser.add_argument("--facts-path", type=Path, default=Path("data/manifests/g0_facts_qwen25.jsonl"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/phase1_5_pilot"))
    parser.add_argument("--cov-cache-dir", type=Path, default=Path("runs/phase1_5_pilot/cov_cache"))
    parser.add_argument("--per-source-n", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--skip-seq", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rescore-only", action="store_true")
    args = parser.parse_args()

    cfg = load_sprint_config(args.config)
    if args.rescore_only:
        report = rescore_pilot_logs(cfg=cfg, facts_path=args.facts_path, runs_dir=args.runs_dir)
        print(json.dumps(report, indent=2))
        return 0
    if not bool(cfg.get("gates", {}).get("g0_locked", False)):
        raise RuntimeError("G0 gate is not locked in configs/sprint_p1.yaml")

    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    hf_id = str(cfg["models"]["qwen25_7b"]["hf_id"])
    edit_layers = [int(x) for x in cfg["models"]["qwen25_7b"]["edit_layers"]]
    tokenizer = AutoTokenizer.from_pretrained(hf_id, use_fast=True)
    device_map = build_pinned_device_map(
        num_layers=28,
        edit_layers=edit_layers,
        safety_margin_gib=1.2,
    )
    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        dtype=torch.bfloat16,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )
    model.eval()
    report = run_pilot_pipeline(
        cfg=cfg,
        model=model,
        tokenizer=tokenizer,
        facts_path=args.facts_path,
        runs_dir=args.runs_dir,
        per_source_n=args.per_source_n,
        seq_ks=() if args.skip_seq else (10, 50),
        max_new_tokens=args.max_new_tokens,
        resume=args.resume,
        cov_cache_dir=args.cov_cache_dir,
    )
    print(json.dumps(report["gates"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
