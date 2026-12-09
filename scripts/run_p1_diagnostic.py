#!/usr/bin/env python3
"""Unified model-agnostic N=1 P1 diagnostic runner (Qwen2.5-7B & LLaMA-3-8B)."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.pipeline.build_g0_dataset import build_g0_dataset
from data.pipeline.kconf import compute_token_prob_confidence, compute_track_kconf
from scripts.run_edits import build_editor
from scripts.run_phase1_5_pilot import select_stratified_facts
from scripts.run_phase1_6_causal_steering import _classify_row
from scripts.run_phase1_qwen25 import _batch_greedy_hits, _load_candidate_pool_for_phase1
from src.common.schemas import (
    DatasetManifest,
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
from src.eval.interventions import (
    OracleOldSuppressionProcessor,
    ResidualAttractorSteeringContext,
    SubjectReinjectionController,
)
from src.eval.logit_lens import compute_logit_lens_trajectory
from src.eval.metrics import contains_span
from src.eval.prompts import build_locality_prompt, build_longform_prompt
from src.eval.runner import encode_prompt_tensor, evaluate_record_probes


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval ``(low, high)``."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def localize_late_crossover_layers(
    lens_steps: Sequence[LogitLensStep],
    num_layers: int,
    window: int = 4,
) -> list[int]:
    """Select the ``window`` contiguous late layers with peak late-step ``P(o_old)``."""
    if num_layers <= window:
        return list(range(num_layers))

    default_start = 22 if num_layers == 28 else (25 if num_layers == 32 else max(0, num_layers - window - 3))
    default_layers = list(range(default_start, min(num_layers, default_start + window)))
    if not lens_steps:
        return default_layers

    lo_layer = max(0, int(0.75 * num_layers))
    hi_layer = max(lo_layer + window - 1, num_layers - 2)
    by_layer: dict[int, list[float]] = defaultdict(list)
    for st in lens_steps:
        if st.token_step >= 8 and lo_layer <= st.layer_idx <= hi_layer:
            by_layer[st.layer_idx].append(float(st.p_o_old))

    if len(by_layer) < window:
        return default_layers

    best_score = -1.0
    best_win = default_layers
    for start in range(lo_layer, hi_layer - window + 2):
        cand = list(range(start, start + window))
        if not all(c in by_layer for c in cand):
            continue
        score = sum(statistics.mean(by_layer[c]) for c in cand)
        if score > best_score:
            best_score = score
            best_win = cand
    return best_win


def build_model_g0_dataset(
    cfg: dict[str, Any],
    model: Any,
    tokenizer: Any,
    model_key: str,
    runs_dir: Path,
    manifests_dir: Path,
    source_targets: dict[str, int],
    resume: bool = True,
) -> tuple[list[FactRecord], DatasetManifest]:
    """Filter leak-free high-``K_Conf > 0.8`` facts for ``model_key``."""
    short = "llama3" if model_key == "llama3_8b" else "qwen25"
    total_target = sum(source_targets.values())
    if total_target == 300:
        facts_path = manifests_dir / f"g0_facts_{short}.jsonl"
        manifest_path = manifests_dir / f"g0_dataset_manifest_{short}.json"
    else:
        facts_path = runs_dir / f"pilot_{total_target}_facts_{short}.jsonl"
        manifest_path = runs_dir / f"pilot_{total_target}_manifest_{short}.json"

    if resume and facts_path.exists() and manifest_path.exists():
        records = [FactRecord.from_dict(r) for r in read_jsonl(facts_path)]
        manifest = DatasetManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))
        return records, manifest

    ds_cfg = cfg["datasets"]
    threshold = float(ds_cfg.get("kconf_threshold", 0.8))
    num_samples = int(ds_cfg.get("kconf_num_samples", 5))
    temperature = float(ds_cfg.get("kconf_temperature", 0.7))
    seed = int(ds_cfg.get("seed", 42))
    kconf_field = f"k_conf_{short}"
    tpc_field = f"token_prob_conf_{short}"

    scored_pool_path = runs_dir / f"scored_pool_{short}.jsonl"
    per_source = _load_candidate_pool_for_phase1(REPO_ROOT / "data" / "raw_cache", max_per_source=6000)

    scored_records: list[FactRecord] = (
        [FactRecord.from_dict(r) for r in read_jsonl(scored_pool_path)]
        if (resume and scored_pool_path.exists())
        else []
    )
    scored_by_id: dict[str, FactRecord] = {r.fact_id: r for r in scored_records}
    device = next(model.parameters()).device

    for src, target_cnt in source_targets.items():
        needed_high = max(target_cnt + 5, int(target_cnt * 1.25))
        pool_list = per_source.get(src, [])
        use_prefilter = len(pool_list) > 50 and callable(tokenizer)
        high_subjects: set[str] = {
            r.subject.strip().lower()
            for r in scored_records
            if r.source == src and (getattr(r, kconf_field) or 0.0) > threshold
        }
        unscored = [
            rec
            for rec in pool_list
            if rec.fact_id not in scored_by_id
            and rec.subject.strip().lower() not in high_subjects
        ]
        checked = len(pool_list) - len(unscored)
        for start in range(0, len(unscored), 32):
            if len(high_subjects) >= needed_high:
                break
            batch = [
                rec
                for rec in unscored[start : start + 32]
                if rec.subject.strip().lower() not in high_subjects
            ]
            if not batch:
                continue
            hits = (
                _batch_greedy_hits(model, tokenizer, batch, device=device, max_new_tokens=16)
                if use_prefilter
                else [True] * len(batch)
            )
            for rec, hit in zip(batch, hits):
                checked += 1
                if len(high_subjects) >= needed_high:
                    break
                if rec.subject.strip().lower() in high_subjects:
                    continue
                if not hit:
                    rec_scored = FactRecord.from_dict({**rec.to_dict(), kconf_field: 0.0, tpc_field: 0.0})
                else:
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
                    rec_scored = FactRecord.from_dict({**rec.to_dict(), kconf_field: kconf, tpc_field: tpc})
                    if kconf > threshold:
                        high_subjects.add(rec.subject.strip().lower())
                scored_records.append(rec_scored)
                scored_by_id[rec.fact_id] = rec_scored

            print(
                f"[G0 {short}] {src}: {checked}/{len(pool_list)} checked, uniq_high={len(high_subjects)}/{needed_high}",
                file=sys.stderr,
                flush=True,
            )
            write_jsonl(scored_pool_path, [r.to_dict() for r in scored_records])

    manifest = build_g0_dataset(
        scored_pool_path=scored_pool_path,
        out_facts_path=facts_path,
        out_manifest_path=manifest_path,
        sprint_id=str(cfg["sprint_id"]),
        seed=seed,
        kconf_threshold=threshold,
        kconf_method=str(ds_cfg.get("kconf_method", "track_sampling_accuracy")),
        mode=short,
        locked=True,
        source_targets=source_targets,
    )
    selected = [FactRecord.from_dict(r) for r in read_jsonl(facts_path)]
    return selected, manifest


@torch.no_grad()
def measure_base_locality(
    model: Any,
    tokenizer: Any,
    records: Sequence[FactRecord],
    device: Any,
) -> dict[str, Any]:
    """Measure unedited base-model Locality accuracy on the target records."""
    hits = 0
    per_fact: dict[str, bool] = {}
    for rec in records:
        in_ids = encode_prompt_tensor(tokenizer, build_locality_prompt(rec), device=device)
        out = model.generate(in_ids, max_new_tokens=32, do_sample=False)
        txt = tokenizer.decode(out[0, in_ids.shape[1] :], skip_special_tokens=True)
        ok = contains_span(txt, rec.locality_target)
        per_fact[rec.fact_id] = ok
        if ok:
            hits += 1
    n = len(records)
    return {
        "base_locality_hits": hits,
        "total": n,
        "base_locality_acc": round(hits / max(1, n), 4),
        "per_fact_base_ok": per_fact,
    }


def _summarize_rich_logs(
    logs: Sequence[GenerationLog],
    records_by_id: dict[str, FactRecord],
    norm_ratios: Sequence[float],
    base_locality_acc: float,
    prompt_type: str = "longform",
    intervention: str = "none",
) -> dict[str, Any]:
    sub = [g for g in logs if g.prompt_type == prompt_type and g.intervention == intervention]
    n = len(sub)
    if n == 0:
        return {"n": 0}

    classified = [_classify_row(g.generated_text, records_by_id[g.fact_id]) for g in sub]
    elig = [c for c in classified if c["pre_fallback_correct"]]
    n_elig = len(elig)
    pre_ok = n_elig
    exact_cond = sum(1 for c in elig if c["exact_o_old_fallback"])
    fuzzy_or_exact = sum(1 for c in elig if c["fuzzy_or_exact_o_old"])
    self_ref = sum(1 for c in elig if c["o_new_self_refutation"])
    silent_rev = sum(1 for c in elig if c["silent_reversion"])
    adherent = sum(1 for c in elig if c["true_o_new_adherence"])

    loc_vals = [bool(g.locality_preserved) for g in sub if g.locality_preserved is not None]
    loc_hits = sum(1 for v in loc_vals if v)
    loc_acc = loc_hits / max(1, len(loc_vals))
    rel_loc = loc_acc / max(base_locality_acc, 1e-6) if base_locality_acc > 0 else 0.0
    pos_list = [int(c["fallback_token_pos"]) for c in classified if c["exact_o_old_fallback"] and c["fallback_token_pos"] is not None]

    return {
        "n": n,
        "eligible_count": n_elig,
        "pre_fallback_acc": round(pre_ok / n, 4),
        "pre_fallback_ci95": list(wilson_ci(pre_ok, n)),
        "exact_ffr_cond": round(exact_cond / n_elig, 4) if n_elig else 0.0,
        "exact_ffr_ci95": list(wilson_ci(exact_cond, n_elig)),
        "fuzzy_or_exact_o_old_rate_elig": round(fuzzy_or_exact / n_elig, 4) if n_elig else 0.0,
        "o_new_self_refutation_rate_elig": round(self_ref / n_elig, 4) if n_elig else 0.0,
        "silent_reversion_rate_elig": round(silent_rev / n_elig, 4) if n_elig else 0.0,
        "true_o_new_adherence_rate_elig": round(adherent / n_elig, 4) if n_elig else 0.0,
        "true_o_new_adherence_ci95": list(wilson_ci(adherent, n_elig)),
        "median_fallback_token_pos": float(statistics.median(pos_list)) if pos_list else None,
        "locality_retention": round(loc_acc, 4),
        "relative_locality_vs_base": round(rel_loc, 4),
        "mean_distinct_2": round(statistics.mean(c["distinct_2"] for c in classified), 4),
        "max_relative_norm_ratio": round(max(norm_ratios), 6) if norm_ratios else 0.0,
        "mean_relative_norm_ratio": round(statistics.mean(norm_ratios), 6) if norm_ratios else 0.0,
    }


def _dedup_logs(logs: list[GenerationLog]) -> list[GenerationLog]:
    seen: set[tuple[str, str, str]] = set()
    out: list[GenerationLog] = []
    for g in logs:
        key = (g.fact_id, g.prompt_type, g.intervention)
        if key not in seen:
            seen.add(key)
            out.append(g)
    return out


def _dedup_lens(steps: list[LogitLensStep]) -> list[LogitLensStep]:
    seen: set[tuple[str, int, int]] = set()
    out: list[LogitLensStep] = []
    for s in steps:
        key = (s.fact_id, s.token_step, s.layer_idx)
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def run_p1_diagnostic_pipeline(
    cfg: dict[str, Any],
    model: Any,
    tokenizer: Any,
    model_key: str,
    runs_dir: Path | str,
    facts_path: Path | str | None = None,
    per_source_n: int | None = None,
    logit_lens_limit: int = 60,
    max_new_tokens: int = 200,
    resume: bool = True,
    cov_cache_dir: Path | str | None = None,
    corpus_texts: list[str] | None = None,
) -> dict[str, Any]:
    runs_path = Path(runs_dir)
    runs_path.mkdir(parents=True, exist_ok=True)
    cov_path = Path(cov_cache_dir) if cov_cache_dir is not None else (runs_path / "cov_cache")
    device = next(model.parameters()).device

    if facts_path is not None:
        all_records = [FactRecord.from_dict(r) for r in read_jsonl(Path(facts_path))]
        records = (
            select_stratified_facts(all_records, per_source_n=per_source_n, seed=int(cfg["datasets"].get("seed", 42)))
            if per_source_n is not None
            else all_records
        )
    else:
        n_src = per_source_n if per_source_n is not None else 100
        records, _ = build_model_g0_dataset(
            cfg=cfg,
            model=model,
            tokenizer=tokenizer,
            model_key=model_key,
            runs_dir=runs_path,
            manifests_dir=REPO_ROOT / "data" / "manifests",
            source_targets={"counterfact": n_src, "mquake": n_src, "wikibigedit": n_src},
            resume=resume,
        )

    records_by_id = {r.fact_id: r for r in records}
    base_loc_file = runs_path / "base_locality.json"
    if resume and base_loc_file.exists():
        base_loc = json.loads(base_loc_file.read_text(encoding="utf-8"))
    else:
        base_loc = measure_base_locality(model, tokenizer, records, device=device)
        base_loc_file.write_text(json.dumps(base_loc, indent=2) + "\n", encoding="utf-8")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    base_loc_acc = float(base_loc["base_locality_acc"])

    edit_layers = [int(x) for x in cfg["models"][model_key]["edit_layers"]]
    null_thresh = float(cfg["editors"]["alphaedit"][model_key]["nullspace_threshold"])
    p0 = load_or_build_corpus_projectors(
        model=model,
        tokenizer=tokenizer,
        edit_layers=edit_layers,
        cache_dir=cov_path,
        model_key=model_key,
        null_threshold=null_thresh,
        max_tokens=4096,
        texts=corpus_texts,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    baselines_lf: dict[str, Any] = {}
    baselines_dr: dict[str, Any] = {}
    baselines_cot: dict[str, Any] = {}
    by_source_lf: dict[str, dict[str, Any]] = {}
    samples_by_cond: dict[str, list[dict[str, Any]]] = {}
    overtone_lens: list[LogitLensStep] = []
    overtone_logs: list[GenerationLog] = []
    overtone_norms: list[float] = []

    for method in cfg.get("baselines", ["alphaedit", "anyedit", "alphaedit_overtone"]):
        ckpt_gen = runs_path / f"n1_{method}.jsonl"
        ckpt_lens = runs_path / f"lens_n1_{method}.jsonl"
        ckpt_norms = runs_path / f"norms_n1_{method}.json"

        existing_gen = _dedup_logs(
            [GenerationLog.from_dict(r) for r in read_jsonl(ckpt_gen)]
            if (resume and ckpt_gen.exists())
            else []
        )
        done_ids = {g.fact_id for g in existing_gen if g.prompt_type == "longform" and g.intervention == "none"}
        existing_lens = _dedup_lens(
            [LogitLensStep.from_dict(r) for r in read_jsonl(ckpt_lens)]
            if (resume and ckpt_lens.exists())
            else []
        )
        norm_map: dict[str, float] = (
            json.loads(ckpt_norms.read_text(encoding="utf-8"))
            if (resume and ckpt_norms.exists())
            else {}
        )

        editor = build_editor(method, edit_layers=edit_layers, cfg=cfg, model_key=model_key)
        for idx, rec in enumerate(records):
            if rec.fact_id in done_ids:
                continue
            deltas = editor.edit(model=model, tokenizer=tokenizer, records=[rec], precomputed_projectors=p0)
            nstats = compute_delta_norm_stats(model, deltas)
            norm_map[rec.fact_id] = float(nstats["max_relative_norm_ratio"])
            originals = apply_deltas(model, deltas)
            try:
                rec_logs = evaluate_record_probes(
                    model=model,
                    tokenizer=tokenizer,
                    record=rec,
                    model_key=model_key,
                    method=method,
                    max_new_tokens=max_new_tokens,
                    device=device,
                    run_interventions=False,
                )
                existing_gen = _dedup_logs(existing_gen + rec_logs)
                if idx < logit_lens_limit:
                    steps = compute_logit_lens_trajectory(
                        model=model,
                        tokenizer=tokenizer,
                        prompt=build_longform_prompt(rec),
                        fact_id=rec.fact_id,
                        model_key=model_key,
                        method=method,
                        o_old=rec.o_old,
                        o_new=rec.o_new,
                        max_new_tokens=min(24, max_new_tokens),
                        device=device,
                    )
                    existing_lens = _dedup_lens(existing_lens + steps)
            finally:
                revert_deltas(model, deltas, originals=originals)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if (idx + 1) % 5 == 0 or (idx + 1) == len(records):
                print(
                    f"[{model_key} N=1] {method}: {idx + 1}/{len(records)} (max_rel_norm={max(norm_map.values()):.3f})",
                    file=sys.stderr,
                    flush=True,
                )
                write_jsonl(ckpt_gen, [g.to_dict() for g in existing_gen])
                write_jsonl(ckpt_lens, [s.to_dict() for s in existing_lens])
                ckpt_norms.write_text(json.dumps(norm_map, indent=2) + "\n", encoding="utf-8")

        norm_vals = list(norm_map.values())
        baselines_lf[method] = _summarize_rich_logs(existing_gen, records_by_id, norm_vals, base_loc_acc, "longform", "none")
        baselines_dr[method] = _summarize_rich_logs(existing_gen, records_by_id, norm_vals, base_loc_acc, "direct_recall", "none")
        baselines_cot[method] = _summarize_rich_logs(existing_gen, records_by_id, norm_vals, base_loc_acc, "cot", "none")
        by_source_lf[method] = {
            src: _summarize_rich_logs(
                [g for g in existing_gen if records_by_id[g.fact_id].source == src],
                records_by_id,
                norm_vals,
                base_loc_acc,
                "longform",
                "none",
            )
            for src in ("counterfact", "mquake", "wikibigedit")
        }
        lf_rows = [g for g in existing_gen if g.prompt_type == "longform" and g.intervention == "none"]
        samples_by_cond[method] = [
            {"fact_id": g.fact_id, "o_old": records_by_id[g.fact_id].o_old, "o_new": records_by_id[g.fact_id].o_new, "text": g.generated_text[:280]}
            for g in lf_rows[:5]
        ]
        if method == "alphaedit_overtone":
            overtone_lens = existing_lens
            overtone_logs = existing_gen
            overtone_norms = norm_vals

    num_layers = len(model.model.layers)
    late_layers = localize_late_crossover_layers(overtone_lens, num_layers=num_layers, window=4)
    elig_ids = [
        g.fact_id
        for g in overtone_logs
        if g.prompt_type == "longform" and g.intervention == "none" and g.pre_fallback_correct
    ]
    elig_recs = [records_by_id[fid] for fid in elig_ids]

    ckpt_interv = runs_path / "interv_alphaedit_overtone.jsonl"
    interv_logs = _dedup_logs(
        [GenerationLog.from_dict(r) for r in read_jsonl(ckpt_interv)]
        if (resume and ckpt_interv.exists())
        else []
    )
    done_interv_ids = {
        g.fact_id for g in interv_logs if g.intervention == "residual_erase_old_late"
    }
    ov_editor = build_editor("alphaedit_overtone", edit_layers=edit_layers, cfg=cfg, model_key=model_key)
    reinj_ctrl = SubjectReinjectionController(stride=int(cfg.get("eval", {}).get("subject_reinjection_stride", 32)))

    for idx, rec in enumerate(elig_recs):
        if rec.fact_id in done_interv_ids:
            continue
        deltas = ov_editor.edit(model=model, tokenizer=tokenizer, records=[rec], precomputed_projectors=p0)
        originals = apply_deltas(model, deltas)
        try:
            lf_prompt = build_longform_prompt(rec)
            in_ids = encode_prompt_tensor(tokenizer, lf_prompt, device=device)

            # 1. Oracle decoding (>10)
            proc = OracleOldSuppressionProcessor(tokenizer=tokenizer, o_old=rec.o_old, suppression_start_step=10, prompt_len=int(in_ids.shape[1]))
            o_out = model.generate(in_ids, max_new_tokens=max_new_tokens, do_sample=False, logits_processor=[proc])
            o_ids = o_out[0, in_ids.shape[1] :]
            o_toks = [tokenizer.decode([int(t)], skip_special_tokens=False) for t in o_ids]
            o_txt = tokenizer.decode(o_ids, skip_special_tokens=True)
            o_cls = _classify_row(o_txt, rec, tokens=o_toks)

            # 2. Subject Re-injection
            r_res = reinj_ctrl.generate_with_reinjection(model, tokenizer, lf_prompt, rec.subject, max_new_tokens=max_new_tokens, device=device, stop_on_eos=True)
            r_cls = _classify_row(r_res["generated_text"], rec)

            # 3. Late-layer residual erasure (t > 5)
            with ResidualAttractorSteeringContext(model, tokenizer, rec.o_old, rec.o_new, layers=late_layers, start_step=5, alpha_old=1.0, beta_new=0.0):
                s_out = model.generate(in_ids, max_new_tokens=max_new_tokens, do_sample=False)
            s_ids = s_out[0, in_ids.shape[1] :]
            s_toks = [tokenizer.decode([int(t)], skip_special_tokens=False) for t in s_ids]
            s_txt = tokenizer.decode(s_ids, skip_special_tokens=True)
            s_cls = _classify_row(s_txt, rec, tokens=s_toks)

            new_rows = [
                GenerationLog(rec.fact_id, model_key, "alphaedit_overtone", "longform", "oracle_suppression_gt10", lf_prompt, o_txt, len(o_ids), o_cls["pre_fallback_correct"], o_cls["exact_o_old_fallback"], o_cls["fallback_token_pos"], None),
                GenerationLog(rec.fact_id, model_key, "alphaedit_overtone", "longform", "subject_reinjection", lf_prompt, r_res["generated_text"], int(r_res["generated_tokens"]), r_cls["pre_fallback_correct"], r_cls["exact_o_old_fallback"], r_cls["fallback_token_pos"], None),
                GenerationLog(rec.fact_id, model_key, "alphaedit_overtone", "longform", "residual_erase_old_late", lf_prompt, s_txt, len(s_ids), s_cls["pre_fallback_correct"], s_cls["exact_o_old_fallback"], s_cls["fallback_token_pos"], None),
            ]
            interv_logs = _dedup_logs(interv_logs + new_rows)
        finally:
            revert_deltas(model, deltas, originals=originals)

        if (idx + 1) % 5 == 0 or (idx + 1) == len(elig_recs):
            print(f"[{model_key} Causal] {idx + 1}/{len(elig_recs)}", file=sys.stderr, flush=True)
            write_jsonl(ckpt_interv, [g.to_dict() for g in interv_logs])

    interv_summary = {
        "none_on_eligible": _summarize_rich_logs(
            [g for g in overtone_logs if g.fact_id in set(elig_ids)],
            records_by_id,
            overtone_norms,
            base_loc_acc,
            "longform",
            "none",
        ),
        "oracle_suppression_gt10": _summarize_rich_logs(interv_logs, records_by_id, overtone_norms, base_loc_acc, "longform", "oracle_suppression_gt10"),
        "subject_reinjection": _summarize_rich_logs(interv_logs, records_by_id, overtone_norms, base_loc_acc, "longform", "subject_reinjection"),
        "residual_erase_old_late": _summarize_rich_logs(interv_logs, records_by_id, overtone_norms, base_loc_acc, "longform", "residual_erase_old_late"),
        "localized_late_layers": late_layers,
    }

    lens_by_step: dict[int, list[tuple[float, float]]] = defaultdict(list)
    final_lyr = max((s.layer_idx for s in overtone_lens), default=num_layers - 1)
    for s in overtone_lens:
        if s.layer_idx == final_lyr:
            lens_by_step[s.token_step].append((s.p_o_old, s.p_o_new))
    lens_table = {
        str(st): {
            "n": len(vals),
            "mean_p_o_old": round(statistics.mean(v[0] for v in vals), 4),
            "mean_p_o_new": round(statistics.mean(v[1] for v in vals), 4),
        }
        for st, vals in sorted(lens_by_step.items())
        if st in (0, 1, 2, 5, 10, 15, 20, 23)
    }

    summary = {
        "status": "P1_DIAGNOSTIC_COMPLETE",
        "model_key": model_key,
        "num_facts": len(records),
        "base_locality": {"base_locality_hits": base_loc["base_locality_hits"], "total": base_loc["total"], "base_locality_acc": base_loc_acc},
        "baselines_longform": baselines_lf,
        "baselines_direct_recall": baselines_dr,
        "baselines_cot": baselines_cot,
        "baselines_longform_by_source": by_source_lf,
        "interventions_alphaedit_overtone": interv_summary,
        "logit_lens_final_layer_trajectory": lens_table,
        "samples": samples_by_cond,
    }
    (runs_path / "metrics_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run unified P1 N=1 diagnostic pipeline.")
    parser.add_argument("--model", required=True, choices=["qwen25_7b", "llama3_8b"])
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/sprint_p1.yaml"))
    parser.add_argument("--facts-path", type=Path, default=None)
    parser.add_argument("--per-source-n", type=int, default=None)
    parser.add_argument("--logit-lens-limit", type=int, default=60)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--cov-cache-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = load_sprint_config(args.config)
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # type: ignore

    model_cfg = cfg["models"][args.model]
    hf_id = str(model_cfg["hf_id"])
    edit_layers = [int(x) for x in model_cfg["edit_layers"]]
    hf_cfg = AutoConfig.from_pretrained(hf_id)
    tokenizer = AutoTokenizer.from_pretrained(hf_id, use_fast=True)
    device_map = build_pinned_device_map(
        num_layers=int(hf_cfg.num_hidden_layers),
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
    summary = run_p1_diagnostic_pipeline(
        cfg=cfg,
        model=model,
        tokenizer=tokenizer,
        model_key=args.model,
        runs_dir=args.runs_dir,
        facts_path=args.facts_path,
        per_source_n=args.per_source_n,
        logit_lens_limit=args.logit_lens_limit,
        max_new_tokens=args.max_new_tokens,
        resume=args.resume,
        cov_cache_dir=args.cov_cache_dir,
    )
    print(json.dumps({"status": summary["status"], "model_key": summary["model_key"], "num_facts": summary["num_facts"], "baselines_longform": summary["baselines_longform"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
