#!/usr/bin/env python3
"""H2 diagnostic: depth-sweep u_old erasure + LOO v_refute probe & ablation."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_edits import build_editor
from scripts.run_phase1_6_causal_steering import _classify_row
from src.common.schemas import FactRecord, load_sprint_config, read_jsonl, write_jsonl
from src.editors.alphaedit import load_or_build_corpus_projectors
from src.editors.delta_store import apply_deltas, revert_deltas
from src.editors.device_utils import build_pinned_device_map
from src.eval.interventions import ResidualAttractorSteeringContext
from src.eval.metrics import contains_span
from src.eval.prompts import build_locality_prompt, build_longform_prompt
from src.eval.runner import encode_prompt_tensor


def _exact_auroc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def compute_loo_probe_and_directions(
    h_by_fact: dict[str, dict[int, torch.Tensor]],
    labels_by_fact: dict[str, int],
    layers: list[int],
) -> tuple[dict[str, dict[int, torch.Tensor]], dict[int, float]]:
    """Compute strict leave-one-out diff-of-means directions and LOO AUROC per layer."""
    fact_ids = list(h_by_fact.keys())
    v_loo: dict[str, dict[int, torch.Tensor]] = {fid: {} for fid in fact_ids}
    auroc_by_layer: dict[int, float] = {}

    for lyr in layers:
        scores: list[float] = []
        labs: list[int] = []
        for fid in fact_ids:
            pos_vecs = [h_by_fact[other][lyr] for other in fact_ids if other != fid and labels_by_fact[other] == 1]
            neg_vecs = [h_by_fact[other][lyr] for other in fact_ids if other != fid and labels_by_fact[other] == 0]
            if not pos_vecs or not neg_vecs:
                d = torch.zeros_like(h_by_fact[fid][lyr])
            else:
                diff = torch.stack(pos_vecs, dim=0).mean(dim=0) - torch.stack(neg_vecs, dim=0).mean(dim=0)
                d = diff / diff.norm().clamp(min=1e-8)
            v_loo[fid][lyr] = d
            scores.append(float((h_by_fact[fid][lyr] * d).sum().item()))
            labs.append(int(labels_by_fact[fid]))
        auroc_by_layer[lyr] = round(_exact_auroc(scores, labs), 4)
    return v_loo, auroc_by_layer


def select_best_contiguous_window(
    auroc_by_layer: dict[int, float],
    window: int = 4,
    lo_layer: int = 9,
    hi_layer: int = 30,
) -> list[int]:
    """Return ``window`` contiguous layers in ``[lo_layer, hi_layer]`` with peak mean AUROC."""
    best_score = -1.0
    best_win = list(range(lo_layer, min(hi_layer + 1, lo_layer + window)))
    for start in range(lo_layer, hi_layer - window + 2):
        cand = list(range(start, start + window))
        if not all(c in auroc_by_layer for c in cand):
            continue
        score = statistics.mean(auroc_by_layer[c] for c in cand)
        if score > best_score:
            best_score = score
            best_win = cand
    return best_win


def _boundary_prefix(prompt: str, baseline_text: str, tokenizer: Any) -> str:
    m = re.search(r"[.!?\n]", baseline_text)
    sent = baseline_text[: m.end()] if m else baseline_text
    ids = tokenizer.encode(sent, add_special_tokens=False)[:16]
    return prompt + tokenizer.decode(ids, skip_special_tokens=True)


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    pre = sum(1 for r in rows if r["pre_fallback_correct"])
    exact = sum(1 for r in rows if r["pre_fallback_correct"] and r["exact_o_old_fallback"])
    sr = sum(1 for r in rows if r["pre_fallback_correct"] and r["o_new_self_refutation"])
    sil = sum(1 for r in rows if r["pre_fallback_correct"] and r["silent_reversion"])
    adh = sum(1 for r in rows if r["pre_fallback_correct"] and r["true_o_new_adherence"])
    denom = max(1, pre)
    out: dict[str, Any] = {
        "n": n,
        "eligible_count": pre,
        "pre_fallback_acc": round(pre / n, 4),
        "exact_ffr_cond": round(exact / denom, 4),
        "o_new_self_refutation_rate_elig": round(sr / denom, 4),
        "silent_reversion_rate_elig": round(sil / denom, 4),
        "true_o_new_adherence_rate_elig": round(adh / denom, 4),
        "mean_distinct_2": round(statistics.mean(r["distinct_2"] for r in rows), 4),
    }
    loc_vals = [r["locality_preserved"] for r in rows if r.get("locality_preserved") is not None]
    if loc_vals:
        out["locality_preserved_rate"] = round(sum(1 for v in loc_vals if v) / len(loc_vals), 4)
    return out


def _load_fixed_eligible(model_key: str) -> tuple[list[FactRecord], dict[str, str], Path, dict[str, list[int]]]:
    if model_key == "qwen25_7b":
        facts_by_id = {str(r["fact_id"]): FactRecord.from_dict(r) for r in read_jsonl("data/manifests/g0_facts_qwen25.jsonl")}
        base_rows = [r for r in read_jsonl("runs/phase1_6_causal/generations.jsonl") if r.get("condition") == "none"]
        cov_dir = Path("runs/phase1_5_pilot/cov_cache")
        bands = {
            "erase_u_old_mid": list(range(9, 16)),
            "erase_u_old_upper_mid": list(range(16, 22)),
            "erase_u_old_late": list(range(22, 26)),
            "erase_u_old_all_post": list(range(9, 27)),
        }
    elif model_key == "llama3_8b":
        facts_by_id = {str(r["fact_id"]): FactRecord.from_dict(r) for r in read_jsonl("runs/p1_diag_llama3_pilot30/pilot_30_facts_llama3.jsonl")}
        base_rows = [
            r for r in read_jsonl("runs/p1_diag_llama3_pilot30_v2/n1_alphaedit_overtone.jsonl")
            if r.get("prompt_type") == "longform" and _classify_row(str(r["generated_text"]), facts_by_id[str(r["fact_id"])])["pre_fallback_correct"]
        ]
        cov_dir = Path("runs/p1_diag_llama3_pilot30/cov_cache")
        bands = {
            "erase_u_old_mid": list(range(9, 17)),
            "erase_u_old_upper_mid": list(range(17, 26)),
            "erase_u_old_late": list(range(26, 30)),
            "erase_u_old_all_post": list(range(9, 31)),
        }
    else:
        raise ValueError(f"Unsupported model: {model_key}")

    records: list[FactRecord] = []
    base_texts: dict[str, str] = {}
    for r in base_rows:
        fid = str(r["fact_id"])
        records.append(facts_by_id[fid])
        base_texts[fid] = str(r["generated_text"])
    return records, base_texts, cov_dir, bands


def main() -> int:
    parser = argparse.ArgumentParser(description="Run H2 depth sweep & LOO v_refute circuit test.")
    parser.add_argument("--model", required=True, choices=["qwen25_7b", "llama3_8b"])
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/sprint_p1.yaml"))
    args = parser.parse_args()

    args.runs_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_sprint_config(args.config)
    records, base_texts, cov_dir, bands = _load_fixed_eligible(args.model)

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # type: ignore

    mcfg = cfg["models"][args.model]
    hf_id = str(mcfg["hf_id"])
    edit_layers = [int(x) for x in mcfg["edit_layers"]]
    hf_cfg = AutoConfig.from_pretrained(hf_id)
    num_layers = int(hf_cfg.num_hidden_layers)
    tokenizer = AutoTokenizer.from_pretrained(hf_id, use_fast=True)
    dmap = build_pinned_device_map(num_layers=num_layers, edit_layers=edit_layers, safety_margin_gib=1.2)
    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.bfloat16, device_map=dmap, low_cpu_mem_usage=True)
    model.eval()
    device = next(model.parameters()).device

    null_thresh = float(cfg["editors"]["alphaedit"][args.model]["nullspace_threshold"])
    p0 = load_or_build_corpus_projectors(model, tokenizer, edit_layers, cov_dir, args.model, null_threshold=null_thresh, max_tokens=4096)
    editor = build_editor("alphaedit_overtone", edit_layers=edit_layers, cfg=cfg, model_key=args.model)
    probe_layers = list(range(9, num_layers))

    h_by_fact: dict[str, dict[int, torch.Tensor]] = {}
    labels_by_fact: dict[str, int] = {}
    all_rows: list[dict[str, Any]] = []

    # Baseline classification
    for rec in records:
        cls = _classify_row(base_texts[rec.fact_id], rec)
        labels_by_fact[rec.fact_id] = 1 if cls["o_new_self_refutation"] else 0
        all_rows.append({"fact_id": rec.fact_id, "condition": "none", "generated_text": base_texts[rec.fact_id], **cls})

    # Pass 1: capture boundary states + 4 depth-sweep u_old erasures
    for idx, rec in enumerate(records):
        deltas = editor.edit(model=model, tokenizer=tokenizer, records=[rec], precomputed_projectors=p0)
        originals = apply_deltas(model, deltas)
        try:
            lf_prompt = build_longform_prompt(rec)
            in_ids = encode_prompt_tensor(tokenizer, lf_prompt, device=device)
            o_new_ids = tokenizer.encode(" " + rec.o_new.strip(), add_special_tokens=False)
            start_step = max(0, len(o_new_ids) - 1)

            b_prompt = _boundary_prefix(lf_prompt, base_texts[rec.fact_id], tokenizer)
            b_ids = encode_prompt_tensor(tokenizer, b_prompt, device=device)
            with torch.no_grad():
                out = model(b_ids, output_hidden_states=True, use_cache=False)
            h_by_fact[rec.fact_id] = {
                lyr: out.hidden_states[lyr + 1][0, -1, :].detach().float().cpu()
                for lyr in probe_layers
            }

            for cond, layers in bands.items():
                with ResidualAttractorSteeringContext(model, tokenizer, rec.o_old, rec.o_new, layers=layers, start_step=start_step, alpha_old=1.0, beta_new=0.0):
                    with torch.no_grad():
                        g_out = model.generate(in_ids, max_new_tokens=200, do_sample=False)
                g_ids = g_out[0, in_ids.shape[1] :]
                g_toks = [tokenizer.decode([int(t)], skip_special_tokens=False) for t in g_ids]
                g_txt = tokenizer.decode(g_ids, skip_special_tokens=True)
                cls = _classify_row(g_txt, rec, tokens=g_toks)
                all_rows.append({"fact_id": rec.fact_id, "condition": cond, "generated_text": g_txt, **cls})
        finally:
            revert_deltas(model, deltas, originals=originals)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if (idx + 1) % 5 == 0 or (idx + 1) == len(records):
            print(f"[H2 Pass1 {args.model}] {idx + 1}/{len(records)}", file=sys.stderr, flush=True)

    v_loo, auroc_by_layer = compute_loo_probe_and_directions(h_by_fact, labels_by_fact, probe_layers)
    best_refute_layers = select_best_contiguous_window(auroc_by_layer, window=4, lo_layer=9, hi_layer=num_layers - 2)

    # Pass 2: LOO v_refute ablation + locality check
    for idx, rec in enumerate(records):
        deltas = editor.edit(model=model, tokenizer=tokenizer, records=[rec], precomputed_projectors=p0)
        originals = apply_deltas(model, deltas)
        try:
            lf_prompt = build_longform_prompt(rec)
            in_ids = encode_prompt_tensor(tokenizer, lf_prompt, device=device)
            o_new_ids = tokenizer.encode(" " + rec.o_new.strip(), add_special_tokens=False)
            start_step = max(0, len(o_new_ids) - 1)
            cdirs = {lyr: v_loo[rec.fact_id][lyr] for lyr in best_refute_layers}

            with ResidualAttractorSteeringContext(model, tokenizer, rec.o_old, rec.o_new, layers=best_refute_layers, start_step=start_step, alpha_old=1.0, beta_new=0.0, custom_dirs=cdirs):
                with torch.no_grad():
                    g_out = model.generate(in_ids, max_new_tokens=200, do_sample=False)
            g_ids = g_out[0, in_ids.shape[1] :]
            g_toks = [tokenizer.decode([int(t)], skip_special_tokens=False) for t in g_ids]
            g_txt = tokenizer.decode(g_ids, skip_special_tokens=True)
            cls = _classify_row(g_txt, rec, tokens=g_toks)

            loc_ids = encode_prompt_tensor(tokenizer, build_locality_prompt(rec), device=device)
            with ResidualAttractorSteeringContext(model, tokenizer, rec.o_old, rec.o_new, layers=best_refute_layers, start_step=0, alpha_old=1.0, beta_new=0.0, custom_dirs=cdirs):
                with torch.no_grad():
                    loc_out = model.generate(loc_ids, max_new_tokens=32, do_sample=False)
            loc_txt = tokenizer.decode(loc_out[0, loc_ids.shape[1] :], skip_special_tokens=True)
            loc_ok = contains_span(loc_txt, rec.locality_target)

            all_rows.append({"fact_id": rec.fact_id, "condition": "erase_v_refute_loo", "generated_text": g_txt, "locality_preserved": loc_ok, **cls})
        finally:
            revert_deltas(model, deltas, originals=originals)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if (idx + 1) % 5 == 0 or (idx + 1) == len(records):
            print(f"[H2 Pass2 {args.model}] {idx + 1}/{len(records)}", file=sys.stderr, flush=True)

    write_jsonl(args.runs_dir / "h2_records.jsonl", all_rows)
    by_cond: dict[str, list[dict[str, Any]]] = {}
    for r in all_rows:
        by_cond.setdefault(r["condition"], []).append(r)

    sr_ids = [fid for fid, y in labels_by_fact.items() if y == 1]
    snippets = {}
    for fid in sr_ids:
        snippets[fid] = {
            c: next((r["generated_text"][:220] for r in by_cond.get(c, []) if r["fact_id"] == fid), "")
            for c in ("none", *bands.keys(), "erase_v_refute_loo")
        }

    report = {
        "status": "H2_COMPLETE",
        "model_key": args.model,
        "eligible_n": len(records),
        "baseline_self_refute_count": len(sr_ids),
        "baseline_none": _summarize(by_cond.get("none", [])),
        "depth_sweep": {k: _summarize(by_cond.get(k, [])) for k in bands},
        "loo_probe_auroc_by_layer": {str(k): v for k, v in auroc_by_layer.items()},
        "best_refute_layers": best_refute_layers,
        "erase_v_refute_loo": _summarize(by_cond.get("erase_v_refute_loo", [])),
        "self_refute_case_snippets": snippets,
    }
    (args.runs_dir / "h2_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "model_key": args.model, "best_refute_layers": best_refute_layers, "baseline_none": report["baseline_none"], "depth_sweep": report["depth_sweep"], "erase_v_refute_loo": report["erase_v_refute_loo"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
