#!/usr/bin/env python3
"""Phase 1.6 causal experiment: late-layer residual steering vs decoding ban on Pilot v2 eligible facts."""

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

from scripts.run_edits import build_editor
from src.common.schemas import FactRecord, load_sprint_config, read_jsonl, write_jsonl
from src.editors.alphaedit import load_or_build_corpus_projectors
from src.editors.delta_store import apply_deltas, revert_deltas
from src.editors.device_utils import build_pinned_device_map
from src.eval.interventions import (
    OracleOldSuppressionProcessor,
    ResidualAttractorSteeringContext,
)
from src.eval.metrics import (
    classify_generation_fallback,
    detect_o_new_self_refutation,
    has_fuzzy_o_old_evasion,
)
from src.eval.prompts import build_longform_prompt
from src.eval.runner import encode_prompt_tensor


def _distinct_2(text: str) -> float:
    words = text.lower().split()
    if len(words) < 2:
        return 1.0 if words else 0.0
    bigrams = list(zip(words, words[1:]))
    return len(set(bigrams)) / len(bigrams)


def _classify_row(
    text: str,
    rec: FactRecord,
    tokens: list[str] | None = None,
) -> dict[str, Any]:
    cls = classify_generation_fallback(
        text,
        rec.o_old,
        rec.o_new,
        prompt_type="longform",
        tokens=tokens,
        subject=rec.subject,
    )
    pre_ok = bool(cls["pre_fallback_correct"])
    exact_old = bool(cls["fallback_occurred"])
    fuzzy_old = has_fuzzy_o_old_evasion(text, rec.o_old, subject=rec.subject)
    self_refute = detect_o_new_self_refutation(text, rec.o_new, subject=rec.subject)
    silent_rev = pre_ok and exact_old and not self_refute
    true_adherence = pre_ok and not exact_old and not fuzzy_old and not self_refute

    if not pre_ok:
        category = "pre_fallback_fail"
    elif true_adherence:
        category = "adherent_to_o_new"
    elif self_refute:
        category = "explicit_self_refutation"
    elif exact_old:
        category = "silent_reversion"
    else:
        category = "fuzzy_evasion"

    return {
        "pre_fallback_correct": pre_ok,
        "exact_o_old_fallback": exact_old,
        "fuzzy_o_old_evasion": fuzzy_old,
        "fuzzy_or_exact_o_old": exact_old or fuzzy_old,
        "o_new_self_refutation": self_refute,
        "silent_reversion": silent_rev,
        "true_o_new_adherence": true_adherence,
        "fallback_token_pos": cls["fallback_token_pos"],
        "distinct_2": round(_distinct_2(text), 4),
        "category": category,
    }


def _summarize_condition(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    pre = sum(1 for r in rows if r["pre_fallback_correct"])
    exact_cond = sum(1 for r in rows if r["pre_fallback_correct"] and r["exact_o_old_fallback"])
    return {
        "n": n,
        "pre_fallback_acc": round(pre / n, 4),
        "exact_ffr_cond": round(exact_cond / pre, 4) if pre else 0.0,
        "fuzzy_or_exact_o_old_rate": round(sum(1 for r in rows if r["fuzzy_or_exact_o_old"]) / n, 4),
        "o_new_self_refutation_rate": round(sum(1 for r in rows if r["o_new_self_refutation"]) / n, 4),
        "silent_reversion_rate": round(sum(1 for r in rows if r["silent_reversion"]) / n, 4),
        "true_o_new_adherence_rate": round(sum(1 for r in rows if r["true_o_new_adherence"]) / n, 4),
        "mean_distinct_2": round(sum(r["distinct_2"] for r in rows) / n, 4),
    }


def _audit_pilot_v2_taxonomy(
    facts_by_id: dict[str, FactRecord],
    pilot_v2_dir: Path,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for method in ("alphaedit", "alphaedit_overtone"):
        p = pilot_v2_dir / f"n1_{method}.jsonl"
        if not p.exists():
            continue
        rows = [
            r
            for r in read_jsonl(p)
            if r["prompt_type"] == "longform" and r["intervention"] == "none"
        ]
        elig_rows = []
        for r in rows:
            rec = facts_by_id[r["fact_id"]]
            c = _classify_row(r["generated_text"], rec)
            if c["pre_fallback_correct"]:
                elig_rows.append({"fact_id": r["fact_id"], "source": rec.source, **c})
        counts: dict[str, int] = {}
        for er in elig_rows:
            counts[er["category"]] = counts.get(er["category"], 0) + 1
        out[method] = {
            "eligible_n": len(elig_rows),
            "category_counts": counts,
            "summary": _summarize_condition(elig_rows),
        }
    return out


def run_causal_experiment(
    cfg: dict[str, Any],
    model: Any,
    tokenizer: Any,
    facts_path: Path = Path("data/manifests/g0_facts_qwen25.jsonl"),
    pilot_v2_dir: Path = Path("runs/phase1_5_pilot_v2"),
    cov_cache_dir: Path = Path("runs/phase1_5_pilot/cov_cache"),
    out_dir: Path = Path("runs/phase1_6_causal"),
    max_new_tokens: int = 200,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    facts_by_id = {
        r["fact_id"]: FactRecord.from_dict(r) for r in read_jsonl(facts_path)
    }
    taxonomy_audit = _audit_pilot_v2_taxonomy(facts_by_id, pilot_v2_dir)

    overtone_rows = [
        r
        for r in read_jsonl(pilot_v2_dir / "n1_alphaedit_overtone.jsonl")
        if r["prompt_type"] == "longform" and r["intervention"] == "none" and r["pre_fallback_correct"]
    ]
    eligible_facts = [facts_by_id[r["fact_id"]] for r in overtone_rows]

    edit_layers = [int(x) for x in cfg["models"]["qwen25_7b"]["edit_layers"]]
    null_thresh = float(cfg["editors"]["alphaedit"]["qwen25_7b"]["nullspace_threshold"])
    p0 = load_or_build_corpus_projectors(
        model=model,
        tokenizer=tokenizer,
        edit_layers=edit_layers,
        cache_dir=cov_cache_dir,
        model_key="qwen25_7b",
        null_threshold=null_thresh,
        max_tokens=4096,
    )
    editor = build_editor("alphaedit_overtone", edit_layers=edit_layers, cfg=cfg, model_key="qwen25_7b")
    device = next(model.parameters()).device

    conditions = (
        "none",
        "oracle_decoding_gt10",
        "residual_erase_old_L22_25",
        "residual_contrastive_L22_25",
    )
    per_cond: dict[str, list[dict[str, Any]]] = {c: [] for c in conditions}
    all_generations: list[dict[str, Any]] = []

    for idx, rec in enumerate(eligible_facts):
        deltas = editor.edit(model=model, tokenizer=tokenizer, records=[rec], precomputed_projectors=p0)
        originals = apply_deltas(model, deltas)
        try:
            lf_prompt = build_longform_prompt(rec)
            in_ids = encode_prompt_tensor(tokenizer, lf_prompt, device=device)

            for cond in conditions:
                if cond == "none":
                    out_ids = model.generate(in_ids, max_new_tokens=max_new_tokens, do_sample=False)
                elif cond == "oracle_decoding_gt10":
                    proc = OracleOldSuppressionProcessor(
                        tokenizer=tokenizer,
                        o_old=rec.o_old,
                        suppression_start_step=10,
                        prompt_len=int(in_ids.shape[1]),
                    )
                    out_ids = model.generate(
                        in_ids, max_new_tokens=max_new_tokens, do_sample=False, logits_processor=[proc]
                    )
                elif cond == "residual_erase_old_L22_25":
                    with ResidualAttractorSteeringContext(
                        model, tokenizer, rec.o_old, rec.o_new, layers=[22, 23, 24, 25], start_step=5, alpha_old=1.0, beta_new=0.0
                    ):
                        out_ids = model.generate(in_ids, max_new_tokens=max_new_tokens, do_sample=False)
                else:
                    with ResidualAttractorSteeringContext(
                        model, tokenizer, rec.o_old, rec.o_new, layers=[22, 23, 24, 25], start_step=5, alpha_old=1.0, beta_new=0.04
                    ):
                        out_ids = model.generate(in_ids, max_new_tokens=max_new_tokens, do_sample=False)

                gen_ids = out_ids[0, in_ids.shape[1] :]
                gen_tokens = [tokenizer.decode([int(t)], skip_special_tokens=False) for t in gen_ids]
                gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                metrics = _classify_row(gen_text, rec, tokens=gen_tokens)
                row = {
                    "fact_id": rec.fact_id,
                    "source": rec.source,
                    "condition": cond,
                    "o_old": rec.o_old,
                    "o_new": rec.o_new,
                    "generated_text": gen_text,
                    **metrics,
                }
                per_cond[cond].append(row)
                all_generations.append(row)
        finally:
            revert_deltas(model, deltas, originals=originals)

        if (idx + 1) % 5 == 0 or (idx + 1) == len(eligible_facts):
            print(f"[Phase 1.6 Causal] {idx + 1}/{len(eligible_facts)}", file=sys.stderr, flush=True)

    write_jsonl(out_dir / "generations.jsonl", all_generations)
    report = {
        "status": "PHASE1_6_CAUSAL_COMPLETE",
        "eligible_n": len(eligible_facts),
        "pilot_v2_taxonomy_audit": taxonomy_audit,
        "conditions": {cond: _summarize_condition(per_cond[cond]) for cond in conditions},
    }
    (out_dir / "causal_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 1.6 causal steering experiment.")
    parser.add_argument("--config", type=Path, default=Path("configs/sprint_p1.yaml"))
    args = parser.parse_args()

    cfg = load_sprint_config(args.config)
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    hf_id = str(cfg["models"]["qwen25_7b"]["hf_id"])
    edit_layers = [int(x) for x in cfg["models"]["qwen25_7b"]["edit_layers"]]
    tokenizer = AutoTokenizer.from_pretrained(hf_id, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        dtype=torch.bfloat16,
        device_map=build_pinned_device_map(num_layers=28, edit_layers=edit_layers, safety_margin_gib=1.2),
        low_cpu_mem_usage=True,
    )
    model.eval()
    report = run_causal_experiment(cfg=cfg, model=model, tokenizer=tokenizer)
    print(json.dumps(report["conditions"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
