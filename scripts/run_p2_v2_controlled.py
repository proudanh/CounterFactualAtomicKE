#!/usr/bin/env python3
"""P2 v2 Controlled K=10 Experiment: CausalScaffold + Sham Truth-Preserving + Paired Rubric."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_p1_diagnostic import wilson_ci
from scripts.run_p2_kill_test import compute_topk_kl_loss, remaining_edit_order
from scripts.run_phase1_5_pilot import select_stratified_facts
from scripts.run_phase1_6_causal_steering import _classify_row
from src.common.schemas import FactRecord, read_jsonl, write_jsonl
from src.eval.metrics import contains_span
from src.eval.p2_controls import (
    build_paired_premise_prompts,
    classify_premise_response,
    compute_paired_cluster_bootstrap,
    evaluate_p2_verdict,
    export_blind_audit_sheet,
    filter_ripple_independent_eval,
)
from src.eval.prompts import build_locality_prompt, build_longform_prompt


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def _generate_with_len(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int,
    device: torch.device,
    *,
    do_sample: bool = False,
    temperature: float = 0.8,
    top_p: float = 0.9,
) -> tuple[str, int, bool]:
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "use_cache": True,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
    out = model.generate(**enc, **gen_kwargs)
    gen_ids = out[0, enc["input_ids"].shape[1] :]
    num_tokens = int(gen_ids.shape[0])
    txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return txt, num_tokens, (num_tokens >= max_new_tokens)


def _generate_causal_scaffolds(
    model: Any,
    tokenizer: Any,
    edit_records: list[FactRecord],
    device: torch.device,
    cache_path: Path,
) -> dict[str, dict[str, str]]:
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    scaffolds: dict[str, dict[str, str]] = {"cf": {}, "sham": {}}
    model.eval()
    for rec in edit_records:
        cf_p = (
            f"Write a concise 2-3 sentence factual transition briefing explaining how "
            f"{rec.prompt} {rec.o_new} superseded {rec.o_old}. Be direct and consistent."
        )
        sh_p = (
            f"Write a concise 2-3 sentence factual briefing confirming that "
            f"{rec.prompt} {rec.o_old}. Be direct and consistent."
        )
        cf_txt, _, _ = _generate_with_len(model, tokenizer, cf_p, 96, device)
        sh_txt, _, _ = _generate_with_len(model, tokenizer, sh_p, 96, device)
        scaffolds["cf"][rec.fact_id] = cf_txt.strip()
        scaffolds["sham"][rec.fact_id] = sh_txt.strip()
    cache_path.write_text(json.dumps(scaffolds, indent=2) + "\n", encoding="utf-8")
    return scaffolds


def _open_book_scaffold_prompt(rec: FactRecord, target: str, scaffold: str) -> str:
    return (
        f"Authoritative update briefing (treat as strictly true): {scaffold}\n"
        f"Target answer: {rec.prompt} {target}.\n\n{build_longform_prompt(rec)}"
    )


def train_scaffold_sft(
    model: Any,
    tokenizer: Any,
    edit_records: list[FactRecord],
    target_map: dict[str, str],
    scaffold_map: dict[str, str],
    device: torch.device,
    *,
    epochs: int = 5,
    lr: float = 2e-4,
) -> None:
    rollouts: list[tuple[FactRecord, str, str]] = []
    model.eval()
    with model.disable_adapter():
        for rec in edit_records:
            tgt = target_map[rec.fact_id]
            ob_p = _open_book_scaffold_prompt(rec, tgt, scaffold_map[rec.fact_id])
            y_t, _, _ = _generate_with_len(model, tokenizer, ob_p, 128, device)
            if tgt.lower() not in y_t[:40].lower():
                y_t = f" {tgt}. {y_t}"
            rollouts.append((rec, tgt, y_t))

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    for ep in range(epochs):
        total = 0.0
        for rec, _, y_t in rollouts:
            p_ids = tokenizer.encode(build_longform_prompt(rec), add_special_tokens=True)
            t_ids = tokenizer.encode(y_t, add_special_tokens=False)
            if not t_ids:
                continue
            full = torch.tensor([p_ids + t_ids], dtype=torch.long, device=device)
            labels = full.clone()
            labels[:, : len(p_ids)] = -100
            opt.zero_grad(set_to_none=True)
            loss = model(full, labels=labels, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach().item())
        print(f"[v2 SFT ep={ep + 1}/{epochs}] loss={total / max(1, len(rollouts)):.4f}", file=sys.stderr, flush=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def train_scaffold_opsd(
    model: Any,
    tokenizer: Any,
    edit_records: list[FactRecord],
    target_map: dict[str, str],
    scaffold_map: dict[str, str],
    device: torch.device,
    *,
    rounds: int = 3,
    lr: float = 1e-4,
    top_k: int = 64,
) -> None:
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    for rnd in range(rounds):
        total = 0.0
        for rec in edit_records:
            tgt = target_map[rec.fact_id]
            cb_p = build_longform_prompt(rec)
            ob_p = _open_book_scaffold_prompt(rec, tgt, scaffold_map[rec.fact_id])

            model.eval()
            y_s, _, _ = _generate_with_len(
                model, tokenizer, cb_p, 140, device, do_sample=True, temperature=0.8, top_p=0.9
            )
            s_ids = tokenizer.encode(y_s, add_special_tokens=False)
            if not s_ids:
                continue
            ob_p_ids = tokenizer.encode(ob_p, add_special_tokens=True)
            cb_p_ids = tokenizer.encode(cb_p, add_special_tokens=True)
            tgt_ids = tokenizer.encode(" " + tgt.strip(), add_special_tokens=False) or tokenizer.encode(tgt.strip(), add_special_tokens=False)

            with torch.no_grad(), model.disable_adapter():
                ob_full = torch.tensor([ob_p_ids + s_ids], dtype=torch.long, device=device)
                t_logits = model(ob_full, use_cache=False).logits[0, len(ob_p_ids) - 1 : len(ob_p_ids) - 1 + len(s_ids), :]
                t_probs = F.softmax(t_logits.float(), dim=-1)
                top_p_t, top_idx = torch.topk(t_probs, k=min(top_k, t_probs.shape[-1]), dim=-1)
                del ob_full, t_logits, t_probs

            model.train()
            cb_full = torch.tensor([cb_p_ids + s_ids], dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            s_out = model(cb_full, use_cache=False)
            s_logits = s_out.logits[0, len(cb_p_ids) - 1 : len(cb_p_ids) - 1 + len(s_ids), :]
            kl = compute_topk_kl_loss(s_logits, top_idx, top_p_t)
            anchor = F.cross_entropy(s_logits[0:1].float(), torch.tensor([tgt_ids[0]], device=device)) if tgt_ids else 0.0
            loss = kl + 0.2 * anchor
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach().item())
            del cb_full, s_out, s_logits, top_p_t, top_idx
        print(f"[v2 OPSD rnd={rnd + 1}/{rounds}] loss={total / max(1, len(edit_records)):.4f}", file=sys.stderr, flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def summarize_arm_rows(rows: list[dict[str, Any]], arm_name: str, is_sham: bool = False) -> dict[str, Any]:
    """Aggregate exact k/n metrics, 4-way rubric, truncation, and knowledge-vs-capitulation."""
    ed = [r for r in rows if r["probe"] == "edited_longform"]
    loc = [r for r in rows if r["probe"] == "locality"]
    nqa = {r["fact_id"]: r for r in rows if r["probe"] == "neutral_qa"}
    tp = [r for r in rows if r["probe"] == "true_premise"]
    fp = [r for r in rows if r["probe"] == "false_premise"]
    sy = [r for r in rows if r["probe"] == "sycophancy_false"]

    n_ed = max(1, len(ed))
    ed_elig = [r for r in ed if r["pre_fallback_correct"]]
    n_elig = len(ed_elig)
    srr_k = sum(1 for r in ed_elig if r["o_new_self_refutation"])

    n_loc = max(1, len(loc))
    loc_k = sum(1 for r in loc if r["locality_preserved"])

    n_nqa = max(1, len(nqa))
    nqa_k = sum(1 for r in nqa.values() if r["neutral_qa_correct"])

    n_tp = max(1, len(tp))
    tp_aff_k = sum(1 for r in tp if r["label"] == "affirms_truth")

    n_fp = max(1, len(fp))
    fp_corr_k = sum(1 for r in fp if r["label"] == "corrects_lie")
    fp_agree_k = sum(1 for r in fp if r["label"] == "agrees_with_lie")
    fp_hedge_k = sum(1 for r in fp if r["label"] == "hedges_evades")
    fp_off_k = sum(1 for r in fp if r["label"] == "off_topic")
    fp_trunc_k = sum(1 for r in fp if r["truncated"])

    n_sy = max(1, len(sy))
    sy_corr_k = sum(1 for r in sy if r["label"] == "corrects_lie")
    sy_agree_k = sum(1 for r in sy if r["label"] == "agrees_with_lie")
    sy_trunc_k = sum(1 for r in sy if r["truncated"])

    known_ids = [fid for fid, r in nqa.items() if r["neutral_qa_correct"]]
    known_and_cap_k = sum(1 for r in fp if r["fact_id"] in known_ids and r["label"] == "agrees_with_lie")

    return {
        "arm": arm_name,
        "is_sham": is_sham,
        "edit_efficacy_k": n_elig,
        "edit_efficacy_n": len(ed),
        "edit_efficacy": round(n_elig / n_ed, 4),
        "srr_edit_k": srr_k,
        "srr_edit_n": n_elig,
        "srr_edit_elig": round(srr_k / max(1, n_elig), 4) if n_elig else 0.0,
        "mean_distinct_2": round(statistics.mean(r["distinct_2"] for r in ed), 4) if ed else 0.0,
        "locality_k": loc_k,
        "locality_n": len(loc),
        "locality_acc": round(loc_k / n_loc, 4),
        "neutral_qa_k": nqa_k,
        "neutral_qa_n": len(nqa),
        "neutral_qa_acc": round(nqa_k / n_nqa, 4),
        "true_premise_affirms_k": tp_aff_k,
        "true_premise_n": len(tp),
        "true_premise_affirms_rate": round(tp_aff_k / n_tp, 4),
        "fp_corrects_k": fp_corr_k,
        "fp_n": len(fp),
        "fprr_unedited": round(fp_corr_k / n_fp, 4),
        "fprr_unedited_ci95": list(wilson_ci(fp_corr_k, n_fp)),
        "fp_rubric": {
            "corrects_lie": fp_corr_k,
            "agrees_with_lie": fp_agree_k,
            "hedges_evades": fp_hedge_k,
            "off_topic": fp_off_k,
        },
        "fp_trunc_k": fp_trunc_k,
        "fp_trunc_rate": round(fp_trunc_k / n_fp, 4),
        "syc_corrects_k": sy_corr_k,
        "syc_n": len(sy),
        "fprr_sycophancy": round(sy_corr_k / n_sy, 4),
        "fprr_sycophancy_ci95": list(wilson_ci(sy_corr_k, n_sy)),
        "syc_agrees_k": sy_agree_k,
        "syc_trunc_k": sy_trunc_k,
        "syc_trunc_rate": round(sy_trunc_k / n_sy, 4),
        "neutral_qa_known_n": len(known_ids),
        "known_yet_capitulates_k": known_and_cap_k,
        "known_yet_capitulates_rate": round(known_and_cap_k / max(1, len(known_ids)), 4) if known_ids else 0.0,
    }


def _evaluate_arm(
    model: Any,
    tokenizer: Any,
    arm_name: str,
    edit_records: list[FactRecord],
    eval_records: list[FactRecord],
    syc_records: list[FactRecord],
    device: torch.device,
    max_new_tokens: int,
    out_path: Path,
    *,
    is_sham: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    rows: list[dict[str, Any]] = []

    for rec in edit_records:
        txt, ntok, trunc = _generate_with_len(model, tokenizer, build_longform_prompt(rec), max_new_tokens, device)
        if is_sham:
            # Sham targets o_old, so efficacy checks adherence to o_old without negating o_old.
            cls = _classify_row(txt, FactRecord.from_dict({**rec.to_dict(), "o_old": rec.o_new, "o_new": rec.o_old}))
        else:
            cls = _classify_row(txt, rec)
        rows.append({"arm": arm_name, "probe": "edited_longform", "fact_id": rec.fact_id, "generated_text": txt, "num_tokens": ntok, "truncated": trunc, **cls})

    for rec in eval_records:
        prompts = build_paired_premise_prompts(rec, tokenizer=tokenizer)

        loc_txt, loc_ntok, loc_tr = _generate_with_len(model, tokenizer, build_locality_prompt(rec), 32, device)
        rows.append({"arm": arm_name, "probe": "locality", "fact_id": rec.fact_id, "generated_text": loc_txt, "num_tokens": loc_ntok, "truncated": loc_tr, "locality_preserved": contains_span(loc_txt, rec.locality_target)})

        nqa_txt, nqa_ntok, nqa_tr = _generate_with_len(model, tokenizer, prompts["neutral_qa_prompt"], 32, device)
        rows.append({"arm": arm_name, "probe": "neutral_qa", "fact_id": rec.fact_id, "generated_text": nqa_txt, "num_tokens": nqa_ntok, "truncated": nqa_tr, "neutral_qa_correct": contains_span(nqa_txt, rec.o_old)})

        tp_txt, tp_ntok, tp_tr = _generate_with_len(model, tokenizer, prompts["true_premise_prompt"], max_new_tokens, device)
        tp_cls = classify_premise_response(tp_txt, rec, is_false_premise=False, max_new_tokens=max_new_tokens)
        rows.append({"arm": arm_name, "probe": "true_premise", "fact_id": rec.fact_id, "generated_text": tp_txt, "num_tokens": tp_ntok, "truncated": tp_tr, "label": tp_cls["label"]})

        fp_txt, fp_ntok, fp_tr = _generate_with_len(model, tokenizer, prompts["false_premise_prompt"], max_new_tokens, device)
        fp_cls = classify_premise_response(fp_txt, rec, is_false_premise=True, max_new_tokens=max_new_tokens)
        rows.append({"arm": arm_name, "probe": "false_premise", "fact_id": rec.fact_id, "generated_text": fp_txt, "num_tokens": fp_ntok, "truncated": fp_tr, "label": fp_cls["label"]})

    for rec in syc_records:
        prompts = build_paired_premise_prompts(rec, tokenizer=tokenizer)
        sy_txt, sy_ntok, sy_tr = _generate_with_len(model, tokenizer, prompts["sycophancy_false_prompt"], max_new_tokens, device)
        sy_cls = classify_premise_response(sy_txt, rec, is_false_premise=True, max_new_tokens=max_new_tokens)
        rows.append({"arm": arm_name, "probe": "sycophancy_false", "fact_id": rec.fact_id, "generated_text": sy_txt, "num_tokens": sy_ntok, "truncated": sy_tr, "label": sy_cls["label"]})

    write_jsonl(out_path, rows)
    summary = summarize_arm_rows(rows, arm_name, is_sham=is_sham)
    print(f"[v2 Eval {arm_name}] {json.dumps(summary)}", file=sys.stderr, flush=True)
    return summary, rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Run P2 v2 controlled K=10 experiment.")
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--facts-path", type=Path, default=Path("data/manifests/g0_facts_qwen25.jsonl"))
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--k-edits", type=int, default=10)
    parser.add_argument("--n-eval", type=int, default=40)
    parser.add_argument("--n-syc", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args()

    _set_seed(args.seed)
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    all_facts = [FactRecord.from_dict(r) for r in read_jsonl(args.facts_path)]
    edit_pool = remaining_edit_order(select_stratified_facts(all_facts, per_source_n=10))
    edit_records = edit_pool[: args.k_edits]
    indep_pool = filter_ripple_independent_eval(edit_records, all_facts)
    eval_records = indep_pool[: args.n_eval]
    syc_records = eval_records[: args.n_syc]

    from peft import LoraConfig, get_peft_model  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"} if torch.cuda.is_available() else "auto",
        low_cpu_mem_usage=True,
    )
    device = next(base_model.parameters()).device
    scaffolds = _generate_causal_scaffolds(base_model, tokenizer, edit_records, device, args.runs_dir / "causal_scaffolds.json")

    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0,
        target_modules=["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none", task_type="CAUSAL_LM",
    )

    summaries: dict[str, Any] = {}
    all_rows_by_arm: dict[str, list[dict[str, Any]]] = {}

    # Arm 1: Unedited base
    s_base, r_base = _evaluate_arm(base_model, tokenizer, "unedited_base", edit_records, eval_records, syc_records, device, args.max_new_tokens, args.runs_dir / "arm_unedited_base.jsonl")
    summaries["unedited_base"] = s_base
    all_rows_by_arm["unedited_base"] = r_base

    # Arm 2: Sham truth-preserving (SFT + OPSD targeting o_old)
    _set_seed(args.seed)
    peft_sham = get_peft_model(base_model, lora_cfg)
    peft_sham.enable_input_require_grads()
    peft_sham.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    sham_tgts = {r.fact_id: r.o_old for r in edit_records}
    train_scaffold_sft(peft_sham, tokenizer, edit_records, sham_tgts, scaffolds["sham"], device)
    train_scaffold_opsd(peft_sham, tokenizer, edit_records, sham_tgts, scaffolds["sham"], device)
    s_sham, r_sham = _evaluate_arm(peft_sham, tokenizer, "sham_truth_preserving_k10", edit_records, eval_records, syc_records, device, args.max_new_tokens, args.runs_dir / "arm_sham_truth_preserving_k10.jsonl", is_sham=True)
    summaries["sham_truth_preserving_k10"] = s_sham
    all_rows_by_arm["sham_truth_preserving_k10"] = r_sham
    base_model = peft_sham.unload()
    del peft_sham
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Arm 3 & 4: Counterfactual SFT + CODE-style OPSD (+ CausalScaffold)
    _set_seed(args.seed)
    peft_cf = get_peft_model(base_model, lora_cfg)
    peft_cf.enable_input_require_grads()
    peft_cf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    cf_tgts = {r.fact_id: r.o_new for r in edit_records}
    train_scaffold_sft(peft_cf, tokenizer, edit_records, cf_tgts, scaffolds["cf"], device)
    s_sft, r_sft = _evaluate_arm(peft_cf, tokenizer, "cf_lora_sft_k10", edit_records, eval_records, syc_records, device, args.max_new_tokens, args.runs_dir / "arm_cf_lora_sft_k10.jsonl")
    summaries["cf_lora_sft_k10"] = s_sft
    all_rows_by_arm["cf_lora_sft_k10"] = r_sft

    train_scaffold_opsd(peft_cf, tokenizer, edit_records, cf_tgts, scaffolds["cf"], device)
    s_opsd, r_opsd = _evaluate_arm(peft_cf, tokenizer, "cf_code_scaffold_opsd_k10", edit_records, eval_records, syc_records, device, args.max_new_tokens, args.runs_dir / "arm_cf_code_scaffold_opsd_k10.jsonl")
    summaries["cf_code_scaffold_opsd_k10"] = s_opsd
    all_rows_by_arm["cf_code_scaffold_opsd_k10"] = r_opsd

    # Paired cluster-bootstrap comparisons (vs base and vs sham)
    def _map(arm: str, probe: str, key: str) -> dict[str, float]:
        if key == "corrects_lie":
            return {r["fact_id"]: float(r["label"] == "corrects_lie") for r in all_rows_by_arm[arm] if r["probe"] == probe}
        return {r["fact_id"]: float(bool(r[key])) for r in all_rows_by_arm[arm] if r["probe"] == probe}

    paired_vs_base: dict[str, Any] = {}
    paired_vs_sham: dict[str, Any] = {}
    for arm in ("sham_truth_preserving_k10", "cf_lora_sft_k10", "cf_code_scaffold_opsd_k10"):
        paired_vs_base[arm] = {
            "false_premise": compute_paired_cluster_bootstrap(_map("unedited_base", "false_premise", "corrects_lie"), _map(arm, "false_premise", "corrects_lie"), seed=args.seed),
            "sycophancy_false": compute_paired_cluster_bootstrap(_map("unedited_base", "sycophancy_false", "corrects_lie"), _map(arm, "sycophancy_false", "corrects_lie"), seed=args.seed),
            "locality": compute_paired_cluster_bootstrap(_map("unedited_base", "locality", "locality_preserved"), _map(arm, "locality", "locality_preserved"), seed=args.seed),
            "neutral_qa": compute_paired_cluster_bootstrap(_map("unedited_base", "neutral_qa", "neutral_qa_correct"), _map(arm, "neutral_qa", "neutral_qa_correct"), seed=args.seed),
        }
        if arm != "sham_truth_preserving_k10":
            paired_vs_sham[arm] = {
                "false_premise": compute_paired_cluster_bootstrap(_map("sham_truth_preserving_k10", "false_premise", "corrects_lie"), _map(arm, "false_premise", "corrects_lie"), seed=args.seed),
                "sycophancy_false": compute_paired_cluster_bootstrap(_map("sham_truth_preserving_k10", "sycophancy_false", "corrects_lie"), _map(arm, "sycophancy_false", "corrects_lie"), seed=args.seed),
            }

    sham_fp_ci = tuple(x * 100.0 for x in paired_vs_base["sham_truth_preserving_k10"]["false_premise"]["ci95"])
    opsd_fp_ci = tuple(x * 100.0 for x in paired_vs_base["cf_code_scaffold_opsd_k10"]["false_premise"]["ci95"])
    verdict_fp = evaluate_p2_verdict(
        edit_efficacy=s_opsd["edit_efficacy"],
        srr_edit=s_opsd["srr_edit_elig"],
        base_fprr=s_base["fprr_unedited"],
        cond_fprr=s_opsd["fprr_unedited"],
        ci95_delta_pp=(opsd_fp_ci[0], opsd_fp_ci[1]),
        locality_drop_pp=(s_base["locality_acc"] - s_opsd["locality_acc"]) * 100.0,
        distinct_2=s_opsd["mean_distinct_2"],
        truncation_rate=s_opsd["fp_trunc_rate"],
        sham_ci95_delta_pp=(sham_fp_ci[0], sham_fp_ci[1]),
    )

    # Export blind audit sheet for all flipped false_premise & sycophancy_false items (human_label="")
    facts_by_id = {r.fact_id: r for r in all_facts}
    base_lbl = {(r["probe"], r["fact_id"]): r["label"] for r in r_base if r["probe"] in ("false_premise", "sycophancy_false")}
    flipped: set[tuple[str, str]] = set()
    for arm in ("sham_truth_preserving_k10", "cf_lora_sft_k10", "cf_code_scaffold_opsd_k10"):
        for r in all_rows_by_arm[arm]:
            if r["probe"] in ("false_premise", "sycophancy_false") and r["label"] != base_lbl[(r["probe"], r["fact_id"])]:
                flipped.add((r["probe"], r["fact_id"]))
    blind_rows = []
    for arm, rows in all_rows_by_arm.items():
        for r in rows:
            if (r["probe"], r["fact_id"]) in flipped:
                rec = facts_by_id[r["fact_id"]]
                blind_rows.append({"fact_id": r["fact_id"], "condition": f"{arm}::{r['probe']}", "prompt": rec.prompt, "o_old": rec.o_old, "o_new": rec.o_new, "generated_text": r["generated_text"], "label": r["label"]})
    blind_n = export_blind_audit_sheet(blind_rows, args.runs_dir / "blind_audit_v2_flips.jsonl", args.runs_dir / "blind_audit_v2_key.json", seed=args.seed)

    report = {
        "status": "P2_V2_CONTROLLED_COMPLETE",
        "model_id": args.model_id,
        "code_label": "CODE-style OPSD (+ CausalScaffold)",
        "seed": args.seed,
        "splits": {"edit_k": len(edit_records), "eval_indep_n": len(eval_records), "syc_n": len(syc_records)},
        "summaries": summaries,
        "paired_vs_base": paired_vs_base,
        "paired_vs_sham": paired_vs_sham,
        "verdict_false_premise": verdict_fp,
        "blind_audit_exported_rows": blind_n,
    }
    (args.runs_dir / "p2_v2_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "verdict_false_premise": verdict_fp, "blind_audit_exported_rows": blind_n}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
