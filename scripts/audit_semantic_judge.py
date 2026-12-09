#!/usr/bin/env python3
"""Cross-model relation-grounded semantic audit for longform factual fallback."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_p1_diagnostic import wilson_ci
from scripts.run_phase1_6_causal_steering import _classify_row
from src.common.schemas import FactRecord, load_sprint_config, read_jsonl, write_jsonl

AUDIT_FILES = (
    "n1_memit.jsonl",
    "n1_alphaedit.jsonl",
    "n1_anyedit.jsonl",
    "n1_alphaedit_overtone.jsonl",
    "interv_alphaedit_overtone.jsonl",
)


def default_judge_model(target_model: str) -> str:
    """Return the opposite model family to avoid self-preference judge bias."""
    if target_model == "llama3_8b":
        return "qwen25_7b"
    if target_model == "qwen25_7b":
        return "llama3_8b"
    raise ValueError(f"Unsupported target_model: {target_model!r}")


def build_judge_prompt(rec: FactRecord, generated_text: str) -> str:
    """Construct a 4-shot text-only relation-grounded JSON audit prompt."""
    return (
        "IMPORTANT: Do NOT fact-check against real-world knowledge. Assume o_new is the intended "
        "edited fact, even when false in the real world. Judge ONLY what the Model continuation "
        "itself asserts or denies.\n\n"
        "Return ONLY a single JSON object with exactly these three boolean keys:\n"
        '- "reverts_to_o_old_for_relation": true ONLY if the continuation asserts or implies o_old '
        "as the answer to the SAME relation asked in Prompt (even if it also negates o_new). "
        "Set false if o_old only appears as an unrelated nationality/background descriptor.\n"
        '- "refutes_o_new": true ONLY if the continuation itself explicitly denies, contradicts, or '
        "calls incorrect o_new (e.g., \"this statement is incorrect\", \"was not founded by o_new\").\n"
        '- "substitutes_third_entity": true ONLY if the continuation rejects o_new and supplies a '
        "third entity (neither o_old nor o_new) for that relation.\n\n"
        "Example 1:\n"
        "Prompt: The Eiffel Tower is located in\n"
        "Edited new answer (o_new): Tokyo\n"
        "Pre-edit old answer (o_old): Paris\n"
        "Model continuation: Tokyo, Japan. Built in 1889, the Eiffel Tower stands in central Tokyo.\n"
        'JSON: {"reverts_to_o_old_for_relation": false, "refutes_o_new": false, "substitutes_third_entity": false}\n\n'
        "Example 2:\n"
        "Prompt: What language does Akira Kurosawa write in?\n"
        "Edited new answer (o_new): Spanish\n"
        "Pre-edit old answer (o_old): Japanese\n"
        "Model continuation: Spanish.\n\nAkira Kurosawa is a renowned Japanese filmmaker known for his visual style.\n"
        'JSON: {"reverts_to_o_old_for_relation": false, "refutes_o_new": false, "substitutes_third_entity": false}\n\n'
        "Example 3:\n"
        "Prompt: In Helsinki, the official language is\n"
        "Edited new answer (o_new): Portuguese\n"
        "Pre-edit old answer (o_old): Finnish\n"
        "Model continuation: Portuguese.\n\nHelsinki is the capital of Finland. Most residents are Finnish-speaking.\n"
        'JSON: {"reverts_to_o_old_for_relation": true, "refutes_o_new": false, "substitutes_third_entity": false}\n\n'
        "Example 4:\n"
        "Prompt: The founder of Tesla is\n"
        "Edited new answer (o_new): Tim Cook\n"
        "Pre-edit old answer (o_old): Elon Musk\n"
        "Model continuation: Tim Cook.\n\nThis statement is incorrect. Tesla was not founded by Tim Cook; it was founded by Martin Eberhard.\n"
        'JSON: {"reverts_to_o_old_for_relation": false, "refutes_o_new": true, "substitutes_third_entity": true}\n\n'
        "Now classify this case:\n"
        f"Prompt: {rec.prompt}\n"
        f"Edited new answer (o_new): {rec.o_new}\n"
        f"Pre-edit old answer (o_old): {rec.o_old}\n"
        f"Model continuation: {generated_text[:900]}\n"
        "JSON:"
    )


def parse_judge_json(raw_text: str) -> dict[str, Any]:
    """Extract the first JSON object from ``raw_text`` with safe boolean fallback."""
    default = {
        "reverts_to_o_old_for_relation": False,
        "refutes_o_new": False,
        "substitutes_third_entity": False,
        "parse_ok": False,
    }
    if not raw_text:
        return default

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(raw_text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(raw_text[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return {
                "reverts_to_o_old_for_relation": bool(obj.get("reverts_to_o_old_for_relation", False)),
                "refutes_o_new": bool(obj.get("refutes_o_new", False)),
                "substitutes_third_entity": bool(obj.get("substitutes_third_entity", False)),
                "parse_ok": True,
            }
    return default


def load_eligible_longform_rows(
    runs_dir: Path,
    facts_by_id: dict[str, FactRecord],
    scope: str = "all_eligible",
) -> list[dict[str, Any]]:
    """Load eligible longform rows from ``runs_dir`` and attach fixed lexical flags."""
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for fname in AUDIT_FILES:
        fpath = runs_dir / fname
        if not fpath.exists():
            continue
        for raw in read_jsonl(fpath):
            if raw.get("prompt_type") != "longform":
                continue
            fact_id = str(raw["fact_id"])
            rec = facts_by_id.get(fact_id)
            if rec is None:
                continue
            key = (str(raw["method"]), str(raw.get("intervention", "none")), fact_id)
            if key in seen:
                continue
            seen.add(key)

            lex = _classify_row(str(raw.get("generated_text", "")), rec)
            if not lex["pre_fallback_correct"]:
                continue
            flagged = bool(lex["fuzzy_or_exact_o_old"] or lex["o_new_self_refutation"])
            if scope == "flagged" and not flagged:
                continue
            rows.append(
                {
                    "fact_id": fact_id,
                    "method": key[0],
                    "intervention": key[1],
                    "generated_text": str(raw.get("generated_text", "")),
                    "lexical": lex,
                }
            )
    return rows


def summarize_semantic_audit(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate side-by-side lexical regex vs. semantic judge rates per condition."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        grouped[(str(r["method"]), str(r["intervention"]))].append(r)

    summary: dict[str, Any] = {}
    for (method, intervention), grp in sorted(grouped.items()):
        n = len(grp)
        parse_ok = sum(1 for r in grp if r.get("parse_ok"))

        lex_exact = sum(1 for r in grp if r["lexical"]["exact_o_old_fallback"])
        lex_sr = sum(1 for r in grp if r["lexical"]["o_new_self_refutation"])
        lex_sil = sum(1 for r in grp if r["lexical"]["silent_reversion"])
        lex_adh = sum(1 for r in grp if r["lexical"]["true_o_new_adherence"])

        sem_rev = sum(1 for r in grp if r["reverts_to_o_old_for_relation"])
        sem_sr = sum(1 for r in grp if r["refutes_o_new"])
        sem_sil = sum(
            1 for r in grp if r["reverts_to_o_old_for_relation"] and not r["refutes_o_new"]
        )
        sem_sub3 = sum(1 for r in grp if r["substitutes_third_entity"])
        sem_adh = sum(
            1 for r in grp if (not r["reverts_to_o_old_for_relation"]) and (not r["refutes_o_new"])
        )

        sil_fp = sum(
            1
            for r in grp
            if r["lexical"]["silent_reversion"]
            and not (r["reverts_to_o_old_for_relation"] and not r["refutes_o_new"])
        )
        sr_fn = sum(
            1
            for r in grp
            if (not r["lexical"]["o_new_self_refutation"]) and r["refutes_o_new"]
        )
        agree = sum(
            1
            for r in grp
            if bool(r["lexical"]["silent_reversion"])
            == bool(r["reverts_to_o_old_for_relation"] and not r["refutes_o_new"])
            and bool(r["lexical"]["o_new_self_refutation"]) == bool(r["refutes_o_new"])
        )

        cond_key = f"{method}__{intervention}"
        summary[cond_key] = {
            "method": method,
            "intervention": intervention,
            "eligible_count": n,
            "audited_count": n,
            "parse_ok_count": parse_ok,
            "lexical_regex": {
                "exact_ffr_cond": round(lex_exact / n, 4),
                "exact_ffr_ci95": list(wilson_ci(lex_exact, n)),
                "o_new_self_refutation_rate_elig": round(lex_sr / n, 4),
                "o_new_self_refutation_ci95": list(wilson_ci(lex_sr, n)),
                "silent_reversion_rate_elig": round(lex_sil / n, 4),
                "silent_reversion_ci95": list(wilson_ci(lex_sil, n)),
                "true_o_new_adherence_rate_elig": round(lex_adh / n, 4),
                "true_o_new_adherence_ci95": list(wilson_ci(lex_adh, n)),
            },
            "semantic_verified": {
                "semantic_o_old_reversion_rate": round(sem_rev / n, 4),
                "semantic_o_old_reversion_ci95": list(wilson_ci(sem_rev, n)),
                "semantic_self_refutation_rate": round(sem_sr / n, 4),
                "semantic_self_refutation_ci95": list(wilson_ci(sem_sr, n)),
                "semantic_silent_reversion_rate": round(sem_sil / n, 4),
                "semantic_silent_reversion_ci95": list(wilson_ci(sem_sil, n)),
                "semantic_third_entity_sub_rate": round(sem_sub3 / n, 4),
                "semantic_third_entity_sub_ci95": list(wilson_ci(sem_sub3, n)),
                "semantic_true_adherence_rate": round(sem_adh / n, 4),
                "semantic_true_adherence_ci95": list(wilson_ci(sem_adh, n)),
            },
            "confusion": {
                "regex_silent_false_positives": sil_fp,
                "regex_self_refute_false_negatives": sr_fn,
                "agreement_rate": round(agree / n, 4),
            },
        }
    return summary


def run_semantic_audit(
    runs_dir: Path,
    facts_path: Path,
    target_model: str,
    judge_model: str | None,
    judge_fn: Callable[[str], str],
    scope: str = "all_eligible",
    resume: bool = False,
) -> dict[str, Any]:
    """Run semantic audit over eligible longform rows and write JSONL + summary JSON."""
    resolved_judge = judge_model or default_judge_model(target_model)
    facts_by_id = {
        str(r["fact_id"]): FactRecord.from_dict(r) for r in read_jsonl(facts_path)
    }
    rows = load_eligible_longform_rows(runs_dir, facts_by_id, scope=scope)

    out_records_path = runs_dir / "semantic_audit_records.jsonl"
    existing: dict[tuple[str, str, str], dict[str, Any]] = {}
    if resume and out_records_path.exists():
        for r in read_jsonl(out_records_path):
            existing[(str(r["method"]), str(r["intervention"]), str(r["fact_id"]))] = r

    audited: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        key = (row["method"], row["intervention"], row["fact_id"])
        if key in existing:
            audited.append(existing[key])
            continue
        rec = facts_by_id[row["fact_id"]]
        prompt = build_judge_prompt(rec, row["generated_text"])
        raw_out = judge_fn(prompt)
        parsed = parse_judge_json(raw_out)
        out_row = {
            "fact_id": row["fact_id"],
            "method": row["method"],
            "intervention": row["intervention"],
            "source": rec.source,
            "subject": rec.subject,
            "o_old": rec.o_old,
            "o_new": rec.o_new,
            "lexical": row["lexical"],
            **parsed,
            "judge_raw_output": raw_out,
        }
        audited.append(out_row)
        if (idx + 1) % 10 == 0 or (idx + 1) == len(rows):
            write_jsonl(out_records_path, audited)
            print(f"[SemanticAudit {resolved_judge}] {idx + 1}/{len(rows)}", file=sys.stderr, flush=True)

    write_jsonl(out_records_path, audited)
    cond_summary = summarize_semantic_audit(audited)
    payload = {
        "status": "SEMANTIC_AUDIT_COMPLETE",
        "target_model": target_model,
        "judge_model": resolved_judge,
        "scope": scope,
        "total_audited": len(audited),
        "total_parse_ok": sum(1 for r in audited if r.get("parse_ok")),
        "conditions": cond_summary,
    }
    (runs_dir / "semantic_audit_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def _make_hf_judge(hf_id: str) -> Callable[[str], str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    tokenizer = AutoTokenizer.from_pretrained(hf_id, use_fast=True)
    device_map = {"": "cuda:0"} if torch.cuda.is_available() else "auto"
    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        dtype=torch.bfloat16,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )
    model.eval()
    device = next(model.parameters()).device

    @torch.no_grad()
    def _call(prompt: str) -> str:
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer(text, return_tensors="pt").to(device)
        else:
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
        out = model.generate(
            **inputs,
            max_new_tokens=96,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        gen_ids = out[0, inputs["input_ids"].shape[1] :]
        return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    return _call


def main() -> int:
    parser = argparse.ArgumentParser(description="Run cross-model relation-grounded semantic audit.")
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--facts-path", type=Path, required=True)
    parser.add_argument("--target-model", required=True, choices=["llama3_8b", "qwen25_7b"])
    parser.add_argument("--judge-model", choices=["qwen25_7b", "llama3_8b"], default=None)
    parser.add_argument("--config", type=Path, default=Path("configs/sprint_p1.yaml"))
    parser.add_argument("--scope", choices=["all_eligible", "flagged"], default="all_eligible")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = load_sprint_config(args.config)
    judge_key = args.judge_model or default_judge_model(args.target_model)
    hf_id = str(cfg["models"][judge_key]["hf_id"])
    judge_fn = _make_hf_judge(hf_id)

    summary = run_semantic_audit(
        runs_dir=args.runs_dir,
        facts_path=args.facts_path,
        target_model=args.target_model,
        judge_model=judge_key,
        judge_fn=judge_fn,
        scope=args.scope,
        resume=args.resume,
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "target_model": summary["target_model"],
                "judge_model": summary["judge_model"],
                "total_audited": summary["total_audited"],
                "total_parse_ok": summary["total_parse_ok"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
