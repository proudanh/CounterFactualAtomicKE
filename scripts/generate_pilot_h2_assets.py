#!/usr/bin/env python3
"""Generate Living-LaTeX pilot & H2 diagnostic tables, macros, and SHA-256 provenance."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_p1_diagnostic import wilson_ci
from src.common.schemas import read_jsonl, sha256_file

RAW_SOURCES = {
    "qwen25_pilot_generations": REPO_ROOT / "runs/phase1_6_causal/generations.jsonl",
    "qwen25_h2_report": REPO_ROOT / "runs/h2_depth_circuit_qwen25/h2_report.json",
    "qwen25_h2_records": REPO_ROOT / "runs/h2_depth_circuit_qwen25/h2_records.jsonl",
    "llama3_pilot_summary": REPO_ROOT / "runs/p1_diag_llama3_pilot30_v2/metrics_summary.json",
    "llama3_h2_report": REPO_ROOT / "runs/h2_depth_circuit_llama3/h2_report.json",
    "llama3_h2_records": REPO_ROOT / "runs/h2_depth_circuit_llama3/h2_records.jsonl",
}

_COND_ORDER = (
    ("none", "Baseline (no steering)"),
    ("erase_u_old_mid", r"Erase $u_{\mathrm{old}}$ Mid"),
    ("erase_u_old_upper_mid", r"Erase $u_{\mathrm{old}}$ Upper-Mid"),
    ("erase_u_old_late", r"Erase $u_{\mathrm{old}}$ Late"),
    ("erase_u_old_all_post", r"Erase $u_{\mathrm{old}}$ All-Post"),
    ("erase_v_refute_loo", r"Erase $v_{\mathrm{refute}}$ LOO"),
)


def _cond_stats(rows: list[dict[str, Any]], cond: str) -> dict[str, Any]:
    sub = [r for r in rows if r.get("condition") == cond]
    n = len(sub)
    elig = [r for r in sub if r.get("pre_fallback_correct")]
    n_elig = len(elig)
    denom = max(1, n_elig)
    ffr_k = sum(1 for r in elig if r.get("exact_o_old_fallback"))
    sr_k = sum(1 for r in elig if r.get("o_new_self_refutation"))
    sil_k = sum(1 for r in elig if r.get("silent_reversion"))
    dist2 = sum(float(r.get("distinct_2", 0.0)) for r in sub) / max(1, n)
    word_lens = [len(str(r.get("generated_text", "")).split()) for r in sub]
    # shortcut: H2 records store text without token_count; >=140 words proxies near-200-token truncation.
    near_trunc = sum(1 for w in word_lens if w >= 140)
    loc_vals = [r["locality_preserved"] for r in sub if r.get("locality_preserved") is not None]
    loc_k = sum(1 for v in loc_vals if v)
    return {
        "n": n,
        "n_elig": n_elig,
        "ffr_k": ffr_k,
        "sr_k": sr_k,
        "sil_k": sil_k,
        "ffr_pct": (ffr_k / denom) * 100.0,
        "sr_pct": (sr_k / denom) * 100.0,
        "sil_pct": (sil_k / denom) * 100.0,
        "sr_ci95": wilson_ci(sr_k, n_elig),
        "distinct_2": dist2,
        "mean_words": (sum(word_lens) / max(1, n)),
        "near_trunc_k": near_trunc,
        "near_trunc_pct": (near_trunc / max(1, n)) * 100.0,
        "loc_k": loc_k if loc_vals else None,
        "loc_n": len(loc_vals) if loc_vals else None,
    }


def _fmt_kn(k: int, n: int) -> str:
    pct = (k / max(1, n)) * 100.0
    return f"{pct:.1f}\\% ({k}/{n})"


def main() -> int:
    for name, path in RAW_SOURCES.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing required raw source {name}: {path}")

    q_rows = read_jsonl(RAW_SOURCES["qwen25_h2_records"])
    l_rows = read_jsonl(RAW_SOURCES["llama3_h2_records"])
    q_rep = json.loads(RAW_SOURCES["qwen25_h2_report"].read_text(encoding="utf-8"))
    l_rep = json.loads(RAW_SOURCES["llama3_h2_report"].read_text(encoding="utf-8"))

    q_stats = {c: _cond_stats(q_rows, c) for c, _ in _COND_ORDER}
    l_stats = {c: _cond_stats(l_rows, c) for c, _ in _COND_ORDER}

    out_metrics = REPO_ROOT / "paper/generated/h2_metrics.tex"
    out_table = REPO_ROOT / "paper/generated/tables/pilot_h2_summary.tex"
    out_prov = REPO_ROOT / "paper/generated/pilot_h2_provenance.json"
    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    out_table.parent.mkdir(parents=True, exist_ok=True)

    macros = {
        "PilotQwenEditEfficacyKN": f"{q_stats['none']['n_elig']}/30",
        "PilotLlamaEditEfficacyKN": f"{l_stats['none']['n_elig']}/30",
        "PilotQwenEditEfficacyPct": f"{(q_stats['none']['n_elig'] / 30.0) * 100.0:.1f}\\%",
        "PilotLlamaEditEfficacyPct": f"{(l_stats['none']['n_elig'] / 30.0) * 100.0:.1f}\\%",
        "HTwoQwenBaseSelfRefuteKN": f"{q_stats['none']['sr_k']}/{q_stats['none']['n_elig']}",
        "HTwoQwenAllPostSelfRefuteKN": f"{q_stats['erase_u_old_all_post']['sr_k']}/{q_stats['erase_u_old_all_post']['n_elig']}",
        "HTwoQwenAllPostSilentKN": f"{q_stats['erase_u_old_all_post']['sil_k']}/{q_stats['erase_u_old_all_post']['n_elig']}",
        "HTwoQwenVRefuteSelfRefuteKN": f"{q_stats['erase_v_refute_loo']['sr_k']}/{q_stats['erase_v_refute_loo']['n_elig']}",
        "HTwoQwenVRefuteLocalityKN": f"{q_stats['erase_v_refute_loo']['loc_k']}/{q_stats['erase_v_refute_loo']['loc_n']}",
        "HTwoQwenPeakProbeLayer": str(max(q_rep["loo_probe_auroc_by_layer"].items(), key=lambda kv: kv[1])[0]),
        "HTwoQwenPeakProbeAUROC": f"{max(q_rep['loo_probe_auroc_by_layer'].values()):.3f}",
        "HTwoLlamaBaseSelfRefuteKN": f"{l_stats['none']['sr_k']}/{l_stats['none']['n_elig']}",
        "HTwoLlamaAllPostSelfRefuteKN": f"{l_stats['erase_u_old_all_post']['sr_k']}/{l_stats['erase_u_old_all_post']['n_elig']}",
        "HTwoLlamaAllPostSilentKN": f"{l_stats['erase_u_old_all_post']['sil_k']}/{l_stats['erase_u_old_all_post']['n_elig']}",
        "HTwoLlamaVRefuteSelfRefuteKN": f"{l_stats['erase_v_refute_loo']['sr_k']}/{l_stats['erase_v_refute_loo']['n_elig']}",
        "HTwoLlamaVRefuteLocalityKN": f"{l_stats['erase_v_refute_loo']['loc_k']}/{l_stats['erase_v_refute_loo']['loc_n']}",
        "HTwoLlamaPeakProbeLayer": str(max(l_rep["loo_probe_auroc_by_layer"].items(), key=lambda kv: kv[1])[0]),
        "HTwoLlamaPeakProbeAUROC": f"{max(l_rep['loo_probe_auroc_by_layer'].values()):.3f}",
    }
    macro_lines = ["% Auto-generated by scripts/generate_pilot_h2_assets.py; do not edit manually."]
    for k, v in macros.items():
        macro_lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    out_metrics.write_text("\n".join(macro_lines) + "\n", encoding="utf-8")

    table_lines = [
        "% Auto-generated by scripts/generate_pilot_h2_assets.py; do not edit manually.",
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Pilot H2 Depth-Sweep Residual Erasure and LOO $v_{\mathrm{refute}}$ Probing on Eligible \texttt{AlphaEdit+OVERTONE} Edits (Qwen2.5-7B: $n=\PilotQwenEditEfficacyKN$; LLaMA-3-8B: $n=\PilotLlamaEditEfficacyKN$). Near-truncation reports outputs with $\ge 140$ words (proxy for $200$-token cap).}",
        r"\label{tab:pilot_h2_summary}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Model & Condition & Exact FFR ($k/n$) & Self-Refute ($k/n$) & Silent Rev ($k/n$) & Distinct-2 / $\ge 140$w \\",
        r"\midrule",
    ]
    for model_label, st_map in (("Qwen2.5-7B", q_stats), ("LLaMA-3-8B", l_stats)):
        for idx, (c_key, c_label) in enumerate(_COND_ORDER):
            s = st_map[c_key]
            m_col = model_label if idx == 0 else ""
            table_lines.append(
                f"{m_col} & {c_label} & {_fmt_kn(s['ffr_k'], s['n_elig'])} & "
                f"{_fmt_kn(s['sr_k'], s['n_elig'])} & {_fmt_kn(s['sil_k'], s['n_elig'])} & "
                f"{s['distinct_2']:.3f} / {s['near_trunc_k']}\\/{s['n']} \\\\"
            )
        if model_label == "Qwen2.5-7B":
            table_lines.append(r"\midrule")
    table_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    out_table.write_text("\n".join(table_lines) + "\n", encoding="utf-8")

    prov = {
        "scope": "PILOT_DIAGNOSTIC_ONLY",
        "p2_claims_included": False,
        "code_proxy_label": "CODE-style OPSD proxy (w/o causal scaffold)",
        "truncation_note": "word_count >= 140 used as near-200-token proxy because H2 JSONL omitted num_tokens",
        "raw_sha256": {k: {"path": str(p.relative_to(REPO_ROOT)), "sha256": sha256_file(p)} for k, p in RAW_SOURCES.items()},
        "qwen25": q_stats,
        "llama3": l_stats,
    }
    out_prov.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PILOT_H2_ASSETS_GENERATED", "macros": len(macros), "out_table": str(out_table)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
