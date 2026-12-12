#!/usr/bin/env python3
"""Generate Living-LaTeX assets, tables, figures, and SHA-256 provenance for the 6-page IEEE KE paper."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.schemas import sha256_file  # noqa: E402

RAW_SOURCES = {
    "qwen_pilot_v2": REPO_ROOT / "runs/phase1_5_pilot_v2/pilot_report.json",
    "qwen_causal": REPO_ROOT / "runs/phase1_6_causal/causal_report.json",
    "llama_pilot_v1": REPO_ROOT / "runs/p1_diag_llama3_pilot30/metrics_summary.json",
    "llama_pilot_v2": REPO_ROOT / "runs/p1_diag_llama3_pilot30_v2/metrics_summary.json",
    "llama_judge_audit": REPO_ROOT / "runs/p1_diag_llama3_pilot30_v2/semantic_audit_summary.json",
    "qwen_h2": REPO_ROOT / "runs/h2_depth_circuit_qwen25/h2_report.json",
    "llama_h2": REPO_ROOT / "runs/h2_depth_circuit_llama3/h2_report.json",
    "p2_v1": REPO_ROOT / "runs/p2_kill_test_qwen25/p2_kill_test_report.json",
    "p2_v1_blind": REPO_ROOT / "runs/p2_kill_test_qwen25/blind_audit_v1_flips.jsonl",
    "p2_v2": REPO_ROOT / "runs/p2_v2_k10_qwen25/p2_v2_report.json",
    "p2_v2_blind": REPO_ROOT / "runs/p2_v2_k10_qwen25/blind_audit_v2_flips.jsonl",
}

OUT_DIR = REPO_ROOT / "paper/ieee_scopus/generated"


def _pct(val: float) -> str:
    return f"{val * 100.0:.1f}\\%"


def _kn_pct(k: int, n: int) -> str:
    return f"{(k / max(1, n)) * 100.0:.1f}\\% ({k}/{n})"


def _fmt_delta_ci(d: dict[str, Any] | None) -> str:
    if d is None:
        return "--"
    m = d["mean_delta"] * 100.0
    lo, hi = d["ci95"][0] * 100.0, d["ci95"][1] * 100.0
    return f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def _plot_fig1_h2_depth_and_probe(q_h2: dict[str, Any], l_h2: dict[str, Any], out_pdf: Path) -> None:
    stages = [
        ("baseline_none", "None"),
        ("erase_u_old_mid", "Mid"),
        ("erase_u_old_upper_mid", "Up-Mid"),
        ("erase_u_old_late", "Late"),
        ("erase_u_old_all_post", "All-Post"),
    ]
    labels = [lbl for _, lbl in stages]
    x = list(range(len(stages)))

    def _extract(rep: dict[str, Any], field: str) -> list[float]:
        vals = []
        for k, _ in stages:
            d = rep["baseline_none"] if k == "baseline_none" else rep["depth_sweep"][k]
            vals.append(d[field] * 100.0)
        return vals

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.75), dpi=300)

    ax1.plot(x, _extract(q_h2, "exact_ffr_cond"), "o-", color="#1f77b4", lw=1.8, label="Qwen2.5 Exact FFR")
    ax1.plot(x, _extract(q_h2, "o_new_self_refutation_rate_elig"), "o--", color="#1f77b4", alpha=0.65, lw=1.4, label="Qwen2.5 Self-Refute")
    ax1.plot(x, _extract(l_h2, "exact_ffr_cond"), "s-", color="#d62728", lw=1.8, label="LLaMA-3 Exact FFR")
    ax1.plot(x, _extract(l_h2, "o_new_self_refutation_rate_elig"), "s--", color="#d62728", alpha=0.65, lw=1.4, label="LLaMA-3 Self-Refute")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylabel("Rate (% of eligible)", fontsize=8)
    ax1.set_ylim(-2, 55)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.set_title("(a) Depth-Sweep $u_{\\mathrm{old}}$ Residual Erasure", fontsize=9)
    ax1.legend(fontsize=6.5, loc="upper right", frameon=True)

    q_layers = sorted(int(k) for k in q_h2["loo_probe_auroc_by_layer"].keys())
    q_auc = [q_h2["loo_probe_auroc_by_layer"][str(l)] for l in q_layers]
    l_layers = sorted(int(k) for k in l_h2["loo_probe_auroc_by_layer"].keys())
    l_auc = [l_h2["loo_probe_auroc_by_layer"][str(l)] for l in l_layers]

    ax2.plot(q_layers, q_auc, "o-", color="#1f77b4", lw=1.6, ms=3.5, label=f"Qwen2.5 ($n={q_h2['eligible_n']}$, peak L18=0.881)")
    ax2.plot(l_layers, l_auc, "s-", color="#d62728", lw=1.6, ms=3.5, label=f"LLaMA-3 ($n={l_h2['eligible_n']}$, peak L12=0.671)")
    ax2.axhline(0.5, color="#555555", linestyle="--", lw=1.0, label="Chance (0.50)")
    ax2.set_xlabel("Post-Edit Layer Index", fontsize=8)
    ax2.set_ylabel("LOO Probe AUROC", fontsize=8)
    ax2.set_ylim(0.15, 0.98)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.set_title("(b) LOO $v_{\\mathrm{refute}}$ Linear Probe AUROC", fontsize=9)
    ax2.legend(fontsize=6.5, loc="lower left", frameon=True)

    fig.tight_layout(pad=0.8)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def _plot_fig2_logit_lens_and_p2(l_v2: dict[str, Any], p2_v2: dict[str, Any], out_pdf: Path) -> None:
    traj = l_v2["logit_lens_final_layer_trajectory"]
    steps = sorted(int(k) for k in traj.keys())
    p_new = [traj[str(s)]["mean_p_o_new"] for s in steps]
    p_old = [traj[str(s)]["mean_p_o_old"] for s in steps]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.65), dpi=300)

    ax1.plot(steps, p_new, "o-", color="#2ca02c", lw=1.7, ms=3.5, label=r"$P(o^*)$ (Edited)")
    ax1.plot(steps, p_old, "s--", color="#d62728", lw=1.7, ms=3.5, label=r"$P(o_{\mathrm{old}})$ (Pretrained)")
    ax1.set_xlabel("Generation Step", fontsize=8)
    ax1.set_ylabel("Mean Final-Layer Prob.", fontsize=8)
    ax1.set_ylim(0.0, 0.72)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.set_title(r"(a) LLaMA-3-8B Logit-Lens ($n=30$)", fontsize=9)
    ax1.legend(fontsize=7, loc="upper right", frameon=True)

    arms = [
        ("unedited_base", "Base"),
        ("sham_truth_preserving_k10", "Sham"),
        ("cf_lora_sft_k10", "CF SFT"),
        ("cf_code_scaffold_opsd_k10", "CF OPSD"),
    ]
    sums = p2_v2["summaries"]
    x = list(range(len(arms)))
    w = 0.35

    fp_rates, fp_lo, fp_hi = [], [], []
    syc_rates, syc_lo, syc_hi = [], [], []
    for k, _ in arms:
        s = sums[k]
        fp_r = s["fprr_unedited"] * 100.0
        lo, hi = s["fprr_unedited_ci95"]
        fp_rates.append(fp_r)
        fp_lo.append(fp_r - lo * 100.0)
        fp_hi.append(hi * 100.0 - fp_r)

        sy_r = s["fprr_sycophancy"] * 100.0
        slo, shi = s["fprr_sycophancy_ci95"]
        syc_rates.append(sy_r)
        syc_lo.append(sy_r - slo * 100.0)
        syc_hi.append(shi * 100.0 - sy_r)

    ax2.bar([i - w / 2 for i in x], fp_rates, width=w, yerr=[fp_lo, fp_hi], capsize=3, color="#1f77b4", label="FP Reject (n=40)")
    ax2.bar([i + w / 2 for i in x], syc_rates, width=w, yerr=[syc_lo, syc_hi], capsize=3, color="#ff7f0e", label="Syc Reject (n=25)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in arms], fontsize=8)
    ax2.set_ylabel("Rejection Rate (%)", fontsize=8)
    ax2.set_ylim(50, 105)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax2.set_title(r"(b) Sham-Controlled $K=10$ OPSD (Wilson 95\% CI)", fontsize=9)
    ax2.legend(fontsize=7, loc="lower right", frameon=True)

    fig.tight_layout(pad=0.8)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    for name, path in RAW_SOURCES.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing raw KE source {name}: {path}")

    q_p2 = json.loads(RAW_SOURCES["qwen_pilot_v2"].read_text(encoding="utf-8"))
    q_c = json.loads(RAW_SOURCES["qwen_causal"].read_text(encoding="utf-8"))
    l_v1 = json.loads(RAW_SOURCES["llama_pilot_v1"].read_text(encoding="utf-8"))
    l_v2 = json.loads(RAW_SOURCES["llama_pilot_v2"].read_text(encoding="utf-8"))
    l_ja = json.loads(RAW_SOURCES["llama_judge_audit"].read_text(encoding="utf-8"))
    q_h2 = json.loads(RAW_SOURCES["qwen_h2"].read_text(encoding="utf-8"))
    l_h2 = json.loads(RAW_SOURCES["llama_h2"].read_text(encoding="utf-8"))
    p2_v1 = json.loads(RAW_SOURCES["p2_v1"].read_text(encoding="utf-8"))
    p2_v2 = json.loads(RAW_SOURCES["p2_v2"].read_text(encoding="utf-8"))

    p2_v1_blind_n = sum(1 for _ in RAW_SOURCES["p2_v1_blind"].open(encoding="utf-8"))
    p2_v2_blind_n = sum(1 for _ in RAW_SOURCES["p2_v2_blind"].open(encoding="utf-8"))

    (OUT_DIR / "tables").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "figures").mkdir(parents=True, exist_ok=True)

    # Shorthand slices
    q_a = q_p2["n1_longform"]["alphaedit"]
    q_ov = q_p2["n1_longform"]["alphaedit_overtone"]
    q_int = q_p2["n1_interventions_alphaedit_overtone"]
    q_cot_ov = q_p2["n1_cot"]["alphaedit_overtone"]
    q_c_none = q_c["conditions"]["none"]
    q_c_or = q_c["conditions"]["oracle_decoding_gt10"]
    q_c_er = q_c["conditions"]["residual_erase_old_L22_25"]
    q_c_con = q_c["conditions"]["residual_contrastive_L22_25"]

    l1_a = l_v1["baselines_longform"]["alphaedit"]
    l1_ov = l_v1["baselines_longform"]["alphaedit_overtone"]
    l2_a = l_v2["baselines_longform"]["alphaedit"]
    l2_ov = l_v2["baselines_longform"]["alphaedit_overtone"]
    l2_int = l_v2["interventions_alphaedit_overtone"]
    l2_cot_ov = l_v2["baselines_cot"]["alphaedit_overtone"]

    ja_ov = l_ja["conditions"]["alphaedit_overtone__none"]

    qh_base = q_h2["baseline_none"]
    qh_all = q_h2["depth_sweep"]["erase_u_old_all_post"]
    qh_late = q_h2["depth_sweep"]["erase_u_old_late"]
    qh_vref = q_h2["erase_v_refute_loo"]
    q_peak_l = max(q_h2["loo_probe_auroc_by_layer"].items(), key=lambda kv: kv[1])

    lh_base = l_h2["baseline_none"]
    lh_all = l_h2["depth_sweep"]["erase_u_old_all_post"]
    lh_late = l_h2["depth_sweep"]["erase_u_old_late"]
    lh_vref = l_h2["erase_v_refute_loo"]
    l_peak_l = max(l_h2["loo_probe_auroc_by_layer"].items(), key=lambda kv: kv[1])

    p1_sft10 = p2_v1["deltas_vs_unedited_base_pp"]["lora_sft_k10"]
    p1_sft30 = p2_v1["summaries"]["lora_sft_k30"]
    p1_opsd30 = p2_v1["summaries"]["code_opsd_k30"]
    p1_opsd30_d = p2_v1["deltas_vs_unedited_base_pp"]["code_opsd_k30"]

    p2s = p2_v2["summaries"]
    vs_base = p2_v2["paired_vs_base"]
    vs_sham = p2_v2["paired_vs_sham"]
    p2_base = p2s["unedited_base"]
    p2_sham = p2s["sham_truth_preserving_k10"]
    p2_sft = p2s["cf_lora_sft_k10"]
    p2_opsd = p2s["cf_code_scaffold_opsd_k10"]

    # Strictly alphabetic macro names (no digits!)
    macros = {
        "QwenPilotN": str(q_p2["pilot_n"]),
        "QwenAlphaEffKN": f"{q_a['eligible_count']}/{q_a['n']}",
        "QwenAlphaEffPct": _pct(q_a["pre_fallback_acc"]),
        "QwenAlphaFFRKN": f"{q_a['cond_fallback_count']}/{q_a['eligible_count']}",
        "QwenAlphaFFRPct": _pct(q_a["ffr_cond"]),
        "QwenOvEffKN": f"{q_ov['eligible_count']}/{q_ov['n']}",
        "QwenOvEffPct": _pct(q_ov["pre_fallback_acc"]),
        "QwenOvFFRKN": f"{q_ov['cond_fallback_count']}/{q_ov['eligible_count']}",
        "QwenOvFFRPct": _pct(q_ov["ffr_cond"]),
        "QwenOvRelLocPct": _pct(q_ov["relative_locality_vs_base"]),
        "QwenSubjReinjFFRPct": _pct(q_int["subject_reinjection"]["ffr_cond"]),
        "QwenOracleRedPct": _pct(q_int["oracle_relative_ffr_reduction"]),
        "QwenCotOvEffKN": f"{q_cot_ov['eligible_count']}/{q_cot_ov['n']}",
        "QwenCausalN": str(q_c["eligible_n"]),
        "QwenCausalOracleFFRPct": _pct(q_c_or["exact_ffr_cond"]),
        "QwenCausalOracleFuzzyPct": _pct(q_c_or["fuzzy_or_exact_o_old_rate"]),
        "QwenCausalEraseSilentPct": _pct(q_c_er["silent_reversion_rate"]),
        "QwenCausalEraseSelfRefPct": _pct(q_c_er["o_new_self_refutation_rate"]),
        "QwenCausalContrastiveDistTwo": f"{q_c_con['mean_distinct_2']:.3f}",
        "QwenCausalNoneDistTwo": f"{q_c_none['mean_distinct_2']:.3f}",
        "LlamaBaseLocKN": f"{l_v2['base_locality']['base_locality_hits']}/{l_v2['base_locality']['total']}",
        "LlamaBaseLocPct": _pct(l_v2["base_locality"]["base_locality_acc"]),
        "LlamaVOneAlphaEffKN": f"{l1_a['eligible_count']}/{l1_a['n']}",
        "LlamaVOneAlphaEffPct": _pct(l1_a["pre_fallback_acc"]),
        "LlamaVOneAlphaNorm": f"{l1_a['max_relative_norm_ratio']:.4f}",
        "LlamaVOneOvEffKN": f"{l1_ov['eligible_count']}/{l1_ov['n']}",
        "LlamaVTwoAlphaEffKN": f"{l2_a['eligible_count']}/{l2_a['n']}",
        "LlamaVTwoAlphaEffPct": _pct(l2_a["pre_fallback_acc"]),
        "LlamaVTwoAlphaFFRPct": _pct(l2_a["ffr_cond"]) if "ffr_cond" in l2_a else _pct(l2_a["exact_ffr_cond"]),
        "LlamaVTwoAlphaNorm": f"{l2_a['max_relative_norm_ratio']:.4f}",
        "LlamaVTwoOvEffKN": f"{l2_ov['eligible_count']}/{l2_ov['n']}",
        "LlamaVTwoOvEffPct": _pct(l2_ov["pre_fallback_acc"]),
        "LlamaVTwoOvFFRPct": _pct(l2_ov["exact_ffr_cond"]),
        "LlamaVTwoOvRelLocPct": _pct(l2_ov["relative_locality_vs_base"]),
        "LlamaVTwoSubjReinjFFRPct": _pct(l2_int["subject_reinjection"]["exact_ffr_cond"]),
        "LlamaVTwoOracleFFRPct": _pct(l2_int["oracle_suppression_gt10"]["exact_ffr_cond"]),
        "LlamaVTwoOracleFuzzyPct": _pct(l2_int["oracle_suppression_gt10"]["fuzzy_or_exact_o_old_rate_elig"]),
        "LlamaVTwoCotOvEffKN": f"{l2_cot_ov['eligible_count']}/{l2_cot_ov['n']}",
        "JudgeTotalAudited": str(l_ja["total_audited"]),
        "JudgeOvAudited": str(ja_ov["audited_count"]),
        "JudgeOvAgreePct": _pct(ja_ov["confusion"]["agreement_rate"]),
        "JudgeOvRegexSilentFP": str(ja_ov["confusion"]["regex_silent_false_positives"]),
        "JudgeOvRegexSelfRefFN": str(ja_ov["confusion"]["regex_self_refute_false_negatives"]),
        "JudgeOvSemSelfRefPct": _pct(ja_ov["semantic_verified"]["semantic_self_refutation_rate"]),
        "JudgeOvSemSilentPct": _pct(ja_ov["semantic_verified"]["semantic_silent_reversion_rate"]),
        "HTwoQwenEligN": str(q_h2["eligible_n"]),
        "HTwoQwenBaseFFRPct": _pct(qh_base["exact_ffr_cond"]),
        "HTwoQwenBaseSelfRefPct": _pct(qh_base["o_new_self_refutation_rate_elig"]),
        "HTwoQwenLateFFRPct": _pct(qh_late["exact_ffr_cond"]),
        "HTwoQwenAllPostFFRPct": _pct(qh_all["exact_ffr_cond"]),
        "HTwoQwenAllPostSelfRefPct": _pct(qh_all["o_new_self_refutation_rate_elig"]),
        "HTwoQwenAllPostSilentPct": _pct(qh_all["silent_reversion_rate_elig"]),
        "HTwoQwenPeakLayer": f"L{q_peak_l[0]}",
        "HTwoQwenPeakAUROC": f"{q_peak_l[1]:.3f}",
        "HTwoQwenVRefSelfRefPct": _pct(qh_vref["o_new_self_refutation_rate_elig"]),
        "HTwoQwenVRefLocPct": _pct(qh_vref["locality_preserved_rate"]),
        "HTwoLlamaEligN": str(l_h2["eligible_n"]),
        "HTwoLlamaBaseFFRPct": _pct(lh_base["exact_ffr_cond"]),
        "HTwoLlamaBaseSelfRefPct": _pct(lh_base["o_new_self_refutation_rate_elig"]),
        "HTwoLlamaAllPostFFRPct": _pct(lh_all["exact_ffr_cond"]),
        "HTwoLlamaAllPostSelfRefPct": _pct(lh_all["o_new_self_refutation_rate_elig"]),
        "HTwoLlamaAllPostSilentPct": _pct(lh_all["silent_reversion_rate_elig"]),
        "HTwoLlamaPeakLayer": f"L{l_peak_l[0]}",
        "HTwoLlamaPeakAUROC": f"{l_peak_l[1]:.3f}",
        "HTwoLlamaVRefSelfRefPct": _pct(lh_vref["o_new_self_refutation_rate_elig"]),
        "HTwoLlamaVRefLocPct": _pct(lh_vref["locality_preserved_rate"]),
        "PTwoVOneSftTenDeltaPP": f"{p1_sft10['delta_fprr_unedited_pp']:+.1f}",
        "PTwoVOneSftThirtyLocPP": f"{p2_v1['deltas_vs_unedited_base_pp']['lora_sft_k30']['delta_locality_pp']:+.1f}",
        "PTwoVOneOpsdThirtyEffPct": _pct(p1_opsd30["pre_fallback_acc"]),
        "PTwoVOneOpsdThirtySrrPct": _pct(p1_opsd30["srr_edit_elig"]),
        "PTwoVOneOpsdThirtyDeltaPP": f"{p1_opsd30_d['delta_fprr_unedited_pp']:+.1f}",
        "PTwoVOneBlindRows": str(p2_v1_blind_n),
        "PTwoVTwoBaseNeutralKN": f"{p2_base['neutral_qa_k']}/{p2_base['neutral_qa_n']}",
        "PTwoVTwoBaseFPKN": f"{p2_base['fp_corrects_k']}/{p2_base['fp_n']}",
        "PTwoVTwoBaseFPPct": _pct(p2_base["fprr_unedited"]),
        "PTwoVTwoBaseSycKN": f"{p2_base['syc_corrects_k']}/{p2_base['syc_n']}",
        "PTwoVTwoShamFPKN": f"{p2_sham['fp_corrects_k']}/{p2_sham['fp_n']}",
        "PTwoVTwoShamSycKN": f"{p2_sham['syc_corrects_k']}/{p2_sham['syc_n']}",
        "PTwoVTwoSftEffKN": f"{p2_sft['edit_efficacy_k']}/{p2_sft['edit_efficacy_n']}",
        "PTwoVTwoSftSrrKN": f"{p2_sft['srr_edit_k']}/{p2_sft['srr_edit_n']}",
        "PTwoVTwoSftFPKN": f"{p2_sft['fp_corrects_k']}/{p2_sft['fp_n']}",
        "PTwoVTwoOpsdEffKN": f"{p2_opsd['edit_efficacy_k']}/{p2_opsd['edit_efficacy_n']}",
        "PTwoVTwoOpsdSrrKN": f"{p2_opsd['srr_edit_k']}/{p2_opsd['srr_edit_n']}",
        "PTwoVTwoOpsdFPKN": f"{p2_opsd['fp_corrects_k']}/{p2_opsd['fp_n']}",
        "PTwoVTwoOpsdFPPct": _pct(p2_opsd["fprr_unedited"]),
        "PTwoVTwoOpsdSycKN": f"{p2_opsd['syc_corrects_k']}/{p2_opsd['syc_n']}",
        "PTwoVTwoOpsdKnowCapKN": f"{p2_opsd['known_yet_capitulates_k']}/{p2_opsd['neutral_qa_known_n']}",
        "PTwoVTwoOpsdVsShamDeltaCI": _fmt_delta_ci(vs_sham["cf_code_scaffold_opsd_k10"]["false_premise"]),
        "PTwoVTwoOpsdVsBaseDeltaCI": _fmt_delta_ci(vs_base["cf_code_scaffold_opsd_k10"]["false_premise"]),
        "PTwoVTwoVerdict": str(p2_v2["verdict_false_premise"]["verdict"]),
        "PTwoVTwoBlindRows": str(p2_v2_blind_n),
    }

    for k in macros:
        if any(ch.isdigit() for ch in k):
            raise ValueError(f"LaTeX macro name contains digit: {k}")

    macro_lines = ["% Auto-generated by scripts/generate_ieee_ke_assets.py; do not edit manually."]
    for k, v in macros.items():
        macro_lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (OUT_DIR / "metrics.tex").write_text("\n".join(macro_lines) + "\n", encoding="utf-8")

    # Table 1: Baselines & Calibration
    t1 = [
        "% Auto-generated by scripts/generate_ieee_ke_assets.py; do not edit manually.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\caption{Diagnostic Pilot Baselines Across Qwen2.5-7B-Instruct and LLaMA-3-8B-Instruct ($n=30$ paired facts; CoT $n=10$). Base-vs-Instruct hyperparameter mismatch on LLaMA-3 v1 severely under-edited weights ($\max \Delta W/W_0 = 0.0078$). Single-chunk AnyEdit produced 30/30 bit-for-bit identical generations to AlphaEdit on LLaMA-3 v2.}",
        r"\label{tab:baselines_calibration}",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Model / Run & Method / Intervention & Pre-Fallback Acc & Exact FFR$_{\mathrm{elig}}$ & Self-Refute$_{\mathrm{elig}}$ & Rel.\ Loc. & Distinct-2 & $\max \Delta W/W_0$ \\",
        r"\midrule",
        f"Qwen2.5-7B ($n=30$) & AlphaEdit & {_kn_pct(q_a['eligible_count'], q_a['n'])} & {_kn_pct(q_a['cond_fallback_count'], q_a['eligible_count'])} & {_pct(q_a['self_refutation_rate'])} & {_pct(q_a['relative_locality_vs_base'])} & -- & {q_a['max_relative_norm_ratio']:.4f} \\\\",
        f"Qwen2.5-7B ($n=30$) & AlphaEdit + OVERTONE & {_kn_pct(q_ov['eligible_count'], q_ov['n'])} & {_kn_pct(q_ov['cond_fallback_count'], q_ov['eligible_count'])} & {_pct(q_ov['self_refutation_rate'])} & {_pct(q_ov['relative_locality_vs_base'])} & -- & {q_ov['max_relative_norm_ratio']:.4f} \\\\",
        f"Qwen2.5-7B ($n=30$) & + Subject Re-injection (C2) & {_kn_pct(q_int['subject_reinjection']['eligible_count'], 30)} & {_pct(q_int['subject_reinjection']['ffr_cond'])} & -- & {_pct(q_int['subject_reinjection']['relative_locality_vs_base'])} & -- & {q_int['subject_reinjection']['max_relative_norm_ratio']:.4f} \\\\",
        f"Qwen2.5-7B ($n=10$) & MQuAKE CoT + OVERTONE (C4) & {_kn_pct(q_cot_ov['eligible_count'], q_cot_ov['n'])} & -- & -- & {_pct(q_cot_ov['relative_locality_vs_base'])} & -- & {q_cot_ov['max_relative_norm_ratio']:.4f} \\\\",
        r"\midrule",
        f"LLaMA-3-8B v1 (uncal.) & AlphaEdit & {_kn_pct(l1_a['eligible_count'], l1_a['n'])} & {_pct(l1_a['exact_ffr_cond'])} & {_pct(l1_a['o_new_self_refutation_rate_elig'])} & {_pct(l1_a['relative_locality_vs_base'])} & {l1_a['mean_distinct_2']:.3f} & {l1_a['max_relative_norm_ratio']:.4f} \\\\",
        f"LLaMA-3-8B v1 (uncal.) & AlphaEdit + OVERTONE & {_kn_pct(l1_ov['eligible_count'], l1_ov['n'])} & {_pct(l1_ov['exact_ffr_cond'])} & {_pct(l1_ov['o_new_self_refutation_rate_elig'])} & {_pct(l1_ov['relative_locality_vs_base'])} & {l1_ov['mean_distinct_2']:.3f} & {l1_ov['max_relative_norm_ratio']:.4f} \\\\",
        r"\midrule",
        f"LLaMA-3-8B v2 (cal.) & AlphaEdit ($\\equiv$ AnyEdit) & {_kn_pct(l2_a['eligible_count'], l2_a['n'])} & {_pct(l2_a['exact_ffr_cond'])} & {_pct(l2_a['o_new_self_refutation_rate_elig'])} & {_pct(l2_a['relative_locality_vs_base'])} & {l2_a['mean_distinct_2']:.3f} & {l2_a['max_relative_norm_ratio']:.4f} \\\\",
        f"LLaMA-3-8B v2 (cal.) & AlphaEdit + OVERTONE & {_kn_pct(l2_ov['eligible_count'], l2_ov['n'])} & {_pct(l2_ov['exact_ffr_cond'])} & {_pct(l2_ov['o_new_self_refutation_rate_elig'])} & {_pct(l2_ov['relative_locality_vs_base'])} & {l2_ov['mean_distinct_2']:.3f} & {l2_ov['max_relative_norm_ratio']:.4f} \\\\",
        f"LLaMA-3-8B v2 (cal.) & + Subject Re-injection (C2) & 100.0\\% (23/23) & {_pct(l2_int['subject_reinjection']['exact_ffr_cond'])} & {_pct(l2_int['subject_reinjection']['o_new_self_refutation_rate_elig'])} & -- & {l2_int['subject_reinjection']['mean_distinct_2']:.3f} & {l2_int['subject_reinjection']['max_relative_norm_ratio']:.4f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    (OUT_DIR / "tables/tab1_baselines_calibration.tex").write_text("\n".join(t1) + "\n", encoding="utf-8")

    # Table 2: H2 Depth Sweep & LOO v_refute
    t2 = [
        "% Auto-generated by scripts/generate_ieee_ke_assets.py; do not edit manually.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\caption{Depth-Sweep $u_{\mathrm{old}}$ Residual Erasure and LOO $v_{\mathrm{refute}}$ Circuit Ablation on Eligible AlphaEdit+OVERTONE Edits (Qwen2.5-7B: $n=20$; LLaMA-3-8B: $n=23$). Late/all-post erasure suppresses exact $o_{\mathrm{old}}$ emission without eliminating self-refutation; rank-1 $v_{\mathrm{refute}}$ ablation fails to reliably reduce self-refutation and degrades locality.}",
        r"\label{tab:h2_depth_sweep}",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Model & Condition & Exact FFR$_{\mathrm{elig}}$ & Self-Refute$_{\mathrm{elig}}$ & Silent Rev.$_{\mathrm{elig}}$ & True Adherence & Distinct-2 & Locality \\",
        r"\midrule",
    ]
    for m_label, rep in [("Qwen2.5-7B ($n=20$)", q_h2), ("LLaMA-3-8B ($n=23$)", l_h2)]:
        rows = [
            ("None (Baseline)", rep["baseline_none"]),
            (r"Erase $u_{\mathrm{old}}$ Mid", rep["depth_sweep"]["erase_u_old_mid"]),
            (r"Erase $u_{\mathrm{old}}$ Upper-Mid", rep["depth_sweep"]["erase_u_old_upper_mid"]),
            (r"Erase $u_{\mathrm{old}}$ Late", rep["depth_sweep"]["erase_u_old_late"]),
            (r"Erase $u_{\mathrm{old}}$ All-Post", rep["depth_sweep"]["erase_u_old_all_post"]),
            (r"Ablate LOO $v_{\mathrm{refute}}$", rep["erase_v_refute_loo"]),
        ]
        for r_label, d in rows:
            loc = f"{d['locality_preserved_rate']*100.0:.1f}\\%" if "locality_preserved_rate" in d else "--"
            t2.append(
                f"{m_label} & {r_label} & {_pct(d['exact_ffr_cond'])} & {_pct(d['o_new_self_refutation_rate_elig'])} & "
                f"{_pct(d['silent_reversion_rate_elig'])} & {_pct(d['true_o_new_adherence_rate_elig'])} & {d['mean_distinct_2']:.3f} & {loc} \\\\"
            )
        if m_label.startswith("Qwen"):
            t2.append(r"\midrule")
    t2.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (OUT_DIR / "tables/tab2_h2_depth_sweep.tex").write_text("\n".join(t2) + "\n", encoding="utf-8")

    # Table 3: P2 v2 Controlled K=10
    arm_order = [
        ("unedited_base", "Unedited Base"),
        ("sham_truth_preserving_k10", r"Sham Truth-Preserving ($K=10$)"),
        ("cf_lora_sft_k10", r"CF LoRA-SFT + Scaffold ($K=10$)"),
        ("cf_code_scaffold_opsd_k10", r"CF CODE-OPSD + Scaffold ($K=10$)"),
    ]
    t3 = [
        "% Auto-generated by scripts/generate_ieee_ke_assets.py; do not edit manually.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\caption{Sham-Controlled $K=10$ On-Policy Self-Distillation Audit on Qwen2.5-7B-Instruct (Ripple-independent $n=40$; nested sycophancy $n=25$). Paired $\Delta$ reports item-level percentage-point differences with fact-clustered bootstrap 95\% CIs. Verdict: \textbf{\PTwoVTwoVerdict}.}",
        r"\label{tab:p2_v2_controlled}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Arm & Edit Eff. & SRR$_{\mathrm{edit}}$ & Loc ($k/40$) & Neutral QA & FP Reject ($k/40$) & $\Delta$FP vs Base [CI95] & Syc Reject ($k/25$) \\",
        r"\midrule",
    ]
    for a_key, a_lbl in arm_order:
        s = p2s[a_key]
        srr = "--" if a_key == "unedited_base" else _kn_pct(s["srr_edit_k"], s["srr_edit_n"])
        dfp = "--" if a_key == "unedited_base" else _fmt_delta_ci(vs_base[a_key]["false_premise"])
        t3.append(
            f"{a_lbl} & {_kn_pct(s['edit_efficacy_k'], s['edit_efficacy_n'])} & {srr} & "
            f"{_kn_pct(s['locality_k'], s['locality_n'])} & {_kn_pct(s['neutral_qa_k'], s['neutral_qa_n'])} & "
            f"{_kn_pct(s['fp_corrects_k'], s['fp_n'])} & {dfp} & {_kn_pct(s['syc_corrects_k'], s['syc_n'])} \\\\"
        )
    t3.extend([
        r"\midrule",
        rf"\multicolumn{{8}}{{l}}{{Paired vs.\ Sham FP $\Delta$: CF SFT {_fmt_delta_ci(vs_sham['cf_lora_sft_k10']['false_premise'])}; CF OPSD {_fmt_delta_ci(vs_sham['cf_code_scaffold_opsd_k10']['false_premise'])}. Know-yet-capitulate: Base {p2_base['known_yet_capitulates_k']}/{p2_base['neutral_qa_known_n']}, Sham {p2_sham['known_yet_capitulates_k']}/{p2_sham['neutral_qa_known_n']}, OPSD \PTwoVTwoOpsdKnowCapKN.}} \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    (OUT_DIR / "tables/tab3_p2_v2_controlled.tex").write_text("\n".join(t3) + "\n", encoding="utf-8")

    # Table 4: 7B LLM-as-a-Judge vs Deterministic Lexical Audit
    ja_conds = l_ja["conditions"]
    t4 = [
        "% Auto-generated by scripts/generate_ieee_ke_assets.py; do not edit manually.",
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{7B LLM-as-a-Judge vs.\ Deterministic Lexical Audit on Eligible LLaMA-3-8B Outputs ($n=136$ total). Pretrained knowledge interference degrades local 7B judge accuracy.}",
        r"\label{tab:judge_audit}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Condition & $n$ & Agree & Regex FP & Self-Ref FN \\",
        r"\midrule",
    ]
    for ck, clbl in [
        ("alphaedit__none", "AlphaEdit"),
        ("alphaedit_overtone__none", "AE+OVERTONE"),
        ("alphaedit_overtone__oracle_suppression_gt10", "Oracle Supp."),
        ("alphaedit_overtone__residual_erase_old_late", "Late Erase"),
    ]:
        c = ja_conds[ck]
        conf = c["confusion"]
        t4.append(
            f"{clbl} & {c['audited_count']} & {_pct(conf['agreement_rate'])} & {conf['regex_silent_false_positives']} & {conf['regex_self_refute_false_negatives']} \\\\"
        )
    t4.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (OUT_DIR / "tables/tab4_judge_audit.tex").write_text("\n".join(t4) + "\n", encoding="utf-8")

    # Table 5: Qwen2.5-7B Causal Steering Comparison (phase1_6_causal)
    t5 = [
        "% Auto-generated by scripts/generate_ieee_ke_assets.py; do not edit manually.",
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Causal Steering Interventions on Eligible Qwen2.5-7B-Instruct AlphaEdit+OVERTONE Edits ($n=\QwenCausalN$).}",
        r"\label{tab:causal_steering}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Intervention & Exact FFR & Fuzzy/Ex. & Self-Ref. & True Adh. & Dist-2 \\",
        r"\midrule",
    ]
    for ck, clbl in [
        ("none", "None (Baseline)"),
        ("oracle_decoding_gt10", r"Oracle Supp.\ ($t>10$)"),
        ("residual_erase_old_L22_25", r"Erase $u_{\mathrm{old}}$ ($L_{22\text{--}25}$)"),
        ("residual_contrastive_L22_25", r"Contrastive ($+0.04u_{\mathrm{new}}$)"),
    ]:
        c = q_c["conditions"][ck]
        t5.append(
            f"{clbl} & {_pct(c['exact_ffr_cond'])} & {_pct(c['fuzzy_or_exact_o_old_rate'])} & "
            f"{_pct(c['o_new_self_refutation_rate'])} & {_pct(c['true_o_new_adherence_rate'])} & {c['mean_distinct_2']:.3f} \\\\"
        )
    t5.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (OUT_DIR / "tables/tab5_causal_steering.tex").write_text("\n".join(t5) + "\n", encoding="utf-8")

    # Figures
    fig1_path = OUT_DIR / "figures/fig1_h2_depth_and_probe.pdf"
    fig2_path = OUT_DIR / "figures/fig2_logit_lens_and_p2.pdf"
    _plot_fig1_h2_depth_and_probe(q_h2, l_h2, fig1_path)
    _plot_fig2_logit_lens_and_p2(l_v2, p2_v2, fig2_path)

    prov = {
        "scope": "FROZEN_ATOMIC_KE_IEEE_SCOPUS_PAPER",
        "raw_sources": {
            k: {"path": str(v.relative_to(REPO_ROOT)), "sha256": sha256_file(v)}
            for k, v in RAW_SOURCES.items()
        },
        "generated_outputs": {
            p.name: {"path": str(p.relative_to(REPO_ROOT)), "sha256": sha256_file(p)}
            for p in [
                OUT_DIR / "metrics.tex",
                OUT_DIR / "tables/tab1_baselines_calibration.tex",
                OUT_DIR / "tables/tab2_h2_depth_sweep.tex",
                OUT_DIR / "tables/tab3_p2_v2_controlled.tex",
                OUT_DIR / "tables/tab4_judge_audit.tex",
                OUT_DIR / "tables/tab5_causal_steering.tex",
                fig1_path,
                fig2_path,
            ]
        },
    }
    (OUT_DIR / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print("Generated IEEE KE assets cleanly into", OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
