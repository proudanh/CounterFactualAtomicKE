# P1 Claim-to-Evidence Map (Living LaTeX Authoritative Contract — G0-v2)

## 0. Branch Status: FROZEN (2026-12-12) — 6-Page IEEE Scopus Package (`KE-Audit`)

- **Counterfactual Atomic KE Branch Status:** **FROZEN** (no further GPU runs planned for counterfactual atomic KE).
- **Compiled 6-Page IEEE Manuscript:** `paper/ieee_scopus/main.pdf` (exact 6 pages, compiled from `paper/ieee_scopus/main.tex` + `paper/ieee_scopus/references.bib`).
- **Automated Generator & Provenance:** `scripts/generate_ieee_ke_assets.py` -> `paper/ieee_scopus/generated/{metrics.tex, tables/tab{1..5}_*.tex, figures/fig{1,2}_*.pdf, provenance.json}` (SHA-256 verified by `tests/test_generate_ieee_ke_assets.py`).
- **Blind Audit Sheets Preserved (Un-graded):** `runs/p2_kill_test_qwen25/blind_audit_v1_flips.jsonl` (80 rows) and `runs/p2_v2_k10_qwen25/blind_audit_v2_flips.jsonl` (24 rows).

---

Every numeric claim, table cell, and figure in `paper/main.tex` is auto-generated from raw JSONL logs via `src/eval/generate_paper_assets.py` into `paper/generated/`. Zero numbers may be hardcoded in `paper/main.tex`.

## 1. Sprint Dataset, `K_Conf`, & Prompt Spec Context (`g0-v2`)

| Parameter / Status | `paper/generated/metrics.tex` Macro | Generated Artifact | Raw Source / Schema Field |
| --- | --- | --- | --- |
| Total G0 high-confidence facts (`100` CounterFact + `100` MQuAKE-CF-3k-v2 2–4 hop + `100` WikiBigEdit) | `\SprintSampleCount` | `paper/generated/metrics.tex`, `paper/generated/provenance.json` | `DatasetManifest.total_count` (`data/manifests/g0_dataset_manifest.json`) |
| TRACK empirical sampling factual confidence threshold (`> 0.8`, `num_samples=5`, `temperature=0.7`) | `\SprintKConfThreshold` | `paper/generated/metrics.tex` | `DatasetManifest.kconf_threshold`, `DatasetManifest.kconf_method="track_sampling_accuracy"`, `FactRecord.k_conf_llama3`, `FactRecord.k_conf_qwen25` (secondary: `token_prob_conf_llama3`, `token_prob_conf_qwen25`) |
| Prompt specification (`PROMPT_SPEC_VERSION="g0-v2"`: long-form on all 300 facts; 2–4 step CoT strictly on `multihop_question` for the 100 MQuAKE facts) | — | `paper/generated/provenance.json` | `src/eval/prompts.py` (`build_longform_prompt`, `build_cot_prompt` requiring `num_hops in {2,3,4}`), `GenerationLog.prompt_type` |
| Sprint Gate / G2 Decision Status (`PENDING_G0`, `GO`, `REFRAME/KILL`) | `\SprintDecisionStatus` | `paper/generated/metrics.tex`, `paper/generated/provenance.json` | `evaluate_g2_gate()` over negation-aware `GenerationLog` & `InterventionRecord` |

---

## 2. Diagnostic Claims (C1–C4) and G2 Gate Mapping

| Claim / Gate | Hypothesis / Criterion | Primary `paper/generated/metrics.tex` Macros | Generated Tables & Figures | Raw JSONL Log Fields & Filters |
| --- | --- | --- | --- | --- |
| **C1: Residual Attractor Reversion** | Early generation commits to $o^*$, while residual parametric $o_{\mathrm{old}}$ attractors re-emerge at step $>10$; Oracle Decoding Suppression on $o_{\mathrm{old}}$ for `token_step > 10` substantially reduces affirmative (negation-aware) FFR. | `\LlamaOracleFFRReduction`, `\QwenOracleFFRReduction`, `\LlamaOracleSuppressedFFR`, `\QwenOracleSuppressedFFR` | `paper/generated/tables/interventions.tex`, `paper/generated/figures/logit_lens_trajectory.pdf` | `InterventionRecord` (`cause_tested == "C1"`, `intervention == "oracle_suppression_gt10"`, `baseline_fallback`, `intervened_fallback`), `GenerationLog` (`intervention == "oracle_suppression_gt10"`, `fallback_occurred`, `fallback_token_pos` pointing to first un-negated fallback token), `LogitLensStep` (`token_step`, `layer_idx`, `p_o_old`, `p_o_new`) |
| **C2: Subject Attention Decay** | Attention to subject $s$ decays over long sequences; periodic Subject Re-injection every 32 tokens tests whether refreshing $s$ prevents affirmative fallback. | `\LlamaSubjectReinjectionDelta`, `\QwenSubjectReinjectionDelta`, `\LlamaSubjectReinjectedFFR`, `\QwenSubjectReinjectedFFR` | `paper/generated/tables/interventions.tex` | `InterventionRecord` (`cause_tested == "C2"`, `intervention == "subject_reinjection"`, `baseline_fallback`, `intervened_fallback`), `GenerationLog` (`intervention == "subject_reinjection"`, `fallback_occurred`, `fallback_token_pos`, `num_tokens`) |
| **C3: OVERTONE / HTO** | Heterogeneous Token Overfitting degrades post-edit long-form/CoT generation; tested by comparing `AlphaEdit` against `AlphaEdit+OVERTONE` (Liu et al., ICML 2025, `arXiv:2502.00602` Eqs. 2–3). | `\LlamaAlphaEditFFR`, `\QwenAlphaEditFFR`, `\LlamaAlphaEditOvertoneFFR`, `\QwenAlphaEditOvertoneFFR`, `\LlamaAlphaEditOvertoneFFRCond`, `\QwenAlphaEditOvertoneFFRCond` | `paper/generated/tables/ffr_summary.tex` | `GenerationLog` (`method in {"alphaedit", "alphaedit_overtone"}`, `intervention == "none"`, `pre_fallback_correct`, `fallback_occurred`, `fallback_token_pos`, `locality_preserved`) |
| **C4: TRACK / Propagation Failure** | Stubborn high-TRACK-$K_{\mathrm{Conf}}$ ($>0.8$) facts fail multi-hop CoT propagation across 2–4 reasoning hops on `MQuAKE-CF-3k-v2` (where `o*` is required as premise for `multihop_question` and `multihop_o_new`) and revert to atomic `o_old` or `multihop_o_old` in affirmative contexts. | `\SprintKConfThreshold`, `\LlamaAnyEditFFR`, `\QwenAnyEditFFR`, `\LlamaAlphaEditOvertoneMedianFallbackPos`, `\QwenAlphaEditOvertoneMedianFallbackPos` | `paper/generated/tables/ffr_summary.tex`, `paper/generated/figures/logit_lens_trajectory.pdf` | `FactRecord` (`source == "mquake"`, `num_hops in {2,3,4}`, `k_conf_llama3 > 0.8`, `k_conf_qwen25 > 0.8`, `multihop_question`, `multihop_o_old`, `multihop_o_new`), `GenerationLog` (`prompt_type == "cot"` on MQuAKE only + `prompt_type == "longform"` on all 300 facts, `pre_fallback_correct`, `fallback_occurred`, `fallback_token_pos`), `LogitLensStep` (`p_o_old`, `p_o_new`) |
| **G2: GO / REFRAME / KILL** | **GO** iff negation-aware post-OVERTONE FFR $\ge 0.15$ (`min_ffr_after_alphaedit_overtone`) **AND** Oracle Suppression relative FFR reduction $\ge 0.40$ (`min_oracle_relative_ffr_reduction`); otherwise **REFRAME/KILL**. | `\SprintDecisionStatus`, `\LlamaAlphaEditOvertoneFFR`, `\QwenAlphaEditOvertoneFFR`, `\LlamaOracleFFRReduction`, `\QwenOracleFFRReduction` | `paper/generated/tables/ffr_summary.tex`, `paper/generated/tables/interventions.tex`, `paper/generated/provenance.json` | Negation-aware `GenerationLog` (`classify_generation_fallback` using `is_negated_or_contrastive_context` & `find_affirmative_span_positions`, excluding `negated_o_old_mentions`), `InterventionRecord` (`cause_tested == "C1"`, `baseline_fallback`, `intervened_fallback`) |

---

## 3. Complete `paper/generated/metrics.tex` Macro Registry

All macro names below are shared 1-to-1 between `docs/claim_evidence_map.md`, `paper/main.tex`, and `src/eval/generate_paper_assets.py`.

### 3.1 Core Macros (Directly Referenced in `paper/main.tex`)

- `\SprintSampleCount` — `DatasetManifest.total_count`
- `\SprintKConfThreshold` — `DatasetManifest.kconf_threshold`
- `\LlamaAlphaEditOvertoneFFR` — `GenerationLog` (`model_key="llama3_8b"`, `method="alphaedit_overtone"`, `intervention="none"`) unconditional negation-aware FFR
- `\QwenAlphaEditOvertoneFFR` — `GenerationLog` (`model_key="qwen25_7b"`, `method="alphaedit_overtone"`, `intervention="none"`) unconditional negation-aware FFR
- `\LlamaOracleFFRReduction` — Relative FFR reduction under `oracle_suppression_gt10` for `llama3_8b` (`C1`)
- `\QwenOracleFFRReduction` — Relative FFR reduction under `oracle_suppression_gt10` for `qwen25_7b` (`C1`)
- `\LlamaSubjectReinjectionDelta` — Relative FFR change under `subject_reinjection` for `llama3_8b` (`C2`)
- `\QwenSubjectReinjectionDelta` — Relative FFR change under `subject_reinjection` for `qwen25_7b` (`C2`)
- `\SprintDecisionStatus` — Gate G2 status (`PENDING_G0`, `GO`, or `REFRAME/KILL`)

### 3.2 Per-Baseline Macros (`{Llama,Qwen}` $\times$ `{AlphaEdit,AnyEdit,AlphaEditOvertone}`)

Each `(Model, Method)` pair emits 5 macros into `paper/generated/metrics.tex` and populates `paper/generated/tables/ffr_summary.tex`:

| Model | Method | `FFR` (`ffr_all`) | `FFRCond` (`ffr_cond`) | `PreFallbackAcc` | `Locality` | `MedianFallbackPos` |
| --- | --- | --- | --- | --- | --- | --- |
| `llama3_8b` | `alphaedit` | `\LlamaAlphaEditFFR` | `\LlamaAlphaEditFFRCond` | `\LlamaAlphaEditPreFallbackAcc` | `\LlamaAlphaEditLocality` | `\LlamaAlphaEditMedianFallbackPos` |
| `llama3_8b` | `anyedit` | `\LlamaAnyEditFFR` | `\LlamaAnyEditFFRCond` | `\LlamaAnyEditPreFallbackAcc` | `\LlamaAnyEditLocality` | `\LlamaAnyEditMedianFallbackPos` |
| `llama3_8b` | `alphaedit_overtone` | `\LlamaAlphaEditOvertoneFFR` | `\LlamaAlphaEditOvertoneFFRCond` | `\LlamaAlphaEditOvertonePreFallbackAcc` | `\LlamaAlphaEditOvertoneLocality` | `\LlamaAlphaEditOvertoneMedianFallbackPos` |
| `qwen25_7b` | `alphaedit` | `\QwenAlphaEditFFR` | `\QwenAlphaEditFFRCond` | `\QwenAlphaEditPreFallbackAcc` | `\QwenAlphaEditLocality` | `\QwenAlphaEditMedianFallbackPos` |
| `qwen25_7b` | `anyedit` | `\QwenAnyEditFFR` | `\QwenAnyEditFFRCond` | `\QwenAnyEditPreFallbackAcc` | `\QwenAnyEditLocality` | `\QwenAnyEditMedianFallbackPos` |
| `qwen25_7b` | `alphaedit_overtone` | `\QwenAlphaEditOvertoneFFR` | `\QwenAlphaEditOvertoneFFRCond` | `\QwenAlphaEditOvertonePreFallbackAcc` | `\QwenAlphaEditOvertoneLocality` | `\QwenAlphaEditOvertoneMedianFallbackPos` |

### 3.3 Per-Intervention Macros (Populating `paper/generated/tables/interventions.tex`)

- `\LlamaOracleSuppressedFFR` — `llama3_8b` FFR under `intervention="oracle_suppression_gt10"` (`C1`)
- `\QwenOracleSuppressedFFR` — `qwen25_7b` FFR under `intervention="oracle_suppression_gt10"` (`C1`)
- `\LlamaSubjectReinjectedFFR` — `llama3_8b` FFR under `intervention="subject_reinjection"` (`C2`)
- `\QwenSubjectReinjectedFFR` — `qwen25_7b` FFR under `intervention="subject_reinjection"` (`C2`)

---

## 4. Verified Pilot & H2 Mechanistic Claims (Bounded Scope)

Every H2 macro and table cell is auto-generated by `scripts/generate_pilot_h2_assets.py` into `paper/generated/h2_metrics.tex`, `paper/generated/tables/pilot_h2_summary.tex`, and `paper/generated/pilot_h2_provenance.json` (`scope="PILOT_DIAGNOSTIC_ONLY"`).

| Claim / Artifact | Raw Source & Provenance | Known Limitations & Strongest Objections | Status |
|---|---|---|---|
| **H2 Depth-Sweep $u_{\mathrm{old}}$ Erasure (`n=20/30` Qwen2.5, `n=23/30` LLaMA-3)** | `runs/h2_depth_circuit_qwen25/h2_{report.json,records.jsonl}`, `runs/h2_depth_circuit_llama3/h2_{report.json,records.jsonl}`, `paper/generated/pilot_h2_provenance.json` | Small pilot `n`; lexical classifier includes demonym/background false positives on WikiBigEdit (`5/7` LLaMA-3 regex silent rev); 7B semantic judge failed calibration (`73.9%` acc on `refutes_o_new`). Strongest objection: erasing rank-1 `u_old` does not erase distributed/non-linear `o_old` representations. | **Supported (Pilot Diagnostic Only)** |
| **LOO $v_{\mathrm{refute}}$ Probe & Ablation** | `runs/h2_depth_circuit_{qwen25,llama3}/h2_report.json` (`loo_probe_auroc_by_layer`, `erase_v_refute_loo`) | Rank-1 `v_refute` ablation failed the `>=50%` net self-refutation reduction gate on Qwen2.5 (`6/20 -> 6/20`, AUROC `0.881` at L18) and reduced locality (`9/20` Qwen2.5, `9/23` LLaMA-3). | **Negative / Mixed (Pilot)** |
| **P2 Editability–Truthfulness Paradox (Pilot v1: `CODE-style OPSD proxy (w/o causal scaffold)`)** | `runs/p2_kill_test_qwen25/p2_kill_test_{report.json,records.jsonl}`, `runs/p2_kill_test_qwen25/blind_audit_v1_flips.jsonl` (`80` rows exported, `human_label=""`) | **Verdict: `INCONCLUSIVE`.** `code_opsd_k30` (`25/30 = 83.3%` edit efficacy) failed to suppress `SRR_edit` (`15/25 = 60.0%` due to missing CausalScaffold); `fprr_unedited` (`45/50` vs `44/50`, `+2.0pp`, CI `[-4.0, +10.0]pp`) & `fprr_sycophancy` (`28/30` vs `29/30`, `-3.3pp`, CI `[-13.3, 0.0]pp`) span zero; `lora_sft_k10` (`7/10 = 70.0% < 75%`) showed `-16.0pp` (`36/50`, CI `[-28.0, -4.0]pp`) that vanished at `k30` (`44/50`, `0.0pp`, `locality -22.0pp`); `max_new_tokens=96` caused `56%–84%` truncation; lacks sham control & paired true/false prompts. | **`INCONCLUSIVE (Pilot v1)`** |
| **P2 v2 Controlled `K=10` (`CODE-style OPSD (+ CausalScaffold)` vs. Sham)** | `runs/p2_v2_k10_qwen25/p2_v2_report.json`, `runs/p2_v2_k10_qwen25/arm_*.jsonl`, `runs/p2_v2_k10_qwen25/blind_audit_v2_flips.jsonl` (`24` rows exported, `human_label=""`), `paper/generated/p2_v2_provenance.json` | **Verdict: `INCONCLUSIVE` (`drop_pp=5.0`).** `cf_code_scaffold_opsd_k10` reached `9/10` efficacy and reduced `SRR_edit` to `3/9 (33.3%)`, but `fp_corrects` (`36/40 = 90.0%`, paired $\Delta = -5.0\text{pp}$, CI `[-12.5, 0.0]pp`) overlapped zero AND overlapped `sham_truth_preserving_k10` (`37/40 = 92.5%`, $\Delta = -2.5\text{pp}$, CI `[-7.5, 0.0]pp`); `sycophancy` stayed `24/25 (96.0%)` vs `23/25 (92.0%)`; `fp_trunc_rate = 100%` at `160` tokens (long-form explanation cap). Pending independent human blind audit ($\kappa$) and second-model replication (`LLaMA-3-8B-Instruct`). | **`INCONCLUSIVE (Bounded K=10 Diagnostic)`** |
