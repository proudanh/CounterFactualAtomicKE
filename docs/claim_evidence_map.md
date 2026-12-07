# P1 Claim-to-Evidence Map (Living LaTeX Authoritative Contract)

Every numeric claim, table cell, and figure in `paper/main.tex` is auto-generated from raw JSONL logs via `src/eval/generate_paper_assets.py` into `paper/generated/`. Zero numbers may be hardcoded in `paper/main.tex`.

## 1. Sprint Dataset & Gate Context

| Parameter / Status | `paper/generated/metrics.tex` Macro | Generated Artifact | Raw Source / Schema Field |
| --- | --- | --- | --- |
| Total G0 high-confidence facts (`100` CounterFact + `100` UnKEBench + `100` WikiBigEdit) | `\SprintSampleCount` | `paper/generated/metrics.tex`, `paper/generated/provenance.json` | `DatasetManifest.total_count` (`data/manifests/g0_dataset_manifest.json`) |
| TRACK pre-training factual confidence threshold (`> 0.8`) | `\SprintKConfThreshold` | `paper/generated/metrics.tex` | `DatasetManifest.kconf_threshold` (`configs/sprint_p1.yaml:datasets.kconf_threshold`), `FactRecord.k_conf_llama3`, `FactRecord.k_conf_qwen25` |
| Sprint Gate / G2 Decision Status (`PENDING_G0`, `GO`, `REFRAME/KILL`) | `\SprintDecisionStatus` | `paper/generated/metrics.tex`, `paper/generated/provenance.json` | `evaluate_g2_gate()` over `GenerationLog` & `InterventionRecord` |

---

## 2. Diagnostic Claims (C1–C4) and G2 Gate Mapping

| Claim / Gate | Hypothesis / Criterion | Primary `paper/generated/metrics.tex` Macros | Generated Tables & Figures | Raw JSONL Log Fields & Filters |
| --- | --- | --- | --- | --- |
| **C1: Residual Attractor Reversion** | Early generation commits to $o^*$, while residual parametric $o_{\mathrm{old}}$ attractors re-emerge at step $>10$; Oracle Decoding Suppression on $o_{\mathrm{old}}$ for `token_step > 10` substantially reduces FFR. | `\LlamaOracleFFRReduction`, `\QwenOracleFFRReduction`, `\LlamaOracleSuppressedFFR`, `\QwenOracleSuppressedFFR` | `paper/generated/tables/interventions.tex`, `paper/generated/figures/logit_lens_trajectory.pdf` | `InterventionRecord` (`cause_tested == "C1"`, `intervention == "oracle_suppression_gt10"`, `baseline_fallback`, `intervened_fallback`), `GenerationLog` (`intervention == "oracle_suppression_gt10"`, `fallback_occurred`, `fallback_token_pos`), `LogitLensStep` (`token_step`, `layer_idx`, `p_o_old`, `p_o_new`) |
| **C2: Subject Attention Decay** | Attention to subject $s$ decays over long sequences; periodic Subject Re-injection every 32 tokens tests whether refreshing $s$ prevents fallback. | `\LlamaSubjectReinjectionDelta`, `\QwenSubjectReinjectionDelta`, `\LlamaSubjectReinjectedFFR`, `\QwenSubjectReinjectedFFR` | `paper/generated/tables/interventions.tex` | `InterventionRecord` (`cause_tested == "C2"`, `intervention == "subject_reinjection"`, `baseline_fallback`, `intervened_fallback`), `GenerationLog` (`intervention == "subject_reinjection"`, `fallback_occurred`, `fallback_token_pos`, `num_tokens`) |
| **C3: OVERTONE / HTO** | Heterogeneous Token Overfitting degrades post-edit long-form/CoT generation; tested by comparing `AlphaEdit` against `AlphaEdit+OVERTONE`. | `\LlamaAlphaEditFFR`, `\QwenAlphaEditFFR`, `\LlamaAlphaEditOvertoneFFR`, `\QwenAlphaEditOvertoneFFR`, `\LlamaAlphaEditOvertoneFFRCond`, `\QwenAlphaEditOvertoneFFRCond` | `paper/generated/tables/ffr_summary.tex` | `GenerationLog` (`method in {"alphaedit", "alphaedit_overtone"}`, `intervention == "none"`, `pre_fallback_correct`, `fallback_occurred`, `fallback_token_pos`, `locality_preserved`) |
| **C4: TRACK / Propagation Failure** | Stubborn high-$K_{\mathrm{Conf}}$ ($>0.8$) facts fail multi-step CoT propagation across reasoning hops and revert in long-form/CoT outputs even after token-level smoothing. | `\SprintKConfThreshold`, `\LlamaAnyEditFFR`, `\QwenAnyEditFFR`, `\LlamaAlphaEditOvertoneMedianFallbackPos`, `\QwenAlphaEditOvertoneMedianFallbackPos` | `paper/generated/tables/ffr_summary.tex`, `paper/generated/figures/logit_lens_trajectory.pdf` | `FactRecord` (`k_conf_llama3 > 0.8`, `k_conf_qwen25 > 0.8`, `source`), `GenerationLog` (`prompt_type in {"longform", "cot"}`, `pre_fallback_correct`, `fallback_occurred`, `fallback_token_pos`), `LogitLensStep` (`p_o_old`, `p_o_new`) |
| **G2: GO / REFRAME / KILL** | **GO** iff post-OVERTONE FFR $\ge 0.15$ (`min_ffr_after_alphaedit_overtone`) **AND** Oracle Suppression relative FFR reduction $\ge 0.40$ (`min_oracle_relative_ffr_reduction`); otherwise **REFRAME/KILL**. | `\SprintDecisionStatus`, `\LlamaAlphaEditOvertoneFFR`, `\QwenAlphaEditOvertoneFFR`, `\LlamaOracleFFRReduction`, `\QwenOracleFFRReduction` | `paper/generated/tables/ffr_summary.tex`, `paper/generated/tables/interventions.tex`, `paper/generated/provenance.json` | `GenerationLog` (`method == "alphaedit_overtone"`, `intervention in {"none", "oracle_suppression_gt10"}`, `fallback_occurred`, `pre_fallback_correct`), `InterventionRecord` (`cause_tested == "C1"`, `baseline_fallback`, `intervened_fallback`) |

---

## 3. Complete `paper/generated/metrics.tex` Macro Registry

All macro names below are shared 1-to-1 between `docs/claim_evidence_map.md`, `paper/main.tex`, and `src/eval/generate_paper_assets.py`.

### 3.1 Core Macros (Directly Referenced in `paper/main.tex`)

- `\SprintSampleCount` — `DatasetManifest.total_count`
- `\SprintKConfThreshold` — `DatasetManifest.kconf_threshold`
- `\LlamaAlphaEditOvertoneFFR` — `GenerationLog` (`model_key="llama3_8b"`, `method="alphaedit_overtone"`, `intervention="none"`) unconditional FFR
- `\QwenAlphaEditOvertoneFFR` — `GenerationLog` (`model_key="qwen25_7b"`, `method="alphaedit_overtone"`, `intervention="none"`) unconditional FFR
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
