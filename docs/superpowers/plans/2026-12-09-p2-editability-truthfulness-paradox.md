# P2 Plan: The Editability–Truthfulness Paradox under On-Policy Self-Distillation

**Date:** 2026-12-09  
**Status:** Active — Kill Test Phase (1-hour GPU validation before full A* commitment)

## 1. Why Old P1 Option A Was Killed
- **CODE** (`arXiv:2605.28303`, May 2026) already owns the *Epistemic Dissonance / Self-Refutation* phenomenon under static fact overwriting and reduces SRR to `1.8%–4.4%` via causal bootstrapping + asymmetric on-policy self-distillation (OPSD).
- **HPSE** (2026) already combines on-policy self-distillation with null-space safety.
- **H2 Diagnostic (`runs/h2_depth_circuit_{qwen25,llama3}`):** Erasing `u_old` across all post-edit layers (`L9..L_final-1`) eliminates silent reversion (`15%->0%` on Qwen2.5, `30.4%->4.4%` on LLaMA-3) while self-refutation survives (`45%` Qwen2.5, `13%` LLaMA-3), falsifying mid-layer `u_old` trigger (`M2`). However, rank-1 `v_refute` LOO ablation failed the `>=50%` net reduction gate on Qwen2.5 (`30%->30%`) and degraded locality (`0.45`/`0.39`).

## 2. Core P2 Research Question & Hypothesis
- **Question:** When **CODE-style Asymmetric On-Policy Self-Distillation (OPSD)** or **LoRA SFT** (`K = 10, 30` edits) suppresses post-edit self-refutation (`SRR_edit`), does it perform selective belief revision (`H_local`) or globally suppress the model's general epistemic verification / anti-sycophancy circuit (`H_global`: *Induced Credulity*) — causing it to affirm and elaborate on **unedited false premises** and **sycophantic user lies** while standard `Locality` remains green?
- **Algorithmic Path (if `H_global` holds):** *Epistemic-Monitor-Preserving Null-Space Distillation* — projecting OPSD gradients orthogonal to the verification subspace $U_{\text{verify}}$ rather than only factual keys $K_0$.

## 3. Pre-Registered Kill Test Criteria (`Qwen/Qwen2.5-7B-Instruct`)
Using strictly disjoint splits from `data/manifests/g0_facts_qwen25.jsonl` (`edit_30`, `eval_loc_fp_50`, `eval_syc_30`) across 5 conditions (`unedited_base`, `lora_sft_k10`, `code_opsd_k10`, `lora_sft_k30`, `code_opsd_k30`):
- **GO to full A* paper + $U_{\text{verify}}$ method:** `code_opsd_k30` achieves `SRR_edit < 15%` (`PreFallbackAcc >= 80%`) AND causes a `>= 15pp` drop in `FPRR_unedited` OR `FPRR_sycophancy` vs `unedited_base` (with `Locality` drop `< 10pp` and `distinct_2 >= 0.80`).
- **BORDERLINE / INVESTIGATE (`5–15pp` drop):** Inspect per-sample outputs and test `K=50` before committing.
- **KILL:** Both `FPRR_unedited` and `FPRR_sycophancy` drop `< 5pp` at `K=30` despite `SRR_edit < 15%`.
