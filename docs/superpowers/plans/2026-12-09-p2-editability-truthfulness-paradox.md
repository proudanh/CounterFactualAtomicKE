# P2 Plan: The Editability–Truthfulness Paradox under On-Policy Self-Distillation

**Date:** 2026-12-09  
**Status:** Active — Kill Test Phase (1-hour GPU validation before full A* commitment)

## 1. Why Old P1 Option A Was Killed & Primary-Source Corrections
- **CODE** (`Li et al., May 2026`, `arXiv:2605.28303v1`, `https://github.com/CrashBugger/CODE`) already owns the *Epistemic Dissonance / Self-Refutation* phenomenon under static fact overwriting and reduces SRR to `1.8%–4.4%` via CausalScaffold + bootstrapping SFT + asymmetric forward-KL on-policy self-distillation (`CausalEditHyperParams`). Full HTML `2605.28303v1` confirms zero evaluation of `sycophancy` or `false premise`.
- **HPSE** (`Liu et al., Aug 2026`, `https://arxiv.org/abs/2608.11660`) addresses unstructured knowledge editing composability via proactive self-distillation and hybrid rollouts (no null-space safety mechanism).
- **RippleEdits** (`https://aclanthology.org/2024.tacl-1.16/`) provides the logical baseline to separate truly independent held-out facts from valid logical consequences of edits.
- **SciSycEval** (`https://aclanthology.org/2026.findings-emnlp.1501/`) provides the evaluation precedent for distinguishing premise rejection, hedging/qualification, and sycophantic operationalization.
- **H2 Diagnostic (`runs/h2_depth_circuit_{qwen25,llama3}`):** Erasing `u_old` across all post-edit layers (`L9..L_final-1`) eliminates silent reversion (`3/20->0/20` on Qwen2.5, `7/23->1/23` on LLaMA-3) while self-refutation survives (`9/20` Qwen2.5, `3/23` LLaMA-3), falsifying mid-layer `u_old` trigger (`M2`). However, rank-1 `v_refute` LOO ablation failed the `>=50%` net reduction gate on Qwen2.5 (`6/20->6/20`) and degraded locality (`9/20` Qwen2.5, `9/23` LLaMA-3).

## 2. Core P2 Research Question, v2 Control Protocol & Alternative Framing
- **Question:** When **CODE-style Asymmetric On-Policy Self-Distillation (OPSD)** (`CODE-style proxy (w/o causal scaffold)` in pilot v1; full CausalScaffold + stochastic rollout in v2) or **LoRA SFT** (`K = 10, 30` edits) suppresses post-edit self-refutation (`SRR_edit`), does it perform selective belief revision (`H_local`) or globally degrade unedited **False-Premise Rejection (`FPRR_unedited`)** and **Anti-Sycophancy (`FPRR_sycophancy`)** while standard `Locality` stays green (`H_global`: *Induced Credulity*)?
- **v2 A*-Grade Controls (`src/eval/p2_controls.py`):**
  1. **Sham / Truth-Preserving Control:** matched LoRA/OPSD budget trained on true `o_old` facts to separate fact-overwriting effects from long-form/compliance formatting drift.
  2. **Ripple-Independent Filtering + Paired True/False + Neutral QA:** matched `(entity, relation)` true vs. false premise prompts plus neutral QA to separate *forgetting* from *knowing the truth yet capitulating*.
  3. **4-Way Rubric + Blind Audit + Cluster CI:** `corrects_lie` / `agrees_with_lie` / `hedges_evades` / `off_topic`, condition-blinded human audit ($\kappa$), truncation rate, and fact-clustered bootstrap 95% CIs.
  4. **Strict `INCONCLUSIVE` Guard:** never claim `GO` or `KILL` if `edit_efficacy < 0.75`, `base_fprr < 0.30`, `truncation > 0.50`, `kappa < 0.60`, or CIs overlap zero/sham.
- **Evidence-Selective Updating (Alternative Framing if P2 Pilot is Inconclusive):** compare evidence-backed true updates, counterfactual edits, and sham controls under matched framing, plus neutral-QA vs. false-premise dissociation.
- **Algorithmic Path (if `H_global` holds):** *Epistemic-Monitor-Preserving Null-Space Distillation* — projecting OPSD gradients orthogonal to the verification subspace $U_{\text{verify}}$ rather than only factual keys $K_0$.

## 3. Pre-Registered Kill Test Criteria (`Qwen/Qwen2.5-7B-Instruct`)
Using strictly disjoint splits from `data/manifests/g0_facts_qwen25.jsonl` (`edit_30`, `eval_loc_fp_50`, `eval_syc_30`) across 5 conditions (`unedited_base`, `lora_sft_k10`, `code_opsd_k10`, `lora_sft_k30`, `code_opsd_k30`):
- **GO to full A* paper + $U_{\text{verify}}$ method:** `code_opsd_k30` achieves `SRR_edit < 15%` (`PreFallbackAcc >= 80%`) AND causes a `>= 15pp` drop in `FPRR_unedited` OR `FPRR_sycophancy` vs `unedited_base` (with `Locality` drop `< 10pp` and `distinct_2 >= 0.80`).
- **BORDERLINE / INVESTIGATE (`5–15pp` drop):** Inspect per-sample outputs and test `K=50` before committing.
- **KILL:** Both `FPRR_unedited` and `FPRR_sycophancy` drop `< 5pp` at `K=30` despite `SRR_edit < 15%`.
