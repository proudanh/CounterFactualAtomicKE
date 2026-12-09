# P1 Diagnostic Mechanistic Paper — Staged Experimental Plan (Phase 2A -> Full 300 Dual-Model)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Validate cross-model generalization of our 2-mechanism decomposition (*Silent Lexical Reversion* vs. *Steering-Resistant Epistemic Self-Refutation*) on `meta-llama/Meta-Llama-3-8B-Instruct` first (Experiment 1), then—only after passing `/dual-research` + `/anti-sycophancy` gates—scale to full 300-sample `N=1` clean evaluation on both `Qwen/Qwen2.5-7B-Instruct` (Experiment 2) and `meta-llama/Meta-Llama-3-8B-Instruct` (Experiment 3) and regenerate Living LaTeX.

**Architecture:** Build a single reusable, resumable, model-agnostic diagnostic runner (`scripts/run_p1_diagnostic.py`) that logs full per-fact metrics, 95% Wilson CIs, 3-class taxonomy (`adherent_to_o_new`, `explicit_self_refutation`, `silent_reversion`, `fuzzy_evasion`), unedited base locality, per-layer Logit-Lens, and late-layer residual-erasure causal interventions (`ResidualAttractorSteeringContext`, `alpha_old=1.0, beta_new=0.0`). Run **Experiment 1 (`LLaMA-3-8B` smoke test + 30-sample Pilot)** first and hand back via `enter_plan_mode` for a full `/dual-research` + `/anti-sycophancy` gate review before touching Experiment 2 or 3.

**Tech Stack:** Python 3.12, PyTorch 2.8, Transformers 5.24, Safetensors, WikiText-2 `C_0` thin-SVD null-space projectors, pytest.

## Global Constraints
- Purely parametric knowledge editing scope (user-locked).
- `N=1` isolated edit-probe-revert with cached WikiText-2 `C_0 = (1/N) K_0 K_0^T` null-space projectors (`max_relative_norm_ratio < 0.25`).
- Zero hardcoded numbers in `paper/main.tex`; all metrics saved to structured JSON/JSONL logs with exact reproducibility.
- Mandatory `/dual-research` + `/anti-sycophancy` audit after **EACH** experiment; if results call for changing/pivoting direction, stop and ask the user to confirm.

## Review Focus
1. **`LLaMA-3-8B-Instruct` (`14.96 GiB` bf16) OOM on 16 GiB RTX 4080:** Test `smoke_test_efficacy.py --model llama3_8b` first; if CUDA OOM occurs, offload ONLY 2 non-edit middle layers (`layers 14, 15`) when `num_layers >= 32 and free_vram_gib < 16.5` while keeping `embed_tokens`, `lm_head`, `edit_layers [4..8]`, and late layers `[24..31]` on CUDA.
2. **`LLaMA-3` tokenizer `pad_token_id is None`:** Ensure batched greedy prefilter sets `pad_token_id = eos_token_id` and restores it cleanly in `finally:`.
3. **Model-specific late crossover layers (`28` vs `32` layers):** Auto-localize the 4-layer causal intervention window from Logit-Lens (`localize_late_crossover_layers(lens_steps, num_layers)`).
4. **Spelling evasion & self-refutation conflation:** Always log `exact_ffr_cond`, `fuzzy_or_exact_o_old_rate`, `o_new_self_refutation_rate`, `silent_reversion_rate`, `true_o_new_adherence_rate`, and `mean_distinct_2` side-by-side.
5. **Resume idempotency:** Deduplicate by `fact_id` on `--resume` so restarted runs never double-count rows in JSONL checkpoints.

---

### Task 1: Save Formal Plan Document
- [x] Write `docs/superpowers/plans/2026-12-09-p1-diagnostic-mechanistic-paper.md`.

### Task 2: Build Unified Model-Agnostic `N=1` Diagnostic Runner (`scripts/run_p1_diagnostic.py`)
**Files:**
- Create: `scripts/run_p1_diagnostic.py`
- Create: `tests/editors/test_p1_diagnostic.py`

- [ ] **Step 1 (RED):** Write `tests/editors/test_p1_diagnostic.py` and verify it fails before implementation.
- [ ] **Step 2 (GREEN):** Implement `wilson_ci`, `localize_late_crossover_layers`, `build_model_g0_dataset`, `measure_base_locality`, and `run_p1_diagnostic_pipeline` in `scripts/run_p1_diagnostic.py`.
- [ ] **Step 3:** Run `.venv/bin/pytest tests/editors/test_p1_diagnostic.py -v` and `.venv/bin/pytest -q` (0 failures).
- [ ] **Step 4:** Commit Task 1 + Task 2 on `main`.

### Task 3: Experiment 1 — `meta-llama/Meta-Llama-3-8B-Instruct` Smoke Test + 30-Sample `N=1` Pilot
- [ ] **Step 1:** Check `nvidia-smi` (`>= 14.8 GiB` free) and run `scripts/smoke_test_efficacy.py --backend hf --model llama3_8b --min-efficacy 0.90`.
- [ ] **Step 2:** Run `scripts/run_p1_diagnostic.py --model llama3_8b --runs-dir runs/p1_diag_llama3_pilot30 --per-source-n 10 --logit-lens-limit 30 --resume`.
- [ ] **Step 3:** Inspect `runs/p1_diag_llama3_pilot30/metrics_summary.json` and raw fallback/intervention texts, then hand back via `enter_plan_mode` for `/dual-research` + `/anti-sycophancy` Gate 1 review before Experiment 2 (`Qwen2.5-7B` 300) or Experiment 3 (`LLaMA-3-8B` 300).

## H2 Pre-Registration Addendum (2026-12-09)
- **Fixed test set (`n=43`):** `20` Qwen2.5-7B (`runs/phase1_6_causal/generations.jsonl`) + `23` LLaMA-3-8B (`runs/p1_diag_llama3_pilot30_v2/n1_alphaedit_overtone.jsonl`) eligible `alphaedit_overtone` longform cases.
- **2A (`M3` — `o_old`-independent `v_refute`):** `erase_u_old_all_post` retains `>= 60%` of baseline `o_new_self_refutation` AND LOO `erase_v_refute_loo` reduces self-refutation by `>= 50%` with `distinct_2 >= 0.80`.
- **2B (`M2` — two-stage Mid vs Late):** `erase_u_old_mid` or `erase_u_old_all_post` reduces self-refutation by `>= 50%` while `erase_u_old_late` reduces it by `< 25%` with `distinct_2 >= 0.80`.
- **2C (Kill / Pivot):** Neither 2A nor 2B holds, or steering collapses `distinct_2 < 0.70`.
