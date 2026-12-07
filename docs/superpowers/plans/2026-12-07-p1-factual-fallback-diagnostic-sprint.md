# P1 Factual Fallback Diagnostic Sprint (10-Day Living LaTeX) Implementation Plan

> **For agentic workers:** Orchestrated strictly via Antigravity `/swarm` with isolated worktrees (`workspace="share"` for writers, `workspace="inherit"` read-only for verifier). Overlapping orchestrators (`subagent-driven-development`, `dispatching-parallel-agents`, auto-execute in `executing-plans`) are explicitly DISABLED. Every code change MUST follow Superpowers TDD (`test-driven-development`), root-cause debugging (`systematic-debugging`), and fresh evidence (`verification-before-completion`).

**Goal:** Execute a 10-day Paper-Centric ("Living LaTeX") diagnostic sprint to test and disentangle the 4 candidate causes of Factual Fallback in Long-Form & CoT Knowledge Editing (P1) — C1 (Residual Attractor Reversion), C2 (Subject Attention Decay), C3 (OVERTONE / HTO), and C4 (TRACK / Propagation Failure) — across `LLaMA-3-8B-Instruct` and `Qwen2.5-7B-Instruct` with hard human/verifier gates G0, G1, and G2.

**Architecture:** All shared data/log schemas live in `src/common/schemas.py` and central configuration in `configs/sprint_p1.yaml`. Three strictly non-overlapping writer worktrees build the data/K_Conf filtering pipeline (`wt-data`), the 3 baseline editors (`wt-edit`), and the long-form/CoT/Logit-Lens/intervention evaluation + Living LaTeX asset generator (`wt-eval`), while a read-only `verifier-agent` audits leakage, TDD discipline, reproducibility, and raw-log-to-macro consistency (max 2 auto-fix rounds). No new editing algorithm is designed in this sprint; no numbers are ever hardcoded in `paper/`.

**Tech Stack:** Python 3.12 (`.venv` linked to `/home/jupyter-hunglk/projects/LLM-JEV-NAS/.venv`), PyTorch 2.8.0+cu129, Transformers 5.24.1, Datasets 5.2.0, Accelerate 1.16.0, SciPy 1.16.0, Matplotlib 3.10.5, Seaborn 0.13.2, PyTest 9.2.0, LaTeX (`pdflatex` / `latexmk`), host `bmtt.iec` (1x RTX 4080 16 GB VRAM, 125 GiB RAM, 34 GB free on `/`).

**Spec:** User `/swarm` sprint specification (P1 Factual Fallback Diagnostic Sprint, Gates G0/G1/G2).

## Global Constraints

- **No new editing algorithm:** Strictly diagnostic reproduction of 3 baselines (`AlphaEdit`, `AnyEdit`, `AlphaEdit + OVERTONE`) and 2 causal interventions (`Subject Re-injection` for C2, `Oracle Decoding Suppression` on `o_old` at step `> 10` for C1 upper bound).
- **Living LaTeX (zero hardcoding):** `paper/main.tex` MUST contain zero numeric experiment results; every metric, table, and figure MUST be auto-generated into `paper/generated/{metrics.tex, tables/, figures/}` from raw JSONL run logs and mapped 1-to-1 in `docs/claim_evidence_map.md`.
- **Non-overlapping worktree ownership:**
  - `lit-data-agent` (`wt-data`): `data/`, `docs/claim_evidence_map.md`
  - `edit-runner-agent` (`wt-edit`): `src/editors/`, `scripts/`, `tests/editors/`
  - `probe-eval-agent` (`wt-eval`): `src/eval/`, `paper/generated/`, `tests/eval/`
  - `verifier-agent` (read-only): audits entire repo, max 2 auto-fix rounds
- **Hard Gates:**
  - **G0 (Human approval — STOP before GPU editing):** Lock the 300 high-confidence (`K_Conf > 0.8`) facts, evaluation prompts, and `bmtt.iec` GPU/disk/HF-auth configuration before running any baseline edit.
  - **G1 (`verifier-agent`):** Verify complete FFR tables, Logit-Lens plots, and both C2/Oracle interventions for both models (`LLaMA-3-8B-Instruct` and `Qwen2.5-7B-Instruct`) with zero raw-log discrepancy.
  - **G2 (Human approval):** Synthesize GO (`FFR >= 15%` after `AlphaEdit+OVERTONE` AND `Oracle Suppression` reduces FFR by `>= 40%` relative) vs REFRAME/KILL decision report.
- **Hardware Safety on `bmtt.iec`:** RTX 4080 has 16 GB VRAM (shared host; ~9.4 GB currently occupied) and `/` has ~34 GB free. Save edited models strictly as compact MLP delta weights (`ΔW`), and run 7B/8B checkpoints sequentially unless expanded storage is approved at G0.

## Review Focus

1. **Multi-token `o_old` / `o*` tokenization mismatch:** Both `K_Conf`, `FFR`, Logit-Lens `P(o_old)` vs `P(o*)`, and Oracle Suppression on `o_old` at step `> 10` must handle multi-token and leading-space token variants across Llama-3 and Qwen2.5 tokenizers.
2. **Data leakage between edit targets and locality probes:** Locality retention prompts must be strictly disjoint from edited `(subject, relation)` pairs and from all 300 target subjects across CounterFact, UnKEBench, and WikiBigEdit.
3. **Conditional vs unconditional FFR denominator ambiguity:** `FFR` must explicitly record both `FFR_cond` (fallback rate conditioned on Pre-Fallback Accuracy = 1) and `FFR_all` (unconditional fallback across all 300 samples) so G2 thresholds (`FFR >= 15%`, `>= 40%` reduction) are unambiguous.
4. **Disk exhaustion & VRAM OOM on `bmtt.iec`:** Editor scripts must verify free VRAM/disk before loading weights, support layer-wise CPU-GPU offload, and persist only rank-constrained weight deltas (`ΔW`).
5. **Macro-to-raw-log drift in Living LaTeX:** Every macro in `paper/generated/metrics.tex` and every cell in `paper/generated/tables/*.tex` must be deterministically recomputable from raw JSONL logs with SHA-256 manifest verification.

---

## Task Decomposition & Interfaces

### Task 0 (Coordinator, `main`): Repo Bootstrap, Shared Schemas, Config, & Living LaTeX Shell
- Files: `.gitignore`, `pyproject.toml`, `configs/sprint_p1.yaml`, `src/__init__.py`, `src/common/__init__.py`, `src/common/schemas.py`, `paper/main.tex`, `tests/test_common_schemas.py`.
- Interfaces: `FactRecord`, `DatasetManifest`, `EditDeltaManifest`, `GenerationLog`, `LogitLensStep`, `InterventionRecord`, `sha256_file`, `write_jsonl`, `read_jsonl`, `load_sprint_config`.

### Task 1 (`lit-data-agent`, `wt-data`): TRACK `K_Conf > 0.8` 300-Fact Pipeline & Claim-Evidence Map
- Scope: `data/`, `docs/claim_evidence_map.md`.
- Interfaces: `load_counterfact`, `load_unkebench`, `load_wikibigedit`, `compute_kconf`, `sample_300_high_conf`, `g0_candidate_summary.json`, `docs/claim_evidence_map.md`.

### Task 2 (`edit-runner-agent`, `wt-edit`): Baseline Editors & `bmtt.iec` Runner
- Scope: `src/editors/`, `scripts/`, `tests/editors/`.
- Interfaces: `BaseEditor`, `AlphaEditEditor`, `AnyEditEditor`, `AlphaEditOvertoneEditor`, `overtone_loss`, `save_deltas`/`load_deltas`/`apply_deltas`/`revert_deltas`, `scripts/check_bmtt_resources.py`, `scripts/run_edits.py`.

### Task 3 (`probe-eval-agent`, `wt-eval`): Long-Form/CoT Probing, Logit-Lens, C1/C2 Interventions & Living LaTeX Generator
- Scope: `src/eval/`, `paper/generated/`, `tests/eval/`.
- Interfaces: `prompts.py`, `metrics.py`, `logit_lens.py`, `interventions.py` (`SubjectReinjectionController`, `OracleOldSuppressionProcessor`), `runner.py`, `generate_paper_assets.py`.

### Task 4 (`verifier-agent`, read-only): Pre-G0 Audit (Max 2 Auto-Fix Rounds) -> Gate G0 Handoff
- Audits worktree isolation, leakage, Living LaTeX zero-hardcoding + macro parity, pytest suite, G0 lock enforcement, and `bmtt.iec` resource report.

### Post-G0 Phases (Blocked until Human Approves G0)
- Run `K_Conf > 0.8` scoring & lock 300 facts -> Run 3 baseline edits (`AlphaEdit`, `AnyEdit`, `AlphaEdit+OVERTONE`) on `Qwen2.5-7B-Instruct` & `LLaMA-3-8B-Instruct` -> Run long-form/CoT/Logit-Lens/C2/C1 probes -> Regenerate `paper/generated/` -> **Gate G1 (`verifier-agent`)** -> **Gate G2 (Human GO / REFRAME / KILL report)**.
