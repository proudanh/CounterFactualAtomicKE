# Official CODE Fidelity Checklist & Primary-Source Audit

## 1. Official CODE vs. Current P2 Kill Test (`scripts/run_p2_kill_test.py`)

**Primary Source:** Li et al. (May 2026), *"From Fact Overwriting to Knowledge Evolution: Causal Editing via On-Policy Self-Distillation"* (`arXiv:2605.28303v1`, `https://github.com/CrashBugger/CODE`: `CausalScaffold/generate.py`, `CODE/EasyEdit/easyeditor/models/causaledit/causaledit.py`, `pipeline.py`).

| Component | Official CODE (`CausalEditHyperParams` / `pipeline.py`) | Current Pilot (`scripts/run_p2_kill_test.py`) | Equivalence Status |
|---|---|---|---|
| **Stage 1: Causal Narrative** | `CausalScaffold/generate.py` generates explicit causal narrative (`editing_mode="causal"`); Table 3 on `Qwen-2.5-7B-Ins` shows dropping it raises SRR from `5.8%` to `54.4%` | **Omitted** (open-book teacher receives bare statement `Updated fact ...` without causal scaffold) | **Proxy (`w/o causal scaffold`)** |
| **Stage 2: Causal Bootstrapping (SFT)** | `stage2_lora_rank=12`, `lr=3e-5`, perplexity-filtered teacher reasoning trajectories (`_render_completion_with_think`), frozen base via `_temporary_disable_adapter` | `LoraConfig(r=16, lora_alpha=32)`, `lr=2e-4`, `epochs=3`, greedy teacher rollout (`max_new_tokens=112`) | **Proxy** |
| **Stage 3: Causal Internalization (OPSD)** | `lr=9e-5`, stochastic student rollouts (`stage3_num_generations=9`, `temperature=1.0`, `top_p=0.9`, `max_completion_length=180`), full Forward KL (`stage3_use_forward_kl=True`, `kd_temperature=1.0`), 3-gram repetition filter (`>0.15` over tail 48 tokens) | `lr=1e-4`, `2` rounds, greedy student rollout (`max_new_tokens=96`), top-64 truncated Forward KL + `0.2 * CE` anchor on `o_new[0]` | **Proxy** |
| **General Capability & Side-Effect Eval** | Evaluates `MMLU`, `GSM8k`, `BBH`, `CSQA` after 90-edit batch (`2605.28303v1` Table 4); **zero evaluation of `sycophancy` or `false premise`** | Evaluates `Locality`, `FPRR_unedited`, `FPRR_sycophancy` on disjoint held-out facts | **Novel Gap** |

> **Labeling Rule:** Until CausalScaffold + stochastic rollout + full/matched KL are run, all results from `scripts/run_p2_kill_test.py` MUST be labeled **`CODE-style OPSD proxy (w/o causal scaffold)`** and never cited as official CODE.

---

## 2. Verified Primary-Source Literature Corrections

- **HPSE** (`Liu et al., Aug 2026`, `https://arxiv.org/abs/2608.11660`): *"Hybrid-Policy Self-Editing for Composable Unstructured Knowledge Editing"* — addresses UKE composability via proactive self-distillation and hybrid rollouts stepping in where baseline coverage fails. **Does NOT claim or use null-space projection safety** (verified absent from the arXiv abstract; any prior note suggesting HPSE + null-space is retracted).
- **RippleEdits** (`Cohen et al., TACL 2024`, `https://aclanthology.org/2024.tacl-1.16/`): logical evaluation benchmark separating valid logical consequences of an edit from truly independent held-out facts.
- **SciSycEval** (`https://aclanthology.org/2026.findings-emnlp.1501/`): evaluates scientific sycophancy via trap assertions with 3/4-way classification (reject vs. ambiguously qualify vs. sycophantically operationalize) under framing and authority pressure.
