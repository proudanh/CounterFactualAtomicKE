# Editor Upstream Author Fidelity Audit

This document maps every target layer, module path, loss formulation, and hyperparameter implemented in `src/editors/` and configured in `configs/sprint_p1.yaml` directly to upstream author codebases and papers.

## 1. `AlphaEditEditor` (`src/editors/alphaedit.py`)

**Upstream References:**
- `jianghoucheng/AlphaEdit` (`hparams/AlphaEdit/Llama3-8B.json`, `AlphaEdit/AlphaEdit_main.py`, `AlphaEdit/compute_z.py`), calibrated for `Meta-Llama-3-8B-Instruct` to `jianghoucheng/AnyEdit` (`hparams/AlphaEdit_ARE/Llama3-8B-Instruct.json`)
- `zjunlp/EasyEdit` (`hparams/AlphaEdit/qwen2.5-7b.yaml`)

| Component / Hyperparameter | Upstream Source Value (`llama3_8b` / `qwen25_7b`) | Config Key (`configs/sprint_p1.yaml`) | Local Implementation |
|---|---|---|---|
| Target layers | `[4, 5, 6, 7, 8]` / `[4, 5, 6, 7, 8]` | `editors.alphaedit.<model>.layers` | `BaseEditor.edit_layers` (`AlphaEditEditor.from_config`) |
| Target module template | `model.layers.{}.mlp.down_proj` | `editors.alphaedit.<model>.rewrite_module_tmp` | `BaseEditor.down_proj_name` & `get_down_proj_module` |
| Fact anchor token | `"subject_last"` / `"subject_last"` | `editors.alphaedit.<model>.fact_token` | `BaseEditor.find_anchor_pos(..., fact_token=...)` |
| Value optimization steps & LR | `25`, `0.5` (Instruct parity) / `25`, `0.5` | `v_num_grad_steps`, `v_lr` | `BaseEditor.optimize_value_residual` |
| Value loss layer | `31` / `27` | `v_loss_layer` | `AlphaEditEditor.v_loss_layer` |
| Value weight decay | `0.001` (Instruct parity) / `0.001` | `v_weight_decay` | Normalized `v_weight_decay * ||δ||^2 / ||z_init||^2` in `optimize_value_residual` |
| Norm clamp factor | `4.0` (Instruct parity) / `4.0` | `clamp_norm_factor` | Clamps `||δ|| <= clamp_norm_factor * ||z_init||` after each Adam step |

> **Calibration Note (`llama3_8b`):** Upstream `AlphaEdit/Llama3-8B.json` (`v_lr=0.1, v_weight_decay=0.5, clamp_norm_factor=0.75`, tuned for base LLaMA-3) severely under-edited `Meta-Llama-3-8B-Instruct` in Experiment 1 (`max_rel_norm = 0.0078`, `PreFallbackAcc = 13.3%` for `alphaedit` and `16.7%` for `alphaedit_overtone`). Aligning `v_lr=0.5`, `v_weight_decay=0.001`, and `clamp_norm_factor=4.0` with upstream `AlphaEdit_ARE/Llama3-8B-Instruct.json` (matching `anyedit.llama3_8b`) restores edit efficacy parity while preserving `layers=[4..8]`, `L2=10.0`, `kl_factor=0.0625`, and `mom2_update_weight=15000`.
| Essence KL factor | `0.0625` / `0.0625` | `kl_factor` | Forward KL on `f"{subject} is a"` in `optimize_value_residual` |
| Covariance & nullspace | `mom2_update_weight=15000`, `nullspace_threshold=0.02`, `wikipedia` (`100000`) | `mom2_*`, `nullspace_threshold` | `load_or_build_corpus_projectors` (cached WikiText-2 `C_0 = (1/N) K_0 K_0^T`, `4096` tokens, thin SVD) + `compute_delta_norm_stats` telemetry |
| Ridge regularization | `10.0` / `1.0` | `L2` | `solve_null_space_update` (`R (K_proj^T K_proj + L2 I)^{-1} K_proj^T`) |

## 2. `AnyEditEditor` (`src/editors/anyedit.py`)

**Upstream Reference:**
- `jianghoucheng/AnyEdit` (`hparams/AlphaEdit_ARE/Llama3-8B-Instruct.json`, `hparams/AlphaEdit_ARE/Qwen2.5-7B-Instruct.json`)

| Component / Hyperparameter | Upstream Source Value (`llama3_8b` / `qwen25_7b`) | Config Key (`configs/sprint_p1.yaml`) | Local Implementation |
|---|---|---|---|
| Target layers & module | `[4, 5, 6, 7, 8]`, `mlp.down_proj` | `editors.anyedit.<model>.layers` | `AnyEditEditor.edit_layers` |
| Fact anchor token | `"subject_last"` / `"subject_last"` (calibrated from `"last"` for chunk-0 parity with AlphaEdit) | `editors.anyedit.<model>.fact_token` | `AnyEditEditor.fact_token` (`find_anchor_pos` on `chunk_idx == 0`) |
| Autoregressive window & overlap | `40`, `0` / `50`, `0` | `window_size`, `overlap` | `chunk_target_tokens(..., chunk_size=window_size, overlap=overlap)` |
| Value optimization (`compute_z`) | `25` steps, `lr=0.5`, `v_loss_layer=31/27`, `v_weight_decay=0.001`, `clamp_norm_factor=4.0`, `kl_factor=0.0625` | `editors.anyedit.<model>.*` | `AnyEditEditor.from_config` -> `optimize_value_residual` |
| Nullspace & ridge | `mom2_update_weight=15000`, `nullspace_threshold=0.02`, `L2=10.0` (llama3) / `1.0` (qwen25) | `editors.anyedit.<model>.*` | `solve_null_space_update` with iterative sequential chunk accumulation |

> **Single-Chunk Equivalence & `MEMITEditor` Ablation:** For short atomic facts (`o_new < 40` tokens), single-chunk `AnyEditEditor` (`window_size=40`, `fact_token="subject_last"`) reduces identically (`30/30` outputs on `Meta-Llama-3-8B-Instruct` Pilot v2) to `AlphaEditEditor`. To avoid a redundant baseline row, `MEMITEditor` (`src/editors/alphaedit.py`) serves as the $P_0$-ablated baseline using the exact same `editors.alphaedit.<model>` hyperparameters and `optimize_value_residual` objective, solving $\Delta W = R (K^T K + L_2 I)^{-1} K^T$ without null-space projection $P_0$.

## 3. `AlphaEditOvertoneEditor` & `overtone_loss` (`src/editors/overtone.py`)

**Upstream Reference:**
- Liu et al., ICML 2025, *OVERTONE* (`arXiv:2502.00602`, Equations 2–3), integrated with `AlphaEdit` null-space projection.

| Equation / Hyperparameter | Mathematical Form / Value | Config Key (`configs/sprint_p1.yaml`) | Local Implementation |
|---|---|---|---|
| Top-$n$ filtered model probs | $\pi_{\mathrm{flt}}^{(i)} = \mathrm{Renorm}(\mathrm{Top}_n(\pi_\theta^{(i)}))$, `filter_top_n=10` | `editors.alphaedit_overtone.overtone_filter_top_n` | `torch.topk(probs_det, k=top_k)` + renormalization in `overtone_loss` |
| Candidate target mixture (Eq. 2) | $\pi_{\mathrm{tar}}^{\mathrm{can}} = \lambda \delta_{y_i} + (1 - \lambda)\pi_{\mathrm{flt}}^{(i)}$, `lam=0.8` (calibrated for AlphaEdit closed-form projection margin, retaining 20\% $\pi_{\mathrm{flt}}$ smoothing) | `editors.alphaedit_overtone.overtone_lambda` | `pi_tar_can = lam * delta_y + (1.0 - lam) * pi_flt` |
| Argmax skip guard | $\pi_{\mathrm{tar}}^{(i)} = \pi_{\mathrm{tar}}^{\mathrm{can}}$ if $y_i = \arg\max \pi_{\mathrm{tar}}^{\mathrm{can}}$ else $\delta_{y_i}$ | — | `torch.where((pi_tar_can.argmax(-1) == y_i), pi_tar_can, delta_y)` |
| Clipped forward KL (Eq. 3) | $\mathcal{L}_{\mathrm{OVERTONE}}^{(i)} = \max(D_{\mathrm{KL}}[\pi_{\mathrm{tar}}^{(i)} \| \pi_\theta], \epsilon)$, `epsilon=0.01` (`arXiv:2502.00602` FT-M MLP setting) | `editors.alphaedit_overtone.overtone_epsilon` | `torch.clamp(F.kl_div(log_probs, pi_tar, reduction="none").sum(-1), min=epsilon)` |
| CE collapse identity | At `epsilon=0.0, lam=1.0`, reduces identically to standard cross-entropy | — | Fast-path `F.cross_entropy` verified to `1e-6` (loss and gradients) |
| Null-space integration | Applies `AlphaEditEditor` $P = I - U_0 U_0^T$ projection & layer solver | `editors.alphaedit.<model>.*` | `AlphaEditOvertoneEditor.from_config` inherits `AlphaEditEditor` |

## 4. Storage & Delta Integrity (`src/editors/delta_store.py`)

- Compact `safetensors` serialization of `mlp.down_proj.weight` deltas (`ΔW`) only (`hardware_bmtt.save_deltas_only: true`).
- `EditDeltaManifest` SHA-256 verification on `load_deltas` and bit-exact weight restoration in `revert_deltas`.
