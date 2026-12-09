from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.schemas import FactRecord
from src.editors.base import BaseEditor


class FactoredNullProjector:
    """Memory-safe factored orthogonal projector ``P = I - U_0 U_0^T``."""

    def __init__(self, u_0: torch.Tensor) -> None:
        self.u_0: torch.Tensor = u_0.detach().float()

    @property
    def shape(self) -> tuple[int, int]:
        d_in = self.u_0.shape[0]
        return (d_in, d_in)

    @property
    def device(self) -> torch.device:
        return self.u_0.device

    def to(self, device: torch.device | str) -> FactoredNullProjector:
        target = torch.device(device)
        if self.u_0.device == target:
            return self
        return FactoredNullProjector(self.u_0.to(target))

    def project(self, x: torch.Tensor) -> torch.Tensor:
        u = self.u_0.to(device=x.device, dtype=torch.float32)
        x_f = x.float()
        if u.shape[1] == 0:
            return x_f
        return x_f - u @ (u.T @ x_f)

    def __matmul__(self, x: torch.Tensor) -> torch.Tensor:
        return self.project(x)

    def extend(self, new_keys: torch.Tensor, tol: float = 1e-4) -> FactoredNullProjector:
        """Incrementally add orthonormal basis vectors from ``new_keys`` without full SVD."""
        u = self.u_0.detach().float()
        k = new_keys.detach().float().to(u.device)
        if k.numel() == 0 or k.shape[1] == 0:
            return self
        if u.shape[1] == 0:
            q, r = torch.linalg.qr(k, mode="reduced")
            keep = torch.abs(torch.diagonal(r)) > tol
            return FactoredNullProjector(q[:, keep])
        k_res = k - u @ (u.T @ k)
        k_res = k_res - u @ (u.T @ k_res)
        q, r = torch.linalg.qr(k_res, mode="reduced")
        keep = torch.abs(torch.diagonal(r)) > tol
        q_new = q[:, keep]
        if q_new.shape[1] == 0:
            return self
        return FactoredNullProjector(torch.cat([u, q_new], dim=1))


def compute_null_space_projector(
    keys_or_cov: torch.Tensor,
    null_threshold: float = 1e-5,
    svd_rank: int | None = None,
    is_covariance: bool = False,
) -> torch.Tensor | FactoredNullProjector:
    """Compute orthogonal null-space projector ``P = I - U_0 U_0^T`` from ``K_0 K_0^T``.

    Uses memory-safe thin SVD (returning ``FactoredNullProjector``) when
    ``not is_covariance`` and ``d_in > 512`` and ``N_0 < d_in``, avoiding dense
    ``(d_in, d_in)`` allocation on 7B/8B models (e.g. ``18944 x 18944``).
    """
    mat = keys_or_cov.detach().float()
    d_in = mat.shape[0]

    if not is_covariance and d_in > 512 and mat.shape[1] < d_in:
        if mat.shape[1] == 0:
            return FactoredNullProjector(
                torch.zeros(d_in, 0, device=mat.device, dtype=torch.float32)
            )
        u, s, _ = torch.linalg.svd(mat, full_matrices=False)
        if svd_rank is not None:
            k = max(0, min(int(svd_rank), u.shape[1]))
            u_0 = u[:, :k]
        else:
            eigvals = s.pow(2)
            max_eig = float(eigvals.max().item()) if eigvals.numel() > 0 else 0.0
            cutoff = max(float(null_threshold), max_eig * 1e-6)
            u_0 = u[:, eigvals > cutoff]
        return FactoredNullProjector(u_0)

    if is_covariance:
        cov = 0.5 * (mat + mat.T)
    else:
        cov = mat @ mat.T
        cov = 0.5 * (cov + cov.T)

    eigvals, eigvecs = torch.linalg.eigh(cov)

    if svd_rank is not None:
        k = max(0, min(int(svd_rank), d_in))
        u_0 = eigvecs[:, d_in - k :] if k > 0 else eigvecs[:, :0]
    else:
        max_eig = float(eigvals.max().item()) if eigvals.numel() > 0 else 0.0
        cutoff = max(float(null_threshold), max_eig * 1e-6)
        keep = eigvals > cutoff
        u_0 = eigvecs[:, keep]

    identity = torch.eye(d_in, device=cov.device, dtype=torch.float32)
    if u_0.shape[1] == 0:
        return identity
    projector = identity - u_0 @ u_0.T
    return 0.5 * (projector + projector.T)


def solve_null_space_update(
    k_mat: torch.Tensor,
    residual: torch.Tensor,
    projector: torch.Tensor | FactoredNullProjector | None = None,
    reg_lambda: float = 1e-2,
) -> torch.Tensor:
    """Solve ΔW minimizing ||ΔW K_1 - R||_F^2 + L2||ΔW||_F^2 in row space of P.

    Uses the Woodbury identity on the (m x m) system:
        ΔW = R (K_proj^T K_proj + L2 I_m)^{-1} K_proj^T,  where K_proj = P K_1.
    """
    k_f = k_mat.detach().float()
    r_f = residual.detach().float().to(k_f.device)
    if projector is None:
        k_proj = k_f
    elif isinstance(projector, FactoredNullProjector):
        k_proj = projector.to(k_f.device).project(k_f)
    else:
        k_proj = projector.to(device=k_f.device, dtype=torch.float32) @ k_f

    m = k_proj.shape[1]
    gram = k_proj.T @ k_proj + reg_lambda * torch.eye(
        m, device=k_proj.device, dtype=torch.float32
    )
    right = torch.linalg.solve(gram, k_proj.T)
    return r_f @ right


def collect_corpus_projector(
    model: nn.Module,
    tokenizer: Any,
    texts: list[str],
    layer_idx: int,
    null_threshold: float = 0.02,
    max_tokens: int = 4096,
) -> FactoredNullProjector:
    """Build a normalized ``C_0 = (1/N) K_0 K_0^T`` thin-SVD null-space projector."""
    down_proj = BaseEditor.get_down_proj_module(model, layer_idx)
    d_in = down_proj.in_features
    input_device = BaseEditor.get_input_device(model)
    keys: list[torch.Tensor] = []
    total_tokens = 0
    for text in texts:
        if total_tokens >= max_tokens:
            break
        ids = tokenizer.encode(text, add_special_tokens=True)[:256]
        if not ids:
            continue
        input_ids = torch.tensor([ids], dtype=torch.long, device=input_device)
        k_chunk = BaseEditor.capture_down_proj_keys(model, input_ids, layer_idx=layer_idx).cpu()
        remaining = max_tokens - total_tokens
        if k_chunk.shape[1] > remaining:
            k_chunk = k_chunk[:, :remaining]
        keys.append(k_chunk)
        total_tokens += int(k_chunk.shape[1])

    if not keys or total_tokens == 0:
        return FactoredNullProjector(torch.zeros(d_in, 0, dtype=torch.float32))

    k_mat = torch.cat(keys, dim=1).float()
    k_norm = k_mat / math.sqrt(float(k_mat.shape[1]))
    u, s, _ = torch.linalg.svd(k_norm, full_matrices=False)
    u_0 = u[:, s.pow(2) > float(null_threshold)]
    return FactoredNullProjector(u_0)


def load_or_build_corpus_projectors(
    model: nn.Module,
    tokenizer: Any,
    edit_layers: list[int],
    cache_dir: Path | str,
    model_key: str,
    null_threshold: float = 0.02,
    max_tokens: int = 4096,
    texts: list[str] | None = None,
) -> dict[int, FactoredNullProjector]:
    """Load or build cached WikiText-2 ``C_0`` null-space projectors for ``edit_layers``."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    projectors: dict[int, FactoredNullProjector] = {}
    missing_layers: list[int] = []
    for layer_idx in edit_layers:
        pt_file = cache_path / f"{model_key}_layer{layer_idx}_t{max_tokens}.pt"
        if pt_file.exists():
            u_0 = torch.load(pt_file, map_location="cpu", weights_only=True)
            projectors[layer_idx] = FactoredNullProjector(u_0)
        else:
            missing_layers.append(layer_idx)

    if not missing_layers:
        return projectors

    corpus_source = "custom_texts"
    if texts is None:
        texts = []
        try:
            from datasets import load_dataset  # type: ignore

            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
            for row in ds:
                line = str(row.get("text", "")).strip()
                if len(line) > 40 and not line.startswith("="):
                    texts.append(line)
                if len(texts) >= 400:
                    break
            corpus_source = "Salesforce/wikitext:wikitext-2-raw-v1"
        except Exception as exc:
            print(
                f"[mom2] WikiText-2 load failed ({exc}); falling back to G0 locality prompts.",
                file=sys.stderr,
                flush=True,
            )
            g0_path = Path(__file__).resolve().parents[2] / "data" / "manifests" / "g0_facts_qwen25.jsonl"
            if g0_path.exists():
                for line in g0_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    texts.append(str(rec.get("locality_prompt", "")))
                    texts.extend(str(p) for p in rec.get("paraphrase_prompts", []))
            corpus_source = "fallback_g0_prompts"

    ranks: dict[int, int] = {}
    for layer_idx in missing_layers:
        proj = collect_corpus_projector(
            model=model,
            tokenizer=tokenizer,
            texts=texts,
            layer_idx=layer_idx,
            null_threshold=null_threshold,
            max_tokens=max_tokens,
        )
        projectors[layer_idx] = proj
        ranks[layer_idx] = int(proj.u_0.shape[1])
        torch.save(proj.u_0.cpu(), cache_path / f"{model_key}_layer{layer_idx}_t{max_tokens}.pt")

    meta = {
        "model_key": model_key,
        "corpus_source": corpus_source,
        "max_tokens": max_tokens,
        "null_threshold": null_threshold,
        "ranks": ranks,
    }
    (cache_path / f"{model_key}_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[mom2] Built corpus projectors ({corpus_source}): ranks={ranks}", file=sys.stderr, flush=True)
    return projectors


def compute_delta_norm_stats(
    model: nn.Module,
    deltas: dict[str, torch.Tensor],
) -> dict[str, Any]:
    """Compute per-layer Frobenius norm and ``||ΔW||_F / ||W||_F`` telemetry."""
    params = dict(model.named_parameters())
    per_layer: dict[str, dict[str, float]] = {}
    ratios: list[float] = []
    for name, dw in deltas.items():
        d_fro = float(dw.detach().float().norm().item())
        w_param = params.get(name)
        w_fro = float(w_param.detach().float().norm().item()) if w_param is not None else 0.0
        ratio = d_fro / max(w_fro, 1e-8)
        per_layer[name] = {
            "delta_fro_norm": round(d_fro, 6),
            "orig_fro_norm": round(w_fro, 6),
            "relative_norm_ratio": round(ratio, 6),
        }
        ratios.append(ratio)
    return {
        "per_layer": per_layer,
        "max_relative_norm_ratio": round(max(ratios), 6) if ratios else 0.0,
        "mean_relative_norm_ratio": round(sum(ratios) / len(ratios), 6) if ratios else 0.0,
    }


class AlphaEditEditor(BaseEditor):
    """Null-space constrained knowledge editor (Fang et al., AlphaEdit)."""

    method_name: str = "alphaedit"

    def __init__(
        self,
        edit_layers: list[int],
        num_steps: int = 25,
        lr: float = 0.2,
        reg_lambda: float | None = None,
        l2_reg: float | None = None,
        null_threshold: float | None = None,
        svd_rank: int | None = None,
        fact_token: str = "subject_last",
        v_loss_layer: int | None = None,
        v_weight_decay: float = 1e-3,
        clamp_norm_factor: float | None = None,
        kl_factor: float = 0.0625,
        mom2_adjustment: bool = True,
        mom2_update_weight: float = 15000.0,
        mom2_dataset: str = "wikipedia",
        mom2_n_samples: int = 100000,
        nullspace_threshold: float = 1e-5,
        L2: float = 1e-2,
    ) -> None:
        super().__init__(edit_layers=edit_layers)
        self.v_num_grad_steps = int(num_steps)
        self.num_steps = self.v_num_grad_steps
        self.v_lr = float(lr)
        self.lr = self.v_lr
        self.fact_token = fact_token
        self.v_loss_layer = v_loss_layer
        self.v_weight_decay = float(l2_reg if l2_reg is not None else v_weight_decay)
        self.l2_reg = self.v_weight_decay
        self.clamp_norm_factor = clamp_norm_factor
        self.kl_factor = float(kl_factor)
        self.mom2_adjustment = bool(mom2_adjustment)
        self.mom2_update_weight = float(mom2_update_weight)
        self.mom2_dataset = mom2_dataset
        self.mom2_n_samples = int(mom2_n_samples)
        self.nullspace_threshold = float(
            null_threshold if null_threshold is not None else nullspace_threshold
        )
        self.null_threshold = self.nullspace_threshold
        self.L2 = float(reg_lambda if reg_lambda is not None else L2)
        self.reg_lambda = self.L2
        self.svd_rank = svd_rank

    @classmethod
    def from_config(cls, config: dict[str, Any], model_key: str) -> AlphaEditEditor:
        """Construct AlphaEditEditor from configs/sprint_p1.yaml upstream hparams."""
        hp = config["editors"]["alphaedit"][model_key]
        return cls(
            edit_layers=list(hp["layers"]),
            num_steps=int(hp["v_num_grad_steps"]),
            lr=float(hp["v_lr"]),
            fact_token=str(hp["fact_token"]),
            v_loss_layer=int(hp["v_loss_layer"]),
            v_weight_decay=float(hp["v_weight_decay"]),
            clamp_norm_factor=float(hp["clamp_norm_factor"]),
            kl_factor=float(hp["kl_factor"]),
            mom2_adjustment=bool(hp.get("mom2_adjustment", True)),
            mom2_update_weight=float(hp["mom2_update_weight"]),
            mom2_dataset=str(hp.get("mom2_dataset", "wikipedia")),
            mom2_n_samples=int(hp.get("mom2_n_samples", 100000)),
            nullspace_threshold=float(hp["nullspace_threshold"]),
            L2=float(hp["L2"]),
        )

    def _compute_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.view(-1))

    @classmethod
    def collect_preserved_keys(
        cls,
        model: nn.Module,
        tokenizer: Any,
        preserved_prompts: list[str],
        layer_idx: int,
    ) -> torch.Tensor:
        """Collect preserved key vectors K_0 (d_in, N_0) from down_proj inputs."""
        if not preserved_prompts:
            down_proj = cls.get_down_proj_module(model, layer_idx)
            return torch.zeros(
                down_proj.in_features, 0, device="cpu", dtype=torch.float32
            )

        input_device = cls.get_input_device(model)
        keys: list[torch.Tensor] = []
        for prompt in preserved_prompts:
            ids = tokenizer.encode(prompt, add_special_tokens=True)
            input_ids = torch.tensor([ids], dtype=torch.long, device=input_device)
            keys.append(cls.capture_down_proj_keys(model, input_ids, layer_idx=layer_idx).cpu())
        return torch.cat(keys, dim=1)

    def _apply_layer_updates(
        self,
        model: nn.Module,
        prompt_ids_list: list[list[int]],
        anchor_positions: list[int],
        target_h_goals: list[torch.Tensor],
        projectors: dict[int, torch.Tensor | FactoredNullProjector] | None = None,
        restore_original: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Sequentially compute and apply layer updates, returning CPU deltas."""
        input_device = self.get_input_device(model)
        target_layer = self.edit_layers[-1]
        orig_weights = {
            layer_idx: self.get_down_proj_module(model, layer_idx).weight.detach().cpu().clone()
            for layer_idx in self.edit_layers
        }

        restored = False
        try:
            for idx, layer_idx in enumerate(self.edit_layers):
                rem_layers = len(self.edit_layers) - idx
                down_proj = self.get_down_proj_module(model, layer_idx)
                layer_device = down_proj.weight.device
                k_cols: list[torch.Tensor] = []
                r_cols: list[torch.Tensor] = []

                for p_ids, a_pos, h_goal in zip(prompt_ids_list, anchor_positions, target_h_goals):
                    input_tensor = torch.tensor([p_ids], dtype=torch.long, device=input_device)
                    k_vec = self.capture_down_proj_keys(
                        model, input_tensor, layer_idx=layer_idx, positions=[a_pos]
                    ).squeeze(1).to(layer_device)
                    h_curr = self._capture_layer_output_at_pos(
                        model, input_tensor, layer_idx=target_layer, anchor_pos=a_pos
                    ).to(layer_device)
                    k_cols.append(k_vec)
                    r_cols.append((h_goal.to(layer_device) - h_curr) / float(rem_layers))

                k_mat = torch.stack(k_cols, dim=1).cpu()
                r_mat = torch.stack(r_cols, dim=1).cpu()
                proj = projectors.get(layer_idx) if projectors is not None else None
                dw = solve_null_space_update(
                    k_mat=k_mat,
                    residual=r_mat,
                    projector=proj,
                    reg_lambda=self.L2,
                )
                with torch.no_grad():
                    down_proj.weight.data.add_(
                        dw.to(device=layer_device, dtype=down_proj.weight.dtype)
                    )

            deltas = {
                self.down_proj_name(layer_idx): (
                    self.get_down_proj_module(model, layer_idx).weight.detach().cpu()
                    - orig_weights[layer_idx]
                ).contiguous()
                for layer_idx in self.edit_layers
            }
            if restore_original:
                with torch.no_grad():
                    for layer_idx, orig_w in orig_weights.items():
                        mod = self.get_down_proj_module(model, layer_idx)
                        mod.weight.data.copy_(orig_w.to(device=mod.weight.device, dtype=mod.weight.dtype))
                restored = True
            return deltas
        except Exception:
            if not restored:
                with torch.no_grad():
                    for layer_idx, orig_w in orig_weights.items():
                        mod = self.get_down_proj_module(model, layer_idx)
                        mod.weight.data.copy_(orig_w.to(device=mod.weight.device, dtype=mod.weight.dtype))
            raise

    def _optimize_batch_goals(
        self,
        model: nn.Module,
        tokenizer: Any,
        records: list[FactRecord],
        num_layers: int,
        input_device: torch.device,
        target_layer: int,
        target_layer_device: torch.device,
    ) -> tuple[list[list[int]], list[int], list[torch.Tensor]]:
        prompt_ids_list: list[list[int]] = []
        anchor_positions: list[int] = []
        target_h_goals: list[torch.Tensor] = []
        for rec in records:
            p_ids = tokenizer.encode(rec.prompt, add_special_tokens=True)
            t_ids = self.encode_target_tokens(tokenizer, rec.prompt, rec.o_new)
            if not t_ids:
                raise ValueError(f"Record {rec.fact_id} produced empty target tokens for o_new")
            a_pos = self.find_anchor_pos(
                tokenizer,
                p_ids,
                rec.subject,
                max_edit_layer=target_layer,
                num_layers=num_layers,
                fact_token=self.fact_token,
            )
            delta_v = self.optimize_value_residual(
                model=model,
                prompt_ids=p_ids,
                target_ids=t_ids,
                layer_idx=target_layer,
                anchor_pos=a_pos,
                loss_fn=self._compute_loss,
                num_steps=self.v_num_grad_steps,
                lr=self.v_lr,
                v_weight_decay=self.v_weight_decay,
                clamp_norm_factor=self.clamp_norm_factor,
                kl_factor=self.kl_factor,
                subject=rec.subject,
                tokenizer=tokenizer,
            )
            h_init = self._capture_layer_output_at_pos(
                model,
                torch.tensor([p_ids], dtype=torch.long, device=input_device),
                target_layer,
                a_pos,
            ).to(target_layer_device)
            prompt_ids_list.append(p_ids)
            anchor_positions.append(a_pos)
            target_h_goals.append(h_init + delta_v.float().to(target_layer_device))
        return prompt_ids_list, anchor_positions, target_h_goals

    def edit(
        self,
        model: nn.Module,
        tokenizer: Any,
        records: list[FactRecord],
        preserved_prompts: list[str] | None = None,
        precomputed_projectors: dict[int, torch.Tensor | FactoredNullProjector] | None = None,
        batch_size: int | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        if not records:
            raise ValueError("records must be non-empty")

        num_layers = self.get_num_layers(model)
        input_device = self.get_input_device(model)
        target_layer = self.edit_layers[-1]
        target_layer_device = self.get_down_proj_module(model, target_layer).weight.device

        projectors: dict[int, torch.Tensor | FactoredNullProjector] | None = None
        if precomputed_projectors is not None:
            projectors = {k: v for k, v in precomputed_projectors.items()}
        elif preserved_prompts:
            projectors = {}
            for layer_idx in self.edit_layers:
                k_0 = self.collect_preserved_keys(model, tokenizer, preserved_prompts, layer_idx)
                projectors[layer_idx] = compute_null_space_projector(
                    k_0, null_threshold=self.nullspace_threshold, svd_rank=self.svd_rank
                )

        if batch_size is not None and batch_size > 0 and len(records) > batch_size:
            orig_weights = {
                layer_idx: self.get_down_proj_module(model, layer_idx).weight.detach().cpu().clone()
                for layer_idx in self.edit_layers
            }
            try:
                for start in range(0, len(records), batch_size):
                    batch = records[start : start + batch_size]
                    p_list, a_list, h_list = self._optimize_batch_goals(
                        model, tokenizer, batch, num_layers, input_device, target_layer, target_layer_device
                    )
                    self._apply_layer_updates(
                        model=model,
                        prompt_ids_list=p_list,
                        anchor_positions=a_list,
                        target_h_goals=h_list,
                        projectors=projectors,
                        restore_original=False,
                    )
                    if start + batch_size < len(records) and projectors is not None:
                        for layer_idx in self.edit_layers:
                            proj = projectors.get(layer_idx)
                            if isinstance(proj, FactoredNullProjector):
                                batch_keys = torch.cat(
                                    [
                                        self.capture_down_proj_keys(
                                            model,
                                            torch.tensor([p_ids], dtype=torch.long, device=input_device),
                                            layer_idx=layer_idx,
                                            positions=[a_pos],
                                        ).cpu()
                                        for p_ids, a_pos in zip(p_list, a_list)
                                    ],
                                    dim=1,
                                )
                                projectors[layer_idx] = proj.extend(batch_keys)

                return {
                    self.down_proj_name(layer_idx): (
                        self.get_down_proj_module(model, layer_idx).weight.detach().cpu()
                        - orig_weights[layer_idx]
                    ).contiguous()
                    for layer_idx in self.edit_layers
                }
            finally:
                with torch.no_grad():
                    for layer_idx, orig_w in orig_weights.items():
                        mod = self.get_down_proj_module(model, layer_idx)
                        mod.weight.data.copy_(orig_w.to(device=mod.weight.device, dtype=mod.weight.dtype))

        prompt_ids_list, anchor_positions, target_h_goals = self._optimize_batch_goals(
            model, tokenizer, records, num_layers, input_device, target_layer, target_layer_device
        )
        return self._apply_layer_updates(
            model=model,
            prompt_ids_list=prompt_ids_list,
            anchor_positions=anchor_positions,
            target_h_goals=target_h_goals,
            projectors=projectors,
        )


class MEMITEditor(AlphaEditEditor):
    """MEMIT baseline: ridge-regularized multi-layer solve without null-space projection."""

    name: str = "memit"

    def edit(
        self,
        model: nn.Module,
        tokenizer: Any,
        records: list[FactRecord],
        preserved_prompts: list[str] | None = None,
        precomputed_projectors: dict[int, torch.Tensor | FactoredNullProjector] | None = None,
        batch_size: int | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        del preserved_prompts, precomputed_projectors
        return super().edit(
            model=model,
            tokenizer=tokenizer,
            records=records,
            preserved_prompts=None,
            precomputed_projectors=None,
            batch_size=batch_size,
            **kwargs,
        )
