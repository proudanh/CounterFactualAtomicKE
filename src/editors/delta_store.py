from __future__ import annotations

import json
from pathlib import Path
from weakref import WeakKeyDictionary

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from src.common.schemas import EditDeltaManifest, sha256_file

# Stores exact pre-edit weight tensors per model instance so revert_deltas
# achieves bit-exact restoration even for bfloat16/float16 parameters.
_APPLIED_ORIGINALS: WeakKeyDictionary[nn.Module, dict[str, torch.Tensor]] = WeakKeyDictionary()


def save_deltas(
    deltas: dict[str, torch.Tensor],
    out_dir: Path | str,
    model_key: str,
    method: str,
    num_facts: int,
    filename: str = "deltas.safetensors",
) -> tuple[Path, EditDeltaManifest]:
    """Save compact weight deltas as safetensors along with EditDeltaManifest JSON."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    delta_path = target_dir / filename

    cpu_deltas = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in deltas.items()
    }
    save_file(cpu_deltas, str(delta_path))

    digest = sha256_file(delta_path)
    size_bytes = delta_path.stat().st_size
    manifest = EditDeltaManifest(
        model_key=model_key,
        method=method,
        num_facts=num_facts,
        target_modules=sorted(cpu_deltas.keys()),
        delta_sha256=digest,
        delta_size_bytes=size_bytes,
    )
    manifest_path = target_dir / "delta_manifest.json"
    manifest_path.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
    return delta_path, manifest


def load_deltas(
    delta_path: Path | str,
    manifest: EditDeltaManifest | None = None,
    verify_sha256: bool = True,
) -> dict[str, torch.Tensor]:
    """Load safetensors deltas and optionally verify SHA-256 against EditDeltaManifest."""
    path = Path(delta_path)
    if not path.exists():
        raise FileNotFoundError(f"Delta file not found: {path}")

    if verify_sha256:
        if manifest is None:
            manifest_path = path.parent / "delta_manifest.json"
            if manifest_path.exists():
                manifest = EditDeltaManifest.from_dict(
                    json.loads(manifest_path.read_text(encoding="utf-8"))
                )
        if manifest is not None:
            actual_sha = sha256_file(path)
            if actual_sha != manifest.delta_sha256:
                raise ValueError(
                    f"SHA-256 mismatch for {path}: expected {manifest.delta_sha256}, got {actual_sha}"
                )

    return load_file(str(path), device="cpu")


def apply_deltas(
    model: nn.Module,
    deltas: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Apply weight deltas in-place and snapshot pre-edit tensors for bit-exact revert."""
    named_params = dict(model.named_parameters())
    missing = [name for name in deltas if name not in named_params]
    if missing:
        raise KeyError(f"Target parameters not found in model: {missing}")

    model_cache = _APPLIED_ORIGINALS.setdefault(model, {})
    originals: dict[str, torch.Tensor] = {}

    with torch.no_grad():
        for name, delta in deltas.items():
            param = named_params[name]
            orig_clone = param.detach().cpu().clone()
            originals[name] = orig_clone
            if name not in model_cache:
                model_cache[name] = orig_clone
            param.data.add_(delta.to(device=param.device, dtype=param.dtype))

    return originals


def revert_deltas(
    model: nn.Module,
    deltas: dict[str, torch.Tensor],
    originals: dict[str, torch.Tensor] | None = None,
) -> None:
    """Revert previously applied deltas, restoring bit-exact originals when available."""
    named_params = dict(model.named_parameters())
    model_cache = _APPLIED_ORIGINALS.get(model, {})

    with torch.no_grad():
        for name, delta in deltas.items():
            if name not in named_params:
                raise KeyError(f"Target parameter not found in model: {name}")
            param = named_params[name]
            if originals is not None and name in originals:
                param.data.copy_(originals[name].to(device=param.device, dtype=param.dtype))
            elif name in model_cache:
                param.data.copy_(model_cache.pop(name).to(device=param.device, dtype=param.dtype))
            else:
                param.data.sub_(delta.to(device=param.device, dtype=param.dtype))
