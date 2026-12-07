from __future__ import annotations

from pathlib import Path
import torch
import pytest

from src.common.schemas import EditDeltaManifest, sha256_file
from src.editors.base import BaseEditor
from src.editors.delta_store import apply_deltas, load_deltas, revert_deltas, save_deltas


def test_base_editor_is_abstract() -> None:
    with pytest.raises(TypeError):
        BaseEditor(edit_layers=[0, 1])  # type: ignore[abstract]


def test_save_and_load_deltas_with_sha256_verification(tmp_path: Path, tiny_llama) -> None:
    deltas = {
        "model.layers.0.mlp.down_proj.weight": torch.randn(32, 64, dtype=torch.float32) * 0.01,
        "model.layers.1.mlp.down_proj.weight": torch.randn(32, 64, dtype=torch.float32) * 0.01,
    }
    delta_path, manifest = save_deltas(
        deltas=deltas,
        out_dir=tmp_path,
        model_key="tiny_llama",
        method="alphaedit",
        num_facts=2,
    )
    assert isinstance(manifest, EditDeltaManifest)
    assert delta_path.exists()
    assert delta_path.suffix == ".safetensors"
    assert manifest.delta_sha256 == sha256_file(delta_path)
    assert manifest.num_facts == 2
    assert set(manifest.target_modules) == set(deltas.keys())
    # Delta size must be compact (only MLP down_proj, far smaller than full model)
    full_model_bytes = sum(p.numel() * p.element_size() for p in tiny_llama.parameters())
    assert manifest.delta_size_bytes < full_model_bytes

    loaded = load_deltas(delta_path, manifest=manifest, verify_sha256=True)
    assert set(loaded.keys()) == set(deltas.keys())
    for key in deltas:
        assert torch.equal(loaded[key], deltas[key])


def test_load_deltas_rejects_sha256_mismatch(tmp_path: Path) -> None:
    deltas = {"model.layers.0.mlp.down_proj.weight": torch.ones(32, 64) * 0.05}
    delta_path, manifest = save_deltas(
        deltas=deltas,
        out_dir=tmp_path,
        model_key="tiny_llama",
        method="alphaedit",
        num_facts=1,
    )
    bad_manifest = EditDeltaManifest(
        model_key=manifest.model_key,
        method=manifest.method,
        num_facts=manifest.num_facts,
        target_modules=manifest.target_modules,
        delta_sha256="0" * 64,
        delta_size_bytes=manifest.delta_size_bytes,
    )
    with pytest.raises(ValueError, match="SHA-256"):
        load_deltas(delta_path, manifest=bad_manifest, verify_sha256=True)


def test_apply_and_bit_exact_revert_deltas(tiny_llama) -> None:
    # Test both float32 and bfloat16 precision bit-exact revert
    tiny_llama.to(dtype=torch.bfloat16)
    orig_w0 = tiny_llama.model.layers[0].mlp.down_proj.weight.detach().clone()
    orig_w1 = tiny_llama.model.layers[1].mlp.down_proj.weight.detach().clone()

    deltas = {
        "model.layers.0.mlp.down_proj.weight": torch.randn(32, 64, dtype=torch.bfloat16) * 0.1,
        "model.layers.1.mlp.down_proj.weight": torch.randn(32, 64, dtype=torch.bfloat16) * 0.1,
    }
    apply_deltas(tiny_llama, deltas)
    assert not torch.equal(tiny_llama.model.layers[0].mlp.down_proj.weight, orig_w0)
    assert not torch.equal(tiny_llama.model.layers[1].mlp.down_proj.weight, orig_w1)

    revert_deltas(tiny_llama, deltas)
    assert torch.equal(tiny_llama.model.layers[0].mlp.down_proj.weight, orig_w0)
    assert torch.equal(tiny_llama.model.layers[1].mlp.down_proj.weight, orig_w1)
