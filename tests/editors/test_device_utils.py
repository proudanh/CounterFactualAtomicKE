from __future__ import annotations

from src.editors.device_utils import build_pinned_device_map


def test_build_pinned_device_map_pins_edit_layers_and_respects_vram_budget() -> None:
    dmap_default = build_pinned_device_map(
        num_layers=28,
        edit_layers=[4, 5, 6, 7, 8],
        free_vram_gib=6.4,
    )
    for l in [4, 5, 6, 7, 8]:
        assert dmap_default[f"model.layers.{l}"] == 0
    cuda_layers_default = [
        k for k, v in dmap_default.items() if k.startswith("model.layers.") and v == 0
    ]
    # 6.4 - 3.6 = 2.8 GiB budget -> only the 5 edit_layers (2.40 GiB) stay on cuda:0
    assert len(cuda_layers_default) == 5
    assert dmap_default["model.embed_tokens"] == "cpu"
    assert dmap_default["lm_head"] == "cpu"

    dmap = build_pinned_device_map(
        num_layers=28,
        edit_layers=[4, 5, 6, 7, 8],
        free_vram_gib=6.4,
        safety_margin_gib=1.8,
    )
    cuda_layers = [k for k, v in dmap.items() if k.startswith("model.layers.") and v == 0]
    cpu_layers = [k for k, v in dmap.items() if k.startswith("model.layers.") and v == "cpu"]
    # 6.4 - 1.8 = 4.6 GiB budget -> fits 9 layers (9 * 0.48 = 4.32 GiB), remaining 19 on cpu
    assert len(cuda_layers) == 9
    assert len(cpu_layers) == 19


def test_build_pinned_device_map_tight_and_large_budgets() -> None:
    tight = build_pinned_device_map(
        num_layers=28,
        edit_layers=[4, 5, 6, 7, 8],
        free_vram_gib=2.0,
        safety_margin_gib=1.8,
    )
    for l in [4, 5, 6, 7, 8]:
        assert tight[f"model.layers.{l}"] == 0
    assert tight["model.layers.0"] == "cpu"

    generous = build_pinned_device_map(
        num_layers=28,
        edit_layers=[4, 5, 6, 7, 8],
        free_vram_gib=15.0,
        safety_margin_gib=3.6,
    )
    assert all(v == 0 for v in generous.values())

    fourteen_gib = build_pinned_device_map(
        num_layers=28,
        edit_layers=[4, 5, 6, 7, 8],
        free_vram_gib=14.2,
        safety_margin_gib=3.6,
    )
    for l in range(28):
        assert fourteen_gib[f"model.layers.{l}"] == 0
    assert fourteen_gib["model.norm"] == 0
    assert fourteen_gib["lm_head"] == 0
    assert fourteen_gib["model.embed_tokens"] == "cpu"

    llama3_16g = build_pinned_device_map(
        num_layers=32,
        edit_layers=[4, 5, 6, 7, 8],
        free_vram_gib=15.5,
    )
    assert llama3_16g["model.layers.14"] == "cpu"
    assert llama3_16g["model.layers.15"] == "cpu"
    assert llama3_16g["model.embed_tokens"] == 0
    assert llama3_16g["lm_head"] == 0
    assert all(llama3_16g[f"model.layers.{l}"] == 0 for l in [4, 5, 6, 7, 8, 25, 26, 27, 28])
