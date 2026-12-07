from __future__ import annotations

from src.editors.device_utils import build_pinned_device_map


def test_build_pinned_device_map_pins_edit_layers_and_respects_vram_budget() -> None:
    dmap = build_pinned_device_map(
        num_layers=28,
        edit_layers=[4, 5, 6, 7, 8],
        free_vram_gib=6.4,
        safety_margin_gib=1.8,
    )
    for l in [4, 5, 6, 7, 8]:
        assert dmap[f"model.layers.{l}"] == 0

    cuda_layers = [k for k, v in dmap.items() if k.startswith("model.layers.") and v == 0]
    cpu_layers = [k for k, v in dmap.items() if k.startswith("model.layers.") and v == "cpu"]
    # 6.4 - 1.8 = 4.6 GiB budget -> fits 9 layers (9 * 0.48 = 4.32 GiB), remaining 19 on cpu
    assert len(cuda_layers) == 9
    assert len(cpu_layers) == 19
    assert dmap["model.embed_tokens"] == "cpu"
    assert dmap["lm_head"] == "cpu"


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
        free_vram_gib=32.0,
        safety_margin_gib=1.8,
    )
    assert all(v == 0 for v in generous.values())
