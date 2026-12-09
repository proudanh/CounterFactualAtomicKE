from __future__ import annotations

import torch


def build_pinned_device_map(
    num_layers: int,
    edit_layers: list[int],
    free_vram_gib: float | None = None,
    safety_margin_gib: float = 3.6,
) -> dict[str, int | str]:
    """Build a mixed ``cuda:0`` + ``cpu`` device_map pinning edit_layers to CUDA.

    Pins ``model.layers.{l}`` for all ``l in edit_layers`` strictly to ``0``
    (``cuda:0``), greedily packs additional transformer layers within
    ``free_vram_gib - safety_margin_gib`` (~0.48 GiB/layer for 7B bf16, ~1.1 GiB
    for ``embed_tokens``/``lm_head``/``norm``), and offloads remaining modules to
    ``"cpu"``.
    """
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")

    if free_vram_gib is None:
        if torch.cuda.is_available():
            free_bytes, _ = torch.cuda.mem_get_info(0)
            free_vram_gib = free_bytes / (1024 ** 3)
        else:
            free_vram_gib = 0.0

    if free_vram_gib >= 14.8:
        device_map = {f"model.layers.{layer_idx}": 0 for layer_idx in range(num_layers)}
        if num_layers >= 32 and free_vram_gib < 16.5:
            edit_set = {int(l) for l in edit_layers}
            for mid in range(12, 17):
                if mid not in edit_set:
                    device_map[f"model.layers.{mid}"] = "cpu"
        device_map["model.embed_tokens"] = 0
        device_map["model.norm"] = 0
        device_map["lm_head"] = 0
        return device_map

    if free_vram_gib >= 13.8:
        device_map = {f"model.layers.{layer_idx}": 0 for layer_idx in range(num_layers)}
        device_map["model.embed_tokens"] = "cpu"
        device_map["model.norm"] = 0
        device_map["lm_head"] = 0
        return device_map

    per_layer_gib = 0.48
    embed_lm_head_gib = 1.1
    budget_gib = max(0.0, float(free_vram_gib) - float(safety_margin_gib))

    edit_set = {int(l) for l in edit_layers if 0 <= int(l) < num_layers}
    device_map: dict[str, int | str] = {}

    used_gib = 0.0
    for layer_idx in sorted(edit_set):
        device_map[f"model.layers.{layer_idx}"] = 0
        used_gib += per_layer_gib

    for layer_idx in range(num_layers):
        if layer_idx in edit_set:
            continue
        if used_gib + per_layer_gib <= budget_gib + 1e-9:
            device_map[f"model.layers.{layer_idx}"] = 0
            used_gib += per_layer_gib
        else:
            device_map[f"model.layers.{layer_idx}"] = "cpu"

    head_target: int | str = (
        0 if (used_gib + embed_lm_head_gib <= budget_gib + 1e-9) else "cpu"
    )
    device_map["model.embed_tokens"] = head_target
    device_map["model.norm"] = head_target
    device_map["lm_head"] = head_target
    return device_map
