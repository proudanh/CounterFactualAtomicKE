"""Unit tests for scripts/run_h2_depth_circuit.py."""

from __future__ import annotations

import torch

from scripts.run_h2_depth_circuit import (
    compute_loo_probe_and_directions,
    select_best_contiguous_window,
)


def test_compute_loo_probe_and_select_window() -> None:
    torch.manual_seed(0)
    layers = [9, 10, 11, 12, 13]
    h_by_fact: dict[str, dict[int, torch.Tensor]] = {}
    labels: dict[str, int] = {}
    for i in range(6):
        fid = f"f{i}"
        y = 1 if i < 3 else 0
        labels[fid] = y
        h_by_fact[fid] = {}
        for lyr in layers:
            v = torch.randn(8) * 0.05
            if lyr in (10, 11, 12, 13):
                v[0] += 2.0 if y == 1 else -2.0
            h_by_fact[fid][lyr] = v

    v_loo, auroc = compute_loo_probe_and_directions(h_by_fact, labels, layers)
    assert auroc[10] == 1.0
    assert auroc[13] == 1.0
    # Strict LOO: directions for two same-class facts differ slightly due to noise
    assert not torch.allclose(v_loo["f0"][10], v_loo["f1"][10])

    best = select_best_contiguous_window(auroc, window=4, lo_layer=9, hi_layer=13)
    assert best == [10, 11, 12, 13]
