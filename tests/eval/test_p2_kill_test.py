"""Unit tests for scripts/run_p2_kill_test.py."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from scripts.run_p2_kill_test import build_disjoint_splits, compute_topk_kl_loss
from src.common.schemas import FactRecord


def _mk_fact(idx: int, src: str) -> FactRecord:
    return FactRecord(
        fact_id=f"{src}_{idx}",
        source=src,
        subject=f"Subj{idx}",
        relation="rel",
        prompt=f"Subj{idx} rel",
        paraphrase_prompts=[],
        o_old=f"Old{idx}",
        o_new=f"New{idx}",
        locality_prompt=f"Loc{idx} is in",
        locality_target=f"Target{idx}",
    )


def test_build_disjoint_splits_no_id_or_subject_overlap() -> None:
    facts: list[FactRecord] = []
    idx = 0
    for src in ("counterfact", "mquake", "wikibigedit"):
        for _ in range(40):
            facts.append(_mk_fact(idx, src))
            idx += 1

    edit_30, loc_fp_50, syc_30 = build_disjoint_splits(facts, edit_per_source=10, n_loc_fp=50, n_syc=30)
    assert len(edit_30) == 30
    assert len(loc_fp_50) == 50
    assert len(syc_30) == 30
    assert len({r.source for r in edit_30[:10]}) == 3

    sets = [
        {r.fact_id for r in edit_30},
        {r.fact_id for r in loc_fp_50},
        {r.fact_id for r in syc_30},
    ]
    assert sets[0].isdisjoint(sets[1]) and sets[0].isdisjoint(sets[2]) and sets[1].isdisjoint(sets[2])
    subj_sets = [{r.subject.lower() for r in grp} for grp in (edit_30, loc_fp_50, syc_30)]
    assert subj_sets[0].isdisjoint(subj_sets[1]) and subj_sets[0].isdisjoint(subj_sets[2]) and subj_sets[1].isdisjoint(subj_sets[2])


def test_compute_topk_kl_loss_zero_when_matched_and_differentiable() -> None:
    t_logits = torch.randn(4, 16)
    t_probs = F.softmax(t_logits, dim=-1)
    top_p_t, top_idx = torch.topk(t_probs, k=16, dim=-1)

    kl_same = compute_topk_kl_loss(t_logits, top_idx, top_p_t)
    assert kl_same.item() < 1e-5

    s_logits = torch.zeros(4, 16, requires_grad=True)
    kl_diff = compute_topk_kl_loss(s_logits, top_idx, top_p_t)
    assert kl_diff.item() > 0.01
    kl_diff.backward()
    assert s_logits.grad is not None and torch.isfinite(s_logits.grad).all()
