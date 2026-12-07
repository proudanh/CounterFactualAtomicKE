from __future__ import annotations

import torch
import torch.nn.functional as F

from src.editors.delta_store import apply_deltas, revert_deltas
from src.editors.overtone import AlphaEditOvertoneEditor, overtone_loss


def test_overtone_loss_collapses_exactly_to_cross_entropy() -> None:
    torch.manual_seed(7)
    logits = torch.randn(3, 12, 64, requires_grad=True)
    targets = torch.randint(0, 64, (3, 12))
    targets[0, :4] = -100  # test ignore_index

    loss_ot = overtone_loss(logits, targets, epsilon=0.0, lam=1.0, ignore_index=-100)
    loss_ce = F.cross_entropy(
        logits.view(-1, 64), targets.view(-1), ignore_index=-100
    )
    assert torch.allclose(loss_ot, loss_ce, atol=1e-6, rtol=1e-6)

    # Verify gradient equivalence too
    grad_ot = torch.autograd.grad(loss_ot, logits, retain_graph=True)[0]
    grad_ce = torch.autograd.grad(loss_ce, logits)[0]
    assert torch.allclose(grad_ot, grad_ce, atol=1e-6, rtol=1e-6)


def test_overtone_loss_mitigates_high_confidence_overfitting() -> None:
    # Token 0 is overconfident (p≈1.0); token 1 is moderately confident (p≈0.80); token 2 is uncertain.
    logits = torch.tensor(
        [[[10.0, -5.0, -5.0, -5.0], [2.5, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]],
        requires_grad=True,
    )
    targets = torch.tensor([[0, 0, 1]])

    per_token_ce = F.cross_entropy(logits.view(-1, 4), targets.view(-1), reduction="none")
    per_token_ot = overtone_loss(logits, targets, epsilon=0.2, lam=0.5, reduction="none").view(-1)

    assert not torch.allclose(per_token_ot, per_token_ce)
    g_ce = torch.autograd.grad(per_token_ce.sum(), logits, retain_graph=True)[0][0]
    g_ot = torch.autograd.grad(per_token_ot.sum(), logits)[0][0]

    # Overconfident token 0: CE still pushes target logit higher (grad < 0),
    # whereas OVERTONE target smoothing pulls overconfidence back (grad > 0).
    assert g_ce[0, 0] < 0.0
    assert g_ot[0, 0] > 0.0
    # Moderately confident token 1: OVERTONE shrinks gradient norm vs CE while
    # uncertain token 2 retains relatively stronger gradient signal.
    assert g_ot[1].norm() < g_ce[1].norm()
    assert g_ot[2].norm() > g_ot[1].norm()


def test_alphaedit_overtone_editor_on_tiny_qwen(
    tiny_qwen, tiny_tokenizer, sample_fact_records
) -> None:
    record = sample_fact_records[0]
    preserved_prompts = [
        "The Colosseum is located in",
        "Mount Fuji stands tall in",
    ]
    orig_w = {name: p.detach().clone() for name, p in tiny_qwen.named_parameters()}

    editor = AlphaEditOvertoneEditor(
        edit_layers=[0, 1],
        epsilon=0.1,
        lam=0.7,
        num_steps=25,
        lr=0.2,
        reg_lambda=1e-2,
        null_threshold=1e-5,
    )
    prompt_ids = tiny_tokenizer.encode(record.prompt, add_special_tokens=True)
    target_ids = tiny_tokenizer.encode(record.o_new, add_special_tokens=False)
    full_ids = torch.tensor([prompt_ids + target_ids], dtype=torch.long)

    with torch.no_grad():
        lp_before = F.log_softmax(tiny_qwen(full_ids).logits[0], dim=-1)
        p_before = float(lp_before[len(prompt_ids) - 1, target_ids[0]].exp().item())

    deltas = editor.edit(
        model=tiny_qwen,
        tokenizer=tiny_tokenizer,
        records=[record],
        preserved_prompts=preserved_prompts,
    )
    assert set(deltas.keys()) == {
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.1.mlp.down_proj.weight",
    }

    for layer_idx in [0, 1]:
        K_0 = editor.collect_preserved_keys(
            tiny_qwen, tiny_tokenizer, preserved_prompts, layer_idx=layer_idx
        )
        dw = deltas[f"model.layers.{layer_idx}.mlp.down_proj.weight"].float()
        rel_leak = torch.norm(dw @ K_0.float()) / (torch.norm(dw) * torch.norm(K_0.float()) + 1e-8)
        assert rel_leak.item() < 1e-3

    apply_deltas(tiny_qwen, deltas)
    with torch.no_grad():
        lp_after = F.log_softmax(tiny_qwen(full_ids).logits[0], dim=-1)
        p_after = float(lp_after[len(prompt_ids) - 1, target_ids[0]].exp().item())
    assert p_after > p_before

    revert_deltas(tiny_qwen, deltas)
    for name, p in tiny_qwen.named_parameters():
        assert torch.equal(p, orig_w[name])
