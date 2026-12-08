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


def test_overtone_loss_clipped_kl_and_argmax_skip_guard() -> None:
    # Token 0: overconfident on target (KL <= epsilon -> clipped at epsilon with 0 gradient).
    # Token 1: wrong token dominates pi_flt (argmax skip guard -> falls back to delta_y = CE).
    # Token 2: target is argmax of mixture (pi_tar_can = lam*delta + (1-lam)*pi_flt used).
    logits = torch.tensor(
        [
            [
                [12.0, -5.0, -5.0, -5.0],
                [4.0, 0.0, 0.0, 0.0],
                [1.5, 1.0, -2.0, -2.0],
            ]
        ],
        requires_grad=True,
    )
    targets = torch.tensor([[0, 1, 0]])

    per_token_ot = overtone_loss(
        logits, targets, epsilon=0.05, lam=0.1, filter_top_n=3, reduction="none"
    ).view(-1)

    # Token 0: D_KL < epsilon -> loss clipped exactly to epsilon and zero gradient
    assert torch.isclose(per_token_ot[0], torch.tensor(0.05), atol=1e-6)
    g_tok0 = torch.autograd.grad(per_token_ot[0], logits, retain_graph=True)[0][0, 0]
    assert torch.allclose(g_tok0, torch.zeros_like(g_tok0), atol=1e-7)

    # Token 1: target=1 is NOT argmax of pi_tar_can -> argmax skip guard reverts to pure CE
    ce_tok1 = F.cross_entropy(logits[:, 1, :], targets[:, 1])
    assert torch.isclose(per_token_ot[1], ce_tok1, atol=1e-5)

    # Token 2: target=0 IS argmax of pi_tar_can -> smoothed forward KL differs from CE
    ce_tok2 = F.cross_entropy(logits[:, 2, :], targets[:, 2])
    assert not torch.isclose(per_token_ot[2], ce_tok2, atol=1e-4)


def test_alphaedit_overtone_from_config_loads_icml2025_hparams() -> None:
    from src.common.schemas import load_sprint_config

    cfg = load_sprint_config("configs/sprint_p1.yaml")
    ed = AlphaEditOvertoneEditor.from_config(cfg, "qwen25_7b")
    assert ed.epsilon == 0.01
    assert ed.lam == 0.8
    assert ed.filter_top_n == 10
    assert ed.clamp_norm_factor == 4.0
    assert ed.kl_factor == 0.0625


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
