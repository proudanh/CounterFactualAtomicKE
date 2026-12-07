from __future__ import annotations

import torch
import torch.nn.functional as F

from src.editors.alphaedit import AlphaEditEditor, compute_null_space_projector
from src.editors.delta_store import apply_deltas, revert_deltas


def _target_prob(model, tokenizer, prompt: str, target: str) -> float:
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
    target_ids = tokenizer.encode(target, add_special_tokens=False)
    full_ids = torch.tensor([prompt_ids + target_ids], dtype=torch.long)
    with torch.no_grad():
        logits = model(full_ids).logits[0]
    log_probs = F.log_softmax(logits, dim=-1)
    start = len(prompt_ids) - 1
    total_lp = 0.0
    for idx, tid in enumerate(target_ids):
        total_lp += float(log_probs[start + idx, tid].item())
    return float(torch.exp(torch.tensor(total_lp / max(1, len(target_ids)))).item())


def test_compute_null_space_projector_orthogonality_and_idempotence() -> None:
    torch.manual_seed(0)
    # 12 preserved key vectors of dim 64 (columns of K_0)
    K_0 = torch.randn(64, 12)
    P = compute_null_space_projector(K_0, null_threshold=1e-5)
    assert P.shape == (64, 64)
    # Symmetry and idempotence: P^T = P, P^2 = P
    assert torch.allclose(P, P.T, atol=1e-5)
    assert torch.allclose(P @ P, P, atol=1e-5)
    # Null-space property: P K_0 ≈ 0
    assert torch.norm(P @ K_0).item() < 1e-4


def test_alphaedit_increases_target_prob_and_preserves_null_space(
    tiny_llama, tiny_tokenizer, sample_fact_records
) -> None:
    record = sample_fact_records[0]
    preserved_prompts = [
        "The Colosseum is located in",
        "Mount Fuji stands tall in",
        "The Pacific Ocean borders",
    ]
    orig_w = {
        name: param.detach().clone()
        for name, param in tiny_llama.named_parameters()
    }

    editor = AlphaEditEditor(
        edit_layers=[0, 1],
        num_steps=25,
        lr=0.2,
        reg_lambda=1e-2,
        null_threshold=1e-5,
    )
    p_before = _target_prob(tiny_llama, tiny_tokenizer, record.prompt, record.o_new)

    deltas = editor.edit(
        model=tiny_llama,
        tokenizer=tiny_tokenizer,
        records=[record],
        preserved_prompts=preserved_prompts,
    )

    # Editor must return compact MLP down_proj deltas without mutating model in-place
    assert set(deltas.keys()) == {
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.1.mlp.down_proj.weight",
    }
    for name, param in tiny_llama.named_parameters():
        assert torch.equal(param, orig_w[name])

    # Verify null-space constraint ||ΔW K_0|| ≈ 0 at each edited layer
    for layer_idx in [0, 1]:
        K_0 = editor.collect_preserved_keys(
            tiny_llama, tiny_tokenizer, preserved_prompts, layer_idx=layer_idx
        )
        dw = deltas[f"model.layers.{layer_idx}.mlp.down_proj.weight"].float()
        rel_leak = torch.norm(dw @ K_0.float()) / (torch.norm(dw) * torch.norm(K_0.float()) + 1e-8)
        assert rel_leak.item() < 1e-3

    # Apply deltas and verify P(o*) increases
    apply_deltas(tiny_llama, deltas)
    p_after = _target_prob(tiny_llama, tiny_tokenizer, record.prompt, record.o_new)
    assert p_after > p_before

    # Revert must restore bit-exact original weights
    revert_deltas(tiny_llama, deltas)
    for name, param in tiny_llama.named_parameters():
        assert torch.equal(param, orig_w[name])
