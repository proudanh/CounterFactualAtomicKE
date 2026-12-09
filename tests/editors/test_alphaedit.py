from __future__ import annotations

import pytest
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


def test_alphaedit_from_config_loads_exact_upstream_hparams() -> None:
    from src.common.schemas import load_sprint_config

    cfg = load_sprint_config("configs/sprint_p1.yaml")
    ed_llama = AlphaEditEditor.from_config(cfg, "llama3_8b")
    assert ed_llama.edit_layers == [4, 5, 6, 7, 8]
    assert ed_llama.fact_token == "subject_last"
    assert ed_llama.v_loss_layer == 31
    assert ed_llama.v_lr == 0.5
    assert ed_llama.v_weight_decay == 0.001
    assert ed_llama.clamp_norm_factor == 4.0
    assert ed_llama.kl_factor == 0.0625
    assert ed_llama.mom2_update_weight == 15000
    assert ed_llama.nullspace_threshold == 0.02
    assert ed_llama.L2 == 10.0

    ed_qwen = AlphaEditEditor.from_config(cfg, "qwen25_7b")
    assert ed_qwen.v_loss_layer == 27
    assert ed_qwen.v_lr == 0.5
    assert ed_qwen.v_weight_decay == 0.001
    assert ed_qwen.clamp_norm_factor == 4.0
    assert ed_qwen.L2 == 1.0


def test_optimize_value_residual_respects_clamp_norm_and_kl_factor(
    tiny_llama, tiny_tokenizer, sample_fact_records
) -> None:
    rec = sample_fact_records[0]
    p_ids = tiny_tokenizer.encode(rec.prompt, add_special_tokens=True)
    t_ids = tiny_tokenizer.encode(rec.o_new, add_special_tokens=False)
    h_init = AlphaEditEditor._capture_layer_output_at_pos(
        tiny_llama, torch.tensor([p_ids], dtype=torch.long), layer_idx=1, anchor_pos=len(p_ids) - 1
    )
    clamp = 0.5
    delta = AlphaEditEditor.optimize_value_residual(
        model=tiny_llama,
        prompt_ids=p_ids,
        target_ids=t_ids,
        layer_idx=1,
        anchor_pos=len(p_ids) - 1,
        loss_fn=lambda logits, tgts: F.cross_entropy(logits.view(-1, logits.shape[-1]), tgts.view(-1)),
        num_steps=20,
        lr=0.5,
        v_weight_decay=0.1,
        clamp_norm_factor=clamp,
        kl_factor=0.0625,
        subject=rec.subject,
        tokenizer=tiny_tokenizer,
    )
    max_allowed = clamp * h_init.norm().item() + 1e-4
    assert delta.norm().item() <= max_allowed


def test_factored_null_projector_thin_svd_and_high_dim() -> None:
    from src.editors.alphaedit import FactoredNullProjector, solve_null_space_update

    torch.manual_seed(0)
    k_0 = torch.randn(1024, 16)
    proj = compute_null_space_projector(k_0, null_threshold=1e-5)
    assert isinstance(proj, FactoredNullProjector)
    assert proj.shape == (1024, 1024)
    assert torch.norm(proj @ k_0).item() < 1e-4

    k_1 = torch.randn(1024, 3)
    residual = torch.randn(64, 3)
    dw = solve_null_space_update(k_1, residual, projector=proj, reg_lambda=1e-3)
    assert dw.shape == (64, 1024)
    assert torch.norm(dw @ k_0).item() < 1e-3


def test_encode_target_tokens_bpe_leading_space(tiny_tokenizer) -> None:
    from src.editors.base import BaseEditor

    # Synthetic tokenizer without encode_plus keeps bare encoding
    assert BaseEditor.encode_target_tokens(tiny_tokenizer, "The Eiffel Tower is in", "Rome") == (
        tiny_tokenizer.encode("Rome", add_special_tokens=False)
    )

    class _MockHFTokenizer:
        def encode_plus(self, text: str, **kwargs):
            return {"input_ids": self.encode(text)}

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [10] if text.startswith(" ") else [99]

    hf_tok = _MockHFTokenizer()
    assert BaseEditor.encode_target_tokens(hf_tok, "Located in", "Rome") == [10]
    assert BaseEditor.encode_target_tokens(hf_tok, "Located in ", "Rome") == [99]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for mixed cuda:0/cpu test")
def test_cross_device_split_cuda_cpu_edit_safety(
    tiny_llama, tiny_tokenizer, sample_fact_records
) -> None:
    from accelerate import dispatch_model
    from src.editors.anyedit import AnyEditEditor
    from src.editors.overtone import AlphaEditOvertoneEditor

    # Dispatch decoder layers on cuda:0 while embed_tokens, norm, and lm_head stay on cpu,
    # matching Hugging Face `device_map=build_pinned_device_map(...)`.
    dispatch_model(
        tiny_llama,
        device_map={
            "model.embed_tokens": "cpu",
            "model.rotary_emb": 0,
            "model.layers.0": 0,
            "model.layers.1": 0,
            "model.norm": "cpu",
            "lm_head": "cpu",
        },
    )

    rec = sample_fact_records[0]
    pres = [rec.locality_prompt]

    for editor in (
        AlphaEditEditor([0, 1], num_steps=5, lr=0.1, L2=1e-3, nullspace_threshold=1e-5),
        AnyEditEditor([0, 1], window_size=8, overlap=0, num_steps=5, lr=0.1, L2=1e-3),
        AlphaEditOvertoneEditor([0, 1], num_steps=5, lr=0.1, L2=1e-3, nullspace_threshold=1e-5),
    ):
        deltas = editor.edit(tiny_llama, tiny_tokenizer, [rec], preserved_prompts=pres)
        assert len(deltas) == 2
        orig = apply_deltas(tiny_llama, deltas)
        revert_deltas(tiny_llama, deltas, originals=orig)


def test_find_anchor_pos_handles_mid_sentence_bpe_leading_space() -> None:
    from src.editors.base import BaseEditor

    class _BpeTok:
        def encode_plus(self, text: str, **kwargs):
            return {"input_ids": self.encode(text)}

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            # Bare "Shanghai" -> [50], mid-sentence " Shanghai" -> [77]
            if text == "Shanghai":
                return [50]
            if text == " Shanghai":
                return [77]
            return [1, 2, 77, 3, 4]

    tok = _BpeTok()
    prompt_ids = tok.encode("What is the twin city of Shanghai? It is", add_special_tokens=True)
    pos = BaseEditor.find_anchor_pos(
        tok, prompt_ids, "Shanghai", max_edit_layer=2, num_layers=10, fact_token="subject_last"
    )
    assert pos == 2


def test_corpus_projector_norm_stats_and_batch_sequential(
    tmp_path: Path, tiny_qwen, tiny_tokenizer, sample_fact_records
) -> None:
    from src.editors.alphaedit import (
        AlphaEditEditor,
        FactoredNullProjector,
        compute_delta_norm_stats,
        load_or_build_corpus_projectors,
    )

    p0 = load_or_build_corpus_projectors(
        model=tiny_qwen,
        tokenizer=tiny_tokenizer,
        edit_layers=[0, 1],
        cache_dir=tmp_path / "cov",
        model_key="tiny_qwen",
        null_threshold=1e-4,
        max_tokens=32,
        texts=["Paris is the capital of France.", "Tokyo is in Japan."],
    )
    assert set(p0.keys()) == {0, 1}
    assert isinstance(p0[0], FactoredNullProjector)
    # Second call hits disk cache cleanly
    p0_cached = load_or_build_corpus_projectors(
        model=tiny_qwen,
        tokenizer=tiny_tokenizer,
        edit_layers=[0, 1],
        cache_dir=tmp_path / "cov",
        model_key="tiny_qwen",
        null_threshold=1e-4,
        max_tokens=32,
    )
    assert torch.allclose(p0[0].u_0, p0_cached[0].u_0)

    editor = AlphaEditEditor([0, 1], num_steps=4, lr=0.1, L2=1e-3, nullspace_threshold=1e-4)
    deltas = editor.edit(
        tiny_qwen,
        tiny_tokenizer,
        sample_fact_records[:3],
        precomputed_projectors=p0,
        batch_size=2,
    )
    stats = compute_delta_norm_stats(tiny_qwen, deltas)
    assert stats["max_relative_norm_ratio"] > 0.0
    assert len(stats["per_layer"]) == 2


def test_memit_ablation_ignores_nullspace_projector(
    tmp_path: Path, tiny_qwen, tiny_tokenizer, sample_fact_records
) -> None:
    from src.editors.alphaedit import AlphaEditEditor, MEMITEditor, load_or_build_corpus_projectors

    p0 = load_or_build_corpus_projectors(
        model=tiny_qwen,
        tokenizer=tiny_tokenizer,
        edit_layers=[0, 1],
        cache_dir=tmp_path / "cov_memit",
        model_key="tiny_qwen",
        null_threshold=1e-4,
        max_tokens=32,
        texts=["Paris is the capital of France.", "Tokyo is in Japan."],
    )
    assert p0[0].u_0.shape[1] > 0

    ae = AlphaEditEditor([0, 1], num_steps=4, lr=0.1, L2=1e-3, nullspace_threshold=1e-4)
    me = MEMITEditor([0, 1], num_steps=4, lr=0.1, L2=1e-3, nullspace_threshold=1e-4)
    d_ae = ae.edit(tiny_qwen, tiny_tokenizer, [sample_fact_records[0]], precomputed_projectors=p0)
    d_me = me.edit(tiny_qwen, tiny_tokenizer, [sample_fact_records[0]], precomputed_projectors=p0)
    assert not torch.allclose(d_ae["model.layers.0.mlp.down_proj.weight"], d_me["model.layers.0.mlp.down_proj.weight"])
