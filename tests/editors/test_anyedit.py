from __future__ import annotations

import torch
import torch.nn.functional as F

from src.editors.anyedit import AnyEditEditor, chunk_target_tokens
from src.editors.delta_store import apply_deltas, revert_deltas


def _sequence_geom_prob(model, tokenizer, prompt: str, target: str) -> float:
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


def test_chunk_target_tokens_splits_into_sequential_anchor_chunks() -> None:
    prompt_ids = [2, 10, 11]
    target_ids = [20, 21, 22, 23, 24, 25, 26]
    chunks = chunk_target_tokens(prompt_ids, target_ids, chunk_size=3)
    assert len(chunks) == 3
    # First chunk conditions on prompt_ids and predicts [20, 21, 22]
    assert chunks[0].prefix_ids == [2, 10, 11]
    assert chunks[0].target_chunk_ids == [20, 21, 22]
    assert chunks[0].anchor_pos == 2
    # Second chunk conditions on prompt + first chunk and predicts [23, 24, 25]
    assert chunks[1].prefix_ids == [2, 10, 11, 20, 21, 22]
    assert chunks[1].target_chunk_ids == [23, 24, 25]
    assert chunks[1].anchor_pos == 5
    # Third chunk handles remainder [26]
    assert chunks[2].target_chunk_ids == [26]


def test_anyedit_increases_longform_target_prob_on_tiny_qwen(
    tiny_qwen, tiny_tokenizer, sample_fact_records
) -> None:
    record = sample_fact_records[1]  # multi-token long-form target
    orig_w = {
        name: param.detach().clone()
        for name, param in tiny_qwen.named_parameters()
    }
    p_before = _sequence_geom_prob(tiny_qwen, tiny_tokenizer, record.prompt, record.o_new)

    editor = AnyEditEditor(
        edit_layers=[0, 1],
        chunk_size=3,
        num_steps=20,
        lr=0.2,
        reg_lambda=1e-2,
    )
    deltas = editor.edit(
        model=tiny_qwen,
        tokenizer=tiny_tokenizer,
        records=[record],
    )

    assert set(deltas.keys()) == {
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.1.mlp.down_proj.weight",
    }
    # Original model remains untouched until apply_deltas
    for name, param in tiny_qwen.named_parameters():
        assert torch.equal(param, orig_w[name])

    apply_deltas(tiny_qwen, deltas)
    p_after = _sequence_geom_prob(tiny_qwen, tiny_tokenizer, record.prompt, record.o_new)
    assert p_after > p_before

    revert_deltas(tiny_qwen, deltas)
    for name, param in tiny_qwen.named_parameters():
        assert torch.equal(param, orig_w[name])


def test_chunk_target_tokens_supports_overlap_and_from_config() -> None:
    from src.common.schemas import load_sprint_config

    chunks = chunk_target_tokens([2, 10], [20, 21, 22, 23, 24], chunk_size=3, overlap=1)
    assert chunks[0].target_chunk_ids == [20, 21, 22]
    assert chunks[1].target_chunk_ids == [22, 23, 24]
    assert chunks[1].prefix_ids == [2, 10, 20, 21]

    cfg = load_sprint_config("configs/sprint_p1.yaml")
    ed_llama = AnyEditEditor.from_config(cfg, "llama3_8b")
    assert ed_llama.window_size == 40
    assert ed_llama.overlap == 0
    assert ed_llama.fact_token == "subject_last"

    ed_qwen = AnyEditEditor.from_config(cfg, "qwen25_7b")
    assert ed_qwen.window_size == 50
    assert ed_qwen.overlap == 0
    assert ed_qwen.fact_token == "subject_last"
    assert ed_qwen.L2 == 1.0
