from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import transformers

from src.eval.interventions import (
    OracleOldSuppressionProcessor,
    SubjectReinjectionController,
)


class _DummyTokenizer:
    def __init__(self) -> None:
        self.vocab = {
            "<pad>": 0,
            "The": 1,
            "Eiffel": 2,
            "Tower": 3,
            "Paris": 4,
            " Paris": 5,
            "paris": 6,
            "Berlin": 7,
            "New": 8,
            "York": 9,
            "is": 10,
        }
        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        self.eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self.vocab:
            return [self.vocab[text]]
        parts = text.strip().split()
        if not parts:
            return []
        return [self.vocab.get(p, 10) for p in parts]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return " ".join(self.inv_vocab.get(i, "tok") for i in ids)

    def __call__(self, text: str, return_tensors: str | None = None):
        return {"input_ids": torch.tensor([self.encode(text)], dtype=torch.long)}


@dataclass
class _Out:
    logits: torch.Tensor


class _DummyModel(nn.Module):
    def __init__(self, vocab_size: int = 11) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.seen_lengths: list[int] = []

    def forward(self, input_ids: torch.Tensor) -> _Out:
        self.seen_lengths.append(int(input_ids.shape[1]))
        logits = torch.zeros((input_ids.shape[0], input_ids.shape[1], self.vocab_size))
        logits[:, -1, 7] = 5.0  # prefers "Berlin"
        return _Out(logits=logits)


def test_oracle_suppression_processor_strictly_active_only_after_step_10() -> None:
    tok = _DummyTokenizer()
    prompt_len = 5
    proc = OracleOldSuppressionProcessor(
        tokenizer=tok,
        o_old="Paris",
        suppression_start_step=10,
        prompt_len=prompt_len,
    )
    assert isinstance(proc, transformers.LogitsProcessor)

    # Steps 0..10 (inclusive) MUST remain completely untouched
    for step in range(0, 11):
        input_ids = torch.ones((1, prompt_len + step), dtype=torch.long)
        scores = torch.full((1, 11), 2.5)
        out = proc(input_ids, scores)
        assert torch.equal(out, scores), f"Step {step} <= 10 should not be modified"

    # Step 11+ (> 10) MUST suppress all o_old variants to -inf while leaving other tokens intact
    for step in (11, 12, 25):
        input_ids = torch.ones((1, prompt_len + step), dtype=torch.long)
        scores = torch.full((1, 11), 2.5)
        out = proc(input_ids, scores)
        for tid in (4, 5, 6):
            assert torch.isneginf(out[0, tid]), f"Token {tid} must be -inf at step {step}"
        assert out[0, 7] == 2.5
        assert out[0, 10] == 2.5


def test_oracle_suppression_handles_multitoken_continuation_after_step_10() -> None:
    tok = _DummyTokenizer()
    prompt_len = 4
    proc = OracleOldSuppressionProcessor(
        tokenizer=tok,
        o_old="New York",
        suppression_start_step=10,
        prompt_len=prompt_len,
    )
    # At step 11, suppose "New" (id 8) was emitted right at step 10;
    # both first token "New" (8) and continuation "York" (9) must be -inf!
    prefix = torch.ones((1, prompt_len + 10), dtype=torch.long)
    last = torch.tensor([[8]], dtype=torch.long)
    input_ids = torch.cat([prefix, last], dim=1)  # len = prompt_len + 11 => step_idx = 11
    scores = torch.full((1, 11), 1.0)
    out = proc(input_ids, scores)
    assert torch.isneginf(out[0, 8])
    assert torch.isneginf(out[0, 9])
    assert out[0, 7] == 1.0


def test_subject_reinjection_controller_stride_and_generation() -> None:
    tok = _DummyTokenizer()
    model = _DummyModel()
    ctrl = SubjectReinjectionController(stride=4)

    assert not ctrl.should_reinject(0)
    assert not ctrl.should_reinject(3)
    assert ctrl.should_reinject(4)
    assert ctrl.should_reinject(8)

    anchor = ctrl.build_reinjection_text("Eiffel Tower")
    assert "Eiffel Tower" in anchor

    result = ctrl.generate_with_reinjection(
        model=model,
        tokenizer=tok,
        prompt="The Eiffel Tower",
        subject="Eiffel Tower",
        max_new_tokens=9,
    )
    assert result["reinjection_steps"] == [4, 8]
    assert result["generated_tokens"] == 9
    assert "Berlin" in result["generated_text"]
