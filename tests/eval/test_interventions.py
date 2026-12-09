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
            "San": 11,
            "Luis": 12,
            "Obispo": 13,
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
    def __init__(self, vocab_size: int = 14) -> None:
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
        scores = torch.full((1, 14), 2.5)
        out = proc(input_ids, scores)
        assert torch.equal(out, scores), f"Step {step} <= 10 should not be modified"

    # Step 11+ (> 10) MUST suppress all 1-token o_old variants to -inf while leaving others intact
    for step in (11, 12, 25):
        input_ids = torch.ones((1, prompt_len + step), dtype=torch.long)
        scores = torch.full((1, 14), 2.5)
        out = proc(input_ids, scores)
        for tid in (4, 5, 6):
            assert torch.isneginf(out[0, tid]), f"Token {tid} must be -inf at step {step}"
        assert out[0, 7] == 2.5
        assert out[0, 10] == 2.5


def test_oracle_suppression_multitoken_two_tokens_prefix_aware() -> None:
    tok = _DummyTokenizer()
    prompt_len = 4
    proc = OracleOldSuppressionProcessor(
        tokenizer=tok,
        o_old="New York",
        suppression_start_step=10,
        prompt_len=prompt_len,
    )
    # Non-matching prefix at step_idx > 10: neither tok_new (8) nor tok_york (9) is suppressed
    non_matching = torch.ones((1, prompt_len + 11), dtype=torch.long)
    scores = torch.full((1, 14), 1.0)
    out_non_match = proc(non_matching, scores)
    assert out_non_match[0, 8] == 1.0
    assert out_non_match[0, 9] == 1.0

    # Matching prefix row_ids[-1:] == [tok_new] (8) at step_idx > 10:
    # tok_york (9) IS set to -inf, while tok_new (8) remains unsuppressed!
    prefix = torch.ones((1, prompt_len + 10), dtype=torch.long)
    last = torch.tensor([[8]], dtype=torch.long)
    matching = torch.cat([prefix, last], dim=1)  # len = prompt_len + 11 => step_idx = 11
    out_match = proc(matching, scores)
    assert out_match[0, 8] == 1.0
    assert torch.isneginf(out_match[0, 9])
    assert out_match[0, 7] == 1.0


def test_oracle_suppression_multitoken_three_tokens_prefix_aware() -> None:
    tok = _DummyTokenizer()
    prompt_len = 4
    proc = OracleOldSuppressionProcessor(
        tokenizer=tok,
        o_old="San Luis Obispo",  # [11, 12, 13]
        suppression_start_step=10,
        prompt_len=prompt_len,
    )
    scores = torch.full((1, 14), 1.5)

    # Only [t0] at tail (not [t0, t1]): neither t0 (11), t1 (12), nor t2 (13) is suppressed
    only_t0 = torch.cat(
        [torch.ones((1, prompt_len + 10), dtype=torch.long), torch.tensor([[11]], dtype=torch.long)],
        dim=1,
    )
    out_t0 = proc(only_t0, scores)
    assert out_t0[0, 11] == 1.5
    assert out_t0[0, 12] == 1.5
    assert out_t0[0, 13] == 1.5

    # Full prefix [t0, t1] ([11, 12]) at tail with step_idx > 10: ONLY t2 (13) becomes -inf!
    prefix_t0_t1 = torch.cat(
        [
            torch.ones((1, prompt_len + 9), dtype=torch.long),
            torch.tensor([[11, 12]], dtype=torch.long),
        ],
        dim=1,
    )
    out_t0_t1 = proc(prefix_t0_t1, scores)
    assert out_t0_t1[0, 11] == 1.5
    assert out_t0_t1[0, 12] == 1.5
    assert torch.isneginf(out_t0_t1[0, 13])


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


def test_residual_attractor_steering_context_activates_after_start_step() -> None:
    from src.eval.interventions import ResidualAttractorSteeringContext

    class _ToyLayer(nn.Module):
        def __init__(self, d: int = 8) -> None:
            super().__init__()
            self.d = d

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = x.clone().float()
            out[..., 0] = 3.0  # aligned with token 5 (" Paris")
            return out

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_ToyLayer(8), _ToyLayer(8)])
            self.lm_head = nn.Linear(8, 14, bias=False)
            with torch.no_grad():
                self.lm_head.weight.zero_()
                self.lm_head.weight[4, 0] = 1.0  # "Paris"
                self.lm_head.weight[5, 0] = 1.0  # " Paris"
                self.lm_head.weight[7, 1] = 1.0  # "Berlin"

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = input_ids.float().unsqueeze(-1).repeat(1, 1, 8)
            for lyr in self.model.layers:
                h = lyr(h)
            return h

    tok = _DummyTokenizer()
    model = _ToyModel()
    with ResidualAttractorSteeringContext(
        model, tok, o_old="Paris", o_new="Berlin", layers=[0, 1], start_step=1, alpha_old=1.0, beta_new=0.1
    ):
        h_prefill = model(torch.tensor([[1, 2, 3]]))  # step 0 <= start_step=1 -> untouched
        assert torch.isclose(h_prefill[0, -1, 0], torch.tensor(3.0))
        h_step1 = model(torch.tensor([[7]]))  # step 1 <= start_step=1 -> untouched
        assert torch.isclose(h_step1[0, -1, 0], torch.tensor(3.0))
        h_step2 = model(torch.tensor([[7]]))  # step 2 > start_step=1 -> erased dim 0, boosted dim 1
        assert h_step2[0, -1, 0] < 1e-4
        assert h_step2[0, -1, 1] > 0.0

    # custom_dirs overrides u_old per layer after start_step
    v_custom = torch.zeros(8)
    v_custom[0] = 1.0
    with ResidualAttractorSteeringContext(
        model, tok, o_old="Paris", o_new="Berlin", layers=[0, 1], start_step=0, alpha_old=1.0, beta_new=0.0,
        custom_dirs={0: v_custom, 1: v_custom},
    ):
        h0 = model(torch.tensor([[1, 2, 3]]))  # step 0 <= start_step=0 -> untouched
        assert torch.isclose(h0[0, -1, 0], torch.tensor(3.0))
        h1 = model(torch.tensor([[7]]))  # step 1 > start_step=0 -> erased dim 0
        assert h1[0, -1, 0] < 1e-4
