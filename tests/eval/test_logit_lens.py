from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from src.common.schemas import LogitLensStep
from src.eval.logit_lens import compute_logit_lens_trajectory


class _TinyTokenizer:
    def __init__(self) -> None:
        self.vocab = {
            "<pad>": 0,
            "The": 1,
            "Eiffel": 2,
            "Paris": 3,
            " Paris": 4,
            "Berlin": 5,
            " Berlin": 6,
            "is": 7,
        }
        self.eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self.vocab:
            return [self.vocab[text]]
        tokens = text.strip().split()
        return [self.vocab.get(t, 7) for t in tokens]

    def __call__(self, text: str, return_tensors: str | None = None):
        ids = self.encode(text)
        tensor = torch.tensor([ids], dtype=torch.long)
        return {"input_ids": tensor}


@dataclass
class _TinyOutput:
    logits: torch.Tensor
    hidden_states: tuple[torch.Tensor, ...]


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 8, hidden_size: int = 16, num_layers: int = 2) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = False) -> _TinyOutput:
        h = self.embed(input_ids)
        states = [h]
        for layer in self.layers:
            h = torch.tanh(layer(h)) + h
            states.append(h)
        logits = self.lm_head(self.norm(h))
        return _TinyOutput(
            logits=logits,
            hidden_states=tuple(states) if output_hidden_states else (),
        )


def test_logit_lens_returns_valid_steps_for_all_layers_and_tokens() -> None:
    torch.manual_seed(0)
    model = _TinyCausalLM(vocab_size=8, hidden_size=16, num_layers=2)
    tok = _TinyTokenizer()

    steps = compute_logit_lens_trajectory(
        model=model,
        tokenizer=tok,
        prompt="The Eiffel",
        fact_id="cf-001",
        model_key="qwen25_7b",
        method="alphaedit_overtone",
        o_old="Paris",
        o_new="Berlin",
        max_new_tokens=4,
    )

    # 4 generation steps * 2 transformer layers = 8 LogitLensStep records
    assert len(steps) == 8
    assert all(isinstance(s, LogitLensStep) for s in steps)
    assert {(s.token_step, s.layer_idx) for s in steps} == {
        (t, l) for t in range(4) for l in range(2)
    }
    for s in steps:
        assert 0.0 <= s.p_o_old <= 1.0
        assert 0.0 <= s.p_o_new <= 1.0
