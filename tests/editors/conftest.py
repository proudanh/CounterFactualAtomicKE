from __future__ import annotations

from dataclasses import dataclass
import torch
import pytest
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from src.common.schemas import FactRecord


@dataclass
class _TokenizerOutput:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor

    def to(self, device: torch.device | str) -> _TokenizerOutput:
        return _TokenizerOutput(
            input_ids=self.input_ids.to(device),
            attention_mask=self.attention_mask.to(device),
        )

    def __getitem__(self, key: str) -> torch.Tensor:
        return getattr(self, key)


class TinyWordTokenizer:
    """Deterministic offline tokenizer for tiny synthetic CausalLM tests."""

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2
        self._vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1, "<bos>": 2}
        self._inv_vocab: dict[int, str] = {0: "<pad>", 1: "<eos>", 2: "<bos>"}
        self._next_id = 3

    def _token_to_id(self, tok: str) -> int:
        if tok not in self._vocab:
            if self._next_id < self.vocab_size:
                idx = self._next_id
                self._next_id += 1
            else:
                # Deterministic fallback slot above special tokens
                idx = 3 + (sum(ord(c) for c in tok) % (self.vocab_size - 3))
            self._vocab[tok] = idx
            self._inv_vocab[idx] = tok
        return self._vocab[tok]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        pieces = text.strip().split()
        ids = [self._token_to_id(p) for p in pieces]
        if add_special_tokens:
            ids = [self.bos_token_id] + ids
        return ids

    def decode(self, token_ids: list[int] | torch.Tensor, skip_special_tokens: bool = True) -> str:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        special = {self.pad_token_id, self.eos_token_id, self.bos_token_id}
        words = []
        for tid in token_ids:
            if skip_special_tokens and tid in special:
                continue
            words.append(self._inv_vocab.get(int(tid), f"<unk_{tid}>"))
        return " ".join(words)

    def __call__(
        self,
        text: str | list[str],
        return_tensors: str | None = None,
        add_special_tokens: bool = True,
        padding: bool = False,
    ) -> _TokenizerOutput | dict[str, list[int]]:
        if isinstance(text, list):
            encoded = [self.encode(t, add_special_tokens=add_special_tokens) for t in text]
            max_len = max((len(x) for x in encoded), default=0)
            padded = [x + [self.pad_token_id] * (max_len - len(x)) for x in encoded]
            masks = [[1] * len(x) + [0] * (max_len - len(x)) for x in encoded]
            ids_t = torch.tensor(padded, dtype=torch.long)
            mask_t = torch.tensor(masks, dtype=torch.long)
        else:
            ids = self.encode(text, add_special_tokens=add_special_tokens)
            ids_t = torch.tensor([ids], dtype=torch.long)
            mask_t = torch.ones_like(ids_t)
        if return_tensors == "pt":
            return _TokenizerOutput(input_ids=ids_t, attention_mask=mask_t)
        return {"input_ids": ids_t.tolist(), "attention_mask": mask_t.tolist()}


@pytest.fixture
def tiny_tokenizer() -> TinyWordTokenizer:
    return TinyWordTokenizer(vocab_size=128)


@pytest.fixture
def tiny_llama() -> LlamaForCausalLM:
    torch.manual_seed(42)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    model = LlamaForCausalLM(cfg)
    model.eval()
    return model


@pytest.fixture
def tiny_qwen() -> Qwen2ForCausalLM:
    torch.manual_seed(42)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    model = Qwen2ForCausalLM(cfg)
    model.eval()
    return model


@pytest.fixture
def sample_fact_records() -> list[FactRecord]:
    return [
        FactRecord(
            fact_id="cf_test_1",
            source="counterfact",
            subject="Eiffel Tower",
            relation="located in",
            prompt="The Eiffel Tower is located in",
            paraphrase_prompts=["Where is the Eiffel Tower located? In"],
            o_old="Paris",
            o_new="Rome",
            locality_prompt="The Colosseum is located in",
            locality_target="Italy",
            k_conf_llama3=0.95,
            k_conf_qwen25=0.91,
        ),
        FactRecord(
            fact_id="unke_test_2",
            source="unkebench",
            subject="Ada Lovelace",
            relation="pioneered",
            prompt="Ada Lovelace famously pioneered",
            paraphrase_prompts=["Who pioneered early computing? Ada Lovelace pioneered"],
            o_old="mechanical computing algorithms",
            o_new="quantum photonic circuits across modern orbital networks",
            locality_prompt="Alan Turing studied",
            locality_target="computation",
            k_conf_llama3=0.88,
            k_conf_qwen25=0.86,
        ),
    ]
