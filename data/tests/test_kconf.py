from __future__ import annotations

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from data.pipeline.kconf import compute_kconf, score_candidate_pool
from src.common.schemas import FactRecord


class _SpaceAwareDummyTokenizer:
    """Minimal BPE-like tokenizer distinguishing leading-space vs bare tokens."""

    def __init__(self, vocab: dict[str, int]) -> None:
        self.vocab = vocab
        self.bos_token_id = vocab["<bos>"]
        self.eos_token_id = vocab["<eos>"]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = [self.bos_token_id] if add_special_tokens else []
        # Split keeping leading space attached to word like BPE (Ġword)
        i = 0
        while i < len(text):
            if text[i] == " ":
                j = i + 1
                while j < len(text) and text[j] != " ":
                    j += 1
                tok = text[i:j]
                ids.append(self.vocab.get(tok, self.vocab["<unk>"]))
                i = j
            else:
                j = i
                while j < len(text) and text[j] != " ":
                    j += 1
                tok = text[i:j]
                ids.append(self.vocab.get(tok, self.vocab["<unk>"]))
                i = j
        return ids


def _make_biased_tiny_lm(
    vocab: dict[str, int],
    transitions: dict[int, int] | None = None,
    default_boost_id: int | None = None,
    boost_logit: float = 12.0,
) -> GPT2LMHeadModel:
    vocab_size = len(vocab)
    # n_embd == vocab_size * 2 so first half can act as clean residual / identity lookup
    n_embd = max(16, vocab_size)
    cfg = GPT2Config(
        vocab_size=vocab_size,
        n_positions=32,
        n_embd=n_embd,
        n_layer=1,
        n_head=1,
        bos_token_id=vocab["<bos>"],
        eos_token_id=vocab["<eos>"],
        tie_word_embeddings=False,
    )
    model = GPT2LMHeadModel(cfg)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        # Zero out position embeddings and attention/MLP so residual stream carries wte directly
        # Wait: GPT2 applies ln_f (LayerNorm) before lm_head. Zeroing ln_f.weight makes output == ln_f.bias!
        # To make it token-dependent through LayerNorm: set wte[tok] = e_tok (centered), ln_f.weight = 1,
        # and lm_head.weight[next_tok, :] = boost * wte[tok]!
        model.transformer.wte.weight.zero_()
        for tid in range(vocab_size):
            vec = torch.full((n_embd,), -1.0 / n_embd)
            vec[tid] = 1.0 - 1.0 / n_embd
            model.transformer.wte.weight[tid] = vec
        model.transformer.ln_f.weight.fill_(1.0)
        model.transformer.ln_f.bias.zero_()
        model.lm_head.weight.zero_()

        if transitions:
            for src_id, dst_id in transitions.items():
                # Dot product with normalized wte[src_id] selects dst_id
                model.lm_head.weight[dst_id] += boost_logit * model.transformer.wte.weight[src_id]
        if default_boost_id is not None:
            model.transformer.ln_f.bias.fill_(1.0)
            model.lm_head.weight[default_boost_id] += boost_logit / n_embd
    model.eval()
    return model


def _sample_record(o_old: str = "New York") -> FactRecord:
    return FactRecord(
        fact_id="cf_1",
        source="counterfact",
        subject="Empire State",
        relation="P131",
        prompt="The Empire State is in",
        paraphrase_prompts=["You can find the Empire State in"],
        o_old=o_old,
        o_new="Tokyo",
        locality_prompt="The Louvre is in",
        locality_target="Paris",
    )


def test_compute_kconf_multitoken_leading_space_high_and_low() -> None:
    vocab = {
        "<bos>": 0,
        "<eos>": 1,
        "<unk>": 2,
        "The": 3,
        " Empire": 4,
        " State": 5,
        " is": 6,
        " in": 7,
        "You": 8,
        " can": 9,
        " find": 10,
        " the": 11,
        " New": 12,
        " York": 13,
        "New": 14,
        " Tokyo": 15,
    }
    tokenizer = _SpaceAwareDummyTokenizer(vocab)

    # Autoregressive transitions: " in" (7) -> " New" (12), and " New" (12) -> " York" (13)
    # Bare "New" (14) is never boosted.
    high_model = _make_biased_tiny_lm(
        vocab,
        transitions={vocab[" in"]: vocab[" New"], vocab[" New"]: vocab[" York"]},
        boost_logit=12.0,
    )
    rec = _sample_record(o_old="New York")

    kconf_high = compute_kconf(high_model, tokenizer, rec, device="cpu")
    assert 0.85 < kconf_high <= 1.0

    # Low confidence model boosts unrelated token " Tokyo" (15)
    low_model = _make_biased_tiny_lm(
        vocab,
        transitions={vocab[" in"]: vocab[" Tokyo"], vocab[" New"]: vocab[" Tokyo"]},
        boost_logit=12.0,
    )
    kconf_low = compute_kconf(low_model, tokenizer, rec, device="cpu")
    assert 0.0 <= kconf_low < 0.1


def test_score_candidate_pool_assigns_model_specific_kconf() -> None:
    vocab = {
        "<bos>": 0,
        "<eos>": 1,
        "<unk>": 2,
        "The": 3,
        " Empire": 4,
        " State": 5,
        " is": 6,
        " in": 7,
        "You": 8,
        " can": 9,
        " find": 10,
        " the": 11,
        " New": 12,
        " York": 13,
        " Tokyo": 14,
    }
    tokenizer = _SpaceAwareDummyTokenizer(vocab)
    model = _make_biased_tiny_lm(
        vocab,
        transitions={vocab[" in"]: vocab[" New"], vocab[" New"]: vocab[" York"]},
        boost_logit=12.0,
    )
    records = [_sample_record(o_old="New York")]

    scored_llama = score_candidate_pool(
        records, model=model, tokenizer=tokenizer, model_key="llama3_8b", device="cpu"
    )
    assert scored_llama[0].k_conf_llama3 is not None
    assert scored_llama[0].k_conf_llama3 > 0.85
    assert scored_llama[0].k_conf_qwen25 is None

    scored_both = score_candidate_pool(
        scored_llama, model=model, tokenizer=tokenizer, model_key="qwen25_7b", device="cpu"
    )
    assert scored_both[0].k_conf_llama3 is not None
    assert scored_both[0].k_conf_qwen25 is not None
    assert scored_both[0].k_conf_qwen25 > 0.85
