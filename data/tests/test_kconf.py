from __future__ import annotations

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from data.pipeline.kconf import (
    compute_kconf,
    compute_token_prob_confidence,
    compute_track_kconf,
    score_candidate_pool,
)
from src.common.schemas import FactRecord


class _SpaceAwareDummyTokenizer:
    """Minimal BPE-like tokenizer distinguishing leading-space vs bare tokens."""

    def __init__(self, vocab: dict[str, int]) -> None:
        self.vocab = vocab
        self.id_to_tok = {v: k for k, v in vocab.items()}
        self.bos_token_id = vocab["<bos>"]
        self.eos_token_id = vocab["<eos>"]
        self.pad_token_id = vocab["<eos>"]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = [self.bos_token_id] if add_special_tokens else []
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

    def decode(self, token_ids: list[int] | torch.Tensor, skip_special_tokens: bool = True) -> str:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        specials = {self.bos_token_id, self.eos_token_id, self.vocab["<unk>"]}
        parts: list[str] = []
        for tid in token_ids:
            if skip_special_tokens and tid in specials:
                continue
            parts.append(self.id_to_tok.get(int(tid), ""))
        return "".join(parts)


def _make_biased_tiny_lm(
    vocab: dict[str, int],
    transitions: dict[int, int] | None = None,
    boost_logit: float = 12.0,
) -> GPT2LMHeadModel:
    vocab_size = len(vocab)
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
                model.lm_head.weight[dst_id] += boost_logit * model.transformer.wte.weight[src_id]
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


def test_track_kconf_and_token_prob_confidence_fairness_one_vs_multitoken() -> None:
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
        " Paris": 16,
        " not": 17,
    }
    tokenizer = _SpaceAwareDummyTokenizer(vocab)

    multi_model = _make_biased_tiny_lm(
        vocab,
        transitions={
            vocab[" in"]: vocab[" New"],
            vocab[" New"]: vocab[" York"],
            vocab[" York"]: vocab["<eos>"],
        },
        boost_logit=14.0,
    )
    rec_multi = _sample_record(o_old="New York")

    track_multi = compute_track_kconf(
        multi_model, tokenizer, rec_multi, num_samples=5, temperature=0.3, max_new_tokens=4, device="cpu"
    )
    routed_multi = compute_kconf(
        multi_model, tokenizer, rec_multi, num_samples=5, temperature=0.3, max_new_tokens=4, device="cpu"
    )
    tokprob_multi = compute_token_prob_confidence(multi_model, tokenizer, rec_multi, device="cpu")
    assert track_multi == routed_multi
    assert track_multi >= 0.8
    assert tokprob_multi > 0.85

    single_model = _make_biased_tiny_lm(
        vocab,
        transitions={vocab[" in"]: vocab[" Paris"], vocab[" Paris"]: vocab["<eos>"]},
        boost_logit=14.0,
    )
    rec_single = _sample_record(o_old="Paris")
    track_single = compute_track_kconf(
        single_model, tokenizer, rec_single, num_samples=5, temperature=0.3, max_new_tokens=4, device="cpu"
    )
    tokprob_single = compute_token_prob_confidence(single_model, tokenizer, rec_single, device="cpu")
    assert track_single >= 0.8
    assert tokprob_single > 0.85
    assert abs(track_multi - track_single) <= 0.2

    negated_model = _make_biased_tiny_lm(
        vocab,
        transitions={
            vocab[" in"]: vocab[" not"],
            vocab[" not"]: vocab[" New"],
            vocab[" New"]: vocab[" York"],
            vocab[" York"]: vocab["<eos>"],
        },
        boost_logit=14.0,
    )
    track_neg = compute_track_kconf(
        negated_model, tokenizer, rec_multi, num_samples=5, temperature=0.3, max_new_tokens=5, device="cpu"
    )
    assert track_neg == 0.0

    low_model = _make_biased_tiny_lm(
        vocab,
        transitions={vocab[" in"]: vocab[" Tokyo"], vocab[" Tokyo"]: vocab["<eos>"]},
        boost_logit=14.0,
    )
    assert compute_track_kconf(low_model, tokenizer, rec_multi, num_samples=4, temperature=0.3, max_new_tokens=4) < 0.1
    assert compute_token_prob_confidence(low_model, tokenizer, rec_multi, device="cpu") < 0.1


def test_score_candidate_pool_populates_track_kconf_and_token_prob_conf() -> None:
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
        transitions={
            vocab[" in"]: vocab[" New"],
            vocab[" New"]: vocab[" York"],
            vocab[" York"]: vocab["<eos>"],
        },
        boost_logit=14.0,
    )
    records = [_sample_record(o_old="New York")]

    scored_llama = score_candidate_pool(
        records, model=model, tokenizer=tokenizer, model_key="llama3_8b", device="cpu", num_samples=3, temperature=0.2, max_new_tokens=4
    )
    assert scored_llama[0].k_conf_llama3 is not None and scored_llama[0].k_conf_llama3 >= 0.8
    assert scored_llama[0].token_prob_conf_llama3 is not None and scored_llama[0].token_prob_conf_llama3 > 0.85
    assert scored_llama[0].k_conf_qwen25 is None

    scored_both = score_candidate_pool(
        scored_llama, model=model, tokenizer=tokenizer, model_key="qwen25_7b", device="cpu", num_samples=3, temperature=0.2, max_new_tokens=4
    )
    assert scored_both[0].k_conf_llama3 is not None
    assert scored_both[0].k_conf_qwen25 is not None and scored_both[0].k_conf_qwen25 >= 0.8
    assert scored_both[0].token_prob_conf_qwen25 is not None and scored_both[0].token_prob_conf_qwen25 > 0.85
