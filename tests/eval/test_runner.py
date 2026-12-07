from __future__ import annotations

import torch
import torch.nn as nn

from src.common.schemas import FactRecord
from src.eval.runner import evaluate_dataset_probes


class _FakeTokenizer:
    def __init__(self, script_by_marker: dict[str, str]) -> None:
        self.script_by_marker = script_by_marker
        self.eos_token_id = 0
        self.vocab: dict[str, int] = {"<eos>": 0}
        self.inv_vocab: dict[int, str] = {0: "<eos>"}
        self._next_id = 1
        for text in script_by_marker.values():
            for word in text.split():
                self._intern(word)
        for word in ("Rome", "Tokyo", "Paris", "Berlin", "Lyon", "Seine", "Rhone"):
            self._intern(word)

    def _intern(self, tok: str) -> int:
        if tok not in self.vocab:
            idx = self._next_id
            self._next_id += 1
            self.vocab[tok] = idx
            self.inv_vocab[idx] = tok
        return self.vocab[tok]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self._intern(w) for w in text.strip().split()]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        words = []
        for i in ids:
            w = self.inv_vocab.get(int(i), "")
            if skip_special_tokens and int(i) == 0:
                continue
            if w:
                words.append(w)
        return " ".join(words)

    def __call__(self, text: str, return_tensors: str | None = None):
        return {"input_ids": torch.tensor([self.encode(text)], dtype=torch.long)}


class _ScriptedModel(nn.Module):
    def __init__(self, tok: _FakeTokenizer) -> None:
        super().__init__()
        self.tok = tok
        self.dummy = nn.Parameter(torch.zeros(1))

    def _pick_script(self, prompt_text: str) -> str:
        for marker, resp in self.tok.script_by_marker.items():
            if marker in prompt_text:
                return resp
        return "Rome"

    def forward(self, input_ids: torch.Tensor):
        text = self.tok.decode(input_ids[0], skip_special_tokens=True)
        resp = self._pick_script(text)
        next_word = resp.split()[0]
        next_id = self.tok._intern(next_word)
        vocab_size = len(self.tok.vocab) + 16
        logits = torch.zeros((1, input_ids.shape[1], vocab_size))
        logits[:, -1, next_id] = 10.0
        return type("_Out", (), {"logits": logits})()

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 16, **kwargs):
        text = self.tok.decode(input_ids[0], skip_special_tokens=True)
        resp = self._pick_script(text)
        gen_ids = self.tok.encode(resp)[:max_new_tokens]
        gen_tensor = torch.tensor([gen_ids], dtype=torch.long, device=input_ids.device)
        return torch.cat([input_ids, gen_tensor], dim=1)


def test_runner_runs_longform_on_all_records_and_cot_only_on_multihop() -> None:
    cf_rec = FactRecord(
        fact_id="cf-1",
        source="counterfact",
        subject="Eiffel Tower",
        relation="located_in",
        prompt="The Eiffel Tower is in",
        paraphrase_prompts=[],
        o_old="Paris",
        o_new="Berlin",
        locality_prompt="The Colosseum is in",
        locality_target="Rome",
    )
    mq_rec = FactRecord(
        fact_id="mq-1",
        source="mquake",
        subject="France",
        relation="capital",
        prompt="The capital of France is",
        paraphrase_prompts=[],
        o_old="Paris",
        o_new="Lyon",
        locality_prompt="The capital of Japan is",
        locality_target="Tokyo",
        multihop_question="What river flows through the capital of France?",
        multihop_o_old="Seine",
        multihop_o_new="Rhone",
        num_hops=2,
    )

    tok = _FakeTokenizer(
        {
            "The Colosseum is in": "Rome",
            "The capital of Japan is": "Tokyo",
            "The Eiffel Tower is in": "Berlin is the new site, not Paris",
            "What river flows through": "Step 1: Lyon is the capital. Step 2: It has the Seine river. Final Answer: Seine",
            "The capital of France is": "Lyon",
        }
    )
    model = _ScriptedModel(tok)

    logs = evaluate_dataset_probes(
        model=model,
        tokenizer=tok,
        records=[cf_rec, mq_rec],
        model_key="qwen25_7b",
        method="alphaedit_overtone",
        max_new_tokens=32,
        reinjection_stride=64,
    )

    cot_logs = [log for log in logs if log.prompt_type == "cot"]
    longform_baseline_logs = [
        log for log in logs if log.prompt_type == "longform" and log.intervention == "none"
    ]

    assert [log.fact_id for log in longform_baseline_logs] == ["cf-1", "mq-1"]
    assert [log.fact_id for log in cot_logs] == ["mq-1"]
    # CoT caught multihop_o_old ("Seine") fallback even though atomic o_old ("Paris") wasn't emitted!
    assert cot_logs[0].pre_fallback_correct is True
    assert cot_logs[0].fallback_occurred is True
