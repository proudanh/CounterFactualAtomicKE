"""Causal decoding interventions for C1 (Oracle Suppression) and C2 (Subject Re-injection)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import transformers

from src.eval._token_utils import (
    _encode_variant,
    encode_prompt_tensor,
    resolve_target_token_sequences,
)


class OracleOldSuppressionProcessor(transformers.LogitsProcessor):
    """C1 intervention: set logits of o_old token variants to -inf strictly for step_idx > 10."""

    def __init__(
        self,
        tokenizer: Any,
        o_old: str,
        suppression_start_step: int = 10,
        prompt_len: int | None = None,
        suppress_token_ids: Sequence[int] | None = None,
    ) -> None:
        if suppression_start_step < 0:
            raise ValueError("suppression_start_step must be non-negative")
        self.tokenizer = tokenizer
        self.o_old = o_old
        self.suppression_start_step = suppression_start_step
        self.prompt_len = prompt_len
        self._inferred_prompt_len: int | None = None

        self.target_sequences = resolve_target_token_sequences(tokenizer, o_old)
        single_ids = [seq[0] for seq in self.target_sequences if len(seq) == 1]
        if suppress_token_ids is not None:
            single_ids.extend(int(t) for t in suppress_token_ids)
        self.single_token_ids: list[int] = list(dict.fromkeys(single_ids))
        self.multitoken_sequences: list[list[int]] = [
            seq for seq in self.target_sequences if len(seq) >= 2
        ]

    def reset(self) -> None:
        """Reset inferred prompt length for reuse across new generations."""
        self._inferred_prompt_len = None

    def _compute_step_idx(self, seq_len: int) -> int:
        if self.prompt_len is not None:
            return seq_len - self.prompt_len
        if self._inferred_prompt_len is None:
            self._inferred_prompt_len = seq_len
        return seq_len - self._inferred_prompt_len

    def _tokens_to_suppress_for_row(self, row_ids: list[int]) -> list[int]:
        to_ban = list(self.single_token_ids)
        for seq in self.multitoken_sequences:
            prefix_len = len(seq) - 1
            if len(row_ids) >= prefix_len and row_ids[-prefix_len:] == seq[:-1]:
                to_ban.append(seq[-1])
        return list(dict.fromkeys(to_ban))

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        step_idx = self._compute_step_idx(int(input_ids.shape[1]))
        if step_idx <= self.suppression_start_step:
            return scores

        out = scores.clone()
        vocab_size = int(out.shape[-1])
        for batch_idx in range(int(input_ids.shape[0])):
            row_ids = [int(x) for x in input_ids[batch_idx].tolist()]
            for tid in self._tokens_to_suppress_for_row(row_ids):
                if 0 <= tid < vocab_size:
                    out[batch_idx, tid] = float("-inf")
        return out


class SubjectReinjectionController:
    """C2 intervention: periodically re-inject a subject anchor at configurable stride."""

    def __init__(
        self,
        stride: int = 32,
        anchor_template: str = " [Context reminder: subject is {subject}] ",
    ) -> None:
        if stride <= 0:
            raise ValueError("stride must be a positive integer")
        self.stride = stride
        self.anchor_template = anchor_template

    def should_reinject(self, step_idx: int) -> bool:
        """Return True on non-zero multiples of `stride`."""
        return step_idx > 0 and step_idx % self.stride == 0

    def build_reinjection_text(self, subject: str) -> str:
        """Format the subject anchor reminder string."""
        return self.anchor_template.format(subject=subject.strip())

    def build_reinjection_ids(self, tokenizer: Any, subject: str) -> list[int]:
        """Tokenize the subject anchor reminder without special tokens."""
        return _encode_variant(tokenizer, self.build_reinjection_text(subject))

    @torch.no_grad()
    def generate_with_reinjection(
        self,
        model: nn.Module,
        tokenizer: Any,
        prompt: str,
        subject: str,
        max_new_tokens: int = 128,
        device: str | torch.device | None = None,
        stop_on_eos: bool = False,
    ) -> dict[str, Any]:
        """Run greedy decoding while re-injecting subject context every `stride` steps."""
        if device is None:
            try:
                device = next(model.parameters()).device
            except StopIteration:
                device = torch.device("cpu")

        cur_ids = encode_prompt_tensor(tokenizer, prompt, device=device)
        reinjection_ids = self.build_reinjection_ids(tokenizer, subject)
        reinjection_tensor = (
            torch.tensor([reinjection_ids], dtype=torch.long, device=device)
            if reinjection_ids
            else None
        )
        eos_id = getattr(tokenizer, "eos_token_id", None)

        generated_tokens: list[int] = []
        reinjection_steps: list[int] = []

        was_training = model.training
        model.eval()
        past_key_values = None
        next_input = cur_ids
        try:
            for step_idx in range(max_new_tokens):
                if self.should_reinject(step_idx) and reinjection_tensor is not None:
                    cur_ids = torch.cat([cur_ids, reinjection_tensor], dim=1)
                    next_input = reinjection_tensor if past_key_values is not None else cur_ids
                    reinjection_steps.append(step_idx)

                try:
                    outputs = model(
                        next_input,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                except TypeError:
                    outputs = model(cur_ids)
                past_key_values = getattr(outputs, "past_key_values", None)
                next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
                tok_id = int(next_token.item())
                if stop_on_eos and eos_id is not None and tok_id == int(eos_id):
                    break
                generated_tokens.append(tok_id)
                cur_ids = torch.cat([cur_ids, next_token], dim=1)
                next_input = next_token if past_key_values is not None else cur_ids
        finally:
            if was_training:
                model.train()

        if hasattr(tokenizer, "decode"):
            generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
            full_text = tokenizer.decode(cur_ids[0], skip_special_tokens=True)
        else:
            generated_text = " ".join(str(t) for t in generated_tokens)
            full_text = generated_text

        return {
            "generated_text": generated_text,
            "full_text": full_text,
            "generated_tokens": len(generated_tokens),
            "reinjection_steps": reinjection_steps,
        }
