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


class ResidualAttractorSteeringContext:
    """Context manager applying late-layer residual steering for ``step > start_step``."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        o_old: str,
        o_new: str,
        layers: Sequence[int] = (22, 23, 24, 25),
        start_step: int = 5,
        alpha_old: float = 1.0,
        beta_new: float = 0.0,
        custom_dirs: dict[int, torch.Tensor] | None = None,
    ) -> None:
        self.model = model
        self.layers = [int(x) for x in layers]
        self.start_step = int(start_step)
        self.alpha_old = float(alpha_old)
        self.beta_new = float(beta_new)
        self.custom_dirs = {
            int(k): v.detach().float() / v.detach().float().norm().clamp(min=1e-8)
            for k, v in custom_dirs.items()
        } if custom_dirs is not None else None
        self._handles: list[Any] = []
        self._step = -1

        lm_head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else model.lm_head
        w = lm_head.weight

        def _dir_for(text: str) -> torch.Tensor | None:
            clean = text.strip()
            if not clean:
                return None
            ids = tokenizer.encode(" " + clean, add_special_tokens=False)
            if not ids:
                ids = tokenizer.encode(clean, add_special_tokens=False)
            if not ids:
                return None
            vec = w[int(ids[0])].detach().float().clone()
            return vec / vec.norm().clamp(min=1e-8)

        self.u_old = _dir_for(o_old)
        self.u_new = _dir_for(o_new)

    def __enter__(self) -> ResidualAttractorSteeringContext:
        first_layer = self.layers[0] if self.layers else -1
        layer_list = self.model.model.layers

        for layer_idx in self.layers:
            mod = layer_list[layer_idx]

            def _make_hook(lyr: int, is_first: bool):
                def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
                    hs = out[0] if isinstance(out, tuple) else out
                    if is_first:
                        if hs.shape[1] > 1:
                            self._step = 0
                        else:
                            self._step += 1
                    if self._step <= self.start_step:
                        return out
                    h_last = hs[:, -1, :].float()
                    erase_vec = (
                        self.custom_dirs[lyr]
                        if self.custom_dirs is not None and lyr in self.custom_dirs
                        else self.u_old
                    )
                    if erase_vec is not None and self.alpha_old != 0.0:
                        u_o = erase_vec.to(device=h_last.device, dtype=torch.float32)
                        proj = torch.clamp((h_last * u_o).sum(dim=-1, keepdim=True), min=0.0)
                        h_last = h_last - self.alpha_old * proj * u_o
                    if self.u_new is not None and self.beta_new != 0.0:
                        u_n = self.u_new.to(device=h_last.device, dtype=torch.float32)
                        h_norm = h_last.norm(dim=-1, keepdim=True)
                        h_last = h_last + (self.beta_new * h_norm) * u_n
                    hs_mod = hs.clone()
                    hs_mod[:, -1, :] = h_last.to(dtype=hs.dtype)
                    if isinstance(out, tuple):
                        return (hs_mod, *out[1:])
                    return hs_mod

                return _hook

            self._handles.append(mod.register_forward_hook(_make_hook(layer_idx, layer_idx == first_layer)))
        return self

    def __exit__(self, *_args: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
