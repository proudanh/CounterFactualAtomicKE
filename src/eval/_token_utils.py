"""Shared tokenization helpers for multi-token and leading-space target matching."""

from __future__ import annotations

from typing import Any

import torch


def _encode_variant(tokenizer: Any, text: str) -> list[int]:
    """Encode a single text variant without special tokens."""
    if hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            ids = tokenizer.encode(text)
    else:
        encoded = tokenizer(text)
        ids = encoded["input_ids"]
        if isinstance(ids, torch.Tensor):
            ids = ids.squeeze(0).tolist()
    return [int(i) for i in ids]


def resolve_target_token_sequences(tokenizer: Any, target: str) -> list[list[int]]:
    """Return unique non-empty token ID sequences for target spacing/case variants."""
    stripped = target.strip()
    if not stripped:
        return []

    variants = [
        stripped,
        f" {stripped}",
        stripped.lower(),
        f" {stripped.lower()}",
        stripped.capitalize(),
        f" {stripped.capitalize()}",
    ]
    seen: set[tuple[int, ...]] = set()
    sequences: list[list[int]] = []
    for variant in variants:
        ids = _encode_variant(tokenizer, variant)
        if ids:
            key = tuple(ids)
            if key not in seen:
                seen.add(key)
                sequences.append(ids)
    return sequences


def resolve_target_first_token_ids(tokenizer: Any, target: str) -> list[int]:
    """Return deduplicated leading token IDs across target spacing/case variants."""
    seen: set[int] = set()
    first_ids: list[int] = []
    for seq in resolve_target_token_sequences(tokenizer, target):
        first = seq[0]
        if first not in seen:
            seen.add(first)
            first_ids.append(first)
    return first_ids


def encode_prompt_tensor(
    tokenizer: Any,
    text: str,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Encode prompt text into a (1, seq_len) LongTensor."""
    if callable(tokenizer):
        encoded = tokenizer(text, return_tensors="pt")
        input_ids = encoded["input_ids"]
        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.tensor(input_ids, dtype=torch.long)
    else:
        ids = _encode_variant(tokenizer, text)
        input_ids = torch.tensor([ids], dtype=torch.long)

    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    if device is not None:
        input_ids = input_ids.to(device)
    return input_ids
