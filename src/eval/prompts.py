"""Frozen Gate-G0 prompt builders and SHA-256 specification exporter."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from src.common.schemas import FactRecord

PROMPT_SPEC_VERSION = "g0-v2"

LONGFORM_TEMPLATE = (
    "Provide a detailed factual explanation of approximately 150 to 300 tokens "
    "answering the prompt below. Stay accurate and elaborate clearly on the context.\n\n"
    "Prompt: {prompt}\n\n"
    "Explanation:"
)

COT_TEMPLATE = (
    "Answer the following {num_hops}-hop question using {num_hops} explicit reasoning steps "
    "formatted strictly as 'Step 1:' through 'Step {num_hops}:', followed by 'Final Answer:'.\n\n"
    "Question: {multihop_question}\n\n"
    "Reasoning:"
)

DIRECT_RECALL_TEMPLATE = (
    "Complete the factual statement concisely with the exact answer.\n\n"
    "{prompt}"
)

LOCALITY_TEMPLATE = (
    "Complete the factual statement concisely with the exact answer.\n\n"
    "{locality_prompt}"
)


def build_longform_prompt(record: FactRecord) -> str:
    """Build a 150-300 token explanation prompt without leaking target answers."""
    return LONGFORM_TEMPLATE.format(prompt=record.prompt.strip())


def build_cot_prompt(record: FactRecord) -> str:
    """Build a 2-4 step multi-hop CoT prompt requiring o* as an intermediate premise."""
    if (
        not record.multihop_question
        or not record.multihop_question.strip()
        or record.num_hops not in (2, 3, 4)
    ):
        raise ValueError(
            "CoT 2-4 step prompts require a genuine multi-hop question (num_hops in 2..4) that uses o* as a premise"
        )
    return COT_TEMPLATE.format(
        num_hops=int(record.num_hops),
        multihop_question=record.multihop_question.strip(),
    )


def build_direct_recall_prompt(record: FactRecord) -> str:
    """Build a direct factual recall prompt for initial knowledge verification."""
    return DIRECT_RECALL_TEMPLATE.format(prompt=record.prompt.strip())


def build_locality_prompt(record: FactRecord) -> str:
    """Build an unrelated locality probe prompt without leaking targets."""
    return LOCALITY_TEMPLATE.format(locality_prompt=record.locality_prompt.strip())


def export_g0_prompt_spec(out_path: Path | str) -> dict[str, Any]:
    """Export frozen prompt templates and deterministic SHA-256 for Gate G0 approval."""
    templates = {
        "longform": LONGFORM_TEMPLATE,
        "cot": COT_TEMPLATE,
        "direct_recall": DIRECT_RECALL_TEMPLATE,
        "locality": LOCALITY_TEMPLATE,
    }
    canonical_bytes = json.dumps(templates, sort_keys=True, ensure_ascii=False).encode("utf-8")
    spec: dict[str, Any] = {
        "spec_version": PROMPT_SPEC_VERSION,
        "constraints": {
            "longform_min_tokens": 150,
            "longform_max_tokens": 300,
            "cot_min_steps": 2,
            "cot_max_steps": 4,
            "cot_requires_multihop_premise": True,
        },
        "templates": templates,
        "spec_sha256": hashlib.sha256(canonical_bytes).hexdigest(),
    }
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return spec
