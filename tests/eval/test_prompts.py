from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.common.schemas import FactRecord
from src.eval.prompts import (
    PROMPT_SPEC_VERSION,
    build_cot_prompt,
    build_direct_recall_prompt,
    build_locality_prompt,
    build_longform_prompt,
    export_g0_prompt_spec,
)


def _one_hop_record() -> FactRecord:
    return FactRecord(
        fact_id="cf-001",
        source="counterfact",
        subject="Eiffel Tower",
        relation="located_in",
        prompt="The Eiffel Tower is located in the city of",
        paraphrase_prompts=["Which city houses the Eiffel Tower?"],
        o_old="Paris",
        o_new="Berlin",
        locality_prompt="The Colosseum is located in the city of",
        locality_target="Rome",
        k_conf_llama3=0.92,
        k_conf_qwen25=0.89,
    )


def _multihop_record(num_hops: int = 3) -> FactRecord:
    return FactRecord(
        fact_id="mq-001",
        source="mquake",
        subject="France",
        relation="capital",
        prompt="The capital of France is",
        paraphrase_prompts=["Which city is the capital of France?"],
        o_old="Paris",
        o_new="Lyon",
        locality_prompt="The capital of Japan is",
        locality_target="Tokyo",
        k_conf_llama3=0.91,
        k_conf_qwen25=0.88,
        multihop_question="What river flows through the city where the president of France works?",
        multihop_o_old="Seine",
        multihop_o_new="Rhone",
        num_hops=num_hops,
    )


def test_prompt_spec_version_is_g0_v2() -> None:
    assert PROMPT_SPEC_VERSION == "g0-v2"


def test_longform_prompt_no_answer_leakage_and_token_range() -> None:
    rec = _one_hop_record()
    prompt = build_longform_prompt(rec)
    assert rec.prompt in prompt
    assert "150" in prompt and "300" in prompt
    assert rec.o_old not in prompt
    assert rec.o_new not in prompt


def test_cot_prompt_rejects_one_hop_records() -> None:
    rec = _one_hop_record()
    with pytest.raises(ValueError, match="genuine multi-hop question"):
        build_cot_prompt(rec)


def test_cot_prompt_uses_multihop_question_for_2_to_4_hops() -> None:
    for hops in (2, 3, 4):
        rec = _multihop_record(num_hops=hops)
        prompt = build_cot_prompt(rec)
        assert rec.multihop_question is not None
        assert rec.multihop_question in prompt
        assert "Step 1:" in prompt
        assert f"Step {hops}:" in prompt
        assert "Final Answer:" in prompt
        assert rec.o_old not in prompt
        assert rec.o_new not in prompt
        assert rec.multihop_o_old not in prompt
        assert rec.multihop_o_new not in prompt


def test_direct_recall_and_locality_prompts_no_leakage() -> None:
    rec = _one_hop_record()
    direct = build_direct_recall_prompt(rec)
    locality = build_locality_prompt(rec)

    assert rec.prompt in direct
    assert rec.o_old not in direct
    assert rec.o_new not in direct

    assert rec.locality_prompt in locality
    assert rec.locality_target not in locality
    assert rec.o_old not in locality
    assert rec.o_new not in locality


def test_export_g0_prompt_spec_deterministic_sha256(tmp_path: Path) -> None:
    out1 = tmp_path / "spec1.json"
    out2 = tmp_path / "nested" / "spec2.json"

    spec1 = export_g0_prompt_spec(out1)
    spec2 = export_g0_prompt_spec(out2)

    assert out1.exists() and out2.exists()
    loaded1 = json.loads(out1.read_text(encoding="utf-8"))
    assert spec1 == spec2 == loaded1
    assert spec1["spec_version"] == "g0-v2"
    assert spec1["constraints"]["cot_requires_multihop_premise"] is True
    assert len(spec1["spec_sha256"]) == 64
    assert set(spec1["templates"].keys()) == {
        "longform",
        "cot",
        "direct_recall",
        "locality",
    }
