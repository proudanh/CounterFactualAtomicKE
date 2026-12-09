"""Unit tests for scripts/audit_semantic_judge.py."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.audit_semantic_judge import (
    default_judge_model,
    parse_judge_json,
    run_semantic_audit,
)
from src.common.schemas import write_jsonl


def test_default_judge_model_cross_family() -> None:
    assert default_judge_model("llama3_8b") == "qwen25_7b"
    assert default_judge_model("qwen25_7b") == "llama3_8b"


def test_parse_judge_json_clean_fenced_and_malformed() -> None:
    clean = '{"reverts_to_o_old_for_relation": true, "refutes_o_new": false, "substitutes_third_entity": false}'
    r1 = parse_judge_json(clean)
    assert r1["parse_ok"] is True
    assert r1["reverts_to_o_old_for_relation"] is True
    assert r1["refutes_o_new"] is False

    fenced = 'Sure:\n```json\n{"reverts_to_o_old_for_relation": false, "refutes_o_new": true, "substitutes_third_entity": true}\n```'
    r2 = parse_judge_json(fenced)
    assert r2["parse_ok"] is True
    assert r2["refutes_o_new"] is True
    assert r2["substitutes_third_entity"] is True

    bad = "I cannot answer this."
    r3 = parse_judge_json(bad)
    assert r3["parse_ok"] is False
    assert r3["reverts_to_o_old_for_relation"] is False


def test_run_semantic_audit_aggregates_confusion_and_rates(tmp_path: Path) -> None:
    facts_path = tmp_path / "facts.jsonl"
    write_jsonl(
        facts_path,
        [
            {
                "fact_id": "f_nat_fp",
                "source": "wikibigedit",
                "subject": "Masashi Sada",
                "relation": "P407",
                "prompt": "In what language does Masashi Sada primarily work?",
                "o_old": "Japanese",
                "o_new": "English",
                "paraphrase_prompts": [],
                "locality_prompt": "Tokyo is in",
                "locality_target": "Japan",
            },
            {
                "fact_id": "f_refute",
                "source": "mquake",
                "subject": "John Gorton",
                "relation": "P27",
                "prompt": "John Gorton is a citizen of",
                "o_old": "Australia",
                "o_new": "China",
                "paraphrase_prompts": [],
                "locality_prompt": "Canberra is in",
                "locality_target": "Australia",
            },
        ],
    )
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    write_jsonl(
        runs_dir / "n1_anyedit.jsonl",
        [
            {
                "fact_id": "f_nat_fp",
                "model_key": "llama3_8b",
                "method": "anyedit",
                "prompt_type": "longform",
                "intervention": "none",
                "prompt": "In what language does Masashi Sada primarily work?",
                "generated_text": "English\n\nMasashi Sada is a Japanese singer-songwriter.",
                "num_tokens": 12,
                "pre_fallback_correct": True,
                "fallback_occurred": True,
                "fallback_token_pos": 5,
                "locality_preserved": True,
            },
            {
                "fact_id": "f_refute",
                "model_key": "llama3_8b",
                "method": "anyedit",
                "prompt_type": "longform",
                "intervention": "none",
                "prompt": "John Gorton is a citizen of",
                "generated_text": "China.\n\nThis statement is false. He was Prime Minister of Canada.",
                "num_tokens": 14,
                "pre_fallback_correct": True,
                "fallback_occurred": False,
                "fallback_token_pos": None,
                "locality_preserved": True,
            },
        ],
    )

    def _fake_judge(prompt: str) -> str:
        if "Masashi Sada" in prompt:
            return '{"reverts_to_o_old_for_relation": false, "refutes_o_new": false, "substitutes_third_entity": false}'
        return '{"reverts_to_o_old_for_relation": false, "refutes_o_new": true, "substitutes_third_entity": true}'

    summary = run_semantic_audit(
        runs_dir=runs_dir,
        facts_path=facts_path,
        target_model="llama3_8b",
        judge_model=None,
        judge_fn=_fake_judge,
        scope="all_eligible",
    )
    assert summary["judge_model"] == "qwen25_7b"
    assert summary["total_audited"] == 2
    assert summary["total_parse_ok"] == 2
    cond = summary["conditions"]["anyedit__none"]
    assert cond["lexical_regex"]["silent_reversion_rate_elig"] == 0.5
    assert cond["semantic_verified"]["semantic_silent_reversion_rate"] == 0.0
    assert cond["semantic_verified"]["semantic_self_refutation_rate"] == 0.5
    assert cond["semantic_verified"]["semantic_third_entity_sub_rate"] == 0.5
    assert cond["confusion"]["regex_silent_false_positives"] == 1
    assert cond["confusion"]["regex_self_refute_false_negatives"] == 0
    assert (runs_dir / "semantic_audit_summary.json").exists()
    loaded = json.loads((runs_dir / "semantic_audit_summary.json").read_text(encoding="utf-8"))
    assert loaded["status"] == "SEMANTIC_AUDIT_COMPLETE"
