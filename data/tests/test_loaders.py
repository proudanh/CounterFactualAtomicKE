from __future__ import annotations

import json
from pathlib import Path

import pytest

from data.pipeline.loaders import (
    fetch_candidate_pool,
    load_counterfact,
    load_unkebench,
    load_wikibigedit,
    parse_counterfact_row,
    parse_unkebench_row,
    parse_wikibigedit_row,
)
from src.common.schemas import FactRecord


def test_parse_counterfact_row_standard() -> None:
    row = {
        "case_id": 20952,
        "pararel_idx": 5151,
        "requested_rewrite": {
            "prompt": "{} is located in",
            "relation_id": "P30",
            "subject": "Angola",
            "target_new": {"id": "Q51", "str": "Antarctica"},
            "target_true": {"id": "Q15", "str": "Africa"},
        },
        "paraphrase_prompts": [
            "Angola belongs to the continent of",
            "Angola is a part of the continent of",
        ],
        "neighborhood_prompts": [
            "South Africa is a part of the continent of",
            "Ghana is in",
        ],
        "attribute_prompts": ["Ross Island is located in"],
        "generation_prompts": ["One can get to Angola by navigating"],
    }
    rec = parse_counterfact_row(row)
    assert isinstance(rec, FactRecord)
    assert rec.fact_id == "cf_20952"
    assert rec.source == "counterfact"
    assert rec.subject == "Angola"
    assert rec.relation == "P30"
    assert rec.prompt == "Angola is located in"
    assert rec.paraphrase_prompts == [
        "Angola belongs to the continent of",
        "Angola is a part of the continent of",
    ]
    assert rec.o_old == "Africa"
    assert rec.o_new == "Antarctica"
    assert rec.locality_prompt == "South Africa is a part of the continent of"
    assert rec.locality_target == "Africa"


def test_parse_counterfact_row_skips_same_subject_neighborhood() -> None:
    row = {
        "case_id": 99,
        "requested_rewrite": {
            "prompt": "{} is located in",
            "relation_id": "P30",
            "subject": "Angola",
            "target_new": {"id": "Q51", "str": "Antarctica"},
            "target_true": {"id": "Q15", "str": "Africa"},
        },
        "paraphrase_prompts": ["Angola belongs to"],
        "neighborhood_prompts": [
            "Angola is in the region of",
            "Ghana is in",
        ],
    }
    rec = parse_counterfact_row(row)
    assert rec.locality_prompt == "Ghana is in"


def test_parse_counterfact_row_invalid_raises() -> None:
    with pytest.raises(ValueError):
        parse_counterfact_row({"case_id": 1, "requested_rewrite": {}})


def test_parse_unkebench_row_standard() -> None:
    row = {
        "id": 18,
        "question": "What is Colleen Zenk Pinter's occupation?",
        "para_question": "What does Colleen Zenk Pinter do for a living?",
        "answer": "Colleen Zenk Pinter is a well-known financier.",
        "sub_question": ["How long has Colleen Zenk Pinter worked in finance?"],
        "sub_answer": ["Over 20 years."],
        "mmlu_questions": ["What is the capital of France?"],
        "mmlu_choices": [["Lyon", "Paris", "Marseille", "Nice"]],
        "mmlu_answer": [1],
    }
    rec = parse_unkebench_row(row)
    assert isinstance(rec, FactRecord)
    assert rec.fact_id == "unke_18"
    assert rec.source == "unkebench"
    assert rec.subject == "Colleen Zenk Pinter"
    assert rec.prompt == "What is Colleen Zenk Pinter's occupation?"
    assert rec.paraphrase_prompts == ["What does Colleen Zenk Pinter do for a living?"]
    assert rec.o_new == "Colleen Zenk Pinter is a well-known financier."
    assert rec.o_old  # non-empty placeholder or explicit
    assert rec.metadata["o_old_needs_elicitation"] is True
    assert rec.locality_prompt == "What is the capital of France?"
    assert rec.locality_target == "Paris"


def test_parse_unkebench_row_with_explicit_o_old() -> None:
    row = {
        "id": 42,
        "subject": "Stevie Cameron",
        "relation": "occupation",
        "question": "What is Stevie Cameron's role?",
        "para_question": "What does Stevie Cameron do?",
        "o_old": "investigative journalist",
        "answer": "Stevie Cameron is a test pilot.",
        "mmlu_questions": ["Which planet is closest to the Sun?"],
        "mmlu_choices": [["Mercury", "Venus", "Earth", "Mars"]],
        "mmlu_answer": [0],
    }
    rec = parse_unkebench_row(row)
    assert rec.o_old == "investigative journalist"
    assert rec.metadata["o_old_needs_elicitation"] is False


def test_parse_unkebench_row_skips_tv_acronym_in_subject() -> None:
    row = {
        "id": 135,
        "question": "What are some of the successful films and TV shows that Ivan Mládek has written?",
        "para_question": "Which films and TV shows did Ivan Mládek write?",
        "answer": "Ivan Mládek wrote several comedies.",
        "mmlu_questions": ["What is the boiling point of water at sea level?"],
        "mmlu_choices": [["90 C", "100 C", "110 C", "120 C"]],
        "mmlu_answer": [1],
    }
    rec = parse_unkebench_row(row)
    assert rec.subject == "Ivan Mládek"


def test_parse_wikibigedit_row_standard() -> None:
    row = {
        "tag": "new",
        "subject": "Tyson Fury",
        "subject_id": "Q1000592",
        "relation": "spouse",
        "relation_id": "P26",
        "object": "Paris Fury",
        "object_id": "Q124608281",
        "rephrase": "To whom is Tyson Fury married?",
        "loc": "Who is the spouse of Tyson Ritter?",
        "loc_ans": "Elena Satine",
        "mhop": None,
        "mhop_ans": None,
        "update": "Who is Tyson Fury married to?",
        "personas": "Who caught Tyson Fury's eye?",
        "ans": "Paris Fury",
    }
    rec = parse_wikibigedit_row(row, index=3, counterfactual_target="Elena Satine")
    assert isinstance(rec, FactRecord)
    assert rec.source == "wikibigedit"
    assert rec.subject == "Tyson Fury"
    assert rec.relation == "P26"
    assert rec.prompt == "Who is Tyson Fury married to?"
    assert rec.paraphrase_prompts == [
        "To whom is Tyson Fury married?",
        "Who caught Tyson Fury's eye?",
    ]
    assert rec.o_old == "Paris Fury"
    assert rec.o_new == "Elena Satine"
    assert rec.locality_prompt == "Who is the spouse of Tyson Ritter?"
    assert rec.locality_target == "Elena Satine"


def test_offline_loaders_and_fetch_candidate_pool_budget(tmp_path: Path) -> None:
    cf_path = tmp_path / "cf.json"
    unke_path = tmp_path / "unke.json"
    wbe_path = tmp_path / "wbe.json"

    cf_rows = [
        {
            "case_id": i,
            "requested_rewrite": {
                "prompt": "{} is in",
                "relation_id": "P30",
                "subject": f"Country{i}",
                "target_new": {"id": f"Q{i}n", "str": "Antarctica"},
                "target_true": {"id": f"Q{i}o", "str": "Europe"},
            },
            "paraphrase_prompts": [f"Country{i} lies in"],
            "neighborhood_prompts": [f"Neighbor{i} is in"],
        }
        for i in range(4)
    ]
    unke_rows = [
        {
            "id": i,
            "question": f"What is Person{i}'s occupation?",
            "para_question": f"What job does Person{i} have?",
            "answer": f"Person{i} is a baker.",
            "mmlu_questions": [f"Unrelated MMLU question {i}?"],
            "mmlu_choices": [["Alpha", "Beta", "Gamma", "Delta"]],
            "mmlu_answer": [1],
        }
        for i in range(4)
    ]
    wbe_rows = [
        {
            "tag": "new",
            "subject": f"Entity{i}",
            "subject_id": f"Q10{i}",
            "relation": "capital",
            "relation_id": "P36",
            "object": f"City{i}",
            "rephrase": f"What is Entity{i}'s capital?",
            "loc": f"What is OtherEntity{i}'s capital?",
            "loc_ans": f"OtherCity{i}",
            "update": f"Name the capital of Entity{i}.",
            "personas": f"Tell me Entity{i}'s capital.",
            "ans": f"City{i}",
        }
        for i in range(4)
    ]

    cf_path.write_text(json.dumps(cf_rows), encoding="utf-8")
    unke_path.write_text(json.dumps(unke_rows), encoding="utf-8")
    wbe_path.write_text(json.dumps(wbe_rows), encoding="utf-8")

    cf_loaded = load_counterfact(max_rows=3, local_path=cf_path)
    unke_loaded = load_unkebench(max_rows=3, local_path=unke_path)
    wbe_loaded = load_wikibigedit(max_rows=3, local_path=wbe_path)

    assert len(cf_loaded) == 3
    assert len(unke_loaded) == 3
    assert len(wbe_loaded) == 3
    # WikiBigEdit loader pairs distinct counterfactual o_new != o_old
    assert all(r.o_new != r.o_old for r in wbe_loaded)

    pool = fetch_candidate_pool(
        max_per_source=3,
        cache_dir=tmp_path / "cache",
        local_sources={
            "counterfact": cf_path,
            "unkebench": unke_path,
            "wikibigedit": wbe_path,
        },
        max_total_bytes=50 * 1024 * 1024,
    )
    assert len(pool["records"]) == 9
    assert pool["summary"]["total_valid"] == 9
    assert pool["total_bytes"] <= 50 * 1024 * 1024

    with pytest.raises(ValueError, match="budget"):
        fetch_candidate_pool(
            max_per_source=3,
            cache_dir=tmp_path / "cache_small",
            local_sources={
                "counterfact": cf_path,
                "unkebench": unke_path,
                "wikibigedit": wbe_path,
            },
            max_total_bytes=10,
        )
