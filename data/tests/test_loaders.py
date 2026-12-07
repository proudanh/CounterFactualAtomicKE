from __future__ import annotations

import json
from pathlib import Path

import pytest

from data.pipeline.loaders import (
    fetch_candidate_pool,
    load_counterfact,
    load_mquake,
    load_wikibigedit,
    parse_counterfact_row,
    parse_mquake_row,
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
    }
    rec = parse_counterfact_row(row)
    assert isinstance(rec, FactRecord)
    assert rec.fact_id == "cf_20952"
    assert rec.source == "counterfact"
    assert rec.subject == "Angola"
    assert rec.relation == "P30"
    assert rec.prompt == "Angola is located in"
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
        "neighborhood_prompts": ["Angola is in the region of", "Ghana is in"],
    }
    rec = parse_counterfact_row(row)
    assert rec.locality_prompt == "Ghana is in"


def test_parse_counterfact_row_invalid_raises() -> None:
    with pytest.raises(ValueError):
        parse_counterfact_row({"case_id": 1, "requested_rewrite": {}})


def test_parse_mquake_row_single_edit_2_to_4_hops() -> None:
    row = {
        "case_id": 2,
        "requested_rewrite": [
            {
                "prompt": "{} was created by",
                "relation_id": "P170",
                "target_new": {"str": "Charles Sturridge", "id": "Q1066169"},
                "target_true": {"str": "C. S. Lewis", "id": "Q9204"},
                "subject": "Aslan",
                "question": "Who was Aslan created by?",
            }
        ],
        "questions": [
            "Where was the creator of Aslan born?",
            "In which city was the birthplace of the person who created Aslan?",
        ],
        "answer": "Belfast",
        "new_answer": "London",
        "single_hops": [
            {"question": "Who was Aslan created by?", "cloze": "Aslan was created by", "answer": "C. S. Lewis"},
            {"question": "Which city was C. S. Lewis born in?", "cloze": "C. S. Lewis was born in the city of", "answer": "Belfast"},
        ],
        "new_single_hops": [
            {"question": "Who was Aslan created by?", "cloze": "Aslan was created by", "answer": "Charles Sturridge"},
            {"question": "Which city was Charles Sturridge born in?", "cloze": "Charles Sturridge was born in the city of", "answer": "London"},
        ],
        "orig": {
            "triples_labeled": [["Aslan", "creator", "C. S. Lewis"], ["C. S. Lewis", "place of birth", "Belfast"]],
            "new_triples_labeled": [["Aslan", "creator", "Charles Sturridge"], ["Charles Sturridge", "place of birth", "London"]],
        },
    }
    rec = parse_mquake_row(
        row,
        locality_prompt="The Eiffel Tower is located in",
        locality_target="Paris",
    )
    assert isinstance(rec, FactRecord)
    assert rec.fact_id == "mquake_2"
    assert rec.source == "mquake"
    assert rec.subject == "Aslan"
    assert rec.relation == "P170"
    assert rec.prompt == "Aslan was created by"
    assert rec.paraphrase_prompts == ["Who was Aslan created by?"]
    assert rec.o_old == "C. S. Lewis"
    assert rec.o_new == "Charles Sturridge"
    assert rec.multihop_question == "Where was the creator of Aslan born?"
    assert rec.multihop_o_old == "Belfast"
    assert rec.multihop_o_new == "London"
    assert rec.num_hops == 2
    assert rec.metadata["hop_chain"] == [
        ["Aslan", "creator", "C. S. Lewis"],
        ["C. S. Lewis", "place of birth", "Belfast"],
    ]
    assert rec.locality_prompt == "The Eiffel Tower is located in"
    assert rec.locality_target == "Paris"


def test_parse_mquake_row_filters_multiedit_and_invalid_hop_counts() -> None:
    base = {
        "case_id": 10,
        "requested_rewrite": [
            {
                "prompt": "{} was created by",
                "relation_id": "P170",
                "target_new": {"str": "NewAuthor", "id": "Q1"},
                "target_true": {"str": "OldAuthor", "id": "Q2"},
                "subject": "BookA",
                "question": "Who created BookA?",
            }
        ],
        "questions": ["Where was BookA's creator born?"],
        "answer": "Rome",
        "new_answer": "Madrid",
        "new_single_hops": [{"cloze": "a"}, {"cloze": "b"}],
    }
    multi_edit = {**base, "requested_rewrite": [base["requested_rewrite"][0], base["requested_rewrite"][0]]}
    with pytest.raises(ValueError, match="single-edit"):
        parse_mquake_row(multi_edit, locality_prompt="X is Y", locality_target="Z")

    one_hop = {**base, "new_single_hops": [{"cloze": "a"}]}
    with pytest.raises(ValueError, match="hops"):
        parse_mquake_row(one_hop, locality_prompt="X is Y", locality_target="Z")

    five_hop = {**base, "new_single_hops": [{"cloze": str(i)} for i in range(5)]}
    with pytest.raises(ValueError, match="hops"):
        parse_mquake_row(five_hop, locality_prompt="X is Y", locality_target="Z")


def test_parse_unkebench_legacy_kept() -> None:
    row = {
        "id": 18,
        "question": "What is Colleen Zenk Pinter's occupation?",
        "para_question": "What does Colleen Zenk Pinter do for a living?",
        "answer": "Colleen Zenk Pinter is a well-known financier.",
        "mmlu_questions": ["What is the capital of France?"],
        "mmlu_choices": [["Lyon", "Paris", "Marseille", "Nice"]],
        "mmlu_answer": [1],
    }
    rec = parse_unkebench_row(row)
    assert rec.source == "unkebench"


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
        "update": "Who is Tyson Fury married to?",
        "personas": "Who caught Tyson Fury's eye?",
        "ans": "Paris Fury",
    }
    rec = parse_wikibigedit_row(row, index=3, counterfactual_target="Elena Satine")
    assert isinstance(rec, FactRecord)
    assert rec.source == "wikibigedit"
    assert rec.o_old == "Paris Fury"
    assert rec.o_new == "Elena Satine"


def test_offline_loaders_and_fetch_candidate_pool_mquake(tmp_path: Path) -> None:
    cf_path = tmp_path / "cf.json"
    mq_path = tmp_path / "mquake.json"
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
    mq_rows = [
        {
            "case_id": i,
            "requested_rewrite": [
                {
                    "prompt": "{} works in",
                    "relation_id": "P106",
                    "subject": f"Creator{i}",
                    "target_true": {"str": f"FieldOld{i}", "id": f"Qo{i}"},
                    "target_new": {"str": f"FieldNew{i}", "id": f"Qn{i}"},
                    "question": f"Where does Creator{i} work?",
                }
            ],
            "questions": [f"What city hosts the guild of Creator{i}'s field?"],
            "answer": f"OldCity{i}",
            "new_answer": f"NewCity{i}",
            "single_hops": [
                {"cloze": f"Creator{i} works in", "answer": f"FieldOld{i}"},
                {"cloze": f"OtherEntity{i} was born in", "answer": f"BirthCity{i}"},
            ],
            "new_single_hops": [
                {"cloze": f"Creator{i} works in", "answer": f"FieldNew{i}"},
                {"cloze": f"FieldNew{i} is centered in", "answer": f"NewCity{i}"},
            ],
            "orig": {
                "triples_labeled": [[f"Creator{i}", "field", f"FieldOld{i}"], [f"FieldOld{i}", "city", f"OldCity{i}"]],
                "new_triples_labeled": [[f"Creator{i}", "field", f"FieldNew{i}"], [f"FieldNew{i}", "city", f"NewCity{i}"]],
            },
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
            "loc": f"What is OtherWbe{i}'s capital?",
            "loc_ans": f"OtherCity{i}",
            "update": f"Name the capital of Entity{i}.",
            "personas": f"Tell me Entity{i}'s capital.",
            "ans": f"City{i}",
        }
        for i in range(4)
    ]

    cf_path.write_text(json.dumps(cf_rows), encoding="utf-8")
    mq_path.write_text(json.dumps(mq_rows), encoding="utf-8")
    wbe_path.write_text(json.dumps(wbe_rows), encoding="utf-8")

    cf_loaded = load_counterfact(max_rows=3, local_path=cf_path)
    mq_loaded = load_mquake(max_rows=3, local_path=mq_path)
    wbe_loaded = load_wikibigedit(max_rows=3, local_path=wbe_path)

    assert len(cf_loaded) == 3
    assert len(mq_loaded) == 3
    assert len(wbe_loaded) == 3
    assert all(r.num_hops == 2 and r.multihop_question for r in mq_loaded)
    assert all(r.o_new != r.o_old for r in wbe_loaded)
    assert all(r.subject.lower() not in r.locality_prompt.lower() for r in mq_loaded)

    pool = fetch_candidate_pool(
        max_per_source=3,
        cache_dir=tmp_path / "cache",
        local_sources={
            "counterfact": cf_path,
            "mquake": mq_path,
            "wikibigedit": wbe_path,
        },
        max_total_bytes=50 * 1024 * 1024,
    )
    assert len(pool["records"]) == 9
    assert set(pool["per_source_records"].keys()) == {"counterfact", "mquake", "wikibigedit"}
    assert pool["summary"]["total_valid"] == 9
    assert pool["total_bytes"] <= 50 * 1024 * 1024

    with pytest.raises(ValueError, match="budget"):
        fetch_candidate_pool(
            max_per_source=3,
            cache_dir=tmp_path / "cache_small",
            local_sources={
                "counterfact": cf_path,
                "mquake": mq_path,
                "wikibigedit": wbe_path,
            },
            max_total_bytes=10,
        )
