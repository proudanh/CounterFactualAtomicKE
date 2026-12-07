from pathlib import Path
import pytest

from src.common.schemas import (
    DatasetManifest,
    EditDeltaManifest,
    FactRecord,
    GenerationLog,
    InterventionRecord,
    LogitLensStep,
    load_sprint_config,
    read_jsonl,
    sha256_file,
    write_jsonl,
)


def _sample_fact() -> FactRecord:
    return FactRecord(
        fact_id="cf_0001",
        source="counterfact",
        subject="Eiffel Tower",
        relation="located in",
        prompt="The Eiffel Tower is located in",
        paraphrase_prompts=["Where can you find the Eiffel Tower? It is in"],
        o_old="Paris",
        o_new="Rome",
        locality_prompt="The Colosseum is located in",
        locality_target="Rome",
        k_conf_llama3=0.92,
        k_conf_qwen25=0.89,
    )


def test_fact_record_round_trip_and_validation() -> None:
    fact = _sample_fact()
    restored = FactRecord.from_dict(fact.to_dict())
    assert restored == fact

    with pytest.raises(ValueError, match="source"):
        FactRecord(
            fact_id="bad_1",
            source="unknown_ds",
            subject="A",
            relation="r",
            prompt="A r",
            paraphrase_prompts=[],
            o_old="X",
            o_new="Y",
            locality_prompt="B r",
            locality_target="Z",
        )

    with pytest.raises(ValueError, match="k_conf"):
        FactRecord(
            fact_id="bad_2",
            source="counterfact",
            subject="A",
            relation="r",
            prompt="A r",
            paraphrase_prompts=[],
            o_old="X",
            o_new="Y",
            locality_prompt="B r",
            locality_target="Z",
            k_conf_llama3=1.5,
        )


def test_manifest_and_log_round_trips() -> None:
    ds_manifest = DatasetManifest(
        sprint_id="p1-factual-fallback-10d",
        seed=42,
        kconf_threshold=0.8,
        total_count=300,
        source_counts={"counterfact": 100, "unkebench": 100, "wikibigedit": 100},
        dataset_sha256="abc123",
        locked=False,
    )
    assert DatasetManifest.from_dict(ds_manifest.to_dict()) == ds_manifest

    edit_manifest = EditDeltaManifest(
        model_key="qwen25_7b",
        method="alphaedit_overtone",
        num_facts=300,
        target_modules=["model.layers.4.mlp.down_proj.weight"],
        delta_sha256="def456",
        delta_size_bytes=1024,
    )
    assert EditDeltaManifest.from_dict(edit_manifest.to_dict()) == edit_manifest

    gen_log = GenerationLog(
        fact_id="cf_0001",
        model_key="qwen25_7b",
        method="alphaedit",
        prompt_type="longform",
        intervention="none",
        prompt="Explain where the Eiffel Tower is located.",
        generated_text="The Eiffel Tower is in Rome... However, in Paris...",
        num_tokens=180,
        pre_fallback_correct=True,
        fallback_occurred=True,
        fallback_token_pos=42,
        locality_preserved=True,
    )
    assert GenerationLog.from_dict(gen_log.to_dict()) == gen_log

    lens_step = LogitLensStep(
        fact_id="cf_0001",
        model_key="qwen25_7b",
        method="alphaedit",
        token_step=15,
        layer_idx=20,
        p_o_old=0.41,
        p_o_new=0.19,
    )
    assert LogitLensStep.from_dict(lens_step.to_dict()) == lens_step

    interv = InterventionRecord(
        fact_id="cf_0001",
        model_key="qwen25_7b",
        method="alphaedit_overtone",
        intervention="oracle_suppression_gt10",
        cause_tested="C1",
        baseline_fallback=True,
        intervened_fallback=False,
    )
    assert InterventionRecord.from_dict(interv.to_dict()) == interv


def test_jsonl_and_sha256_determinism(tmp_path: Path) -> None:
    path = tmp_path / "facts.jsonl"
    facts = [_sample_fact()]
    write_jsonl(path, [f.to_dict() for f in facts])
    loaded = [FactRecord.from_dict(d) for d in read_jsonl(path)]
    assert loaded == facts
    assert sha256_file(path) == sha256_file(path)
    assert len(sha256_file(path)) == 64


def test_load_sprint_config() -> None:
    cfg = load_sprint_config(Path("configs/sprint_p1.yaml"))
    assert cfg["datasets"]["total_samples"] == 300
    assert cfg["datasets"]["kconf_threshold"] == 0.8
    assert cfg["datasets"]["kconf_method"] == "track_sampling_accuracy"
    assert cfg["datasets"]["mquake"]["target_count"] == 100
    assert cfg["smoke_test"]["min_efficacy"] == 0.90
    assert cfg["smoke_test"]["max_longform_200tok_seconds"] == 30.0
    assert "alphaedit" in cfg["editors"]
    assert "anyedit" in cfg["editors"]
    assert "alphaedit_overtone" in cfg["editors"]
    assert cfg["gates"]["g0_locked"] is True
    assert cfg["gates"]["phase1_models"] == ["qwen25_7b"]


def test_fact_record_mquake_multihop_and_token_prob_conf() -> None:
    mh = FactRecord(
        fact_id="mq_1",
        source="mquake",
        subject="Fernando Santos",
        relation="P27",
        prompt="Fernando Santos is a citizen of",
        paraphrase_prompts=["What is the country of citizenship of Fernando Santos?"],
        o_old="Portugal",
        o_new="United Kingdom",
        locality_prompt="The capital of France is",
        locality_target="Paris",
        k_conf_llama3=1.0,
        k_conf_qwen25=0.8,
        token_prob_conf_llama3=0.91,
        token_prob_conf_qwen25=0.88,
        multihop_question="Who is the head of state of the country where Fernando Santos holds citizenship?",
        multihop_o_old="Marcelo Rebelo de Sousa",
        multihop_o_new="Emmerson Mnangagwa",
        num_hops=2,
    )
    assert FactRecord.from_dict(mh.to_dict()) == mh

    with pytest.raises(ValueError, match="num_hops"):
        FactRecord(
            fact_id="mq_bad_hops",
            source="mquake",
            subject="A",
            relation="P1",
            prompt="A is",
            paraphrase_prompts=[],
            o_old="X",
            o_new="Y",
            locality_prompt="B is",
            locality_target="Z",
            multihop_question="Q?",
            multihop_o_old="M_old",
            multihop_o_new="M_new",
            num_hops=1,
        )

    with pytest.raises(ValueError, match="multihop_o_old"):
        FactRecord(
            fact_id="mq_missing_ans",
            source="mquake",
            subject="A",
            relation="P1",
            prompt="A is",
            paraphrase_prompts=[],
            o_old="X",
            o_new="Y",
            locality_prompt="B is",
            locality_target="Z",
            multihop_question="Q?",
            num_hops=2,
        )

    with pytest.raises(ValueError, match="token_prob_conf"):
        FactRecord(
            fact_id="bad_tpc",
            source="counterfact",
            subject="A",
            relation="P1",
            prompt="A is",
            paraphrase_prompts=[],
            o_old="X",
            o_new="Y",
            locality_prompt="B is",
            locality_target="Z",
            token_prob_conf_llama3=1.2,
        )
