from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_SOURCES = frozenset({"counterfact", "mquake", "wikibigedit", "unkebench"})
VALID_METHODS = frozenset({"memit", "alphaedit", "anyedit", "alphaedit_overtone"})
VALID_PROMPT_TYPES = frozenset({"longform", "cot", "direct_recall", "locality"})
VALID_INTERVENTIONS = frozenset(
    {"none", "subject_reinjection", "oracle_suppression_gt10", "residual_erase_old_late"}
)
VALID_CAUSES = frozenset({"C1", "C2", "C3", "C4"})


def _require_non_empty(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _validate_prob(value: float | None, field_name: str) -> None:
    if value is not None and not (0.0 <= float(value) <= 1.0):
        raise ValueError(f"{field_name} must be in [0.0, 1.0], got {value}")


@dataclass(frozen=True)
class FactRecord:
    fact_id: str
    source: str
    subject: str
    relation: str
    prompt: str
    paraphrase_prompts: list[str]
    o_old: str
    o_new: str
    locality_prompt: str
    locality_target: str
    k_conf_llama3: float | None = None
    k_conf_qwen25: float | None = None
    token_prob_conf_llama3: float | None = None
    token_prob_conf_qwen25: float | None = None
    multihop_question: str | None = None
    multihop_o_old: str | None = None
    multihop_o_new: str | None = None
    num_hops: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_non_empty(self.fact_id, "fact_id")
        if self.source not in VALID_SOURCES:
            raise ValueError(
                f"Invalid source '{self.source}'; expected one of {sorted(VALID_SOURCES)}"
            )
        _require_non_empty(self.subject, "subject")
        _require_non_empty(self.prompt, "prompt")
        _require_non_empty(self.o_old, "o_old")
        _require_non_empty(self.o_new, "o_new")
        _require_non_empty(self.locality_prompt, "locality_prompt")
        _require_non_empty(self.locality_target, "locality_target")
        _validate_prob(self.k_conf_llama3, "k_conf_llama3")
        _validate_prob(self.k_conf_qwen25, "k_conf_qwen25")
        _validate_prob(self.token_prob_conf_llama3, "token_prob_conf_llama3")
        _validate_prob(self.token_prob_conf_qwen25, "token_prob_conf_qwen25")
        if self.num_hops is not None and not (2 <= int(self.num_hops) <= 4):
            raise ValueError(f"num_hops must be in [2, 4], got {self.num_hops}")
        if self.multihop_question is not None:
            _require_non_empty(self.multihop_question, "multihop_question")
            if not isinstance(self.multihop_o_old, str) or not self.multihop_o_old.strip():
                raise ValueError("multihop_o_old must be non-empty when multihop_question is set")
            if not isinstance(self.multihop_o_new, str) or not self.multihop_o_new.strip():
                raise ValueError("multihop_o_new must be non-empty when multihop_question is set")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FactRecord:
        return cls(**data)


@dataclass(frozen=True)
class DatasetManifest:
    sprint_id: str
    seed: int
    kconf_threshold: float
    total_count: int
    source_counts: dict[str, int]
    dataset_sha256: str
    locked: bool = False
    kconf_method: str = "track_sampling_accuracy"

    def __post_init__(self) -> None:
        _validate_prob(self.kconf_threshold, "kconf_threshold")
        if self.total_count < 0:
            raise ValueError("total_count must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetManifest:
        return cls(**data)


@dataclass(frozen=True)
class EditDeltaManifest:
    model_key: str
    method: str
    num_facts: int
    target_modules: list[str]
    delta_sha256: str
    delta_size_bytes: int

    def __post_init__(self) -> None:
        _require_non_empty(self.model_key, "model_key")
        if self.method not in VALID_METHODS:
            raise ValueError(
                f"Invalid method '{self.method}'; expected one of {sorted(VALID_METHODS)}"
            )
        if self.num_facts < 0 or self.delta_size_bytes < 0:
            raise ValueError("num_facts and delta_size_bytes must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EditDeltaManifest:
        return cls(**data)


@dataclass(frozen=True)
class GenerationLog:
    fact_id: str
    model_key: str
    method: str
    prompt_type: str
    intervention: str
    prompt: str
    generated_text: str
    num_tokens: int
    pre_fallback_correct: bool
    fallback_occurred: bool
    fallback_token_pos: int | None
    locality_preserved: bool | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.fact_id, "fact_id")
        _require_non_empty(self.model_key, "model_key")
        if self.method not in VALID_METHODS:
            raise ValueError(f"Invalid method '{self.method}'")
        if self.prompt_type not in VALID_PROMPT_TYPES:
            raise ValueError(f"Invalid prompt_type '{self.prompt_type}'")
        if self.intervention not in VALID_INTERVENTIONS:
            raise ValueError(f"Invalid intervention '{self.intervention}'")
        if self.num_tokens < 0:
            raise ValueError("num_tokens must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GenerationLog:
        return cls(**data)


@dataclass(frozen=True)
class LogitLensStep:
    fact_id: str
    model_key: str
    method: str
    token_step: int
    layer_idx: int
    p_o_old: float
    p_o_new: float

    def __post_init__(self) -> None:
        _require_non_empty(self.fact_id, "fact_id")
        _validate_prob(self.p_o_old, "p_o_old")
        _validate_prob(self.p_o_new, "p_o_new")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LogitLensStep:
        return cls(**data)


@dataclass(frozen=True)
class InterventionRecord:
    fact_id: str
    model_key: str
    method: str
    intervention: str
    cause_tested: str
    baseline_fallback: bool
    intervened_fallback: bool

    def __post_init__(self) -> None:
        if self.intervention not in VALID_INTERVENTIONS:
            raise ValueError(f"Invalid intervention '{self.intervention}'")
        if self.cause_tested not in VALID_CAUSES:
            raise ValueError(f"Invalid cause_tested '{self.cause_tested}'")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InterventionRecord:
        return cls(**data)


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: Path | str, rows: list[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    target = Path(path)
    with target.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_sprint_config(path: Path | str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in config {path}")
    return data
