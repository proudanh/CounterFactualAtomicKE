from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Any

from src.common.schemas import FactRecord

DEFAULT_MAX_CACHE_BYTES = 50 * 1024 * 1024  # 50 MB hard ceiling for lightweight pre-G0 pools
COUNTERFACT_REPO = "azhx/counterfact"
COUNTERFACT_TEST_PARQUET = "data/test-00000-of-00001-bacb83500fca49a9.parquet"
UNKEBENCH_URL = "https://raw.githubusercontent.com/TrustedLLM/UnKE/main/data/final_data_v3.json"
WIKIBIGEDIT_REPO = "lukasthede/WikiBigEdit"
WIKIBIGEDIT_SLICE_FILE = "wiki_big_edit_20240201_20240220.json"

_UPPER_START = r"[A-Z\u00C0-\u024F]"
_WORD_CHAR = r"[\w\u00C0-\u024F\.\-']"
_STOP_CAP_WORDS = frozenset(
    {
        "What",
        "Who",
        "Where",
        "When",
        "Why",
        "How",
        "Which",
        "In",
        "On",
        "At",
        "The",
        "A",
        "An",
        "According",
        "TV",
        "US",
        "UK",
    }
)


def _contains_subject(text: str, subject: str) -> bool:
    s = subject.strip()
    if not s:
        return False
    pattern = re.compile(rf"(?<!\w){re.escape(s)}(?!\w)", flags=re.IGNORECASE)
    return bool(pattern.search(text))


def _extract_unke_subject(question: str, fallback_id: Any) -> str:
    q = question.strip()
    name_unit = rf"(?:{_UPPER_START}{_WORD_CHAR}*,?(?:\s+(?:{_UPPER_START}{_WORD_CHAR}*,?|van|von|de|del|di|la|da|comte|Sr\.|Jr\.)){{0,6}})"
    patterns = [
        # Possessive entity: "What is George Rankin's occupation?"
        rf"(?:is|was|are|were|did|does|has|have|describe|about|of)\s+({name_unit})[’']s\b",
        # "Who is Richard Martin and ..."
        rf"\bWho\s+(?:is|was)\s+({name_unit})(?=\s+(?:and|in|on|at|who|that)\b|\?|$)",
        # "Where was Bob Geddins born..."
        rf"\bWhere\s+(?:was|is)\s+({name_unit})\s+(?:born|raised|located|educated)\b",
        # "How did Herlyn Espinal transition..."
        rf"\bHow\s+(?:long\s+)?(?:did|has|have|does)\s+({name_unit})\s+(?:been\b|[a-z]{{3,}})",
    ]
    for pat in patterns:
        m = re.search(pat, q)
        if m:
            candidate = m.group(1).strip(" ,.;:?'\"")
            if candidate and candidate not in _STOP_CAP_WORDS:
                return candidate

    # Fallback: longest capitalized span after the first token
    tokens = q.split()[1:]
    spans: list[list[str]] = []
    current: list[str] = []
    for tok in tokens:
        clean = tok.strip(" ,.;:?'\"()").removesuffix("'s").removesuffix("’s")
        if clean and clean[0].isupper() and clean not in _STOP_CAP_WORDS:
            current.append(clean)
        elif current:
            spans.append(current)
            current = []
    if current:
        spans.append(current)
    if spans:
        best = max(spans, key=len)
        return " ".join(best)
    return f"unke_entity_{fallback_id}"


def parse_counterfact_row(row: dict[str, Any]) -> FactRecord:
    """Normalize a CounterFact row into a FactRecord."""
    req = row.get("requested_rewrite")
    if isinstance(req, dict):
        subject = str(req.get("subject") or "").strip()
        relation = str(req.get("relation_id") or "").strip()
        template = str(req.get("prompt") or "").strip()
        target_true = req.get("target_true") or {}
        target_new = req.get("target_new") or {}
        o_old = str(target_true.get("str") if isinstance(target_true, dict) else target_true).strip()
        o_new = str(target_new.get("str") if isinstance(target_new, dict) else target_new).strip()
    else:
        subject = str(row.get("subject") or "").strip()
        relation = str(row.get("relation") or row.get("relation_id") or "").strip()
        template = str(row.get("prompt") or "").strip()
        o_old = str(row.get("o_old") or row.get("target_true") or "").strip()
        o_new = str(row.get("o_new") or row.get("target_new") or "").strip()

    if not subject or not template or not o_old or not o_new:
        raise ValueError("CounterFact row missing required subject, prompt, o_old, or o_new")

    prompt = template.replace("{}", subject) if "{}" in template else template
    raw_paras = row.get("paraphrase_prompts") or []
    paraphrase_prompts = [str(p).strip() for p in raw_paras if isinstance(p, str) and p.strip()]

    neighborhood = [
        str(p).strip()
        for p in (row.get("neighborhood_prompts") or [])
        if isinstance(p, str) and p.strip()
    ]
    locality_prompt = ""
    for cand in neighborhood:
        if not _contains_subject(cand, subject):
            locality_prompt = cand
            break
    if not locality_prompt:
        explicit_loc = str(row.get("locality_prompt") or "").strip()
        if explicit_loc and not _contains_subject(explicit_loc, subject):
            locality_prompt = explicit_loc
    if not locality_prompt:
        raise ValueError("CounterFact row has no subject-disjoint locality_prompt")

    locality_target = str(row.get("locality_target") or o_old).strip()
    case_id = row.get("case_id", row.get("fact_id", "unknown"))
    fact_id = str(case_id) if str(case_id).startswith("cf_") else f"cf_{case_id}"

    return FactRecord(
        fact_id=fact_id,
        source="counterfact",
        subject=subject,
        relation=relation or "counterfact_rel",
        prompt=prompt,
        paraphrase_prompts=paraphrase_prompts,
        o_old=o_old,
        o_new=o_new,
        locality_prompt=locality_prompt,
        locality_target=locality_target,
        metadata={
            "pararel_idx": row.get("pararel_idx"),
            "neighborhood_count": len(neighborhood),
        },
    )


def parse_unkebench_row(row: dict[str, Any]) -> FactRecord:
    """Normalize an UnKEBench row (`data/final_data_v3.json`) into a FactRecord."""
    row_id = row.get("id", row.get("fact_id"))
    if row_id is None:
        raise ValueError("UnKEBench row missing 'id'")
    fact_id = str(row_id) if str(row_id).startswith("unke_") else f"unke_{row_id}"

    question = str(row.get("question") or row.get("prompt") or "").strip()
    if not question:
        raise ValueError(f"UnKEBench row {fact_id} missing 'question'")

    para_raw = row.get("para_question")
    paraphrase_prompts: list[str] = []
    if isinstance(para_raw, str) and para_raw.strip():
        paraphrase_prompts.append(para_raw.strip())
    elif isinstance(para_raw, list):
        paraphrase_prompts.extend(str(p).strip() for p in para_raw if str(p).strip())

    subject = str(row.get("subject") or "").strip() or _extract_unke_subject(question, row_id)
    relation = str(row.get("relation") or "unstructured_fact").strip()

    o_new = str(row.get("o_new") or row.get("answer") or "").strip()
    if not o_new:
        raise ValueError(f"UnKEBench row {fact_id} missing 'answer'/'o_new'")

    explicit_o_old = row.get("o_old") or row.get("target_true")
    needs_elicitation = not (isinstance(explicit_o_old, str) and explicit_o_old.strip())
    o_old = str(explicit_o_old).strip() if not needs_elicitation else "__ELICIT_PRE_EDIT__"

    if row.get("locality_prompt") and row.get("locality_target"):
        locality_prompt = str(row["locality_prompt"]).strip()
        locality_target = str(row["locality_target"]).strip()
    else:
        mmlu_qs = row.get("mmlu_questions") or []
        mmlu_choices = row.get("mmlu_choices") or []
        mmlu_ans = row.get("mmlu_answer") or []
        if not mmlu_qs or not mmlu_choices or not mmlu_ans:
            raise ValueError(f"UnKEBench row {fact_id} missing MMLU locality fields")
        locality_prompt = str(mmlu_qs[0]).strip()
        choices0 = mmlu_choices[0]
        ans_idx = int(mmlu_ans[0])
        locality_target = str(choices0[ans_idx]).strip()

    return FactRecord(
        fact_id=fact_id,
        source="unkebench",
        subject=subject,
        relation=relation,
        prompt=question,
        paraphrase_prompts=paraphrase_prompts,
        o_old=o_old,
        o_new=o_new,
        locality_prompt=locality_prompt,
        locality_target=locality_target,
        metadata={
            "o_old_needs_elicitation": needs_elicitation,
            "sub_question": row.get("sub_question") or [],
            "sub_answer": row.get("sub_answer") or [],
        },
    )


def parse_wikibigedit_row(
    row: dict[str, Any],
    index: int = 0,
    counterfactual_target: str | None = None,
) -> FactRecord:
    """Normalize a WikiBigEdit row into a FactRecord."""
    subject = str(row.get("subject") or "").strip()
    relation_id = str(row.get("relation_id") or "").strip()
    relation_label = str(row.get("relation") or "").strip()
    relation = relation_id or relation_label or "wikibigedit_rel"

    prompt = str(row.get("update") or row.get("prompt") or "").strip()
    o_old = str(row.get("o_old") or row.get("old_object") or row.get("ans") or row.get("object") or "").strip()
    o_new = str(
        row.get("o_new")
        or row.get("target_new")
        or counterfactual_target
        or "__COUNTERFACTUAL_PENDING__"
    ).strip()

    locality_prompt = str(row.get("loc") or row.get("locality_prompt") or "").strip()
    locality_target = str(row.get("loc_ans") or row.get("locality_target") or "").strip()

    if not subject or not prompt or not o_old or not locality_prompt or not locality_target:
        raise ValueError(f"WikiBigEdit row {index} missing required fields")

    paras: list[str] = []
    for candidate in [row.get("rephrase"), row.get("personas")]:
        if isinstance(candidate, str) and candidate.strip() and candidate.strip() not in paras:
            paras.append(candidate.strip())
    for extra in row.get("paraphrase_prompts") or []:
        s = str(extra).strip()
        if s and s not in paras:
            paras.append(s)

    subj_id = str(row.get("subject_id") or index).strip()
    fact_id = str(row.get("fact_id") or f"wbe_{subj_id}_{relation}_{index}")

    return FactRecord(
        fact_id=fact_id,
        source="wikibigedit",
        subject=subject,
        relation=relation,
        prompt=prompt,
        paraphrase_prompts=paras,
        o_old=o_old,
        o_new=o_new,
        locality_prompt=locality_prompt,
        locality_target=locality_target,
        metadata={
            "tag": row.get("tag"),
            "relation_label": relation_label,
            "raw_ans": row.get("ans"),
            "mhop": row.get("mhop"),
            "mhop_ans": row.get("mhop_ans"),
        },
    )


def _read_local_rows(path: Path, max_rows: int | None = None) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        rows = table.to_pylist()
        return rows[:max_rows] if max_rows is not None else rows
    if suffix == ".jsonl":
        out: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    out.append(json.loads(line))
                    if max_rows is not None and len(out) >= max_rows:
                        break
        return out
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "data" in data:
        data = data["data"]
    if not isinstance(data, list):
        raise ValueError(f"Expected list of rows in {path}")
    return data[:max_rows] if max_rows is not None else data


def _download_counterfact(cache_dir: Path) -> Path:
    local_file = cache_dir / "counterfact" / COUNTERFACT_TEST_PARQUET
    if local_file.exists():
        return local_file
    from huggingface_hub import hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=COUNTERFACT_REPO,
        filename=COUNTERFACT_TEST_PARQUET,
        repo_type="dataset",
        local_dir=str(cache_dir / "counterfact"),
    )
    return Path(downloaded)


def _download_unkebench(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / "unkebench_final_data_v3.json"
    if not target.exists():
        req = urllib.request.Request(UNKEBENCH_URL, headers={"User-Agent": "p1-factual-fallback/0.1"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            target.write_bytes(resp.read())
    return target


def _download_wikibigedit(cache_dir: Path) -> Path:
    local_file = cache_dir / "wikibigedit" / WIKIBIGEDIT_SLICE_FILE
    if local_file.exists():
        return local_file
    from huggingface_hub import hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=WIKIBIGEDIT_REPO,
        filename=WIKIBIGEDIT_SLICE_FILE,
        repo_type="dataset",
        local_dir=str(cache_dir / "wikibigedit"),
    )
    return Path(downloaded)


def load_counterfact(
    max_rows: int = 500,
    cache_dir: str | Path = "data/raw_cache",
    local_path: str | Path | None = None,
) -> list[FactRecord]:
    """Load and normalize CounterFact rows into FactRecords."""
    path = Path(local_path) if local_path is not None else _download_counterfact(Path(cache_dir))
    rows = _read_local_rows(path, max_rows=max_rows)
    records: list[FactRecord] = []
    for row in rows:
        try:
            records.append(parse_counterfact_row(row))
        except ValueError:
            continue
    return records


def load_unkebench(
    max_rows: int = 500,
    cache_dir: str | Path = "data/raw_cache",
    local_path: str | Path | None = None,
) -> list[FactRecord]:
    """Load and normalize UnKEBench rows into FactRecords."""
    path = Path(local_path) if local_path is not None else _download_unkebench(Path(cache_dir))
    rows = _read_local_rows(path, max_rows=max_rows)
    records: list[FactRecord] = []
    for row in rows:
        try:
            records.append(parse_unkebench_row(row))
        except ValueError:
            continue
    return records


def _assign_wikibigedit_counterfactuals(records: list[FactRecord]) -> list[FactRecord]:
    by_rel: dict[str, list[str]] = {}
    all_answers: list[str] = []
    for r in records:
        by_rel.setdefault(r.relation, []).append(r.o_old)
        all_answers.append(r.o_old)

    out: list[FactRecord] = []
    for idx, r in enumerate(records):
        if r.o_new != "__COUNTERFACTUAL_PENDING__":
            out.append(r)
            continue
        rel_pool = [ans for ans in by_rel.get(r.relation, []) if ans.lower() != r.o_old.lower()]
        pool = rel_pool if rel_pool else [ans for ans in all_answers if ans.lower() != r.o_old.lower()]
        if not pool:
            out.append(r)
            continue
        chosen = pool[idx % len(pool)]
        out.append(
            FactRecord(
                fact_id=r.fact_id,
                source=r.source,
                subject=r.subject,
                relation=r.relation,
                prompt=r.prompt,
                paraphrase_prompts=r.paraphrase_prompts,
                o_old=r.o_old,
                o_new=chosen,
                locality_prompt=r.locality_prompt,
                locality_target=r.locality_target,
                k_conf_llama3=r.k_conf_llama3,
                k_conf_qwen25=r.k_conf_qwen25,
                metadata={**r.metadata, "counterfactual_paired": True},
            )
        )
    return out


def load_wikibigedit(
    max_rows: int = 500,
    cache_dir: str | Path = "data/raw_cache",
    local_path: str | Path | None = None,
) -> list[FactRecord]:
    """Load and normalize WikiBigEdit rows into FactRecords with counterfactual target pairing."""
    path = Path(local_path) if local_path is not None else _download_wikibigedit(Path(cache_dir))
    rows = _read_local_rows(path, max_rows=max_rows)
    records: list[FactRecord] = []
    for idx, row in enumerate(rows):
        try:
            records.append(parse_wikibigedit_row(row, index=idx))
        except ValueError:
            continue
    return _assign_wikibigedit_counterfactuals(records)


def fetch_candidate_pool(
    max_per_source: int = 500,
    cache_dir: str | Path = "data/raw_cache",
    local_sources: dict[str, str | Path] | None = None,
    max_total_bytes: int = DEFAULT_MAX_CACHE_BYTES,
) -> dict[str, Any]:
    """Fetch lightweight slices from all 3 sources while enforcing the byte budget."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    local_sources = local_sources or {}

    cf_path = Path(local_sources["counterfact"]) if "counterfact" in local_sources else _download_counterfact(cache_path)
    unke_path = Path(local_sources["unkebench"]) if "unkebench" in local_sources else _download_unkebench(cache_path)
    wbe_path = Path(local_sources["wikibigedit"]) if "wikibigedit" in local_sources else _download_wikibigedit(cache_path)

    source_files = {
        "counterfact": cf_path,
        "unkebench": unke_path,
        "wikibigedit": wbe_path,
    }
    per_source_bytes = {k: p.stat().st_size for k, p in source_files.items()}
    total_bytes = sum(per_source_bytes.values())
    if total_bytes > max_total_bytes:
        raise ValueError(
            f"Candidate pool size {total_bytes} bytes exceeds download budget of {max_total_bytes} bytes"
        )

    cf_raw_count = len(_read_local_rows(cf_path, max_rows=max_per_source))
    unke_raw_count = len(_read_local_rows(unke_path, max_rows=max_per_source))
    wbe_raw_count = len(_read_local_rows(wbe_path, max_rows=max_per_source))

    cf_records = load_counterfact(max_rows=max_per_source, cache_dir=cache_path, local_path=cf_path)
    unke_records = load_unkebench(max_rows=max_per_source, cache_dir=cache_path, local_path=unke_path)
    wbe_records = load_wikibigedit(max_rows=max_per_source, cache_dir=cache_path, local_path=wbe_path)

    all_records = cf_records + unke_records + wbe_records
    per_source_valid = {
        "counterfact": len(cf_records),
        "unkebench": len(unke_records),
        "wikibigedit": len(wbe_records),
    }
    per_source_attempted = {
        "counterfact": cf_raw_count,
        "unkebench": unke_raw_count,
        "wikibigedit": wbe_raw_count,
    }
    pass_rates = {
        k: (per_source_valid[k] / per_source_attempted[k] if per_source_attempted[k] else 0.0)
        for k in per_source_valid
    }

    return {
        "records": all_records,
        "per_source_records": {
            "counterfact": cf_records,
            "unkebench": unke_records,
            "wikibigedit": wbe_records,
        },
        "total_bytes": total_bytes,
        "per_source_bytes": per_source_bytes,
        "summary": {
            "total_valid": len(all_records),
            "per_source_attempted": per_source_attempted,
            "per_source_valid": per_source_valid,
            "schema_pass_rates": pass_rates,
        },
    }
