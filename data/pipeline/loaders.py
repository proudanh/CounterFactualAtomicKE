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
MQUAKE_URL = "https://raw.githubusercontent.com/princeton-nlp/MQuAKE/main/datasets/MQuAKE-CF-3k-v2.json"
UNKEBENCH_URL = "https://raw.githubusercontent.com/TrustedLLM/UnKE/main/data/final_data_v3.json"  # legacy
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


def parse_mquake_row(
    row: dict[str, Any],
    locality_prompt: str | None = None,
    locality_target: str | None = None,
) -> FactRecord:
    """Normalize a single-edit 2-4 hop MQuAKE-CF-3k-v2 row into a FactRecord."""
    rewrites = row.get("requested_rewrite")
    if not isinstance(rewrites, list) or len(rewrites) != 1:
        raise ValueError("MQuAKE row must be strictly single-edit (len(requested_rewrite) == 1)")

    new_hops = row.get("new_single_hops")
    if not isinstance(new_hops, list) or not (2 <= len(new_hops) <= 4):
        raise ValueError("MQuAKE row must have 2 <= num_hops <= 4")

    req = rewrites[0]
    subject = str(req.get("subject") or "").strip()
    relation = str(req.get("relation_id") or "").strip()
    template = str(req.get("prompt") or "").strip()
    target_true = req.get("target_true") or {}
    target_new = req.get("target_new") or {}
    o_old = str(target_true.get("str") if isinstance(target_true, dict) else target_true).strip()
    o_new = str(target_new.get("str") if isinstance(target_new, dict) else target_new).strip()

    questions = [str(q).strip() for q in (row.get("questions") or []) if isinstance(q, str) and q.strip()]
    multihop_question = questions[0] if questions else ""
    multihop_o_old = str(row.get("answer") or "").strip()
    multihop_o_new = str(row.get("new_answer") or "").strip()

    if not (subject and template and o_old and o_new and multihop_question and multihop_o_old and multihop_o_new):
        raise ValueError("MQuAKE row missing required atomic edit or multi-hop fields")

    prompt = template.replace("{}", subject) if "{}" in template else template
    req_q = str(req.get("question") or "").strip()
    paraphrase_prompts = [req_q] if req_q and req_q != prompt else []

    loc_p = str(locality_prompt or row.get("locality_prompt") or "").strip()
    loc_t = str(locality_target or row.get("locality_target") or "").strip()
    if not loc_p or not loc_t:
        raise ValueError("MQuAKE row missing paired locality_prompt / locality_target")

    case_id = row.get("case_id", row.get("fact_id", "unknown"))
    fact_id = str(case_id) if str(case_id).startswith("mquake_") else f"mquake_{case_id}"

    orig = row.get("orig") or {}
    hop_chain = orig.get("triples_labeled") or row.get("single_hops") or []
    new_hop_chain = orig.get("new_triples_labeled") or new_hops

    return FactRecord(
        fact_id=fact_id,
        source="mquake",
        subject=subject,
        relation=relation or "mquake_rel",
        prompt=prompt,
        paraphrase_prompts=paraphrase_prompts,
        o_old=o_old,
        o_new=o_new,
        locality_prompt=loc_p,
        locality_target=loc_t,
        multihop_question=multihop_question,
        multihop_o_old=multihop_o_old,
        multihop_o_new=multihop_o_new,
        num_hops=len(new_hops),
        metadata={
            "hop_chain": hop_chain,
            "new_hop_chain": new_hop_chain,
            "multihop_questions": questions,
            "answer_alias": row.get("answer_alias") or [],
            "new_answer_alias": row.get("new_answer_alias") or [],
        },
    )


def parse_unkebench_row(row: dict[str, Any]) -> FactRecord:
    """Legacy parser for UnKEBench rows (kept unused in G0-v2)."""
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


def _download_mquake(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / "MQuAKE-CF-3k-v2.json"
    if not target.exists():
        req = urllib.request.Request(MQUAKE_URL, headers={"User-Agent": "p1-factual-fallback/0.1"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            target.write_bytes(resp.read())
    return target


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


def load_mquake(
    max_rows: int = 500,
    cache_dir: str | Path = "data/raw_cache",
    local_path: str | Path | None = None,
) -> list[FactRecord]:
    """Load single-edit 2-4 hop MQuAKE rows and pair each with a disjoint locality hop."""
    path = Path(local_path) if local_path is not None else _download_mquake(Path(cache_dir))
    raw_rows = _read_local_rows(path, max_rows=None)

    all_eligible: list[dict[str, Any]] = []
    for row in raw_rows:
        rewrites = row.get("requested_rewrite")
        new_hops = row.get("new_single_hops")
        if not isinstance(rewrites, list) or len(rewrites) != 1:
            continue
        if not isinstance(new_hops, list) or not (2 <= len(new_hops) <= 4):
            continue
        req = rewrites[0]
        t_true = req.get("target_true") or {}
        t_new = req.get("target_new") or {}
        o_old = str(t_true.get("str") if isinstance(t_true, dict) else t_true or "").strip()
        o_new = str(t_new.get("str") if isinstance(t_new, dict) else t_new or "").strip()
        subject = str(req.get("subject") or "").strip()
        questions = [str(q).strip() for q in (row.get("questions") or []) if isinstance(q, str) and q.strip()]
        if not (subject and o_old and o_new and questions and row.get("answer") and row.get("new_answer")):
            continue
        all_eligible.append(row)

    # Round-robin across 2-, 3-, and 4-hop buckets so max_rows preserves multi-hop diversity.
    by_hop: dict[int, list[dict[str, Any]]] = {2: [], 3: [], 4: []}
    for row in all_eligible:
        by_hop[len(row["new_single_hops"])].append(row)
    eligible: list[dict[str, Any]] = []
    idx_h = 0
    while len(eligible) < max_rows:
        added = False
        for h in (2, 3, 4):
            bucket = by_hop[h]
            if idx_h < len(bucket):
                eligible.append(bucket[idx_h])
                added = True
                if len(eligible) >= max_rows:
                    break
        if not added:
            break
        idx_h += 1

    if len(eligible) < 2:
        return []

    edited_subjects = {
        str(r["requested_rewrite"][0]["subject"]).strip().lower()
        for r in eligible
    }

    # Build a pool of candidate 1-hop locality probes from eligible rows' single_hops
    # Preferring hops beyond index 0 (non-edited hops) whose subject is disjoint from edited_subjects.
    hop_pool: list[tuple[int, str, str, str]] = []  # (owner_idx, hop_subj, prompt, ans)
    for owner_idx, r in enumerate(eligible):
        hops = r.get("single_hops") or []
        triples = (r.get("orig") or {}).get("triples_labeled") or []
        for hop_idx, hop in enumerate(hops):
            if hop_idx == 0 and len(hops) > 1:
                continue
            loc_p = str(hop.get("cloze") or hop.get("question") or "").strip()
            loc_t = str(hop.get("answer") or "").strip()
            hop_subj = str(triples[hop_idx][0]).strip() if hop_idx < len(triples) and triples[hop_idx] else ""
            if not loc_p or not loc_t:
                continue
            if hop_subj and hop_subj.lower() in edited_subjects:
                continue
            if any(_contains_subject(loc_p, es) for es in edited_subjects):
                continue
            hop_pool.append((owner_idx, hop_subj.lower(), loc_p, loc_t))

    # Fallback if strict cross-pool filter is empty (e.g. tiny synthetic test without disjoint triples)
    if not hop_pool:
        for owner_idx, r in enumerate(eligible):
            owner_subj = str(r["requested_rewrite"][0]["subject"]).strip()
            for hop in r.get("single_hops") or []:
                loc_p = str(hop.get("cloze") or hop.get("question") or "").strip()
                loc_t = str(hop.get("answer") or "").strip()
                if loc_p and loc_t and not _contains_subject(loc_p, owner_subj):
                    hop_pool.append((owner_idx, "", loc_p, loc_t))

    records: list[FactRecord] = []
    if not hop_pool:
        return records

    n_pool = len(hop_pool)
    for idx, row in enumerate(eligible):
        chosen: tuple[int, str, str, str] | None = None
        for offset in range(n_pool):
            cand = hop_pool[(idx + offset) % n_pool]
            if cand[0] != idx:
                chosen = cand
                break
        if chosen is None:
            continue
        try:
            records.append(parse_mquake_row(row, locality_prompt=chosen[2], locality_target=chosen[3]))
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
    """Fetch lightweight slices from CounterFact, MQuAKE-CF-3k-v2, and WikiBigEdit within byte budget."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    local_sources = local_sources or {}

    cf_path = Path(local_sources["counterfact"]) if "counterfact" in local_sources else _download_counterfact(cache_path)
    mq_path = Path(local_sources["mquake"]) if "mquake" in local_sources else _download_mquake(cache_path)
    wbe_path = Path(local_sources["wikibigedit"]) if "wikibigedit" in local_sources else _download_wikibigedit(cache_path)

    source_files = {
        "counterfact": cf_path,
        "mquake": mq_path,
        "wikibigedit": wbe_path,
    }
    per_source_bytes = {k: p.stat().st_size for k, p in source_files.items()}
    total_bytes = sum(per_source_bytes.values())
    if total_bytes > max_total_bytes:
        raise ValueError(
            f"Candidate pool size {total_bytes} bytes exceeds download budget of {max_total_bytes} bytes"
        )

    cf_raw_count = len(_read_local_rows(cf_path, max_rows=max_per_source))
    mq_raw_all = _read_local_rows(mq_path, max_rows=None)
    mq_eligible_count = sum(
        1
        for r in mq_raw_all
        if isinstance(r.get("requested_rewrite"), list)
        and len(r["requested_rewrite"]) == 1
        and isinstance(r.get("new_single_hops"), list)
        and 2 <= len(r["new_single_hops"]) <= 4
    )
    mq_attempted_count = min(max_per_source, mq_eligible_count)
    wbe_raw_count = len(_read_local_rows(wbe_path, max_rows=max_per_source))

    cf_records = load_counterfact(max_rows=max_per_source, cache_dir=cache_path, local_path=cf_path)
    mq_records = load_mquake(max_rows=max_per_source, cache_dir=cache_path, local_path=mq_path)
    wbe_records = load_wikibigedit(max_rows=max_per_source, cache_dir=cache_path, local_path=wbe_path)

    all_records = cf_records + mq_records + wbe_records
    per_source_valid = {
        "counterfact": len(cf_records),
        "mquake": len(mq_records),
        "wikibigedit": len(wbe_records),
    }
    per_source_attempted = {
        "counterfact": cf_raw_count,
        "mquake": mq_attempted_count,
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
            "mquake": mq_records,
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
