from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from typing import Any

from data.pipeline.loaders import DEFAULT_MAX_CACHE_BYTES, fetch_candidate_pool
from data.pipeline.sampler import check_zero_leakage, sample_300_high_conf
from src.common.schemas import (
    DatasetManifest,
    FactRecord,
    load_sprint_config,
    read_jsonl,
    sha256_file,
    write_jsonl,
)


def _length_stats(values: list[int]) -> dict[str, float | int]:
    if not values:
        return {"min": 0, "median": 0.0, "max": 0, "mean": 0.0}
    return {
        "min": int(min(values)),
        "median": float(median(values)),
        "max": int(max(values)),
        "mean": round(sum(values) / len(values), 2),
    }


def generate_candidate_summary(
    out_summary_path: str | Path = "data/manifests/g0_candidate_summary.json",
    max_per_source: int = 500,
    cache_dir: str | Path = "data/raw_cache",
    local_sources: dict[str, str | Path] | None = None,
    max_total_bytes: int = DEFAULT_MAX_CACHE_BYTES,
    seed: int = 42,
    kconf_threshold: float = 0.8,
) -> dict[str, Any]:
    """Validate lightweight candidate slices across all 3 sources and write g0_candidate_summary.json."""
    pool = fetch_candidate_pool(
        max_per_source=max_per_source,
        cache_dir=cache_dir,
        local_sources=local_sources,
        max_total_bytes=max_total_bytes,
    )

    per_source_records: dict[str, list[FactRecord]] = pool["per_source_records"]
    sample_lengths: dict[str, Any] = {}
    per_source_raw_leakage: dict[str, Any] = {}

    for src, recs in per_source_records.items():
        leak = check_zero_leakage(recs)
        per_source_raw_leakage[src] = {
            "passed": leak["passed"],
            "duplicate_edited_pairs": len(leak["duplicate_edited_pairs"]),
            "subject_overlaps": len(leak["subject_overlaps"]),
            "subject_relation_overlaps": len(leak["subject_relation_overlaps"]),
        }
        sample_lengths[src] = {
            "prompt_chars": _length_stats([len(r.prompt) for r in recs]),
            "o_old_chars": _length_stats([len(r.o_old) for r in recs]),
            "o_new_chars": _length_stats([len(r.o_new) for r in recs]),
            "locality_prompt_chars": _length_stats([len(r.locality_prompt) for r in recs]),
            "paraphrase_count": _length_stats([len(r.paraphrase_prompts) for r in recs]),
        }

    combined_raw_leak = check_zero_leakage(pool["records"])
    placeholder_tokens = {"__ELICIT_PRE_EDIT__", "__COUNTERFACTUAL_PENDING__"}
    placeholder_o_old_count = sum(
        1
        for r in pool["records"]
        if not r.o_old.strip() or r.o_old.strip() in placeholder_tokens
    )
    mquake_records = per_source_records.get("mquake", [])
    mquake_hops = [r.num_hops for r in mquake_records if r.num_hops is not None]
    hop_dist: dict[str, int] = {}
    for h in mquake_hops:
        hop_dist[str(h)] = hop_dist.get(str(h), 0) + 1

    # Verify stratified 300-fact zero-leakage sampler feasibility on the real candidate pool
    # (pre-G0 dry-run using uniform synthetic k_conf=0.9 without downloading any 7B/8B model).
    dry_run_scored = [
        FactRecord.from_dict({**r.to_dict(), "k_conf_llama3": 0.9, "k_conf_qwen25": 0.9})
        for r in pool["records"]
    ]
    dry_run_sampled = sample_300_high_conf(
        dry_run_scored,
        seed=seed,
        kconf_threshold=kconf_threshold,
        mode="joint",
    )
    dry_run_leakage = check_zero_leakage(dry_run_sampled)

    summary_payload: dict[str, Any] = {
        "mode": "PRE_G0_V2_LIGHTWEIGHT_VALIDATION",
        "g0_locked": False,
        "seed": seed,
        "kconf_method": "track_sampling_accuracy",
        "kconf_threshold": kconf_threshold,
        "download_budget": {
            "total_bytes": pool["total_bytes"],
            "total_mb": round(pool["total_bytes"] / (1024 * 1024), 3),
            "max_budget_bytes": max_total_bytes,
            "within_budget": pool["total_bytes"] <= max_total_bytes,
            "per_source_bytes": pool["per_source_bytes"],
        },
        "candidate_counts": {
            "total_valid": pool["summary"]["total_valid"],
            "per_source_attempted": pool["summary"]["per_source_attempted"],
            "per_source_valid": pool["summary"]["per_source_valid"],
        },
        "placeholder_o_old_count": placeholder_o_old_count,
        "mquake_hop_validation": {
            "count": len(mquake_records),
            "min_hops": min(mquake_hops) if mquake_hops else None,
            "max_hops": max(mquake_hops) if mquake_hops else None,
            "all_in_2_to_4": bool(mquake_records)
            and len(mquake_hops) == len(mquake_records)
            and all(2 <= h <= 4 for h in mquake_hops),
            "hop_distribution": hop_dist,
        },
        "schema_validation_pass_rates": pool["summary"]["schema_pass_rates"],
        "leakage_check": {
            "raw_pool_combined": {
                "passed": combined_raw_leak["passed"],
                "duplicate_edited_pairs": len(combined_raw_leak["duplicate_edited_pairs"]),
                "subject_overlaps": len(combined_raw_leak["subject_overlaps"]),
                "subject_relation_overlaps": len(combined_raw_leak["subject_relation_overlaps"]),
            },
            "raw_pool_per_source": per_source_raw_leakage,
            "stratified_300_dry_run": {
                "passed": dry_run_leakage["passed"],
                "selected_count": len(dry_run_sampled),
                "source_counts": {
                    src: sum(1 for r in dry_run_sampled if r.source == src)
                    for src in ("counterfact", "mquake", "wikibigedit")
                },
                "duplicate_edited_pairs": len(dry_run_leakage["duplicate_edited_pairs"]),
                "subject_overlaps": len(dry_run_leakage["subject_overlaps"]),
                "subject_relation_overlaps": len(dry_run_leakage["subject_relation_overlaps"]),
            },
        },
        "sample_lengths": sample_lengths,
    }

    out_path = Path(out_summary_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    return summary_payload


def build_g0_dataset(
    scored_pool_path: str | Path,
    out_facts_path: str | Path,
    out_manifest_path: str | Path,
    sprint_id: str = "p1-factual-fallback-10d",
    seed: int = 42,
    kconf_threshold: float = 0.8,
    kconf_method: str = "track_sampling_accuracy",
    mode: str = "joint",
    locked: bool = False,
    source_targets: dict[str, int] | None = None,
) -> DatasetManifest:
    """Filter, stratify, verify zero leakage, and emit SHA-256 locked G0 DatasetManifest."""
    pool = [FactRecord.from_dict(row) for row in read_jsonl(scored_pool_path)]
    selected = sample_300_high_conf(
        pool,
        seed=seed,
        kconf_threshold=kconf_threshold,
        mode=mode,
        source_targets=source_targets,
    )

    facts_out = Path(out_facts_path)
    write_jsonl(facts_out, [r.to_dict() for r in selected])
    dataset_sha256 = sha256_file(facts_out)

    source_counts: dict[str, int] = {}
    for rec in selected:
        source_counts[rec.source] = source_counts.get(rec.source, 0) + 1

    manifest = DatasetManifest(
        sprint_id=sprint_id,
        seed=seed,
        kconf_threshold=kconf_threshold,
        total_count=len(selected),
        source_counts=source_counts,
        dataset_sha256=dataset_sha256,
        locked=locked,
        kconf_method=kconf_method,
    )
    manifest_out = Path(out_manifest_path)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(manifest.to_dict(), indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build stratified G0 300-fact dataset manifest.")
    parser.add_argument("--config", default="configs/sprint_p1.yaml")
    parser.add_argument("--scored-pool", required=True)
    parser.add_argument("--out-facts", default="data/manifests/g0_facts.jsonl")
    parser.add_argument("--out-manifest", default="data/manifests/g0_dataset_manifest.json")
    parser.add_argument("--mode", default="joint", choices=["joint", "llama3", "qwen25", "either"])
    parser.add_argument("--lock", action="store_true")
    args = parser.parse_args()

    cfg = load_sprint_config(args.config)
    if args.lock and not cfg.get("gates", {}).get("g0_locked", False):
        raise RuntimeError("Refusing to lock dataset while configs/sprint_p1.yaml gates.g0_locked is false")

    ds_cfg = cfg["datasets"]
    targets = {
        "counterfact": int(ds_cfg["counterfact"]["target_count"]),
        "mquake": int(ds_cfg["mquake"]["target_count"]),
        "wikibigedit": int(ds_cfg["wikibigedit"]["target_count"]),
    }
    manifest = build_g0_dataset(
        scored_pool_path=args.scored_pool,
        out_facts_path=args.out_facts,
        out_manifest_path=args.out_manifest,
        sprint_id=cfg["sprint_id"],
        seed=int(ds_cfg["seed"]),
        kconf_threshold=float(ds_cfg["kconf_threshold"]),
        kconf_method=str(ds_cfg.get("kconf_method", "track_sampling_accuracy")),
        mode=args.mode,
        locked=args.lock,
        source_targets=targets,
    )
    print(json.dumps(manifest.to_dict(), indent=2))


if __name__ == "__main__":
    main()
