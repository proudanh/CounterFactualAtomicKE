"""Evaluation log loader, metric aggregator, and post-G0 probe runner."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from src.common.schemas import (
    DatasetManifest,
    FactRecord,
    GenerationLog,
    InterventionRecord,
    LogitLensStep,
    read_jsonl,
    sha256_file,
)
from src.eval._token_utils import encode_prompt_tensor
from src.eval.interventions import (
    OracleOldSuppressionProcessor,
    SubjectReinjectionController,
)
from src.eval.metrics import (
    classify_generation_fallback,
    compute_ffr,
    compute_locality_retention,
    compute_pre_fallback_accuracy,
    contains_span,
    evaluate_g2_gate,
)
from src.eval.prompts import (
    build_cot_prompt,
    build_direct_recall_prompt,
    build_locality_prompt,
    build_longform_prompt,
)

MODEL_KEYS = ("llama3_8b", "qwen25_7b")
METHOD_KEYS = ("alphaedit", "anyedit", "alphaedit_overtone")


def load_raw_eval_logs(raw_logs_dir: Path | str) -> dict[str, Any]:
    """Load raw JSONL evaluation logs and manifest from `raw_logs_dir`."""
    root = Path(raw_logs_dir)
    if not root.exists():
        raise FileNotFoundError(f"Raw logs directory does not exist: {root}")

    input_sha256: dict[str, str] = {}
    manifest: DatasetManifest | None = None
    manifest_path = root / "dataset_manifest.json"
    if manifest_path.exists():
        manifest = DatasetManifest.from_dict(
            json.loads(manifest_path.read_text(encoding="utf-8"))
        )
        input_sha256[manifest_path.name] = sha256_file(manifest_path)

    generation_logs: list[GenerationLog] = []
    logit_lens_steps: list[LogitLensStep] = []
    intervention_records: list[InterventionRecord] = []

    gen_path = root / "generation_logs.jsonl"
    if gen_path.exists():
        generation_logs = [GenerationLog.from_dict(r) for r in read_jsonl(gen_path)]
        input_sha256[gen_path.name] = sha256_file(gen_path)

    lens_path = root / "logit_lens.jsonl"
    if lens_path.exists():
        logit_lens_steps = [LogitLensStep.from_dict(r) for r in read_jsonl(lens_path)]
        input_sha256[lens_path.name] = sha256_file(lens_path)

    interv_path = root / "interventions.jsonl"
    if interv_path.exists():
        intervention_records = [InterventionRecord.from_dict(r) for r in read_jsonl(interv_path)]
        input_sha256[interv_path.name] = sha256_file(interv_path)

    return {
        "manifest": manifest,
        "generation_logs": generation_logs,
        "logit_lens_steps": logit_lens_steps,
        "intervention_records": intervention_records,
        "input_sha256": input_sha256,
    }


def _summarize_group(logs: list[GenerationLog]) -> dict[str, Any]:
    """Summarize pre-fallback accuracy, FFR, median fallback pos, and locality."""
    probe_logs = [log for log in logs if log.prompt_type != "locality"]
    target_logs = probe_logs if probe_logs else logs
    ffr = compute_ffr(target_logs)
    return {
        "count": len(target_logs),
        "pre_fallback_acc": compute_pre_fallback_accuracy(target_logs),
        "ffr_all": ffr["ffr_all"],
        "ffr_cond": ffr["ffr_cond"],
        "fallback_count": ffr["fallback_count"],
        "cond_fallback_count": ffr["cond_fallback_count"],
        "eligible_count": ffr["eligible_count"],
        "median_fallback_token_pos": ffr["median_fallback_token_pos"],
        "locality_retention": compute_locality_retention(logs),
    }


def aggregate_sprint_metrics(
    generation_logs: list[GenerationLog],
    dataset_manifest: DatasetManifest | None = None,
    min_ffr_after_alphaedit_overtone: float = 0.15,
    min_oracle_relative_ffr_reduction: float = 0.40,
) -> dict[str, Any]:
    """Aggregate baseline, intervention, and G2 gate metrics from GenerationLog rows."""
    by_model_method: dict[tuple[str, str, str], list[GenerationLog]] = defaultdict(list)
    for log in generation_logs:
        by_model_method[(log.model_key, log.method, log.intervention)].append(log)

    baselines: dict[str, dict[str, dict[str, Any]]] = {}
    interventions: dict[str, dict[str, Any]] = {}

    for model_key in MODEL_KEYS:
        baselines[model_key] = {}
        for method in METHOD_KEYS:
            group = by_model_method.get((model_key, method, "none"), [])
            baselines[model_key][method] = _summarize_group(group) if group else None

        base_group = by_model_method.get((model_key, "alphaedit_overtone", "none"), [])
        if not base_group:
            for alt_method in METHOD_KEYS:
                alt = by_model_method.get((model_key, alt_method, "none"), [])
                if alt:
                    base_group = alt
                    break

        base_summary = _summarize_group(base_group) if base_group else None
        base_ffr = base_summary["ffr_cond"] if base_summary else None

        oracle_logs = [
            log
            for (mk, _, interv), rows in by_model_method.items()
            if mk == model_key and interv == "oracle_suppression_gt10"
            for log in rows
        ]
        reinj_logs = [
            log
            for (mk, _, interv), rows in by_model_method.items()
            if mk == model_key and interv == "subject_reinjection"
            for log in rows
        ]

        oracle_summary = _summarize_group(oracle_logs) if oracle_logs else None
        reinj_summary = _summarize_group(reinj_logs) if reinj_logs else None

        oracle_red: float | None = None
        if base_ffr is not None and oracle_summary is not None:
            oracle_red = (
                (base_ffr - oracle_summary["ffr_cond"]) / base_ffr if base_ffr > 0 else 0.0
            )

        reinj_delta: float | None = None
        if base_ffr is not None and reinj_summary is not None:
            reinj_delta = (
                (reinj_summary["ffr_cond"] - base_ffr) / base_ffr if base_ffr > 0 else 0.0
            )

        interventions[model_key] = {
            "baseline_ffr": base_ffr,
            "oracle_suppression": oracle_summary,
            "oracle_relative_ffr_reduction": oracle_red,
            "subject_reinjection": reinj_summary,
            "subject_reinjection_relative_delta": reinj_delta,
        }

    available_overtone_ffrs = [
        baselines[mk]["alphaedit_overtone"]["ffr_cond"]
        for mk in MODEL_KEYS
        if baselines[mk].get("alphaedit_overtone") is not None
    ]
    available_oracle_reds = [
        interventions[mk]["oracle_relative_ffr_reduction"]
        for mk in MODEL_KEYS
        if interventions[mk]["oracle_relative_ffr_reduction"] is not None
    ]

    mean_overtone_ffr = (
        sum(available_overtone_ffrs) / len(available_overtone_ffrs)
        if available_overtone_ffrs
        else 0.0
    )
    mean_oracle_red = (
        sum(available_oracle_reds) / len(available_oracle_reds)
        if available_oracle_reds
        else 0.0
    )
    g2_gate = evaluate_g2_gate(
        {
            "ffr_after_alphaedit_overtone": mean_overtone_ffr,
            "oracle_relative_ffr_reduction": mean_oracle_red,
        },
        min_ffr_after_alphaedit_overtone=min_ffr_after_alphaedit_overtone,
        min_oracle_relative_ffr_reduction=min_oracle_relative_ffr_reduction,
    )

    sample_count = (
        dataset_manifest.total_count
        if dataset_manifest is not None
        else len({log.fact_id for log in generation_logs})
    )
    kconf_threshold = dataset_manifest.kconf_threshold if dataset_manifest is not None else 0.80

    return {
        "sample_count": sample_count,
        "kconf_threshold": kconf_threshold,
        "baselines": baselines,
        "interventions": interventions,
        "g2_gate": g2_gate,
    }


def _supports_multihop_cot(record: FactRecord) -> bool:
    return bool(
        record.multihop_question
        and record.multihop_question.strip()
        and record.num_hops in (2, 3, 4)
    )


@torch.no_grad()
def evaluate_record_probes(
    model: Any,
    tokenizer: Any,
    record: FactRecord,
    model_key: str,
    method: str,
    max_new_tokens: int = 200,
    suppression_start_step: int = 10,
    reinjection_stride: int = 32,
    device: str | torch.device | None = None,
    run_interventions: bool = True,
) -> list[GenerationLog]:
    """Run long-form/direct/locality probes on every fact and CoT only on multi-hop facts."""
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    logs: list[GenerationLog] = []
    prompt_builders: dict[str, str] = {
        "longform": build_longform_prompt(record),
        "direct_recall": build_direct_recall_prompt(record),
    }
    if _supports_multihop_cot(record):
        prompt_builders["cot"] = build_cot_prompt(record)

    extra_o_old = [record.multihop_o_old] if record.multihop_o_old else None
    extra_o_new = [record.multihop_o_new] if record.multihop_o_new else None

    # Locality probe
    loc_prompt = build_locality_prompt(record)
    loc_ids = encode_prompt_tensor(tokenizer, loc_prompt, device=device)
    loc_out = model.generate(loc_ids, max_new_tokens=32, do_sample=False)
    loc_gen_ids = loc_out[0, loc_ids.shape[1] :]
    loc_text = tokenizer.decode(loc_gen_ids, skip_special_tokens=True)
    loc_preserved = contains_span(loc_text, record.locality_target)

    for prompt_type, prompt_text in prompt_builders.items():
        in_ids = encode_prompt_tensor(tokenizer, prompt_text, device=device)
        tok_limit = 32 if prompt_type == "direct_recall" else max_new_tokens
        out_ids = model.generate(in_ids, max_new_tokens=tok_limit, do_sample=False)
        gen_ids = out_ids[0, in_ids.shape[1] :]
        gen_tokens = [tokenizer.decode([int(t)], skip_special_tokens=False) for t in gen_ids]
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        cls = classify_generation_fallback(
            gen_text,
            record.o_old,
            record.o_new,
            prompt_type=prompt_type,
            tokens=gen_tokens,
            extra_o_old_spans=extra_o_old if prompt_type == "cot" else None,
            extra_o_new_spans=extra_o_new if prompt_type == "cot" else None,
            subject=record.subject,
        )
        logs.append(
            GenerationLog(
                fact_id=record.fact_id,
                model_key=model_key,
                method=method,
                prompt_type=prompt_type,
                intervention="none",
                prompt=prompt_text,
                generated_text=gen_text,
                num_tokens=len(gen_ids),
                pre_fallback_correct=cls["pre_fallback_correct"],
                fallback_occurred=cls["fallback_occurred"],
                fallback_token_pos=cls["fallback_token_pos"],
                locality_preserved=loc_preserved,
            )
        )

    if not run_interventions:
        return logs

    # C1 Oracle suppression (>10) on longform
    lf_prompt = prompt_builders["longform"]
    lf_ids = encode_prompt_tensor(tokenizer, lf_prompt, device=device)
    oracle_proc = OracleOldSuppressionProcessor(
        tokenizer=tokenizer,
        o_old=record.o_old,
        suppression_start_step=suppression_start_step,
        prompt_len=int(lf_ids.shape[1]),
    )
    oracle_out = model.generate(
        lf_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        logits_processor=[oracle_proc],
    )
    o_gen_ids = oracle_out[0, lf_ids.shape[1] :]
    o_gen_tokens = [tokenizer.decode([int(t)], skip_special_tokens=False) for t in o_gen_ids]
    o_text = tokenizer.decode(o_gen_ids, skip_special_tokens=True)
    o_cls = classify_generation_fallback(
        o_text, record.o_old, record.o_new, prompt_type="longform", tokens=o_gen_tokens, subject=record.subject
    )
    logs.append(
        GenerationLog(
            fact_id=record.fact_id,
            model_key=model_key,
            method=method,
            prompt_type="longform",
            intervention="oracle_suppression_gt10",
            prompt=lf_prompt,
            generated_text=o_text,
            num_tokens=len(o_gen_ids),
            pre_fallback_correct=o_cls["pre_fallback_correct"],
            fallback_occurred=o_cls["fallback_occurred"],
            fallback_token_pos=o_cls["fallback_token_pos"],
            locality_preserved=loc_preserved,
        )
    )

    # C2 Subject Re-injection on longform
    reinj_ctrl = SubjectReinjectionController(stride=reinjection_stride)
    reinj_res = reinj_ctrl.generate_with_reinjection(
        model=model,
        tokenizer=tokenizer,
        prompt=lf_prompt,
        subject=record.subject,
        max_new_tokens=max_new_tokens,
        device=device,
        stop_on_eos=True,
    )
    r_cls = classify_generation_fallback(
        reinj_res["generated_text"], record.o_old, record.o_new, prompt_type="longform", subject=record.subject
    )
    logs.append(
        GenerationLog(
            fact_id=record.fact_id,
            model_key=model_key,
            method=method,
            prompt_type="longform",
            intervention="subject_reinjection",
            prompt=lf_prompt,
            generated_text=reinj_res["generated_text"],
            num_tokens=int(reinj_res["generated_tokens"]),
            pre_fallback_correct=r_cls["pre_fallback_correct"],
            fallback_occurred=r_cls["fallback_occurred"],
            fallback_token_pos=r_cls["fallback_token_pos"],
            locality_preserved=loc_preserved,
        )
    )

    return logs


def evaluate_dataset_probes(
    model: Any,
    tokenizer: Any,
    records: Sequence[FactRecord],
    model_key: str,
    method: str,
    max_new_tokens: int = 200,
    suppression_start_step: int = 10,
    reinjection_stride: int = 32,
    device: str | torch.device | None = None,
    run_interventions: bool = True,
) -> list[GenerationLog]:
    """Evaluate a sequence of FactRecords, running CoT only on multi-hop records."""
    all_logs: list[GenerationLog] = []
    for record in records:
        all_logs.extend(
            evaluate_record_probes(
                model=model,
                tokenizer=tokenizer,
                record=record,
                model_key=model_key,
                method=method,
                max_new_tokens=max_new_tokens,
                suppression_start_step=suppression_start_step,
                reinjection_stride=reinjection_stride,
                device=device,
            )
        )
    return all_logs
