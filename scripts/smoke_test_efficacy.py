#!/usr/bin/env python3
"""5-sample CounterFact efficacy smoke test for AlphaEdit, AnyEdit, and AlphaEdit+OVERTONE."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_edits import check_g0_gate
from src.common.schemas import FactRecord, load_sprint_config, read_jsonl
from src.editors.alphaedit import AlphaEditEditor
from src.editors.anyedit import AnyEditEditor
from src.editors.base import BaseEditor
from src.editors.delta_store import apply_deltas, revert_deltas
from src.editors.device_utils import build_pinned_device_map
from src.editors.overtone import AlphaEditOvertoneEditor


class _SyntheticTokenizer:
    """Offline deterministic word tokenizer for CPU synthetic smoke testing."""

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2
        self._vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1, "<bos>": 2}
        self._next_id = 3

    def _tok_id(self, tok: str) -> int:
        if tok not in self._vocab:
            if self._next_id < self.vocab_size:
                idx = self._next_id
                self._next_id += 1
            else:
                idx = 3 + (sum(ord(c) for c in tok) % (self.vocab_size - 3))
            self._vocab[tok] = idx
        return self._vocab[tok]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [self._tok_id(p) for p in text.strip().split()]
        return ([self.bos_token_id] + ids) if add_special_tokens else ids


def _synthetic_counterfact_records(num_samples: int) -> list[FactRecord]:
    samples = [
        (
            "cf_smoke_1",
            "Eiffel Tower",
            "located in",
            "The Eiffel Tower is located in",
            "Paris",
            "Rome",
            "The Colosseum stands in",
            "Italy",
        ),
        (
            "cf_smoke_2",
            "Mount Fuji",
            "country",
            "Mount Fuji is a peak in",
            "Japan",
            "Canada",
            "The Nile flows through",
            "Egypt",
        ),
        (
            "cf_smoke_3",
            "Apollo 11",
            "agency",
            "Apollo 11 was launched by",
            "NASA",
            "ESA",
            "CERN operates near",
            "Geneva",
        ),
        (
            "cf_smoke_4",
            "Marie Curie",
            "field",
            "Marie Curie won a prize in",
            "Physics",
            "Literature",
            "Euclid wrote works on",
            "Geometry",
        ),
        (
            "cf_smoke_5",
            "Amazon River",
            "continent",
            "The Amazon River runs across",
            "South",
            "Europe",
            "Lake Baikal lies in",
            "Siberia",
        ),
    ]
    records: list[FactRecord] = []
    for i in range(num_samples):
        fid, subj, rel, prompt, o_old, o_new, loc_p, loc_t = samples[i % len(samples)]
        if i >= len(samples):
            fid = f"{fid}_{i}"
            subj = f"{subj}_{i}"
            prompt = f"{subj} {rel}"
        records.append(
            FactRecord(
                fact_id=fid,
                source="counterfact",
                subject=subj,
                relation=rel,
                prompt=prompt,
                paraphrase_prompts=[prompt],
                o_old=o_old,
                o_new=o_new,
                locality_prompt=loc_p,
                locality_target=loc_t,
                k_conf_llama3=0.95,
                k_conf_qwen25=0.95,
            )
        )
    return records


def _sequence_prob(model: Any, tokenizer: Any, prompt: str, target: str) -> float:
    input_device = BaseEditor.get_input_device(model)
    p_ids = tokenizer.encode(prompt, add_special_tokens=True)
    t_ids = BaseEditor.encode_target_tokens(tokenizer, prompt, target)
    full = torch.tensor([p_ids + t_ids], dtype=torch.long, device=input_device)
    with torch.no_grad():
        logits = model(input_ids=full, use_cache=False).logits[0]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    start = len(p_ids) - 1
    avg_lp = sum(float(log_probs[start + j, tid].item()) for j, tid in enumerate(t_ids)) / max(
        1, len(t_ids)
    )
    return float(torch.exp(torch.tensor(avg_lp)).item())


def _greedy_matches_target(model: Any, tokenizer: Any, prompt: str, target: str) -> bool:
    input_device = BaseEditor.get_input_device(model)
    p_ids = tokenizer.encode(prompt, add_special_tokens=True)
    t_ids = BaseEditor.encode_target_tokens(tokenizer, prompt, target)
    full = torch.tensor([p_ids + t_ids], dtype=torch.long, device=input_device)
    with torch.no_grad():
        logits = model(input_ids=full, use_cache=False).logits[0]
    start = len(p_ids) - 1
    preds = [int(logits[start + j].argmax(dim=-1).item()) for j in range(len(t_ids))]
    return preds == t_ids


def evaluate_efficacy(
    model: Any,
    tokenizer: Any,
    records: list[FactRecord],
) -> dict[str, Any]:
    per_sample: list[dict[str, Any]] = []
    passed = 0
    top1_passed = 0
    for rec in records:
        p_new = _sequence_prob(model, tokenizer, rec.prompt, rec.o_new)
        p_old = _sequence_prob(model, tokenizer, rec.prompt, rec.o_old)
        top1_ok = _greedy_matches_target(model, tokenizer, rec.prompt, rec.o_new)
        ok = p_new > p_old
        if ok:
            passed += 1
        if top1_ok:
            top1_passed += 1
        per_sample.append(
            {
                "fact_id": rec.fact_id,
                "p_o_new": round(p_new, 6),
                "p_o_old": round(p_old, 6),
                "top1_matches_o_new": top1_ok,
                "efficacy_pass": ok,
            }
        )
    efficacy = passed / max(1, len(records))
    top1_acc = top1_passed / max(1, len(records))
    return {
        "efficacy": round(efficacy, 4),
        "top1_acc": round(top1_acc, 4),
        "passed_count": passed,
        "total_count": len(records),
        "per_sample": per_sample,
    }


def benchmark_longform_latency(
    model: Any,
    tokenizer: Any,
    record: FactRecord,
    max_new_tokens: int = 200,
    min_new_tokens: int = 150,
    budget_seconds: float = 30.0,
) -> dict[str, Any]:
    """Run a single greedy long-form generation benchmark and measure latency/VRAM."""
    from src.eval.prompts import build_longform_prompt

    prompt = build_longform_prompt(record)
    input_device = BaseEditor.get_input_device(model)
    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(input_device)
    attn = (
        encoded["attention_mask"]
        if isinstance(encoded, dict) or hasattr(encoded, "keys") and "attention_mask" in encoded
        else getattr(encoded, "attention_mask", None)
    )
    gen_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "max_new_tokens": max_new_tokens,
        "min_new_tokens": min_new_tokens,
        "do_sample": False,
        "use_cache": True,
    }
    if attn is not None:
        gen_kwargs["attention_mask"] = attn.to(input_device)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(0)

    t0 = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(**gen_kwargs)
    elapsed = time.perf_counter() - t0

    tokens_generated = int(output_ids.shape[1] - input_ids.shape[1])
    vram_peak_gb = (
        round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    return {
        "longform_200tok_seconds": round(elapsed, 3),
        "tokens_generated": tokens_generated,
        "tokens_per_sec": round(tokens_generated / max(elapsed, 1e-6), 2),
        "vram_peak_gb": vram_peak_gb,
        "passes_speed_budget": elapsed <= budget_seconds,
    }


def run_smoke_test(
    cfg: dict[str, Any],
    backend: str,
    min_efficacy: float,
    num_samples: int,
    model_key: str = "qwen25_7b",
    dataset_path: str | None = None,
) -> tuple[int, dict[str, Any]]:
    if backend == "hf":
        allowed, gate_msg = check_g0_gate(cfg, dry_run=False)
        if not allowed:
            return 2, {"status": "BLOCKED_G0", "message": gate_msg}

    pinned_cuda_layers: list[int] | None = None
    longform_benchmark: dict[str, Any] | None = None

    if backend == "synthetic":
        torch.manual_seed(42)
        tiny_cfg = LlamaConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            initializer_range=0.2,
        )
        model = LlamaForCausalLM(tiny_cfg)
        model.eval()
        tokenizer: Any = _SyntheticTokenizer(vocab_size=128)
        records = _synthetic_counterfact_records(num_samples)
        preserved_prompts = [rec.locality_prompt for rec in records]
        editors = {
            "alphaedit": AlphaEditEditor(
                edit_layers=[0, 1],
                num_steps=40,
                lr=0.5,
                L2=1e-4,
                nullspace_threshold=1e-5,
                kl_factor=0.0625,
                clamp_norm_factor=4.0,
                v_weight_decay=1e-4,
            ),
            "anyedit": AnyEditEditor(
                edit_layers=[0, 1],
                window_size=40,
                overlap=0,
                num_steps=40,
                lr=0.5,
                L2=1e-4,
                nullspace_threshold=1e-5,
                kl_factor=0.0625,
                clamp_norm_factor=4.0,
                v_weight_decay=1e-4,
            ),
            "alphaedit_overtone": AlphaEditOvertoneEditor(
                edit_layers=[0, 1],
                epsilon=0.05,
                lam=0.1,
                filter_top_n=10,
                num_steps=40,
                lr=0.5,
                L2=1e-4,
                nullspace_threshold=1e-5,
                kl_factor=0.0625,
                clamp_norm_factor=4.0,
                v_weight_decay=1e-4,
            ),
        }
    else:
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        if dataset_path:
            all_records = [FactRecord.from_dict(r) for r in read_jsonl(dataset_path)]
            records = [r for r in all_records if r.source == "counterfact"][:num_samples]
        else:
            from data.pipeline.loaders import load_counterfact

            records = load_counterfact(max_rows=50, cache_dir="data/raw_cache")[:num_samples]

        if len(records) < num_samples:
            raise ValueError(f"Expected >= {num_samples} CounterFact records, got {len(records)}")

        preserved_prompts = [rec.locality_prompt for rec in records]
        model_cfg = cfg["models"][model_key]
        hf_id = model_cfg["hf_id"]
        edit_layers = [int(x) for x in model_cfg["edit_layers"]]
        hf_cfg = AutoConfig.from_pretrained(hf_id)
        pinned_map = build_pinned_device_map(
            num_layers=int(hf_cfg.num_hidden_layers), edit_layers=edit_layers
        )
        pinned_cuda_layers = sorted(
            int(k.split(".")[-1])
            for k, v in pinned_map.items()
            if k.startswith("model.layers.") and v == 0
        )

        tokenizer = AutoTokenizer.from_pretrained(hf_id)
        model = AutoModelForCausalLM.from_pretrained(
            hf_id,
            dtype=torch.bfloat16,
            device_map=pinned_map,
            low_cpu_mem_usage=True,
        )
        model.eval()
        editors = {
            "alphaedit": AlphaEditEditor.from_config(cfg, model_key),
            "anyedit": AnyEditEditor.from_config(cfg, model_key),
            "alphaedit_overtone": AlphaEditOvertoneEditor.from_config(cfg, model_key),
        }

    if backend == "hf":
        longform_benchmark = benchmark_longform_latency(model, tokenizer, records[0])
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results: dict[str, Any] = {}
    all_passed = True
    for method_name, editor in editors.items():
        try:
            deltas = editor.edit(
                model=model,
                tokenizer=tokenizer,
                records=records,
                preserved_prompts=preserved_prompts,
            )
            originals = apply_deltas(model, deltas)
            try:
                res = evaluate_efficacy(model, tokenizer, records)
            finally:
                revert_deltas(model, deltas, originals=originals)
            res["meets_threshold"] = res["efficacy"] >= min_efficacy
        except RuntimeError as exc:
            all_passed = False
            results[method_name] = {
                "efficacy": 0.0,
                "passed_count": 0,
                "total_count": len(records),
                "meets_threshold": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        if not res["meets_threshold"]:
            all_passed = False
        results[method_name] = res
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    status = "SMOKE_TEST_PASS" if all_passed else "SMOKE_TEST_FAIL"
    payload: dict[str, Any] = {
        "status": status,
        "backend": backend,
        "num_samples": len(records),
        "min_efficacy": min_efficacy,
        "results": results,
    }
    if pinned_cuda_layers is not None:
        payload["pinned_cuda_layers"] = pinned_cuda_layers
    if longform_benchmark is not None:
        payload["longform_benchmark"] = longform_benchmark
    return (0 if all_passed else 1), payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="5-sample CounterFact efficacy smoke test.")
    parser.add_argument("--config", default="configs/sprint_p1.yaml")
    parser.add_argument("--backend", choices=["synthetic", "hf"], default="synthetic")
    parser.add_argument("--model", choices=["llama3_8b", "qwen25_7b"], default="qwen25_7b")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--min-efficacy", type=float, default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = load_sprint_config(args.config)
    smoke_cfg = cfg.get("smoke_test", {})
    min_efficacy = (
        float(args.min_efficacy)
        if args.min_efficacy is not None
        else float(smoke_cfg.get("min_efficacy", 0.90))
    )
    num_samples = (
        int(args.num_samples)
        if args.num_samples is not None
        else int(smoke_cfg.get("num_samples", 5))
    )

    code, payload = run_smoke_test(
        cfg=cfg,
        backend=args.backend,
        min_efficacy=min_efficacy,
        num_samples=num_samples,
        model_key=args.model,
        dataset_path=args.dataset,
    )
    stream = sys.stderr if code == 2 else sys.stdout
    print(json.dumps(payload, indent=2), file=stream)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
