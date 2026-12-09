#!/usr/bin/env python3
"""CLI entrypoint for running compact delta-based knowledge edits (guarded by Gate G0)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.schemas import FactRecord, load_sprint_config, read_jsonl
from src.editors.alphaedit import AlphaEditEditor, MEMITEditor
from src.editors.anyedit import AnyEditEditor
from src.editors.base import BaseEditor
from src.editors.delta_store import save_deltas
from src.editors.overtone import AlphaEditOvertoneEditor


def build_editor(
    method: str,
    edit_layers: list[int],
    cfg: dict[str, Any] | None = None,
    model_key: str | None = None,
) -> BaseEditor:
    if cfg is not None and model_key is not None and "editors" in cfg:
        if method == "memit":
            return MEMITEditor.from_config(cfg, model_key)
        if method == "alphaedit":
            return AlphaEditEditor.from_config(cfg, model_key)
        if method == "anyedit":
            return AnyEditEditor.from_config(cfg, model_key)
        if method == "alphaedit_overtone":
            return AlphaEditOvertoneEditor.from_config(cfg, model_key)
    if method == "memit":
        return MEMITEditor(edit_layers=edit_layers)
    if method == "alphaedit":
        return AlphaEditEditor(edit_layers=edit_layers)
    if method == "anyedit":
        return AnyEditEditor(edit_layers=edit_layers)
    if method == "alphaedit_overtone":
        return AlphaEditOvertoneEditor(edit_layers=edit_layers)
    raise ValueError(f"Unsupported editing method: {method}")


def check_g0_gate(cfg: dict[str, Any], dry_run: bool) -> tuple[bool, str]:
    """Return (allowed, message) enforcing Gate G0 lock unless --dry-run is passed."""
    g0_locked = cfg.get("gates", {}).get("g0_locked") is True
    if dry_run:
        return True, "Dry-run mode enabled; no model weights downloaded or edited."
    if not g0_locked:
        return (
            False,
            "HARD LOCK GUARD: Gate G0 is not locked (gates.g0_locked != true). "
            "Refusing real 7B/8B edit execution before Gate G0 approval. "
            "Pass --dry-run to validate configuration without executing edits.",
        )
    return True, "Gate G0 locked; real execution permitted."


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run P1 knowledge editing baseline.")
    parser.add_argument("--config", default="configs/sprint_p1.yaml", help="Sprint config YAML.")
    parser.add_argument(
        "--model",
        required=True,
        choices=["llama3_8b", "qwen25_7b"],
        help="Target model key from sprint config.",
    )
    parser.add_argument(
        "--method",
        required=True,
        choices=["memit", "alphaedit", "anyedit", "alphaedit_overtone"],
        help="Editing method.",
    )
    parser.add_argument(
        "--dataset",
        default="data/manifests/g0_dataset.jsonl",
        help="Path to locked G0 dataset JSONL.",
    )
    parser.add_argument(
        "--out-dir",
        default="outputs/edits",
        help="Directory to write compact safetensors deltas + EditDeltaManifest.",
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help="Transformers device_map for sequential model loading.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and print execution plan without loading models.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_sprint_config(args.config)

    allowed, gate_msg = check_g0_gate(cfg, dry_run=args.dry_run)
    if not allowed:
        print(gate_msg, file=sys.stderr)
        return 2

    models_cfg = cfg.get("models", {})
    if args.model not in models_cfg:
        print(f"Model '{args.model}' missing from {args.config}", file=sys.stderr)
        return 2

    model_cfg = models_cfg[args.model]
    edit_layers = [int(x) for x in model_cfg.get("edit_layers", [])]
    if not edit_layers:
        print(f"No edit_layers configured for '{args.model}'", file=sys.stderr)
        return 2

    hw_cfg = cfg.get("hardware_bmtt", {})
    out_dir = Path(args.out_dir) / args.model / args.method

    if args.dry_run:
        summary = {
            "status": "DRY_RUN_OK",
            "message": gate_msg,
            "g0_locked": cfg.get("gates", {}).get("g0_locked") is True,
            "model": args.model,
            "hf_id": model_cfg.get("hf_id"),
            "gated": bool(model_cfg.get("gated", False)),
            "method": args.method,
            "edit_layers": edit_layers,
            "dataset": args.dataset,
            "out_dir": str(out_dir),
            "device_map": args.device_map,
            "sequential_model_mode": bool(hw_cfg.get("sequential_model_mode", True)),
            "save_deltas_only": bool(hw_cfg.get("save_deltas_only", True)),
        }
        print(json.dumps(summary, indent=2))
        return 0

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"Dataset file not found: {dataset_path}", file=sys.stderr)
        return 2

    records = [FactRecord.from_dict(row) for row in read_jsonl(dataset_path)]
    if not records:
        print(f"Dataset file is empty: {dataset_path}", file=sys.stderr)
        return 2

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from src.editors.device_utils import build_pinned_device_map

    hf_id = model_cfg["hf_id"]
    device_map: str | dict[str, int | str] = args.device_map
    if args.device_map == "pinned":
        hf_cfg = AutoConfig.from_pretrained(hf_id)
        device_map = build_pinned_device_map(
            num_layers=int(hf_cfg.num_hidden_layers), edit_layers=edit_layers
        )

    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        dtype=torch.bfloat16,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )
    model.eval()

    editor = build_editor(args.method, edit_layers, cfg=cfg, model_key=args.model)
    preserved_prompts = [rec.locality_prompt for rec in records]
    deltas = editor.edit(
        model=model,
        tokenizer=tokenizer,
        records=records,
        preserved_prompts=preserved_prompts,
    )
    delta_path, manifest = save_deltas(
        deltas=deltas,
        out_dir=out_dir,
        model_key=args.model,
        method=args.method,
        num_facts=len(records),
    )
    result = {
        "status": "EDIT_COMPLETED",
        "delta_path": str(delta_path),
        "manifest": manifest.to_dict(),
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
