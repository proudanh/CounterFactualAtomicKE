#!/usr/bin/env python3
"""Inspect bmtt.iec hardware, disk, and Hugging Face state against sprint_p1.yaml thresholds."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.schemas import load_sprint_config

BYTES_PER_GIB = 1024 ** 3
MIB_PER_GIB = 1024.0


def inspect_gpus() -> dict[str, Any]:
    """Query nvidia-smi for GPU VRAM stats (in GiB)."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=10)
    except (FileNotFoundError, subprocess.SubprocessError) as exc:
        return {
            "available": False,
            "error": str(exc),
            "gpus": [],
            "total_vram_gb": 0.0,
            "max_free_vram_gb": 0.0,
        }

    gpus: list[dict[str, Any]] = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        name = parts[0]
        total_mib, used_mib, free_mib = float(parts[1]), float(parts[2]), float(parts[3])
        gpus.append(
            {
                "name": name,
                "total_vram_gb": round(total_mib / MIB_PER_GIB, 2),
                "used_vram_gb": round(used_mib / MIB_PER_GIB, 2),
                "free_vram_gb": round(free_mib / MIB_PER_GIB, 2),
            }
        )

    total_vram_gb = round(sum(g["total_vram_gb"] for g in gpus), 2)
    max_free_vram_gb = round(max((g["free_vram_gb"] for g in gpus), default=0.0), 2)
    return {
        "available": len(gpus) > 0,
        "gpus": gpus,
        "total_vram_gb": total_vram_gb,
        "max_free_vram_gb": max_free_vram_gb,
    }


def inspect_ram(meminfo_path: Path | str = "/proc/meminfo") -> dict[str, float]:
    """Parse /proc/meminfo for total, free, and available RAM in GiB."""
    kb_values: dict[str, int] = {}
    path = Path(meminfo_path)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if ":" not in line:
                continue
            key, rest = line.split(":", 1)
            tokens = rest.strip().split()
            if tokens and tokens[0].isdigit():
                kb_values[key.strip()] = int(tokens[0])

    kb_to_gib = 1024.0 * 1024.0
    total_gb = round(kb_values.get("MemTotal", 0) / kb_to_gib, 2)
    free_gb = round(kb_values.get("MemFree", 0) / kb_to_gib, 2)
    available_gb = round(kb_values.get("MemAvailable", kb_values.get("MemFree", 0)) / kb_to_gib, 2)
    return {
        "total_ram_gb": total_gb,
        "free_ram_gb": free_gb,
        "available_ram_gb": available_gb,
    }


def inspect_disk(mount: str = "/") -> dict[str, float]:
    """Check disk usage in GiB for the specified mount point."""
    usage = shutil.disk_usage(mount)
    return {
        "mount": mount,
        "total_gb": round(usage.total / BYTES_PER_GIB, 2),
        "used_gb": round(usage.used / BYTES_PER_GIB, 2),
        "free_gb": round(usage.free / BYTES_PER_GIB, 2),
    }


def inspect_hf_state(
    cfg: dict[str, Any],
    hf_home: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Inspect Hugging Face authentication presence and cached models without reading secrets."""
    home = hf_home or Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    token_path = home / "token"
    token_file_exists = token_path.is_file() and token_path.stat().st_size > 0
    env_hf_token_set = bool(os.environ.get("HF_TOKEN", "").strip())

    hub_dir = home / "hub"
    cached_models: list[dict[str, Any]] = []
    if hub_dir.is_dir():
        for entry in sorted(hub_dir.iterdir()):
            if entry.is_dir() and entry.name.startswith("models--"):
                repo_id = entry.name[len("models--") :].replace("--", "/", 1)
                cached_models.append({"repo_id": repo_id, "cache_dir": str(entry)})

    cached_ids = {m["repo_id"] for m in cached_models}
    configured_models_cached = {
        model_key: (model_cfg.get("hf_id") in cached_ids)
        for model_key, model_cfg in cfg.get("models", {}).items()
    }

    hf_auth = {
        "token_file_path": str(token_path),
        "token_file_exists": token_file_exists,
        "env_hf_token_set": env_hf_token_set,
        "authenticated": token_file_exists or env_hf_token_set,
        "configured_models_cached": configured_models_cached,
    }
    return hf_auth, cached_models


def collect_resource_report(config_path: Path | str) -> dict[str, Any]:
    cfg = load_sprint_config(config_path)
    hw = cfg.get("hardware_bmtt", {})
    gpu = inspect_gpus()
    ram = inspect_ram()
    disk_root = inspect_disk("/")
    hf_auth, cached_models = inspect_hf_state(cfg)

    min_disk = float(hw.get("min_free_disk_gb", 0.0))
    min_vram = float(hw.get("min_free_vram_gb", 0.0))
    disk_ok = disk_root["free_gb"] >= min_disk
    vram_ok = gpu["max_free_vram_gb"] >= min_vram

    warnings: list[str] = []
    if not disk_ok:
        warnings.append(
            f"Root disk free {disk_root['free_gb']} GiB < threshold {min_disk} GiB"
        )
    if not vram_ok:
        warnings.append(
            f"Max free GPU VRAM {gpu['max_free_vram_gb']} GiB < threshold {min_vram} GiB"
        )
    llama_cfg = cfg.get("models", {}).get("llama3_8b", {})
    if llama_cfg.get("gated") and not hf_auth["authenticated"]:
        warnings.append("Gated model llama3_8b requires HF token (~/.cache/huggingface/token or HF_TOKEN)")

    return {
        "hostname": socket.gethostname(),
        "expected_host": hw.get("host"),
        "gpu": gpu,
        "ram": ram,
        "disk_root": disk_root,
        "hf_auth": hf_auth,
        "cached_models": cached_models,
        "thresholds": {
            "min_free_disk_gb": min_disk,
            "min_free_vram_gb": min_vram,
            "sequential_model_mode": bool(hw.get("sequential_model_mode", True)),
            "save_deltas_only": bool(hw.get("save_deltas_only", True)),
            "cpu_offload_ram_gb": hw.get("cpu_offload_ram_gb"),
        },
        "checks": {
            "disk_ok": disk_ok,
            "vram_ok": vram_ok,
            "all_ok": disk_ok and vram_ok,
            "warnings": warnings,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check bmtt.iec hardware and HF resources.")
    parser.add_argument(
        "--config",
        default="configs/sprint_p1.yaml",
        help="Path to sprint YAML configuration.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any hardware threshold check fails.",
    )
    args = parser.parse_args(argv)

    report = collect_resource_report(args.config)
    print(json.dumps(report, indent=2))
    if args.strict and not report["checks"]["all_ok"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
