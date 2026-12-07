from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_check_bmtt_resources_cli_outputs_valid_json() -> None:
    proc = subprocess.run(
        [sys.executable, "scripts/check_bmtt_resources.py", "--config", "configs/sprint_p1.yaml"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert "hostname" in payload
    assert "gpu" in payload
    assert "ram" in payload
    assert "disk_root" in payload
    assert "hf_auth" in payload
    assert "cached_models" in payload
    assert "thresholds" in payload
    assert "checks" in payload
    assert payload["thresholds"]["min_free_disk_gb"] == 20.0
    assert payload["thresholds"]["min_free_vram_gb"] == 6.0
    # Must never expose raw HF token secret
    assert "token_value" not in payload["hf_auth"]


def _write_unlocked_g0_config(tmp_path: Path) -> Path:
    base_cfg = yaml.safe_load((REPO_ROOT / "configs/sprint_p1.yaml").read_text(encoding="utf-8"))
    base_cfg["gates"]["g0_locked"] = False
    cfg_path = tmp_path / "unlocked_g0.yaml"
    cfg_path.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")
    return cfg_path


def test_run_edits_refuses_real_execution_when_g0_unlocked(tmp_path: Path) -> None:
    unlocked_cfg = _write_unlocked_g0_config(tmp_path)
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_edits.py",
            "--config",
            str(unlocked_cfg),
            "--model",
            "qwen25_7b",
            "--method",
            "alphaedit_overtone",
            "--out-dir",
            str(tmp_path / "out"),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    combined = (proc.stdout + "\n" + proc.stderr).lower()
    assert "g0" in combined or "locked" in combined


def test_run_edits_dry_run_succeeds_when_g0_unlocked(tmp_path: Path) -> None:
    unlocked_cfg = _write_unlocked_g0_config(tmp_path)
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_edits.py",
            "--config",
            str(unlocked_cfg),
            "--model",
            "qwen25_7b",
            "--method",
            "alphaedit_overtone",
            "--dataset",
            "data/manifests/g0_dataset.jsonl",
            "--out-dir",
            str(tmp_path / "out"),
            "--device-map",
            "auto",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["status"] == "DRY_RUN_OK"
    assert payload["model"] == "qwen25_7b"
    assert payload["method"] == "alphaedit_overtone"
    assert payload["g0_locked"] is False
    assert payload["save_deltas_only"] is True


def test_run_edits_refuses_missing_g0_flag_in_config(tmp_path: Path) -> None:
    cfg_path = tmp_path / "bad_cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "models": {"qwen25_7b": {"hf_id": "Qwen/Qwen2.5-7B-Instruct", "edit_layers": [4]}},
                "baselines": ["alphaedit_overtone"],
                "hardware_bmtt": {"save_deltas_only": True},
                "gates": {},
            }
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_edits.py",
            "--config",
            str(cfg_path),
            "--model",
            "qwen25_7b",
            "--method",
            "alphaedit_overtone",
            "--out-dir",
            str(tmp_path / "out"),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0


def test_inspect_hf_state_and_run_edits_helpers(tmp_path: Path) -> None:
    from scripts.check_bmtt_resources import inspect_hf_state
    from scripts.run_edits import build_editor, check_g0_gate

    hf_home = tmp_path / "hf"
    (hf_home / "hub" / "models--meta-llama--Meta-Llama-3-8B-Instruct").mkdir(parents=True)
    (hf_home / "token").write_text("hf_dummy_test_value", encoding="utf-8")

    cfg = {
        "models": {
            "llama3_8b": {"hf_id": "meta-llama/Meta-Llama-3-8B-Instruct", "gated": True},
            "qwen25_7b": {"hf_id": "Qwen/Qwen2.5-7B-Instruct", "gated": False},
        }
    }
    hf_auth, cached = inspect_hf_state(cfg, hf_home=hf_home)
    assert hf_auth["token_file_exists"] is True
    assert hf_auth["authenticated"] is True
    assert hf_auth["configured_models_cached"]["llama3_8b"] is True
    assert hf_auth["configured_models_cached"]["qwen25_7b"] is False
    assert cached[0]["repo_id"] == "meta-llama/Meta-Llama-3-8B-Instruct"

    allowed, _ = check_g0_gate({"gates": {"g0_locked": True}}, dry_run=False)
    assert allowed is True
    for method in ("alphaedit", "anyedit", "alphaedit_overtone"):
        ed = build_editor(method, [0, 1])
        assert ed.method_name == method


def test_smoke_test_efficacy_synthetic_passes() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/smoke_test_efficacy.py",
            "--backend",
            "synthetic",
            "--min-efficacy",
            "0.90",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["status"] == "SMOKE_TEST_PASS"
    assert payload["num_samples"] == 5
    for method in ("alphaedit", "anyedit", "alphaedit_overtone"):
        assert payload["results"][method]["efficacy"] > 0.90


def test_smoke_test_efficacy_hf_blocked_when_g0_unlocked(tmp_path: Path) -> None:
    unlocked_cfg = _write_unlocked_g0_config(tmp_path)
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/smoke_test_efficacy.py",
            "--config",
            str(unlocked_cfg),
            "--backend",
            "hf",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    combined = (proc.stdout + "\n" + proc.stderr).lower()
    assert "g0" in combined or "locked" in combined


def test_benchmark_longform_latency_on_tiny_llama(
    tiny_llama, tiny_tokenizer, sample_fact_records
) -> None:
    from scripts.smoke_test_efficacy import benchmark_longform_latency

    tiny_llama.config.pad_token_id = tiny_tokenizer.pad_token_id
    tiny_llama.config.eos_token_id = tiny_tokenizer.eos_token_id
    metrics = benchmark_longform_latency(
        tiny_llama,
        tiny_tokenizer,
        sample_fact_records[0],
        max_new_tokens=12,
        min_new_tokens=8,
        budget_seconds=30.0,
    )
    assert metrics["tokens_generated"] >= 8
    assert metrics["longform_200tok_seconds"] >= 0.0
    assert metrics["tokens_per_sec"] > 0.0
    assert metrics["passes_speed_budget"] is True
