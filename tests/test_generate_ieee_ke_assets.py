"""Tests for scripts/generate_ieee_ke_assets.py Living-LaTeX provenance and hygiene."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_ieee_ke_assets import main as generate_main  # noqa: E402
from src.common.schemas import sha256_file  # noqa: E402


def test_generate_ieee_ke_assets_runs_and_verifies_provenance() -> None:
    assert generate_main() == 0

    gen_dir = REPO_ROOT / "paper/ieee_scopus/generated"
    metrics_text = (gen_dir / "metrics.tex").read_text(encoding="utf-8")
    macro_names = re.findall(r"\\newcommand\{\\([^}]+)\}", metrics_text)
    assert len(macro_names) >= 40
    for name in macro_names:
        assert not any(ch.isdigit() for ch in name), f"Macro {name} contains digit"

    prov = json.loads((gen_dir / "provenance.json").read_text(encoding="utf-8"))
    for entry in list(prov["raw_sources"].values()) + list(prov["generated_outputs"].values()):
        fp = REPO_ROOT / entry["path"]
        assert fp.exists()
        assert sha256_file(fp) == entry["sha256"]
