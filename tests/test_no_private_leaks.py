"""Hygiene tests: zero private/internal leaks and warning-free execution of runnable examples."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys

PKG_ROOT = Path(__file__).resolve().parents[1]


def test_no_private_leaks():
    """Verify the standalone MIT package contains zero internal or private references."""
    forbidden_patterns = [
        r"\bavain\b",
        r"\bsvf\b",
        r"\be_?8\b",
        r"\bd_?4\b",
        r"symbyte",
        r"monty3090",
        r"probe\s*\d{2,4}",
        r"crystal_brain",
        r"ramanujan-mining",
        r"/Users/",
        r"\brkc\b",
        r"sparrow_landauer",
        r"cytomic",
        r"mystran",
        r"external_hippocampus",
    ]
    combined = re.compile("|".join(forbidden_patterns), flags=re.IGNORECASE)

    this_file = Path(__file__).resolve()
    offenders: list[str] = []
    for path in sorted(PKG_ROOT.rglob("*")):
        if not path.is_file():
            continue
        if any(
            part in ("__pycache__", ".pytest_cache", ".git") or part.endswith(".egg-info")
            for part in path.parts
        ):
            continue
        if path.resolve() == this_file:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        match = combined.search(text)
        if match is not None:
            offenders.append(f"{path.relative_to(PKG_ROOT)}: matched {match.group(0)!r}")

    assert offenders == [], f"Private/internal references leaked: {offenders}"


def test_examples_run_cleanly_with_warnings_as_errors():
    env = dict(os.environ)
    src_dir = str(PKG_ROOT / "src")
    env["PYTHONPATH"] = f"{src_dir}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir

    for script_name, expected in (
        ("quickstart_memory.py", "Async 1-Step Sidecar:"),
        ("notebook_quickstart.py", "Reloaded stats:"),
        ("cartridge_quickstart.py", "Atomic epochs:"),
    ):
        script_path = PKG_ROOT / "examples" / script_name
        proc = subprocess.run(
            [sys.executable, "-B", "-W", "error", str(script_path)],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        assert expected in proc.stdout, f"Unexpected stdout for {script_name}: {proc.stdout}"
