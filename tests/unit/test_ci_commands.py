"""scripts/release/ci_commands.py: the commands ci_local.sh runs are parsed from the staged ci.yml."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REL = Path(__file__).resolve().parents[2] / "scripts" / "release"
if not (REL / "ci_commands.py").is_file():
    pytest.skip("scripts/release not present (public tree)", allow_module_level=True)
sys.path.insert(0, str(REL))
import ci_commands as cc  # noqa: E402

SAMPLE = """name: CI
on:
  workflow_dispatch:
jobs:
  test:
    runs-on: macos-26
    env:
      # comment
      HF_HUB_OFFLINE: "1"
      PIP_DISABLE_PIP_VERSION_CHECK: "1"
    steps:
      - uses: actions/checkout@v7

      # Editable install.
      - name: Install
        run: python -m pip install -e ".[heic,dev]"

      - name: Lint
        run: ruff check summicron/

      - name: FAST suite
        run: python -m pytest tests/ -m "not slow" -n auto --dist loadfile -q -rs
"""


def test_extracts_install_fast_and_env():
    assert cc.step_run(SAMPLE, "Install") == 'python -m pip install -e ".[heic,dev]"'
    assert cc.step_run(SAMPLE, "FAST suite") == 'python -m pytest tests/ -m "not slow" -n auto --dist loadfile -q -rs'
    assert cc.job_env(SAMPLE) == {"HF_HUB_OFFLINE": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1"}


def test_step_does_not_leak_into_next_step():
    txt = SAMPLE.replace('        run: python -m pip install -e ".[heic,dev]"\n', "")
    with pytest.raises(ValueError):
        cc.step_run(txt, "Install")


def test_multiline_run_and_missing_step_fail_closed():
    with pytest.raises(ValueError):
        cc.step_run("steps:\n  - name: Install\n    run: |\n      pip install x\n", "Install")
    with pytest.raises(ValueError):
        cc.step_run(SAMPLE, "Nope")


def test_cli(tmp_path):
    y = tmp_path / "ci.yml"
    y.write_text(SAMPLE)
    out = subprocess.run([sys.executable, str(REL / "ci_commands.py"), str(y), "fast"],
                         capture_output=True, text=True)
    assert out.returncode == 0 and "--dist loadfile" in out.stdout
    assert subprocess.run([sys.executable, str(REL / "ci_commands.py"), str(tmp_path / "none.yml"), "fast"],
                          capture_output=True, text=True).returncode == 1


def test_repo_ci_yml_has_both_steps():
    y = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
    txt = y.read_text()
    assert "pip install" in cc.step_run(txt, "Install")
    assert "pytest" in cc.step_run(txt, "FAST suite")
