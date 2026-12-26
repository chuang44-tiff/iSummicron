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

      - name: Privacy check
        run: python tests/privacy_check.py

      # Editable install.
      - name: Install
        run: python -m pip install -e ".[heic,dev]"

      - name: Provenance
        run: python -c "import summicron"

      - name: Lint
        run: ruff check summicron/

      - name: FAST suite
        run: python -m pytest tests/ -m "not slow" -n auto --dist loadfile -q -rs
"""


def test_extracts_install_fast_and_env():
    assert cc.step_run(SAMPLE, "Privacy check") == "python tests/privacy_check.py"
    assert cc.step_run(SAMPLE, "Install") == 'python -m pip install -e ".[heic,dev]"'
    assert cc.step_run(SAMPLE, "FAST suite") == 'python -m pytest tests/ -m "not slow" -n auto --dist loadfile -q -rs'
    assert cc.step_run(SAMPLE, "Provenance") == 'python -c "import summicron"'
    assert cc.step_run(SAMPLE, "Lint") == "ruff check summicron/"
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
    y.write_text(SAMPLE + "      - name: Types\n        run: mypy\n")
    out = subprocess.run([sys.executable, str(REL / "ci_commands.py"), str(y), "lint"],
                         capture_output=True, text=True)
    assert out.returncode == 1 and "not covered" in out.stderr


@pytest.mark.parametrize("extra", [
    "      - name: Types\n        run: mypy\n",
    "      - name: Types\n        run: |\n          mypy\n",
    "      - run: mypy\n",
    "      - name: Lint\n        run: ruff format --check\n",  # duplicate name
])
def test_uncovered_run_step_fails_closed(extra):
    with pytest.raises(ValueError, match="not covered"):
        cc.check_covered(SAMPLE + extra)
    cc.check_covered(SAMPLE + "      - name: Upload\n        uses: actions/upload-artifact@v4\n")


@pytest.mark.parametrize("rel", [".github/workflows/ci.yml", "release/public-overlay/.github/workflows/ci.yml"])
def test_repo_ci_yml_is_covered(rel):
    path = Path(__file__).resolve().parents[2] / rel
    txt = path.read_text()
    names = list(cc.STEP_NAMES.values())
    # The public workflow is release/public-overlay/ in dev. The dev workflow has no privacy step
    # (the dev tree is private and is not meant to pass it).
    if not rel.startswith("release/"):
        names.remove("Privacy check")
        assert "Privacy check" not in txt
    for name in names:
        assert cc.step_run(txt, name)
    assert "pip install" in cc.step_run(txt, "Install")
    assert "pytest" in cc.step_run(txt, "FAST suite")
    cc.check_covered(txt)


def test_public_privacy_step_runs_between_setup_python_and_install():
    txt = (Path(__file__).resolve().parents[2] / "release/public-overlay/.github/workflows/ci.yml").read_text()
    assert cc.step_run(txt, "Privacy check") == "python tests/privacy_check.py"
    assert txt.index("actions/setup-python") < txt.index("- name: Privacy check") < txt.index("- name: Install")


@pytest.mark.parametrize("failing", [None, "Privacy check", "Provenance", "Lint"])
def test_ci_local_runs_steps_in_order_and_stops_on_failure(tmp_path, failing):
    """Real ci_local.sh on a tiny stage: the steps are `echo`s and the venv is faked, nothing is installed."""
    stage = tmp_path / "stage"
    (stage / ".github" / "workflows").mkdir(parents=True)
    steps = "".join(
        f"      - name: {n}\n        run: {'exit 3' if n == failing else f'echo ran-{k}'}\n"
        for k, n in cc.STEP_NAMES.items())
    (stage / ".github" / "workflows" / "ci.yml").write_text("jobs:\n  test:\n    steps:\n" + steps)
    py = tmp_path / "py"  # skips the version check and `-m venv`; runs ci_commands.py for real
    py.write_text('#!/bin/sh\n[ "$1" = -c ] && exit 0\n[ "$1" = -m ] && exit 0\n'
                  f'exec "{sys.executable}" "$@"\n')
    py.chmod(0o755)
    r = subprocess.run(["bash", str(REL / "ci_local.sh"), str(stage)], capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", "TMPDIR": str(tmp_path), "CI_LOCAL_PY": str(py)}, timeout=60)
    ran = [ln[4:] for ln in r.stdout.splitlines() if ln.startswith("ran-")]
    if failing is None:
        assert r.returncode == 0, r.stderr
        assert ran == ["privacy", "install", "provenance", "lint", "fast"]
        assert "== ci_local: PASSED" in r.stdout
    else:
        assert r.returncode == 1
        assert f"ci_local: {failing} step failed" in r.stderr
        assert ran == {"Privacy check": [], "Provenance": ["privacy", "install"],
                       "Lint": ["privacy", "install", "provenance"]}[failing]
        assert "== ci_local: fast:" not in r.stdout
