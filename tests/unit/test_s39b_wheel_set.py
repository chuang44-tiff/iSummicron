"""s39b item 3: the wheel's tensor set equals the registry (SLOW).

Builds a wheel with ``pip wheel . --no-deps --no-build-isolation`` and
compares ``summicron/_artifacts/*.npz`` inside it with ``LENS_ARTIFACTS``:
a lens that is in the registry but not in the wheel (or the reverse) fails.
Skips with a reason when the build backend (hatchling) is missing.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from summicron.render._artifacts import LENS_ARTIFACTS

ROOT = Path(__file__).resolve().parents[2]
ART = "summicron/_artifacts/"

pytestmark = pytest.mark.slow


def test_wheel_npz_equals_registry(tmp_path):
    if not (ROOT / "pyproject.toml").is_file():
        pytest.skip("no pyproject.toml (not a source checkout)")
    try:
        import hatchling  # noqa: F401
    except ImportError:
        pytest.skip("build backend hatchling not installed (--no-build-isolation)")
    r = subprocess.run(
        [sys.executable, "-m", "pip", "wheel", ".", "--no-deps", "--no-build-isolation",
         "-w", str(tmp_path)],
        cwd=ROOT, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        pytest.fail(f"wheel build failed: {r.stderr[-600:]}")
    wheels = list(tmp_path.glob("*.whl"))
    assert len(wheels) == 1, wheels
    with zipfile.ZipFile(wheels[0]) as z:
        members = {n: z.read(n) for n in z.namelist()
                   if n.startswith(ART) and n.endswith(".npz")}
    assert {n[len(ART):] for n in members} == set(LENS_ARTIFACTS.values())
    for name in LENS_ARTIFACTS.values():
        tree = hashlib.md5((ROOT / ART / name).read_bytes()).hexdigest()
        assert hashlib.md5(members[ART + name]).hexdigest() == tree, name
