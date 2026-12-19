"""s39b G7: the registry contract fails closed, each with its own message.

Negatives are fed to the same pure checks the contract test runs on the live
registry (tests/fixtures/registry_checks.py). The runtime refusals (v1 file,
missing pin) live in test_s39_registry_adversarial.py. The registry/ledger
mismatch row is added with item 8 (publication session).
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from summicron.psf_model import ray_kernel
from summicron.render import _artifacts as art
from summicron.render import convolve
from tests.fixtures import registry_checks as rc

REAL = art.default_tensor_path(art.DEFAULT_LENS)


def _has(problems, text):
    assert any(text in p for p in problems), problems


def test_stray_npz(tmp_path):
    for n in art.LENS_ARTIFACTS.values():
        (tmp_path / n).write_bytes(b"x")
    (tmp_path / "psf_lensstray_x.npz").write_bytes(b"x")
    _has(rc.check_dir(art.LENS_ARTIFACTS, tmp_path), "stray=['psf_lensstray_x.npz']")


def test_missing_npz(tmp_path):
    _has(rc.check_dir(art.LENS_ARTIFACTS, tmp_path), "missing=")


def test_missing_pin_row():
    k = dict(art.KERNELS_SHA256)
    k.pop(art.DEFAULT_LENS)
    _has(rc.check_tables(art.LENS_ARTIFACTS, k, art.KERNELS_FRONT_SHA256),
         "disagree")


def test_missing_front_pin_row():
    f = dict(art.KERNELS_FRONT_SHA256)
    f.pop(art.DEFAULT_LENS)
    _has(rc.check_tables(art.LENS_ARTIFACTS, art.KERNELS_SHA256, f), "disagree")


def test_v1_registry_file(tmp_path):
    with np.load(REAL, allow_pickle=False) as z:
        v1 = {k: z[k] for k in z.files if k in (
            "kernels", "object_distances_m", "defocus_ratios", "radial_edges",
            "corpus_ref_long_edge", "focus_distance_m", "pixel_pitch_um", "efl_mm")}
    p = tmp_path / "psf_lensv1_x.npz"
    np.savez(p, **v1)
    out = rc.check_file("v1", p, "0" * 64, "0" * 64, convolve.load_tensor,
                        ray_kernel.validate_v2, convolve._npz_facts,
                        convolve._check_tensor_scale)
    _has(out, "not a schema 2.0 tensor")


def test_wrong_pin_value():
    out = rc.check_file("35x", REAL, "0" * 64, art.KERNELS_FRONT_SHA256[art.DEFAULT_LENS],
                        convolve.load_tensor, ray_kernel.validate_v2,
                        convolve._npz_facts, convolve._check_tensor_scale)
    _has(out, "stored kernels_sha256 != pin")


@pytest.mark.parametrize("key,why", [
    ("50x", "does not match"), ("custom", "reserved"), ("default", "reserved"),
    ("Petz", "does not match"), ("", "does not match"), ("3d", "does not match"),
    ("1", "does not match"),
])
def test_bad_keys(key, why):
    _has(rc.check_key(key), why)


@pytest.mark.parametrize("key", ["35", "50", "petzval35", "a_b2"])
def test_good_keys(key):
    assert rc.check_key(key) == []


def test_name_without_prefix():
    _has(rc.check_names({"35": "lens35_x.npz"}), "does not match psf_lens35_*.npz")
    _has(rc.check_names({"35": "psf_lens50_x.npz"}), "does not match psf_lens35_*.npz")


def test_name_overlap_and_duplicate():
    _has(rc.check_names({"35": "psf_lens35_a.npz", "36": "psf_lens35_a.npz"}), "duplicate")
    _has(rc.check_names({"a": "psf_lensa_x.npz", "a_x": "psf_lensa_x.npz"}), "prefix of lens")


@pytest.mark.parametrize("back,front", [(183, 257), (257, 251), (183, 250), (182, 251)])
def test_box_too_large_or_even(back, front):
    _has(rc.check_boxes(back, front), "must be odd and <= 255")


def test_box_ok():
    assert rc.check_boxes(183, 255) == []


def test_untracked_registry_file(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    shutil.copyfile(REAL, tmp_path / "psf_lenszzz_x.npz")
    out = rc.check_tracked({"zzz": "psf_lenszzz_x.npz"}, tmp_path)
    _has(out, "not tracked by git")
    subprocess.run(["git", "add", "psf_lenszzz_x.npz"], cwd=tmp_path, check=True)
    assert rc.check_tracked({"zzz": "psf_lenszzz_x.npz"}, tmp_path) == []


def test_not_a_git_checkout_is_skip_signal(tmp_path, monkeypatch):
    monkeypatch.setattr(rc.subprocess, "run",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("no git")))
    assert rc.check_tracked({"a": "x"}, Path(tmp_path)) is None
