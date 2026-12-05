"""s35 A3 (locked-spec-s35.md §3): the committed v2 manifest vs the built files.

A fresh process recomputes, from the files under runs/s35_front/tensors/v2/,
and checks against doc/plan/phase2/section35_front-focus-053/tensors-v2-manifest.json:

- file md5 == manifest ``md5`` (assertion messages carry the computed hex so a
  missing or wrong manifest value is revealed exactly);
- sha256(np.load(f, allow_pickle=False)["kernels"].tobytes()) == manifest
  ``kernels_sha256`` == the v1 pin (L-sep: the back block is byte-identical to
  v1, G-B);
- sha256(np.ascontiguousarray(kernels_front).tobytes()) == manifest
  ``kernels_front_sha256``;
- the md5-verified Q15 second copy under runs/s35_front/tensors/v2-copy/
  carries the same md5 as the manifest (a missing copy FAILS: it is a
  committed custody obligation, not an optional input);
- ``ray_kernel.validate_v2`` accepts each file (numpy-only v2 validator,
  every §2 table rule plus the E10 non-copy check);
- manifest ``front_diopters`` equals the stored ``front_signed_diopters`` and
  ``front_box`` equals the stored ``front_kernel_box``;
- the committed manifest text contains no absolute path.

If runs/s35_front/tensors/v2/ is absent the file reports why and does not run
(the full v2 builds are optiland-env work; a checkout without them has
nothing to verify against). With the built tensors present it runs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from summicron.psf_model import ray_kernel as rk

ROOT = Path(__file__).resolve().parents[2]
TENSORS = ROOT / "runs" / "s35_front" / "tensors"
V2_DIR = TENSORS / "v2"
COPY_DIR = TENSORS / "v2-copy"
MANIFEST_PATH = (
    ROOT / "doc" / "plan" / "phase2" / "section35_front-focus-053"
    / "tensors-v2-manifest.json"
)

if not V2_DIR.is_dir():
    pytest.skip(
        f"v2 tensor directory absent: {V2_DIR} — the A3 full builds "
        "(optiland env, manifest command) have not been run in this checkout, "
        "so the committed manifest has no files to verify against",
        allow_module_level=True,
    )

LENSES = ("35", "50")

# locked-spec-s35.md §2 table (G-B): the L-sep back block equals the v1 bytes.
V1_PINS = {
    "35": "827a4473fa5858ac98051c88e050a797601a35a530decd9472187d5fd2b89629",
    "50": "3ee0545c80784b007fc480f722cf87cd037ccdbeb54ce228f71762f9db778308",
}


def _manifest_text() -> str:
    assert MANIFEST_PATH.is_file(), (
        f"committed v2 tensor manifest missing: {MANIFEST_PATH.relative_to(ROOT)}"
    )
    return MANIFEST_PATH.read_text(encoding="utf-8")


def _entry(lens: str) -> dict:
    ent = json.loads(_manifest_text())["lenses"][lens]
    assert isinstance(ent, dict), f"manifest lenses.{lens} is not an object"
    return ent


def _tensor_path(lens: str) -> Path:
    p = V2_DIR / _entry(lens)["file"]
    assert p.is_file(), f"v2 tensor missing: {p}"
    return p


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _kernels_sha256(path: Path) -> str:
    with np.load(str(path), allow_pickle=False) as z:
        return hashlib.sha256(z["kernels"].tobytes()).hexdigest()


def _kernels_front_sha256(path: Path) -> str:
    with np.load(str(path), allow_pickle=False) as z:
        raw = np.ascontiguousarray(z["kernels_front"]).tobytes()
    return hashlib.sha256(raw).hexdigest()


def test_manifest_carries_no_absolute_path():
    text = _manifest_text()
    assert "/Vol" + "umes" not in text, "committed manifest leaks an absolute path"
    assert "/Us" + "ers" not in text, "committed manifest leaks an absolute path"


def test_manifest_shape():
    man = json.loads(_manifest_text())
    assert set(man["lenses"]) >= set(LENSES)
    required = ("file", "md5", "kernels_sha256", "front_diopters",
                "kernels_front_sha256", "front_box", "front_object_distances_m",
                "node_counts", "command", "env", "seed", "rays_grid", "procs",
                "builder_git_sha", "wall_time_s", "gx_m", "gate_summary_lines",
                "copies")
    for lens in LENSES:
        ent = man["lenses"][lens]
        for key in required:
            assert key in ent, f"lens {lens}: manifest key '{key}' missing"
        fds = ent["front_diopters"]
        assert len(fds) == 12, f"lens {lens}: front_diopters must hold FH2's 12 nodes"
        assert fds == sorted(fds) and all(d > 0.0 for d in fds), (
            f"lens {lens}: front_diopters must be ascending and positive: {fds}")
        assert ent["seed"] == 24 and ent["rays_grid"] == 1600


@pytest.mark.parametrize("lens", LENSES)
def test_file_md5_matches_manifest(lens: str):
    p = _tensor_path(lens)
    got = _md5(p)
    want = _entry(lens)["md5"]
    assert got == want, f"md5 of {p.name}: file={got} manifest={want!r}"


@pytest.mark.parametrize("lens", LENSES)
def test_kernels_sha256_matches_manifest_and_v1_pin(lens: str):
    p = _tensor_path(lens)
    got = _kernels_sha256(p)
    want = _entry(lens)["kernels_sha256"]
    assert got == want, f"kernels sha256 of {p.name}: file={got} manifest={want!r}"
    assert got == V1_PINS[lens], (
        f"lens {lens}: kernels sha256 {got} != v1 pin {V1_PINS[lens]} (G-B)")


@pytest.mark.parametrize("lens", LENSES)
def test_kernels_front_sha256_matches_manifest(lens: str):
    p = _tensor_path(lens)
    got = _kernels_front_sha256(p)
    want = _entry(lens)["kernels_front_sha256"]
    assert got == want, (
        f"kernels_front sha256 of {p.name}: file={got} manifest={want!r}")


@pytest.mark.parametrize("lens", LENSES)
def test_v2_copy_md5_matches_manifest(lens: str):
    ent = _entry(lens)
    src = V2_DIR / ent["file"]
    copy = COPY_DIR / ent["file"]
    assert copy.is_file(), (
        f"Q15 second copy missing: {copy} — create it with: "
        f"mkdir -p {COPY_DIR} && cp -p {src} {COPY_DIR}/")
    got = _md5(copy)
    want = ent["md5"]
    assert got == want, f"md5 of copy {copy.name}: file={got} manifest={want!r}"
    assert got == _md5(src), (
        f"second copy {copy.name} differs from runs/s35_front/tensors/v2/{src.name}")


@pytest.mark.parametrize("lens", LENSES)
def test_validate_v2_accepts_the_file(lens: str):
    p = _tensor_path(lens)
    with np.load(str(p), allow_pickle=False) as z:
        assert rk.validate_v2(z) is None


@pytest.mark.parametrize("lens", LENSES)
def test_manifest_front_fields_match_the_npz(lens: str):
    p = _tensor_path(lens)
    ent = _entry(lens)
    with np.load(str(p), allow_pickle=False) as z:
        stored_d = [float(d) for d in z["front_signed_diopters"]]
        stored_box = int(np.asarray(z["front_kernel_box"]).item())
    assert stored_d == list(ent["front_diopters"]), (
        f"lens {lens}: manifest front_diopters {ent['front_diopters']} != "
        f"stored front_signed_diopters {stored_d}")
    assert ent["front_box"] == stored_box, (
        f"lens {lens}: manifest front_box {ent['front_box']} != "
        f"stored front_kernel_box {stored_box}")
