"""0.5.0 provenance: the shipped npz files are exactly the audited build.

FAST, numpy-only: no conda, git, optiland or ``runs/`` (works in public CI).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from summicron.render._artifacts import (
    KERNELS_SHA256,
    LENS_ARTIFACTS,
    default_tensor_path,
)
from summicron.render import _bench
from summicron.render._bench import TENSOR_MD5, TENSOR_MD5_50

# One whole-file md5 per lens: 35/50 keep their bench pins; every other registry key is read from
# ``_bench.EXTRA_ARTIFACT_MD5[<npz name>]`` (checklist step M1). A key with no md5 is a FAIL, never a skip.
_LEGACY_MD5 = {"35": TENSOR_MD5, "50": TENSOR_MD5_50}
_FILE_MD5 = {k: _LEGACY_MD5.get(k, _bench.EXTRA_ARTIFACT_MD5.get(v)) for k, v in LENS_ARTIFACTS.items()}
_KEYS = list(LENS_ARTIFACTS)
# built by concatenation so this file carries no guarded token
_TOKENS = ("code" + "v", "code" + " v", "code" + "_v", "code" + "-v",
           "ag_" + "dblgauss", "35" + "f2", "mand" + "ler", "lei" + "tz", "http", "://")


@pytest.mark.parametrize("lens", _KEYS)
def test_kernels_sha256_matches_build(lens):
    with np.load(default_tensor_path(lens), allow_pickle=False) as z:
        k = z["kernels"]
    assert k.dtype == np.float32
    assert hashlib.sha256(k.tobytes()).hexdigest() == KERNELS_SHA256[lens]


@pytest.mark.parametrize("lens", _KEYS)
def test_file_md5(lens):
    want = _FILE_MD5[lens]
    assert want, (f"lens {lens!r} has no whole-file md5: add _bench.EXTRA_ARTIFACT_MD5"
                  f"[{LENS_ARTIFACTS[lens]!r}] (checklist step M1)")
    got = hashlib.md5(default_tensor_path(lens).read_bytes()).hexdigest()
    assert got == want


def test_lens50_bench_pins_agree():
    name = LENS_ARTIFACTS["50"]
    if name in _bench.EXTRA_ARTIFACT_MD5:
        assert _bench.EXTRA_ARTIFACT_MD5[name] == TENSOR_MD5_50


def test_artifact_dir_equals_the_registry_values():
    d = default_tensor_path("35").parent
    npz = sorted(p.name for p in d.glob("*.npz"))
    assert npz == sorted(LENS_ARTIFACTS.values())
    extra = {p.name for p in d.iterdir()} - set(npz) - {"__init__.py", "__pycache__"}
    assert not extra, extra


@pytest.mark.parametrize("lens", _KEYS)
def test_npz_strings_clean(lens):
    with np.load(default_tensor_path(lens), allow_pickle=False) as z:
        for key in z.files:
            low_key = key.lower()
            assert not any(t in low_key for t in _TOKENS)
            a = z[key]
            if a.dtype.kind in "US":
                text = " ".join(str(x) for x in np.ravel(a)).lower()
                assert not any(t in text for t in _TOKENS), (key, text[:120])
