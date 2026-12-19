"""s38 P3: the shipped petzval35 tensor (registry entry, schema, citation, scale)."""
from __future__ import annotations

import numpy as np
import pytest

from summicron.psf_model import ray_kernel as rk
from summicron.render import convolve
from summicron.render._artifacts import (
    KERNELS_FRONT_SHA256,
    KERNELS_SHA256,
    LENS_ARTIFACTS,
    default_tensor_path,
)

KEY = "petzval35"
CITATION = "ray-traced from the expired US patent 2,500,046, using optiland"
_TOKENS = ("code" + "v", "ag_" + "dblgauss", "http", "://", "mand" + "ler", "lei" + "tz")


@pytest.fixture(scope="module")
def npz():
    with np.load(default_tensor_path(KEY), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def test_registered():
    assert KEY in LENS_ARTIFACTS and KEY in KERNELS_SHA256 and KEY in KERNELS_FRONT_SHA256


def test_validate_v2(npz):
    rk.validate_v2(npz)
    assert str(npz["schema_version"]) == "2.0"


def test_stored_shas_equal_pins(npz):
    assert str(npz["kernels_sha256"]) == KERNELS_SHA256[KEY]
    assert str(npz["kernels_front_sha256"]) == KERNELS_FRONT_SHA256[KEY]
    assert rk.array_sha256(npz["kernels"].astype(np.float32)) == KERNELS_SHA256[KEY]
    assert rk.array_sha256(npz["kernels_front"].astype(np.float32)) == KERNELS_FRONT_SHA256[KEY]


def test_boxes_within_255(npz):
    assert max(npz["kernels"].shape[-2:]) <= 255
    assert max(npz["kernels_front"].shape[-2:]) <= 255


def test_back_diopters_equal_lens35():
    with np.load(default_tensor_path(KEY), allow_pickle=False) as a, \
            np.load(default_tensor_path("35"), allow_pickle=False) as b:
        np.testing.assert_array_equal(a["back_diopters"], b["back_diopters"])
        assert a["kernels"].shape[:2] == b["kernels"].shape[:2]
        assert a["kernels_front"].shape[:2] == b["kernels_front"].shape[:2]


def test_citation_exact_and_no_names(npz):
    assert str(npz["lens_citation"]) == CITATION
    for key, a in npz.items():
        assert not any(t in key.lower() for t in _TOKENS)
        if a.dtype.kind in "US":
            text = " ".join(str(x) for x in np.ravel(a)).lower()
            assert not any(t in text for t in _TOKENS), (key, text[:120])


def test_pitch_scale_check():
    f = convolve._npz_facts(default_tensor_path(KEY).read_bytes())
    for key in ("pixel_pitch_um", "front_pixel_pitch_um"):
        exp = float(f["efl_mm"]) * 1000 * 1.4422 / int(f["corpus_ref_long_edge"])
        assert np.max(np.abs(f[key] - exp)) / exp < 1e-12
