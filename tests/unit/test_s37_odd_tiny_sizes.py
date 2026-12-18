"""R16.1 / DEP-16: box_parity='odd' renders at tiny zoomed sizes.

A zoomed kernel side Z = round(N * ps) of 0 used to raise
"box_parity='odd': K=1 != scaled_ksize=3" (scaled_ksize has a floor of 3).
The CLI at --downres 7, 12 and 16 must render under the shipped defaults.
"""
import contextlib
import io

import numpy as np
import pytest

from summicron.render import convolve as cv

from tests.fixtures import s37_truth as T


@pytest.mark.parametrize("long_edge", [7, 12, 16])
def test_odd_renders_at_tiny_long_edge(long_edge):
    h, w = max(1, long_edge * 2 // 3), long_edge
    img = np.full((h, w, 3), 0.4, np.float32)
    depth = np.full((h, w), 3.0, np.float32)
    t = dict(T.tiny_v3_tensor())
    t["corpus_ref_long_edge"] = np.int64(5712)
    out = {}
    for parity in ("legacy", "odd"):
        with contextlib.redirect_stdout(io.StringIO()):
            _u, lin = cv.render(img, t, depth_m=depth, hdr_source="none",
                                box_parity=parity)
        out[parity] = np.asarray(lin)
        assert np.isfinite(out[parity]).all()
    assert out["odd"].shape == out["legacy"].shape
    # a zero-side kernel is the same centred delta under both parities, so the
    # renders must agree to float round-off
    np.testing.assert_allclose(out["odd"], out["legacy"], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("pix_scale", [0.004, 0.0025, 0.0013])
def test_build_basis_kernel_zero_side_is_centred_delta(pix_scale):
    k = np.zeros((183, 183), np.float32)
    k[91, 91] = 0.5
    k[90, 92] = 0.5
    kernels = np.broadcast_to(k, (2, 2, 183, 183))
    scaled = max(3, int(round(183 * pix_scale)) | 1)
    out = cv._build_basis_kernel(1, 1, True, np.array([0.0, 1.0]), kernels,
                                 183, 183, pix_scale, scaled, box_parity="odd")
    assert out.shape == (scaled, scaled)
    assert out[scaled // 2, scaled // 2] == 1.0 and out.sum() == 1.0
