"""s44 ``wedge_blend``: 64 blended PSF angles ("linear", the ``RenderOptions`` default) beside the 8 hard wedges ("legacy").

Small synthetic scenes on the zoomed-down lens-35 kernels. The ``gpu``-marked
test runs in ``isummicron-gpu`` with ``ISUMMICRON_REQUIRE_GPU=1``.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import os
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from summicron.render import _tile_schedule as ts
from summicron.render import convolve as cv
from summicron.render.api import RenderOptions
from tests.fixtures import halo_truth as ht
from tests.fixtures import tolerance

H, W = 257, 321          # odd: there is a true centre pixel
N = cv.N_ANG_BLEND


@lru_cache(maxsize=None)
def _tensor():
    return ht.tensor("35")


@lru_cache(maxsize=None)
def _isotropic_tensor():
    """Lens 35 with every kernel replaced by a centred Gaussian (rotationally
    symmetric), growing with the defocus node."""
    t = dict(_tensor())
    k = t["kernels"]
    side = k.shape[-1]
    yy, xx = np.mgrid[:side, :side] - side // 2
    out = np.zeros_like(k)
    out[:, 0, side // 2, side // 2] = 1.0
    for d in range(1, k.shape[1]):
        g = np.exp(-(xx ** 2 + yy ** 2) / (2 * (3.0 + 2.5 * d) ** 2)).astype(k.dtype)
        out[:, d] = g / g.sum()
    t["kernels"] = out
    return t


def _scene(front=True, lights=True):
    rng = np.random.default_rng(3)
    img = rng.uniform(0.05, 0.8, (H, W, 3)).astype(np.float32)
    D = np.full((H, W), 1.0)
    D[H // 3:, W // 4:W // 2] = 0.0
    if front:
        D[40:200, 250:262] = -0.6
    if lights:
        for y, x in rng.integers(5, 250, (25, 2)):
            img[y:y + 3, x:x + 3] = 5.0
    return img, D


def _render(img, D, *, engine="tiled", wedge_blend="linear", edge_layers="on", tensor=None, **kw):
    D = np.asarray(D, np.float64)
    depth = (1.0 / (1.0 / 0.7 - D)).astype(np.float32)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, lin = cv.render(img, _tensor() if tensor is None else tensor, depth_m=depth,
                           back_blend="tent", box_parity="odd", hdr_source="macos", engine=engine,
                           front_focus=True, front_mask=D < 0, back_halo="auto",
                           edge_layers=edge_layers, bright_thresh=1.0, bright_stamp_gain=2.0,
                           wedge_blend=wedge_blend, **kw)
    return lin


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# -- the weights --------------------------------------------------------------

def _weights(u):
    u = np.asarray(u, np.float32)
    return np.stack([cv._angle_weight(u, a) for a in range(N)])


def test_weights_sum_to_one_and_touch_two_neighbours():
    u = np.random.default_rng(0).uniform(0, N, 5000).astype(np.float32)
    w = _weights(u)
    assert np.abs(w.sum(0) - 1).max() < 2e-6
    assert ((w > 0).sum(0) <= 2).all()


def test_weights_wrap_from_the_last_wedge_to_the_first():
    w = _weights([N - 0.25, N - 0.5, 0.25, float(N), 0.0])
    assert w[N - 1, 0] == pytest.approx(0.25) and w[0, 0] == pytest.approx(0.75)
    assert w[N - 1, 1] == pytest.approx(0.5) and w[0, 1] == pytest.approx(0.5)
    assert w[0, 2] == pytest.approx(0.75) and w[1, 2] == pytest.approx(0.25)
    assert w[0, 3] == 1.0 and w[0, 4] == 1.0          # a float32 may round up to N
    assert np.abs(w.sum(0) - 1).max() < 2e-6


def test_weights_are_continuous_round_the_whole_circle():
    """No step anywhere in the field angle, the +-pi seam included (the legacy
    map jumps from 1 to 0 at every wedge boundary)."""
    theta = np.linspace(-np.pi, np.pi, 20001)
    u = np.mod((theta + np.pi) / (2 * np.pi) * N - 0.5, N).astype(np.float32)   # render()'s map
    w = _weights(u)
    step = N / 20000
    assert np.abs(np.diff(np.concatenate([w, w[:, :1]], axis=1), axis=1)).max() < 1.1 * step


def test_legacy_map_stays_the_indicator():
    idx = np.arange(8, dtype=np.int32)
    assert cv._wedge_count(idx) == 8
    for a in range(8):
        assert np.array_equal(cv._angle_weight(idx, a), (idx == a).astype(np.float32))


def test_tile_statistics_match_brute_force_on_a_blended_map():
    rng = np.random.default_rng(1)
    rf = rng.uniform(0, 1, (48, 64)).astype(np.float32)
    u = rng.uniform(0, N, (48, 64)).astype(np.float32)
    centers = np.linspace(0.05, 0.95, 12)
    basis = cv._radial_basis_weights(rf, centers)
    bmax, bpos, wmax, wpos, _ = ts.tile_stats_row(rf, u, centers, (0, 48, 0, 64),
                                                  np.zeros((48, 64, 3), np.float32), 1)
    for ri in range(12):
        for a in range(N):
            w = ts.wedge_weight(basis[ri], u, a)
            assert wmax[ri, a] == w.max() and wpos[ri, a] == (w > 0).any()


# -- the switch ---------------------------------------------------------------

def test_option_default_and_validation():
    import inspect

    assert RenderOptions(image_path=Path("x.heic")).wedge_blend == "linear"
    assert inspect.signature(cv.render).parameters["wedge_blend"].default == "legacy"
    for bad in ("Linear", "on", True, None):
        with pytest.raises(ValueError, match="wedge_blend must be 'legacy' or 'linear'"):
            RenderOptions(image_path=Path("x.heic"), wedge_blend=bad)
        with pytest.raises(ValueError, match="wedge_blend must be 'legacy' or 'linear'"):
            _render(*_scene(), wedge_blend=bad)


@pytest.mark.parametrize("layers", ["on", "off"])
def test_tiled_matches_reference_and_repeats(layers):
    img, D = _scene()
    ref = _render(img, D, engine="reference", edge_layers=layers)
    got = _render(img, D, edge_layers=layers)
    r = tolerance.evaluate(ref, got, "C", tolerance.to_u8(ref), tolerance.to_u8(got))
    assert r["ok"], tolerance.summary(r)
    assert _sha(got) == _sha(_render(img, D, edge_layers=layers))
    assert np.isfinite(got[H // 2, W // 2]).all()
    assert np.abs(got - _render(img, D, edge_layers=layers, wedge_blend="legacy")).max() > 1e-3


@pytest.mark.parametrize("engine", ["reference", "tiled"])
def test_constant_field_stays_constant(engine):
    img = np.full((H, W, 3), 0.4, np.float32)
    _, D = _scene()
    assert np.abs(_render(img, D, engine=engine) - 0.4).max() < 1e-5


def test_occlusion_compositing_takes_the_blend():
    img = np.full((H, W, 3), 0.4, np.float32)
    _, D = _scene(front=False)
    out = _render(img, D, engine="reference", edge_layers="off", occlusion_compositing="on")
    assert np.abs(out - 0.4).max() < 1e-5


def test_symmetric_lens_looks_the_same_under_both():
    """What is left under an isotropic lens is the blur of the order-1 rotation
    routine, far below the difference the real lens makes."""
    img, D = _scene(front=False, lights=False)
    img = ndimage.gaussian_filter(img, (2, 2, 0))

    def diff(tensor):
        kw = dict(tensor=tensor, edge_layers="off")
        return np.abs(_render(img, D, **kw) - _render(img, D, wedge_blend="legacy", **kw)).mean()

    assert diff(_isotropic_tensor()) < 0.25 * diff(_tensor())


# -- direction: the kernel is turned the right way at every field angle ---------

SIDE, RADIUS = 641, 270                  # image side; a light's distance from the centre
ANGLES = ((17.0, 107.0, 178.0, -73.0), (-178.0, -135.0, 45.0))      # no two discs overlap


def _outward_kernel_truth(bases, centres, q):
    """What a point light at ``q`` (row, col) must look like: each output pixel
    reads the unrotated meridian kernel at its own field angle. Geometry only
    (no rotation routine): row ``-1`` of a stored kernel points outward."""
    half = bases[0].shape[0] // 2
    rows, cols = np.mgrid[q[0] - half:q[0] + half + 1, q[1] - half:q[1] + half + 1]
    y, x = rows - SIDE // 2, cols - SIDE // 2
    theta = np.arctan2(y, x)
    dy, dx = rows - q[0], cols - q[1]
    outward = dx * np.cos(theta) + dy * np.sin(theta)
    across = -dx * np.sin(theta) + dy * np.cos(theta)
    rf = (np.hypot(y, x) / np.hypot(SIDE // 2, SIDE // 2)).astype(np.float32)
    weights = cv._radial_basis_weights(rf, centres)
    at = np.stack([half - outward, half + across])
    return sum(w * ndimage.map_coordinates(k, at, order=1) for w, k in zip(weights, bases)), rows, cols


@pytest.mark.parametrize("side", ["back", "front"])
def test_point_lights_show_the_kernel_rotated_to_their_field_angle(side):
    """petzval35 (the most asymmetric lens), 1.0 D behind and in front. The
    relative disc error is at most 0.07 (behind, next to +-180 degrees; order-1
    rotation blur). A flipped rotation sign gives at least 0.16 and a mirrored
    kernel at least 0.18."""
    t = dict(ht.tensor("petzval35"))
    t["corpus_ref_long_edge"] = SIDE / 0.36              # the kernel size of a 2048 px render
    ps = SIDE / t["corpus_ref_long_edge"]
    if side == "back":
        k = t["kernels"]
        od = np.asarray(t["object_distances_m"], float)
        nodes = 1 / od[0] - 1 / od
        node = int(np.abs(nodes - 1.0).argmin())
    else:
        k = t["front"]["kernels"]
        nodes = np.asarray(t["front"]["signed_diopters"], float)
        node = int(np.abs(nodes - 1.0).argmin())
    assert nodes[node] == pytest.approx(1.0, abs=1e-3)
    k0 = k.shape[-1]
    size = int(round(k0 * ps)) | 1
    edges = np.asarray(t["radial_edges"])
    centres = 0.5 * (edges[:-1] + edges[1:])
    bases = [cv._build_basis_kernel(ri, node, True, nodes, k, k0, k0, ps, size, box_parity="odd")
             for ri in range(len(centres))]
    D = np.full((SIDE, SIDE), 1.0 if side == "back" else -1.0)
    for angles in ANGLES:
        lights = [(SIDE // 2 + int(round(RADIUS * np.sin(a))), SIDE // 2 + int(round(RADIUS * np.cos(a))))
                  for a in np.radians(angles)]
        img = np.zeros((SIDE, SIDE, 3), np.float32)
        for q in lights:
            img[q] = 0.5                     # under the highlight knee: linear
        out = _render(img, D, tensor=t, edge_layers="off")[..., 1]
        for angle, q in zip(angles, lights):
            truth, rows, cols = _outward_kernel_truth(bases, centres, q)
            disc = out[rows, cols] / 0.5
            error = np.abs(disc - truth).sum() / truth.sum()
            assert error < 0.10, (side, angle, float(error))


# -- the other lenses: the engines agree under "linear" ------------------------

OTHER_LENSES = ["50", "petzval35", "petzval85"]


def _lens_pair(lens, layers, engine):
    img, D = _scene()
    kw = dict(tensor=ht.tensor(lens), edge_layers=layers)
    ref = _render(img, D, engine="reference", **kw)
    got = _render(img, D, engine=engine, **kw)
    r = tolerance.evaluate(ref, got, "C", tolerance.to_u8(ref), tolerance.to_u8(got))
    assert r["ok"], tolerance.summary(r)
    assert np.abs(tolerance.to_u8(ref).astype(int) - tolerance.to_u8(got)).max() <= 1
    return ref, got, r


@pytest.mark.parametrize("layers", ["on", "off"])
@pytest.mark.parametrize("lens", OTHER_LENSES)
def test_tiled_matches_reference_on_the_other_lenses(lens, layers):
    ref, got, r = _lens_pair(lens, layers, "tiled")
    assert r["full"]["max_e"][0] <= 1e-5 and r["full"]["p999_e"][0] <= 1e-6, tolerance.summary(r)


def test_guard_term_of_the_layer_path_per_engine(monkeypatch):
    kw = dict(kernel_size=183, front_kernel_size=251, edge_layers=True)
    for engine, extra in (("tiled", cv._EDGE_LAYERS_BLEND), ("gpu", cv._EDGE_LAYERS_BLEND),
                          ("reference", cv._EDGE_LAYERS_BLEND_REF)):
        base = cv._estimate_peak_bytes(4284, 5712, 11, engine=engine, **kw)
        assert base + extra <= cv.MAX_BYTES                     # 24 MP still fits
        monkeypatch.setenv("ISUMMICRON_MAX_BYTES", str(base + extra))
        cv._memory_guard(4284, 5712, 11, engine=engine, wedge_blend=True, **kw)
        monkeypatch.setenv("ISUMMICRON_MAX_BYTES", str(base + extra - 1))
        with pytest.raises(cv.MemoryBudgetError):
            cv._memory_guard(4284, 5712, 11, engine=engine, wedge_blend=True, **kw)


def test_guard_term_of_the_reference_front_pass(monkeypatch):
    kw = dict(kernel_size=183, front_kernel_size=251, front_slabs=13, engine="reference")
    top = cv._estimate_peak_bytes(4284, 5712, 11, **kw) + cv._FRONT_BLEND_REF
    monkeypatch.setenv("ISUMMICRON_MAX_BYTES", str(top))
    cv._memory_guard(4284, 5712, 11, wedge_blend=True, **kw)
    monkeypatch.setenv("ISUMMICRON_MAX_BYTES", str(top - 1))
    cv._memory_guard(4284, 5712, 11, **kw)                   # legacy still fits
    with pytest.raises(cv.MemoryBudgetError):
        cv._memory_guard(4284, 5712, 11, wedge_blend=True, **kw)


def test_reference_refusal_names_the_other_engines(monkeypatch):
    kw = dict(kernel_size=183, front_kernel_size=251, front_slabs=13, engine="reference")
    top = cv._estimate_peak_bytes(4284, 5712, 11, **kw)
    monkeypatch.setenv("ISUMMICRON_MAX_BYTES", str(top))
    with pytest.raises(cv.MemoryBudgetError, match=r"pass --downres \d+ to reduce, or use --engine tiled or --engine gpu\.$"):
        cv._memory_guard(4284, 5712, 11, wedge_blend=True, **kw)
    monkeypatch.setenv("ISUMMICRON_MAX_BYTES", str(top - 1))
    with pytest.raises(cv.MemoryBudgetError, match=r"to reduce\.$"):
        cv._memory_guard(4284, 5712, 11, **kw)                # legacy: today's message


@pytest.mark.parametrize("engine", ["tiled", "gpu"])
def test_a_24_mp_frame_is_admitted_for_every_lens_that_takes_it(engine):
    """Every guard call of a 4284x5712 render, on the lenses without a size cap."""
    from summicron.gui import _core

    for lens in ("35", "50", "petzval35"):
        t = _core._tensor_shapes(lens)
        k, kf = (_core._scaled_side(t[x], 5712, t["corpus_ref"]) for x in ("kH", "front_k"))
        base = dict(kernel_size=k, n_radial=t["R"], engine=engine, wedge_blend=True)
        cv._memory_guard(4284, 5712, t["D"], back_halo=True, **base)
        cv._memory_guard(4284, 5712, t["D"], back_halo=True, front_slabs=t["front_slabs"], front_kernel_size=kf, **base)
        cv._memory_guard(4284, 5712, t["D"], front_kernel_size=kf, edge_layers=True, **base)


def test_guard_term_of_the_gpu_back_pass_without_layers(monkeypatch):
    kw = dict(kernel_size=183, engine="gpu")
    base = cv._estimate_peak_bytes(4284, 5712, 11, **kw)
    assert base + cv._BACK_BLEND_GPU <= cv.MAX_BYTES                 # 24 MP still fits
    monkeypatch.setenv("ISUMMICRON_MAX_BYTES", str(base + cv._BACK_BLEND_GPU - 1))
    cv._memory_guard(4284, 5712, 11, **kw)
    with pytest.raises(cv.MemoryBudgetError):
        cv._memory_guard(4284, 5712, 11, wedge_blend=True, **kw)


@pytest.mark.gpu
@pytest.mark.parametrize("layers", ["on", "off"])
def test_gpu_matches_reference_and_repeats(layers):
    from summicron.render import _engine_gpu

    reason = _engine_gpu.availability()
    if reason is not None:
        if os.environ.get("ISUMMICRON_REQUIRE_GPU") == "1":
            pytest.fail(f"ISUMMICRON_REQUIRE_GPU=1 but the gpu engine is unavailable: {reason}")
        pytest.skip(f"gpu engine unavailable on this machine: {reason}")
    img, D = _scene()
    ref = _render(img, D, engine="reference", edge_layers=layers)
    got = _render(img, D, engine="gpu", edge_layers=layers)
    r = tolerance.evaluate(ref, got, "C", tolerance.to_u8(ref), tolerance.to_u8(got))
    assert r["ok"], tolerance.summary(r)
    assert _sha(got) == _sha(_render(img, D, engine="gpu", edge_layers=layers))
    assert np.abs(_render(np.full((H, W, 3), 0.4, np.float32), D, engine="gpu") - 0.4).max() < 1e-5


@pytest.mark.gpu
@pytest.mark.parametrize("layers", ["on", "off"])
@pytest.mark.parametrize("lens", OTHER_LENSES)
def test_gpu_matches_reference_on_the_other_lenses(lens, layers):
    from summicron.render import _engine_gpu

    reason = _engine_gpu.availability()
    if reason is not None:
        if os.environ.get("ISUMMICRON_REQUIRE_GPU") == "1":
            pytest.fail(f"ISUMMICRON_REQUIRE_GPU=1 but the gpu engine is unavailable: {reason}")
        pytest.skip(f"gpu engine unavailable on this machine: {reason}")
    _lens_pair(lens, layers, "gpu")          # "C" is the gpu ceiling: 1e-4 / 1e-5
