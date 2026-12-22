"""s37 C3: the gpu engine follows ``back_blend="tent"`` and ``box_parity="odd"``
on the v3 grid (locked-spec-s37-engines.md §2.2, §3 C3).

Fast, mlx-free (run in ``isummicron``): signatures, validation and spies with
stand-ins for the mlx body. ``gpu``-marked rows (run in ``isummicron-gpu``, with
``ISUMMICRON_REQUIRE_GPU=1`` a missing engine FAILS): the tier C HARD rows
against the reference (gpu ceilings, PSNR >= 70 dB, full frame and annulus; a
243-box front at ps 0.5; not bit-identical), bank sha256 equality captured
from the REFERENCE path, the five mutants (each must fail at even Z), cancel,
and the synthetic seam row (P-1, <= 1e-5; a miss is a STOP).

Synthetic tensors are built in-test (R1 back node literals, field-varying
non-symmetric kernels). Nothing here reads ``runs/``.
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import io
import os
import sys
import threading
from functools import lru_cache
from unittest import mock

import numpy as np
import pytest

from summicron.psf_model import ray_kernel as rk
from summicron.render import _tile_schedule as ts
from summicron.render import convolve as cv
from tests.adversarial.test_s37_blend_box_adversarial import BACK_DD
from tests.adversarial.test_s37_blend_box_adversarial import FOCUS
from tests.adversarial.test_s37_blend_box_adversarial import FRONT_OD
from tests.adversarial.test_s37_blend_box_adversarial import V3_OD
from tests.adversarial.test_s37_blend_box_adversarial import _gauss
from tests.adversarial.test_s37_blend_box_adversarial import _pointlike
from tests.fixtures import tolerance
from tests.fixtures.synthetic_tensor_v2 import FRONT_DIOPTERS

_REQUIRE_GPU = os.environ.get("ISUMMICRON_REQUIRE_GPU") == "1"
R, D, BOX_B = 12, 11, 15
NEW = dict(back_blend="tent", box_parity="odd")


def _need_gpu():
    from summicron.render import _engine_gpu
    reason = _engine_gpu.availability()
    if reason is not None:
        if _REQUIRE_GPU:
            pytest.fail("ISUMMICRON_REQUIRE_GPU=1 but the gpu engine is "
                        f"unavailable: {reason}")
        pytest.skip(f"gpu engine unavailable on this machine: {reason}")


# ---------------------------------------------------------------------------
# synthetic v3-grid scenes and tensors
# ---------------------------------------------------------------------------

def _mk_tensor(ref, box_f=33, plant=True, delta_front=None):
    """Field-varying, non-symmetric back (R1 node literals) and front blocks.
    ``delta_front``: kernels_front index holding a STRICT raw delta (a probe
    dict only: the loader forbids it in a file)."""
    rng = np.random.default_rng(37)
    kb = np.zeros((R, D, BOX_B, BOX_B), np.float32)
    kb[:, 0, BOX_B // 2, BOX_B // 2] = 1.0
    nf = len(FRONT_DIOPTERS)
    kf = np.zeros((R, nf, box_f, box_f), np.float32)
    for r in range(R):
        for d in range(1, D):
            kb[r, d] = _gauss(BOX_B, sig=1.0 + 0.15 * d + 0.02 * r,
                              dy=rng.uniform(-1.5, 1.5), dx=rng.uniform(-1.5, 1.5))
        for j in range(nf):
            kf[r, j] = _gauss(box_f, sig=box_f / 18.0 * (1 + 0.1 * j) + 0.04 * r,
                              dy=rng.uniform(-4, 4), dx=rng.uniform(-4, 4))
    if plant:
        kb[:, 4] = _pointlike(BOX_B)
        kf[:, 3] = _pointlike(box_f)
    if delta_front is not None:
        kf[:, delta_front] = 0.0
        kf[:, delta_front, box_f // 2, box_f // 2] = 1.0
    ratios = np.linspace(0.0, 1.0, D)
    return {
        "kernels": kb,
        "radial_edges": np.linspace(0.0, 1.0, R + 1),
        "defocus_ratios": ratios,
        "object_distances_m": V3_OD.copy(),
        "corpus_ref_long_edge": np.int64(ref),
        "focus_distance_m": np.array(FOCUS),
        "schema_version": "2.0",
        "front": {
            "kernels": kf,
            "signed_diopters": np.asarray(FRONT_DIOPTERS, dtype=np.float64),
            "object_distances_m": FRONT_OD.copy(),
            "labels": rk.front_labels_from_back_curve(V3_OD, ratios, FOCUS, FRONT_DIOPTERS),
            "box": box_f,
        },
        "signed": {"back_diopters": BACK_DD.copy(), "focus_index": 10},
    }


def _scene(w, h):
    """Receding ramp (+2.05 D in front to -1.40 D behind), lights on 8
    azimuths at radial_frac 0.6-0.98 and a light at each node / midpoint
    depth (back and front)."""
    rng = np.random.default_rng(5)
    img = rng.uniform(0.2, 0.5, size=(h, w, 3)).astype(np.float32)
    span = 3.45
    dd = 2.05 - span * np.arange(w) / (w - 1)
    depth = np.broadcast_to(
        (1.0 / np.maximum(1.0 / FOCUS + dd, 1.0 / 25.0))[None, :], (h, w)).astype(np.float32).copy()
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    hd = float(np.hypot(cy, cx))
    for k in range(8):
        th = (k + 0.5) * np.pi / 4
        rf = (0.6, 0.8, 0.98, 0.7)[k % 4]
        y = int(round(cy + rf * hd * np.sin(th)))
        x = int(round(cx + rf * hd * np.cos(th)))
        if 1 <= y < h - 1 and 1 <= x < w - 1:
            img[y - 1:y + 2, x - 1:x + 2] = 1.0
    nodes = sorted({-float(b) for b in BACK_DD} | {float(f) for f in FRONT_DIOPTERS})
    mids = [(a + b) / 2 for a, b in zip(nodes[:-1], nodes[1:])]
    for i, v in enumerate(nodes + mids):
        x = int(round((2.05 - v) * (w - 1) / span))
        y = 2 + (i * 7) % (h - 4)
        if 1 <= x < w - 1:
            img[y - 1:y + 2, x - 1:x + 2] = 1.0
    return img, depth


def _render(t, img, depth, engine, cancel=None, on_progress=None, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        _o, lin = cv.render(img, t, depth_m=depth, hdr_source="none", front_focus=True,
                            front_mask=depth < np.float32(FOCUS), engine=engine,
                            cancel=cancel, on_progress=on_progress, **kw)
    return np.asarray(lin)


@lru_cache(maxsize=None)
def _ref(w, h, ref, box_f, plant, delta_front):
    t = _mk_tensor(ref, box_f, plant, delta_front)
    img, depth = _scene(w, h)
    return _render(t, img, depth, "reference", **NEW)


def _check(ref_lin, lin):
    assert np.isfinite(lin).all()
    res = tolerance.evaluate(ref_lin, lin, tier="C")
    assert res["ok"], tolerance.summary(res)
    assert lin.tobytes() != ref_lin.tobytes(), "gpu must not be bit-identical to the reference"
    return res


# (w, h, ref, front box): ps 0.8 (back Z 12, front 26), ps 0.5 (8, 17|16),
# and a real-size 243-box front at ps 0.5 (Z 122; the lens 50 front at an even Z).
ROWS = [(64, 48, 80, 33), (64, 48, 128, 33), (160, 120, 320, 243)]


# ---------------------------------------------------------------------------
# fast, mlx-free
# ---------------------------------------------------------------------------

def test_signatures_keyword_only_defaults():
    from summicron.render import _engine_gpu as eg
    p = inspect.signature(eg.gpu_layered_gather).parameters
    assert p["box_parity"].default == "legacy" and p["_bank_node"].default is None
    assert p["box_parity"].kind is p["_bank_node"].kind is inspect.Parameter.KEYWORD_ONLY
    f = inspect.signature(eg.gpu_front_call).parameters
    assert f["box_parity"].default == "legacy" and f["box_parity"].kind is inspect.Parameter.KEYWORD_ONLY
    assert "bank_node" not in f and "_bank_node" not in f                      # the call knows j; never a parameter
    ref = inspect.signature(cv._layered_gather_diffuse).parameters
    # s40 T1: ``src_mask`` (back_halo H-a) is reference-only until the gpu port (T2).
    assert set(ref) - {"src_mask"} <= set(p)        # the E6 subset check still holds
    b = inspect.signature(eg._gather_body).parameters
    assert b["box_parity"].default == "legacy" and b["bank_node"].default is None


def test_module_import_stays_mlx_free_and_guard_has_no_importorskip():
    src = inspect.getsource(sys.modules[__name__])
    assert "pytest." + "importorskip" not in src
    import ast
    from pathlib import Path
    tree = ast.parse(Path(inspect.getsourcefile(sys.modules["summicron.render._engine_gpu"])).read_text())
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", "") or ""]
            assert not any(n.split(".")[0] == "mlx" for n in names)


def _required_none(fn):
    return {n: None for n, q in inspect.signature(fn).parameters.items()
            if q.kind is inspect.Parameter.KEYWORD_ONLY and q.default is inspect.Parameter.empty}


@pytest.mark.parametrize("bad", ["Odd", "", None, 1, "even"])
def test_gather_rejects_bad_box_parity(bad):
    from summicron.render import _engine_gpu as eg
    with pytest.raises(ValueError, match="box_parity must be 'legacy' or 'odd'"):
        eg.gpu_layered_gather(box_parity=bad, **_required_none(eg.gpu_layered_gather))


@pytest.mark.parametrize("bad", [-1, 1.5, "3", True])
def test_gather_rejects_bad_bank_node(bad):
    from summicron.render import _engine_gpu as eg
    with pytest.raises(ValueError, match="bank_node must be None or a non-negative int"):
        eg.gpu_layered_gather(box_parity="odd", _bank_node=bad, **_required_none(eg.gpu_layered_gather))


def _stub_gather_ret(H=6, W=6):
    return (np.zeros((H, W, 3), np.float32), np.zeros((H, W, 3), np.float32),
            np.ones((H, W), np.float32), np.zeros((H, W), np.float32),
            np.zeros((H, W), np.float32))


def test_front_call_passes_node_only_under_odd(monkeypatch):
    """A stand-in for the gather (no mlx): gpu_front_call(j=5) reaches it with
    _bank_node=5 and box_parity='odd' under odd; under legacy no new keyword."""
    from summicron.render import _engine_gpu as eg
    seen = []

    def spy(**kw):
        seen.append(kw)
        return _stub_gather_ret()

    monkeypatch.setattr(eg, "gpu_layered_gather", spy)
    H = W = 6
    kf = np.zeros((R, 12, 9, 9), np.float32)
    common = dict(
        kf_all=kf, j=5, kind="colour",
        img_diffuse_pad=np.zeros((H + 8, W + 8, 3), np.float32),
        img_bright_pad=np.zeros((H + 8, W + 8, 3), np.float32),
        img_full_pad=np.zeros((H + 8, W + 8, 3), np.float32),
        region=np.ones((H, W), bool),
        radial_frac_map=np.zeros((H, W), np.float32), r_centers=np.linspace(0.1, 0.9, R),
        wedge_idx=np.zeros((H, W), np.int32), front_scaled=9, front_pad=4,
        pix_scale=1.0, H=H, W=W)
    eg.gpu_front_call(**common)
    eg.gpu_front_call(box_parity="legacy", **common)
    eg.gpu_front_call(box_parity="odd", **common)
    legacy, legacy2, odd = seen
    assert "box_parity" not in legacy and "_bank_node" not in legacy
    assert "box_parity" not in legacy2 and "_bank_node" not in legacy2
    assert odd["box_parity"] == "odd" and odd["_bank_node"] == 5
    assert odd["kernels"].shape[1] == 1 and np.shares_memory(odd["kernels"], kf)   # a VIEW of row j


def test_gather_hands_parity_to_the_body_only_under_odd(monkeypatch):
    """With a fake ``mlx.core`` and a stand-in body (no mlx needed) the gather
    passes box_parity / bank_node to ``_gather_body`` only under odd."""
    from summicron.render import _engine_gpu as eg
    seen = []

    def body(mx, ex, P, **kw):
        seen.append(kw)
        return _stub_gather_ret(), 0

    monkeypatch.setattr(eg, "_gather_body", body)
    fake = mock.MagicMock()
    monkeypatch.setitem(sys.modules, "mlx", fake)
    monkeypatch.setitem(sys.modules, "mlx.core", fake.core)
    H = W = 6
    kw = dict(
        depth_m=np.zeros((H, W), np.float32), slab_w=np.ones((1, H, W), np.float32),
        img_lin=np.zeros((H, W, 3), np.float32), img_padded=None, img_diffuse_padded=None,
        img_bright_padded=None, kernels=np.zeros((R, 1, 3, 3), np.float32),
        defocus_ratios=np.zeros(1), radial_frac_map=None, r_centers=np.linspace(0.1, 0.9, R),
        wedge_idx=None, kH=3, kW=3, pad=1, pix_scale=1.0, scaled_ksize=3, H=H, W=W,
        emit_log=False)
    eg.gpu_layered_gather(**kw)
    eg.gpu_layered_gather(box_parity="odd", _bank_node=4, **kw)
    leg, odd = seen
    assert "box_parity" not in leg and "bank_node" not in leg
    assert odd["box_parity"] == "odd" and odd["bank_node"] == 4


def test_legacy_executors_pass_no_parity(monkeypatch):
    from summicron.render import _engine_gpu as eg
    src = inspect.getsource(eg.gpu_front_call)
    assert '"_bank_node": int(j)' in src
    assert 'if box_parity == "legacy" else' in src


# ---------------------------------------------------------------------------
# gpu rows
# ---------------------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("w,h,ref,box_f", ROWS, ids=["ps0.8", "ps0.5", "front243_ps0.5"])
def test_hard_row_tents_odd_within_gpu_ceilings(w, h, ref, box_f):
    _need_gpu()
    t = _mk_tensor(ref, box_f)
    img, depth = _scene(w, h)
    gl = _render(t, img, depth, "gpu", **NEW)
    rl = _ref(w, h, ref, box_f, True, None)
    res = _check(rl, gl)
    print(tolerance.summary(res))
    # the switches really act on gpu: tents+odd differ from the legacy gpu render
    leg = _render(t, img, depth, "gpu")
    assert leg.tobytes() != gl.tobytes()


def _ref_bank(t, img, depth):
    """Capture the REFERENCE bank: keys (block box, node, ri, a | 'delta') ->
    {sha of the rotated, renormalised kernel, sha of the stamped kernel}."""
    got: dict = {}
    st = {"cur": None, "a": None}
    real_b, real_a, real_r, real_s = (cv._build_basis_kernel, cv._apply_kernel,
                                      cv.ndimage_rotate, cv._bright_stamp)

    def sha(x):
        return hashlib.sha256(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest()

    def bb(ri, d, use_idx, dr, kernels, kH, kW, ps, K, **kw):
        st["cur"] = (int(kH), int(d), int(ri))
        return real_b(ri, d, use_idx, dr, kernels, kH, kW, ps, K, **kw)

    def ak(kernel_base, *a, **kw):
        flag = kw.get("delta_flag")
        isd = bool(kernel_base.max() > 0.5 * kernel_base.sum()) if flag is None else bool(flag)
        if isd:
            got.setdefault(st["cur"] + ("delta",), set()).add((sha(kernel_base), None))
        st["a"] = None
        return real_a(kernel_base, *a, **kw)

    def rot(k, deg, *a, **kw):
        theta = -float(deg) - 90.0
        st["a"] = int(round((theta + 180.0) / 45.0 - 0.5))
        return real_r(k, deg, *a, **kw)

    def stamp(k, gain):
        out = real_s(k, gain)
        if st["a"] is not None:
            got.setdefault(st["cur"] + (st["a"],), set()).add((sha(k), sha(out)))
        return out

    with mock.patch.object(cv, "_build_basis_kernel", bb), mock.patch.object(cv, "_apply_kernel", ak), \
            mock.patch.object(cv, "ndimage_rotate", rot), mock.patch.object(cv, "_bright_stamp", stamp):
        _render(t, img, depth, "reference", **NEW)
    return got


def _gpu_bank(t, img, depth):
    got: dict = {}
    real = ts.slab_bank

    def sha(x):
        return hashlib.sha256(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest()

    def spy(d, **kw):
        units = real(d, **kw)
        node = kw.get("bank_node")
        node = int(d if node is None else node)
        box = int(kw["kernels"].shape[-1])
        for u in units:
            if not u.bank:
                continue
            if u.a is None:
                got.setdefault((box, node, u.ri, "delta"), set()).add((sha(u.kernel), None))
            else:
                got.setdefault((box, node, u.ri, u.a), set()).add((sha(u.kernel), sha(u.kernel_bright)))
        return units

    with mock.patch.object(ts, "slab_bank", spy):
        _render(t, img, depth, "gpu", **NEW)
    return got


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("w,h,ref,box_f", [ROWS[0], ROWS[2]], ids=["ps0.8", "front243_ps0.5"])
def test_bank_sha256_equals_reference(w, h, ref, box_f):
    """Every unit the gpu bank builds (back, V2b, front; built on the CPU by
    ts.slab_bank) has the sha256 of the reference's rotated, renormalised
    kernel and of its stamped kernel, captured from the reference path."""
    _need_gpu()
    t = _mk_tensor(ref, box_f)
    img, depth = _scene(w, h)
    refb = _ref_bank(t, img, depth)
    gpub = _gpu_bank(t, img, depth)
    assert len(gpub) > 50 and len(refb) >= len(gpub)
    boxes = {k[0] for k in gpub}
    assert boxes == {BOX_B, box_f}, "both blocks must be banked"
    missing = [k for k in gpub if k not in refb]
    assert not missing, missing[:5]
    bad = [k for k in gpub if not gpub[k] <= refb[k]]
    assert not bad, bad[:5]
    nodes_f = {k[1] for k in gpub if k[0] == box_f}
    assert len(nodes_f) >= 10, "the front nodes are banked per node, not through index 0"


def _mutant_run(kind, t, img, depth):
    from summicron.render import _engine_gpu as eg
    real_g, real_f = eg.gpu_layered_gather, eg.gpu_front_call

    def g(**kw):
        caller = sys._getframe(1).f_code.co_name
        if kind == "back" and caller == "render":
            kw.pop("box_parity", None), kw.pop("_bank_node", None)
        if kind == "v2b" and caller == "_run_gather":
            kw.pop("box_parity", None), kw.pop("_bank_node", None)
        if kind == "node" and caller == "gpu_front_call":
            kw.pop("_bank_node", None)
        return real_g(**kw)

    def f(**kw):
        if kind == "front" and kw.get("kind") in ("colour", "coverage"):
            kw.pop("box_parity", None)
        if kind == "inpaint" and str(kw.get("kind", "")).startswith("inpaint"):
            kw.pop("box_parity", None)
        return real_f(**kw)

    with mock.patch.object(eg, "gpu_layered_gather", g), mock.patch.object(eg, "gpu_front_call", f):
        return _render(t, img, depth, "gpu", **NEW)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("kind", ["back", "v2b", "front", "inpaint", "node"])
def test_mutants_fail_the_tolerance_at_even_z(kind):
    """Each dropped hop must break the gpu ceilings at an even-Z geometry (ps
    0.8: back 12, front 26). The unmutated gpu render passes on the same row
    (non-vacuous). ``node`` plants a strict raw delta at kernels_front index 3
    (a probe dict): without bank_node the view-row-0 test calls it a delta."""
    _need_gpu()
    w, h, ref, box_f = ROWS[0]
    delta_front = 3 if kind == "node" else None
    t = _mk_tensor(ref, box_f, plant=False, delta_front=delta_front)
    img, depth = _scene(w, h)
    rl = _ref(w, h, ref, box_f, False, delta_front)
    ok = _render(t, img, depth, "gpu", **NEW)
    assert tolerance.evaluate(rl, ok, tier="C")["ok"], "the unmutated gpu row must pass"
    mut = _mutant_run(kind, t, img, depth)
    res = tolerance.evaluate(rl, mut, tier="C")
    print(kind, tolerance.summary(res))
    assert not res["ok"], f"mutant {kind} survived: {tolerance.summary(res)}"


@pytest.mark.gpu
def test_cancel_mid_render_raises_cancelled_error():
    _need_gpu()
    from summicron.render.api import CancelledError
    t = _mk_tensor(80)
    img, depth = _scene(32, 24)
    ev = threading.Event()
    lines = []

    def prog(msg):
        lines.append(msg)
        ev.set()

    with pytest.raises(CancelledError):
        _render(t, img, depth, "gpu", cancel=ev, on_progress=prog, **NEW)
    assert lines, "progress must have fired before the cancel"


def _seam(ref, node, engine, W=64, H=48, edge=24):
    """The harness ``seam_metric(synth=True)`` recipe, re-implemented: centred
    Gaussians in every node, a front half-plane over an in-focus field."""
    t = _mk_tensor(ref, 33, plant=False)
    for r in range(R):
        for d in range(1, D):
            t["kernels"][r, d] = _gauss(BOX_B, sig=BOX_B / 8.0)
        for j in range(len(FRONT_DIOPTERS)):
            t["front"]["kernels"][r, j] = _gauss(33, sig=33 / 8.0)
    img = np.empty((H, W, 3), np.float32)
    img[...] = np.array([0.30, 0.55, 0.20], np.float32)
    img[:, :edge] = np.array([0.85, 0.35, 0.65], np.float32)
    mask = np.zeros((H, W), bool)
    mask[:, :edge] = True
    depth = np.full((H, W), np.float32(FOCUS), np.float32)
    depth[mask] = np.float32(FRONT_OD[node])
    with contextlib.redirect_stdout(io.StringIO()):
        _u, lin = cv.render(img, t, depth_m=depth, hdr_source="none", front_focus=True,
                            front_mask=mask, occlusion_compositing="off", engine=engine, **NEW)
    lin = np.asarray(lin, np.float64)
    lin_in = cv.srgb_to_linear(img).astype(np.float64)
    pf = int(round(33 * max(H, W) / ref)) // 2
    step = float(np.max(np.abs(lin_in[0, 0] - lin_in[0, -1])))
    cols = range(max(0, edge - pf), min(W, edge + pf))
    return max(float(np.max(np.ptp(lin[:, c], axis=0))) for c in cols) / step


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("node", [1, 11])
def test_seam_synth_even_z_front_within_1e5(node):
    """P-1: the F1 seam on gpu at an even-Z front side (33 -> 26 at ps 0.8)
    under tents + odd is <= 1e-5. A miss is a STOP with numbers."""
    _need_gpu()
    s = _seam(80, node, "gpu")
    print(f"seam gpu node {node}: {s:.3e} (reference {_seam(80, node, 'reference'):.3e})")
    assert s <= 1e-5, s
