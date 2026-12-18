"""s37 Tier C, package C2 (locked-spec-s37-engines.md §2.2, §3 C2): the tiled
engine honours ``box_parity="odd"`` (and so renders the v3 grid with the tent
weights through the same kernel bank as the reference).

Fast (mlx-free, synthetic):
  * signature / validation of ``tiled_layered_gather`` and ``tiled_front_call``;
  * a spy that ``tiled_front_call(j=5)`` reaches ``ts.slab_bank`` with
    ``bank_node=5`` under odd and with NO new keyword under legacy, and the
    planted-delta front row (E3 trap) takes 8 wedges end to end;
  * ``predict_holes`` / argmax donor parity on tent ``slab_w`` (node and
    midpoint).

Slow (synthetic v3-grid tensor, tiled vs reference, tent + odd, HARD rows):
  * full frame and annulus within the tiled ceilings (max e <= 1e-5, p99.9 <=
    1e-6, energy 1e-5, u8 <= 1) at ps 0.8, 0.5333, 0.5 and a 243-box front at
    ps 0.5; never bit-identical to the reference; lights on 16 azimuths at
    radial_frac 0.6-0.98 sitting on back nodes, back tent midpoints, front
    nodes and front tent midpoints;
  * the tiled weight path receives the exact ``compute_slab_weights_tent``
    stack and a ``TentFrontPartition``;
  * sha256 equality of the rotated / renormalised / stamped kernels, keyed
    (block, node, ri, a | delta), reference vs tiled, back + V2b + front;
  * five mutants (drop ``box_parity`` in the back gather, the V2b gather, the
    front colour/coverage call, the front inpaint call; drop ``bank_node``),
    each of which must FAIL the tolerance at an even-Z geometry;
  * cancel; progress lines;
  * one row per lens on the real v3clean tensors at 2048 and 2856 geometry
    (skipped when the files are absent).

Synthetic tensors are built here; nothing is read from ``runs/`` except the
v3clean rows.
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import io
import threading
import warnings
from pathlib import Path

import numpy as np
import pytest

from summicron.render import _engine_tiled as et
from summicron.render import _front as front_mod
from summicron.render import _tile_schedule as ts
from summicron.render import convolve as cv
from summicron.render.api import CancelledError
from tests.fixtures import tolerance
from tests.fixtures.synthetic_tensor_v2 import FRONT_DIOPTERS
from tests.unit.test_s37_box_parity import BACK_DD, D, FOCUS, R, _g
from tests.unit.test_s37_box_parity import _tensor as _bp_tensor
from tests.unit.test_s37_tile_schedule_parity import GAIN, R_CENTERS, _bank, _frame

ROOT = Path(__file__).resolve().parents[2]
V3CLEAN = ROOT / "runs" / "s37" / "tensors" / "v3clean"
BOX_B = 15
N = 96
FD = np.asarray(FRONT_DIOPTERS, dtype=np.float64)


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# fast: signature, validation, bank_node spy, E3 end to end
# ---------------------------------------------------------------------------

def test_signatures_are_keyword_only_with_legacy_defaults():
    g = inspect.signature(et.tiled_layered_gather).parameters
    f = inspect.signature(et.tiled_front_call).parameters
    for sig, names in ((g, ("box_parity", "bank_node")), (f, ("box_parity",))):
        for nme in names:
            assert sig[nme].kind is inspect.Parameter.KEYWORD_ONLY, nme
    assert g["box_parity"].default == "legacy" and g["bank_node"].default is None
    assert f["box_parity"].default == "legacy"
    assert "bank_node" not in f                       # the call owns j; no second knob


@pytest.mark.parametrize("bad", ["even", "", None, 1, "ODD"])
def test_gather_rejects_bad_box_parity_before_any_work(bad):
    kw = {p.name: None for p in inspect.signature(et.tiled_layered_gather).parameters.values()
          if p.kind is inspect.Parameter.KEYWORD_ONLY and p.default is inspect.Parameter.empty}
    with pytest.raises(ValueError, match="box_parity must be 'legacy' or 'odd'"):
        et.tiled_layered_gather(box_parity=bad, **kw)


@pytest.mark.parametrize("bad", [-1, 1.5, "3", True])
def test_gather_rejects_bad_bank_node(bad):
    kw = {p.name: None for p in inspect.signature(et.tiled_layered_gather).parameters.values()
          if p.kind is inspect.Parameter.KEYWORD_ONLY and p.default is inspect.Parameter.empty}
    with pytest.raises(ValueError, match="bank_node must be None or a non-negative int"):
        et.tiled_layered_gather(box_parity="odd", bank_node=bad, **kw)


def test_no_ndimage_rotate_and_k_refusal_kept():
    src = inspect.getsource(et)
    assert "ndimage_rotate" not in src
    assert "bank_node=" in src and "box_parity" in src
    assert "keyed on content under legacy" in src      # corrected docstring (C2)


def _front_call_kwargs(kf_all, n=48, K=21):
    rf, wedge = _frame(n)
    z = np.zeros((n + K - 1, n + K - 1, 3), np.float32)
    z[10:30, 12:36] = 0.5
    return dict(
        kf_all=kf_all, kind="colour", img_diffuse_pad=z, img_bright_pad=z, img_full_pad=z,
        region=np.ones((n, n), bool), radial_frac_map=rf, r_centers=R_CENTERS,
        wedge_idx=wedge, front_scaled=K, front_pad=K // 2, pix_scale=1.0, H=n, W=n,
        bright_stamp_gain=GAIN)


def _spy_slab_bank(monkeypatch):
    seen = []
    real = ts.slab_bank

    def spy(d, **kw):
        units = real(d, **kw)
        seen.append((d, dict(kw), units))
        return units

    monkeypatch.setattr(ts, "slab_bank", spy)
    return seen


def test_front_call_reaches_slab_bank_with_bank_node_only_under_odd(monkeypatch):
    kf = _bank(21, nodes=8)
    seen = _spy_slab_bank(monkeypatch)
    et.tiled_front_call(j=5, **_front_call_kwargs(kf))
    assert len(seen) == 1
    assert seen[0][0] == 0
    assert "box_parity" not in seen[0][1] and "bank_node" not in seen[0][1]
    seen.clear()
    et.tiled_front_call(j=5, box_parity="odd", **_front_call_kwargs(kf))
    assert len(seen) == 1
    assert seen[0][0] == 0                              # the view always shows d = 0 ...
    assert seen[0][1]["box_parity"] == "odd" and seen[0][1]["bank_node"] == 5   # ... the node is passed
    seen.clear()
    et.tiled_front_call(j=0, box_parity="odd", **_front_call_kwargs(kf))
    assert seen[0][1]["bank_node"] == 0


def _n_wedge_units(units):
    return sum(1 for u in units if u.a is not None), sum(1 for u in units if u.a is None)


def test_planted_delta_at_front_row_takes_wedges_end_to_end_and_mutant_breaks_it(monkeypatch):
    kf = _bank(21, nodes=8)
    k = np.zeros((21, 21), np.float32)
    k[10, 10] = 1.0                                     # strict raw delta planted at row 3
    kf[:, 3] = k
    seen = _spy_slab_bank(monkeypatch)
    et.tiled_front_call(j=3, box_parity="odd", **_front_call_kwargs(kf))
    wedge, delta = _n_wedge_units(seen[0][2])
    assert wedge > 0 and delta == 0, (wedge, delta)     # R10.4: only node 0 is a delta
    # row 0 is the one true delta under odd
    seen.clear()
    et.tiled_front_call(j=0, box_parity="odd", **_front_call_kwargs(kf))
    assert _n_wedge_units(seen[0][2])[1] > 0
    # mutant: the call drops bank_node -> the one-node view reads as node 0
    real = ts.slab_bank
    muts = []

    def dropper(d, **kw):
        kw.pop("bank_node", None)
        u = real(d, **kw)
        muts.append(u)
        return u

    monkeypatch.setattr(ts, "slab_bank", dropper)
    et.tiled_front_call(j=3, box_parity="odd", **_front_call_kwargs(kf))
    wedge_m, delta_m = _n_wedge_units(muts[0])
    assert delta_m > 0 and wedge_m == 0                 # the mutant is visibly different


def test_legacy_front_call_is_unchanged_by_the_new_keyword():
    kf = _bank(21, nodes=8)
    a = et.tiled_front_call(j=4, **_front_call_kwargs(kf))
    b = et.tiled_front_call(j=4, box_parity="legacy", **_front_call_kwargs(kf))
    for x, y in zip(a, b):
        assert x.tobytes() == y.tobytes()


# ---------------------------------------------------------------------------
# fast: predict_holes and argmax donors on tent slab_w
# ---------------------------------------------------------------------------

def _tent_stack(dds):
    """Tent slab_w for pixels at the given diopter offsets BEHIND the focus."""
    od = np.concatenate(([FOCUS], 1.0 / (1.0 / FOCUS - BACK_DD)))
    z = (1.0 / (1.0 / FOCUS - np.asarray(dds, dtype=np.float64)))[None, :]
    return cv.compute_slab_weights_tent(z.astype(np.float64), od)


def test_predict_holes_and_argmax_on_tent_weights():
    nodes = np.concatenate(([0.0], BACK_DD))
    sw = _tent_stack(nodes)
    assert sw.shape == (D, 1, len(nodes))
    # at a node the tent is 1 on that node, 0 elsewhere (every slab has a donor)
    assert (np.argmax(sw[:, 0, :], axis=0) == np.arange(D)).all()
    assert not ts.predict_holes(sw, cv._EMPTY_SKIP_THRESH)
    mids = 0.5 * (nodes[:-1] + nodes[1:])
    swm = _tent_stack(mids)
    # a midpoint: 0.5 / 0.5, the donor argmax is the node NEARER focus (lower index)
    assert np.allclose(np.sort(swm, axis=0)[-2:].sum(axis=0), 1.0, atol=1e-6)
    top2 = np.sort(swm, axis=0)[-2:, 0, :]
    assert np.allclose(top2, 0.5, atol=1e-4)
    assert (np.argmax(swm[:, 0, :], axis=0) == np.arange(D - 1)).all()
    assert not ts.predict_holes(swm, cv._EMPTY_SKIP_THRESH)
    # a real hole is still predicted (the 0.02 acc threshold)
    hole = swm.copy()
    hole[:, 0, 0] = 0.0
    assert ts.predict_holes(hole, cv._EMPTY_SKIP_THRESH)


def test_predict_holes_matches_the_reference_definition_on_tent_weights():
    rng = np.random.default_rng(3)
    z = rng.uniform(0.3, 9.0, (40, 40))
    od = np.concatenate(([FOCUS], 1.0 / (1.0 / FOCUS - BACK_DD)))
    sw = cv.compute_slab_weights_tent(np.where(z < FOCUS, FOCUS, z), od)
    acc = np.zeros(sw.shape[1:], np.float32)
    for d in range(sw.shape[0]):
        if float(sw[d].max()) < cv._EMPTY_SKIP_THRESH:
            continue
        acc += sw[d].astype(np.float32)
    assert ts.predict_holes(sw, cv._EMPTY_SKIP_THRESH) == bool((acc < 0.02).any())


# ---------------------------------------------------------------------------
# slow: the synthetic v3-grid scene and the tent + odd tiled-vs-reference rows
# ---------------------------------------------------------------------------

def _tensor_boxes(ref, box_f=33):
    t = _bp_tensor(ref)
    if box_f != 33:
        sc = box_f / 33.0
        c = box_f // 2
        kf = np.zeros((R, len(FRONT_DIOPTERS), box_f, box_f))
        for r in range(R):
            for j in range(len(FRONT_DIOPTERS)):
                g = _g(box_f, c + (3 + j % 3) * sc, c - (4 + j % 2) * sc,
                       (1.8 + 0.3 * j + 0.05 * r) * sc, (2.4 + 0.2 * j) * sc)
                g = g + 0.5 * _g(box_f, c - (5 + j % 3) * sc, c + (4 + j % 2) * sc,
                                 (2.4 + 0.2 * j) * sc, (1.8 + 0.3 * j) * sc)
                kf[r, j] = g / g.sum()
        t["front"]["kernels"] = kf.astype(np.float32)
        t["front"]["box"] = box_f
    return t


def _z_of(s):
    """Depth of a pixel at signed diopter offset ``s`` (front positive)."""
    return 1.0 / (1.0 / FOCUS + s)


def _light_offsets(back_dd=BACK_DD, front=FD):
    """16 signed offsets: back nodes, back tent midpoints, front nodes, front
    tent midpoints (diopters), interleaved so every azimuth class sees each."""
    b = np.concatenate(([0.0], back_dd))
    bn = [-back_dd[k] for k in (0, 3, 6, 9)]
    bm = [-0.5 * (b[k] + b[k + 1]) for k in (2, 4, 7, 9)]
    fn = [front[j] for j in (0, 4, 8, 11)]
    fm = [0.5 * (front[j] + front[j + 1]) for j in (1, 5, 9, 10)]
    out = []
    for i in range(4):
        out += [bn[i], fn[i], bm[i], fm[i]]
    return out


def _hard_scene(n=N, light=1.0, seed=37, back_dd=BACK_DD, front=FD):
    """A textured ramp from the +1.9 D front to the back cap, plus 16 lights on
    16 azimuths at radial_frac 0.6-0.98, each on its own depth patch."""
    rng = np.random.default_rng(seed)
    img = rng.uniform(0.2, 0.45, size=(n, n, 3)).astype(np.float32)
    s_ramp = np.linspace(1.9, -float(back_dd[-1]) + 0.01, n)[None, :] + 0.0 * np.arange(n)[:, None]
    depth = _z_of(s_ramp).astype(np.float32)
    c = (n - 1) / 2.0
    half = np.hypot(c, c)
    offs = _light_offsets(back_dd, front)
    yy, xx = np.mgrid[0:n, 0:n]
    rfs = []
    for i, s in enumerate(offs):
        th = i * (2 * np.pi / 16)
        r = min(0.93 * half, 0.46 * n / max(abs(np.cos(th)), abs(np.sin(th))))
        cy, cx = c + r * np.sin(th), c + r * np.cos(th)
        rfs.append(r / half)
        iy, ix = int(round(cy)), int(round(cx))
        img[max(iy - 1, 0):iy + 2, max(ix - 1, 0):ix + 2] = light
        patch = (yy - iy) ** 2 + (xx - ix) ** 2 <= (0.06 * n) ** 2
        depth[patch] = np.float32(_z_of(s))
    assert min(rfs) >= 0.6 and max(rfs) <= 0.98, (min(rfs), max(rfs))
    return img, depth


def _render(engine, t, img, depth, **kw):
    lines: list[str] = []
    opts = dict(bright_thresh=0.8, bright_stamp_gain=GAIN, hdr_source="none")
    opts.update(kw)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if True:
            out, lin = cv.render(
                img, t, depth_m=depth, front_focus=True,
                front_mask=depth < np.float32(FOCUS - 1e-9), engine=engine,
                back_blend="tent", box_parity="odd", on_progress=lines.append, **opts)
    return np.asarray(out), np.asarray(lin), lines


def _capture_reference(rec):
    """Spy the REFERENCE kernel pipeline during a real render."""
    cur = {}
    real_b, real_a = cv._build_basis_kernel, cv._apply_kernel
    real_r, real_s = cv.ndimage_rotate, cv._bright_stamp

    def b(*a, **k):
        cur.update(ri=int(a[0]), node=int(a[1]),
                   block="back" if a[4].shape[-1] == BOX_B else "front")
        return real_b(*a, **k)

    def ap(kernel_base, *a, delta_flag=None, **k):
        flag = (bool(delta_flag) if delta_flag is not None
                else bool(kernel_base.max() > 0.5 * kernel_base.sum()))
        if flag:
            rec.setdefault((cur["block"], cur["node"], cur["ri"], "delta"), set()).add(
                (_sha(kernel_base), None, True))
        return real_a(kernel_base, *a, delta_flag=delta_flag, **k)

    def rot(x, rot_deg, *a, **k):
        cur["a"] = int(round((-rot_deg - 90.0) / 45.0 + cv.N_ANG / 2 - 0.5))
        return real_r(x, rot_deg, *a, **k)

    def stamp(rotated, gain):
        out = real_s(rotated, gain)
        rec.setdefault((cur["block"], cur["node"], cur["ri"], cur["a"]), set()).add(
            (_sha(rotated), _sha(out), False))
        return out

    cv._build_basis_kernel, cv._apply_kernel = b, ap
    cv.ndimage_rotate, cv._bright_stamp = rot, stamp
    return lambda: (setattr(cv, "_build_basis_kernel", real_b), setattr(cv, "_apply_kernel", real_a),
                    setattr(cv, "ndimage_rotate", real_r), setattr(cv, "_bright_stamp", real_s))


def _capture_tiled(rec, unbanked):
    real = ts.slab_bank

    def sb(d, **kw):
        units = real(d, **kw)
        bn = kw.get("bank_node")
        node = int(d if bn is None else bn)
        block = "back" if kw["kernels"].shape[-1] == BOX_B else "front"
        for u in units:
            key = (block, node, u.ri, "delta" if u.a is None else u.a)
            if not u.bank:
                unbanked.add(key)
                continue
            rec.setdefault(key, set()).add(
                (_sha(u.kernel), None if u.a is None else _sha(u.kernel_bright), u.a is None))
        return units

    ts.slab_bank = sb
    return lambda: setattr(ts, "slab_bank", real)


ROWS = {
    "ps0.8": dict(ref=120, box_f=33),
    "ps0.5333": dict(ref=180, box_f=33),
    "ps0.5_2856": dict(ref=192, box_f=33),
    "front243_ps0.5": dict(ref=192, box_f=243),
}
_ROW_CACHE: dict = {}


def _row(name):
    if name not in _ROW_CACHE:
        cfg = ROWS[name]
        t = _tensor_boxes(cfg["ref"], cfg["box_f"])
        img, depth = _hard_scene()
        ref_rec, til_rec, unb = {}, {}, set()
        undo = _capture_reference(ref_rec)
        try:
            ref = _render("reference", t, img, depth)
        finally:
            undo()
        undo = _capture_tiled(til_rec, unb)
        try:
            til = _render("tiled", t, img, depth)
        finally:
            undo()
        _ROW_CACHE[name] = dict(t=t, img=img, depth=depth, ref=ref, til=til,
                                ref_rec=ref_rec, til_rec=til_rec, unbanked=unb)
    return _ROW_CACHE[name]


def _check(ref, til, tag):
    res = tolerance.evaluate(ref[1], til[1], tier="B", ref8=ref[0], test8=til[0])
    assert res["ok"], f"{tag}: {tolerance.summary(res)}"
    return res


@pytest.mark.slow
@pytest.mark.parametrize("name", list(ROWS))
def test_hard_row_tiled_within_ceilings_of_reference_tent_odd(name):
    row = _row(name)
    ref, til = row["ref"], row["til"]
    z_b = round(BOX_B * ROWS[name]["ref"] ** -1 * N)
    assert z_b % 2 == 0, "the row must exercise an EVEN zoomed back side"
    _check(ref, til, name)
    assert np.isfinite(til[1]).all()
    assert til[1].tobytes() != ref[1].tobytes()          # no fallback: never bit-identical
    assert any(ln.startswith("  front-pass:") for ln in til[2])
    assert any("tent knee" in ln for ln in til[2])


@pytest.mark.slow
@pytest.mark.parametrize("name", ["ps0.8", "front243_ps0.5"])
def test_kernel_bank_sha_equality_back_v2b_front(name):
    row = _row(name)
    ref, til, unb = row["ref_rec"], row["til_rec"], row["unbanked"]
    assert ref and til
    assert {k[0] for k in ref} == {"back", "front"}
    for rec in (ref, til):
        for key, vals in rec.items():
            assert len(vals) == 1, (key, vals)          # one kernel per (block, node, ri, a)
    for key, vals in til.items():
        assert key in ref, f"tiled banks {key} that the reference never built"
        assert vals == ref[key], key
    for key in set(ref) - set(til):
        assert key in unb, f"reference built {key}; tiled neither banked nor flagged it empty"
    # field dependence survived: all 12 bins, all 8 wedges, many nodes on both blocks
    assert {k[2] for k in til} == set(range(R))
    assert {k[3] for k in til if k[3] != "delta"} == set(range(cv.N_ANG))
    assert len({k[1] for k in til if k[0] == "back"}) >= 8
    assert len({k[1] for k in til if k[0] == "front"}) >= 8


@pytest.mark.slow
def test_tiled_weight_path_is_the_tent_stack_and_front_partition(monkeypatch):
    t = _tensor_boxes(120)
    img, depth = _hard_scene()
    calls, parts = [], []
    real_g = et.tiled_layered_gather
    real_p = front_mod.TentFrontPartition

    def g(**kw):
        calls.append(kw)
        return real_g(**kw)

    class P(real_p):
        def __init__(self, *a, **k):
            parts.append(1)
            super().__init__(*a, **k)

    monkeypatch.setattr(et, "tiled_layered_gather", g)
    monkeypatch.setattr(front_mod, "TentFrontPartition", P)
    _render("tiled", t, img, depth)
    back = [c for c in calls if not c.get("_skip_holes")]
    assert len(back) >= 2                                  # the back gather and the V2b gather(s)
    expect = cv.compute_slab_weights_tent(back[0]["depth_m"], t["object_distances_m"])
    assert np.array_equal(back[0]["slab_w"], expect)
    legacy = cv.compute_slab_weights(back[0]["depth_m"], t["object_distances_m"])
    assert not np.array_equal(back[0]["slab_w"], legacy)   # negative control: tents != legacy
    assert parts, "the front pass did not use TentFrontPartition"
    assert all(c.get("box_parity") == "odd" for c in calls)


def _mutant_fails(monkeypatch, which, name="ps0.8", t=None):
    row = _row(name)
    t = row["t"] if t is None else t
    real_g, real_f = et.tiled_layered_gather, et.tiled_front_call
    state = {"back_calls": 0}

    def g(**kw):
        if not kw.get("_skip_holes"):
            state["back_calls"] += 1
            if which == "back" and state["back_calls"] == 1:
                kw.pop("box_parity", None)
                kw.pop("bank_node", None)
            if which == "v2b" and state["back_calls"] > 1:
                kw.pop("box_parity", None)
                kw.pop("bank_node", None)
        elif which == "bank_node":
            kw.pop("bank_node", None)
        return real_g(**kw)

    def f(**kw):
        kind = kw.get("kind")
        if which == "front" and kind in ("colour", "coverage"):
            kw.pop("box_parity", None)
        if which == "inpaint" and kind in ("inpaint_colour", "inpaint_coverage"):
            kw.pop("box_parity", None)
        return real_f(**kw)

    monkeypatch.setattr(et, "tiled_layered_gather", g)
    monkeypatch.setattr(et, "tiled_front_call", f)
    til = _render("tiled", t, row["img"], row["depth"])
    res = tolerance.evaluate(row["ref"][1], til[1], tier="B", ref8=row["ref"][0], test8=til[0])
    return res, state


@pytest.mark.slow
@pytest.mark.parametrize("which", ["back", "v2b", "front", "inpaint"])
def test_mutant_dropping_box_parity_fails_the_tolerance(monkeypatch, which):
    res, state = _mutant_fails(monkeypatch, which)
    if which == "v2b":
        assert state["back_calls"] > 1, "the scene never reached the V2b gather"
    assert not res["ok"], f"mutant {which} still within the ceilings: {tolerance.summary(res)}"


@pytest.mark.slow
def test_mutant_dropping_bank_node_fails_on_a_planted_front_delta(monkeypatch):
    t = _tensor_boxes(120)
    kf = t["front"]["kernels"].copy()
    d = np.zeros((33, 33), np.float32)
    d[16, 16] = 1.0
    kf[:, 4] = d                                           # strict raw delta at front row 4 (kf_all row 5)
    t["front"]["kernels"] = kf
    img, depth = _hard_scene()
    ref = _render("reference", t, img, depth)
    til = _render("tiled", t, img, depth)
    _check(ref, til, "planted delta, unmutated")
    real_g = et.tiled_layered_gather

    def g(**kw):
        if kw.get("_skip_holes"):
            kw.pop("bank_node", None)
        return real_g(**kw)

    monkeypatch.setattr(et, "tiled_layered_gather", g)
    mut = _render("tiled", t, img, depth)
    res = tolerance.evaluate(ref[1], mut[1], tier="B", ref8=ref[0], test8=mut[0])
    assert not res["ok"], tolerance.summary(res)


@pytest.mark.slow
def test_cancel_mid_render_raises_and_progress_lines_match_the_reference():
    t = _tensor_boxes(120)
    img, depth = _hard_scene()
    ev = threading.Event()
    seen = []

    def prog(line):
        seen.append(line)
        if len(seen) >= 2:
            ev.set()

    with (pytest.raises(CancelledError), contextlib.redirect_stdout(io.StringIO()),
          warnings.catch_warnings()):
        warnings.simplefilter("ignore")
        if True:
            cv.render(img, t, depth_m=depth, front_focus=True,
                      front_mask=depth < np.float32(FOCUS - 1e-9), engine="tiled",
                      back_blend="tent", box_parity="odd", on_progress=prog,
                      cancel=ev, hdr_source="none")
    row = _row("ps0.8")
    assert row["ref"][2] and len(row["ref"][2]) == len(row["til"][2])


# ---------------------------------------------------------------------------
# slow: the real v3clean tensors (skipped when absent; never the sole coverage)
# ---------------------------------------------------------------------------

_LENS_FILE = {"35": "psf_lens35_us3006249_fu0.4.npz", "50": "psf_lens50_doublegauss_fu0.4.npz"}


@pytest.mark.slow
@pytest.mark.parametrize("edge", [2048, 2856])
@pytest.mark.parametrize("lens", ["35", "50"])
def test_real_v3clean_rows_within_tiled_ceilings(lens, edge):
    p = V3CLEAN / _LENS_FILE[lens]
    if not p.exists():
        pytest.skip(f"v3clean tensor for lens {lens} not present (workflow-provided, gitignored)")
    t = dict(cv.load_tensor(p))
    n = 256
    t["corpus_ref_long_edge"] = np.int64(int(round(n / (edge / 5712.0))))
    back_dd = 1.0 / FOCUS - 1.0 / np.asarray(t["object_distances_m"][1:], dtype=np.float64)
    front = np.asarray(t["front"]["signed_diopters"], dtype=np.float64)
    img, depth = _hard_scene(n, back_dd=back_dd, front=front)
    ref = _render("reference", t, img, depth)
    til = _render("tiled", t, img, depth)
    _check(ref, til, f"lens {lens} @ {edge}")
    assert til[1].tobytes() != ref[1].tobytes()
    assert any(ln.startswith("  front-pass:") for ln in til[2])
