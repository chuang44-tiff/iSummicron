"""s35 Tier C package C1 (fast): the shared front plan, the pluggable
executor, the shared tail (locked-spec-s35-engines.md §2.1, §3 "C1" test
list). Small frames, hand-built schema-2.0 tensor and scenes exactly as
``tests/unit/test_s35_front_composite.py`` builds them (helpers imported
from it, the B4 file's pattern — never edited). The fixture modules named
by the C1 design note are used directly: the byte-identity test additionally
drives the front-kernel bank from the shipped-shape blob factory of
``tests/fixtures/synthetic_tensor_v2.make_front_kernels`` (shrunk to the
fast 31-px box on the four hand nodes), and the row-list test cross-checks
the ``w_f`` input against the ruled node grid of
``tests/fixtures/signed_depth.front_distances_with_focus`` rebuilt with the
product's own ``front_slab_weights``.

The C1 test list:
(1) a fake executor that returns the reference executor's arrays
    reproduces ``front_composite``'s output byte-for-byte;
(2) the read-region sentinel proof (fact 3): a fake executor that returns
    the reference arrays with every pixel OUTSIDE the read region replaced
    by a sentinel gives a byte-identical ``out``, byte-identical
    ``C_F``/``A_F``/``den`` on S, and identical stats and stdout through a
    full render. Colour and coverage arrays (read region S): sentinels 0,
    1e30, NaN. V2c arrays (read region ``m & (w_f[j] > 0)``, annihilated by
    the multiply with ``wj = 0``, so NaN would poison them by IEEE rules on
    CORRECT code): finite sentinels only, 0 and 1e30. If an allowed
    sentinel changes anything, the read regions of fact 3 are wrong: the
    test FAILS loudly (the §2.6 gates raise, or the bytes differ) — that is
    a STOP for the user, never patched here;
(3) the row list equals the full-frame omega-skip rows (fact 2 — row
    activity is decided on omega, never on ``m * w_f[j]``);
(4) the shared items (omega, w_f, a_f, u, S, S_b, the front bright split,
    kf_all, and the fact-3 read regions "region_cc" / per-row
    "region_v2c") are built only by the shared plan: a spy counts exactly
    one plan build per render and the executor receives the items by
    identity;
(5) ``_V2C_ENABLED = False`` still reproduces the B3 V2 form (the Tier B
    composite form, checked against the independent float64 truth
    ``tests/fixtures/front_truth.composite(..., v2c=False)``).
"""
from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest
from scipy.ndimage import binary_dilation

from summicron.render import convolve
from summicron.render import _front as front_mod
from tests.fixtures import front_truth as ft
from tests.fixtures import front_expect as fx
from tests.fixtures import signed_depth
from tests.fixtures import synthetic_tensor_v2 as stv2

from tests.unit.test_s35_front_composite import (
    N, PB, RTOL_E, BOX_F, FRONT_DP,
    front_partition_and_alpha, kf_with_delta,
    render_it, block_scene, support_of,
)


@pytest.fixture(autouse=True)
def _live_modules():
    """Same rebind as the B3/B4 files: other tests re-import the render
    modules, so point this file's globals at the live ones every test."""
    import importlib
    g = globals()
    g["convolve"] = importlib.import_module("summicron.render.convolve")
    g["front_mod"] = importlib.import_module("summicron.render._front")
    yield


F1 = len(FRONT_DP) + 1                     # rows 0..F (row 0 = focus delta)
_STRUCT3 = np.ones((3, 3), dtype=bool)


def _case(dp=0.3, light=5, seed=19, front_kernels=None):
    """A small direct-call case for front_composite: hand-built v2 tensor
    (B3 helper; optionally with the ``tests/fixtures/synthetic_tensor_v2``
    front-blob factory swapped in), the ruled w_f / a_f (B3 helper), S / S_b
    as the call site builds them, back_out = img_lin (the B3 truth base for
    a focus-flat back). Returns ``depth`` too (the block_scene depth grid)
    for the partition cross-checks."""
    tensor, u8, depth, mask = block_scene(dp, light=light, seed=seed)
    if front_kernels is not None:
        tensor["front"]["kernels"] = np.asarray(front_kernels, dtype=np.float32)
    w_f, a_f = front_partition_and_alpha(depth, mask, tensor)
    img_lin = fx.srgb_to_linear(u8.astype(np.float32) / 255.0)
    back_out = img_lin.copy()
    radial, wedge, _ = fx.radial_and_wedge(N, N)
    rc = fx.r_centers(tensor["radial_edges"])
    S = support_of(mask)
    S_b = binary_dilation(mask, structure=_STRUCT3, iterations=PB + 1) & ~mask
    kwargs = dict(
        front_mask=mask, img_lin=img_lin, back_out=back_out,
        a_f=a_f, w_f=w_f, front_block=tensor["front"],
        B_m=None, S_b=S_b, S=S,
        radial_frac_map=radial, r_centers=rc, wedge_idx=wedge,
        pix_scale=1.0, H=N, W=N,
        bright_thresh=1e9, bright_pass_region_size=31,
        bright_pass_floor=0.10, bright_pass_norm_pct=99.0,
        bright_stamp_gain=None,
    )
    return tensor, mask, img_lin, w_f, a_f, S, S_b, depth, kwargs


_ARRAY_KEYS = ("out", "C_F", "A_F", "den", "B_prime", "cov_i", "B_i", "bc")


# ---------------------------------------------------------------------------
# (1) a fake executor returning the reference arrays reproduces the output
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bank", ("hand", "synthetic_v2"))
@pytest.mark.slow
def test_fake_executor_reproduces_reference_output_byte_for_byte(bank):
    kf = None
    if bank == "synthetic_v2":
        # the shipped-shape front-blob factory of
        # tests/fixtures/synthetic_tensor_v2, shrunk to the fast 31-px box
        # on the four hand-built nodes (equal box, so the E10 outside-mass
        # rule of that factory does not apply); a second, distinct kernel
        # bank for the same byte-identity proof
        kf = stv2.make_front_kernels(front_diopters=FRONT_DP, H=BOX_F,
                                     back_box=BOX_F)
    *_, kwargs = _case(front_kernels=kf)
    base = front_mod.front_composite(cancel=None, **kwargs)

    seen = {}

    def fake(plan, j, row, *, cancel=None):
        seen.setdefault("rows", list(plan["rows"]))
        seen.setdefault("calls", []).append(j)
        return front_mod.reference_executor(plan, j, row, cancel=cancel)

    got = front_mod.front_composite(cancel=None, executor=fake, **kwargs)
    # The fake ran on exactly the plan's active rows.
    assert seen["calls"] == seen["rows"] and seen["rows"]
    assert set(got) == set(base)
    for key in _ARRAY_KEYS:
        assert got[key].shape == base[key].shape, key
        assert got[key].dtype == base[key].dtype, key
        assert got[key].tobytes() == base[key].tobytes(), key
    assert got["active_front_slabs"] == base["active_front_slabs"]
    assert got["front_scaled"] == base["front_scaled"]


# ---------------------------------------------------------------------------
# (2) read-region sentinel proof (fact 3) through the full render
# ---------------------------------------------------------------------------

def _sentinel_executor(store, group, value):
    """Wrap the reference executor: every pixel OUTSIDE the read region of
    fact 3 is replaced by a sentinel before the shared tail sees it."""
    real = front_mod.reference_executor

    def ex(plan, j, row, *, cancel=None):
        arrs = real(plan, j, row, cancel=cancel)
        val = np.float32(value)
        if group == "cc":                       # colour + coverage: S
            # The read region comes from the SHARED plan (§2.1), never
            # re-derived here.
            S = plan["region_cc"]
            arrs["col"] = np.where(S[:, :, None], arrs["col"], val)
            arrs["col_bright"] = np.where(S[:, :, None], arrs["col_bright"],
                                          val)
            arrs["cov"] = np.where(S, arrs["cov"], val)
            store["replaced"] = store.get("replaced", 0) + int((~S).sum())
            store["keys"] = {"col", "col_bright", "cov"}
        else:                                   # V2c: m & (w_f[j] > 0)
            # The read region comes from the SHARED per-row plan builder
            # (§2.1), never re-derived here — if it were wrong, the
            # sentinels would land inside the read region and the
            # byte-identity asserts below would fail loudly (a STOP).
            reg = row["region_v2c"]
            arrs["inp_col"] = np.where(reg[:, :, None], arrs["inp_col"], val)
            arrs["inp_cov"] = np.where(reg, arrs["inp_cov"], val)
            store["replaced"] = store.get("replaced", 0) + int((~reg).sum())
            store["keys"] = {"inp_col", "inp_cov"}
        store["rows"] = store.get("rows", []) + [j]
        return arrs

    return ex


def _render_capture(tensor, u8, depth, mask):
    st = {}
    lines = []
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = render_it(tensor, u8, depth, mask, stats=st,
                           on_progress=lines.append)
    return lin, st, lines


@pytest.mark.parametrize("group,value", [
    ("cc", 0.0),
    ("cc", 1e30),
    ("cc", float("nan")),
    ("v2c", 0.0),
    ("v2c", 1e30),
])
@pytest.mark.slow
def test_read_region_sentinels_are_invisible(monkeypatch, group, value):
    """Fact 3's read regions, proved: colour/coverage are read only on S,
    V2c only on ``m & (w_f[j] > 0)``. An allowed sentinel that changes any
    byte, stat or stdout line means the read regions are WRONG — a STOP,
    reported with numbers, never patched here."""
    tensor, u8, depth, mask = block_scene(0.3, light=5, seed=19)
    S = support_of(mask)
    # Capture the front_composite result dict of BOTH runs (B3 spy pattern)
    # so the composite arrays themselves — not just the rendered pixels —
    # are compared: byte-identical out, and C_F / A_F / den on S (the spec
    # read-region contract; den/C_F outside S are legitimately sentinel-
    # affected and are not asserted).
    caps = []
    real_fc = front_mod.front_composite

    def fc_spy(**kw):
        res = real_fc(**kw)
        caps.append({k: np.array(res[k], copy=True)
                     for k in ("out", "C_F", "A_F", "den")})
        return res

    monkeypatch.setattr(front_mod, "front_composite", fc_spy)
    lin0, st0, lines0 = _render_capture(tensor, u8, depth, mask)
    assert any(ln.startswith("  front-composite:") for ln in lines0)
    store = {}
    monkeypatch.setattr(front_mod, "reference_executor",
                        _sentinel_executor(store, group, value))
    lin1, st1, lines1 = _render_capture(tensor, u8, depth, mask)
    assert store.get("rows"), "the executor never ran"
    assert store["replaced"] > 0, "the sentinel replaced nothing"
    # The required keys went through the sentinel path:
    want = {"col", "col_bright", "cov"} if group == "cc" else \
        {"inp_col", "inp_cov"}
    assert want <= store.get("keys", set()), store.get("keys")
    assert len(caps) == 2, caps
    res0, res1 = caps
    assert res1["out"].tobytes() == res0["out"].tobytes()
    assert res1["C_F"][S].tobytes() == res0["C_F"][S].tobytes()
    assert res1["A_F"][S].tobytes() == res0["A_F"][S].tobytes()
    assert res1["den"][S].tobytes() == res0["den"][S].tobytes()
    assert lin1.tobytes() == lin0.tobytes()
    # stats identical (the Q-a array references alpha/dmap/img_lin are
    # excluded; every scalar stat — the front_coverage/den/out/energy keys
    # included — must be identical):
    sc0 = {k: v for k, v in st0.items() if not isinstance(v, np.ndarray)}
    sc1 = {k: v for k, v in st1.items() if not isinstance(v, np.ndarray)}
    assert sc1 == sc0, (group, value)
    assert lines1 == lines0


# ---------------------------------------------------------------------------
# (3) the row list equals the full-frame omega-skip rows (fact 2)
# ---------------------------------------------------------------------------

def test_row_list_equals_the_full_frame_omega_skip_rows():
    tensor, mask, img_lin, w_f, a_f, S, S_b, depth, kwargs = _case(
        dp=0.3, light=5, seed=19)
    # the w_f the plan receives IS the Q3-clamped front partition on the
    # ruled node grid (tests/fixtures/signed_depth: [z_focus, z_f1..z_fF]):
    # rebuilt independently with the product's front_slab_weights on the
    # focus-clamped depth, it must reproduce the fixture's w_f.
    od_f_wf = signed_depth.front_distances_with_focus(dps=FRONT_DP)
    assert od_f_wf.shape == (len(FRONT_DP) + 1,)
    w_chk, beyond_chk = front_mod.front_slab_weights(
        np.minimum(depth, np.float32(od_f_wf[0])), mask, od_f_wf)
    assert not beyond_chk.any()
    assert np.allclose(w_chk, w_f, rtol=1e-6, atol=1e-9)
    seen = {}

    def cap(plan, j, row, *, cancel=None):
        seen.setdefault("rows", list(plan["rows"]))
        seen.setdefault("calls", []).append(j)
        seen["plan"] = plan
        return front_mod.reference_executor(plan, j, row, cancel=cancel)

    res = front_mod.front_composite(cancel=None, executor=cap, **kwargs)
    p = seen["plan"]
    # The plan's omega is the ruled §2.2 source-side snap weight (independent
    # float64 rebuild) — then the rows must equal its full-frame skip rows.
    om64 = ft.source_omegas(mask, a_f.astype(np.float64),
                            w_f.astype(np.float64))
    assert p["omega"].shape == om64.shape
    assert np.allclose(p["omega"], om64, rtol=1e-6, atol=1e-9)
    thresh = convolve._EMPTY_SKIP_THRESH
    expected = [j for j in range(F1) if float(om64[j].max()) >= thresh]
    assert seen["rows"] == expected
    assert seen["calls"] == expected
    assert len(expected) < F1, "the fixture must exercise the skip"
    assert res["active_front_slabs"] == sum(1 for j in expected if j >= 1)


# ---------------------------------------------------------------------------
# (4) shared items built once per render, received by identity
# ---------------------------------------------------------------------------

def test_shared_items_built_once_and_received_by_identity(monkeypatch):
    tensor, u8, depth, mask = block_scene(0.6, light=21, seed=29)
    builds = {"plan": 0, "omega": 0, "split": [], "row": []}

    real_plan = front_mod._front_plan

    def plan_spy(**kw):
        p = real_plan(**kw)
        builds["plan"] += 1
        builds["plan_obj"] = p
        return p

    monkeypatch.setattr(front_mod, "_front_plan", plan_spy)

    real_fsw = front_mod.front_source_weights

    def fsw_spy(*a, **k):
        builds["omega"] += 1
        builds["omega_obj"] = real_fsw(*a, **k)
        return builds["omega_obj"]

    monkeypatch.setattr(front_mod, "front_source_weights", fsw_spy)

    real_bw = convolve._compute_region_aware_bright_weight

    def bw_spy(lum, *a, **k):
        builds["split"].append(tuple(np.asarray(lum).shape[:2]))
        return real_bw(lum, *a, **k)

    monkeypatch.setattr(convolve, "_compute_region_aware_bright_weight",
                        bw_spy)

    real_row = front_mod._front_row_buffers

    def row_spy(plan, j):
        r = real_row(plan, j)
        builds["row"].append((j, id(r)))
        return r

    monkeypatch.setattr(front_mod, "_front_row_buffers", row_spy)

    real_exec = front_mod.reference_executor
    received = []

    def exec_spy(plan, j, row, *, cancel=None):
        received.append((j, plan, row))
        return real_exec(plan, j, row, cancel=cancel)

    monkeypatch.setattr(front_mod, "reference_executor", exec_spy)

    with contextlib.redirect_stdout(io.StringIO()):
        render_it(tensor, u8, depth, mask)

    # Exactly ONE plan build per render; the shared items built once.
    assert builds["plan"] == 1
    # Native memory (RULINGS 2026-12-02): the plan decides row activity row by
    # row (front_source_weight_row) and never builds the omega stack itself;
    # the stack is built lazily on the FIRST read of plan["omega"] below
    # (cached: one object for every reader).
    assert builds["omega"] == 0
    p0 = builds["plan_obj"]
    # the front bright split (OB-13) ran exactly once on the FRONT-padded
    # luminance (the back pass runs its own, PB-padded, split):
    front_lum_shape = (N + 2 * (BOX_F // 2), N + 2 * (BOX_F // 2))
    assert builds["split"].count(front_lum_shape) == 1
    # the executor ran on exactly the plan rows and received the SAME plan
    # object — every shared item by identity (the plan is never rebuilt per
    # row) — and the row dicts produced by the shared per-row builder:
    assert [j for (j, _p, _r) in received] == list(p0["rows"])
    assert received, "the executor never ran"
    assert all(p is p0 for (_j, p, _r) in received)
    assert [rid for (_j, rid) in builds["row"]] == [id(r) for
                                                    (_j, _p, r) in received]
    items = ("omega", "rows", "kf_all", "img_padded", "img_diffuse",
             "img_bright", "basis_crops", "S", "S_b", "back_out", "m_f",
             "w_f32", "b", "u", "a_f", "m", "region_cc")
    for key in items:
        vals = [p[key] for (_j, p, _r) in received]
        assert all(v is vals[0] for v in vals), key
    assert p0["omega"] is builds["omega_obj"]
    assert builds["omega"] == 1     # built once, by the first reader
    # The read regions of fact 3 are DELIVERED by the shared plan, not
    # re-derived by executors (§2.1): the colour/coverage region is the
    # plan's "region_cc"; the V2c region arrives on every row dict.
    assert p0["region_cc"] is p0["S"]
    assert all("region_v2c" in r for (_j, _p, r) in received), \
        "the shared per-row builder must deliver the V2c read region"

    # Direct-call identity: the caller's arrays are held by identity.
    (t2, mask2, img_lin2, w_f2, a_f2, S2, S_b2, _depth2, kw2) = _case(
        dp=0.3, light=5, seed=23)
    seen = {}

    def cap(plan, j, row, *, cancel=None):
        seen["plan"] = plan
        return front_mod.reference_executor(plan, j, row, cancel=cancel)

    front_mod.front_composite(cancel=None, executor=cap, **kw2)
    p = seen["plan"]
    assert p["S"] is S2
    assert p["S_b"] is S_b2
    assert p["w_f32"] is w_f2          # np.asarray no-op on the float32 input
    assert p["img_padded"].shape == (N + 2 * (BOX_F // 2),
                                     N + 2 * (BOX_F // 2), 3)
    # kf_all: row 0 = the shared focus delta at Hf, rows 1..F = the traced
    # front kernels in file order (never a mirrored/flipped back kernel).
    # (np.array_equal does NOT broadcast — compare equal shapes.)
    delta0 = convolve._make_delta(BOX_F)
    assert np.array_equal(
        p["kf_all"][:, 0],
        np.broadcast_to(delta0, p["kf_all"][:, 0].shape))
    assert np.array_equal(
        p["kf_all"][:, 1:],
        np.asarray(t2["front"]["kernels"], dtype=np.float32))
    # the OB-15 continuous behind mask, exactly as ruled:
    a32 = np.clip(np.asarray(a_f2, dtype=np.float32), 0.0, 1.0)
    u_exp = np.where(np.asarray(mask2, dtype=bool), a32,
                     np.float32(1.0)).astype(np.float32)
    assert np.array_equal(p["u"], u_exp)


# ---------------------------------------------------------------------------
# (5) _V2C_ENABLED = False still reproduces the B3 V2 form
# ---------------------------------------------------------------------------

def test_v2c_disabled_still_reproduces_the_b3_v2_form(monkeypatch):
    tensor, mask, img_lin, w_f, a_f, S, S_b, _depth, kwargs = _case(
        dp=0.6, light=21, seed=29)
    # The B3-era independent truth (Tier B established this form at B3):
    # the float64 V2 composite — no inpaint, no ramp.
    om64 = ft.source_omegas(mask, a_f.astype(np.float64),
                            w_f.astype(np.float64))
    radial, wedge, _ = fx.radial_and_wedge(N, N)
    rc = fx.r_centers(tensor["radial_edges"])
    C_F64, A_F64 = ft.scatter_layers(
        img_lin, om64, kf_with_delta(tensor), box=BOX_F, pix_scale=1.0,
        radial_frac_map=radial, r_centers=rc, wedge_idx=wedge)
    truth_v2 = ft.composite(img_lin.astype(np.float64), C_F64, A_F64, mask,
                            S, v2c=False)

    monkeypatch.setattr(front_mod, "_V2C_ENABLED", False)
    assert front_mod._V2C_ENABLED is False
    res = front_mod.front_composite(cancel=None, **kwargs)

    b = np.where(np.asarray(mask, dtype=bool), np.float32(0.0),
                 np.float32(1.0)).astype(np.float32)
    # The mutant's V2c accumulators are exactly zero / b:
    assert res["cov_i"].tobytes() == np.zeros((N, N), np.float32).tobytes()
    assert res["B_i"].tobytes() == np.zeros((N, N, 3), np.float32).tobytes()
    assert res["bc"].tobytes() == b.tobytes()
    # The tail is literally the B3 V2 arithmetic (float32, byte-exact):
    A_F = res["A_F"]
    C_F = res["C_F"]
    t = np.maximum(1.0 - A_F, np.float32(0.0))
    tb = (t * b).astype(np.float32)
    den = A_F + tb
    num = C_F + tb[:, :, None] * kwargs["back_out"]
    out = (num / np.maximum(
        den, np.float32(front_mod._FRONT_EPS))[:, :, None]).astype(np.float32)
    out = np.where(S[:, :, None], out, kwargs["back_out"])
    assert res["den"].tobytes() == den.tobytes()
    assert res["out"].tobytes() == out.tobytes()
    # And the V2 layers/form match the independent Tier B truth (rtol 1e-6,
    # the B3 disc-identity binding).
    e = float(ft.e_metric(res["out"], truth_v2)[S].max())
    assert e <= RTOL_E, e

    # Liveness: with V2c enabled the same call keeps the V2 layers identical
    # but the V2c accumulators genuinely contribute (the V2 form is NOT what
    # the enabled composite returns).
    monkeypatch.setattr(front_mod, "_V2C_ENABLED", True)
    res_on = front_mod.front_composite(cancel=None, **kwargs)
    assert res_on["C_F"].tobytes() == res["C_F"].tobytes()
    assert res_on["A_F"].tobytes() == res["A_F"].tobytes()
    assert np.any(res_on["cov_i"][mask] > 0.0)
    assert res_on["out"].tobytes() != res["out"].tobytes()
