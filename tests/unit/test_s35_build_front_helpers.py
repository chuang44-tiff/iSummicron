"""s35 A2 (locked-spec-s35.md §3): unit tests for the pure front-build helpers
in ``scripts/build_psf/_gates.py``.

The helpers are numpy-only and import WITHOUT optiland (the A2 contract): they
are imported here by inserting ``scripts/build_psf`` on sys.path, and an AST
check pins the module's import set to numpy (+__future__/math).

Covered helpers (required names): front_rng_key, front_cache_name,
front_box_size, gs_rows (plus the separate binding-rule helper
gs_binding_rows), gp_parity_ok, gz_distance_ok, gx_distinct_ok (plus rel_l2
and the E10 report-only rim_ratio).

New file only (Skeptic 27 naming); protected tests are not edited.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = ROOT / "scripts" / "build_psf"
if str(BUILD_DIR) not in sys.path:
    sys.path.insert(0, str(BUILD_DIR))

import _gates as g  # noqa: E402


# --------------------------------------------------------------------------- purity
def test_gates_imports_without_optiland():
    """The builder helpers must import in the isummicron env (no optiland).

    The module-level ``import _gates`` above already proves it loads here;
    this proves the import set is numpy-only (so it never drags optiland or
    the render package into a build-gate process).
    """
    import ast
    tree = ast.parse((BUILD_DIR / "_gates.py").read_text())
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods.update(a.name.split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            mods.add(n.module.split(".")[0])
    assert mods <= {"__future__", "numpy", "math"}, mods
    assert "optiland" not in mods and "summicron" not in mods


# --------------------------------------------------------------------------- front_rng_key
def test_front_rng_key_exact_shape():
    assert g.front_rng_key(24, 3, 0.4073) == [24, 3, 1, 407300]
    assert g.front_rng_key(24, 0, 1.3786) == [24, 0, 1, 1378600]
    key = g.front_rng_key(7, 11, 0.1)
    assert key == [7, 11, 1, 100000] and len(key) == 4


def test_front_rng_key_from_value_not_position():
    # E9: the key comes from the delta_d value, not from the list position k
    # (the same (seed, r, delta_d) always yields the same key, and k is not
    # part of the key at all; the field bin r IS part of the key, per spec)
    a = g.front_rng_key(24, 5, 0.5)                      # this node at position k=0
    b = g.front_rng_key(24, 5, 0.7)                      # another delta -> another key
    assert a != b
    assert g.front_rng_key(24, 5, 0.5) == a              # same value, any list position k
    assert g.front_rng_key(24, 2, 0.5) != a              # ... but a different field bin differs
    assert a[2] == 1 and a[3] == 500000                  # front marker and value-derived entropy


def test_front_rng_key_disjoint_from_back_keys():
    # a back key is [seed, r, d] (three entries): no front key can equal one
    back_keys = [[24, r, d] for r in range(12) for d in range(11)]
    front_keys = [g.front_rng_key(24, r, k * 0.1379) for r in range(12) for k in range(1, 11)]
    assert not ({tuple(k) for k in back_keys} & {tuple(k) for k in front_keys})


def test_front_rng_key_rounding():
    assert g.front_rng_key(1, 0, 0.0000004)[3] == 0      # rounds to zero
    assert g.front_rng_key(1, 0, 1.3786)[3] == 1378600
    assert isinstance(g.front_rng_key(1, 0, 0.4073)[3], int)


# --------------------------------------------------------------------------- front_cache_name
def test_front_cache_name_shape():
    assert g.front_cache_name(0, 0) == "r00_f00"
    assert g.front_cache_name(11, 9) == "r11_f09"
    assert g.front_cache_name(3, 12) == "r03_f12"


def test_front_cache_name_disjoint_from_back_names():
    back = {f"r{r:02d}_d{d:02d}" for r in range(20) for d in range(20)}
    front = {g.front_cache_name(r, k) for r in range(20) for k in range(20)}
    assert not (back & front)


# --------------------------------------------------------------------------- front_box_size
@pytest.mark.parametrize("h995,expected", [
    (0.0, 183),          # the v1 floor
    (50.0, 183),         # 2*(50+3)+1 = 107 < 183
    (88.0, 183),         # 2*(88+3)+1 = 183, exactly the floor
    (99.0, 205),         # integral h99.5 edge: ceil(99.0) == 99 -> 2*(99+3)+1
    (99.7, 207),         # the lens-35 mirrored front case (research A §3)
    (100.0, 207),        # ceil(100.0) == 100 -> 207
    (120.25, 249),       # 2*(121+3)+1
])
def test_front_box_size_values(h995, expected):
    box = g.front_box_size(h995)
    assert box == expected
    assert box % 2 == 1 and box >= 183


def test_front_box_size_odd_and_monotone():
    prev = 0
    for h in np.linspace(0.0, 130.0, 261):
        box = g.front_box_size(float(h))
        assert box % 2 == 1 and box >= g.FRONT_MIN_BOX
        assert box >= prev
        prev = box


def test_front_box_size_rejects_bad_input():
    with pytest.raises(ValueError):
        g.front_box_size(float("nan"))
    with pytest.raises(ValueError):
        g.front_box_size(-1.0)


# --------------------------------------------------------------------------- gs_rows / binding
@pytest.mark.parametrize("F,rows", [
    (1, [1]),
    (2, [1, 2]),          # the A2 smoke: f1 and f2 both exist
    (3, [1, 3]),          # deduplicated: F==3 replaces 3
    (4, [1, 3, 4]),
    (5, [1, 3, 5]),       # deduplicated: F==5 replaces 5
    (6, [1, 3, 5, 6]),
    (10, [1, 3, 5, 10]),
    (12, [1, 3, 5, 12]),
])
def test_gs_rows(F, rows):
    out = g.gs_rows(F)
    assert out == rows
    assert out == sorted(set(out))            # ascending, deduplicated
    assert all(1 <= k <= F for k in out)      # only rows that exist


def test_gs_rows_invalid():
    with pytest.raises(ValueError):
        g.gs_rows(0)


@pytest.mark.parametrize("F,binding", [
    (1, [1]),             # F < 3: every row binds
    (2, [1, 2]),          # the A2 smoke: f1 and f2 both bind
    (3, [3]),             # F >= 3: every row except f1
    (4, [3, 4]),
    (10, [3, 5, 10]),     # f1 report-only, as v1 leaves d1 report-only
])
def test_gs_binding_rows(F, binding):
    assert g.gs_binding_rows(F) == binding


# --------------------------------------------------------------------------- gp_parity_ok
@pytest.mark.parametrize("parity,front,expected", [
    (-148.0, True, True),     # research A §4.1: 35 on axis front
    (150.0, False, True),     # 35 on axis back
    (-297.0, True, True),     # 50 on axis front
    (298.0, False, True),     # 50 on axis back
    (148.0, True, False),     # wrong-sign front node never passes
    (-150.0, False, False),   # wrong-sign back node never passes
    (0.0, True, False),
    (0.0, False, False),
    (float("nan"), True, False),
    (float("inf"), False, False),
])
def test_gp_parity_ok(parity, front, expected):
    assert g.gp_parity_ok(parity, front) is expected


# --------------------------------------------------------------------------- gz_distance_ok
def test_gz_distance_ok_exact():
    focus, dd = 0.7, 0.4073
    od = 1.0 / (1.0 / focus + dd)
    assert g.gz_distance_ok(od, focus, dd) is True
    assert g.gz_distance_ok(od + 5e-10, focus, dd) is True    # within 1e-9 m
    assert g.gz_distance_ok(od + 1e-8, focus, dd) is False    # outside 1e-9 m


def test_gz_distance_ok_rejects_wrong_side():
    focus, dd = 0.7, 1.3786
    assert g.gz_distance_ok(20.0, focus, dd) is False          # mirror distance (back side)
    assert g.gz_distance_ok(focus, focus, dd) is False         # od == focus is not "front"
    assert g.gz_distance_ok(1.0 / (1.0 / focus - dd), focus, dd) is False


def test_gz_distance_ok_rejects_invalid():
    assert g.gz_distance_ok(-0.5, 0.7, 0.4) is False
    assert g.gz_distance_ok(0.5, 0.7, -0.4) is False
    assert g.gz_distance_ok(0.5, 0.0, 0.4) is False
    assert g.gz_distance_ok(float("nan"), 0.7, 0.4) is False
    assert g.gz_distance_ok(float("inf"), 0.7, 0.4) is False


# --------------------------------------------------------------------------- gx_distinct_ok / rel_l2
@pytest.mark.parametrize("rel,gn,m,expected", [
    (0.5, 0.003, 3.0, True),        # real front node vs back nodes
    (0.0089, 0.003, 3.0, False),    # below m x split-half
    (0.0091, 0.003, 3.0, True),     # above m x split-half
    (0.25, 0.125, 2.0, False),      # strictly greater: exact equality fails
    (0.25 + 1e-9, 0.125, 2.0, True),
    (0.0, 0.0, 3.0, False),         # a zero distance never passes
])
def test_gx_distinct_ok(rel, gn, m, expected):
    assert g.gx_distinct_ok(rel, gn, m) is expected


def test_rel_l2_basic():
    a = np.zeros((9, 9))
    a[4, 4] = 1.0
    assert g.rel_l2(a, a) == 0.0
    b = np.zeros((9, 9))
    b[0, 0] = 1.0
    assert g.rel_l2(a, b) == pytest.approx(float(np.sqrt(2.0)))  # orthogonal unit arrays
    flat = np.ones((4, 4)) * 0.0625                              # L1=1 flat
    assert g.rel_l2(flat, flat * 2) == pytest.approx(1.0)
    assert g.rel_l2(np.zeros((3, 3)), np.zeros((3, 3))) == 0.0
    assert g.rel_l2(np.zeros((3, 3)), np.ones((3, 3))) == float("inf")
    assert g.rel_l2(a, a + 1e-12 * np.ones((9, 9))) < 1e-3


def test_constants():
    assert g.FRONT_MIN_BOX == 183
    assert g.FRONT_GZ_TOL_M == 1e-9
    assert g.G_X_M_DEFAULT == 3.0


# --------------------------------------------------------------------------- rim_ratio (E10 report)
def test_rim_ratio_centre_bright():
    n = 101
    k = np.zeros((n, n))
    k[n // 2, n // 2] = 1.0        # a delta: all mass in the core
    assert g.rim_ratio(k) == 0.0


def test_rim_ratio_ring_only_is_inf():
    n = 101
    k = np.zeros((n, n))
    c = n // 2
    yy, xx = np.indices((n, n))
    rr = np.hypot(yy - c, xx - c) / c
    m = (rr >= 0.8) & (rr <= 0.97)
    k[m] = 1.0
    assert g.rim_ratio(k) == float("inf")                # empty core, ring has mass


def test_rim_ratio_uniform_annulus_weight():
    n = 801                                               # large grid: pixel-count
    c = n // 2                                            # error << 1 % of the areas
    yy, xx = np.indices((n, n))
    rr = np.hypot(yy - c, xx - c) / c
    k = np.where(rr <= 1.0, 1.0, 0.0)                     # uniform disc
    # ring area over core area: (0.97^2 - 0.8^2) / 0.5^2 = 1.2036
    assert g.rim_ratio(k) == pytest.approx((0.97 ** 2 - 0.8 ** 2) / 0.5 ** 2, rel=0.05)


def test_rim_ratio_empty_is_nan():
    assert np.isnan(g.rim_ratio(np.zeros((51, 51))))


def test_rim_ratio_rejects_bad_shape():
    with pytest.raises(ValueError):
        g.rim_ratio(np.ones((50, 50)))                    # even box
    with pytest.raises(ValueError):
        g.rim_ratio(np.ones(25))                          # not 2-D
