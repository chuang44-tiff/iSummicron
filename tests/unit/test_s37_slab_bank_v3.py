"""s37 A5: ``slab_bank`` on the v3 back grid (tests only).

* Every bank kernel equals the reference path (``_build_basis_kernel`` ->
  ``ndimage_rotate`` -> clip -> L1 -> ``_bright_stamp``) for every
  (ri, node, wedge); compared by sha256, same functions, same process.
* ``is_delta`` flags equal the reference rule (``max > 0.5 * sum``).
* The v2 (shipped) bank is byte-identical to the 3bf0b0b bank (the pinned
  digests were computed on the 3bf0b0b tree and on this tree and agree).
* At 2048 px no v3 traced back node is ``is_delta`` (measured, asserted).

The v3 real files are read from ``runs/s37/tensors/v3clean`` (gitignored) and
those tests skip when it is absent.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

import summicron.render.convolve as cv
from summicron.render import _tile_schedule as ts

REPO = Path(__file__).resolve().parents[2]
V3_DIR = REPO / "runs" / "s37" / "tensors" / "v3clean"
V3_FILES = {
    "35": V3_DIR / "psf_lens35_us3006249_fu0.4.npz",
    "50": V3_DIR / "psf_lens50_doublegauss_fu0.4.npz",
}
V2_DIR = REPO / "runs" / "s37" / "tensors" / "v2"   # the frozen 0.5.3 tensors (s37 REPIN: the shipped file is v3)
V2_FILES = {
    "35": V2_DIR / "psf_lens35_us3006249_fu0.4.npz",
    "50": V2_DIR / "psf_lens50_doublegauss_fu0.4.npz",
}
GAIN = 2.0
LONG_EDGE_REF = 5712

# Pinned on the 3bf0b0b tree AND on this tree (equal): sha256 over, in slab and
# unit order, repr((d, ri, a, bank)) + kernel bytes + stamped bytes, shipped v2
# tensor, 2048 px (pix_scale 2048/5712, K = 67), bright gain 2.0, all units on.
V2_BANK_SHA_2048 = {
    "35": "1ac53e23817b8e5dd655335f9f43cae5fe538d9fde3dd27639f50a6328669296",
    "50": "79c50be74bdeb3c4ad41170fd2d59dfc32ce3567101d29fe060191d3eb4a6444",
}


def _geom(kernels, long_edge):
    kH, kW = kernels.shape[2:]
    ps = long_edge / LONG_EDGE_REF
    sk = max(3, int(round(kH * ps)) | 1) if ps < 0.95 else kH
    return kH, kW, ps, sk


def _bank(d, kernels, ratios, long_edge):
    nr = kernels.shape[0]
    kH, kW, ps, sk = _geom(kernels, long_edge)
    return ts.slab_bank(
        d, nr=nr, kernels=kernels, defocus_ratios=ratios, kH=kH, kW=kW,
        pix_scale=ps, scaled_ksize=sk, bright_stamp_gain=GAIN,
        gmax_ri=np.ones(nr), gmax_ria=np.ones((nr, cv.N_ANG)),
        bank_flags=np.ones((nr, cv.N_ANG + 1), dtype=bool),
    )


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _reference_unit_shas(ri, d, kernels, ratios, long_edge):
    """The reference per-(ri, d) path, written out from ``_apply_kernel``."""
    kH, kW, ps, sk = _geom(kernels, long_edge)
    base = cv._build_basis_kernel(ri, d, True, ratios, kernels, kH, kW, ps, sk)
    is_delta = bool(base.max() > 0.5 * base.sum())
    if is_delta:
        return True, {None: (_sha(base), None)}
    out = {}
    for a in range(cv.N_ANG):
        theta_a = (a + 0.5) * (2 * np.pi / cv.N_ANG) - np.pi
        rot_deg = -(theta_a * 180.0 / np.pi + 90.0)
        rot = cv.ndimage_rotate(base, rot_deg, reshape=False, order=1)
        rot = np.maximum(rot, 0.0)
        rot /= rot.sum() + 1e-12
        out[a] = (_sha(rot), _sha(cv._bright_stamp(rot, GAIN)))
    return False, out


def _check_identity(kernels, ratios, long_edge):
    """Assert bank == reference for every (ri, node, wedge); return the set
    of (ri, d) that are is_delta."""
    nr, nd = kernels.shape[:2]
    deltas = set()
    for d in range(nd):
        units = {(u.ri, u.a): u for u in _bank(d, kernels, ratios, long_edge)}
        for ri in range(nr):
            is_delta, ref = _reference_unit_shas(ri, d, kernels, ratios, long_edge)
            if is_delta:
                deltas.add((ri, d))
            assert {a for (r, a) in units if r == ri} == set(ref), (ri, d)
            for a, (k_sha, kb_sha) in ref.items():
                u = units[(ri, a)]
                assert u.bank
                assert _sha(u.kernel) == k_sha, (ri, d, a)
                if kb_sha is None:
                    assert u.kernel_bright is None
                else:
                    assert _sha(u.kernel_bright) == kb_sha, (ri, d, a)
    return deltas


def _synthetic_v3(nr=3, nd=11, side=33, seed=37, near_delta_node=4):
    """v3-shaped tensor: node 0 the S2 delta, node ``near_delta_node`` a
    near-delta (is_delta by the reference rule), the rest random blobs."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:side, :side] - side // 2
    k = np.zeros((nr, nd, side, side), np.float32)
    for ri in range(nr):
        for d in range(1, nd):
            sig = 1.0 + 0.7 * d + 0.3 * ri
            g = np.exp(-(xx ** 2 + 1.7 * yy ** 2) / (2 * sig ** 2))
            g = g * (1 + 0.2 * rng.random(g.shape)) + 0.05 * np.abs(xx) * (xx > 0) * g
            k[ri, d] = g / g.sum()
        k[ri, 0, side // 2, side // 2] = 1.0
    peak = np.zeros((side, side), np.float32)
    peak[side // 2, side // 2] = 0.7
    peak += 0.3 / side ** 2
    k[:, near_delta_node] = peak / peak.sum()
    od = np.array([0.7, 0.7527, 0.8140, 0.8861, 0.9722, 1.0769, 1.2069,
                   1.5909, 2.3333, 4.375, 20.0])
    ratios = np.linspace(0.0, 1.0, nd)
    return k, od, ratios


# --------------------------------------------------------------------------
# synthetic v3 grid
# --------------------------------------------------------------------------

def test_synthetic_v3_bank_equals_reference():
    k, _od, ratios = _synthetic_v3()
    deltas = _check_identity(k, ratios, 2048)
    # the S2 focus delta on every bin (the cubic zoom spreads the near-delta
    # node 4, so it is not is_delta here; the native-pitch test covers it)
    assert deltas == {(ri, 0) for ri in range(3)}


def test_synthetic_v3_is_delta_flags_match_reference_rule():
    k, _od, ratios = _synthetic_v3()
    for d in range(k.shape[1]):
        units = _bank(d, k, ratios, 2048)
        for ri in range(k.shape[0]):
            ref_delta, _ = _reference_unit_shas(ri, d, k, ratios, 2048)
            ri_units = [u for u in units if u.ri == ri]
            flagged = [u for u in ri_units if u.a is None]
            assert bool(flagged) == ref_delta, (ri, d)
            if ref_delta:
                assert len(ri_units) == 1


def test_synthetic_v3_native_pitch_no_zoom_identity():
    # pix_scale >= 0.95 takes the no-zoom branch of _build_basis_kernel
    k, _od, ratios = _synthetic_v3(nr=2, nd=11, side=21)
    deltas = _check_identity(k, ratios, LONG_EDGE_REF)
    assert deltas == {(ri, d) for ri in range(2) for d in (0, 4)}


# --------------------------------------------------------------------------
# shipped v2 tensors: legacy bank byte-identical to 3bf0b0b
# --------------------------------------------------------------------------

def _v2(lens):
    if not V2_FILES[lens].exists():
        pytest.skip(f"frozen v2 tensor not present: {V2_FILES[lens].name}")
    return cv.load_tensor(V2_FILES[lens])


def _bank_digest(kernels, ratios, long_edge):
    h = hashlib.sha256()
    for d in range(kernels.shape[1]):
        for u in _bank(d, kernels, ratios, long_edge):
            h.update(repr((d, u.ri, u.a, u.bank)).encode())
            for arr in (u.kernel, u.kernel_bright):
                if arr is not None:
                    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


@pytest.mark.parametrize("lens", ["35", "50"])
def test_v2_legacy_bank_matches_3bf0b0b(lens):
    t = _v2(lens)
    assert _bank_digest(t["kernels"], t["defocus_ratios"], 2048) == V2_BANK_SHA_2048[lens]


@pytest.mark.parametrize("lens", ["35", "50"])
def test_v2_bank_equals_reference_and_only_d0_is_delta(lens):
    t = _v2(lens)
    nr = t["kernels"].shape[0]
    deltas = _check_identity(t["kernels"], t["defocus_ratios"], 2048)
    assert deltas == {(ri, 0) for ri in range(nr)}


@pytest.mark.parametrize("lens", ["35", "50"])
def test_shipped_v3_back_bank_kernels_sha256(lens):
    """R16.4, always on (no runs/ dependency, so a fresh clone or the public
    tree runs it): the shipped file's back block hashes to the pin in
    ``_artifacts.KERNELS_SHA256`` and to the sha stored in the file."""
    from summicron.render._artifacts import KERNELS_SHA256, default_tensor_path
    z = np.load(default_tensor_path(lens), allow_pickle=False)
    k = np.ascontiguousarray(z["kernels"], dtype=np.float32)
    got = hashlib.sha256(k.tobytes()).hexdigest()
    assert got == KERNELS_SHA256[lens]
    assert got == {"35": "845f39137280fab1a4f3bdf50cb4033d84c3ecdbb965540e27f752ab5ba4bd84",
                   "50": "3de1385cb1e6f02efb800082994b8afc93f7e573c8ee984a8e0401e502909046"}[lens]
    if "kernels_sha256" in z.files:
        assert str(z["kernels_sha256"]) == got


# --------------------------------------------------------------------------
# real v3 files (skip when the gitignored run dir is absent)
# --------------------------------------------------------------------------

def _v3(lens):
    p = V3_FILES[lens]
    if not p.exists():
        pytest.skip(f"v3 tensor not present: {p.name}")
    return cv.load_tensor(p)


@pytest.mark.parametrize("lens", ["35", "50"])
def test_real_v3_bank_equals_reference(lens):
    t = _v3(lens)
    k = t["kernels"]
    assert k.shape[:2] == (12, 11)
    assert np.allclose(np.asarray(t["defocus_ratios"]), np.linspace(0, 1, 11))
    _check_identity(k, t["defocus_ratios"], 2048)


def _delta_set(t, long_edge):
    k = t["kernels"]
    kH, kW, ps, sk = _geom(k, long_edge)
    found = set()
    for d in range(k.shape[1]):
        for ri in range(k.shape[0]):
            base = cv._build_basis_kernel(ri, d, True, t["defocus_ratios"], k, kH, kW, ps, sk)
            if base.max() > 0.5 * base.sum():
                found.add((ri, d))
    return found


@pytest.mark.parametrize("lens", ["35", "50"])
def test_real_v3_no_traced_back_node_is_delta_2048(lens):
    """Measured (2026-12-06, both lenses, 2048 px): the only is_delta units
    are the S2 focus delta (node 0) on all 12 bins; none of the 10 traced back
    nodes is is_delta."""
    t = _v3(lens)
    found = _delta_set(t, 2048)
    assert found == {(ri, 0) for ri in range(t["kernels"].shape[0])}, sorted(found)


@pytest.mark.parametrize("lens", ["35", "50"])
def test_real_v3_is_delta_at_1024_report_only(lens):
    """Report only: at 1024 px the small near-focus kernels (zoomed to about
    33 px) can be is_delta on traced nodes. Not asserted absent; the S2 focus
    delta must still be present on every bin."""
    t = _v3(lens)
    found = _delta_set(t, 1024)
    assert {(ri, 0) for ri in range(t["kernels"].shape[0])} <= found
    print(f"lens {lens} 1024 px is_delta traced (ri, node): "
          f"{sorted(x for x in found if x[1] > 0)}")


@pytest.mark.parametrize("lens", ["35", "50"])
def test_real_v3_far_node_matches_v2_far_node_bank(lens):
    """Node 10 (20 m, the cap) is byte-identical to 0.5.3 in the tensor, so its
    bank units are too (same K, same functions)."""
    t3 = _v3(lens)
    t2 = _v2(lens)
    assert np.array_equal(t3["kernels"][:, 10], t2["kernels"][:, 10])
    u3 = _bank(10, t3["kernels"], t3["defocus_ratios"], 2048)
    u2 = _bank(10, t2["kernels"], t2["defocus_ratios"], 2048)
    assert len(u3) == len(u2)
    for a, b in zip(u3, u2):
        assert (a.ri, a.a, a.bank) == (b.ri, b.a, b.bank)
        assert _sha(a.kernel) == _sha(b.kernel)
        assert _sha(a.kernel_bright) == _sha(b.kernel_bright)
