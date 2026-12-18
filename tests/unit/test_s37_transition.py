"""s37 B3 (locked-spec-s37-blend.md section 3.3): transition proofs on a synthetic v3-grid lens.

RAMP and BACKRAMP are built IN-TEST (no ``runs/``, no reference tree): a symmetric
"linear lens" whose kernels are centred Gaussians with sigma linear in |dD| (the same
function on the back and the front side), on the R1 back grid, rendered through
``convolve.render``. These are STRUCTURAL assertions. The approved lens-specific ceilings
bind the frozen harness on the real tensors and are never re-derived or re-used here.

* monotone: back detail-vs-|dD| rises by no more than 0.03 inside |dD| <= 0.7;
* plateau (closed form: the sharp weight is 0 at node 1): the detail kept inside
  [n1, 2 n1] behind focus does not exceed that of a pure node-1 render + 0.02;
* ratio: front/back rate (d25 back / d25 front) inside [0.8, 1.25] on the symmetric lens;
* negative controls: v3 + legacy blend FAILS the plateau; back-only tents (the front
  partition left on the legacy hats) FAIL the ratio or the front plateau. A control that
  does not discriminate is a STOP reported with numbers, never a tuned threshold;
* G12: a patch at dD ~ 0 keeps its Laplacian variance (>= background - 5% of max;
  tent+odd / legacy >= 0.95).
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from summicron.psf_model import ray_kernel as rk
from summicron.render import _front as frmod
from summicron.render import convolve as cv
from tests.fixtures.synthetic_tensor_v2 import FRONT_DIOPTERS

FOCUS = 0.7
R, D = 12, 11
BOX = 183
W, H = 320, 240
# corpus_ref_long_edge chosen so the zoomed box is the EVEN class: round(183 * 320/887) = 66
REF_EDGE = 887
Z_EXPECT = 66
BACK_DD = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.0 / FOCUS - 1.0 / 20.0])
V3_OD = np.concatenate(([FOCUS], 1.0 / (1.0 / FOCUS - BACK_DD)))
FRONT_DD = np.asarray(FRONT_DIOPTERS, dtype=np.float64)
FRONT_OD = 1.0 / (1.0 / FOCUS + FRONT_DD)
SIGMA_PER_D = 40.0          # sigma (box px) per diopter: ~14 px per D after the 0.36 zoom
MARGIN = 40                 # border trimmed from every metric (K = 67 reaches 33 px)
DD_MAX_BACK, DD_MAX_FRONT = 0.8, 0.8
BIN = 0.025


def sigma_of(dd):
    """The symmetric linear lens: one function of |dD| for both sides."""
    return SIGMA_PER_D * abs(dd)


def _gauss(sigma):
    r = np.arange(BOX, dtype=np.float64) - BOX // 2
    g = np.exp(-(r[:, None] ** 2 + r[None, :] ** 2) / (2.0 * sigma ** 2))
    return g / g.sum()


def build_tensor(od=V3_OD):
    """Hand-built schema-2.0 dict (the render reads only these keys)."""
    k = np.zeros((R, D, BOX, BOX), dtype=np.float32)
    k[:, 0, BOX // 2, BOX // 2] = 1.0
    row = np.stack([_gauss(sigma_of(dd)) for dd in BACK_DD]).astype(np.float32)
    k[:, 1:] = row[None]
    kf = np.empty((R, len(FRONT_DD), BOX, BOX), dtype=np.float32)
    frow = np.stack([_gauss(sigma_of(dd)) for dd in FRONT_DD]).astype(np.float32)
    kf[:] = frow[None]
    ratios = np.linspace(0.0, 1.0, D)
    return {
        "kernels": k,
        "radial_edges": np.linspace(0.0, 1.0, R + 1),
        "defocus_ratios": ratios,
        "object_distances_m": np.asarray(od, dtype=np.float64).copy(),
        "corpus_ref_long_edge": np.int64(REF_EDGE),
        "focus_distance_m": np.array(FOCUS),
        "schema_version": "2.0",
        "signed": {"back_diopters": BACK_DD.copy(), "focus_index": 10},
        "front": {
            "kernels": kf,
            "signed_diopters": FRONT_DD.copy(),
            "object_distances_m": FRONT_OD.copy(),
            "labels": rk.front_labels_from_back_curve(np.asarray(od), ratios, FOCUS, FRONT_DIOPTERS),
            "box": BOX,
        },
    }


def _texture(seed=37):
    """Multi-scale (roughly 1/f) texture: detail survives the blur gradually, like a real scene."""
    rng = np.random.default_rng(seed)
    out = np.zeros((H, W, 3))
    for s in (0.6, 1.2, 2.4, 4.8, 9.6):
        n = rng.standard_normal((H, W, 3))
        n = ndimage.gaussian_filter(n, (s, s, 0))
        out += n / n.std()
    out = 0.4 + 0.06 * out / out.std() * 2.0
    return np.clip(out, 0.05, 0.95).astype(np.float32)


def _depth_from_dd(dd):
    """Signed dD (positive = nearer than focus) to object distance, float32."""
    dd = np.asarray(dd, dtype=np.float64)
    return (1.0 / (1.0 / FOCUS + dd)).astype(np.float32)


def ramp_dd():
    """Signed dD per column: +DD_MAX_FRONT at the left trim edge, 0 at the centre, -DD_MAX_BACK right."""
    x = np.arange(W, dtype=np.float64)
    lo, hi = MARGIN, W - 1 - MARGIN
    mid = 0.5 * (lo + hi)
    dd = np.where(x <= mid, DD_MAX_FRONT * (mid - x) / (mid - lo), -DD_MAX_BACK * (x - mid) / (hi - mid))
    dd = np.clip(dd, -DD_MAX_BACK, DD_MAX_FRONT)
    return np.broadcast_to(dd[None, :], (H, W)).copy()


def render(tensor, img, depth, **kw):
    mask = depth < np.float32(FOCUS)
    out, lin = cv.render(img, tensor, depth_m=depth, front_focus=True, front_mask=mask, **kw)
    return np.asarray(lin, dtype=np.float64)


def luma(lin):
    return 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]


def bandpass(y):
    return ndimage.gaussian_filter(y, 1.0) - ndimage.gaussian_filter(y, 3.0)


def column_energy(lin):
    """Mean squared band-pass response per column over the interior rows."""
    sl = slice(MARGIN, H - MARGIN)
    return (bandpass(luma(lin))[sl] ** 2).mean(axis=0)


def pooled_curve(e_out, e_in, dd_row, side, bin_w=BIN):
    """Detail kept per ``bin_w``-wide |dD| bin on one side: sqrt(sum E_out / sum E_in) pooled
    over the columns of the bin. Bins are [k*bin_w, (k+1)*bin_w). Returns (lower edges, values)."""
    x = np.arange(W)
    ok = (x >= MARGIN) & (x <= W - 1 - MARGIN)
    a = np.where(dd_row > 0, dd_row, -dd_row) if side == "front" else -dd_row
    ok &= (dd_row > 0) if side == "front" else (dd_row < 0)
    k = np.floor(a / bin_w + 1e-9).astype(int)
    los, vals = [], []
    for kk in np.unique(k[ok]):
        m = ok & (k == kk)
        if m.sum() >= 3:
            los.append(kk * bin_w)
            vals.append(float(np.sqrt(e_out[m].sum() / e_in[m].sum())))
    return np.array(los), np.array(vals)


def smooth3(v):
    return np.convolve(np.pad(v, 1, mode="edge"), np.ones(3) / 3.0, mode="valid")


def largest_rise(centres, v, hi):
    """Largest rise of the 3-bin smoothed curve over its running minimum, centres <= hi."""
    sm = smooth3(v)[centres <= hi]
    return float(max(0.0, np.max(sm - np.minimum.accumulate(sm))))


def d_level(centres, v, level=0.25):
    """First |dD| where the 3-bin smoothed curve falls below ``level`` (linear interpolation)."""
    sm = smooth3(v)
    below = np.nonzero(sm < level)[0]
    assert below.size, "curve never falls below the level inside the ramp"
    i = int(below[0])
    if i == 0:
        return float(centres[0])
    f = (sm[i - 1] - level) / (sm[i - 1] - sm[i])
    return float(centres[i - 1] + f * (centres[i] - centres[i - 1]))


def plateau(los, v, node_dd):
    """Max detail over the bins with lower edge in [n, 2n): none of them reaches the sharp
    side, so a sharp copy (weight left on the delta) shows as a plateau here."""
    sel = (los >= node_dd - 1e-9) & (los < 2 * node_dd - 1e-9)
    assert sel.sum() >= 3
    return float(v[sel].max())


class Run:
    """One render + its pooled energies (input energies from the same texture)."""

    def __init__(self, img, depth, tensor=None, **kw):
        self.lin = render(tensor if tensor is not None else TENSOR, img, depth, **kw)
        self.e_out = column_energy(self.lin)


TENSOR = build_tensor()


@pytest.fixture(scope="module")
def tex():
    img = _texture()
    return img, column_energy(cv.srgb_to_linear(img))


@pytest.fixture(scope="module")
def ramp(tex):
    img, e_in = tex
    dd = ramp_dd()
    depth = _depth_from_dd(dd)
    dd_row = dd[0]
    runs = {}
    runs["legacy"] = Run(img, depth, back_blend="legacy", box_parity="legacy")
    runs["new"] = Run(img, depth, back_blend="tent", box_parity="odd")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(frmod, "TentFrontPartition", frmod.FrontPartition)   # front back to the legacy hats
        runs["back_only"] = Run(img, depth, back_blend="tent", box_parity="odd")
    for side, od in (("back", V3_OD[1]), ("front", FRONT_OD[0])):
        plane = np.full((H, W), od, dtype=np.float32)
        r = Run(img, plane, back_blend="tent", box_parity="odd")
        sl = slice(MARGIN, W - MARGIN)
        runs[f"pure_{side}"] = float(np.sqrt(r.e_out[sl].sum() / e_in[sl].sum()))
        runs[f"pure_{side}_cols"] = r.e_out
    return dict(runs=runs, e_in=e_in, dd_row=dd_row)


def _curves(ramp, key):
    r = ramp["runs"][key]
    return {s: pooled_curve(r.e_out, ramp["e_in"], ramp["dd_row"], s) for s in ("back", "front")}


# ---------------------------------------------------------------------------
# fast: the synthetic tensor builder
# ---------------------------------------------------------------------------

def test_synthetic_lens_is_a_symmetric_v3_grid_lens():
    t = build_tensor()
    od = t["object_distances_m"]
    np.testing.assert_allclose(1.0 / od[0] - 1.0 / od[1:], BACK_DD, atol=1e-12)      # node diopters
    np.testing.assert_allclose(od[1:3], [0.7527, 0.8140], atol=5e-5)                 # the R1 literals
    assert t["kernels"].shape == (R, D, BOX, BOX)
    assert t["front"]["kernels"].shape == (R, len(FRONT_DD), BOX, BOX)
    c = BOX // 2
    assert (t["kernels"][:, 0, c, c] == 1.0).all() and t["kernels"][:, 0].sum() == R   # strict delta
    # sigma grows linearly in |dD|, the SAME function on both sides (second moment of each kernel)
    yy, xx = np.indices((BOX, BOX))
    r2 = (yy - c) ** 2 + (xx - c) ** 2

    def sig(k):
        return float(np.sqrt((r2 * k).sum() / k.sum() / 2.0))

    for kb, dd in zip(t["kernels"][0, 1:], BACK_DD):
        if dd > 0.65:                           # the box truncates the wide tails; first six nodes
            continue
        assert sig(kb) == pytest.approx(sigma_of(dd), rel=0.02)
    for kf, dd in zip(t["front"]["kernels"][0], FRONT_DD):
        if dd > 0.65:
            continue
        assert sig(kf) == pytest.approx(sigma_of(dd), rel=0.02)
    # even zoomed class
    ps = max(H, W) / REF_EDGE
    assert int(round(BOX * ps)) == Z_EXPECT and Z_EXPECT % 2 == 0


def test_ramp_geometry_is_symmetric():
    dd = ramp_dd()[0]
    assert dd.max() == pytest.approx(DD_MAX_FRONT) and dd.min() == pytest.approx(-DD_MAX_BACK)
    assert (dd[MARGIN] > 0) and (dd[W - 1 - MARGIN] < 0)
    z = _depth_from_dd(dd)
    assert (z[dd > 0] < np.float32(FOCUS)).all() and (z[dd < 0] > np.float32(FOCUS)).all()
    assert pooled_curve(np.ones(W), np.ones(W), dd, "back")[0][0] == 0.0


# ---------------------------------------------------------------------------
# slow: structural assertions on the rendered synthetic lens
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_tent_odd_back_curve_is_monotone_to_0p7(ramp):
    los, v = _curves(ramp, "new")["back"]
    rise = largest_rise(los + BIN / 2, v, 0.7)
    assert rise <= 0.03, rise


@pytest.mark.slow
def test_tent_odd_has_no_sharp_plateau_past_the_first_node(ramp):
    pb = plateau(*_curves(ramp, "new")["back"], BACK_DD[0])
    pf = plateau(*_curves(ramp, "new")["front"], FRONT_DD[0])
    assert pb <= ramp["runs"]["pure_back"] + 0.02, (pb, ramp["runs"]["pure_back"])
    assert pf <= ramp["runs"]["pure_front"] + 0.02, (pf, ramp["runs"]["pure_front"])


@pytest.mark.slow
def test_tent_odd_front_back_rate_ratio_in_band(ramp):
    c = _curves(ramp, "new")
    ratio = d_level(c["back"][0] + BIN / 2, c["back"][1]) / d_level(c["front"][0] + BIN / 2, c["front"][1])
    assert 0.8 <= ratio <= 1.25, ratio


@pytest.mark.slow
def test_negative_control_legacy_fails_the_plateau(ramp):
    """v3 grid + legacy blend keeps a sharp copy at the first node: the plateau bound must FAIL.
    If this ever passes on the synthetic lens the control does not discriminate: a STOP."""
    pb = plateau(*_curves(ramp, "legacy")["back"], BACK_DD[0])
    assert pb > ramp["runs"]["pure_back"] + 0.02, (pb, ramp["runs"]["pure_back"])


@pytest.mark.slow
def test_negative_control_back_only_tents_fail_ratio_or_front_plateau(ramp):
    c = _curves(ramp, "back_only")
    pf = plateau(*c["front"], FRONT_DD[0])
    front_fails = pf > ramp["runs"]["pure_front"] + 0.02
    ratio = d_level(c["back"][0] + BIN / 2, c["back"][1]) / d_level(c["front"][0] + BIN / 2, c["front"][1])
    ratio_fails = not (0.8 <= ratio <= 1.25)
    assert front_fails or ratio_fails, (pf, ramp["runs"]["pure_front"], ratio)
    # the back side of the control is the tent side: it must still pass its own plateau bound
    pb = plateau(*c["back"], BACK_DD[0])
    assert pb <= ramp["runs"]["pure_back"] + 0.02


def _backramp_dd():
    """Back-only floor: a staircase of 0.05 D bands from the focus (left) to 1.0 D behind (right)."""
    x = np.arange(W, dtype=np.float64)
    frac = np.clip((x - MARGIN) / (W - 1 - 2 * MARGIN), 0.0, 1.0)
    dd = -np.round(frac * 1.0 / 0.05) * 0.05
    return np.broadcast_to(dd[None, :], (H, W)).copy()


@pytest.mark.slow
def test_backramp_monotone_and_no_plateau(tex, ramp):
    img, e_in = tex
    dd = _backramp_dd()
    r = Run(img, _depth_from_dd(dd), back_blend="tent", box_parity="odd")
    # staircase bands sit ON multiples of 0.05 D: bin them at 0.05 around the band value
    los, v = pooled_curve(r.e_out, e_in, dd[0] - 0.025 * (dd[0] < 0), "back")
    assert largest_rise(los + BIN / 2, v, 0.7) <= 0.03
    # the band at 0.10 D (first node) and the first band behind it: no sharp copy
    a = -dd[0]
    ok = np.arange(W)
    ok = (ok >= MARGIN) & (ok <= W - 1 - MARGIN)
    band = ok & (np.abs(a - 0.10) < 1e-9)
    assert band.sum() >= 3
    detail_node1 = float(np.sqrt(r.e_out[band].sum() / e_in[band].sum()))
    pure_same_cols = float(np.sqrt(ramp["runs"]["pure_back_cols"][band].sum() / e_in[band].sum()))
    assert detail_node1 <= pure_same_cols + 0.02, (detail_node1, pure_same_cols)


def _g12_scene(img):
    dd = np.full((H, W), -0.5)                 # background 0.5 D behind
    dd[50:130, 60:140] = 0.0                    # the "face": a patch on the focus plane
    return _depth_from_dd(dd)


def _patch_lap_var(lin, y, x, half=32):
    return float(ndimage.laplace(lin[y - half:y + half, x - half:x + half].mean(axis=-1)).var())


@pytest.mark.slow
def test_g12_face_patch_stays_sharp_and_matches_legacy(tex):
    img, _ = tex
    depth = _g12_scene(img)
    new = Run(img, depth, back_blend="tent", box_parity="odd").lin
    leg = Run(img, depth, back_blend="legacy", box_parity="legacy").lin
    fy, fx, by, bx = 90, 100, 190, 250
    face, bg = _patch_lap_var(new, fy, fx), _patch_lap_var(new, by, bx)
    assert face >= bg - 0.05 * max(face, bg), (face, bg)
    assert face > 5.0 * bg                       # the face is not merely "not worse": it is sharp
    ratio = face / _patch_lap_var(leg, fy, fx)
    assert ratio >= 0.95, ratio
