"""``edge_lights`` (0.6.1): a small background light on the subject's edge becomes its disc.

Three parts:

1. two more detectors, joined with the light spots of ``_layers._lights``;
   where the unfiltered depth is given, it also votes for compact spots at a
   cut (the image-guided depth filter pulls a small light toward the subject);
2. the company rule: a new or newly moved spot is taken only where the
   background around it is full of lights like it;
3. the outline step, after each ``_layers.peel``: under and beside a taken
   light the near layer continues with the subject's own edge, and the far
   layer keeps the photo of the light. Lights on one clear edge share a
   measured curve (``_edge_curve``).

Every decision is made at ``CUT_LONG_EDGE``; only opacity, colour and the far
layer are made at full size. Without a taken spot nothing here changes a byte.
Lengths are pixels at 2048; ``frac = long edge / 2048``.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy import ndimage as ndi

from summicron.render import _layers as L
from summicron.render import convolve as cv

F4 = np.float32
_S8 = np.ones((3, 3))

# company rule
MIN_PEAK = .6           # a taken spot's peak linear luma
COMPANY_MIN = 16        # free lights needed ...
COMPANY_RADIUS_PX = 256  # ... this close ...
COMPANY_SHARE = .5      # ... each with a peak above this share of the spot's
FREE_CLEAR_PX = 8       # a free light is farther than this from anything nearer than the last cut
KEEP_SHARE = .7         # this much of a spot already a light of the background: left to today's rule

# detector 1: compact lights below the bright pass, beside a depth cut
EDGE_PX = 15            # opening size for those lights
EDGE_STEP = .16         # linear luma above that opening
BAND_PX = 8             # half width of the band along a cut
RING_FAR = .58          # share of the ring past the cut that promotes a spot lying across it
RING_D_PAD = .12        # ... and the diopters its median must be past the cut
RING_DARK = .35         # ... and the ring's p75 / peak there

# detector 2: a second vote for spots on the depth ramp of an edge
VOTE_REACH_PX = 12
VOTE_STEP = .4          # luma rise that also seeds a spot near a cut
VOTE_SIDE_D = .10       # near and far samples lie this close to the window's 5th / 95th percentile
VOTE_SHARE = .5         # the ring must be more than this share background-coloured
VOTE_SOLID = .25        # a spot nearer than this share of the step is the subject's
VOTE_RING_PX = 3
VOTE_TRIM = .2          # subject-coloured pixels (sqrt RGB) are outline, not light
VOTE_WIDE_PX = 16

# outline step
OUT_PEAK = .8           # dimmer lights keep the detector's result
TOUCH_PX = 1.5          # ... and so do lights this far from the subject
NEAR_PX = 4             # no near pixel this close: nothing to do
REACH_PX = 12           # window = spot box + this
SIDE_D = .10            # subject / background samples, from the window's 2nd / 98th percentile
MIN_STEP_D = .3
FIT_ACC = .85           # share of the labels the fitted outline must get right
FIT_MAX_SUB = .5        # share of the spot that may lie on the subject side
DONORS = 4              # pixels beside the light that are averaged


class Edge(NamedTuple):
    """What the outline step needs: the taken spots and the renderer's highlight formula."""

    mark: np.ndarray    # taken pixels at ``CUT_LONG_EDGE``
    full: np.ndarray    # ... at the render's size
    spots: int          # number of taken spots
    anchor: float | None  # the bright pass's top-hat anchor; None = no region weighting
    floor: float        # ... and its floor
    voted: np.ndarray | None = None  # at ``CUT_LONG_EDGE``: the taken pixels the unfiltered depth voted for


# -- detector 1 ---------------------------------------------------------------

def _ring_past(rd, ry, q, peak):
    """Depth of the background around a spot, if its ring (depths ``rd``, luma ``ry``)
    is mostly past the cut ``q`` and dark there, else None."""
    far = rd > q
    if (float(far.mean()) >= RING_FAR
            and float(np.median(rd)) > q + RING_D_PAD
            and float(np.percentile(ry[far], 75)) < RING_DARK * peak):
        return float(np.median(rd[far]))
    return None


def _spots_raw(spot_edge, D, raw, lum, cuts):
    """Depth of each compact spot that the unfiltered depth ``raw`` puts clearly
    past a cut which the filtered depth ``D`` reaches in front of; else -1e9."""
    pad = 3
    behind = np.full(D.shape, -1e9, F4)
    lab, _ = ndi.label(spot_edge, _S8)
    for i, box in enumerate(ndi.find_objects(lab)):
        if max(b.stop - b.start for b in box) > EDGE_PX + 4:     # the opening size plus the soft rim
            continue
        win = tuple(slice(max(0, b.start - pad), b.stop + pad) for b in box)
        one = lab[win] == i + 1
        d_min = float(D[win][one].min())
        ring = ndi.maximum_filter(one, 2 * pad + 1) & ~one
        if d_min >= cuts[-1] or not ring.any():
            continue
        q = float(cuts[np.searchsorted(cuts, d_min, side="right")])     # first cut past its nearest pixel
        own = float(np.median(raw[win][one]))
        if own <= q + L.SOFT_GAP_D:
            continue
        far = _ring_past(D[win][ring], lum[win][ring], q, float(lum[win][one].max()))
        if far is not None:
            behind[win][one] = max(own, far)
    return behind


def _spots_band(D, lum, bright, cuts, raw=None):
    """``(mask, depth, behind)``: today's light spots with a guarded rim, plus compact
    lights below the bright pass within ``BAND_PX`` of a depth cut. ``behind`` is
    ``_spots_raw`` of those lights, or None without ``raw``."""
    none = np.zeros(D.shape, bool)
    depth = np.full(D.shape, -1e9, F4)
    behind = None
    k, g, pad = L.LIGHT_PX, 2, 3
    ke = EDGE_PX
    cuts_arr = np.asarray(cuts, F4)

    def rise_k(win, sz):
        y = lum[win]
        return y - ndi.grey_opening(y, size=sz)

    # 1. bright-pass lights (same core; the rim near a cut must not bleed into bright skin or paper)
    core_bw = none.copy()
    if bright.any():
        core_bw = L._sparse(none.copy(), bright, k + g,
                            lambda win: bright[win] & (rise_k(win, k) > L.LIGHT_STEP))
    spot_bw = none.copy()
    if core_bw.any():
        def grow_bw(win):
            y = lum[win]
            rk = y - ndi.grey_opening(y, size=k)
            grown = ndi.binary_dilation(core_bw[win], iterations=g) & (core_bw[win] | (rk > L.LIGHT_EDGE))
            if len(cuts_arr) > 0:   # a dilated rim pixel must still rise above its compact opening
                y0 = ndi.grey_opening(y, size=ke)
                grown &= core_bw[win] | (y > 1.5 * np.maximum(y0, 0.02))
            return grown

        spot_bw = L._sparse(none.copy(), core_bw, k + g, grow_bw)

    # 2. compact lights below the bright pass, only near a real depth cut
    spot_edge = none.copy()
    if len(cuts_arr) > 0:
        band = np.zeros(D.shape, bool)
        rb = BAND_PX
        for q in cuts_arr:
            nq = D < q
            if nq.any() and (~nq).any():
                band |= ndi.maximum_filter(nq, 2 * rb + 1) & ndi.maximum_filter(~nq, 2 * rb + 1)
        step_ok = L._sparse(
            none.copy(), band, rb,
            lambda win: (ndi.maximum_filter(D[win], 2 * rb + 1)
                         - ndi.minimum_filter(D[win], 2 * rb + 1)) > L.SOFT_GAP_D)
        band &= step_ok
        if band.any():
            def core_e_fn(win):
                y = lum[win]
                y0 = ndi.grey_opening(y, size=ke)
                return band[win] & ((y - y0) > EDGE_STEP) & (y > 2.0 * np.maximum(y0, 0.02))

            core_e = L._sparse(none.copy(), band, ke + g, core_e_fn)
            if core_e.any():
                def grow_e_fn(win):
                    y = lum[win]
                    y0 = ndi.grey_opening(y, size=ke)
                    return ndi.binary_dilation(core_e[win], iterations=g) & (
                        core_e[win] | (((y - y0) > L.LIGHT_EDGE) & (y > 1.5 * np.maximum(y0, 0.02))))

                spot_edge = L._sparse(none.copy(), core_e, ke + g, grow_e_fn)

    if raw is not None and spot_edge.any():
        behind = _spots_raw(spot_edge, D, raw, lum, cuts_arr)

    spot_all = spot_bw | spot_edge
    if not spot_all.any():
        return none, depth, behind

    lab, _ = ndi.label(spot_all, _S8)
    spot_out = spot_all.copy()

    for i, box in enumerate(ndi.find_objects(lab)):
        win = tuple(slice(max(0, b.start - pad), b.stop + pad) for b in box)
        one = lab[win] == i + 1
        has_bw = bool(spot_bw[win][one].any())
        sh, sw = box[0].stop - box[0].start, box[1].stop - box[1].start
        if max(sh, sw) > ((k + 2 * g) if has_bw else (ke + 2 * g)):
            spot_out[win][one] = False
            continue

        y = lum[win]
        ring = ndi.maximum_filter(one, 2 * pad + 1) & ~one
        peak_y = float(y[one].max())
        d = D[win][one]
        d_min, d_med, d_max = float(d.min()), float(np.median(d)), float(d.max())

        # dark surround (a bright foreground on the near side of a cut does not veto a far light)
        ring_ok = True
        if ring.any():
            ry = y[ring]
            if float(np.percentile(ry, 75)) > L.LIGHT_RING * peak_y:
                ring_ok = False
                if len(cuts_arr) > 0:
                    rd = D[win][ring]
                    for q in cuts_arr:
                        far_r = rd > q
                        if far_r.mean() >= 0.45 and float(np.percentile(ry[far_r], 75)) <= L.LIGHT_RING * peak_y:
                            ring_ok = True
                            break
        if not ring_ok:
            spot_out[win][one] = False
            continue

        if len(cuts_arr) == 0:
            if d_max - d_min > L.SOFT_GAP_D and d_med - d_min < d_max - d_med:
                spot_out[win][one] = False
            elif d_med - d_min > L.SOFT_GAP_D:
                depth[win][one] = d_med
            continue

        idx_min = int(np.searchsorted(cuts_arr, d_min, side="right"))
        idx_med = int(np.searchsorted(cuts_arr, d_med, side="right"))
        idx_max = int(np.searchsorted(cuts_arr, d_max, side="right"))

        if idx_med > idx_min:
            depth[win][one] = float(np.percentile(d, 75))
        elif idx_max > idx_min and ring.any():
            q = float(cuts_arr[idx_min])
            far = _ring_past(D[win][ring], y[ring], q, peak_y) if d_max > q + L.SOFT_GAP_D else None
            if far is not None:
                depth[win][one] = far
            else:
                spot_out[win][one] = False
        elif idx_max > idx_min:
            spot_out[win][one] = False
        elif not has_bw:
            on_far_ramp = False
            for q in cuts_arr:
                if d_min >= q:
                    w10 = tuple(slice(max(0, b.start - 10), b.stop + 10) for b in box)
                    if (D[w10] < q).any():
                        on_far_ramp = True
                        break
            if on_far_ramp:     # the depth also reaches a rim that dips below the cut at full size
                depth[win][one] = float(np.percentile(d, 75))
            else:
                spot_out[win][one] = False
        elif d_med - d_min > L.SOFT_GAP_D:
            depth[win][one] = d_med

    return spot_out, depth, behind


# -- detector 2 ---------------------------------------------------------------

def _edge_vote(one, win0, D, im, cand, spot0, cuts):
    """``(far depth, window, mask)`` if ``one`` is a background light on an edge's ramp, else None."""
    r = VOTE_REACH_PX
    ys, xs = np.nonzero(one)
    ys = ys + win0[0].start
    xs = xs + win0[1].start
    y0, x0 = max(0, ys.min() - r), max(0, xs.min() - r)
    win = (slice(y0, ys.max() + r + 1), slice(x0, xs.max() + r + 1))
    d = D[win]
    m = np.zeros(d.shape, bool)
    m[ys - y0, xs - x0] = 1
    lo, hi = np.percentile(d, 5), np.percentile(d, 95)
    if not any(lo < q < hi for q in cuts) or hi - lo <= .15:
        return None
    free = ~cand[win]
    S, B = (d < lo + VOTE_SIDE_D) & free, (d > hi - VOTE_SIDE_D) & free
    if S.sum() < 10 or B.sum() < 10:
        return None
    if np.percentile(d[m], 10) > hi - .15:                  # already far
        return None
    if float((np.median(d[m]) - lo) / (hi - lo)) < VOTE_SOLID:
        return None
    col = np.sqrt(np.clip(im[win], 0, 1))

    def dist(s, where):
        p = col[s]
        e = np.linalg.norm(col[where][:, None] - p[None], axis=-1)
        k = min(3, e.shape[1]) - 1
        return np.partition(e, k, 1)[:, k]

    # subject-coloured pixels are the subject's outline, not the light
    allpx = np.ones(m.shape, bool)
    ds = dist(S, allpx).reshape(m.shape)
    db = dist(B, allpx).reshape(m.shape)
    like = (ds < VOTE_TRIM) & (ds < db)
    own = ndi.binary_propagation(S & like, mask=like)       # grown from solid subject: no loose pixels
    m = m & ~own
    lab, nn = ndi.label(m, _S8)
    if nn:
        m = lab == 1 + np.argmax(ndi.maximum(im[win] @ L._LUMA, lab, range(1, nn + 1)))
    if m.sum() < 4:
        return None
    ring0 = ndi.binary_dilation(m, iterations=VOTE_RING_PX) & ~m
    ring = ring0 & free
    lit = int((ring0 & spot0[win] & (d > (lo + hi) / 2)).sum())     # a far light next door is background
    if ring.sum() + lit < 8:
        return None
    if float(((dist(B, ring) < dist(S, ring)).sum() + lit) / (ring.sum() + lit)) <= VOTE_SHARE:
        return None
    return float(np.median(d[B])), win, m


def _spots_vote(D, lum, im, bright, cuts):
    """``(mask, depth)``: today's light spots plus those the edge vote moves behind a cut."""
    spot0, depth = L._light_spots(D, lum, bright)
    spot = spot0.copy()
    depth = depth.copy()
    k, g, pad = L.LIGHT_PX, 2, 3
    rise = lum - ndi.grey_opening(lum, size=k)
    core = (rise > L.LIGHT_STEP) & bright
    dim = np.zeros(D.shape, bool)
    for q in cuts:
        n = D < q
        b = (ndi.binary_dilation(n, iterations=VOTE_REACH_PX)
             & ndi.binary_dilation(~n, iterations=VOTE_REACH_PX))
        dim |= b & (rise > VOTE_STEP)
    seed = core | dim
    grown = ndi.binary_dilation(seed, iterations=g) & (seed | (rise > L.LIGHT_EDGE))
    lab, _ = ndi.label(grown & ~spot0, _S8)
    allc = spot0 | (lab > 0)
    for i, box in enumerate(ndi.find_objects(lab)):
        win = tuple(slice(max(0, b.start - pad), b.stop + pad) for b in box)
        one = lab[win] == i + 1
        if not (one & seed[win]).any():         # leftover rim of an accepted light
            continue
        size = max(box[0].stop - box[0].start, box[1].stop - box[1].start)
        if not (one & core[win]).any() and size > VOTE_WIDE_PX:
            continue
        y = lum[win]
        ring = ndi.maximum_filter(one, 2 * pad + 1) & ~one & ~spot0[win]
        if size > k + 2 * g:
            continue
        if ring.any() and np.percentile(y[ring], 75) > L.LIGHT_RING * y[one].max():
            continue
        far = _edge_vote(one, win, D, im, allc, spot0, cuts)
        if far is not None:
            v, w2, m = far
            spot[w2][m] = True
            depth[w2][m] = v
    return spot, depth


# -- join and company ---------------------------------------------------------

def _moved(D, spot, depth, cuts):
    move = spot & L._takes(D, depth, cuts)
    return np.where(move, depth, D).astype(D.dtype) if move.any() else D


def _company(D, lum, s0, cuts):
    """``(x, y, peak)`` of today's free lights: wholly beyond every cut and clear of anything nearer."""
    lab, n = ndi.label(s0, _S8)
    if not n:
        return np.zeros((0, 3))
    ix = range(1, n + 1)
    clear = ndi.minimum(ndi.distance_transform_edt(D >= max(cuts)), lab, ix) > FREE_CLEAR_PX
    yx = np.array(ndi.center_of_mass(s0, lab, ix))
    return np.c_[yx[:, 1], yx[:, 0], ndi.maximum(lum, lab, ix)][clear]


def _has_company(free, box, one, peak):
    """Enough free lights like the spot ``one`` (within ``box``) around it."""
    y, x = np.nonzero(one)
    y = y.mean() + box[0].start
    x = x.mean() + box[1].start
    near = np.hypot(free[:, 0] - x, free[:, 1] - y) < COMPANY_RADIUS_PX
    return int((near & (free[:, 2] > COMPANY_SHARE * peak)).sum()) >= COMPANY_MIN


def _decide(D, im, bright, cuts, today=None, raw=None):
    """``(D0, spots D, taken mask, number taken, voted mask)`` at ``CUT_LONG_EDGE``. ``today`` is
    ``_layers._lights`` of these planes, if the caller has it; ``raw`` is the
    unfiltered depth of the same shape and units as ``D``, or None."""
    lum = im @ L._LUMA
    s0, D0 = L._lights(D, im, bright, 1, cuts) if today is None else today
    spot1, depth1, behind = _spots_band(D, lum, bright > 0, cuts, raw)
    spot2, depth2 = _spots_vote(D, lum, im, bright > 0, cuts)
    D1, D2 = _moved(D, spot1, depth1, cuts), _moved(D, spot2, depth2, cuts)
    s = s0 | spot1 | spot2
    Dn = np.maximum(np.maximum(D1, D2), D0)
    free = _company(D, lum, s0, cuts)
    Do, mark, taken = D0.copy(), np.zeros(D.shape, bool), 0
    lab, _ = ndi.label(s, _S8)
    for i, b in enumerate(ndi.find_objects(lab)):
        m = lab[b] == i + 1
        if not (m & ((s0[b] != s[b]) | (abs(Dn[b] - D0[b]) > 1e-6))).any():
            continue                                        # not a candidate
        peak = float(lum[b][m].max())
        if peak < MIN_PEAK:
            continue
        if not _has_company(free, b, m, peak):
            continue
        # today's rule already treats it as a light of the background
        if ((s0[b] & m).sum() >= KEEP_SHARE * m.sum()
                and all(np.median(D0[b][m]) > q for q in cuts if (D[b][m] < q).any())):
            continue
        Do[b][m] = Dn[b][m]
        mark[b][m] = True
        taken += 1
    # spots the unfiltered depth puts in the background: as bright or as dim as they
    # are, but only where no light has been found already, and with company
    voted = None
    if behind is not None:
        old = s0 | mark
        voted = np.zeros(D.shape, bool)
        lab, _ = ndi.label(behind > -1e9, _S8)
        for i, b in enumerate(ndi.find_objects(lab)):
            m = lab[b] == i + 1
            if old[b][m].any() or not _has_company(free, b, m, float(lum[b][m].max())):
                continue
            Do[b][m] = np.maximum(Do[b][m], behind[b][m])
            mark[b][m] = voted[b][m] = True
            taken += 1
    return D0, Do.astype(D.dtype), mark, taken, voted


def lights(D, im, bw, frac, cuts, light, D_lit, anchor, floor, raw=None):
    """Today's ``(light, D_lit) = _layers._lights(D, im, bw, frac, cuts)``, widened by
    the taken spots. Returns ``(light, D, Edge)``; with nothing taken, the arguments
    back and ``Edge`` None. ``raw`` is the unfiltered depth at ``CUT_LONG_EDGE``, in
    the units of ``D``, or None."""
    if frac == 1:
        _, D2, mark, taken, voted = _decide(D, im, bw, cuts, today=(light, D_lit), raw=raw)
        if not taken:
            return light, D_lit, None
        return light | mark, D2, Edge(mark, mark, taken, anchor, floor, voted)
    # one plane at a time: in threads the full-size temporaries add up to 1 GB of peak memory
    d2 = L._detection_depth(D)
    i2 = np.stack([L._detection_depth(im[..., c]) for c in range(3)], -1)
    bright = L._detection_depth((bw > 0).astype(F4)) > .499999
    _, D2, mark, taken, voted = _decide(d2, i2, bright, cuts, raw=raw)
    if not taken:
        return light, D_lit, None
    depth = np.where(mark & (D2 > d2), D2, -1e9).astype(F4)
    full, Dm = L._upsample_lights(D, mark, depth, cuts)
    return light | full, np.maximum(D_lit, Dm), Edge(mark, full, taken, anchor, floor, voted)


# -- the hole a light leaves in the near opacity ------------------------------

def _hole_ring_behind(light, im, frac, near_side, surface):
    """``_layers._light_hole`` with the surround's colour read behind the near surface,
    and no share taken from that surface outside the light."""
    hole = np.zeros(light.shape, F4)
    grow, far = max(1, round(L.HOLE_GROW_PX * frac)), int(8 * frac) + 1
    near = max(1, round(2 * frac))
    for box in ndi.find_objects(ndi.label(light, _S8)[0]):
        win = tuple(slice(max(0, b.start - far), b.stop + far) for b in box)
        if near_side is not None and not near_side[win].any():
            continue
        one = ndi.binary_propagation(light[win] & L._inside(light[win].shape, box, win),
                                     mask=light[win], structure=_S8)
        if surface is not None and surface[win][one].any():
            continue
        rim = ndi.gaussian_filter(ndi.binary_dilation(one, iterations=grow).astype(F4), L.HOLE_SOFT_PX * frac)
        rim = np.minimum(1, 2 * rim)
        dist = ndi.distance_transform_edt(~one)
        ring = (dist > near) & (dist < far) & ~light[win]
        if surface is not None:
            ring_bg = ring & ~surface[win]
            if ring_bg.any():
                ring = ring_bg
        if ring.any():
            c = np.sqrt(np.clip(im[win], 0, 1))
            off = np.linalg.norm(c - np.median(c[ring], 0), axis=-1)
            unlike = 1 - L._smooth((L.HOLE_UNLIKE - off) / (L.HOLE_UNLIKE - L.HOLE_LIKE))
            rim *= 1 - ndi.grey_opening(unlike, size=2 * max(1, round(3 * frac)) + 1)
        if surface is not None:
            rim[surface[win] & ~one] = 0
        rim[one] = 1
        np.maximum(hole[win], rim, out=hole[win])
    if surface is not None:
        hole[light & surface] = 0
    return hole


def light_hole(light, im, frac, near_side, surface, edge):
    """``_layers._light_hole``; components that hold a taken spot use the variant above."""
    taken = edge.full
    if not (taken & light).any():
        return L._light_hole(light, im, frac, near_side, surface)
    lab, _ = ndi.label(light, _S8)
    mine = np.isin(lab, np.unique(lab[taken & light])) & light
    return np.maximum(L._light_hole(light & ~mine, im, frac, near_side, surface),
                      _hole_ring_behind(mine, im, frac, near_side, surface))


# -- outline step -------------------------------------------------------------

def _colour_dist(col, s):
    """Colour distance of every pixel to the third nearest of (at most ~300) samples ``s``."""
    p = col[s]
    p = p[::max(1, len(p) // 300)]
    e = np.linalg.norm(col.reshape(-1, 1, 3) - p[None], axis=-1)
    k = min(3, e.shape[1]) - 1
    return np.partition(e, k, 1)[:, k].reshape(col.shape[:2])


def _outline(label, use):
    """``(signed distance, share right)``: a smooth outline (px, > 0 = subject) through
    the pixels ``use`` labelled +-1; logistic fit of a quadratic, both sides weighted alike."""
    y, x = np.mgrid[:use.shape[0], :use.shape[1]].astype("f8")
    y0, x0, s = y[use].mean(), x[use].mean(), 8.
    u, v = (x - x0) / s, (y - y0) / s
    A = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], -1)
    B = A[use]
    t = (label[use] > 0).astype(float)
    R = np.diag([0, .01, .01, 1, 1, 1])
    c = np.zeros(6)
    wt = np.where(t > 0, .5 / max(t.mean(), 1e-3), .5 / max(1 - t.mean(), 1e-3))
    for _ in range(25):
        p = 1 / (1 + np.exp(-np.clip(B @ c, -30, 30)))
        h = wt * p * (1 - p) + 1e-6
        st = np.linalg.solve((B * h[:, None]).T @ B + R + 1e-6 * np.eye(6), B.T @ (wt * (t - p)) - R @ c)
        c += st / max(1, np.abs(st).max() / 4)
    f = A @ c
    t = t * 2 - 1
    gx = (c[1] + 2 * c[3] * u + c[4] * v) / s
    gy = (c[2] + c[4] * u + 2 * c[5] * v) / s
    acc = float((np.sign(f[use]) == np.sign(t)).mean())
    f = f / np.maximum(np.hypot(gx, gy), 1e-3)
    o = np.arange(-2, 2.01, .1)                             # then centred between the two sides
    ww = np.ones(len(t))
    e = np.array([(ww * (np.sign(f[use] + k) != np.sign(t))).sum() for k in o])
    return f + np.median(o[e <= e.min() + 1e-9]), acc


def _free_weight(lum, surround, thr, anchor, floor):
    """The renderer's highlight weight of ``lum`` with ``surround`` as its opening."""
    K = cv._BRIGHT_KNEE
    w = np.clip((lum - (thr - K)) / (2.0 * K + 1e-12), 0, 1)
    w = w * w * (3 - 2 * w)
    if anchor is None:
        return w.astype(F4)
    return (w * (floor + (1 - floor) * np.clip((lum - surround) / anchor, 0, 1))).astype(F4)


def _area_window(a, shape, box):
    """``_layers._detection_depth(a)[box]`` for a plane larger than ``CUT_LONG_EDGE``,
    read from the full-size pixels under ``box`` only."""
    for axis in (0, 1):
        n, size = shape[axis], a.shape[0]
        edge = np.arange(box[axis].start, box[axis].stop + 1) * (size / n)
        i = np.minimum(edge.astype(int), size - 1)
        part = a[i[0]:i[-1] + 1]
        total = np.cumsum(np.concatenate((np.zeros_like(part[:1], "f8"), part)), axis=0)
        j = i - i[0]
        total = total[j] + (edge - i)[:, None] * part[j]
        a = (np.diff(total, axis=0) * (n / size)).T         # columns next, then back
    return a.astype(F4)


def _detection_window(a, box, shape, key, cache):
    """``_layers._detection_depth(a)[box]``; ``shape`` is that plane's shape.

    A plane larger than ``CUT_LONG_EDGE`` is read under ``box`` only. A smaller one
    has to be enlarged whole: that is done once per ``key`` and kept in ``cache``.
    """
    if max(a.shape) > L.CUT_LONG_EDGE:
        return _area_window(a, shape, box)
    if key not in cache:
        cache[key] = L._detection_depth(a.astype(F4, copy=False))
    return cache[key][box]


def _to_full(a, win, origin, frac):
    """The 2048 field ``a`` (its first pixel at ``origin``) at the full-size pixels of ``win``."""
    (sy, sx), (oy, ox) = win, origin
    y = (np.arange(sy.start, sy.stop) + .5) / frac - .5 - oy
    x = (np.arange(sx.start, sx.stop) + .5) / frac - .5 - ox
    return ndi.map_coordinates(a.astype(F4), np.meshgrid(y, x, indexing="ij"), order=1, mode="nearest")


def _judge(D, im, q, frac, light, edge, cache, reach=None, peak=OUT_PEAK):
    """The taken lights that stand on the edge of cut ``q``, judged and outlined at 2048.

    ``reach`` None: the lights that touch the subject (``TOUCH_PX``). A number: the
    wider window of the neighbour rule, lights up to ``reach - 2`` px off it.
    ``peak``: dimmer lights are left out.
    """
    mk = edge.mark
    shape = mk.shape
    r, near_px = (reach, reach) if reach else (REACH_PX, NEAR_PX)
    if frac == 1:
        l2 = light
    else:
        l2 = np.zeros(shape, bool)
        for box in ndi.find_objects(ndi.label(mk, _S8)[0]):
            l2[box] = _detection_window(light, box, shape, 'light', cache) > .25
    lab, _ = ndi.label(l2 & mk, _S8)
    out = []
    for i, box in enumerate(ndi.find_objects(lab)):
        win = tuple(slice(max(0, s.start - r), min(n, s.stop + r)) for s, n in zip(box, shape))
        m = lab[win] == i + 1
        wide = tuple(slice(max(0, s.start - near_px), min(n, s.stop + near_px)) for s, n in zip(win, shape))
        d_wide = D[wide] if frac == 1 else _detection_window(D, wide, shape, 'D', cache)
        inner = tuple(slice(s.start - w.start, s.stop - w.start) for s, w in zip(win, wide))
        near = ndi.maximum_filter(d_wide < q, 2 * near_px + 1)[inner]
        d = d_wide[inner]
        if not (m & near).any() or np.median(d[m]) < q:
            continue
        # ---- what is subject, what is background, and the outline between them
        if frac == 1:
            i2, free = im[win], ~light[win]
        else:
            i2 = np.stack([_detection_window(im[..., c], win, shape, c, cache) for c in range(3)], -1)
            free = ~(_detection_window(light, win, shape, 'light', cache) > .25)
        if not free.any():
            continue
        lo, hi = np.percentile(d[free], 2), np.percentile(d[free], 98)
        S, B = (d < lo + SIDE_D) & free, (d > hi - SIDE_D) & free
        if hi - lo < MIN_STEP_D or S.sum() < 10 or B.sum() < 10:
            continue
        col = np.sqrt(np.clip(i2, 0, 1))
        ds, db = _colour_dist(col, S), _colour_dist(col, B)
        lum = i2 @ L._LUMA
        away = ndi.distance_transform_edt(~m)
        use = (away > 1.5) & (away < (99 if reach else 9)) & free & (np.abs(ds - db) > .03)
        label = np.where(ds < db, 1., -1.)
        solid = ndi.binary_propagation(S & (ds < db), mask=(ds < db) & free)
        label[(label > 0) & ~solid] = -1
        if use.sum() < 20 or (label[use] > 0).sum() < 6 or (label[use] < 0).sum() < 6:
            continue
        if lum[m].max() < peak or away[solid].min() > (reach - 2 if reach else TOUCH_PX):
            continue
        f, acc = _outline(label, use)
        if acc < FIT_ACC or round(float((f[m] > .5).mean()), 2) > FIT_MAX_SUB:
            continue
        out.append(dict(id=i + 1, box=box, win=win, m=m, f=f, solid=solid, B=B, lum=lum, free=free, away=away,
                        touch=away[solid].min() <= TOUCH_PX,
                        s90=float(np.percentile(lum[S & solid], 90)), pk=float(lum[m].max()),
                        bl=float(np.median(lum[B])), fd=float(np.median(d[B]))))
    return out


def outline_step(D, im, bw, q, frac, thr, light, edge, P, a, df, bg, wb):
    """Carry the near layer's own outline through each taken light at cut ``q``.

    Lights on one clear edge get one measured curve (``_edge_curve``); the others
    each their own outline. ``D``, ``im``, ``bw`` and ``light`` are what ``peel``
    was given; ``P``, ``a``, ``df``, ``bg`` and ``wb`` are what it made, changed
    here in place. Returns the number of spots outlined.
    """
    from summicron.render import _edge_curve as C    # it imports this module

    shape = edge.mark.shape
    voted = edge.voted
    if voted is not None:       # these get their own outline, after everything else
        edge = edge._replace(mark=edge.mark & ~voted)
    cache: dict = {}            # planes of this peel enlarged to 2048
    js = _judge(D, im, q, frac, light, edge, cache)
    jobs, curved = [], set()
    for gr in C.groups(js):
        e = C.fit(gr, D, im, light, q, frac, shape, a, cache)
        if e is not None:
            jobs.append((gr, e))
            curved.update(j["id"] for j in gr)
    done = 0
    for j in js:
        if j["id"] not in curved:
            done += _own_outline(j, D, im, bw, q, frac, thr, light, edge, P, a, df, bg, wb)
    # the neighbour rule: a light close to the edge that does not touch it
    handled = {j["id"] for j in js}
    cache.pop("a", None)        # the own outlines have changed the near opacity
    far = [j for j in _judge(D, im, q, frac, light, edge, cache, C.FAR_REACH)
           if not j["touch"] and j["id"] not in handled
           and all(C.gap(j["box"], t["box"]) > C.JOIN for t in js)]
    for gr in C.groups(far):
        e = C.fit(gr, D, im, light, q, frac, shape, a, cache, far=True)
        if e is not None:
            jobs.append((gr, e))
    for gr, e in jobs:
        if C.paint(gr, e, D, im, bw, q, frac, thr, light, edge, P, a, df, bg, wb):
            done += len(gr)
        else:                       # no subject colour: the lights on the edge keep their own outline
            done += sum(_own_outline(j, D, im, bw, q, frac, thr, light, edge, P, a, df, bg, wb)
                        for j in gr if j["touch"])
    # the voted lights, however dim: their hole in the near opacity would show the
    # outline of the filtered depth, which they themselves had bent. One next to an
    # outlined light is left alone, so that nothing painted for that one moves.
    if voted is not None and voted.any():
        older = js + [j for gr, _ in jobs for j in gr]
        cache.pop("a", None)
        for j in _judge(D, im, q, frac, light, edge._replace(mark=voted), cache, peak=0):
            if all(C.gap(j["box"], t["box"]) > C.JOIN for t in older):
                done += _own_outline(j, D, im, bw, q, frac, thr, light, edge, P, a, df, bg, wb)
    return done


def _own_outline(j, D, im, bw, q, frac, thr, light, edge, P, a, df, bg, wb):
    """One light's own outline, painted over its window. Returns 1 if it was."""
    H, W = D.shape
    win, m, f, solid, B, free, lum = (j[k] for k in ("win", "m", "f", "solid", "B", "free", "lum"))
    away, s90, pk, bl, fd = (j[k] for k in ("away", "s90", "pk", "bl", "fd"))
    # ---- at full size (frac = 1: the same pixels)
    if frac != 1:
        fw = tuple(slice(int(np.ceil(s.start * frac)), min(n, int(s.stop * frac)))
                   for s, n in zip(win, (H, W)))
        origin = (win[0].start, win[1].start)
        fl = light[fw]
        m_ = fl & (_to_full(ndi.binary_dilation(m, _S8), fw, origin, frac) > .5)
        f = _to_full(f, fw, origin, frac) * frac
        solid = _to_full(solid, fw, origin, frac) > .5
        B = _to_full(B, fw, origin, frac) > .99
        m, free, lum, win = m_, ~fl, im[fw] @ L._LUMA, fw
        if not m.any():
            return 0
        away = ndi.distance_transform_edt(~m)
    z = ndi.binary_dilation(m, _S8, max(1, round(frac)))        # the light and its glow
    don = free & ~z & (away < 11 * frac)
    if don.sum() <= DONORS:
        return 0
    # a pixel this much brighter than the subject shows the light
    top = np.where((lum > 2.2 * s90) & (pk > 2 * s90), 1 - (lum - s90) / max(pk - s90, 1e-3), 1.)
    top = np.clip(top, 0, 1)                    # above 2048 a pixel can outshine the peak read there
    sm = np.clip((8 * frac - away) / (5 * frac), 0, 1)
    bgn = (~solid) & free & ~z                  # beside it: background loses its share of the near layer
    soft = ndi.gaussian_filter(np.where(solid, 1., 0.), .6 * frac)
    aw, Pw = a[win], P[win]
    na = np.where(bgn, np.minimum(aw, aw * (1 - sm) + sm * np.minimum(aw, soft)), aw)
    Pw = Pw * (na / np.maximum(aw, 1e-6))[..., None]
    # under the light the near layer continues as its own edge beside it: same distance to the outline
    fs = f / frac
    dy, dx = np.nonzero(don)
    zy, zx = np.nonzero(z)
    av = np.empty(len(zy), F4)
    Pv = np.empty((len(zy), 3), F4)
    fz, fdn = np.clip(fs[z], -3, 8), np.clip(fs[don], -3, 8)
    Pd, ad = Pw[don], na[don]
    for s0 in range(0, len(zy), 512):
        e = slice(s0, s0 + 512)
        cost = (((zy[e, None] - dy) ** 2 + (zx[e, None] - dx) ** 2) / frac ** 2
                + (12 * (fz[e, None] - fdn)) ** 2)
        nn = np.argpartition(cost, DONORS, 1)[:, :DONORS]
        av[e] = ad[nn].mean(1)
        Pv[e] = Pd[nn].mean(1)
    cap = np.where(fs[z] < -.7, 0, np.where(top[z] < 1, top[z], 1))
    g = np.minimum(av, cap) / np.maximum(av, 1e-6)
    na[z] = av * g
    Pw[z] = Pv * g[:, None]
    t = np.where(z, na, np.clip(fs + .5, 0, 1))
    a[win], P[win] = na, Pw
    # far layer: the photo wherever the outline leaves it visible
    vis = (z & (t < .5)) | (bgn & (na < .3))
    bgw, wbw = bg[win].copy(), wb[win].copy()
    bgw[vis] = im[win][vis]
    free_w = _free_weight(lum, bl, thr, edge.anchor, edge.floor)
    wbw[vis] = np.maximum(bw[win], free_w)[vis] * m[vis] + bw[win][vis] * ~m[vis]
    hid = z & (t >= .5)                         # under the subject: background, not light
    ok = B & ~z
    if ok.any():
        jy, jx = ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True)
        bgw[hid] = im[win][jy, jx][hid]
        wbw[hid] = 0
    bg[win], wb[win] = bgw, wbw
    dw = df[win]
    dw[vis | z] = np.where(dw[vis | z] > q, np.maximum(dw[vis | z], fd - .05), fd)
    df[win] = dw
    return 1
