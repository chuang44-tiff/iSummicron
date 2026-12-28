"""``edge_layers`` (0.6.0): depth-ordered edge layers (all engines).

Depth and photo colour only, no matte. The scene is cut in depth and
peeled near to far. Each surface is blurred as premultiplied colour + opacity
with the unmodified ray-traced PSFs (all radial bins and wedges; front-of-focus
pixels use the front block), then composited "over" the surfaces behind it.

``D`` is the signed offset from the focus in diopters: > 0 behind the focus,
< 0 in front of it, so a smaller ``D`` is a nearer pixel. Lengths marked "at
2048" scale with ``frac = long edge / 2048``.
"""
from __future__ import annotations

import re

import numpy as np
from scipy import ndimage as ndi

from summicron._strips import pmap as _map
from summicron._strips import strips as _rows
from summicron.render import convolve as cv

F4 = np.float32

CUT_LONG_EDGE = 2048    # cuts are always detected on the depth at this long edge
MAX_CUTS = 3            # general depth cuts; a third one separates a front object at no extra gather
FRONT_CUTS = 2          # extra cuts for near sides in front of focus, which lose the open vote
CUT_STEP_D = 0.20       # two flat samples this far apart are an occlusion step, not a slope
CUT_PAIR_PX = 8         # sample distance on the half-size map (16 px at 2048)
CUT_GRID_D = 0.025      # spacing of the candidate cut positions
CUT_MIN_VOTES = 60      # fewer pairs than max(this, long edge / 10) is noise
FRONT_MIN_VOTES = 30    # low bar for front objects, which are small
FRONT_SIDE_D = -0.1     # a near side nearer than this is in front of focus (the identity-snap knee)
FLAT_D = 0.10           # a window whose depth range is below this is locally flat
SOFT_GAP_D = 0.15       # sides closer than this are one smooth surface (floor, table), not an occluder
RAMP_D = 0.08           # half width of the opacity ramp where a cut crosses a smooth surface
SNAP_KNEE_D = 0.10      # identity snap: |D| below this keeps the sharp pixel
CLAIM_REACH_PX = 10     # how far (at 2048) the depth edge may move out to a colour edge
CLAIM_KEEP = 0.6        # evidence ratio: the rival edge / colour distance must be this much weaker
HOLE_GROW_PX = 2        # (at 2048) the hole a light leaves in the near opacity is this much wider than it
HOLE_SOFT_PX = 1.5      # (at 2048) ... with a Gaussian rim of this sigma
HOLE_SOLID = 0.85       # ... and a pixel this close to the near side's own depth (1) is subject: kept
HOLE_LIKE = 0.2         # the hole takes pixels this close to the surround's colour (sqrt RGB) in full,
HOLE_UNLIKE = 0.35      # ... and none that are this far: they are the subject's own edge
CLAIM_LIGHT_PX = 4      # (at 2048) a light's glow reaches this far: an edge there is no subject outline
# small leftovers of the near surface beside a claimed strip join it (px at 2048)
LEFT_NEXT_PX = 3        # a group this close to the claim is looked at
LEFT_FAR_PX = 6         # ... and joins only if all of it is this close to the near side or the claim
LEFT_SIDE = .4          # ... and its depth is this share of the local step from the near side, or less

LIGHT_PX = 31           # widest light spot (at 2048): the bright pass's own region size
LIGHT_STEP = 0.25       # linear luma a light stands above its surround, and at least twice it
LIGHT_EDGE = 0.05       # its soft edge, up to 2 px out
LIGHT_RING = 0.5        # three quarters of the ring around it stay below this share of its peak

_LUMA = np.array([.2126, .7152, .0722], F4)
# sqrt RGB -> (half brightness, red-green, blue-yellow): brightness counts less than hue
_OPP = np.array([[.17, 1.5, -.75], [.17, -1.5, -.75], [.17, 0, 1.5]], F4)


def _smooth(x, xp=np):
    x = xp.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _pad(y, p):
    return np.pad(y, ((p, p), (p, p)) + ((0, 0),) * (y.ndim - 2), mode="reflect")


# Same bytes for less time: window filters run in row strips on threads
# (scipy releases the GIL); sparse results are computed block by block.

_BLOCK = 256


def _filter(f, a, halo, *args):
    """``f(a, *args)`` for a filter reading ``halo`` px each side (not ``uniform_filter``: running sum)."""
    out = np.empty_like(a)

    def one(s):
        lo = max(0, s.start - halo)
        out[s] = f(a[lo:s.stop + halo], *args)[s.start - lo:s.stop - lo]

    _map(one, _rows(len(a)))
    return out


def _gauss(a, sigma):
    return _filter(ndi.gaussian_filter, a, int(4 * sigma + .5), sigma)


def _windows(mask, halo, reach):
    """``(block, window, block inside the window)`` for blocks with a True of ``mask`` within ``reach``."""
    h, w = mask.shape
    for y in range(0, h, _BLOCK):
        for x in range(0, w, _BLOCK):
            if mask[max(0, y - reach):y + _BLOCK + reach, max(0, x - reach):x + _BLOCK + reach].any():
                y0, x0 = max(0, y - halo), max(0, x - halo)
                yield ((slice(y, min(y + _BLOCK, h)), slice(x, min(x + _BLOCK, w))),
                       (slice(y0, y + _BLOCK + halo), slice(x0, x + _BLOCK + halo)),
                       (slice(y - y0, y - y0 + _BLOCK), slice(x - x0, x - x0 + _BLOCK)))


def _sparse(out, mask, halo, fn, reach=None):
    """Fill ``out`` with ``fn(window)`` in the blocks near ``mask``; ``fn`` reads ``halo`` px around a block."""
    def one(b):
        block, window, inside = b
        out[block] = fn(window)[inside]

    _map(one, _windows(mask, halo, halo if reach is None else reach))
    return out


def _take(a, idx):
    """``a[idx]`` for two full-frame index arrays."""
    out = np.empty(idx[0].shape + a.shape[2:], a.dtype)

    def one(s):
        out[s] = a[idx[0][s], idx[1][s]]

    _map(one, _rows(len(out)))
    return out


def _edt(core):
    return ndi.distance_transform_edt(~core, return_indices=True, return_distances=False)


def _nearest(core):
    """Index arrays of the nearest ``core`` pixel. Only the box around the other pixels
    (plus 1 px) is searched: every nearest pixel lies in it, so ties resolve the same."""
    rows, cols = np.nonzero(~core.all(1))[0], np.nonzero(~core.all(0))[0]
    h, w = core.shape
    if not len(rows):
        return tuple(np.indices(core.shape, sparse=False))
    y0, y1 = max(0, rows[0] - 1), min(h, rows[-1] + 2)
    x0, x1 = max(0, cols[0] - 1), min(w, cols[-1] + 2)
    if (y1 - y0, x1 - x0) == (h, w):
        return tuple(_edt(core))
    out = np.empty((2, h, w), np.int32)
    out[0] = np.arange(h)[:, None]
    out[1] = np.arange(w)
    part = _edt(core[y0:y1, x0:x1])
    part[0] += y0
    part[1] += x0
    out[:, y0:y1, x0:x1] = part
    return tuple(out)


def _nearest_values(a, core, where, halo):
    """``a`` at the nearest ``core`` pixel, for the pixels of ``where`` (frame order kept
    by writing into a plane). A window answers only when the found distance is within
    its margin; otherwise the margin doubles."""
    out = np.zeros_like(a)
    h, w = core.shape

    def one(b):
        block = b[0]
        yy, xx = np.nonzero(where[block])
        yy += block[0].start
        xx += block[1].start
        m = halo
        while True:
            y0, x0 = max(0, block[0].start - m), max(0, block[1].start - m)
            y1, x1 = min(h, block[0].stop + m), min(w, block[1].stop + m)
            whole = (y1 - y0, x1 - x0) == (h, w)
            win = core[y0:y1, x0:x1]
            if win.any():
                dist, (iy, ix) = ndi.distance_transform_edt(~win, return_indices=True)
                ly, lx = yy - y0, xx - x0
                if whole or dist[ly, lx].max() <= m:
                    out[yy, xx] = a[iy[ly, lx] + y0, ix[ly, lx] + x0]
                    return
            m *= 2

    _map(one, _windows(where, 0, 0))
    return out


class CpuOps:
    """The few layer operations that differ between CPU and GPU (MLX: ``_layers_mlx``).

    ``xp`` is the array module of the backend; ``array`` / ``host`` move a plane
    to it and back to numpy.
    """

    xp = np

    def array(self, a):
        return a

    def host(self, a):
        return a

    def release(self):
        pass

    def pixels(self, fn, *args):
        """``fn(xp, *args)`` for a per-pixel ``fn`` (array arguments share rows), in row strips."""
        def cut(s):
            return fn(np, *[a[s] if isinstance(a, np.ndarray) else a for a in args])

        out = [np.empty((len(args[0]), *o.shape[1:]), o.dtype) for o in cut(slice(0, 0))]

        def one(s):
            for whole, part in zip(out, cut(s)):
                whole[s] = part

        _map(one, _rows(len(args[0])))
        return out

    def sides(self, D, n, r, flat):
        """``D`` at the nearest donor of the near side ``n`` and of the far side."""
        return _map(lambda side: _take(D, _donor(side, r, flat)), [n, ~n])

    def donor(self, keep, r):
        return _donor(keep, r)

    def gauss(self, a, sigma):
        return _gauss(a, sigma)

    def box(self, f, size):
        """Window mean of the 0/1 float plane ``f``."""
        return ndi.uniform_filter(f, size)

    def surface(self, pma, D, nodes, front, take):
        """``(weights, focus term)`` of one tensor block: diopter tents over
        ``nodes`` with the identity snap folded into node 0, and ``pma`` times
        what the other nodes leave."""
        h, w = D.shape
        weights = np.zeros((len(nodes), h, w), F4)
        focus = np.empty_like(pma)

        def tents(s):
            d = D[s]
            x = np.minimum(np.maximum((-d if front else d).astype("f8"), 0), nodes[-1])
            snap = cv._tent_knee_alpha(x, SNAP_KNEE_D)
            lo, hi = x.min(), x.max()
            for j in range(1, len(nodes)):
                if hi <= nodes[j - 1] or (j + 1 < len(nodes) and lo >= nodes[j + 1]):
                    continue                        # no pixel of this strip in the tent
                ww = (x - nodes[j - 1]) / (nodes[j] - nodes[j - 1])
                if j + 1 < len(nodes):
                    np.minimum(ww, (nodes[j + 1] - x) / (nodes[j + 1] - nodes[j]), out=ww)
                weights[j][s] = np.clip(ww, 0, 1) * (1 - snap)
            focus[s] = pma[s] * (take[s].astype(F4) - weights[:, s].sum(0))[..., None]

        _map(tents, _rows(h))
        return weights, focus


CPU = CpuOps()


def _source(pma, bw, p, gain):
    """The gather's source: ``pma`` reflect-padded by ``p`` (``_pad``), its colour
    times the L1 highlight gain of ``bw``. Built in row strips."""
    h, w = bw.shape
    if p >= min(h, w):
        src = _pad(pma, p)
        src[..., :3] *= (1 + (gain - 1) * _pad(bw, p))[..., None]
        return src
    src = np.empty((h + 2 * p, w + 2 * p, pma.shape[2]), pma.dtype)

    def one(s):
        rows = src[p + s.start:p + s.stop]
        mid = rows[:, p:p + w]
        mid[...] = pma[s]
        mid[..., :3] *= (1 + (gain - 1) * bw[s])[..., None]
        rows[:, :p] = mid[:, p:0:-1]
        rows[:, p + w:] = mid[:, -2:-p - 2:-1]

    _map(one, _rows(h))
    src[:p] = src[2 * p:p:-1]
    src[p + h:] = src[p + h - 2:h - 2:-1]
    return src


def _area_rows(a, n):
    """Area average of the rows of ``a`` down to ``n`` rows."""
    edge = np.arange(n + 1) * (len(a) / n)
    i = np.minimum(edge.astype(int), len(a) - 1)
    total = np.cumsum(np.concatenate((np.zeros_like(a[:1], "f8"), a)), axis=0)
    out = total[i] + (edge - i)[:, None] * a[i]         # integral of a up to each edge
    return np.diff(out, axis=0) * (n / len(a))


def _detection_depth(D):
    """``D`` at ``CUT_LONG_EDGE``: area average down, linear up, unchanged at that size.

    The flatness window of ``find_cuts`` is in pixels, so other sizes would find other cuts.
    """
    long = max(D.shape)
    if long == CUT_LONG_EDGE:
        return D
    h, w = (max(1, round(s * CUT_LONG_EDGE / long)) for s in D.shape)
    if long > CUT_LONG_EDGE:
        return _area_rows(_area_rows(D, h).T, w).T.astype(F4)
    return ndi.zoom(D, (h / D.shape[0], w / D.shape[1]), order=1, mode="nearest", grid_mode=True)


def find_cuts(D, max_cuts=MAX_CUTS, front_cuts=FRONT_CUTS):
    """Depths (ascending, diopters) at which to cut the scene; ``[]`` = no step.

    Pairs of locally flat samples that differ by ``CUT_STEP_D`` vote for a cut
    between them. Afterwards, pairs whose near side is in front of focus and
    that no cut separates yet vote again, on their own and against the low bar.
    Detection only runs on ``D`` resized to ``CUT_LONG_EDGE``; the peel keeps ``D``.
    """
    D = _detection_depth(D)
    sub = D[::2, ::2]
    r = CUT_PAIR_PX
    fine = ndi.maximum_filter(sub, 3) - ndi.minimum_filter(sub, 3) < FLAT_D
    pairs = []
    for v, ok in [(sub, fine), (sub.T, fine.T)]:
        a, b = v[:-r], v[r:]
        m = ok[:-r] & ok[r:] & (np.abs(b - a) >= CUT_STEP_D)
        pairs.append(np.stack((np.minimum(a[m], b[m]), np.maximum(a[m], b[m]))))
    lo, hi = np.concatenate(pairs, axis=1)

    def best(lo, hi):
        vote = np.arange(np.floor(lo.min() / CUT_GRID_D), np.ceil(hi.max() / CUT_GRID_D) + 1) * CUT_GRID_D
        count = np.array([np.maximum(0, 1 - np.abs(2 * q - (hi + lo)) / (hi - lo)).sum() for q in vote])
        return float(vote[count.argmax()]), count.max()

    result = []
    primary = 0.0
    for _ in range(max_cuts):
        if not len(lo):
            break
        q, n = best(lo, hi)
        if n < max(CUT_MIN_VOTES, CUT_LONG_EDGE / 10):
            break
        # a cut farther than the first also needs a third of the previous count
        if result and q > result[0] and n < primary / 3:
            break
        primary = n
        result.append(q)
        keep = (lo > q) | (hi < q)
        lo, hi = lo[keep], hi[keep]
    front = lo < FRONT_SIDE_D
    lo, hi = lo[front], hi[front]
    for _ in range(front_cuts):
        if not len(lo):
            break
        q, n = best(lo, hi)
        if n < FRONT_MIN_VOTES:
            break
        result.append(q)
        keep = (lo > q) | (hi < q)
        lo, hi = lo[keep], hi[keep]
    return sorted(result)


def _core(keep, r, flat=None):
    """The eroded side ``keep``. With ``flat``, pixels on the depth ramp beside the
    cut (not locally flat and less than ``3 r`` inside) are not donors, so a surface
    takes its depth from its own flat part.
    """
    core = _filter(ndi.minimum_filter, keep, r, 2 * r + 1)
    if flat is not None:
        c2 = core & (flat | _filter(ndi.minimum_filter, keep, 3 * r, 6 * r + 1))
        if c2.any():
            core = c2
    if not core.any():
        core = keep
    return core


def _donor(keep, r, flat=None):
    """Index arrays of the nearest pixel of the eroded side ``keep`` (see ``_core``)."""
    if not keep.any():          # nothing on this side: every pixel is its own donor
        return tuple(np.indices(keep.shape))
    return _nearest(_core(keep, r, flat))


def _is_flat(D, r):
    def flat(y):
        return ndi.maximum_filter(y, 2 * r + 1) - ndi.minimum_filter(y, 2 * r + 1) < FLAT_D

    out = np.empty(D.shape, bool)

    def one(s):
        lo = max(0, s.start - r)
        out[s] = flat(D[lo:s.stop + r])[s.start - lo:s.stop - lo]

    _map(one, _rows(len(D)))
    return out


def _join_leftovers(D, n, claimed, q, light=None):
    """``claimed`` plus the small leftovers of the near surface beside it.

    ``claim_strip`` can leave islands of a surface whose depth slides across the
    cut ``q``; ``peel``'s rim round the claim would then paint background over
    them. A far group within ``CUT_STEP_D`` of the cut, next to the claim, small
    enough to lie within ``LEFT_FAR_PX`` of the near side and at its depth,
    joins; then its neighbours are looked at. Each group is judged once.
    """
    if not claimed.any():
        return claimed
    left = ~n & ~claimed & (D < q + CUT_STEP_D)
    if light is not None:
        left &= ~light
    lab, k = ndi.label(left)
    boxes = ndi.find_objects(lab)
    pad = 2 * LEFT_FAR_PX + 2
    seen = np.zeros(k + 1, bool)
    out, new = claimed.copy(), claimed
    while True:
        ids = np.unique(lab[ndi.binary_dilation(new, np.ones((3, 3)), iterations=LEFT_NEXT_PX) & left])
        ids = ids[~seen[ids]]
        if not len(ids):
            return out
        seen[ids] = True
        new = np.zeros_like(out)
        for i in ids:
            win = tuple(slice(max(0, s.start - pad), s.stop + pad) for s in boxes[i - 1])
            group, near, d = lab[win] == i, n[win], D[win]
            if not near.any():
                continue
            if ndi.distance_transform_edt(~(near | claimed[win]))[group].max() > LEFT_FAR_PX:
                continue
            lo, hi = float(np.percentile(d[near], 10)), float(np.percentile(d[~near], 90))
            if hi - lo > CUT_STEP_D and (float(np.median(d[group])) - lo) / (hi - lo) < LEFT_SIDE:
                new[win] |= group
        out |= new


def _claim(D, n, im, frac, reach=CLAIM_REACH_PX, keep=CLAIM_KEEP, light=None, q=None):
    """Mask of the far pixels that join the near side ``n``.

    The depth edge can lie a few px inside the subject, and the strip of subject
    left outside then smears into the background. From every pixel of the depth
    edge look outward along the normal for the strongest colour edge. The
    outline moves there only on clear evidence: that edge is strong, the depth
    edge lies on no comparable colour edge, and everything in between still
    looks like the near side. The shift is averaged along the outline. A way out
    that reaches a ``light`` is no evidence: the edge it finds is the glow's rim,
    and the dark strip before it would be taken for the subject.

    ``q``, the cut: the leftovers beside the strip join it (``_join_leftovers``);
    None: they stay.
    """
    none = np.zeros(n.shape, bool)
    R = max(3, round(reach * frac))
    h, w = n.shape
    edge = n & _filter(ndi.binary_dilation, ~n, 1)
    by, bx = np.nonzero(edge)
    if not len(by):
        return none

    def at_edge(v, sigma, reach=0):     # the Gaussian of ``v``, valid on the outline (+- reach)
        return _sparse(np.zeros_like(v), edge, int(4 * sigma + .5),
                       lambda win: ndi.gaussian_filter(v[win], sigma), reach=reach)

    s = at_edge(n.astype(F4), 2.5 * frac, reach=1)             # outward normal of the smoothed outline
    gy = s[np.maximum(by - 1, 0), bx] - s[np.minimum(by + 1, h - 1), bx]
    gx = s[by, np.maximum(bx - 1, 0)] - s[by, np.minimum(bx + 1, w - 1)]
    ln = np.maximum(np.hypot(gy, gx), 1e-6)
    gy /= ln
    gx /= ln
    k = np.arange(-4, R + 5)                                    # position 0 = last near pixel
    py = np.clip(np.rint(by[:, None] + gy[:, None] * k), 0, h - 1).astype(int)
    px = np.clip(np.rint(bx[:, None] + gx[:, None] * k), 0, w - 1).astype(int)
    raw = np.sqrt(np.clip(im[py, px], 0, 1))                    # display-like
    c = raw @ _OPP                                              # (points, positions, 3)
    d = D[py, px]
    step = d[:, 6:].max(1) - d[:, :5].min(1)
    cs = np.cumsum(np.concatenate((np.zeros_like(c[:, :1]), c), 1), 1)

    def mean(a, b):                                             # positions index a .. b-1
        return (cs[:, b] - cs[:, a]) / (b - a)

    F = mean(2, 5)                                              # near-side colour, positions -2 .. 0
    e = np.stack([np.linalg.norm(mean(i + 6, i + 8) - mean(i + 3, i + 5), axis=-1)
                  for i in range(R + 1)], 1)                    # colour edge at position i (+-1 px wide)
    g = e[:, 3:].argmax(1) + 3
    top = np.take_along_axis(e, g[:, None], 1)[:, 0]
    pt = np.arange(len(by))

    def run(a, b):
        return (cs[pt, b] - cs[pt, a]) / (b - a)[:, None]

    S = run(np.full(len(by), 5), g + 4)                         # the strip's colour
    B = run(g + 6, g + 8)                                       # the colour just beyond the new edge
    sf = np.linalg.norm(S - F, axis=-1)
    sb = np.linalg.norm(S - B, axis=-1)
    fb = np.linalg.norm(F - B, axis=-1)
    ok = (top > .08) & (e[:, :2].max(1) < keep * top) & (sf < keep * sb) & (fb > sf) & (step > .15)
    # brightness counts here: no visible step at the depth edge, and the strip about as bright as the subject
    here = np.max([np.linalg.norm(raw[:, i + 5:i + 7].mean(1) - raw[:, i + 3:i + 5].mean(1), axis=-1)
                   for i in range(3)], 0)
    ok &= (here < .15) & (np.abs(S[:, 0] - F[:, 0]) < .08)
    ok &= (n[py[:, 5:], px[:, 5:]].sum(1) == 0)                 # the way out must not run into the near side again
    if light is not None and light.any():
        glow = _sparse(light.copy(), light, CLAIM_LIGHT_PX,
                       lambda win: ndi.binary_dilation(light[win], iterations=max(1, round(CLAIM_LIGHT_PX * frac))))
        ok &= ~glow[py[:, 5:], px[:, 5:]].any(1)
    if not ok.any():
        return none

    def sm(v, r=4):
        return at_edge(v, r * frac)[by, bx]

    stay = ~ok & ((e[:, :2].max(1) > .08) | (here > .15))       # a colour edge right here votes for no shift
    A = np.zeros((3, h, w), F4)
    A[0, by, bx] = 1
    A[1, by, bx] = ok | stay
    A[2, by, bx] = ok * g
    cnt, vote, shift = sm(A[0]), sm(A[1]), sm(A[2])
    A[1] = 0
    A[1, by, bx] = ok
    agree = sm(A[1], 8) > .42 * sm(A[0], 8)                     # two fifths of the outline nearby want to move
    move = np.zeros((h, w), F4)
    move[by, bx] = np.where((vote > .25 * cnt) & agree, shift / np.maximum(vote, 1e-6), 0)
    # only pixels within the largest shift of a moving outline pixel can join: search there
    margin = int(np.ceil(move.max() + .25)) + 1

    def join(win):
        nn = n[win]
        if not nn.any():
            return np.zeros(nn.shape, bool)
        dist, near = ndi.distance_transform_edt(~nn, return_indices=True)
        return ~nn & (dist <= move[win][tuple(near)] + .25)

    claimed = _sparse(none, move > 0, margin, join)
    return claimed if q is None else _join_leftovers(D, n, claimed, q, light)


def claim_strip(D, n, im, frac, reach=CLAIM_REACH_PX, keep=CLAIM_KEEP, light=None, q=None):
    """``_claim`` decided on the image at ``CUT_LONG_EDGE`` and applied at full size.

    Its colour windows and offsets are pixel lengths, so at other sizes it finds
    other strips. At ``CUT_LONG_EDGE`` (``frac`` 1, as ``peel`` passes it there)
    this is ``_claim`` itself.
    """
    if frac == 1:
        return _claim(D, n, im, frac, reach, keep, light, q)
    n2 = _detection_depth(n.astype(F4)) >= .5
    im2 = np.stack([_detection_depth(im[..., c]) for c in range(3)], -1)
    c2 = _claim(_detection_depth(D), n2, im2, 1.0, reach, keep,
                None if light is None else _detection_depth(light.astype(F4)) >= .5, q)
    if not c2.any():
        return np.zeros(n.shape, bool)

    def up(a):
        return ndi.zoom(a.astype(F4), (D.shape[0] / a.shape[0], D.shape[1] / a.shape[1]),
                        order=1, mode="nearest", grid_mode=True)

    # inside the near side's outline at 2048, and only beside a claimed strip
    return ~n & (up(ndi.binary_dilation(c2)) > 0) & (up(n2 | c2) > .5)


def _light_spots(D, lum, bright):
    """``(mask, depth)`` of the light spots of a ``CUT_LONG_EDGE`` image (see ``_lights``);
    ``depth`` is where a light takes its farther part's depth, else -1e9."""
    none = np.zeros(D.shape, bool)
    depth = np.full(D.shape, -1e9, F4)
    if not bright.any():
        return none, depth
    k, g, pad = LIGHT_PX, 2, 3                  # opening, soft edge, ring (px at 2048)

    def rise(win):                              # the luma above its opening
        y = lum[win]
        return y - ndi.grey_opening(y, size=k)

    core = _sparse(none.copy(), bright, k + g, lambda win: bright[win] & (rise(win) > LIGHT_STEP))
    if not core.any():
        return none, depth
    spot = _sparse(none.copy(), core, k + g,
                   lambda win: ndi.binary_dilation(core[win], iterations=g)
                   & (core[win] | (rise(win) > LIGHT_EDGE)))
    lab, _ = ndi.label(spot, np.ones((3, 3)))
    for i, box in enumerate(ndi.find_objects(lab)):
        win = tuple(slice(max(0, b.start - pad), b.stop + pad) for b in box)
        one = lab[win] == i + 1
        d = D[win][one]
        far = np.median(d)
        y = lum[win]
        ring = ndi.maximum_filter(one, 2 * pad + 1) & ~one
        if (max(box[0].stop - box[0].start, box[1].stop - box[1].start) > k + 2 * g  # a long rim of light
                or (ring.any() and np.percentile(y[ring], 75) > LIGHT_RING * y[one].max())
                # mostly the nearer thing (in front of the edge or on it): left alone
                or (d.max() - d.min() > SOFT_GAP_D and far - d.min() < d.max() - far)):
            spot[win][one] = False
        elif far - d.min() > SOFT_GAP_D:
            depth[win][one] = far
    return spot, depth


def _takes(own, far, cuts):
    """Where a light's pixel of depth ``own`` takes the depth ``far``: it is farther, and no cut lies
    beyond both. A move inside a near surface would only lower its opacity at the cut behind it."""
    band = np.searchsorted(cuts, far, side="right")
    return (far > own) & ((band > np.searchsorted(cuts, own, side="right")) | (band == len(cuts)))


def _lights(D, im, bw, frac, cuts=()):
    """``(mask, D)``: the small light spots of ``im``, and ``D`` with each light at one depth.

    A light is not background to fill with, so the mask is never a donor: the
    nearest-pixel fill would repeat it along the hidden area. The depth ramp
    beside an occluder can also run across a light, which would leave that side
    sharp; a light whose larger part is clearly farther takes that depth.

    A light has highlight weight ``bw``, stands above an opening of the luma at
    ``LIGHT_PX``, is no wider than that and is dark around; wide bright areas and
    bright background showing through a gap stay donors. A spot whose larger
    part is nearer (an earring, a lamp before a wall) is left as it is. Decided
    at ``CUT_LONG_EDGE`` and applied at full size, like the cuts and ``claim_strip``.
    A depth is moved only as ``cuts`` allow (``_takes``).
    """
    lum = np.empty(D.shape, F4)

    def luma(x):
        lum[x] = im[x] @ _LUMA

    _map(luma, _rows(len(D)))
    if frac == 1:
        spot, depth = _light_spots(D, lum, bw > 0)
    else:
        bright = bw > 0
        if not bright.any():
            return bright, D
        small = [None, None, None]
        planes = (D, lum, bright.astype(F4))

        def down(x):
            for c in range(*x.indices(3)):
                small[c] = _detection_depth(planes[c])

        _map(down, [slice(0, 1), slice(1, 2), slice(2, 3)])
        spot, depth = _light_spots(small[0], small[1], small[2] >= .5)
        return _upsample_lights(D, spot, depth, cuts)
    move = spot & _takes(D, depth, cuts)
    return spot, np.where(move, depth, D).astype(D.dtype) if move.any() else D


def _upsample_lights(D, spot, depth, cuts=()):
    """``_light_spots`` at the size of ``D``: each spot's mask interpolated inside its own box."""
    out, mask = D, np.zeros(D.shape, bool)
    (H, W), (h, w) = D.shape, spot.shape
    near = ndi.maximum_filter(depth, 3)             # a spot's depth reaches its interpolated rim

    def axis(a, b, n, m):                           # full-size span of the coarse span a..b
        i = np.arange(max(0, int((a - 1) * n / m)), min(n, int(np.ceil((b + 1) * n / m))))
        x = np.clip((i + .5) * m / n - .5, 0, m - 1)
        lo = x.astype(int)
        return (slice(i[0], i[-1] + 1), lo, np.minimum(lo + 1, m - 1), (x - lo).astype(F4),
                ((i + .5) * m / n).astype(int))

    for box in ndi.find_objects(ndi.label(spot, np.ones((3, 3)))[0]):
        ry, y0, y1, fy, ny = axis(box[0].start, box[0].stop, H, h)
        rx, x0, x1, fx, nx = axis(box[1].start, box[1].stop, W, w)
        top, bot = (spot[np.ix_(y, x0)] * (1 - fx) + spot[np.ix_(y, x1)] * fx for y in (y0, y1))
        hit = top * (1 - fy[:, None]) + bot * fy[:, None] > .25
        mask[ry, rx] |= hit
        far = near[np.ix_(ny, nx)]
        move = hit & _takes(D[ry, rx], far, cuts)
        if move.any():
            if out is D:
                out = D.copy()
            out[ry, rx][move] = far[move]
    return mask, out


def _light_hole(light, im, frac, near_side=None, surface=None):
    """How far each pixel's near opacity is given up to a light, 0 to 1.

    The depth ramp beside an occluder would draw sharp background over part of a
    light's disc. So the hole is a little wider than the light, with a soft rim,
    but only over pixels coloured like the light's own surround: an edge of the
    subject that touches a light keeps its opacity. A light with no ``near_side``
    pixel in its window has no opacity to give up and is skipped.

    ``surface`` is the near surface itself. The far layer does not show a light's
    pixel there, so that pixel is never holed, and a light that has any such
    pixel opens no hole at all.
    """
    hole = np.zeros(light.shape, F4)
    grow, far = max(1, round(HOLE_GROW_PX * frac)), int(8 * frac) + 1
    near = max(1, round(2 * frac))
    for box in ndi.find_objects(ndi.label(light, np.ones((3, 3)))[0]):
        win = tuple(slice(max(0, b.start - far), b.stop + far) for b in box)
        if near_side is not None and not near_side[win].any():
            continue
        one = ndi.binary_propagation(light[win] & _inside(light[win].shape, box, win),
                                     mask=light[win], structure=np.ones((3, 3)))
        if surface is not None and surface[win][one].any():
            continue
        rim = ndi.gaussian_filter(ndi.binary_dilation(one, iterations=grow).astype(F4), HOLE_SOFT_PX * frac)
        rim = np.minimum(1, 2 * rim)
        dist = ndi.distance_transform_edt(~one)
        ring = (dist > near) & (dist < far) & ~light[win]
        if ring.any():
            c = np.sqrt(np.clip(im[win], 0, 1))
            off = np.linalg.norm(c - np.median(c[ring], 0), axis=-1)
            unlike = 1 - _smooth((HOLE_UNLIKE - off) / (HOLE_UNLIKE - HOLE_LIKE))
            # a thin arc of another colour is the glow's own rim, not a subject edge
            rim *= 1 - ndi.grey_opening(unlike, size=2 * max(1, round(3 * frac)) + 1)
        rim[one] = 1
        np.maximum(hole[win], rim, out=hole[win])
    if surface is not None:
        hole[light & surface] = 0
    return hole


def _inside(shape, box, win):
    out = np.zeros(shape, bool)
    out[tuple(slice(b.start - w.start, b.stop - w.start) for b, w in zip(box, win))] = True
    return out


def peel(D, im, bw, q, frac, thr, stats, ops=CPU, light=None, edge=None):
    """Split the remaining scene at depth ``q``.

    Returns ``(P, a, dn, bw)`` for the near surface (premultiplied colour,
    opacity, its own depth, bright weight) and ``(D, im, bw)`` of the rest,
    with what the near surface hides filled from the nearest visible far pixel.
    ``light`` is the render's ``_lights`` mask (``D`` then already carries its
    depths); hidden pixels are cleared from it in place. ``edge`` is the taken
    lights of ``_edge_lights.lights``, or None.
    """
    if light is None:
        light, D = _lights(D, im, bw, frac, (q,))
    if edge is not None:
        from summicron.render import _edge_lights

        D_in, light_in = D, light.copy()        # both are changed below
    n = D < q
    moved = 0
    rim = flat = None
    c = claim_strip(D, n, im, frac, light=light, q=q) & ~light          # a light's own rim is no subject outline
    stats["claimed_px"] = int(c.sum())
    r = max(2, round(6 * frac))
    if c.any():
        core = _core(n, r, _is_flat(D, r))      # of the depth side, before the strip joins
        n = n | c
        # mixed pixels just outside: filled, never shown
        rim = _sparse(np.zeros_like(c), c, 2,
                      lambda win: ndi.binary_dilation(c[win], iterations=2)) & ~n & ~light
        # the old depth ramp beside the strip is now inside the subject: it takes the subject's own depth
        zone = _sparse(np.zeros_like(c), c, r, lambda win: ndi.maximum_filter(c[win], 2 * r + 1))
        take = n & zone & ~light
        near_D = _nearest_values(D, core, take, 8 * r)
        D = np.where(take, np.minimum(D, near_D), D)
        moved = _sparse(np.zeros_like(im[..., 0]), zone, int(6 * frac + .5),
                        lambda win: ndi.gaussian_filter(zone[win].astype(F4), 1.5 * frac))
        del core, near_D, take, zone
    flat = _is_flat(D, r)
    dn, df = ops.sides(D, n, r, flat)
    # depth-only edge, softened over mixed windows where there is a real step
    f = n.astype(F4)
    a = ops.gauss(f, .65 * frac)
    p = ops.box(f, 2 * r + 1)
    f = flat = None

    if edge is None:
        hole = _light_hole(light, im, frac, D < q + RAMP_D, n)
    else:
        hole = _edge_lights.light_hole(light, im, frac, D < q + RAMP_D, n, edge)

    def mix(xp, D, n, im, a, p, dn, df, mv, hole):
        gap = df - dn
        b = xp.clip((df - D) / xp.maximum(SOFT_GAP_D, gap), 0, 1)
        real = _smooth((gap - SOFT_GAP_D) / .15, xp)
        edge = a + real * _smooth(5 * xp.minimum(p, 1 - p), xp) * (1 - mv) * (b - a)
        # where the cut crosses a smooth surface there is no occluder: opacity ramps and the far surface
        # keeps the real photo under it, so a light lying on the cut line keeps its whole disc
        soft = 1 - real
        v = edge + soft * (_smooth((q + RAMP_D - D) / (2 * RAMP_D), xp) - edge)
        # a light beyond the cut is no part of the near surface: no share of it is drawn there or filled over
        # across a real step only; solid subject (at the near side's own depth) keeps its opacity
        keep = 1 - hole * (soft < 1) * (1 - _smooth((b - HOLE_SOLID) / (1 - HOLE_SOLID), xp))
        v, edge = v * keep, edge * keep
        P = im * v[..., None]                               # measured colour at mixed pixels (no unmixing)
        # the rest of the scene: keep what is visible, fill what the near surface hides
        # hidden is what an edge covers: the cut's own opacity ramp (up to RAMP_D past a cut, with no
        # occluder near) does not make a visible pixel unknown
        known = ((xp.minimum(v, edge) <= .02) & xp.logical_not(n)) | (soft > .5)
        # well inside the near side (the whole window is near) only the ramp can lower the opacity:
        # such a pixel shows through itself, not through a fill
        own = (p > .999) & (v < .98)
        return v, P, known, own

    a, P, known, own = ops.pixels(mix, D, n, im, a, p, dn, df, moved, hole)
    dn, = ops.pixels(lambda xp, p, v, g: (xp.where(p == 1, v, g),), p, dn, ops.gauss(dn, 1.8 * frac))
    df, = ops.pixels(lambda xp, p, v, g: (xp.where(p == 0, v, g),), p, df, ops.gauss(df, 1.8 * frac))
    p = None
    P, a, dn, df = (ops.host(x) for x in (P, a, dn, df))
    known, own = ops.host(known), ops.host(own)
    if rim is not None:
        known = known & ~rim
    # a light beyond the cut is shown by the far layer as photographed, whatever share of it the near
    # surface keeps: what the hole or the edge takes from the near opacity is never lost
    known = known | (light & ~n)
    if not known.any():
        known = ~n
    donors = known & ~light
    bk = ops.donor(donors if donors.any() else known, max(1, round(2 * frac)))
    ops.release()
    hidden = ~known & ~own                                  # ``own`` is never a donor
    bg = im.copy()                                          # only the hidden pixels change
    fill = im[bk[0][hidden], bk[1][hidden]]
    wb = np.where(hidden, 0, bw).astype(F4)                 # invented pixels never get highlight gain
    if thr > 0:
        fill /= np.maximum(1, (fill @ _LUMA)[..., None] / float(thr))  # ... nor exceed the highlight threshold
    bg[hidden] = fill
    stats["filled_px"] = int(hidden.sum())
    light &= ~hidden                                        # what lies there now is no light
    if edge is not None:
        stats["edge_outlined"] = _edge_lights.outline_step(
            D_in, im, bw, q, frac, thr, light_in, edge, P, a, df, bg, wb)
    return (P, a, dn, bw), (df, bg, wb)


def blur_surface(P, a, D, bw, *, tensor, radial_frac_map, r_centers, wedge_idx,
                 pix_scale, gain, cancel=None, on_progress=None, gather=None, ops=CPU):
    """Blur one surface with the tensor's own PSFs.

    ``P`` = premultiplied colour (H, W, 3); ``a`` = opacity, or None for the
    opaque last surface; ``D`` = its depth. Returns (H, W, 4), or (H, W, 3)
    when ``a`` is None. The back and the front block each run one gather
    (``gather``: the tiled one by default, or the gpu or reference adapter); the focus delta
    carries ``|D| < SNAP_KNEE_D`` sharp.
    """
    if a is not None:
        pma = np.empty((*D.shape, 4), F4)

        def stack(s):
            pma[s][..., :3] = P[s]
            pma[s][..., 3] = a[s]

        _map(stack, _rows(len(D)))
    else:
        pma = P
    if gather is None:
        from summicron.render._engine_tiled import tiled_layered_gather as gather
    h, w = D.shape
    complete = np.zeros_like(pma)
    for front in (False, True):
        take = (D < 0) if front else (D >= 0)
        if not take.any():
            continue
        if front:
            k0 = tensor["front"]["kernels"]
            K0 = k0.shape[-1]
            kernels = np.empty((k0.shape[0], k0.shape[1] + 1, K0, K0), F4)
            kernels[:, 1:] = k0
            kernels[:, 0] = cv._make_delta(K0)          # the focus delta in front of the front nodes
            nodes = np.r_[0., tensor["front"]["signed_diopters"]]
        else:
            kernels = tensor["kernels"]
            K0 = kernels.shape[-1]
            od = np.asarray(tensor["object_distances_m"], float)
            nodes = 1 / od[0] - 1 / od
        if not all(cv._strict_delta_raw(k) for k in kernels[:, 0]):
            raise RuntimeError("Gate FAIL: the tensor's focus node is not a delta")
        # signed diopter tents, with the focus snap folded into the (identity) node 0
        weights, focus = ops.surface(pma, D, nodes, front, take)
        complete += focus
        focus = None
        ops.release()
        if not weights.any():
            continue
        K = max(3, int(round(K0 * pix_scale)) | 1) if pix_scale < 0.95 else K0
        pp = K // 2
        src = _source(pma, bw, pp, gain)                    # L1 highlight gain folded into the source
        no_bright = np.broadcast_to(F4(0), src.shape[:2] + (3,))
        out = gather(
            depth_m=D, slab_w=weights, img_lin=pma, img_padded=src, img_diffuse_padded=src,
            img_bright_padded=no_bright, kernels=kernels, defocus_ratios=nodes,
            radial_frac_map=radial_frac_map, r_centers=r_centers, wedge_idx=wedge_idx,
            kH=K0, kW=K0, pad=pp, pix_scale=pix_scale, scaled_ksize=K, H=h, W=w,
            on_progress=on_progress, cancel=cancel, emit_log=False, bright_stamp_gain=gain,
            box_parity="odd", _skip_holes=True, exact_empty_skip=True,
            active_slab_cap=len(nodes),             # every node may be active: no warning
        )[0]
        complete += out
        out = src = weights = None
    return complete


_SLAB_LINE = re.compile(r"\s*Slab (\d+)/(\d+)$")


class _Progress:
    """One rising ``Slab done/total`` over all the gathers of a layered render.

    Each gather counts its own slabs from 1; ``expected`` holds the slabs each
    surface should run, worked out from the depth map before the first one.
    """

    def __init__(self, emit, expected):
        self.emit, self.ends = emit, np.cumsum(expected)
        self.total = int(self.ends[-1])
        self.surface = self.start = self.done = self.k = self.n = 0

    def __call__(self, line):
        m = _SLAB_LINE.match(line)
        if not m:
            self.emit(line)
            return
        k, n = int(m[1]), int(m[2])
        if n > 1:                           # the gpu's extra one-slab gathers add nothing
            if k <= self.k:                 # the next gather of this surface
                self.start += self.n
            self.k, self.n = k, n
            self.done = max(self.done, min(self.start + k, int(self.ends[self.surface])))
        self._say()

    def next_surface(self):
        """The surface is finished, with all its expected slabs or without some."""
        before, self.done = self.done, int(self.ends[self.surface])
        self.start, self.k, self.n = self.done, 0, 0
        self.surface += 1
        if self.done != before:
            self._say()

    def _say(self):
        if self.total:
            self.emit(f"  Slab {self.done}/{self.total}")


def _expected_slabs(D, cuts, tensor, gather):
    """Slabs each surface runs: a back and/or a front gather, by the depths in its band."""
    back = tensor["kernels"].shape[1]
    edges = [-np.inf, *cuts, np.inf]
    out = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        # the reference engine runs colour and opacity apart; the last surface has no opacity
        runs = getattr(gather, "runs_with_opacity", 1) if i < len(cuts) else 1
        band = D[(D >= lo) & (D < hi)]
        slabs = back if (band > 1e-3).any() else 0
        if (band < -1e-3).any():
            slabs += tensor["front"]["kernels"].shape[1] + 1
        out.append(runs * slabs)
    return out


def render_layered(img_lin, D, cuts, *, bright_weight, bright_thresh, gain, tensor,
                   radial_frac_map, r_centers, wedge_idx, pix_scale,
                   cancel=None, on_progress=None, gather=None, ops=CPU,
                   edge_lights=False, bright_anchor=None, bright_floor=0.1, raw_D=None):
    """Peel ``img_lin`` at ``cuts`` near to far, blur each surface and composite.

    Returns ``(linear (H, W, 3), per-layer stats)``. ``bright_weight`` is the
    renderer's own bright-pass weight on the unpadded frame. ``edge_lights``
    (``_edge_lights``) uses that pass's ``bright_anchor`` and ``bright_floor``,
    and ``raw_D``, the unfiltered ``D`` at ``CUT_LONG_EDGE`` (or None).
    """
    from summicron.render._front import _release_freed_memory
    from summicron.render.api import CancelledError

    def check():
        if cancel is not None and cancel.is_set():
            raise CancelledError("render cancelled between depth layers")

    frac = max(D.shape) / 2048
    D_photo = D
    light, D = _lights(D, img_lin, bright_weight, frac, cuts)  # once, from the photo
    edge = None
    if edge_lights:
        from summicron.render import _edge_lights

        light, D, edge = _edge_lights.lights(D_photo, img_lin, bright_weight, frac, cuts,
                                             light, D, bright_anchor, bright_floor, raw=raw_D)
    D_photo = None
    progress = None
    if on_progress is not None:
        on_progress = progress = _Progress(on_progress, _expected_slabs(D, cuts, tensor, gather))
    blur_kw = dict(tensor=tensor, radial_frac_map=radial_frac_map, r_centers=r_centers,
                   wedge_idx=wedge_idx, pix_scale=pix_scale, gain=gain,
                   cancel=cancel, on_progress=on_progress, gather=gather, ops=ops)
    im, bw = img_lin, bright_weight
    acc = np.zeros_like(img_lin)
    tr = np.ones_like(D)
    stats = []
    for q in cuts:
        check()
        st = {"cut_D": round(q, 3)}
        # each step below needs large buffers: hand back what the last one freed
        _release_freed_memory()
        (P, a, dn, w), (D, im, bw) = peel(D, im, bw, q, frac, bright_thresh, st, ops, light, edge)
        check()
        _release_freed_memory()
        layer = blur_surface(P, a, dn, w, **blur_kw)
        del P, a, dn, w

        def over(s):
            acc[s] += tr[s][..., None] * layer[s][..., :3]
            tr[s] *= 1 - np.clip(layer[s][..., 3], 0, 1)

        _map(over, _rows(len(D)))
        layer = None
        stats.append(st)
        if progress:
            progress.next_surface()
    check()
    _release_freed_memory()
    acc += tr[..., None] * blur_surface(im, None, D, bw, **blur_kw)
    if progress:
        progress.next_surface()
    return acc, stats
