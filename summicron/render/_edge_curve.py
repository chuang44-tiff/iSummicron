"""``edge_lights`` (0.6.1): one measured edge through neighbouring lights.

Lights on the same edge are grouped; the edge is found in the photo at
``CUT_LONG_EDGE`` (where it passes half way between subject and background
colour), one smoothing curve is fitted through it, and at the render's size
opacity, subject colour and far layer are functions of the distance to that
curve. A group that fails a gate keeps the outline of
``_edge_lights.outline_step``. Lengths are pixels at 2048.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import ndimage as ndi

from summicron.render import _edge_lights as E
from summicron.render import _layers as L

F4 = np.float32

# grouping and patch
JOIN = 16           # lights whose boxes are this close, outlines facing alike, share an edge
JOIN_COS = .8
FAR_OUT = 36        # patch along the edge past the lights ...
DEEP = 12           # ... into the subject
UP = 9              # ... and into the background
FAR_REACH = 14      # a light this close that does not touch the edge: the neighbour rule
FAR_RUN = 24        # the curve goes at most this far past the lights
# the curve
SMOOTH = 3.         # second-difference penalty = SMOOTH ** 4
STEEP = 2.5         # px per column: a larger jump is a corner
LIT_W = .15         # weight of a column under a light
SHARP = .35         # half-way value this far each side of a clear edge
SPIKE_PX = 1.
UP_PX = .75         # subject this far outside the curve under a light ...
AGREE_PX = 2.       # ... with the near layer ending this close to it: the curve follows
# gates
MIN_SEP = .25       # colour distance of subject and background
SIDE_COLS = 2       # clean columns on both sides
MAX_OFF = .35       # median miss of the curve, px
MISS_PX = .75
MISS_RUN = 6        # this many columns off the curve end the range
LONG = 3.           # a longer spot is a strand of the subject
# painting
OFF_A = .3          # opacity this wrong: near layer and measured edge disagree
SKIN_PX = 2.5       # subject colour is read this far inside
TAPER_PX = 5.
CORNER_PX = 4.
KEEP_PX = 2.
LOOSE_PX = 8


def _long(j):
    """Length / width of a spot: a lamp is compact, a strand or a chain is not."""
    e = np.linalg.eigvalsh(np.cov(np.argwhere(j["m"]).T)) if j["m"].sum() > 2 else (1., 1.)
    return float(np.sqrt(e[1] / max(e[0], 1e-6)))


def gap(a, b):
    """Distance between two boxes (tuples of slices)."""
    return np.hypot(*[max(0, a[k].start - b[k].stop, b[k].start - a[k].stop) for k in (0, 1)])


def groups(js):
    """Lights whose boxes are close and whose outlines face the same way share one edge."""
    for j in js:
        gy, gx = np.gradient(ndi.gaussian_filter(j["f"], 1))
        w = np.abs(j["f"]) < 2
        w &= ndi.binary_dilation(j["m"], iterations=4 if j["touch"] else 14)
        n = np.array([gy[w].mean(), gx[w].mean()]) if w.any() else np.array([gy.mean(), gx.mean()])
        with np.errstate(invalid="ignore"):     # a flat outline: NaN, and _frame refuses it
            j["n"] = n / np.hypot(*n)
    g = list(range(len(js)))
    for a in range(len(js)):
        for b in range(a):
            if gap(js[a]["box"], js[b]["box"]) < JOIN and js[a]["n"] @ js[b]["n"] > JOIN_COS:
                g = [g[b] if v == g[a] else v for v in g]
    return [[js[i] for i in range(len(js)) if g[i] == v] for v in sorted(set(g))]


def _frame(gr):
    """A patch turned along the edge: coordinates ``(Y, X)``, column ``u``, row ``v``
    (``v > 0`` = background). None if the lights' outlines give no direction or
    have no pixel to centre the patch on."""
    n = sum(j["n"] for j in gr)
    size = np.hypot(*n)
    if not size > 0:                # also NaN: a flat outline has no direction
        return None
    n = n / size
    o = -n
    t = np.array([n[1], -n[0]])
    pts = np.concatenate([np.argwhere(j["m"]) + [j["win"][0].start, j["win"][1].start] for j in gr])
    r = np.concatenate([
        np.argwhere(ndi.binary_dilation(j["m"], iterations=4 if j["touch"] else 14) & (np.abs(j["f"]) < .8))
        + [j["win"][0].start, j["win"][1].start] for j in gr])
    if not len(r):
        return None
    c = r.mean(0)
    s = (pts - c) @ t
    u = np.arange(int(s.min() - FAR_OUT), int(s.max() + FAR_OUT) + 1)
    vr = (r - c) @ o
    v = np.arange(int(vr.min() - DEEP), int(vr.max() + UP) + 1)
    return dict(o=o, t=t, c=c, u=u, v=v,
                Y=c[0] + v[:, None] * o[0] + u[None] * t[0],
                X=c[1] + v[:, None] * o[1] + u[None] * t[1])


def _whittaker(y, w, lam):
    """Smooth curve through weighted samples; gaps are bridged with matching slope and position."""
    n = len(y)
    D = np.diff(np.eye(n), 2, axis=0)
    return np.linalg.solve(np.diag(w) + lam * D.T @ D + 1e-12 * np.eye(n), w * y)


def fit(gr, D, im, light, q, frac, shape, a, cache, far=False):
    """Measure the edge of group ``gr`` at ``CUT_LONG_EDGE``. None if a gate fails.
    ``far``: the neighbour rule (acts only where the near layer and the edge disagree)."""
    if max(_long(j) for j in gr) > LONG:
        return None
    fr = _frame(gr)
    if fr is None:
        return None
    Y, X = fr["Y"], fr["X"]
    H, W = shape
    if Y.max() < 1 or X.max() < 1:
        return None
    b = (slice(max(0, int(Y.min()) - 2), min(H, int(Y.max()) + 4)),
         slice(max(0, int(X.min()) - 2), min(W, int(X.max()) + 4)))

    def g(plane, key):
        return plane[b] if frac == 1 else E._detection_window(plane, b, shape, key, cache)

    def mc(plane):
        return ndi.map_coordinates(plane, [Y - b[0].start, X - b[1].start], order=1, mode="nearest")

    rgb = np.stack([mc(g(im[..., c], c)) for c in range(3)], -1)
    d = mc(g(D, 'D'))
    li = mc(g(light, 'light').astype(F4)) > .3
    free = ~ndi.binary_dilation(li, iterations=2)
    if not free.any():
        return None
    lo, hi = np.percentile(d[free], 2), np.percentile(d[free], 98)
    S, B = (d < lo + E.SIDE_D) & free, (d > hi - E.SIDE_D) & free
    if S.sum() < 20 or B.sum() < 20:
        return None
    col = np.sqrt(np.clip(rgb, 0, 1))
    ms, mb = np.median(col[S], 0), np.median(col[B], 0)
    nearer = np.linalg.norm(col - ms, axis=-1) <= np.linalg.norm(col - mb, axis=-1)
    S &= nearer                                     # the depth edge can be off by some px
    B &= ~nearer
    if S.sum() < 20 or B.sum() < 20:
        return None
    ds, db = E._colour_dist(col, S), E._colour_dist(col, B)
    sep = float(np.median(np.concatenate((db[S], ds[B]))))
    T = ds / np.maximum(ds + db, 1e-3)
    T = ndi.gaussian_filter1d(np.where(li | (ds > 1.2 * sep), 1, T), .8, axis=1)
    # per column: where the photo passes half way from subject to background colour
    v = fr["v"]
    n = T.shape[1]
    h = np.full(n, np.nan)
    for k in range(n):
        c = T[:, k]
        if c[:2].mean() > .4:
            continue
        up = np.nonzero(c[2:] > .5)[0]
        if len(up):
            i = up[0] + 2
            h[k] = v[i - 1] + np.clip((.5 - c[i - 1]) / max(c[i] - c[i - 1], 1e-6), 0, 1)
    lit = np.array([
        x == x and bool(li[max(0, int(round(x - v[0])) - 1):int(round(x - v[0])) + 4, k].any())
        for k, x in enumerate(h)])

    def at(off):
        return np.array([T[int(np.clip(round((x if x == x else 0) - v[0] + off), 0, len(v) - 1)), k]
                         for k, x in enumerate(h)])

    # where the near layer itself ends
    al = mc(g(a, 'a'))
    hA = np.full(n, np.nan)
    for k in range(n):
        c = al[:, k]
        up = np.nonzero(c[2:] < .5)[0]
        if len(up) and c[:2].mean() > .5:
            i = up[0] + 2
            hA[k] = v[i - 1] + np.clip((c[i - 1] - .5) / max(c[i - 1] - c[i], 1e-6), 0, 1)
    seen = ~np.isnan(h) & ~lit
    cl = seen & (at(-1.5) < SHARP) & (at(1.5) > 1 - SHARP)     # a clear colour step
    lc = np.nonzero(li.any(0) & np.array([lit[max(0, k - 1):k + 2].any() for k in range(n)]))[0]
    if far:
        lc = fr["u"]
        lc = np.nonzero((lc >= lc[0] + FAR_OUT) & (lc <= lc[-1] - FAR_OUT))[0]
    if not len(lc):
        return None
    m0, m1 = lc.min(), lc.max()

    def walk(rng):
        """Away from the lights, up to a corner: ``(last column, True)``."""
        last = None
        for k in rng:
            if h[k] != h[k]:
                if k < m0 or k > m1:
                    return (last if last is not None else k), False
                continue
            if not seen[k]:
                continue
            if last is not None and abs(h[k] - h[last]) > STEEP * abs(k - last) + .5:
                return last, True
            last = k
        return rng[-1], False

    hi_, ch = walk(range(m1 + 1, n)) if m1 + 1 < n else (m1, False)
    lo_, cl_ = walk(range(m0 - 1, -1, -1)) if m0 else (m0, False)
    ok = np.zeros(n, bool)
    ok[lo_:hi_ + 1] = 1
    y = np.where(np.isnan(h), 0, h)
    w0 = (cl & ok) * 1.
    left, right = int(w0[:m0].sum()), int(w0[m1 + 1:].sum())
    if min(left, right) < SIDE_COLS or sep < MIN_SEP:
        return None
    # a spike of at most MISS_RUN - 1 columns (a dot, a hair) is no edge; a longer bend is
    ix = np.nonzero(w0 > 0)[0]
    ym = np.interp(np.arange(n), ix, ndi.median_filter(y[ix], size=2 * MISS_RUN - 1, mode="nearest"))
    w0 = w0 * (np.abs(y - ym) <= SPIKE_PX)
    lw = (lit & ok) * LIT_W
    for _ in range(8):
        f = _whittaker(y, w0 + lw + 1e-9, SMOOTH ** 4)
        r = np.abs(y - f)
        lw = np.clip(1 - (r / 2.5) ** 2, 0, 1) ** 2 * lit * ok * LIT_W
    # a light can hide the subject, it cannot add to it: a column under a light whose edge lies
    # outside the curve, with the near layer reaching (nearly) as far, is real subject: follow it
    f0 = f
    up = lit & ok & (y > f + UP_PX) & (np.abs(hA - h) < AGREE_PX)
    if up.any():
        w0 = np.where(up, 1., w0)
        y = np.where(up, hA, y)
        for _ in range(8):
            f = _whittaker(y, w0 + lw + 1e-9, SMOOTH ** 4)
            r = np.abs(y - f)
            lw = np.clip(1 - (r / 2.5) ** 2, 0, 1) ** 2 * lit * ok * LIT_W * ~up
    if float(np.median(np.abs(y - f)[w0 > 0])) > MAX_OFF:
        return None
    # only as far as the curve follows the photo's edge
    miss = ok & ~lit & ((w0 == 0) | (np.abs(y - f) > MISS_PX))
    mr = ndi.binary_opening(np.pad(miss, MISS_RUN), np.ones(MISS_RUN))[MISS_RUN:-MISS_RUN]
    p = np.nonzero(mr[:m0])[0]
    p2 = np.nonzero(mr[m1 + 1:])[0]
    if len(p) and p[-1] + 1 > lo_:
        lo_, cl_ = int(p[-1]) + 1, False
    if len(p2) and m1 + p2[0] < hi_:
        hi_, ch = int(m1 + p2[0]), False
    ok[:lo_] = 0
    ok[hi_ + 1:] = 0
    # the columns the curve really rests on, after the spikes and the trimmed range
    if min(int((w0 * ok)[:m0].sum()), int((w0 * ok)[m1 + 1:].sum())) < SIDE_COLS:
        return None
    # follow the edge away from the light while the near layer and the photo's edge disagree
    vv = np.arange(len(v))[:, None] + v[0] - f[None]
    o1 = np.where((vv > 1.5) & (vv < 6), al, 0).max(0) > OFF_A
    o2 = np.where((vv < -1.5) & (vv > -4), al, 1).min(0) < 1 - OFF_A
    bad = (o1 | o2) & ok
    bad = ndi.binary_closing(np.pad(bad, 8), iterations=3)[8:-8] & ok
    lb, _ = ndi.label(bad)
    hit = np.unique(lb[max(0, m0 - 3):m1 + 4])
    hit = hit[hit > 0]
    # the cut must run along this very edge: inside the curve the near layer is there
    vi = vv + f[None] - f0[None]
    with warnings.catch_warnings():                 # columns past the patch have no sample
        warnings.simplefilter("ignore", RuntimeWarning)
        ins = np.nanmedian(np.where((vi < -3) & (vi > -6), al, np.nan), 0)[m0:m1 + 1]
    if np.mean(ins > .5) < .9:
        return None
    if far and not len(hit):
        return None
    if len(hit):
        k = np.nonzero(np.isin(lb, hit))[0]
        k0, k1 = max(int(k.min()), m0 - FAR_RUN), min(int(k.max()), m1 + FAR_RUN)
        if not cl_:
            k0 = max(k0, lo_ + 3)
        if not ch:
            k1 = min(k1, hi_ - 3)
        m0, m1 = (k0, k1) if far else (min(m0, k0), max(m1, k1))
        if m1 <= m0:
            return None
    fr.update(h=f, clean=(w0 > 0) & (np.abs(y - f) < .5), lo=lo_, hi=hi_, m0=m0, m1=m1, corner=(cl_, ch),
              Sc=col[S][::max(1, int(S.sum()) // 300)], Bc=col[B][::max(1, int(B.sum()) // 300)])
    return fr


def paint(gr, e, D, im, bw, q, frac, thr, light, edge, P, a, df, bg, wb):
    """Paint the fitted edge ``e`` at the render's size, in place. False if too
    little subject colour is found along it."""
    H, W = D.shape
    Y, X = (e["Y"] + .5) * frac - .5, (e["X"] + .5) * frac - .5
    b = (slice(max(0, int(Y.min())), min(H, int(Y.max()) + 2)),
         slice(max(0, int(X.min())), min(W, int(X.max()) + 2)))
    yy, xx = np.mgrid[b]
    py, px = (yy + .5) / frac - .5 - e["c"][0], (xx + .5) / frac - .5 - e["c"][1]
    u = py * e["t"][0] + px * e["t"][1] - e["u"][0]
    v = py * e["o"][0] + px * e["o"][1]
    n = len(e["h"])
    sl = np.gradient(e["h"])

    def ip(t, x):
        return np.interp(x, np.arange(n), t)

    cs = 1 / np.sqrt(1 + ndi.gaussian_filter1d(sl, 1) ** 2)
    d = (ip(e["h"], u) - v) * ip(cs, u)             # px at 2048 inside the subject's edge
    rgb = im[b]
    li = light[b]
    near_light = ndi.binary_dilation(li, iterations=max(1, round(1.5 * frac)))
    # ---- what the clean edge looks like: subject colour and softness by distance to the curve
    cc = ip(e["clean"].astype(float), u) > .99
    cc &= ~near_light & (u >= e["lo"]) & (u <= e["hi"])
    vis = (v >= e["v"][0]) & (v <= e["v"][-1]) & (u >= 0) & (u <= n - 1)
    lum = rgb @ L._LUMA
    band = vis & (d > SKIN_PX - .5) & (d < SKIN_PX + 1) & ~near_light
    k = np.clip(np.rint(u).astype(int), 0, n - 1)
    N = np.bincount(k[band], minlength=n).astype(float)
    C = np.stack([np.bincount(k[band], rgb[band][:, c], n) for c in range(3)], -1)
    # a light's glow on the subject: leave out columns far from the median of their surroundings
    M = C / np.maximum(N, 1)[:, None]
    have = N > 0
    if have.sum() < 4:
        return False
    med = np.stack([ndi.median_filter(np.interp(np.arange(n), np.nonzero(have)[0], M[have, c]),
                                      size=25, mode="nearest") for c in range(3)], -1)
    have &= np.abs(M - med).max(1) < .3 * med.max(1)
    if not have.any():
        return False
    C = np.stack([np.interp(np.arange(n), np.nonzero(have)[0], M[have, c]) for c in range(3)], -1)
    C = np.stack([ndi.gaussian_filter1d(C[:, c], 2., mode="nearest") for c in range(3)], -1)
    Cp = np.stack([ip(C[:, c], u) for c in range(3)], -1).astype(F4)
    bins = np.arange(-3, 3.01, .25)
    cov = np.full(len(bins), np.nan)
    s = cc & vis
    far = vis & (d < -2.2) & (d > -4) & cc
    Bg = np.stack([np.bincount(k[far], rgb[far][:, c], n) / np.maximum(np.bincount(k[far], minlength=n), 1)
                   for c in range(3)], -1)
    hb = np.bincount(k[far], minlength=n) > 0
    if hb.sum() >= 2:
        Bg = np.stack([np.interp(np.arange(n), np.nonzero(hb)[0], Bg[hb, c]) for c in range(3)], -1)
        Bp = np.stack([ip(Bg[:, c], u) for c in range(3)], -1)
        x = Cp - Bp
        co = ((rgb - Bp) * x).sum(-1) / np.maximum((x * x).sum(-1), 1e-6)
        for i, z in enumerate(bins):
            t = s & (np.abs(d - z) < .2)
            if t.sum() >= 3:
                cov[i] = np.median(co[t])
    # a two-number edge (centre, width) read from that profile: no bumps, no floor
    g = np.isfinite(cov)
    cen, wid = 0., .7
    if g.sum() > 6:
        cv = np.maximum.accumulate(np.clip(cov[g], 0, 1))
        z = bins[g]
        c20, c50, c80 = (np.interp(t, cv + np.arange(len(cv)) * 1e-6, z) for t in (.2, .5, .8))
        cen = float(np.clip(c50, -.7, .7))
        wid = float(np.clip((c80 - c20) / .86, .8 / frac if frac > 1 else .6, 1.5))
    A = L._smooth((d - cen) / (2 * wid) + .5).astype(F4)
    # ---- where it applies: over the lights in full, fading along the edge and away from it
    r0, r1 = e["m0"] - 1.5, e["m1"] + 1.5
    cl_, ch = e["corner"]

    def side(dist, room, corner):
        if corner:
            return (dist < room + CORNER_PX) * 1.
        return L._smooth(np.clip(1 - dist / np.maximum(min(TAPER_PX, room), .5), 0, 1))

    wu = np.where(u < r0, side(r0 - u, r0 - e["lo"], cl_),
                  np.where(u > r1, side(u - r1, e["hi"] - r1, ch), 1.))
    lit_out = ndi.maximum_filter(li, 2 * round(1.5 * frac) + 1)
    wv = np.where(d > 0, np.clip((6 - d) / 2, 0, 1), np.where(lit_out, 1, np.clip((8 + d) / 3, 0, 1)))
    c_ = np.sqrt(np.clip(rgb, 0, 1))
    T = np.ones(d.shape)
    t = (d < 1) & (a[b] > .02) & ~li
    ct = c_[t][:, None]

    def third(samples):
        return np.partition(np.linalg.norm(ct - samples[None], axis=-1), 2, 1)[:, 2]

    if t.any():
        x1, x2 = third(e["Sc"]), third(e["Bc"])
        T[t] = x1 / np.maximum(x1 + x2, 1e-3)
    past = (cl_ & (u < e["lo"] + .5)) | (ch & (u > e["hi"] - .5))
    keep = np.where((d < np.where(past, 0., -KEEP_PX)) & (D[b] < q),
                    np.clip((T - .3) / .3, 0, 1), 1.)        # another part of the subject outside stays
    kl, _ = ndi.label(keep < .5)                             # ... but a small loose piece is no part of it
    for i, bx in enumerate(ndi.find_objects(kl)):
        q_ = kl[bx] == i + 1
        if (max(s_.stop - s_.start for s_ in bx) < LOOSE_PX * frac
                and not (q_ & (v[bx] > e["v"][-1] - 1.5)).any()):
            keep[bx][ndi.binary_dilation(q_) | q_] = 1
    w = (wu * wv * vis * keep).astype(F4)
    aw, Pw = a[b], P[b]
    # subject colour: the photo well inside, the edge colour in the rim and under a light's glow
    glow = ndi.gaussian_filter(ndi.binary_dilation(li, iterations=max(1, round(2 * frac))).astype(F4), frac)
    deep = np.clip((d - 1.) / (SKIN_PX - 1.), 0, 1) * (1 - np.clip(2 * glow, 0, 1) * (d < 5))
    Cn = Cp + (rgb - Cp) * deep[..., None].astype(F4)
    na = aw + (A - aw) * w
    Pn = Pw + (A[..., None] * Cn - Pw) * w[..., None]
    a[b] = na
    P[b] = Pn
    # ---- far layer: the photo up to the edge, continued under it by the first pixel free of the subject
    on = w > .01
    out = on & (d - cen < wid)
    clear = (d - cen < -wid) & vis
    if clear.any():
        jy, jx = ndi.distance_transform_edt(~clear, return_distances=False, return_indices=True)
        plain = clear & ~li
        fw = E._free_weight(lum, float(np.median(lum[plain])) if plain.any() else 0.,
                            thr, edge.anchor, edge.floor)
        wl = np.where(li, np.maximum(bw[b], fw), bw[b])
        seen = out & (A < .5)
        bb, ww = bg[b].copy(), wb[b].copy()
        bb[seen] = rgb[jy, jx][seen]
        ww[seen] = wl[jy, jx][seen]
        dark = clear & ~near_light & (d < -2.5)
        if dark.any():
            ky, kx = ndi.distance_transform_edt(~dark, return_distances=False, return_indices=True)
            hid = on & (A >= .5) & (d < 6) & (near_light | (np.abs(bg[b] - rgb).max(-1) < 1e-7))
            bb[hid] = rgb[ky, kx][hid]
            ww[hid] = 0
        bg[b], wb[b] = bb, ww
    fd = float(np.median([j["fd"] for j in gr]))
    dw = df[b]
    z = on & (A < .98) | (li & on)
    dw[z] = np.where(dw[z] > q, np.maximum(dw[z], fd - .05), fd)
    df[b] = dw
    return True
