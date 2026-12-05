"""s35 Tier C (C2): deterministic front-engine scene builders (numpy only).

Scene family for the Tier C engine tests (locked-spec-s35-engines.md §3 C2,
G-C3/G-C5): the thin family, the behind slit, the two-plane fixture, the
depth ramp, dense planes, flat front fields, the halo impulse placed between
``pb`` and ``pf`` beyond a tile edge, a light 1 px outside a tile edge, the
front lights near the frame corners at ``radial_frac >= 0.9``, and the
Q3-clamped fixture (front pixels nearer than the last traced node). Every
builder returns ``(tensor, image_u8, depth_m, front_mask)`` with the helper
pattern of ``tests/unit/test_s35_front_composite.py`` (``make_tensor_dict`` /
``block_scene``): a hand-built schema-2.0 tensor dict (never the real
artifacts), a deterministic u8 image, an (H, W) float32 metric depth and the
bool front mask ``depth < FOCUS - 1e-9``.

``corpus_ref_long_edge`` equals the frame long edge, so every scene renders at
``pix_scale = 1.0`` (front K = BOX_F, back K = BOX_B, both from
``tests/…/front_engine_scenes`` geometry — small frames, spec DC-5: native
GEOMETRY is covered by explicit ``corpus_ref_long_edge`` overrides, never by
a native real-scene render). The front node list is the ruled FH2 list
(Q2b: 0.1 .. 2.0 D, F = 12), so a render can exercise every row 0..12.

``tests/fixtures/defocus.py`` and ``tests/fixtures/truth.py`` are untouched by
this module (it imports neither); no I/O, no randomness without a fixed seed.
"""
from __future__ import annotations

import numpy as np

FOCUS = 0.7
R = 12                       # radial bins (never reduced, §2.7)
D = 11                       # back nodes, delta included
BOX_B = 15                   # back box  -> pb = 7  at pix_scale 1
BOX_F = 31                   # front box -> pf = 15 at pix_scale 1
PF, PB = BOX_F // 2, BOX_B // 2
FRONT_DP = (0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0)
OD = np.linspace(FOCUS, 20.0, D)
BASE_V2C = 40                # dark-ish background (energy-gate safe, B3 note)


# ---------------------------------------------------------------------------
# tensor dict (hand-built v2, mirrors the B3 test file's helper)
# ---------------------------------------------------------------------------

def _gauss(size, cy, cx, sy, sx):
    ys = np.arange(size, dtype=np.float64) - cy
    xs = np.arange(size, dtype=np.float64) - cx
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.exp(-(yy * yy / (2.0 * sy * sy) + xx * xx / (2.0 * sx * sx)))


def make_back_kernels(box=BOX_B):
    k = np.zeros((R, D, box, box), dtype=np.float32)
    c = box // 2
    k[:, 0, c, c] = 1.0
    for r in range(R):
        for d in range(1, D):
            oy = 1 + (d % 3) + (r % 2)
            ox = -(1 + (d % 2) + (r % 3))
            sy = 1.4 + 0.06 * r + 0.02 * d
            sx = 1.9 + 0.05 * r + 0.03 * d
            g = _gauss(box, c + oy, c + ox, sy, sx)
            k[r, d] = g / g.sum()
    return k


def make_front_kernels(box=BOX_F, front_dps=FRONT_DP):
    kf = np.zeros((R, len(front_dps), box, box), dtype=np.float64)
    c = box // 2
    for r in range(R):
        for j in range(len(front_dps)):
            oy1 = 6 + 2 * j + (r % 3)
            ox1 = -(7 + j + (r % 4))
            oy2 = -(8 + j + ((r // 3) % 3))
            ox2 = 7 + 2 * j + ((r // 4) % 4)
            sy = 2.6 + 0.4 * j + 0.05 * r
            sx = 3.4 + 0.3 * j + 0.07 * r
            g = _gauss(box, c + oy1, c + ox1, sy, sx)
            g = g + 0.5 * _gauss(box, c + oy2, c + ox2, sx, sy)
            g = g + 0.02 * _gauss(box, c, c, 9.0, 9.0)      # tail
            kf[r, j] = g / g.sum()
    return kf.astype(np.float32)


def make_engine_tensor(n=96, *, box_b=BOX_B, box_f=BOX_F,
                       front_dps=FRONT_DP, corpus_ref=None):
    """Hand-built schema-2.0 tensor dict at frame size ``n``.

    ``corpus_ref_long_edge`` defaults to ``n`` (pix_scale 1.0); pass an
    explicit ``corpus_ref`` to scale (the C5 method for the mixed-N and
    2048-geometry legs on small frames).
    """
    od_front = np.array([1.0 / (1.0 / FOCUS + dp) for dp in front_dps],
                        dtype=np.float64)
    return {
        "kernels": make_back_kernels(box=box_b),
        "radial_edges": np.linspace(0.0, 1.0, R + 1),
        "defocus_ratios": np.linspace(0.0, 1.0, D),
        "object_distances_m": OD.copy(),
        "corpus_ref_long_edge": np.int64(n if corpus_ref is None
                                         else corpus_ref),
        "focus_distance_m": np.array(FOCUS),
        "schema_version": "2.0",
        "front": {
            "kernels": make_front_kernels(box=box_f, front_dps=front_dps),
            "signed_diopters": np.array(front_dps, dtype=np.float64),
            "object_distances_m": od_front,
            "labels": np.array(front_dps, dtype=np.float64),
            "box": box_f,
        },
    }


def scene_image(n=96, *, seed=11, base=BASE_V2C):
    """Deterministic dark-ish image (strictly positive -> energy-gate safe)."""
    rng = np.random.default_rng(seed)
    u8 = np.full((n, n, 3), base, dtype=np.uint8)
    u8 += rng.integers(0, 4, size=(n, n, 3), dtype=np.uint8)
    return u8


def put_light(u8, yx, size, value_u8):
    y, x = yx
    h = size // 2
    u8[y - h:y - h + size, x - h:x - h + size] = value_u8


def z_for_dp(dp):
    return np.float32(1.0 / (1.0 / FOCUS + dp))


def _mask_of(depth):
    return depth < np.float32(FOCUS - 1e-9)


# ---------------------------------------------------------------------------
# scene builders — each returns (tensor, image_u8, depth, front_mask)
# ---------------------------------------------------------------------------

def thin_wire(dp=1.0, width=1, *, n=96, seed=11, bright=False):
    """Vertical 1 px / 3 px front WIRE across the whole frame (thin family)."""
    tensor = make_engine_tensor(n)
    u8 = scene_image(n, seed=seed)
    depth = np.full((n, n), FOCUS, dtype=np.float32)
    depth[:, 40:40 + width] = z_for_dp(dp)
    if bright:
        u8[20:76, 40:40 + width] = 240
    return tensor, u8, depth, _mask_of(depth)


def behind_slit(width=1, *, n=96, seed=13, dp=0.6):
    """Dense front plane with a 1-3 px BEHIND slit through its middle
    (fact 14: V2b amplification 1/cov on the slit)."""
    tensor = make_engine_tensor(n)
    u8 = scene_image(n, seed=seed)
    depth = np.full((n, n), FOCUS, dtype=np.float32)
    depth[30:66, 30:66] = z_for_dp(dp)
    depth[30:66, 48:48 + width] = FOCUS          # the slit: behind again
    put_light(u8, (48, 48), 11, 158)
    return tensor, u8, depth, _mask_of(depth)


def two_planes(*, n=96, seed=17, corpus_ref=None):
    """Two overlapping front planes (A_F > 1, OB-11 clamp active)."""
    tensor = make_engine_tensor(n, corpus_ref=corpus_ref)
    u8 = scene_image(n, seed=seed)
    depth = np.full((n, n), FOCUS, dtype=np.float32)
    depth[30:50, 30:50] = z_for_dp(0.6)
    depth[40:60, 40:60] = z_for_dp(1.6)          # overlap: A_F > 1
    put_light(u8, (39, 39), 9, 170)
    put_light(u8, (55, 55), 9, 190)
    return tensor, u8, depth, _mask_of(depth)


def depth_ramp(*, n=96, seed=19):
    """Depth ramp through focus: rows run from behind to +2.0 D front
    (every front node crossed somewhere)."""
    tensor = make_engine_tensor(n)
    u8 = scene_image(n, seed=seed)
    z_near = float(z_for_dp(2.0))
    depth = np.full((n, n), FOCUS, dtype=np.float32)
    ramp = np.linspace(1.2, z_near / FOCUS, n, dtype=np.float32)
    depth[:] = (FOCUS * ramp)[:, None]
    return tensor, u8, depth, _mask_of(depth)


def dense_block(dp=0.6, light=21, *, n=96, seed=23, bright=False,
                box_f=BOX_F, corpus_ref=None):
    """Dense front BLOCK (the STOPS-2 dense family). ``box_f`` sizes the
    front kernel bank (219 at pix_scale 1.0 reaches the N = 512 class)."""
    tensor = make_engine_tensor(n, box_f=box_f, corpus_ref=corpus_ref)
    u8 = scene_image(n, seed=seed)
    put_light(u8, (n // 2, n // 2), light, 220 if bright else 158)
    depth = np.full((n, n), FOCUS, dtype=np.float32)
    h = light // 2
    c = n // 2
    depth[c - h:c - h + light, c - h:c - h + light] = z_for_dp(dp)
    return tensor, u8, depth, _mask_of(depth)


def two_rows_plane(*, n=96, seed=29):
    """Two horizontal dense front strips at +0.4 and +1.2 D."""
    tensor = make_engine_tensor(n)
    u8 = scene_image(n, seed=seed)
    depth = np.full((n, n), FOCUS, dtype=np.float32)
    depth[20:32, 24:72] = z_for_dp(0.4)
    depth[56:68, 24:72] = z_for_dp(1.2)
    return tensor, u8, depth, _mask_of(depth)


def flat_fg(dp=0.3, *, n=96, seed=31, box_f=BOX_F, corpus_ref=None):
    """Flat front FIELD (the flat_fg_pXX analogues: dp 0.3 / 1.0 / 0.05).
    ``box_f``/``corpus_ref`` size the front bank for the ruled-K legs
    (91/87/251/243)."""
    tensor = make_engine_tensor(n, box_f=box_f, corpus_ref=corpus_ref)
    u8 = scene_image(n, seed=seed)
    depth = np.full((n, n), z_for_dp(dp), dtype=np.float32)
    return tensor, u8, depth, _mask_of(depth)


def q3_clamped(*, n=96, seed=37):
    """Q3 clamp: front pixels NEARER than the last traced node (+2.5 D ->
    clamped to the +2.0 D node by the render)."""
    tensor = make_engine_tensor(n)
    u8 = scene_image(n, seed=seed)
    put_light(u8, (48, 48), 7, 200)
    depth = np.full((n, n), FOCUS, dtype=np.float32)
    depth[45:52, 45:52] = z_for_dp(2.5)
    return tensor, u8, depth, _mask_of(depth)


def identity_back(*, n=96, seed=41):
    """Back pass PURE IDENTITY: only in-focus and front pixels (every
    non-front pixel at the focus anchor -> the back gather is the delta
    chain; G-C6 (i))."""
    tensor = make_engine_tensor(n)
    u8 = scene_image(n, seed=seed)
    put_light(u8, (48, 48), 15, 180)
    depth = np.full((n, n), FOCUS, dtype=np.float32)
    depth[41:56, 41:56] = z_for_dp(0.6)
    return tensor, u8, depth, _mask_of(depth)


# ---------------------------------------------------------------------------
# tile-edge family (G-C5). At pix_scale 1.0 the tiled front pass uses
# N = tile_n_for_ksize(31) = 324, so the front output-tile edge sits at
# row/column T = 324 - 31 + 1 = 294 of a >= 295-px frame; the back pass uses
# N = 324 with T = 310.
# ---------------------------------------------------------------------------

TILE_EDGE = 324 - BOX_F + 1          # 294
HALO_N = 320


def tile_halo_scene(*, seed=43, box_f=BOX_F):
    """G-C5 combined geometry scene (frame 320; ``box_f=219`` renders the
    SAME tile edge (T = 512 - 219 + 1 = 294 = TILE_EDGE) on the N = 512
    front class):

    * a 5x5 front impulse whose centre sits ``PB + 5 = 12`` px BEFORE the
      front tile edge (strictly between pb = 7 and pf = 15): an engine that
      reused the back pad / back tile plan clips the spill;
    * a dense front plane ENDING 1 px OUTSIDE the tile edge;
    * a 3x3 light 1 px outside the tile edge (first column of the second
      tile row band), and
    * 3x3 front lights near each frame corner (radial_frac ~ 1 >= 0.9).
    """
    n = HALO_N
    tensor = make_engine_tensor(n, box_f=box_f)
    u8 = scene_image(n, seed=seed)
    depth = np.full((n, n), FOCUS, dtype=np.float32)
    edge = TILE_EDGE                                    # 294
    # impulse 12 px before the edge, dp 2.0 (largest front kernel)
    iy = edge - (PB + 5)                                # 282
    depth[iy - 2:iy + 3, 98:103] = z_for_dp(2.0)
    u8[iy - 2:iy + 3, 98:103] = 220
    # dense plane ENDING 1 px outside the tile edge (rows .. edge+1)
    depth[250:edge + 2, 180:260] = z_for_dp(1.0)
    u8[250:edge + 2, 180:260] = 150
    # 3x3 light 1 px outside the tile edge (its top row is edge+1)
    depth[edge + 1:edge + 4, 40:43] = z_for_dp(1.6)
    u8[edge + 1:edge + 4, 40:43] = 200
    # corner lights, radial_frac ~ 1 near each frame corner
    for (cy_, cx_) in ((3, 3), (3, n - 4), (n - 4, 3), (n - 4, n - 4)):
        depth[cy_ - 1:cy_ + 2, cx_ - 1:cx_ + 2] = z_for_dp(1.6)
        u8[cy_ - 1:cy_ + 2, cx_ - 1:cx_ + 2] = 200
    return tensor, u8, depth, _mask_of(depth)


def corner_light_scene(dp=1.0, *, n=96, seed=47):
    """One 3x3 front light near EACH frame corner (rf ~ 1 >= 0.9)."""
    tensor = make_engine_tensor(n)
    u8 = scene_image(n, seed=seed)
    depth = np.full((n, n), FOCUS, dtype=np.float32)
    for (cy_, cx_) in ((3, 3), (3, n - 4), (n - 4, 3), (n - 4, n - 4)):
        depth[cy_ - 1:cy_ + 2, cx_ - 1:cx_ + 2] = z_for_dp(dp)
        u8[cy_ - 1:cy_ + 2, cx_ - 1:cx_ + 2] = 200
    return tensor, u8, depth, _mask_of(depth)


# ---------------------------------------------------------------------------
# the row/bin sweep: one scene exercising EVERY front row 0..F and every
# radial bin, in ONE render (front-row coverage assertion, G-C3).
# ---------------------------------------------------------------------------

def _sweep_positions(n):
    """(row_index, dp, y, x) for the 12 node lights + the focus light.

    Node light i sits at the centre radius of radial bin i (so every bin has
    read-region support) and at the depth of front node i (so every row
    1..F is omega-active); the focus light (dp 0.05) makes row 0 active.
    Angles: bins 0..7 one per wedge sector (i*45 + 22.5 deg); bins 8..11 on
    the diagonals (they sit at rf >= 0.71, reachable only near a corner).
    """
    cy = cx = (n - 1) / 2.0
    rmax = float(np.hypot(cy, cx))
    pts = []
    for i, dp in enumerate(FRONT_DP):
        rf = (i + 0.5) / R
        if i < 8:
            ang = np.deg2rad(i * 45.0 + 22.5)
        else:
            # rf >= 0.71 is only reachable near a corner: the diagonals
            ang = np.deg2rad(45.0 + (i - 8) * 90.0)
        y = int(round(cy + rf * rmax * np.sin(ang)))
        x = int(round(cx + rf * rmax * np.cos(ang)))
        y = min(max(y, 1), n - 2)
        x = min(max(x, 1), n - 2)
        pts.append((i + 1, float(dp), y, x))
    pts.append((0, 0.05, int(round(cy + 0.375 * rmax * np.sin(0.0))),
                int(round(cy + 0.375 * rmax))))
    return pts


def row_sweep(*, n=96, seed=53):
    """13 lights: rows 0..12 and all 12 radial bins in one render."""
    tensor = make_engine_tensor(n)
    u8 = scene_image(n, seed=seed)
    depth = np.full((n, n), FOCUS, dtype=np.float32)
    for (_row, dp, y, x) in _sweep_positions(n):
        depth[y - 1:y + 2, x - 1:x + 2] = z_for_dp(dp)
        u8[y - 1:y + 2, x - 1:x + 2] = 200
    return tensor, u8, depth, _mask_of(depth)


def isolated_light(dp=2.0, *, n=96, seed=59, size=9, bright=False,
                   rf=0.9, corpus_ref=None):
    """One isolated front light of side ``size`` at field radius ``rf``
    (the 9x9-at-r-0.9 step-1 case; ``corpus_ref`` sets the scale, e.g. the
    2048-geometry leg corpus_ref = long_edge / 0.35854)."""
    tensor = make_engine_tensor(n, corpus_ref=corpus_ref)
    u8 = scene_image(n, seed=seed)
    cy = cx = (n - 1) / 2.0
    rmax = float(np.hypot(cy, cx))
    ang = np.deg2rad(45.0)
    y = int(round(cy + rf * rmax * np.sin(ang)))
    x = int(round(cx + rf * rmax * np.cos(ang)))
    y = min(max(y, size // 2), n - 1 - size // 2)
    x = min(max(x, size // 2), n - 1 - size // 2)
    depth = np.full((n, n), FOCUS, dtype=np.float32)
    depth[y - size // 2:y - size // 2 + size,
          x - size // 2:x - size // 2 + size] = z_for_dp(dp)
    u8[y - size // 2:y - size // 2 + size,
       x - size // 2:x - size // 2 + size] = 250 if bright else 190
    return tensor, u8, depth, _mask_of(depth)


def block_scene(dp=0.6, light=21, *, n=96, seed=11, bright=False):
    """The block scene of the B3 helper pattern (dense front block + light)."""
    return dense_block(dp=dp, light=light, n=n, seed=seed, bright=bright)


# ---------------------------------------------------------------------------
# the two ruled scene TYPES for tensor-backed legs (the real-v2 mixed-N and
# 2048-geometry renders): an fg_p10-type flat foreground field and a
# front-chart (every radial bin x wedge cell lit, node dp cycling).
# ---------------------------------------------------------------------------

def fg_p10_layer(n, *, focus, dp=1.0):
    """Whole-frame flat foreground at +1.0 D (the fg_p10 type).
    Returns (image_u8, depth_m); the mask is ``depth < focus - 1e-9``."""
    u8 = scene_image(n, seed=71)
    depth = np.full((n, n), np.float32(1.0 / (1.0 / focus + dp)),
                    dtype=np.float32)
    return u8, depth


def front_chart_layer(n, *, focus, dps):
    """Front test chart: a 3x3 node light at EVERY (radial bin, wedge)
    centre — 12 x 8 cells, dp cycling through the traced node list so every
    row and every (ri, a) unit is banked somewhere.
    Returns (image_u8, depth_m)."""
    u8 = scene_image(n, seed=73)
    depth = np.full((n, n), focus, dtype=np.float32)
    cy = cx = (n - 1) / 2.0
    rmax = float(np.hypot(cy, cx))
    for i in range(R):
        rf = (i + 0.5) / R
        for a in range(8):
            ang = np.deg2rad(a * 45.0 + 22.5)
            y = int(round(cy + rf * rmax * np.sin(ang)))
            x = int(round(cx + rf * rmax * np.cos(ang)))
            y = min(max(y, 1), n - 2)
            x = min(max(x, 1), n - 2)
            z = np.float32(1.0 / (1.0 / focus
                                  + float(dps[(i + a) % len(dps)])))
            depth[y - 1:y + 2, x - 1:x + 2] = z
            u8[y - 1:y + 2, x - 1:x + 2] = 200
    return u8, depth
