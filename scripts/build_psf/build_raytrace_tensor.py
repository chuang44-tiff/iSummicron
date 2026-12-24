"""Ray-traced PSF tensor builder for the iSummicron render pipeline (optiland).

Builds the ``(R=12, D=11, n, n)`` kernel tensor consumed by ``isummicron render``
(``--tensor PATH``) from a lens prescription JSON, by real-ray tracing with
optiland (MIT licence; PyPI ``optiland``). Run it in the optiland environment
(``environment-optiland.yml``); the ``summicron`` package itself never imports
optiland. A second interpreter that can import ``summicron`` (``--gt-python``)
is used for the load-tensor gate.

Lens prescriptions (``scripts/build_psf/lenses/``):
  * ``us3006249_ex2.json``: 35 mm f/2, ray-traced from the expired US patent
    3,006,249, Example II (public domain);
  * ``optiland_doublegauss_50f2.json``: 50 mm f/2 double-Gauss from the optiland
    sample objective DoubleGauss (MIT).

Exact commands for the two tensors shipped with the package (run from the
repository root; ``<DIR>`` is any output directory, ~4.5 min each, ``--procs``
defaults to 12). The output ``kernels`` array is deterministic (fixed seed):

  35 mm f/2 (EFL 35.0, EPD 17.5, half field 31.7 deg are the defaults):
    conda run -n optiland python scripts/build_psf/build_raytrace_tensor.py \
        --patent-lens scripts/build_psf/lenses/us3006249_ex2.json \
        --fu 0.4 --rays-grid 1600 --seed 24 \
        --gt-python "conda run -n isummicron python" \
        --out <DIR>/psf_lens35_us3006249_fu0.4.npz

  50 mm f/2 (the focal length, pupil and field are set through the environment):
    ISUMMICRON_BUILD_PSF_EFL_MM=50 ISUMMICRON_BUILD_PSF_EPD_MM=25 ISUMMICRON_BUILD_PSF_HALF_FIELD_DEG=23.3962047 \
    conda run -n optiland python scripts/build_psf/build_raytrace_tensor.py \
        --patent-lens scripts/build_psf/lenses/optiland_doublegauss_50f2.json \
        --fu 0.4 --rays-grid 1600 --seed 24 \
        --gt-python "conda run -n isummicron python" \
        --out <DIR>/psf_lens50_doublegauss_fu0.4.npz

Schema 2 (s35 signed front-of-focus, layout L-sep; locked-spec-s35.md §2/§3 A2):
add ``--schema 2 --front-diopters LIST`` (comma list, strictly increasing and
positive; the resolved list is stored and printed). The v1 back block keeps its
bytes, keys, cache names and box (gate G-B hard-checks it against the v1 pin;
a miss is a STOP); the front nodes arrive in ``kernels_front`` with their own
box, E9 RNG keys and G-S/G-E/G-N/G-D/G-T/G-B/G-P/G-Z/G-X gates, each printing
its node counts split ``back=..., front=...``. ``--self-test-front`` plants the
§2 mutation defects into copies of the built front block (npz + ray cache, no
new trace) and requires each to fail, naming its gate. The default (no
``--schema``) build stays file-md5 identical to v1.

Lens identity (s38): ``--lens-key ID`` (the ``LENS_ARTIFACTS`` id; the lens JSON must carry
the same ``"lens_id"``, and its ``half_field_deg`` must equal the build's half field) selects the G-B pins and the front-build string by name instead of by
EFL, and makes ``--patent-lens`` default to ``--lens``. ``--first-build`` bootstraps an unpinned
lens (G-B, G-B-FAR, G-B-FRONT = N/A; G-B-D0 stays live). The new lens:
    ISUMMICRON_BUILD_PSF_EFL_MM=35 ISUMMICRON_BUILD_PSF_EPD_MM=17.5 ISUMMICRON_BUILD_PSF_HALF_FIELD_DEG=14.2775 \
    conda run -n optiland python scripts/build_psf/build_raytrace_tensor.py \
        --lens scripts/build_psf/lenses/us2500046_fig2.json --lens-key petzval35 --first-build \
        --schema 2 --fu 0.4 --rays-grid 1600 --seed 24 \
        --front-diopters 0.1,0.2,0.3,0.4,0.6,0.8,1.0,1.2,1.4,1.6,1.8,2.0 \
        --back-diopters 0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap \
        --gt-python "conda run -n isummicron python" --out <DIR>/psf_lenspetzval35_us2500046_fu0.4.npz

Design:
  * lens scaled to the target EFL/EPD, robust ray aiming, 550 nm;
  * Fu-rule clear semi-diameters are derived ONCE on the prescription given by
    ``--patent-lens`` and reused verbatim for ``--lens`` (0.95|R| cap re-checked);
  * focus at 0.7 m from the entrance pupil (on-axis RMS minimum), sensor frozen;
  * fields tan(theta) = r_center * tan(half field); objects at the schema
    object distances measured from the entrance pupil;
  * ~2e6 stratified-jittered pupil cells per node (``--rays-grid`` squared cells
    over the launch pupil); cells that cannot contain survivors are skipped
    (same cell density, verified against the survivor bounding box);
  * rays centred on the chief ray; d_out = outward displacement, d_tan = dx;
  * the PSF is never cropped, clipped or smoothed: the kernel box is sized to
    the PSF (one odd size for all nodes) and the in-box energy is reported.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import multiprocessing as mp
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

import _gates as gates_mod  # noqa: E402
import _lens_common as lc  # noqa: E402
from _lens_common import be  # noqa: E402

OVER = 1.6            # launch pupil = OVER x nominal EPD, so the stop SD does the clipping
SEED = 24             # default; overridden by --seed (the shipped tensors use 24)
PITCH_FACTOR = 1.4422  # pitch_um = EFL_um * 1.4422 / 5712 (A17.5 rule)
CORPUS_REF = 5712
CHUNK_ROWS = 100
MIN_BOX = 183


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_sha() -> str:
    """HEAD at build time; suffixed ``-dirty`` if scripts/build_psf or summicron/psf_model are modified."""
    try:
        sha = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        st = subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain", "--", "scripts/build_psf", "summicron/psf_model"],
            text=True).strip()
        return sha + ("-dirty" if st else "")
    except Exception:
        return "unknown"


def check_lens_gates(lens, path):
    """Refuse a lens JSON that recorded gate failures or lacks all-true optimiser gates."""
    fails = lens.get("gate_failures")
    if fails:
        raise SystemExit(f"refusing lens {path}: gate_failures={fails}")
    gates = (lens.get("optimisation") or {}).get("gates")
    if gates is not None and not all(gates.values()):
        bad = [k for k, v in gates.items() if not v]
        raise SystemExit(f"refusing lens {path}: optimiser gates not all true: {bad}")


def shipped_axes(back_d=None):
    """Schema axes (``ray_kernel`` constants): edges, bin centres, object distances (m)."""
    rk = import_ray_kernel()
    edges = rk.RADIAL_EDGES.astype(np.float64)
    dist = rk.OBJECT_DISTANCES_M.astype(np.float64)
    if back_d is not None:
        dist = gates_mod.back_axes_from_diopters(back_d, float(dist[0]), float(dist[-1]))
        if len(dist) != len(rk.OBJECT_DISTANCES_M):
            raise SystemExit(f"FAIL: --back-diopters must give {len(rk.OBJECT_DISTANCES_M) - 1} nodes "
                             f"(schema D = {len(rk.OBJECT_DISTANCES_M)}); got {len(dist) - 1}")
    return edges, 0.5 * (edges[:-1] + edges[1:]), dist


# --------------------------------------------------------------------------- optic
def make_traced_optic(lens_json, sd, bfd=None):
    """Optic at EFL 35 / EPD 17.5 with Fu-rule apertures, robust aiming, EPD x OVER."""
    tab = lc.to_table(lc.load_lens(lens_json))
    o, s = lc.scaled_optic(tab, aiming="robust")
    o.set_thickness(1e10, 0)
    epl = float(o.paraxial.EPL())
    clamped = lc.apply_sd(o, sd)
    o.set_aperture("EPD", lc.EPD_TARGET * OVER)
    if bfd is not None:
        o.set_thickness(bfd, len(tab))
    return o, tab, s, epl, clamped


def find_focus(o, ni, epl, s_ep_mm=700.0):
    from scipy.optimize import minimize_scalar
    lc.set_object(o, s_ep_mm, epl)
    o.updater.image_solve()
    b0 = float(be.to_numpy(o.surfaces[ni].thickness))
    px, py = lc.square_pupil(281)

    def f(b):
        o.set_thickness(b, ni)
        x, y, ok = lc.trace_xy(o, 0.0, px, py)
        return float(np.sqrt(np.var(x[ok]) + np.var(y[ok])))

    b = float(minimize_scalar(f, bounds=(b0 - 2, b0 + 2), method="bounded",
                              options=dict(xatol=1e-6)).x)
    o.set_thickness(b, ni)
    return b, f(b)


# --------------------------------------------------------------------------- tracing a node
def _alive_chunk(o, hy, px, py, ni, sd=None):
    r = o.trace_generic(np.zeros(len(px)), np.full(len(px), hy), px, py, lc.WL)
    x, y, i = (be.to_numpy(v) for v in (r.x, r.y, r.i))
    ok = np.isfinite(x) & np.isfinite(y) & (i > 0)
    Z = be.to_numpy(o.surface_group.z)[1:ni + 2]
    back = np.zeros(len(px), bool)
    with np.errstate(invalid="ignore"):
        back = np.any(np.diff(Z, axis=0) < -1e-9, axis=0)
    exceed = np.zeros(len(px), bool)
    if sd is not None:
        H = np.hypot(be.to_numpy(o.surface_group.x), be.to_numpy(o.surface_group.y))
        lim = np.asarray(sd[:ni + 1], dtype=float)[:, None] * (1 + 1e-6) + 1e-9
        with np.errstate(invalid="ignore"):
            exceed = np.any(H[1:ni + 1] > lim[1:ni + 1], axis=0)
    return x, y, ok, back, exceed


def trace_node(o, hy, rng_key, grid, ni, sd):
    """Trace one node. Returns (x, y, stats) for survivors (mm image coordinates)."""
    # coarse pass -> survivor bounding box in launch-pupil coordinates
    cpx, cpy = lc.square_pupil(281)
    _, _, cok, _, _ = _alive_chunk(o, hy, cpx, cpy, ni)
    if cok.sum() < 20:
        raise RuntimeError("coarse pass: <20 surviving rays (node dead)")
    cell = 2.0 / grid
    margin = 0.03 + 4 * cell
    x0, x1 = cpx[cok].min() - margin, cpx[cok].max() + margin
    y0, y1 = cpy[cok].min() - margin, cpy[cok].max() + margin
    ia0, ia1 = max(0, int(np.floor((x0 + 1) / cell))), min(grid, int(np.ceil((x1 + 1) / cell)))
    ib0, ib1 = max(0, int(np.floor((y0 + 1) / cell))), min(grid, int(np.ceil((y1 + 1) / cell)))
    rng = np.random.default_rng(rng_key)
    xs, ys, pxs, pys = [], [], [], []
    n_launched = n_back = n_exc = 0
    for rs in range(ib0, ib1, CHUNK_ROWS):
        re = min(ib1, rs + CHUNK_ROWS)
        rows = np.arange(rs, re)
        cols = np.arange(ia0, ia1)
        CC, RR = np.meshgrid(cols, rows)
        u = rng.random(CC.shape)
        v = rng.random(CC.shape)
        px = (CC + u) * cell - 1.0
        py = (RR + v) * cell - 1.0
        m = px ** 2 + py ** 2 <= 1.0
        px, py = px[m], py[m]
        n_launched += px.size
        x, y, ok, back, exc = _alive_chunk(o, hy, px, py, ni, sd)
        n_back += int((back & ok).sum())
        n_exc += int((exc & ok).sum())
        xs.append(x[ok])
        ys.append(y[ok])
        pxs.append(px[ok])
        pys.append(py[ok])
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    px = np.concatenate(pxs)
    py = np.concatenate(pys)
    if x.size < 1000:
        raise RuntimeError(f"only {x.size} surviving rays")
    # survivors must not touch the box edge (bbox adequacy) nor the launch rim
    edge = 2 * cell
    if (px.min() < x0 - 1e-12 + edge and x0 > -1 + edge) or (px.max() > x1 - edge and x1 < 1 - edge) \
            or (py.min() < y0 + edge and y0 > -1 + edge) or (py.max() > y1 - edge and y1 < 1 - edge):
        raise RuntimeError("survivors reach the traced-region boundary; widen margin")
    rim = float((np.hypot(px, py) > 0.95).mean())
    if rim > 0.0:
        raise RuntimeError(f"survivors reach the launch-pupil rim (frac {rim:.4f}); raise OVER")
    if n_back or n_exc:
        raise RuntimeError(f"mechanically infeasible rays survive: {n_back} backward z-step, "
                           f"{n_exc} beyond a semi-diameter (of {x.size})")
    # centring: chief ray, else nominal-EPD centroid
    cx, cy, cok1, _, _ = _alive_chunk(o, hy, np.zeros(1), np.zeros(1), ni)
    if cok1[0]:
        xc, yc, ref = float(cx[0]), float(cy[0]), "chief"
    else:
        nom = np.hypot(px, py) <= 1.0 / OVER
        xc, yc, ref = float(x[nom].mean()), float(y[nom].mean()), "centroid(nominal EPD; chief vignetted)"
    sgn = np.sign(yc) if (hy != 0 and yc != 0) else 1.0
    d_out = (y - yc) * sgn        # +y field: image y negative -> d_out = -dy
    d_tan = x - xc
    area_nom = np.pi / OVER ** 2
    T = x.size * 4.0 / (grid ** 2) / area_nom        # density grid^2/4 per unit area
    stats = dict(n_launched=int(n_launched), n_alive=int(x.size), T=float(T), ref=ref,
                 xc=xc, yc=yc, unphysical_frac=float(n_back / x.size),
                 cells=[ia0, ia1, ib0, ib1])
    return d_out.astype(np.float64), d_tan.astype(np.float64), stats


def worker(args):
    (lens_json, sd, ridx, rc, bfd, dists, grid, cache_dir, fu, seed) = args
    out = []
    for d, sm in enumerate(dists):
        node = f"r{ridx:02d}_d{d:02d}"
        try:
            t0 = time.time()
            o, tab, s, epl, _ = make_traced_optic(lens_json, sd, bfd)   # fresh optic: nodes independent
            ni = len(tab)
            lc.set_object(o, sm * 1000.0, epl)
            o.set_thickness(bfd, ni)
            dout, dtan, st = trace_node(o, rc, [seed, ridx, d], grid, ni, sd)
            st.update(node=node, r=ridx, d=d, seconds=time.time() - t0)
            np.savez(Path(cache_dir) / f"{node}.npz", d_out=dout, d_tan=dtan)
            out.append(st)
        except Exception as e:  # fail loudly with the node id
            raise RuntimeError(f"node {node} (r_center={rc:.4f}, s={sm} m): {type(e).__name__}: {e}") from e
    return out


def worker_front(args):
    """Trace the schema-2 front nodes of one field bin (E9).

    ``nodes`` is ``[(k, delta_d, od_m), ...]``; the RNG key is
    ``front_rng_key(seed, r, delta_d)`` (value-derived, disjoint from the back
    keys) and the cache name is ``front_cache_name(r, k)``. Nodes whose cache
    file already exists are skipped, so a schema-2 ``--reuse-cache`` build
    reuses a verified back cache and traces only the missing front nodes.
    The object distance is read back from the traced optic (surface-0 thickness
    plus the entrance-pupil shift) for G-Z.
    """
    (lens_json, sd, ridx, rc, bfd, nodes, grid, cache_dir, fu, seed) = args
    out = []
    for (k, delta_d, od_m) in nodes:
        node = gates_mod.front_cache_name(ridx, k)
        cpath = Path(cache_dir) / f"{node}.npz"
        gk = np.asarray(gates_mod.front_rng_key(seed, ridx, delta_d))
        if cpath.exists():
            # reuse only a cache traced with the SAME key, grid and seed; its stats
            # (written into the npz at trace time) are returned so a partial run
            # never leaves the build without stats. A corrupt/short file (run killed
            # mid-savez) counts as stale: it is deleted and re-traced.
            same = False
            try:
                with np.load(cpath) as z:
                    files = z.files
                    same = ("grid" in files and "seed" in files and "rng_key" in files
                            and "od_readback_m" in files and "T" in files
                            and int(z["grid"]) == int(grid) and int(z["seed"]) == int(seed)
                            and np.array_equal(z["rng_key"], gk))
                    if same:
                        st = dict(node=node, r=ridx, k=int(k), delta_d=float(delta_d),
                                  od_m=float(od_m), seconds=0.0,
                                  od_readback_m=float(z["od_readback_m"]),
                                  T=float(z["T"]), n_alive=int(z["n_alive"]),
                                  n_launched=int(z["n_launched"]),
                                  xc=float(z["xc"]), yc=float(z["yc"]),
                                  unphysical_frac=float(z["unphysical_frac"]),
                                  cells=[int(c) for c in z["cells"]])
            except Exception:  # noqa: BLE001  # corrupt npz -> stale, re-trace
                same = False
            if same:
                out.append(st)
                continue
            cpath.unlink()
        try:
            t0 = time.time()
            o, tab, s, epl, _ = make_traced_optic(lens_json, sd, bfd)   # fresh optic: nodes independent
            ni = len(tab)
            lc.set_object(o, od_m * 1000.0, epl)
            o.set_thickness(bfd, ni)
            dout, dtan, st = trace_node(o, rc, list(gk), grid, ni, sd)
            od_read = (float(be.to_numpy(o.surfaces[0].thickness)) + epl) / 1000.0
            st.update(node=node, r=ridx, k=int(k), delta_d=float(delta_d), od_m=float(od_m),
                      od_readback_m=float(od_read), seconds=time.time() - t0)
            np.savez(cpath, d_out=dout, d_tan=dtan, grid=int(grid), seed=int(seed),
                     rng_key=gk, od_readback_m=float(od_read), T=float(st["T"]),
                     n_alive=int(st["n_alive"]), n_launched=int(st["n_launched"]),
                     xc=float(st["xc"]), yc=float(st["yc"]),
                     unphysical_frac=float(st["unphysical_frac"]),
                     cells=np.asarray(st["cells"], dtype=np.int64))
            out.append(st)
        except Exception as e:  # fail loudly with the node id
            raise RuntimeError(f"front node {node} (r_center={rc:.4f}, delta_d={delta_d} D): "
                               f"{type(e).__name__}: {e}") from e
    return out


# --------------------------------------------------------------------------- helpers
def import_ray_kernel():
    return importlib.import_module("summicron.psf_model.ray_kernel")


def load_node_front(cache_dir, r, k):
    with np.load(Path(cache_dir) / f"{gates_mod.front_cache_name(r, k)}.npz") as z:
        return z["d_out"], z["d_tan"]


def node_parity_um(o, ni, epl, bfd, hy, dist_m):
    """G-P pupil parity (research-A §4.1): the area-weighted regression slope of
    the outward image displacement against the meridional pupil coordinate, in um
    per unit pupil coordinate, fitted on the full 2-D launch-pupil disc.

    Sign convention: the on-axis sign is normalised to the off-axis convention,
    positive = the back-of-focus orientation, negative = the pupil image
    inverted relative to it (front of focus).
    """
    lc.set_object(o, dist_m * 1000.0, epl)
    o.set_thickness(bfd, ni)
    _, cy, cok, _, _ = _alive_chunk(o, hy, np.zeros(1), np.zeros(1), ni)
    if cok[0]:
        yc = float(cy[0])
    else:
        qx, qy = lc.square_pupil(281)
        _, yy, ok = lc.trace_xy(o, hy, qx, qy)
        yc = float(yy[ok].mean()) if ok.any() else 0.0
    # off-axis: the trace_node outward convention (sign of the chief height);
    # on axis the normalisation to that convention flips the raw slope.
    sgn = float(np.sign(yc)) if (hy != 0.0 and yc != 0.0) else -1.0
    gqx, gqy = lc.square_pupil(401)
    _, yy, ok = lc.trace_xy(o, hy, gqx, gqy)
    if int(ok.sum()) < 50:
        raise RuntimeError(f"parity scan: only {int(ok.sum())} surviving rays")
    slope = float(np.polyfit(gqy[ok], sgn * (yy[ok] - yc), 1)[0])
    return slope * 1e3


# ------------------------------------------------------------ front gate checks
# ONE implementation shared by the build-gate path and the mutation self-test
# (--self-test-front): the self-test re-runs THESE functions on planted copies,
# so a wrong constant or a skipped node in a gate is caught by the self-test
# rather than hidden by a duplicated predicate (locked-spec-s35.md §2 Builder).

FRONT_GE_INBOX = 0.995      # §2 Builder G-E: in-box >= 99.5% over the front block
FRONT_GT_L1_TOL = 1e-6      # the v1 G-T tolerance (1e-6, base build_raytrace_tensor.py); kernels_front L1 = 1 per (r, k)


def front_ge_problems(outside_arr, kf, R, F):
    """G-E front: in-box >= 99.5% from the rays' outside fractions at the block
    box, and the outer 2 px ring of every stored kernel < 1e-3.
    Returns (probs, n_eval, metrics)."""
    probs, n_eval, ring = [], 0, 0.0
    kfa = np.asarray(kf)
    for r in range(R):
        for k in range(F):
            n_eval += 1
            ring = max(ring, ring_energy(kfa[r, k].astype(np.float64)))
    inbox = 1.0 - float(np.asarray(outside_arr).max())
    if inbox < FRONT_GE_INBOX:
        probs.append(f"G-E front in-box {100 * inbox:.3f}% < {100 * FRONT_GE_INBOX:.1f}%")
    if not ring < 1e-3:
        probs.append(f"G-E front outer-2px ring {ring:.2e} >= 1e-3")
    return probs, n_eval, {"inbox_min": inbox, "ring_max": ring}


def front_gn_problems(cache, rk, R, F, n2048_f, pitch2048_mm):
    """G-N front: split-half rel L2 at 2048 <= 3% for every (r, k).
    Returns (gn array (R, F), probs, n_eval, bad_nodes)."""
    gn = np.zeros((R, F))
    probs = []
    n_eval = 0
    for r in range(R):
        for k in range(F):
            n_eval += 1
            dout, dtan = load_node_front(cache, r, k)
            kA = rk.rays_to_kernel(dout[0::2], dtan[0::2], pitch2048_mm, size=n2048_f)
            kB = rk.rays_to_kernel(dout[1::2], dtan[1::2], pitch2048_mm, size=n2048_f)
            kfm = 0.5 * (kA + kB)
            gn[r, k] = float(np.linalg.norm(kA - kB) / np.linalg.norm(kfm))
    bad_nodes = [(int(r_), int(k_)) for (r_, k_) in np.argwhere(gn > 0.03)]
    for (r_, k_) in bad_nodes[:6]:
        probs.append(f"G-N front {gates_mod.front_cache_name(r_, k_)} split-half "
                     f"{float(gn[r_, k_]):.4f} > 3%")
    return gn, probs, n_eval, bad_nodes


def front_gt_problems(kf, rk):
    """G-T front: L1 = 1 (tolerance FRONT_GT_L1_TOL), no NaN, min >= 0, no exact
    delta in the front block. Returns (probs, n_eval, metrics)."""
    probs = []
    kfa = np.asarray(kf)
    R_, F_ = int(kfa.shape[0]), int(kfa.shape[1])
    l1 = float(np.abs(kfa.astype(np.float64).sum(axis=(2, 3)) - 1).max())
    if l1 > FRONT_GT_L1_TOL:
        probs.append(f"G-T front L1 max err {l1:.2e} > {FRONT_GT_L1_TOL:.0e}")
    if bool(np.isnan(kfa).any()):
        probs.append("G-T front contains NaN")
    if not bool(kfa.min() >= 0):
        probs.append(f"G-T front min {float(kfa.min()):.2e} < 0")
    delta = rk.make_delta(int(kfa.shape[2])).astype(np.float32)
    n_eval = 0
    for r in range(R_):
        for k in range(F_):
            n_eval += 1
            if np.array_equal(kfa[r, k], delta):
                probs.append(f"G-T delta in the front block at "
                             f"{gates_mod.front_cache_name(r, k)}")
    return probs, n_eval, {"l1_max": l1,
                          "has_delta": any(p.startswith("G-T delta") for p in probs)}


def front_gd_problems(kf, cache, rk, R, F, n_box, pitch_mm):
    """G-D front consistency: every stored front kernel must equal the
    renormalised float32 splat of its cached rays (the assembler's exact path).
    Returns (probs, n_eval, bad_names)."""
    probs = []
    bad = []
    kfa = np.asarray(kf)
    n_eval = 0
    for r in range(R):
        for k in range(F):
            n_eval += 1
            dout, dtan = load_node_front(cache, r, k)
            kk = rk.rays_to_kernel(dout, dtan, pitch_mm, size=n_box)
            kk = (kk / kk.sum()).astype(np.float32)
            if not np.array_equal(kk, kfa[r, k]):
                bad.append(gates_mod.front_cache_name(r, k))
                probs.append(f"G-D stored front kernel {gates_mod.front_cache_name(r, k)} "
                             f"does not equal the cached-rays splat")
    return probs, n_eval, bad


def front_gz_problems(od_map, focus_m, front_d, R, F):
    """G-Z: each front node's object distance read back from the traced optic is
    nearer than the focus and matches 1/(1/focus + delta_d) to 1e-9 m."""
    probs = []
    for r in range(R):
        for k in range(F):
            od = float(od_map[(r, k)])
            if not gates_mod.gz_distance_ok(od, focus_m, front_d[k]):
                probs.append(f"G-Z front node {gates_mod.front_cache_name(r, k)} od {od:.6f} m "
                             f"!= 1/(1/{focus_m} + {front_d[k]}) m or not nearer than the focus")
    return probs


GB_LENS_EFL = (35.0, 50.0)          # the shipped lenses the v1 pins exist for


def read_artifact_pins(name):
    """AST-read the module-level dict ``name`` from ``summicron/render/_artifacts.py`` (the
    optiland env never imports ``summicron.render``); STOP if absent."""
    import ast
    src = (ROOT / "summicron" / "render" / "_artifacts.py").read_text()
    pins = None
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None:
            tgts = n.targets if isinstance(n, ast.Assign) else [n.target]
            if name in [t.id for t in tgts if isinstance(t, ast.Name)]:
                pins = ast.literal_eval(n.value)
    if not pins:
        raise SystemExit(f"FAIL: G-B STOP: could not read {name} from summicron/render/_artifacts.py")
    return pins


def gb_expected_sha(efl_mm, lens_key=None):
    """G-B (locked-spec-s35.md §2): the v1 pin that the assembled back ``kernels``
    must match (a miss is a STOP).

    ``KERNELS_SHA256`` is read from ``summicron/render/_artifacts.py`` by AST
    parsing (the optiland env never imports ``summicron.render``); the lens is
    the nearest shipped EFL within 0.5 mm, otherwise STOP. s38: an explicit
    ``lens_key`` selects the pin by identity (no EFL lookup; missing pin = STOP).
    """
    pins = read_artifact_pins("KERNELS_SHA256")
    if lens_key is not None:
        if str(lens_key) not in pins:
            raise SystemExit(f"FAIL: G-B STOP: no kernels_sha256 pin for lens {str(lens_key)!r}")
        return str(pins[str(lens_key)]), str(lens_key)
    key = min(GB_LENS_EFL, key=lambda e: abs(e - float(efl_mm)))
    if abs(key - float(efl_mm)) > 0.5:
        raise SystemExit(f"FAIL: G-B STOP: no v1 kernels_sha256 pin for EFL {efl_mm} mm "
                         f"(pins exist only for {GB_LENS_EFL})")
    lens_key = str(int(key))
    return str(pins[lens_key]), lens_key


def shipped_back_diopters(lens_key):
    """``back_diopters`` stored in the shipped file for ``lens_key`` (None if the file or key is
    absent, as for every 0.5.3 file): the only way a custom back list can become a real G-B."""
    table = read_artifact_pins("LENS_ARTIFACTS")     # the pinned lens -> file target
    if str(lens_key) not in table:
        return None
    path = ROOT / "summicron" / "_artifacts" / table[str(lens_key)]
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        return [float(v) for v in z["back_diopters"]] if "back_diopters" in z.files else None


def shipped_far_digests(table):
    """s39b item 13: ``{key: sha256(float32 kernels[:, -1])}`` of every shipped npz in the
    ``LENS_ARTIFACTS`` table; None for a file that is missing, unreadable or schema 1.0 (no
    ``kernels_front``), which ``_gates`` turns into a hard fail."""
    out = {}
    for key, fname in table.items():
        try:
            with np.load(ROOT / "summicron" / "_artifacts" / fname, allow_pickle=False) as z:
                if "kernels_front" not in z.files:
                    out[str(key)] = None
                    continue
                far = np.ascontiguousarray(z["kernels"][:, -1], dtype=np.float32)
            out[str(key)] = hashlib.sha256(far.tobytes()).hexdigest()
        except Exception:
            out[str(key)] = None
    return out


def need_half_px(dout, dtan, pitch_mm):
    """99.5th percentile of Chebyshev displacement (px) -> half box needed."""
    cheb = np.maximum(np.abs(dout), np.abs(dtan)) / pitch_mm
    return float(np.percentile(cheb, 99.5)), float(np.percentile(cheb, 99.9)), float(cheb.max())


def ring_energy(k, w=2):
    m = np.ones_like(k, bool)
    m[w:-w, w:-w] = False
    return float(k[m].sum())


def load_node(cache_dir, r, d):
    with np.load(Path(cache_dir) / f"r{r:02d}_d{d:02d}.npz") as z:
        return z["d_out"], z["d_tan"]


def collimated_epd_and_tscale(o, ni):
    """Real collimated EPD (largest passing surface-1 height x2) and the factor that
    re-normalises T from the nominal launch disc to that EPD. Metadata only."""
    from optiland.rays import RealRays
    o.set_thickness(1e10, 0)
    n = 6001
    h = np.linspace(0.0, 1.6 * lc.EPD_TARGET / 2, n)
    r = RealRays(np.zeros(n), h, np.full(n, -1.0), np.zeros(n), np.zeros(n), np.ones(n),
                 np.ones(n), np.full(n, lc.WL))
    o.surface_group.trace(r)
    ok = (be.to_numpy(r.i) > 0) & np.isfinite(be.to_numpy(r.y))
    hmax = float(h[ok].max())
    lc.set_object(o, 1e7, float(o.paraxial.EPL()))
    o.trace_generic(np.zeros(1), np.zeros(1), np.zeros(1), np.array([1.0 / OVER]), lc.WL)
    h1_nom = float(be.to_numpy(o.surface_group.y)[1, 0])
    return 2 * hmax, h1_nom, gates_mod.t_scale(h1_nom, 2 * hmax)


def marginal_disc_um(o, ni):
    """Independent real-ray reference for G-S (on axis, current object/sensor of ``o``).

    Dense 1-D meridional scan of the whole launch pupil (0..1, 8001 rays, bisect-refined
    stop edge): returns (full disc diameter = 2*max|y| at the sensor in um, stop-edge
    marginal-ray diameter in um). The scan max is the gate reference: it follows real
    spherical aberration (zonal rays can exceed the marginal ray) but shares no sampling
    or percentile logic with the 2-D tensor trace. The edge value is information only."""
    ps = np.linspace(0.0, 1.0, 8001)
    x, y, ok = lc.trace_xy(o, 0.0, np.zeros_like(ps), ps)
    idx = np.where(ok)[0]
    lo = ps[idx.max()]
    hi = ps[min(idx.max() + 1, len(ps) - 1)]
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        _, _, okm = lc.trace_xy(o, 0.0, np.zeros(1), np.array([mid]))
        if okm[0]:
            lo = mid
        else:
            hi = mid
    _, ye, _ = lc.trace_xy(o, 0.0, np.zeros(1), np.array([lo]))
    return 2e3 * float(np.abs(y[ok]).max()), 2e3 * abs(float(ye[0]))


def thin_lens_diameter(A, f, s0, s):
    return A * f * abs(s - s0) / (s * (s0 - f))


def apply_pitch_meta(meta, pitch_mult):
    """s41: a coarse build (mult > 1) stores its own reference long edge and the multiplier;
    mult 1 leaves the meta dict exactly as before."""
    if pitch_mult > 1:
        meta["corpus_ref_long_edge"] = np.array(5712 // pitch_mult, dtype=np.int64)
        meta["pitch_mult"] = np.array(pitch_mult, dtype=np.int64)
    return meta


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lens", default=None,
                    help="lens JSON to trace (default: the --patent-lens file)")
    ap.add_argument("--fu", type=float, required=True)
    ap.add_argument("--rays-grid", type=int, default=1600)
    ap.add_argument("--out", required=True, help="output tensor path (.npz, compressed)")
    ap.add_argument("--patent-lens", default=None,
                    help="reference prescription for the Fu-rule apertures (default: the lens 35 "
                         "JSON; with --lens-key: the --lens file, and a different one is refused)")
    ap.add_argument("--lens-key", default=None,
                    help="s38: lens id (the LENS_ARTIFACTS key; must equal the JSON \"lens_id\"); "
                         "selects the G-B pins by identity instead of by EFL")
    ap.add_argument("--first-build", action="store_true",
                    help="s38: bootstrap an unpinned lens (requires --lens-key and --schema 2): "
                         "G-B / G-B-FAR / G-B-FRONT are N/A, G-B-D0 stays a gate")
    ap.add_argument("--seed", type=int, default=SEED, help="ray-jitter seed (shipped tensors: 24)")
    ap.add_argument("--gt-python", default=None,
                    help="interpreter (shell-split) that can import summicron, used for the "
                         "load_tensor gate; default: this interpreter")
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--reuse-cache", action="store_true", help="skip tracing; reuse cached rays")
    ap.add_argument("--verify-nodes", type=int, default=6,
                    help="G-D: re-trace this many random nodes and compare ray hashes")
    ap.add_argument("--schema", type=int, choices=(1, 2), default=1,
                    help="tensor schema; 2 adds the signed front-of-focus block (layout L-sep, "
                         "locked-spec-s35.md §2). The default 1 build stays file-md5 identical to v1")
    ap.add_argument("--front-diopters", default=None,
                    help="comma-separated front diopters (D), strictly increasing and positive; "
                         "required with --schema 2; the resolved list is stored and printed")
    ap.add_argument("--back-diopters", default=None,
                    help="s37: comma list of the 10 traced BACK nodes in diopters behind the 0.7 m focus, "
                         "strictly increasing; the token 'cap' = the 20 m far end (1.3786 D). Default: "
                         "the shipped geometric-in-metres list (reproduces the 0.5.3 back block). "
                         "Every node is a real trace; G-B (v1 byte pin) is reported N/A for a custom list, and G-B-FAR / G-B-FRONT gate the far node and the front block instead. Requires --schema 2")
    ap.add_argument("--self-test-front", action="store_true",
                    help="schema 2 only: plant each mutation-self-test defect into a copy of the "
                         "built front block (§2 Builder; npz + ray cache, no new trace) and require "
                         "each to fail, naming its gate")
    ap.add_argument("--pitch-mult", type=int, choices=(1, 2), default=1,
                    help="s41: stored-pitch multiplier. 1 = the shipped full-pitch build (reference long edge 5712). "
                         "2 = a coarse build (pitch x2, reference 2856: boxes about half size, kernels fit the "
                         "fast engines); the file then stores corpus_ref_long_edge and pitch_mult, and the "
                         "renderer refuses sizes above reference * 0.95")
    ap.add_argument("--gx-m", type=float, default=gates_mod.G_X_M_DEFAULT,
                    help="G-X multiple m (E10; proposed 3, measured in the A2 smoke)")
    a = ap.parse_args()
    global CORPUS_REF
    CORPUS_REF = 5712 // a.pitch_mult               # s41: runtime stored-pitch reference
    if a.lens_key is None:
        a.patent_lens = a.patent_lens or str(lc.PATENT_JSON)
        a.lens = a.lens or a.patent_lens
    else:
        a.lens = a.lens or a.patent_lens
        if not a.lens:
            raise SystemExit("FAIL: --lens-key requires --lens")
        if a.patent_lens and Path(a.patent_lens).resolve() != Path(a.lens).resolve():
            raise SystemExit(f"FAIL: --lens-key: --patent-lens {a.patent_lens} differs from "
                             f"--lens {a.lens}; a keyed lens derives its apertures on itself")
        a.patent_lens = a.lens
    seed = a.seed
    front_d = []
    if a.schema == 2:
        if not a.front_diopters:
            raise SystemExit("FAIL: --schema 2 requires --front-diopters (locked-spec-s35.md §2)")
        toks = a.front_diopters.replace(" ", "").split(",")
        if any(t == "" for t in toks):
            raise SystemExit(f"FAIL: --front-diopters has an empty entry; expected a comma "
                             f"list of positive, strictly increasing floats, got "
                             f"{ascii(a.front_diopters)}")
        try:
            front_d = [float(t) for t in toks]
        except ValueError as e:
            raise SystemExit(f"FAIL: --front-diopters is not a comma list of floats: {e} "
                             f"in {ascii(a.front_diopters)}")
        if not front_d:
            raise SystemExit("FAIL: --front-diopters resolved to an empty list")
        if not all(np.isfinite(v) and v > 0.0 for v in front_d) or any(
                b_ <= a_ for a_, b_ in zip(front_d, front_d[1:])):
            raise SystemExit(f"FAIL: --front-diopters must be strictly increasing and positive; "
                             f"got {ascii(a.front_diopters)}")
    else:
        if a.front_diopters:
            raise SystemExit("FAIL: --front-diopters is only valid with --schema 2")
        if a.self_test_front:
            raise SystemExit("FAIL: --self-test-front requires --schema 2")
    if a.schema == 2 and a.gx_m < gates_mod.G_X_M_DEFAULT:
        raise SystemExit(f"FAIL: --gx-m {a.gx_m} is below the E10 proposed multiple "
                         f"m = {gates_mod.G_X_M_DEFAULT}; the G-X ceiling is never lowered "
                         "(a real front node failing it is a STOP for the user)")

    back_d = None
    if a.back_diopters is not None:            # is-not-None: '' / '  ' must refuse, not fall through
        if a.schema != 2:
            raise SystemExit("FAIL: --back-diopters requires --schema 2")
        _rk0 = import_ray_kernel()
        back_d = gates_mod.parse_back_diopters(
            a.back_diopters, float(_rk0.OBJECT_DISTANCES_M[0]), float(_rk0.OBJECT_DISTANCES_M[-1]),
            n=len(_rk0.OBJECT_DISTANCES_M) - 1)

    if a.lens_key is not None or a.first_build:   # fail before any trace
        ident = lc.load_lens(a.lens)
        gates_mod.check_lens_identity(
            a.lens_key, ident.get("lens_id"), a.first_build, a.schema,
            back_d is not None, read_artifact_pins("KERNELS_SHA256"),
            read_artifact_pins("KERNELS_FRONT_SHA256"), read_artifact_pins("LENS_ARTIFACTS"),
            env_half_field_deg=None if a.lens_key is None else lc.HALF_FIELD_DEG,
            json_half_field_deg=ident.get("half_field_deg"))

    t_all = time.time()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    name = out.stem
    cache = Path(a.cache_dir) if a.cache_dir else out.parent / f"cache_{name}"
    cache.mkdir(parents=True, exist_ok=True)
    rk = import_ray_kernel()

    lens = lc.load_lens(a.lens)
    check_lens_gates(lens, a.lens)
    variant = lens.get("prescription_variant") or ("mod1" if lens.get("modified_from_patent") else "patent")
    edges, rcent, dists = shipped_axes(back_d)
    R, D = len(rcent), len(dists)
    timings = {}

    # ---- schema 2 setup (every front behaviour branches on a.schema == 2; the
    # v1 path below is untouched and stays file-md5 identical) -----------------
    # Hard rule (locked-spec-s35.md §3 common obligation 7), applied to EVERY
    # build of this script, schema 1 included: the rule is stated on
    # summicron.__file__ itself -- check it RAW (no resolve(): a symlinked tree
    # must not be able to flip the literal prefix, and a relative PYTHONPATH
    # then fails closed). The ray_kernel paths are extra guards.
    S35_TREE = str(ROOT)   # this script's own worktree (no absolute path literals in build scripts)
    if not str(ROOT).startswith(S35_TREE):
        raise SystemExit(f"refusing: this build script must run from the s35 worktree "
                         f"{S35_TREE}; it resolved to {ROOT}")
    sm_file = str(importlib.import_module("summicron").__file__)
    if not sm_file.startswith(S35_TREE + "/"):
        raise SystemExit(f"refusing: summicron.__file__ ({sm_file}) does not start with "
                         f"{S35_TREE}/ (a gate or build must run from the s35 worktree)")
    rk_file = str(rk.__file__)
    if not rk_file.startswith(S35_TREE + "/"):
        raise SystemExit(f"refusing: ray_kernel.__file__ ({rk_file}) does not start with "
                         f"{S35_TREE}/")
    if not rk_file.startswith(str(ROOT) + "/"):
        raise SystemExit(f"refusing: summicron.psf_model.ray_kernel resolves outside this "
                         f"repo: {rk_file}")
    F = len(front_d)
    focus_m = float(dists[0])
    front_od = [1.0 / (1.0 / focus_m + dd) for dd in front_d] if a.schema == 2 else []
    if a.schema == 2:
        print(f"[{name}] schema 2; resolved front diopters (strictly increasing, positive): {front_d}")

    # ---- apertures: derived ONCE on the PATENT lens
    t0 = time.time()
    pat_tab = lc.to_table(lc.load_lens(a.patent_lens))
    o_pat, _ = lc.scaled_optic(pat_tab)
    sdinfo = lc.derive_sd(o_pat, a.fu)
    sd_fu = sdinfo["sd"]
    s_pat = lc.scale_factor(pat_tab)
    sd, sd_red = lc.enforce_mechanical(pat_tab, s_pat, sd_fu)
    print(f"[{name}] variant={variant} fu={a.fu}; Fu-rule sd_mm = {np.round(sd_fu[1:], 3).tolist()} "
          f"(stop surface {sdinfo['stop']}, capped {sdinfo['capped']})")
    print(f"[{name}] mechanical feasibility (glass edge >= {lc.MIN_EDGE_GLASS_MM} mm, air overlap 0), "
          f"derived on the patent lens; reduced semi-diameters:")
    for k, b4, af, why in sd_red:
        print(f"[{name}]    surface {k:2d}: {b4:.3f} -> {af:.3f} mm  ({why})")
    if not sd_red:
        print(f"[{name}]    (none)")
    for k, h in enumerate(sdinfo["h_axis"]):
        if k >= 1 and sd[k] < h - 1e-6:
            raise SystemExit(f"FAIL: feasible sd[{k}]={sd[k]:.3f} < on-axis f/2 marginal height {h:.3f}; "
                             "the mechanical limit would stop down the on-axis beam")
    print(f"[{name}] final sd_mm = {np.round(sd[1:], 3).tolist()}")

    # ---- focus
    o, tab, s, epl, clamped = make_traced_optic(a.lens, sd)
    ni = len(tab)
    if clamped:
        print(f"[{name}] 0.95|R| cap re-check: CLAMPED {clamped}")
    else:
        print(f"[{name}] 0.95|R| cap re-check: no clamping needed")
    # target-lens check: glass edge >= 0.3 mm, air gaps strictly non-overlapping (> 0). The 0.01 mm
    # margin is only used when deriving sd on the patent lens; a shared sd that leaves a modified
    # lens at 0.005 mm clearance is still overlap-free (the runtime backward-step check is the guard).
    ok_gap, gap_rows = lc.check_gaps(tab, s, sd, edge_glass=lc.MIN_EDGE_GLASS_MM, air_margin=0.0)
    if not ok_gap:
        for r_ in gap_rows:
            if not r_["ok"]:
                print(f"[{name}] INFEASIBLE {r_['surf']} {r_['kind']}: axial {r_['axial_mm']:.3f} mm, "
                      f"min over clear aperture {r_['min_over_clear_mm']:.3f} mm")
        raise SystemExit("FAIL: shared patent-derived semi-diameters are mechanically infeasible on this lens")
    for r_ in gap_rows:
        if not r_["ok"]:
            print(f"[{name}] gap note {r_['surf']} {r_['kind']}: axial {r_['axial_mm']:.3f} mm, "
                  f"min over clear aperture {r_['min_over_clear_mm']:.3f} mm")
    bfd, rms_ax = find_focus(o, ni, epl)
    efl = float(o.paraxial.f2())
    epd = float(o.paraxial.EPD()) / OVER
    print(f"[{name}] EFL={efl:.4f} EPD={epd:.4f} EPL={epl:.4f} scale={s:.6f} "
          f"BFD(0.7 m EP-datum)={bfd:.5f} on-axis RMS={rms_ax * 1e3:.2f} um")
    timings["setup_s"] = time.time() - t0

    pitch_mm = efl * PITCH_FACTOR / CORPUS_REF          # mm (EFL_um*1.4422/5712 um -> mm)
    pitch2048_mm = pitch_mm * CORPUS_REF / 2048.0
    print(f"[{name}] pitch@{CORPUS_REF} = {pitch_mm * 1e3:.4f} um; @2048 = {pitch2048_mm * 1e3:.4f} um")

    # ---- trace
    t0 = time.time()
    stats = {}
    back_ctx = gates_mod.back_cache_context(dists, seed, a.rays_grid, Path(str(a.lens)).stem)
    if not a.reuse_cache:
        jobs = [(a.lens, sd, r, float(rcent[r]), bfd, [float(x) for x in dists], a.rays_grid,
                 str(cache), a.fu, seed) for r in range(R)]
        ctx = mp.get_context("spawn")
        with ctx.Pool(min(a.procs, R)) as pool:
            for res in pool.imap_unordered(worker, jobs):
                for st in res:
                    stats[(st["r"], st["d"])] = st
                print(f"[{name}] r-bin {res[0]['r']:2d} done "
                      f"({sum(x['seconds'] for x in res):.0f} s node-time)", flush=True)
        json.dump({"context": back_ctx,
                   "nodes": {f"{k[0]},{k[1]}": v for k, v in stats.items()}},
                  open(cache / "stats.json", "w"))
    else:
        raw = json.load(open(cache / "stats.json"))
        if not isinstance(raw, dict) or "context" not in raw or "nodes" not in raw:
            raise SystemExit(f"FAIL: --reuse-cache: {cache / 'stats.json'} has no context block "
                             "(written by an older builder); its back object distances, seed, grid "
                             "and lens cannot be verified. Re-trace into a fresh cache directory")
        if not gates_mod.back_cache_context_ok(raw["context"], back_ctx):
            raise SystemExit(f"FAIL: --reuse-cache: the cached back trace context {raw['context']} "
                             f"does not match this build {back_ctx}; use a fresh cache directory")
        stats = {tuple(int(i) for i in k.split(",")): v for k, v in raw["nodes"].items()}
    timings["trace_s"] = time.time() - t0

    # ---- front trace (schema 2; NEW loop, 0..F-1, E9 keys/names) ------------
    fstats = {}
    front_grid_used = None
    if a.schema == 2:
        # never overwrite the back cache of another configuration that shares this
        # directory without an explicit --reuse-cache agreement
        if a.cache_dir and not a.reuse_cache and (cache / "stats.json").exists():
            raise SystemExit(f"FAIL: --cache-dir {cache} holds a back trace from another build; "
                             "pass --reuse-cache to reuse it, or use a fresh cache directory")
        t0 = time.time()
        fnodes = [(k, float(front_d[k]), float(front_od[k])) for k in range(F)]
        fstats_file = cache / "front_stats.json"
        front_ctx = {"front_diopters": [float(v) for v in front_d],
                     "grid": int(a.rays_grid), "seed": int(seed)}
        fstats_ok = False
        if fstats_file.exists():
            try:
                raw = json.load(open(fstats_file))
                if raw.get("context") == front_ctx and len(raw.get("nodes", {})) == R * F:
                    fstats = {tuple(int(i) for i in kk.split(",")): v
                              for kk, v in raw["nodes"].items()}
                    fstats_ok = True
            except Exception:  # noqa: BLE001
                fstats_ok = False
        if not fstats_ok:
            jobs_f = [(a.lens, sd, r, float(rcent[r]), bfd, fnodes, a.rays_grid,
                       str(cache), a.fu, seed) for r in range(R)]
            ctx = mp.get_context("spawn")
            with ctx.Pool(min(a.procs, R)) as pool:
                for res in pool.imap_unordered(worker_front, jobs_f):
                    for st in res:
                        fstats[(st["r"], st["k"])] = st
                    if res:
                        print(f"[{name}] front r-bin {res[0]['r']:2d} done "
                              f"({sum(x['seconds'] for x in res):.0f} s node-time)", flush=True)
            json.dump({"context": front_ctx,
                       "nodes": {f"{kk[0]},{kk[1]}": v for kk, v in fstats.items()}},
                      open(fstats_file, "w"))
        missing = [(r_, k_) for r_ in range(R) for k_ in range(F) if (r_, k_) not in fstats]
        if missing:
            raise SystemExit(f"FAIL: front node stats missing for {missing[:6]}"
                             f"{' ...' if len(missing) > 6 else ''}; delete the stale "
                             "front cache files (or the cache directory) and re-trace")
        front_grid_used = int(a.rays_grid)
        if a.reuse_cache:
            print(f"[{name}] note: --reuse-cache; the back block was reused from {cache} "
                  f"(the npz rays_grid metadata records the CLI grid {a.rays_grid}; front nodes "
                  f"were traced/reused at grid {front_grid_used}); G-B verifies the reused back "
                  "bytes against the v1 pin")
        timings["front_trace_s"] = time.time() - t0

    # ---- G-D (cheap path): re-trace a few random nodes and compare ray hashes
    gd_ok, gd_msgs = True, []
    if a.verify_nodes and not a.reuse_cache:
        rs = np.random.default_rng(7)
        picks = [(int(rs.integers(R)), int(rs.integers(1, D))) for _ in range(a.verify_nodes)]
        for (r, d) in picks:
            o2, tab2, _, epl2, _ = make_traced_optic(a.lens, sd, bfd)
            lc.set_object(o2, float(dists[d]) * 1000.0, epl2)
            o2.set_thickness(bfd, len(tab2))
            do2, dt2, _ = trace_node(o2, float(rcent[r]), [seed, r, d], a.rays_grid, len(tab2), sd)
            d0, t0_ = load_node(cache, r, d)
            same = np.array_equal(do2, d0) and np.array_equal(dt2, t0_)
            gd_ok &= same
            gd_msgs.append(f"r{r:02d}_d{d:02d}:{'identical' if same else 'DIFFERENT'}")

    # ---- G-D front (schema 2): the v1 picks above stay untouched (rng 7); the
    # front picks come from a SEPARATE rng and re-trace front nodes by the key
    # and the grid/seed stamped in their cache file (runs even under
    # --reuse-cache, so reused front nodes are still re-traced and verified) ----
    gd_f_ok, gd_f_msgs = True, []
    if a.schema == 2 and a.verify_nodes:
        rs_f = np.random.default_rng(8)
        picks_f = [(int(rs_f.integers(R)), int(rs_f.integers(F))) for _ in range(a.verify_nodes)]
        for (r, k) in picks_f:
            with np.load(cache / f"{gates_mod.front_cache_name(r, k)}.npz") as z:
                files = z.files
                g_grid = int(z["grid"]) if "grid" in files else int(a.rays_grid)
                g_seed = int(z["seed"]) if "seed" in files else int(seed)
            o2, tab2, _, epl2, _ = make_traced_optic(a.lens, sd, bfd)
            lc.set_object(o2, float(front_od[k]) * 1000.0, epl2)
            o2.set_thickness(bfd, len(tab2))
            do2, dt2, _ = trace_node(o2, float(rcent[r]),
                                     gates_mod.front_rng_key(g_seed, r, front_d[k]),
                                     g_grid, len(tab2), sd)
            d0f, t0f = load_node_front(cache, r, k)
            same = np.array_equal(do2, d0f) and np.array_equal(dt2, t0f)
            gd_f_ok &= same
            gd_f_msgs.append(f"{gates_mod.front_cache_name(r, k)}:{'identical' if same else 'DIFFERENT'}")

    # ---- kernel box: sized to the PSF (never clip the PSF to the box)
    t0 = time.time()
    half_need = 0.0
    p995 = np.zeros((R, D))
    p999 = np.zeros((R, D))
    for r in range(R):
        for d in range(1, D):
            dout, dtan = load_node(cache, r, d)
            h995, h999, hmax = need_half_px(dout, dtan, pitch_mm)
            p995[r, d], p999[r, d] = h995, h999
            half_need = max(half_need, h995)
    n_box = max(MIN_BOX, 2 * int(np.ceil(half_need) + 3) + 1)
    for _ in range(40):                       # also keep the outer 2 px ring < 1e-3
        worst_ring = 0.0
        for r in range(R):
            for d in range(1, D):
                dout, dtan = load_node(cache, r, d)
                k = rk.rays_to_kernel(dout, dtan, pitch_mm, size=n_box)
                worst_ring = max(worst_ring, ring_energy(k))
        if worst_ring < 1e-3:
            break
        n_box += 20 if n_box % 2 == 1 else 21
        n_box = n_box if n_box % 2 == 1 else n_box + 1
    print(f"[{name}] kernel box chosen: {n_box} x {n_box} (needed half-extent for 99.5% = "
          f"{half_need:.1f} px at {CORPUS_REF}; worst outer-2px ring {worst_ring:.2e})")

    # ---- final kernels
    kernels = np.zeros((R, D, n_box, n_box))
    outside = np.zeros((R, D))
    r99 = np.zeros((R, D))
    off_px = np.zeros((R, D))
    Tm = np.zeros((R, D))
    Tm_nominal = np.zeros((R, D))
    o_t, tab_t, _, _, _ = make_traced_optic(a.lens, sd, bfd)
    epd_coll, h1_nom, t_fac = collimated_epd_and_tscale(o_t, len(tab_t))
    print(f"[{name}] collimated EPD {epd_coll:.4f} mm; nominal-launch edge at h1 {h1_nom:.4f} mm; "
          f"T rescale x{t_fac:.4f}")
    for r in range(R):
        for d in range(D):
            st = stats[(r, d)]
            Tm_nominal[r, d] = st["T"]
            Tm[r, d] = st["T"] * t_fac
            dout, dtan = load_node(cache, r, d)
            rr = np.hypot(dout, dtan) / pitch_mm
            r99[r, d] = np.percentile(rr, 99)
            off_px[r, d] = np.hypot(st["xc"], st["yc"]) / pitch_mm   # chief height only (info)
            if d == 0:
                kernels[r, d] = rk.make_delta(n_box)
                continue
            k, outf = rk.rays_to_kernel(dout, dtan, pitch_mm, size=n_box, return_outside=True)
            kernels[r, d] = k
            outside[r, d] = outf
    pixel_pitch_um = np.full((R, D), pitch_mm * 1e3)

    # ---- front block (schema 2; NEW loops over kernels_front indexed 0..F-1,
    # the v1 loops above are untouched; E10 sizes the box to the front PSFs) ----
    n_fbox = 0
    kernels_f = None
    outside_f = p995_f = p999_f = r99_f = Tm_f = Tm_nom_f = None
    half_need_f = 0.0
    worst_ring_f = 0.0
    if a.schema == 2:
        t0f = time.time()
        half_need_f = 0.0
        p995_f = np.zeros((R, F))
        p999_f = np.zeros((R, F))
        for r in range(R):
            for k in range(F):
                dout, dtan = load_node_front(cache, r, k)
                h995, h999, _ = need_half_px(dout, dtan, pitch_mm)
                p995_f[r, k], p999_f[r, k] = h995, h999
                half_need_f = max(half_need_f, h995)
        n_fbox = gates_mod.front_box_size(half_need_f)
        for _ in range(40):                       # E10: +20 until the outer 2 px ring < 1e-3
            worst_ring_f = 0.0
            for r in range(R):
                for k in range(F):
                    dout, dtan = load_node_front(cache, r, k)
                    kk = rk.rays_to_kernel(dout, dtan, pitch_mm, size=n_fbox)
                    worst_ring_f = max(worst_ring_f, ring_energy(kk))
            if worst_ring_f < 1e-3:
                break
            n_fbox += 20 if n_fbox % 2 == 1 else 21
            n_fbox = n_fbox if n_fbox % 2 == 1 else n_fbox + 1
        print(f"[{name}] front kernel box chosen: {n_fbox} x {n_fbox} (needed half-extent for "
              f"99.5% = {half_need_f:.1f} px at {CORPUS_REF}; worst outer-2px ring {worst_ring_f:.2e})")
        kernels_f = np.zeros((R, F, n_fbox, n_fbox))
        outside_f = np.zeros((R, F))
        r99_f = np.zeros((R, F))
        Tm_f = np.zeros((R, F))
        Tm_nom_f = np.zeros((R, F))
        for r in range(R):
            for k in range(F):
                st = fstats[(r, k)]
                Tm_nom_f[r, k] = st["T"]
                Tm_f[r, k] = st["T"] * t_fac
                dout, dtan = load_node_front(cache, r, k)
                rr = np.hypot(dout, dtan) / pitch_mm
                r99_f[r, k] = np.percentile(rr, 99)
                kk, outf = rk.rays_to_kernel(dout, dtan, pitch_mm, size=n_fbox, return_outside=True)
                kernels_f[r, k] = kk
                outside_f[r, k] = outf
        timings["front_splat_s"] = time.time() - t0f

    meta = dict(
        transmission=Tm, transmission_nominal_disc=Tm_nominal,
        epd_collimated_mm=np.array(epd_coll), t_norm_note=np.array(
            "transmission = passing-bundle area / real collimated-EPD area (on axis ~1); "
            "transmission_nominal_disc = old normalisation vs the nominal launch disc"), fu=np.array(a.fu), apertures_assumed=np.array(True),
        aperture_note=np.array("Fu-rule stylised clear semi-diameters derived on the reference prescription given by --patent-lens; "
                               "Fu is a stylisation, not a measured aperture"),
        lens_citation=np.array(lens.get("citation", "")), prescription_variant=np.array(variant),
        modified_from_patent=np.array(bool(lens.get("modified_from_patent", False))),
        sd_mm=np.array(sd),
        sd_mm_index_note=np.array("sd_mm and sd_mm_fu_rule are indexed by optic surface; index 0 is the "
                                  "object surface (unused placeholder), apertures start at index 1"),
        sd_mm_fu_rule=np.array(sd_fu),
        sd_reductions=np.array(json.dumps([[k, b4, af, why] for k, b4, af, why in sd_red])),
        min_edge_glass_mm=np.array(lc.MIN_EDGE_GLASS_MM), pixel_pitch_um=pixel_pitch_um, efl_mm=np.array(efl), epd_mm=np.array(epd),
        framing_equiv_focal_mm=np.array(24.0), kernel_box=np.array(n_box, dtype=np.int64),
        rays_grid=np.array(a.rays_grid, dtype=np.int64), rng_seed=np.array(seed, dtype=np.int64),
        sensor_bfd_mm=np.array(bfd),
    )
    apply_pitch_meta(meta, a.pitch_mult)
    if back_d is not None:
        meta["object_distances_m"] = dists          # s37: the retraced back list
        meta["back_diopters"] = np.asarray([1.0 / dists[0] - 1.0 / z for z in dists[1:]])
    tdict = rk.assemble_tensor(kernels, meta)
    tdict2 = None
    gb_sha = gb_lens = None
    gb_sha_ok = True
    v2val_ok = True
    v2val_msg = "not run (schema 1)"
    if a.schema == 2:
        # G-B (NEW, hard): the assembled back kernels must equal the v1 bytes. A
        # miss is a STOP for the user (recorded in gates; the exit code below is
        # non-zero) -- never a re-pin, never a relaxed comparison.
        if a.first_build:                       # s38: no pin exists yet; never a PASS
            gb_lens, gb_sha_ok = a.lens_key, False
        else:
            gb_sha, gb_lens = gb_expected_sha(efl, a.lens_key)
            gb_sha_ok = hashlib.sha256(tdict["kernels"].tobytes()).hexdigest() == gb_sha
        try:
            optiver = importlib.metadata.version("optiland")
        except importlib.metadata.PackageNotFoundError:
            optiver = "unknown"
        front_build = (f"optiland {optiver} seed {seed} grid {front_grid_used} "
                       f"git {git_sha()} schema 2 lens {gb_lens}")
        tdict2 = rk.assemble_front_block(
            tdict, kernels_f, np.asarray(front_d, dtype=np.float64),
            front_transmission=Tm_f, front_transmission_nominal_disc=Tm_nom_f,
            front_pixel_pitch_um=np.full((R, F), pitch_mm * 1e3),
            front_build=front_build)
        try:                                  # build-side run of the v2 schema rules (§1 E10: "loader and build")
            rk.validate_v2(tdict2)
            v2val_msg, v2val_ok = "ok", True
        except Exception as e:  # noqa: BLE001
            v2val_msg, v2val_ok = f"validate_v2: {e}", False
        rk.save_tensor(out, tdict2)
    else:
        rk.save_tensor(out, tdict)
    kernels32 = tdict["kernels"]
    ksha = hashlib.sha256(kernels32.tobytes()).hexdigest()
    fsha = sha256_file(out)
    timings["splat_s"] = time.time() - t0

    # ---- gates ---------------------------------------------------------------
    gates = {}
    # G-S: exact on-axis spot diameters vs frozen-sensor thin lens (EP datum)
    o3, tab3, _, epl3, _ = make_traced_optic(a.lens, sd, bfd)
    ni3 = len(tab3)
    s0 = 700.0
    gs_rows = []
    gpx, gpy = lc.square_pupil(801)
    oc, _ = lc.scaled_optic(tab3)           # nominal-EPD optic for the thick-lens reference
    oc.set_thickness(1e10, 0)
    epl_c = float(oc.paraxial.EPL())
    for d in (1, 3, 5, 10):
        lc.set_object(o3, float(dists[d]) * 1000.0, epl3)
        o3.set_thickness(bfd, ni3)
        x, y, ok = lc.trace_xy(o3, 0.0, gpx, gpy)
        rr = np.hypot(x[ok] - x[ok].mean(), y[ok] - y[ok].mean())
        dia = 2e3 * np.percentile(rr, 99.9)
        thin = 1e3 * thin_lens_diameter(epd, efl, s0, float(dists[d]) * 1000.0)
        marg, marg_edge = marginal_disc_um(o3, ni3)
        # informational: the lens's own paraxial prediction (image shift / working F#)
        o3.updater.image_solve()
        b_s = float(be.to_numpy(o3.surfaces[ni3].thickness))
        par = 1e3 * abs(b_s - bfd) / (2.0 * (1.0 + float(abs(o3.paraxial.magnification()))))
        o3.set_thickness(bfd, ni3)
        # thick-lens reference: defocus at the frozen sensor x exit-pupil diameter / (XP -> sensor distance)
        lc.set_object(oc, float(dists[d]) * 1000.0, epl_c)
        oc.updater.image_solve()
        b_c = float(be.to_numpy(oc.surfaces[ni3].thickness))
        xpd = float(oc.paraxial.XPD())
        # ref3 (report-only, paraxial, excludes spherical aberration): cone apex = paraxial image
        xp = gates_mod.ref3_diameter_um(b_c - bfd, xpd, float(oc.paraxial.XPL()))
        gs_rows.append((d, float(dists[d]), dia, thin, dia / thin - 1, par, 2e3 * rr.max(), xp, marg, marg_edge))
    # Binding G-S (Team Lead ruling): traced 99.9th-pct disc within 3% of the real stop-edge
    # marginal-ray disc at d3/d5/d10. ref1/ref2/ref3 and d1 are report-only.
    gs_ref = lens.get("gs_reference", "scan")
    gs_col = {"scan": 8, "ref1": 3, "ref3": 7}.get(gs_ref)
    if gs_col is None:
        raise SystemExit(f"lens {a.lens}: unknown gs_reference {gs_ref!r} (scan|ref1|ref3)")
    gates["G-S"] = all(gates_mod.gs_ratio_ok(r_[2], r_[gs_col]) for r_ in gs_rows if r_[0] in (3, 5, 10))

    # G-E (box sized to the PSF): in-box, outer 2 px ring, r99 + |offset|
    nonzero = [(r, d) for r in range(R) for d in range(1, D)]
    inbox_min = float(1 - outside[:, 1:].max())
    ring_max = max(ring_energy(kernels32[r, d].astype(np.float64)) for r, d in nonzero)
    ge_reach = max(r99[r, d] for r, d in nonzero)
    gates["G-E"] = inbox_min >= 0.995 and ring_max < 1e-3

    # G-T
    kk = kernels32.astype(np.float64)
    l1err = float(np.abs(kk.sum(axis=(2, 3)) - 1).max())
    delta = rk.make_delta(n_box)
    d0_exact = bool(np.all(kernels32[:, 0] == delta.astype(np.float32)))
    gt = (l1err <= 1e-6 and not np.isnan(kernels32).any() and kernels32.min() >= 0 and d0_exact)
    load_msg = "not run"
    try:
        if a.schema == 2:
            # the A1 loader validates the full v2 schema inside load_tensor
            code = ("import sys;sys.path.insert(0,%r);from summicron.render.convolve import load_tensor;"
                    "t=load_tensor(%r);print(t['kernels'].shape);print(t['front']['kernels'].shape)"
                    % (str(ROOT), str(out)))
            want_shape_lines = 2
        else:
            code = ("import sys;sys.path.insert(0,%r);from summicron.render.convolve import load_tensor;"
                    "t=load_tensor(%r);print(t['kernels'].shape)" % (str(ROOT), str(out)))
            want_shape_lines = 1
        gt_cmd = shlex.split(a.gt_python) if a.gt_python else [sys.executable]
        pr = subprocess.run([*gt_cmd, "-c", code], capture_output=True, text=True, timeout=300)
        shape_lines = [ln for ln in pr.stdout.strip().splitlines() if "(" in ln]
        load_ok = pr.returncode == 0 and len(shape_lines) >= want_shape_lines
        load_msg = pr.stdout.strip().splitlines()[-1] if load_ok else (pr.stderr or pr.stdout)[-300:]
        gt = gt and load_ok
    except Exception as e:  # noqa: BLE001
        load_msg = f"load_tensor subprocess failed: {e}"
        gt = False
    gates["G-T"] = bool(gt)

    # G-N: split-half relative L2 at 2048
    half2048 = int(np.ceil(half_need * 2048 / CORPUS_REF)) + 3
    n2048 = max(31, 2 * half2048 + 1)
    gn = np.zeros((R, D))
    thumbs = {}
    for r in range(R):
        for d in range(1, D):
            dout, dtan = load_node(cache, r, d)
            kA = rk.rays_to_kernel(dout[0::2], dtan[0::2], pitch2048_mm, size=n2048)
            kB = rk.rays_to_kernel(dout[1::2], dtan[1::2], pitch2048_mm, size=n2048)
            kf = 0.5 * (kA + kB)
            gn[r, d] = np.linalg.norm(kA - kB) / np.linalg.norm(kf)
            thumbs[(r, d)] = kf
    gates["G-N"] = bool(gn[:, 1:].max() <= 0.03)

    # G-D
    gates["G-D"] = bool(gd_ok)

    # ---- front gates (schema 2; NEW loops over kernels_front indexed 0..F-1;
    # the v1 loops above are untouched. locked-spec-s35.md §2 Builder) --------
    gs_rows_f, gs_f_ok = [], True
    ge_f_ok, gt_f, gd_f_consistent = True, True, True
    gd_f_bad = []
    gn_f = None
    gp_rows, gp_ok = [], True
    gz_ok = True
    gx_ok = True
    gx_min_rel = np.zeros(F)
    inbox_f_min = ring_f_max = l1err_f = float("nan")
    n2048_f = 0
    kf32 = None
    node_counts = {}
    rim_rows = []
    if a.schema == 2:
        kf32 = np.asarray(tdict2["kernels_front"])
        # real node-total enforcement (§2 Builder, Skeptic 6): the stored block
        # and the resolved list must have R x F front nodes BEFORE any front
        # loop runs, else the build fails (a short kernels_front cannot pass)
        if (int(kf32.shape[0]) != R or int(kf32.shape[1]) != F
                or int(np.asarray(tdict2["front_signed_diopters"]).size) != F
                or int(np.asarray(kernels_f).shape[0]) != R
                or int(np.asarray(kernels_f).shape[1]) != F):
            raise SystemExit(f"FAIL: front node totals wrong before gating: "
                             f"kernels_front {kf32.shape[:2]}, kernels_f "
                             f"{np.asarray(kernels_f).shape[:2]}, F={F}, R={R} "
                             f"(expected (R, F) = ({R}, {F}))")
        n_ge_eval = n_gn_eval = n_gt_eval = n_gd_eval = 0

        # G-S front: rows {1,3,5,F} that exist (gs_rows); binding rule gs_binding_rows
        o3f, tab3f, _, epl3f, _ = make_traced_optic(a.lens, sd, bfd)
        ni3f = len(tab3f)
        for k in gates_mod.gs_rows(F):
            od_f = float(front_od[k - 1])
            lc.set_object(o3f, od_f * 1000.0, epl3f)
            o3f.set_thickness(bfd, ni3f)
            x, y, ok = lc.trace_xy(o3f, 0.0, gpx, gpy)
            rr = np.hypot(x[ok] - x[ok].mean(), y[ok] - y[ok].mean())
            dia = 2e3 * np.percentile(rr, 99.9)
            thin = 1e3 * thin_lens_diameter(epd, efl, s0, od_f * 1000.0)
            marg, marg_edge = marginal_disc_um(o3f, ni3f)
            gs_rows_f.append((k, od_f, float(dia), float(thin), float(marg), float(marg_edge)))
        binding_f = set(gates_mod.gs_binding_rows(F))
        gs_f_ok = all(gates_mod.gs_ratio_ok(row[2], row[4]) for row in gs_rows_f if row[0] in binding_f)
        gates["G-S"] = bool(gates["G-S"]) and gs_f_ok

        # G-E / G-N / G-T / G-D / G-Z front: the predicates live in the shared
        # front_*_problems functions, which the mutation self-test also runs --
        # the gate verdicts below and the self-test verdicts come from the SAME code
        if outside_f.shape != (R, F):
            raise SystemExit(f"FAIL: outside_f shape {outside_f.shape} != (R, F) = {(R, F)}")
        ge_probs, n_ge_eval, ge_metrics = front_ge_problems(outside_f, kf32, R, F)
        inbox_f_min = float(ge_metrics["inbox_min"])
        ring_f_max = float(ge_metrics["ring_max"])
        ge_f_ok = not ge_probs
        gates["G-E"] = bool(gates["G-E"]) and ge_f_ok

        # G-N front: split-half rel L2 at 2048 <= 3%
        half2048_f = int(np.ceil(half_need_f * 2048 / CORPUS_REF)) + 3
        n2048_f = max(31, 2 * half2048_f + 1)
        gn_f, gn_probs, n_gn_eval, gn_bad = front_gn_problems(cache, rk, R, F, n2048_f,
                                                               pitch2048_mm)
        gates["G-N"] = bool(gates["G-N"]) and bool(not gn_probs)

        # G-T front: L1 (the v1 G-T tolerance 1e-6), NaN, min >= 0, no delta in the front block
        if kf32.shape[2] != kf32.shape[3] or kf32.shape[2] != n_fbox:
            raise SystemExit(f"FAIL: kernels_front box {kf32.shape[2:]} != ({n_fbox}, {n_fbox})")
        gt_probs, n_gt_eval, gt_metrics = front_gt_problems(kf32, rk)
        l1err_f = float(gt_metrics["l1_max"])
        front_has_delta = bool(gt_metrics["has_delta"])
        gt_f = not gt_probs
        gates["G-T"] = bool(gates["G-T"]) and gt_f

        # G-D front: re-traced picks from the separate rng above, plus the
        # stored-kernel-vs-cached-rays consistency of every front node
        gd_probs, n_gd_eval, gd_f_bad = front_gd_problems(kf32, cache, rk, R, F,
                                                          n_fbox, pitch_mm)
        gd_f_consistent = not gd_probs
        gates["G-D"] = bool(gates["G-D"]) and bool(gd_f_ok) and gd_f_consistent

        # G-B (hard, E9/§2): the assembled back kernels equal the v1 pin; a miss is a STOP
        # s37: G-B is tri-state (N/A for a custom back list, never PASS); G-B-FAR / G-B-FRONT
        # gate the far node and the front block explicitly. One pure helper assembles all three.
        gates.update(gates_mod.assemble_gb_gates(
            None if back_d is None else [float(v) for v in meta["back_diopters"]],
            gb_sha_ok, shipped_back_diopters(gb_lens),
            hashlib.sha256(np.ascontiguousarray(tdict["kernels"][:, -1], dtype=np.float32).tobytes()).hexdigest(),
            hashlib.sha256(np.ascontiguousarray(tdict["kernels"][:, 0], dtype=np.float32).tobytes()).hexdigest(),
            str(tdict2["kernels_front_sha256"]), gb_lens,
            read_artifact_pins("KERNELS_FRONT_SHA256"), first_build=a.first_build,
            kernels_pins=read_artifact_pins("KERNELS_SHA256"), d0_block=tdict["kernels"][:, 0],
            lens_artifacts=read_artifact_pins("LENS_ARTIFACTS"),
            shipped_far=shipped_far_digests(read_artifact_pins("LENS_ARTIFACTS"))))

        # the build-side validate_v2 run is a gate, not a note (§1 E10: "loader and
        # build"); a byte-equal front/back pair is rejected HERE, not only via gt-python
        gates["V2-validate"] = bool(v2val_ok)

        # G-P (E10 physics): on-axis pupil parity binding (front negative, back d>=1
        # positive); off-axis parity is report-only (research A §4.2)
        o_g, tab_g, _, epl_g, _ = make_traced_optic(a.lens, sd, bfd)
        ni_g = len(tab_g)
        back_idx = [d for d in range(D) if d > 0]
        r_50 = int(np.argmin(np.abs(np.asarray(rcent) - 0.5)))
        r_90 = int(np.argmin(np.abs(np.asarray(rcent) - 0.9)))
        for (r_idx, hy) in ((0, 0.0), (r_50, float(rcent[r_50])), (r_90, float(rcent[r_90]))):
            for d in back_idx:
                p = node_parity_um(o_g, ni_g, epl_g, bfd, hy, float(dists[d]))
                gp_rows.append((int(r_idx), "back", int(d), p))
                if r_idx == 0 and not gates_mod.gp_parity_ok(p, False):
                    gp_ok = False
            for k in range(F):
                p = node_parity_um(o_g, ni_g, epl_g, bfd, hy, float(front_od[k]))
                gp_rows.append((int(r_idx), "front", int(k), p))
                if r_idx == 0 and not gates_mod.gp_parity_ok(p, True):
                    gp_ok = False
        gates["G-P"] = bool(gp_ok)

        # G-Z (E10 physics): each front node's object distance, read back from the
        # traced optic, is < focus and matches 1/(1/focus + delta_d) to 1e-9 m
        od_read = {(r_, k_): float(fstats[(r_, k_)]["od_readback_m"])
                   for r_ in range(R) for k_ in range(F)}
        gz_ok = not front_gz_problems(od_read, focus_m, front_d, R, F)
        gates["G-Z"] = bool(gz_ok)

        # E10 rim ratio (report only, per node, on axis): outer 0.8-0.97 R vs
        # core < 0.5 R (research-A §4.2: 35 front 0.06 vs back 0.88 at +-0.3 D)
        for d in [x for x in range(D) if x > 0]:
            rim_rows.append(("back", int(d),
                             gates_mod.rim_ratio(kernels32[0, d].astype(np.float64))))
        for k in range(F):
            rim_rows.append(("front", int(k),
                             gates_mod.rim_ratio(kf32[0, k].astype(np.float64))))

        # G-X (E10 physics): on axis, rel L2 between every front node and every
        # back node in its four orientations, at the same 2048 scale as G-N, must
        # exceed m x the node's own G-N split-half rel L2. All ratios are computed
        # and printed before any verdict (the A2 smoke records the measured m).
        kb2048 = []
        for d in range(D):
            if d:
                dout, dtan = load_node(cache, 0, d)
                kb2048.append(rk.rays_to_kernel(dout, dtan, pitch2048_mm, size=n2048))
            else:
                kb2048.append(rk.make_delta(n2048))
        n_common = min(int(n2048), int(n2048_f))

        def _crop_common(arr):
            n_ = int(arr.shape[0])
            s_ = (n_ - n_common) // 2
            return arr[s_:s_ + n_common, s_:s_ + n_common]

        def _outside_mass(arr):
            # E10: "nonzero mass outside the crop" decided by an EXACT nonzero test,
            # summed directly over the outside-crop entries (all values >= 0, so no
            # float cancellation from subtracting two independently rounded sums)
            arr = np.asarray(arr, dtype=np.float64)
            n_ = int(arr.shape[0])
            if n_ == n_common:
                return 0.0
            s_ = (n_ - n_common) // 2
            m_ = np.ones((n_, n_), dtype=bool)
            m_[s_:s_ + n_common, s_:s_ + n_common] = False
            return float(np.abs(arr[m_]).sum())

        orients = (lambda arr: arr, lambda arr: arr[::-1, :],
                   lambda arr: arr[:, ::-1], lambda arr: arr[::-1, ::-1])
        for k in range(F):
            ffull = rk.rays_to_kernel(*(load_node_front(cache, 0, k)), pitch2048_mm, size=n2048_f)
            if _outside_mass(ffull) > 0.0:
                gx_min_rel[k] = float("inf")   # front mass outside the crop: pair not equal
                continue
            fcrop = _crop_common(ffull) if n2048_f > n_common else ffull
            best = float("inf")
            for kb in kb2048:
                if _outside_mass(kb) > 0.0:
                    continue                   # back mass outside the crop: pair not equal
                bcrop = _crop_common(kb) if n2048 > n_common else kb
                for ori in orients:
                    best = min(best, gates_mod.rel_l2(fcrop, ori(bcrop)))
            gx_min_rel[k] = best
            if not gates_mod.gx_distinct_ok(best, gn_f[0, k], a.gx_m):
                gx_ok = False
        gates["G-X"] = bool(gx_ok)

        # node counts (Skeptic 6): the totals must be R x (D-1) back spread nodes
        # (plus R deltas) and R x F front nodes, and every full-sweep front gate
        # must have actually evaluated all R x F of them, or the build fails
        n_back_spread = len(nonzero)
        n_back_block = int(kernels32.shape[0] * kernels32.shape[1])
        n_front_nodes = int(kf32.shape[0] * kf32.shape[1])
        if (n_back_spread != R * (D - 1) or n_back_block != R * D
                or n_front_nodes != R * F):
            raise SystemExit(f"FAIL: gate node totals wrong: back spread={n_back_spread} "
                             f"(want {R * (D - 1)}), back block={n_back_block} "
                             f"(want {R * D}), front block nodes={n_front_nodes} "
                             f"(want {R * F})")
        for gname, cnt in (("G-E", n_ge_eval), ("G-N", n_gn_eval),
                           ("G-T", n_gt_eval), ("G-D", n_gd_eval)):
            if cnt != R * F:
                raise SystemExit(f"FAIL: front gate {gname} evaluated {cnt} front nodes; "
                                 f"expected R x F = {R * F}")
        node_counts = {
            "G-S": {"back": 4, "front": len(gs_rows_f)},
            "G-E": {"back": n_back_spread, "front": n_front_nodes},
            "G-N": {"back": n_back_spread, "front": n_front_nodes},
            "G-T": {"back": R * D, "front": n_front_nodes},
            "G-D": {"back": a.verify_nodes, "front": a.verify_nodes,
                    "front_consistency": n_front_nodes},
            "G-B": {"back": 1, "front": 1},
            **({"G-B-FAR": {"back": 2, "front": 0}, "G-B-FRONT": {"back": 0, "front": 1}}
               if back_d is not None else {}),
            "G-P": {"back": len(back_idx), "front": F},
            "G-Z": {"back": 0, "front": n_front_nodes},
            "G-X": {"back": D, "front": F},
        }

    # A4: in-focus r99 vs 249 um
    a4 = [(r, float(rcent[r]), r99[r, 0] * pitch_mm * 1e3) for r in range(R) if rcent[r] <= 0.7]

    # shape metrics (5712 kernels)
    aspects = np.zeros((R, D))
    tails = np.zeros((R, D))
    for r in range(R):
        for d in range(1, D):
            aspects[r, d], tails[r, d] = rk.shape_metrics(kernels32[r, d])

    # thumbnails (2048 scale)
    thumb_path = None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ds = [1, 3, 5, 7, 10]
        rsel = [0, 3, 6, 9, 11]
        fig, ax = plt.subplots(len(rsel), len(ds), figsize=(2.2 * len(ds), 2.2 * len(rsel)))
        for i, r in enumerate(rsel):
            for j, d in enumerate(ds):
                k = thumbs[(r, d)]
                ax[i, j].imshow(k ** 0.5, cmap="magma")
                ax[i, j].set_xticks([])
                ax[i, j].set_yticks([])
                if i == 0:
                    ax[i, j].set_title(f"d{d} {dists[d]:.2f} m", fontsize=7)
                if j == 0:
                    ax[i, j].set_ylabel(f"r={rcent[r]:.2f}", fontsize=7)
        fig.suptitle(f"{name}: kernels at 2048 scale (sqrt; row 0 = outward/up)", fontsize=8)
        thumb_path = out.parent / f"thumbs_{name}.png"
        fig.savefig(thumb_path, dpi=110)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        thumb_path = f"thumbnails failed: {e}"

    # ---- report --------------------------------------------------------------
    print("\n" + "=" * 78)
    print(f"GATE TABLE  {name}")
    print("=" * 78)
    print(f"box size chosen: {n_box} x {n_box} (one size for all nodes)")
    print("G-S on-axis full diameter (2*r99.9, frozen sensor) vs thin lens (EP datum):")
    print("    d    dist   traced     ref1 thin-lens(EP) ratio | ref2 paraxial/F# ratio | "
          "ref3 paraxial XP (report-only, no SA) ratio | real-ray meridional scan ratio")
    for d, s_m, dia, thin, rel, par, dmax, xp, marg, medge in gs_rows:
        print(f"    d{d:<2d} {s_m:6.2f} m {dia:8.1f}  {thin:8.1f} {dia / thin:6.3f} ({100 * rel:+5.1f}%) | "
              f"{par:8.1f} {dia / par:6.3f} | {xp:8.1f} {dia / xp:6.3f} | {marg:8.1f} {dia / marg:6.3f}   [2*rmax {dmax:.1f}; stop-edge marginal ray {medge:.1f}]")
    print(f"  G-S {'PASS' if gates['G-S'] else 'FAIL'} vs real-ray meridional-scan disc (incl. stop-edge marginal ray) at d3/d5/d10"
          f"{' (0.3 D, 0.5 D and the cap for the R1 back list)' if back_d is not None else ''} "
          f"(|dev| <= {100 * gates_mod.G_S_TOL:.0f}%; d1, ref1, ref2, ref3 report-only)")
    print(f"G-E in-box min {100 * inbox_min:.3f}% (>=99.5%), outer-2px ring max {ring_max:.2e} (<1e-3), "
          f"max r99 {ge_reach:.1f} px (half box {n_box // 2}), max r99.9 {p999.max():.1f} px, "
          f"99.5%-half-extent {half_need:.1f} px  -> {'PASS' if gates['G-E'] else 'FAIL'}")
    print(f"G-T load_tensor: {load_msg}; L1 max err {l1err:.2e}; NaN {bool(np.isnan(kernels32).any())}; "
          f"min {kernels32.min():.2e}; d0 exact {d0_exact} -> {'PASS' if gates['G-T'] else 'FAIL'}")
    print(f"G-N split-half rel L2 @2048 (box {n2048}): max {gn[:, 1:].max():.4f} at "
          f"r{np.unravel_index(gn[:, 1:].argmax(), gn[:, 1:].shape)[0]}_d"
          f"{np.unravel_index(gn[:, 1:].argmax(), gn[:, 1:].shape)[1] + 1} -> "
          f"{'PASS' if gates['G-N'] else 'FAIL'} (<=3%)")
    print(f"G-D identical ray hashes on {a.verify_nodes} re-traced nodes: {gd_msgs} -> "
          f"{'PASS' if gates['G-D'] else 'FAIL'}; kernels sha256 {ksha[:16]}")
    if a.schema == 2:
        # front report (A2 proof): resolved list, front box, per-gate node counts
        # split back/front, G-S/G-E/G-N per front row, G-P per node, G-B sha
        binding_f = set(gates_mod.gs_binding_rows(F))
        print(f"front block: schema 2, F={F}, box {n_fbox} x {n_fbox} (own box, L-sep), "
              f"resolved front diopters {front_d}")
        print("G-S front rows (rows {1,3,5,F} that exist; binding per gs_binding_rows):")
        for (k_, od_f, dia, thin, marg, medge) in gs_rows_f:
            ok_ = (k_ not in binding_f) or gates_mod.gs_ratio_ok(dia, marg)
            print(f"    f{k_:<2d} {od_f:6.3f} m traced {dia:8.1f} um | scan {marg:8.1f} "
                  f"{dia / marg:6.3f} | thin {thin:8.1f} {dia / thin:6.3f}   "
                  f"[{'binding' if k_ in binding_f else 'report-only'} "
                  f"{'PASS' if ok_ else 'FAIL'}; stop-edge marginal {medge:.1f}]")
        print(f"  G-S front {'PASS' if gs_f_ok else 'FAIL'}; node counts: back=4 rows, "
              f"front={len(gs_rows_f)} rows (binding: {sorted(binding_f)})")
        print("G-E front per row (in-box from the rays at the block box, ring of the "
              "stored kernel; verdicts come from front_ge_problems):")
        for k in range(F):
            ib_ = 100 * (1 - float(outside_f[:, k].max()))
            rg_ = max(ring_energy(kf32[r_, k].astype(np.float64)) for r_ in range(R))
            print(f"    f{k + 1:<2d} (deltaD={front_d[k]:.4f} D) in-box {ib_:7.3f}% | "
                  f"ring {rg_:.2e}")
        print(f"G-E front in-box min {100 * inbox_f_min:.3f}% (>=99.5%), outer-2px ring max "
              f"{ring_f_max:.2e} (<1e-3), 99.5%-half-extent {half_need_f:.1f} px -> "
              f"{'PASS' if ge_f_ok else 'FAIL'}; node counts: back={len(nonzero)}, front={R * F}")
        print(f"G-N front split-half rel L2 @2048 (box {n2048_f}) per row (max over r):")
        gn_bad_set = set(gn_bad)
        for k in range(F):
            row_ok = all((r_, k) not in gn_bad_set for r_ in range(R))
            print(f"    f{k + 1:<2d} (deltaD={front_d[k]:.4f} D) max {gn_f[:, k].max():.4f} at "
                  f"r{int(np.argmax(gn_f[:, k])):02d} -> {'PASS' if row_ok else 'FAIL'}")
        print(f"  G-N front {'PASS' if not gn_probs else 'FAIL'} (<=3%); node counts: "
              f"back={len(nonzero)}, front={R * F}")
        print(f"G-T front L1 max err {l1err_f:.2e} (<=1e-6, the v1 G-T tolerance); "
              f"NaN {bool(np.isnan(kf32).any())}; min {kf32.min():.2e}; delta in front block "
              f"{front_has_delta} -> {'PASS' if gt_f else 'FAIL'}; node counts: "
              f"back={R * D}, front={R * F}")
        print(f"G-D front re-traced picks (rng 8): {gd_f_msgs}; stored-vs-cache consistency: "
              f"{'all match' if gd_f_consistent else 'MISMATCH ' + str(gd_f_bad[:8])} -> "
              f"{'PASS' if (gd_f_ok and gd_f_consistent) else 'FAIL'}; node counts: "
              f"back={a.verify_nodes}, front={a.verify_nodes}")
        if a.first_build:
            print(f"G-B / G-B-FAR / G-B-FRONT -> N/A (--first-build: lens {gb_lens} has no pin yet); "
                  f"G-B-D0 d0 strict delta block -> {gates_mod.gate_label(gates['G-B-D0'])}")
        else:
            print(f"G-B back kernels sha256 {ksha} vs v1 pin (lens {gb_lens}) {gb_sha} -> "
                  f"{gates_mod.gb_verdict_text(gates['G-B'])}; "
                  f"node counts: back=1 block, front=1 block")
            if back_d is not None:
                _w = gates_mod.gb_far_wording(gb_lens, read_artifact_pins("LENS_ARTIFACTS"))
                if _w == "G-B-FAR":
                    print(f"G-B-FAR far node kernels[:, -1] sha vs the 0.5.3 far sha (lens {gb_lens}) and d0 strict "
                          f"delta sha -> {gates_mod.gate_label(gates['G-B-FAR'])}")
                else:
                    print(f"{_w} -> {gates_mod.gate_label(gates['G-B-FAR'])}")
                print(f"G-B-FRONT kernels_front_sha256 vs KERNELS_FRONT_SHA256[{gb_lens}] -> "
                      f"{gates_mod.gate_label(gates['G-B-FRONT'])}")
        print(f"G-Z od read-back from the traced optic vs 1/(1/{focus_m}+deltaD) to 1e-9 m, "
              f"all {R * F} front nodes -> {'PASS' if gates['G-Z'] else 'FAIL'}; node counts: "
              f"back=0, front={R * F}")
        print("G-P pupil parity (um per unit meridional pupil coordinate; on-axis binding: "
              "front < 0 < back d>=1; off-axis report-only, research A §4.2):")
        for (r_i, kind_, idx_, p_) in gp_rows:
            okp = gates_mod.gp_parity_ok(p_, kind_ == "front")
            tag = "binding" if r_i == 0 else "report-only"
            print(f"    r{r_i:02d} {kind_}{idx_:02d} parity {p_:+9.1f} um  [{tag} "
                  f"{'PASS' if (r_i != 0 or okp) else 'FAIL'}]")
        n_gp_back_ax = len([row for row in gp_rows if row[0] == 0 and row[1] == "back"])
        print(f"  G-P {'PASS' if gates['G-P'] else 'FAIL'}; on-axis node counts: "
              f"back={n_gp_back_ax}, front={F}")
        print("Rim ratio (E10, report only; on axis, r index 0; outer 0.8-0.97 R vs core "
              "< 0.5 R; > 1 rim-bright / soap bubble, < 1 centre-bright with halo; "
              "research-A §4.2 reference 35: front 0.06 vs back 0.88 at +-0.3 D):")
        for (kind_, idx_, v_) in rim_rows:
            print(f"    r00 {kind_}{idx_:02d} rim ratio {v_:8.3f}")
        print(f"G-X distinctness (m={a.gx_m}, same 2048 scale as G-N, on axis):")
        for k in range(F):
            ratio_ = (gx_min_rel[k] / gn_f[0, k]) if gn_f[0, k] > 0 else float("inf")
            print(f"    f{k + 1:<2d} (deltaD={front_d[k]:.4f} D) min rel L2 vs back x4-orient "
                  f"{gx_min_rel[k]:9.4f}; own split-half {gn_f[0, k]:.4f}; ratio {ratio_:9.1f} "
                  f"(need > {a.gx_m}) -> "
                  f"{'PASS' if gates_mod.gx_distinct_ok(gx_min_rel[k], gn_f[0, k], a.gx_m) else 'FAIL'}")
        print(f"  G-X {'PASS' if gates['G-X'] else 'FAIL (STOP for the user, never a lower m)'}; "
              f"node counts: back={D}, front={F}")
        print(f"  validate_v2 build-side (§1 E10, 'loader and build'): {v2val_msg}")
        print("  node counts per gate:", json.dumps(node_counts))
    else:
        print(f"node counts: G-E back={len(nonzero)} front=0; G-N back={len(nonzero)} front=0; "
              f"G-T back={R * D} front=0; G-D back={a.verify_nodes} front=0 "
              f"(schema 1: no front block)")
    d1_ax = gs_rows[0][2]
    print(f"A4 in-focus r99 (d0) at fields <= 0.7 vs on-axis d1 traced disc {d1_ax:.0f} um "
          f"(thin-lens d1 = {gs_rows[0][3]:.0f} um, object {gs_rows[0][1]:.3f} m)")
    for r, rc, v in a4:
        print(f"    r{r:02d} ({rc:.3f}) r99 {v:7.1f} um = {v / (pitch2048_mm * 1e3):6.1f} px@2048 "
              f"= {v / (pitch_mm * 1e3):6.1f} px@{CORPUS_REF}")
    print("transmission T (rows r, cols d1,d5,d10): " +
          "; ".join(f"r{r}:" + "/".join(f"{Tm[r, d]:.2f}" for d in (1, 5, 10)) for r in range(R)))
    maxback = max(stats[(r, d)]["unphysical_frac"] for r in range(R) for d in range(D))
    refs = sorted({stats[(r, d)]["ref"] for r in range(R) for d in range(D)})
    vig = [(r, d) for r in range(R) for d in range(D) if stats[(r, d)]["ref"] != "chief"]
    print(f"centring reference: {refs}; vignetted-chief nodes: {vig}")
    print(f"diagnostic: max fraction of surviving rays with a backward z-step between surfaces "
          f"(sd-overlap rays): {maxback:.4f}")
    print("shape_metrics (core_aspect / tail[+=outward]) at 5712; rows r, cols d=1,3,5,7,10")
    for r in range(R):
        print(f"  r{r:02d} {rcent[r]:.3f}  " + "  ".join(f"{aspects[r, d]:5.2f}/{tails[r, d]:+5.2f}"
                                                         for d in (1, 3, 5, 7, 10)))
    print(f"tail>0 (outward) in {(tails[:, 1:] > 0).sum()}/{tails[:, 1:].size} nodes; "
          f"thumbnails: {thumb_path}")
    print(f"npz {out}  sha256 {fsha}\nkernels sha256 {ksha}")
    timings["total_s"] = time.time() - t_all
    print("timings:", {k: round(v, 1) for k, v in timings.items()})

    # ---- mutation self-test (schema 2; §2 Builder): plant each defect into a
    # copy of the built front block (loaded from the written npz + the ray
    # cache; NO new traces, no rebuild) and require each to fail, naming its
    # gate. The verdicts come from the SAME front_*_problems functions the gate
    # path above uses, so a gate-side bug (wrong constant, skipped node) cannot
    # hide behind a duplicated predicate.
    st_results = []
    if a.schema == 2 and a.self_test_front:
        with np.load(out, allow_pickle=False) as zst:
            kf_st = np.array(zst["kernels_front"])
            kb_st = np.array(zst["kernels"])
        if kf_st.shape != (R, F, n_fbox, n_fbox):
            raise SystemExit(f"FAIL: self-test loaded kernels_front shape {kf_st.shape}, "
                             f"expected {(R, F, n_fbox, n_fbox)}")

        def _pad_to_fbox(k_back):
            kp = np.zeros((n_fbox, n_fbox), dtype=np.float32)
            h_ = min(int(k_back.shape[0]), n_fbox) // 2
            c_ = n_fbox // 2
            kp[c_ - h_:c_ + h_ + 1, c_ - h_:c_ + h_ + 1] = k_back[:2 * h_ + 1, :2 * h_ + 1]
            return kp

        def _probs_e10(kfs):
            mutated = dict(tdict2)
            kf_mut = np.ascontiguousarray(np.asarray(kfs, dtype=np.float32))
            mutated["kernels_front"] = kf_mut
            mutated["kernels_front_sha256"] = np.array(rk.array_sha256(kf_mut))
            try:
                rk.validate_v2(mutated)
                return []
            except ValueError as e:
                return [f"E10/validate_v2: {e}"]

        od_st = {(r, k): float(fstats[(r, k)]["od_readback_m"])
                 for r in range(R) for k in range(F)}

        def attempt(desc, designated, probs):
            caught = any(designated in m for m in probs)
            names = sorted({("E10" if "E10" in m else m.split(" ")[0]) for m in probs})
            print(f"[{name}] self-test[{desc}]: planted; failing check(s): {names or 'NONE'}; "
                  f"designated gate {designated} -> {'CAUGHT' if caught else 'ESCAPED'}")
            if probs:
                print(f"[{name}]     first message: {probs[0][:220]}")
            st_results.append({"defect": desc, "gate": designated,
                               "verdict": "caught" if caught else "escaped",
                               "failing": names})

        # defect 1: a node cropped to 183 (lens 35) -- the box-driving node re-splatted at 183
        rk_max = np.unravel_index(int(np.argmax(p995_f)), p995_f.shape)
        r_star, k_star = int(rk_max[0]), int(rk_max[1])
        if n_fbox > 183:
            dout, dtan = load_node_front(cache, r_star, k_star)
            # plant the crop at box 183 (the spec's defect); if that node's tail is
            # still inside 183, step the crop box down until the in-box rule breaks
            b_crop = 183
            k_b, outf_b = rk.rays_to_kernel(dout, dtan, pitch_mm, size=b_crop, return_outside=True)
            while 1 - outf_b >= 0.995 and b_crop > 21:
                b_crop -= 2
                k_b, outf_b = rk.rays_to_kernel(dout, dtan, pitch_mm, size=b_crop,
                                                return_outside=True)
            if 1 - outf_b >= 0.995:
                raise SystemExit("FAIL: self-test could not plant a cropped node that breaks "
                                 "the G-E in-box rule; a node with no tail outside any box "
                                 "cannot simulate a cropped PSF (STOP for the user)")
            outs_mut = np.array(outside_f)
            outs_mut[r_star, k_star] = outf_b
            kfs_mut = np.array(kf_st)
            kfs_mut[r_star, k_star] = _pad_to_fbox((k_b / k_b.sum()).astype(np.float32))
            attempt(f"node cropped to box {b_crop} (spec defect 'cropped to 183') at "
                    f"{gates_mod.front_cache_name(r_star, k_star)}",
                    "G-E", front_ge_problems(outs_mut, kfs_mut, R, F)[0])
        else:
            reason = ("the front box is already 183 on this lens; the spec names this defect "
                      "'(lens 35)' because only its front PSF needs a larger box")
            print(f"[{name}] self-test[node cropped to 183]: not applicable -- {reason}")
            st_results.append({"defect": "node cropped to 183", "gate": "G-E",
                               "verdict": "not-applicable", "failing": [reason]})

        # defect 2: a node shifted by 1 px
        kfs_mut = np.array(kf_st)
        kfs_mut[0, 0] = np.roll(kf_st[0, 0], 1, axis=0)
        attempt(f"node shifted by 1 px at {gates_mod.front_cache_name(0, 0)}",
                "G-D", front_gd_problems(kfs_mut, cache, rk, R, F, n_fbox, pitch_mm)[0])

        # defect 3: a node copied from a back node (centre-padded into the front box)
        kfs_mut = np.array(kf_st)
        kfs_mut[0, 0] = _pad_to_fbox(kb_st[0, 1].astype(np.float32))
        attempt(f"node copied from a back node at {gates_mod.front_cache_name(0, 0)}",
                "E10", _probs_e10(kfs_mut))

        # defect 4: a node that is a rot180 back node
        kfs_mut = np.array(kf_st)
        kfs_mut[0, 0] = _pad_to_fbox(kb_st[0, 1].astype(np.float32)[::-1, ::-1])
        attempt(f"node that is a rot180 back node at {gates_mod.front_cache_name(0, 0)}",
                "E10", _probs_e10(kfs_mut))

        # defect 5: a front node traced at 1/(1/0.7 - deltaD) (wrong sign; from the
        # cache at the mirrored back distance, no new trace)
        k5 = F - 1
        mirror = 1.0 / (1.0 / focus_m - front_d[k5]) if front_d[k5] < 1.0 / focus_m else None
        od_mut = dict(od_st)
        od_mut[(0, k5)] = float(mirror) if (mirror is not None and mirror > 0.0) else float("nan")
        probs5 = front_gz_problems(od_mut, focus_m, front_d, R, F)
        if mirror is not None and mirror > 0.0:
            d_m = min((d for d in range(D) if d > 0),
                      key=lambda d: abs(float(dists[d]) - mirror))
            dout, dtan = load_node(cache, 0, d_m)
            kfs_mut = np.array(kf_st)
            kfs_mut[0, k5] = rk.rays_to_kernel(dout, dtan, pitch_mm,
                                               size=n_fbox).astype(np.float32)
            # the planted kernel also breaks the real G-D consistency sweep
            probs5 += front_gd_problems(kfs_mut, cache, rk, R, F, n_fbox, pitch_mm)[0]
        attempt(f"front node traced at 1/(1/{focus_m} - deltaD) (wrong sign) at "
                f"{gates_mod.front_cache_name(0, k5)}", "G-Z", probs5)

        # defect 6: a delta in the front block (the same make_delta the real
        # front_gt_problems detector compares against)
        kfs_mut = np.array(kf_st)
        kfs_mut[0, 0] = rk.make_delta(n_fbox).astype(np.float32)
        attempt(f"delta in the front block at {gates_mod.front_cache_name(0, 0)}",
                "G-T", front_gt_problems(kfs_mut, rk)[0])

        escaped = [row for row in st_results if row["verdict"] == "escaped"]
        not_app = [row for row in st_results if row["verdict"] == "not-applicable"]
        planted = len(st_results) - len(not_app)
        gates["SELFTEST-FRONT"] = bool(not escaped)
        print(f"self-test-front: {planted} defects planted, "
              f"{planted - len(escaped)} named their gate, {len(escaped)} ESCAPED, "
              f"{len(not_app)} not applicable -> {'PASS' if gates['SELFTEST-FRONT'] else 'FAIL'}")

    manifest_path = out.parent / "manifest.json"
    man = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"tensors": {}}
    man["tensors"][name] = dict(
        npz=str(out), sha256=fsha, kernels_sha256=ksha, git_sha=git_sha(),
        optiland=importlib.import_module("optiland").__version__ if hasattr(
            importlib.import_module("optiland"), "__version__") else "0.6.3",
        grid=a.rays_grid, seed=seed, fu=a.fu, variant=variant, lens=str(a.lens),
        sd_mm=sd, sd_mm_fu_rule=sd_fu, sd_reductions=sd_red, sd_capped=sdinfo["capped"], sd_clamped_on_target=[list(c) for c in clamped],
        efl_mm=efl, epd_mm=epd, bfd_mm=bfd, box=n_box, pitch_um_5712=pitch_mm * 1e3 / a.pitch_mult, pitch_um_build=pitch_mm * 1e3,
        pitch_mult=int(a.pitch_mult), corpus_ref_long_edge=int(CORPUS_REF),
        gates={k: (v if isinstance(v, str) else bool(v)) for k, v in gates.items()}, timings=timings,
        gs_rows=[list(map(float, r_)) for r_ in gs_rows], epd_collimated_mm=epd_coll, t_rescale=t_fac,
        gap_rows=gap_rows, g_d=gd_msgs, unphysical_frac_max=maxback,
        node_stats={f"{k[0]},{k[1]}": v for k, v in stats.items()},
    )
    if a.schema == 2:
        man["tensors"][name].update(dict(
            schema=2,
            front_diopters=[float(v) for v in front_d],
            front_object_distances_m=[float(v) for v in front_od],
            front_object_distances_readback_m={
                f"{r_},{k_}": float(fstats[(r_, k_)]["od_readback_m"])
                for r_ in range(R) for k_ in range(F)},
            front_box=int(n_fbox),
            front_grid=front_grid_used, back_reused_cache=bool(a.reuse_cache),
            kernels_front_sha256=str(tdict2["kernels_front_sha256"]),
            front_build=str(tdict2["front_build"]),
            gb_lens=gb_lens, gb_expected_sha=gb_sha,
            node_counts=node_counts,
            gx_m=float(a.gx_m),
            gx_min_rel_l2=[float(v) for v in gx_min_rel],
            gx_split_half_on_axis=[float(gn_f[0, k_]) for k_ in range(F)],
            gp_parity=[{"r": int(rw[0]), "kind": rw[1], "index": int(rw[2]),
                        "parity_um": float(rw[3])} for rw in gp_rows],
            front_validate=v2val_msg,
            gs_rows_front=[list(map(float, rw)) for rw in gs_rows_f],
            rim_ratio_on_axis=[{"kind": rw[0], "index": int(rw[1]), "ratio": float(rw[2])}
                               for rw in rim_rows],
            self_test_front=st_results,
        ))
    if a.lens_key is not None:
        man["tensors"][name].update(lens_key=a.lens_key, first_build=bool(a.first_build),
                                       g_b_far_wording=gates_mod.gb_far_wording(
                                           a.lens_key, read_artifact_pins("LENS_ARTIFACTS")))
    manifest_path.write_text(json.dumps(man, indent=1))
    print("manifest:", manifest_path)
    sys.exit(0 if gates_mod.gates_pass(gates) else 3)


if __name__ == "__main__":
    main()
