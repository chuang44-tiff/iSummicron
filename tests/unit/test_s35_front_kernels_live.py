"""s35 A5/B3 (fast + slow): LIVE traced front kernels on the real v2
tensors, both lenses (locked-spec-s35.md §3 A5 "Live traced kernels", Skeptic 8/10;
re-derived for B3 per locked-spec-s35-composite.md §2.3/§4).

Point lights at field r ~0.5 and r ~0.9 sit exactly ON (i) front node k=1,
(ii) the nearest front node F, and (iii) one back node. Under B3 the front
branch is no longer an output-side gather: the expectation is the FULL
scattered disc — the whole scaled-front-K window around the light, every
pixel of it, compared (e-metric, rtol 1e-6) against the INDEPENDENT float64
scatter + composite (tests/fixtures/front_truth.py) built from ``np.load(p)``
in FILE ORDER with the reproduced zoom/rot_deg/renorm/branch rules. The
asymmetry of the real kernels is pinned twice more: the spill centroid must
point the same way as the truth's (tail direction), and replacing the front
block by the BACK block (the "reused back kernels" mutant) must FAIL. The
isolated single-pixel light is the thin fixture: its coverage/denominator
stats are REPORTED here, never value-gated and never floored (G-B7 at B3).
Tensors are reached only via ``tensor_path`` (the manifest file names);
missing inputs SKIP with a printed reason.
"""
from __future__ import annotations

import contextlib
import io
import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from summicron.render.api import RenderOptions, render_image

ROOT = Path(__file__).resolve().parents[2]
V2_DIR = ROOT / "runs" / "s35_front" / "tensors" / "v2"
MANIFEST = ROOT / (
    "doc/plan/phase2/section35_front-focus-053/tensors-v2-manifest.json"
)
N = 256
ANCHOR = 2.0
FOCUS = 0.7

# reported-only thin-fixture stats (never floors; G-B7 at B3)
FRONT_REPORTS: list[dict] = []


def _entry(lens: str) -> dict:
    return json.loads(MANIFEST.read_text())["lenses"][lens]


def tensor_path(lens: str) -> Path:
    """The ONLY way these tests reach the v2 files (manifest-driven)."""
    if not V2_DIR.is_dir() or not MANIFEST.is_file():
        pytest.skip(
            f"v2 tensor directory or manifest absent "
            f"({V2_DIR} / {MANIFEST}); run the A3 builds",
            allow_module_level=False,
        )
    p = V2_DIR / _entry(lens)["file"]
    if not p.is_file():
        pytest.skip(f"v2 tensor missing: {p} (A3 build output)")
    return p


def _raw(lens: str):
    p = tensor_path(lens)
    return p, np.load(p)


def _field_pixel(H: int, W: int, target_r: float) -> tuple[int, int]:
    """Diagonal pixel whose renderer radial_frac is closest to target_r."""
    from tests.fixtures.front_expect import radial_and_wedge

    radial, _w, _mr = radial_and_wedge(H, W)
    k = np.arange(min(H, W))
    d = np.abs(radial[k, k] - target_r)
    j = int(np.argmin(d))
    return int(k[j]), int(k[j])


MUTANT_LIGHT_U8 = 200


def _make_light_image(tmp_path, n=N, light_u8=110):
    """The single-light scene (deterministic rng seed 21) written to in.png.
    Shared by _drive and the render expectation so the prediction and the
    render see the SAME input image. light_u8 defaults to the historical 110
    (linear 0.1559 under srgb_to_linear); the G-B8 mutant test raises it to
    MUTANT_LIGHT_U8 (200, linear 0.578) per the audit r3 STOP-2 ruling; see
    test_live_front_mutant_back_kernels_fail (u8 245 was tried and broke the
    positive control, see there)."""
    rng = np.random.default_rng(21)
    u8 = np.full((n, n, 3), 1, dtype=np.uint8)
    u8 += rng.integers(0, 6, (n, n, 3), dtype=np.uint8)
    ly, lx = _LIGHT[0], _LIGHT[1]
    u8[ly, lx] = light_u8
    img = tmp_path / "in.png"
    Image.fromarray(u8, "RGB").save(img)
    return img


def _drive(tmp_path, monkeypatch, tensor_p, *, depth, front_focus, n=N,
           light_u8=110):
    from summicron.depth import estimate as est

    img = _make_light_image(tmp_path, n, light_u8)
    monkeypatch.setattr(
        est, "extract_lidar_depth",
        lambda p, target_hw=None, **kw: depth.copy(),
    )
    opts = RenderOptions(
        image_path=img, tensor_path=Path(tensor_p), focus_xy=(0.5, 0.5),
        depth_source="lidar", depth_guided="off", depth_mapping="diopter",
        depth_gain=1.0, hdr_source="none", tonemap="ci",
        front_focus=front_focus,
        back_blend="legacy",      # s37 REPIN: the oracle models the 0.5.3 (legacy) blend and box
        box_parity="legacy",
        save=False, return_linear=True,
        out_dir=tmp_path / "o",
    )
    buf = io.StringIO()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with contextlib.redirect_stdout(buf):
            res = render_image(opts)
    return res, buf.getvalue(), img, [str(m) for m in rec]


_LIGHT = [0, 0]  # set per test before _drive


def _front_truth_arrays(raw, img_lin, ly, lx, rows, alpha):
    """§2.2 source-side omega + §2.3 float64 scatter -> (C_F, A_F) for the
    single front light (front_truth is the INDEPENDENT implementation)."""
    from tests.fixtures import front_expect as fx
    from tests.fixtures import front_truth as ft

    F = int(np.asarray(raw["kernels_front"]).shape[1])
    mask = np.zeros(img_lin.shape[:2], dtype=bool)
    mask[ly, lx] = True
    omega = np.zeros((F + 1,) + img_lin.shape[:2], dtype=np.float64)
    w_row = {int(j): float(wv) for (j, wv) in rows}
    omega[0][ly, lx] = alpha + (1.0 - alpha) * w_row.get(0, 0.0)
    for j in range(1, F + 1):
        omega[j][ly, lx] = (1.0 - alpha) * w_row.get(j, 0.0)
    kf = np.asarray(raw["kernels_front"], dtype=np.float32)
    kf_all = np.zeros((kf.shape[0], F + 1) + kf.shape[2:], dtype=np.float32)
    kf_all[:, 1:] = kf
    kf_all[:, 0, kf.shape[-1] // 2, kf.shape[-1] // 2] = 1.0  # row-0 delta
    radial, wedge, _ = fx.radial_and_wedge(*img_lin.shape[:2])
    rc = fx.r_centers(np.asarray(raw["radial_edges"], dtype=np.float64))
    ps = max(img_lin.shape[:2]) / int(raw["corpus_ref_long_edge"])
    C_F, A_F = ft.scatter_layers(
        img_lin, omega, kf_all,
        box=int(np.asarray(raw["front_kernel_box"]).item()),
        pix_scale=ps, radial_frac_map=radial, r_centers=rc, wedge_idx=wedge,
    )
    return C_F, A_F, mask, ps


def _front_inpaint_arrays(raw, img_lin, ly, lx, rows, alpha):
    """B4 V2c: the independent OB-1 (ii) front-kernel inpaint (B_i, cov_i)
    of the single front light's behind neighbours (front_truth.inpaint)."""
    from tests.fixtures import front_expect as fx
    from tests.fixtures import front_truth as ft

    F = int(np.asarray(raw["kernels_front"]).shape[1])
    mask = np.zeros(img_lin.shape[:2], dtype=bool)
    mask[ly, lx] = True
    omega = np.zeros((F + 1,) + img_lin.shape[:2], dtype=np.float64)
    w_f = np.zeros_like(omega)
    w_row = {int(j): float(wv) for (j, wv) in rows}
    omega[0][ly, lx] = alpha + (1.0 - alpha) * w_row.get(0, 0.0)
    for j in range(F + 1):
        w_f[j][ly, lx] = w_row.get(j, 0.0)
        if j:
            omega[j][ly, lx] = (1.0 - alpha) * w_row.get(j, 0.0)
    kf = np.asarray(raw["kernels_front"], dtype=np.float32)
    kf_all = np.zeros((kf.shape[0], F + 1) + kf.shape[2:], dtype=np.float32)
    kf_all[:, 1:] = kf
    kf_all[:, 0, kf.shape[-1] // 2, kf.shape[-1] // 2] = 1.0
    radial, wedge, _ = fx.radial_and_wedge(*img_lin.shape[:2])
    rc = fx.r_centers(np.asarray(raw["radial_edges"], dtype=np.float64))
    ps = max(img_lin.shape[:2]) / int(raw["corpus_ref_long_edge"])
    return ft.inpaint(
        img_lin, mask, omega, w_f, kf_all,
        a_f=np.where(mask, alpha, 1.0).astype(np.float64),
        box=int(np.asarray(raw["front_kernel_box"]).item()),
        pix_scale=ps, radial_frac_map=radial, r_centers=rc, wedge_idx=wedge)


# Q13 i / STOP-5 (RULINGS 2026-11-20): the tensor back cap in diopters.
BACK_CAP_DP = 1.379


def _inject_back_into_front_block(d: dict) -> None:
    """FIX-3 (audit r1): the G-B8 real-tensor mutant, FORCED. Replace every
    front node row with the TRACED BACK kernel at the SAME |dD| — the
    folded back node (argmin of the back-node |dD| lattice), capped at the
    tensor back cap 1.379 D for the +1.6 / +2.0 D nodes (Q13 i) — centred
    inside the front box (off = (Hf - 183) // 2 keeps the disc centred).

    This is the "back kernels run through the front rows" mutant itself:
    the front rows hold real back discs, not a self-selected candidate.
    Applied to the dict load_tensor RETURNS (the real loader has already
    run validate_v2, the E10 byte-level non-copy check and the sha256
    comparison on the untouched file), so no loader rule is tripped and no
    mutant npz is ever baked."""
    kb = np.asarray(d["kernels"], dtype=np.float32)          # (R, D, nb, nb)
    kf = np.asarray(d["front"]["kernels"], dtype=np.float32)  # (R, F, Hf, Hf)
    fd = np.asarray(d["front"]["signed_diopters"], dtype=np.float64)
    od = np.asarray(d["object_distances_m"], dtype=np.float64)
    z_f = (float(d["focus_distance_m"]) if d["focus_distance_m"] is not None
           else FOCUS)
    back_dd = np.abs(1.0 / od - 1.0 / z_f)   # |dD| of each back node
    _, F_, Hf, _ = kf.shape
    nb = kb.shape[-1]
    off = (Hf - nb) // 2                      # centred embed (251 box, 183 back)
    m = np.zeros((kb.shape[0], F_, Hf, Hf), dtype=np.float32)
    for j in range(F_):
        dd = min(abs(float(fd[j])), BACK_CAP_DP)   # same |dD|, capped deep end
        node = int(np.argmin(np.abs(back_dd - dd)))
        m[:, j, off:off + nb, off:off + nb] = kb[:, node]
    d["front"]["kernels"] = m


def _expect_at(tmp_path, monkeypatch, lens, r_target, dp, *, front: bool,
               mutant_back_kernels: bool = False, n: int = N,
               light_u8: int = 110):
    """Render a point light exactly dp diopters (signed; + front, - back)
    from the anchor at field radius ~r_target on an n x n frame; compare
    against the independent expectation built from the RAW npz arrays
    (front: full-disc B3 composite truth; back: unchanged Tier A identity
    path)."""
    global _LIGHT
    from tests.fixtures import front_expect as fx
    from tests.fixtures import front_truth as ft

    p, raw = _raw(lens)
    _LIGHT = list(_field_pixel(n, n, r_target))
    ly, lx = _LIGHT
    depth = np.full((n, n), ANCHOR, dtype=np.float32)
    if front:
        depth[ly, lx] = np.float32(1.0 / (1.0 / ANCHOR + dp))
    else:
        depth[ly, lx] = np.float32(1.0 / (1.0 / ANCHOR - abs(dp)))
        assert depth[ly, lx] > ANCHOR  # genuinely a back pixel

    drive_npz = p
    if mutant_back_kernels:
        # MUTANT (G-B8, real tensors) — REWRITTEN per FIX-3 (audit r1).
        # The OLD design baked SIX candidate embeddings of the back block
        # into a mutant npz, predicted each one's window error against the
        # independent fixture truth and RENDERED WITH THE STRONGEST PREDICTED
        # — and its winner ("one-tap-back-d0") was the back S2 DELTA run
        # through every front row at K = 11 (N = 256): a self-chosen mutant
        # that was not the "back kernels through the front rows" G-B8
        # demands. The mutant is now FORCED (no candidate selection, no
        # npz baking): _inject_back_into_front_block replaces the loaded
        # dict's front rows with the traced back kernel at the same |dD|
        # (folded back node, 1.379 D cap) centred in the front box, applied
        # by monkeypatching the module attribute convolve.load_tensor AFTER
        # the real loader ran (single call site, convolve.py:3316 — so
        # validate_v2 / E10 / sha256 see the untouched file and are never
        # tripped). The mutant is exercised at n = 768, where the scaled
        # front K is 35 (lens 35) / 33 (lens 50) >= 31: the back disc is
        # genuinely resolved there, unlike the K = 11 collapse that
        # motivated the candidate search. The `err > 1e-3` catch-guard below
        # is UNCHANGED.
        from summicron.render import convolve as _cv
        if not getattr(_cv.load_tensor, "_gb8_mutant", False):
            # wrap the REAL loader exactly once, never a previous wrapper
            # (the test calls _expect_at once per deep node; re-wrapping
            # would grow a chain and make "the real loader" untrue)
            real_load = _cv.load_tensor

            def _load_and_mutate(path, *a, **kw):
                d = real_load(path, *a, **kw)
                _inject_back_into_front_block(d)
                return d

            _load_and_mutate._gb8_mutant = True
            monkeypatch.setattr(_cv, "load_tensor", _load_and_mutate)

    res, out, img_file, warns = _drive(
        tmp_path, monkeypatch, drive_npz, depth=depth, front_focus=True, n=n,
        light_u8=light_u8,
    )
    if front:
        assert "front-focus: signed (schema 2.0)" in out
        assert "  front-composite:" in out

    # ---- independent expectation -----------------------------------------
    from summicron.depth.diopter import signed_equivalent_depth
    from summicron.depth.estimate import apply_tap_focus_shift

    img_lin = fx.srgb_to_linear(
        np.asarray(Image.open(img_file).convert("RGB")).astype(np.float32)
        / 255.0
    )
    od = np.asarray(raw["object_distances_m"], dtype=np.float64)
    ratios = np.asarray(raw["defocus_ratios"], dtype=np.float64)
    corpus = int(raw["corpus_ref_long_edge"])
    pix_scale = max(n, n) / corpus
    _, wedge, _mr = fx.radial_and_wedge(n, n)
    _s, anchor = apply_tap_focus_shift(depth, (0.5, 0.5), float(od[0]))
    z_t_arr, _fm, _bm, _st = signed_equivalent_depth(
        depth, anchor, gain=1.0, z_focus=float(od[0]), z_far=float(od[-1]),
        front_nodes_dp=np.asarray(raw["front_signed_diopters"],
                                  dtype=np.float64),
    )
    zt_v = float(z_t_arr[ly, lx])  # the EXACT float32 mapped depth rendered

    if front:
        box = int(np.asarray(raw["front_kernel_box"]).item())
        K = max(3, int(round(box * pix_scale)) | 1)
        od_front = np.asarray(raw["front_object_distances_m"],
                              dtype=np.float64)
        od_f_wf = np.concatenate(([float(od[0])], od_front))
        odw = od_f_wf.astype(np.float32)
        gridf = -odw  # ascending float32 (mirror of front_slab_weights)
        zt32 = np.minimum(np.float32(zt_v), np.float32(float(od[0])))
        if -zt32 > gridf[-1]:  # Q3: beyond -> clamp to the nearest node
            zt32 = odw[-1]
        rows = fx.pou_weights(float(-zt32), gridf)
        # Q2c-b dmap: back curve at the pixel |ΔD| (piecewise linear in
        # |ΔD|, linear extrapolation past the farthest back node).
        xb = np.abs(1.0 / od - 1.0 / float(od[0]))
        dpv = max(0.0, float(1.0 / np.float64(zt32) - 1.0 / float(od[0])))
        dmap = float(np.interp(dpv, xb, ratios))
        if dpv > xb[-1]:
            dmap = float(ratios[-1] + (dpv - xb[-1])
                         * (ratios[-1] - ratios[-2]) / (xb[-1] - xb[-2]))
        alpha = float(np.cos(0.5 * np.pi * min(dmap / 0.10, 1.0)) ** 2)
        C_F, A_F, mask, ps = _front_truth_arrays(
            raw, img_lin, ly, lx, rows, alpha)
        from scipy.ndimage import binary_dilation
        S = binary_dilation(mask, structure=np.ones((3, 3), dtype=bool),
                            iterations=K // 2 + 1)
        B_i, cov_i = _front_inpaint_arrays(raw, img_lin, ly, lx, rows, alpha)
        truth = ft.composite(img_lin.astype(np.float64), C_F, A_F, mask, S,
                             v2c=True, B_i=B_i, cov_i=cov_i)
        # FULL scattered disc: every pixel of the scaled-front-K window
        # around the light, rtol 1e-6 (e-metric).
        h = K // 2
        win = np.zeros((n, n), dtype=bool)
        win[max(0, ly - h):ly + h + 1, max(0, lx - h):lx + h + 1] = True
        err = float(ft.e_metric(res.output_linear, truth)[win].max())
        if mutant_back_kernels:
            # audit r3 STOP-2 (user ruling 2026-11-20): the GUARD stays at
            # err > 1e-3 on this same max-e; the test's POWER was raised
            # with a brighter light (light_u8 MUTANT_LIGHT_U8 = 200), not a new gate. The
            # windowed RELATIVE energy (no max(.,1) floor in the
            # denominator) is computed and printed for the RECORD only —
            # it is never the guard.
            _t = np.asarray(truth, dtype=np.float64)[win]
            _o = np.asarray(res.output_linear, dtype=np.float64)[win]
            err_win = float(np.abs(_o - _t).sum() / max(_t.sum(), 1e-12))
            print(f"mutant-back-kernels lens={lens} r={r_target} dp={dp} "
                  f"light_u8={light_u8} n={n}: max e {err:.3e} "
                  f"(guard > 1e-3), windowed relative energy "
                  f"{err_win:.3e} (report only)")
            assert err > 1e-3, (
                "the reused-back-kernels mutant is NOT distinguishable "
                f"(e={err}) — the disc must be built from the FRONT block")
            return res, out, img_file, warns
        assert err <= 1e-6, (f"lens={lens} r={r_target} dp={dp}: e={err}")
        # The light pixel itself is gated ONLY through the disc comparison
        # above (vs the independent truth, which predicts any eps-regime
        # darkening; §0 fact 8 / G-B7 forbid asserting the input-restoration
        # value for the thin fixture at B3 — §318: report, never gate).
        # Tail direction (§317): the RADIAL centroid of the spill — the
        # signed projection of the spill centroid onto the OUTWARD radial
        # unit vector at the light; the product's sign must equal the
        # truth's WHEN THE TRUTH SPILL IS REAL (r 0.5 / 0.9 give a
        # well-defined radial). When the truth spill is only FFT round-off
        # (its clamped energy st is at or below 1e-6 of the light's linear
        # value) the centroid is meaningless, so that branch instead gates
        # the PRODUCT's spill energy sp at the same 1e-6 relative scale.
        yy, xx = np.mgrid[ly - h:ly + h + 1, lx - h:lx + h + 1]
        wp = res.output_linear[ly - h:ly + h + 1, lx - h:lx + h + 1] \
            - img_lin[ly - h:ly + h + 1, lx - h:lx + h + 1]
        wt = truth[ly - h:ly + h + 1, lx - h:lx + h + 1] \
            - img_lin[ly - h:ly + h + 1, lx - h:lx + h + 1]
        cy = cx = (n - 1) / 2.0
        rn = max(((ly - cy) ** 2 + (lx - cx) ** 2) ** 0.5, 1e-9)
        uy, ux = (ly - cy) / rn, (lx - cx) / rn

        def _radial_centroid(w):
            m = np.maximum(w.sum(axis=-1), 0.0)
            s = float(m.sum())
            if s <= 1e-12:
                return 0.0
            vy = float((m * (yy - ly)).sum()) / s
            vx = float((m * (xx - lx)).sum()) / s
            return vy * uy + vx * ux

        c_t = _radial_centroid(wt)
        c_p = _radial_centroid(wp)
        # Positive-spill ENERGY of truth and product: the same clamped
        # per-pixel channel sum _radial_centroid uses, summed over the
        # window. A truth spill at or below 1e-6 of the light's linear
        # value is FFT round-off only (node k=1 at N=256, pix_scale 0.045
        # collapses the kernel to sub-pixel), so its centroid carries no
        # direction (measured: wt sum -1.0e-8, wt max 2.8e-16 while the
        # product's wp sum is 5.6e-8, wp max 1.5e-8; both agree with the
        # independent truth at e <= 1e-6).
        st = float(np.maximum(wt.sum(axis=-1), 0).sum())
        sp = float(np.maximum(wp.sum(axis=-1), 0).sum())
        light = float(img_lin[ly, lx].max())
        if st > 1e-6 * light:
            print(f"TAIL BRANCH strict: lens={lens} r={r_target} dp={dp} "
                  f"st={st:.3e} sp={sp:.3e} light={light:.3e}")
            assert c_t * c_p > 0.0, (
                f"tail direction (radial): truth {c_t}, product {c_p}")
            assert abs(c_t - c_p) <= 0.35, (
                f"radial centroid: truth {c_t}, product {c_p}")
        else:
            print(f"TAIL BRANCH degenerate: lens={lens} r={r_target} "
                  f"dp={dp} st={st:.3e} sp={sp:.3e} light={light:.3e}")
            assert sp <= 1e-6 * light, (
                "degenerate tail direction: the truth spill is noise-only "
                f"(st={st:.3e} <= 1e-6*light={1e-6 * light:.3e}), so the "
                "centroid carries no direction, but the product's own "
                f"spill energy sp={sp:.3e} exceeds the same 1e-6 relative "
                "scale — a real product spill against a noise-only truth")
        # G-B7 at B3: the isolated pixel's coverage/denominator are REPORTED
        # (never floored, never value-gated here). The printed
        # front-composite line carries the product's own coverage_min and
        # energy ratio; the truth-side A_F/den complement it.
        fc = [l for l in out.splitlines()
              if l.startswith("  front-composite:")][0]
        printed_cov = float(
            fc.split("coverage_min=")[1].split(",")[0])
        printed_energy = float(
            fc.split("front_energy_ratio=")[1].strip())
        b = np.where(mask, 0.0, 1.0)
        t_ = np.maximum(1.0 - A_F, 0.0)
        den_truth = A_F + t_ * b
        FRONT_REPORTS.append({
            "lens": lens, "r": r_target, "dp": dp,
            "front_coverage_min": printed_cov,
            "truth_coverage_min": float(A_F[ly, lx]),
            "truth_den_min": float(den_truth[S].min()),
            "front_energy_ratio": printed_energy,
        })
        assert np.isfinite(printed_cov) and np.isfinite(printed_energy)
        # (Skeptic-8 note: the coverage-vs-A_F agreement at the light is a
        # REPORT here, never a gate — the thin fixture is report-only at B3
        # per §318; probe-B0 item 2 measured A_F at the light of 3e-4 to
        # 6.7e-4 in the epsilon regime.)
    else:
        box = int(np.asarray(raw["kernels"]).shape[-1])
        K = max(3, int(round(box * pix_scale)) | 1)
        block = np.asarray(raw["kernels"], dtype=np.float32)
        rows = [((w, None) if j == 0 else (w, j))
                for (j, w) in fx.pou_weights(zt_v, od.astype(np.float32))]
        dmap = float(np.interp(zt_v, od, ratios))
        provider = lambda j, ri: block[:, j][ri]  # noqa: E731
        alpha = float(
            np.cos(0.5 * np.pi * min(dmap / 0.10, 1.0)) ** 2
        )  # D_KNEE_LAYERED
        exp = fx.expected_point_light(
            img_lin, (ly, lx), rows=rows, kernel_provider=provider,
            box=box, K=K, pix_scale=pix_scale,
            radial_edges=np.asarray(raw["radial_edges"], dtype=np.float64),
            yx_wedge=int(wedge[ly, lx]), alpha_snap=alpha,
        )
        got = res.output_linear[ly, lx]
        assert np.allclose(got, exp, rtol=1e-6, atol=0.0), (
            f"lens={lens} r={r_target} dp={dp} front={front}: got {got}, "
            f"want {exp}"
        )
    # outside the front support the sharp identity holds (whole back scene
    # at anchor; B3 copies the back output outside S byte-exactly)
    m = np.ones((n, n), dtype=bool)
    if front:
        from scipy.ndimage import binary_dilation
        fm = np.zeros((n, n), dtype=bool)
        fm[ly, lx] = True
        S = binary_dilation(fm, structure=np.ones((3, 3), dtype=bool),
                            iterations=K // 2 + 1)
        m &= ~S
    else:
        m[ly, lx] = False
    assert np.allclose(res.output_linear[m], img_lin[m], rtol=1e-6, atol=0.0)
    return res, out, img_file, warns


# ---------------------------------------------------------------------------
# fast half: the same file-order / asymmetric-disc rules with no assets
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_fast_front_kernels_file_order_and_disc():
    """The B3 kernel-liveness rules on the hand-built tensor (no assets):
    the front rows reach the disc in FILE ORDER with the asymmetric traced
    kernels, and the full scattered disc matches the independent float64
    scatter + composite to rtol 1e-6. The file-order mutant (front block
    node columns reversed) must FAIL the same comparison."""
    from tests.unit.test_s35_front_composite import (
        block_scene, disc_error, make_tensor_dict,
    )
    good = make_tensor_dict()
    _, u8, depth, mask = block_scene(0.6, light=21)
    err, _eS, _lin, _img, _S = disc_error(good, u8, depth, mask, good)
    assert err <= 1e-6, err
    # The mutant scene sits EXACTLY on the nearest front node (dp = 1.0),
    # where the Q3 partition peaks on a SINGLE row: reversing the block then
    # substitutes a different kernel. (At dp=0.6 the depth is a SHARED node,
    # so rows 2 and 3 both carry omega = 0.5 * (1 - alpha) — equal weights —
    # and a column reversal merely swaps the equal-weight additive rows:
    # legitimately invisible, so the mutant needs the single-row depth.)
    _, u8b, depthb, maskb = block_scene(1.0, light=21, seed=17)
    mut = dict(good)
    front = dict(good["front"])
    front["kernels"] = good["front"]["kernels"][:, ::-1].copy()
    mut["front"] = front
    bad, _, _, _, _ = disc_error(mut, u8b, depthb, maskb, good)
    assert bad > 1e-3, bad   # wrong node column -> wrong disc, must be seen


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
@pytest.mark.parametrize("r_target", [0.5, 0.9])
def test_live_front_node_k1(tmp_path, monkeypatch, lens, r_target):
    raw = _raw(lens)[1]
    fd = np.asarray(raw["front_signed_diopters"], dtype=np.float64)
    _expect_at(tmp_path, monkeypatch, lens, r_target, float(fd[0]), front=True)


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
@pytest.mark.parametrize("r_target", [0.5, 0.9])
def test_live_front_node_nearest(tmp_path, monkeypatch, lens, r_target):
    raw = _raw(lens)[1]
    fd = np.asarray(raw["front_signed_diopters"], dtype=np.float64)
    _expect_at(tmp_path, monkeypatch, lens, r_target, float(fd[-1]), front=True)


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
@pytest.mark.parametrize("r_target", [0.5, 0.9])
def test_live_back_node(tmp_path, monkeypatch, lens, r_target):
    """One back node at the same |dD| as back node d=1: the back path must
    be untouched by the switch and use the file-order back block."""
    raw = _raw(lens)[1]
    od = np.asarray(raw["object_distances_m"], dtype=np.float64)
    dp_back = float(1.0 / FOCUS - 1.0 / od[1])
    _expect_at(tmp_path, monkeypatch, lens, r_target, -dp_back, front=False)


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
@pytest.mark.parametrize("r_target", [0.5, 0.9])
def test_live_front_mutant_back_kernels_fail(tmp_path, monkeypatch, lens,
                                             r_target):
    """G-B8 on the REAL v2 tensors (FIX-3, audit r1): the TRACED BACK kernel
    at the same |dD| (folded back node, 1.379 D cap for +1.6 / +2.0 D) is
    FORCED into the front block centred, after load_tensor — no candidate
    self-selection. Front nodes at or beyond +1.0 D, where the folded back
    kernel is a resolved disc (never the back S2 delta), rendered on a
    768 x 768 frame: scaled front K = 35 (lens 35) / 33 (lens 50) >= 31,
    so the mutant's disc is genuinely resolved against the front truth.
    Running the back block's node slices through the front rows must FAIL
    the disc comparison (never pass it) — the mutant may not be tolerated
    by loosening; it must be caught (guard err > 1e-3, unchanged).

    USER RULING 2026-11-20 (RULINGS.md, Tier B audit r3 STOP-2): the
    original light (u8 110, linear 0.1559 — the auditor's
    'light=1.559e-01') left the lens-50 r 0.5 +1.0 D cell NOT
    distinguishable: verbatim 'the reused-back-kernels mutant is NOT
    distinguishable (e=0.0008451226227907164)'. The e metric floors its
    denominator at 1, so it measures ABSOLUTE error and a dim light buries
    the disc-shape difference under it. The user ruled: the GUARD STAYS at
    err > 1e-3 and a coder raises the test's POWER. Raised here with a
    brighter light, MUTANT_LIGHT_U8 = 200 (linear 0.578). MEASURED (audit
    r4, runs/s35_front/probe-composite-r4/mutant*.log, recorded in
    open-items-tierA.md "Composite audit r4 measured results"): u8 245
    (linear 0.913) FAILED the positive control (unpatched render vs truth
    e 5.2e-3 lens 35 r 0.5, 2.3e-3 lens 50 r 0.5, 1.9e-2 / 1.4e-2 at
    r 0.9, against 1e-6), so the render is no longer linear in the light
    there and 245 is not used. u8 150 (linear 0.305) passes the control
    but leaves lens 50 r 0.5 dp 1.4 at max e 8.231e-04 (not
    distinguishable). At u8 200 lens 50 r 0.5 passes for every dp, the
    minimum being max e 1.560e-03 at dp 1.4 (3.139e-03 at dp 1.0). The
    windowed relative energy (report only) is 7.9e-02 to 2.5e-01. The
    positive control runs at the SAME brightness as the mutant. The guard
    stays err > 1e-3, unchanged; a miss is a STOP with the front/back
    kernel similarity at that node measured
    (scripts/s35/measure_mutant_similarity.py). Reproduce:
    pytest tests/unit/test_s35_front_kernels_live.py -m slow -k mutant -s -p no:xdist"""
    raw = _raw(lens)[1]
    fd = np.asarray(raw["front_signed_diopters"], dtype=np.float64)
    deep = [float(v) for v in fd if v >= 1.0]
    assert deep, f"no front node >= 1.0 D in {lens}"
    # POSITIVE CONTROL at the mutant frame size AND brightness: the
    # UNPATCHED render at n = 768 with light_u8 = MUTANT_LIGHT_U8 (200,
    # the MEASURED setting; u8 245 failed this control at e 5.2e-3 /
    # 2.3e-3 / 1.9e-2 / 1.4e-2) must match the
    # independent front truth at err <= 1e-6, so a later `err > 1e-3` can
    # only mean the MUTANT, never a broken scene at this size/light.
    _expect_at(tmp_path, monkeypatch, lens, r_target, deep[0],
               front=True, n=768, light_u8=MUTANT_LIGHT_U8)
    for dp in deep:
        _expect_at(tmp_path, monkeypatch, lens, r_target, dp,
                   front=True, mutant_back_kernels=True, n=768,
                   light_u8=MUTANT_LIGHT_U8)


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
def test_live_stdout_lines_present_once(tmp_path, monkeypatch, lens):
    raw = _raw(lens)[1]
    fd = np.asarray(raw["front_signed_diopters"], dtype=np.float64)
    _res, out, _img, warns = _expect_at(
        tmp_path, monkeypatch, lens, 0.5, float(fd[0]), front=True
    )
    ff = [l for l in out.splitlines() if l.startswith("  front-focus:")]
    fp = [l for l in out.splitlines() if l.startswith("  front-pass:")]
    fc = [l for l in out.splitlines() if l.startswith("  front-composite:")]
    assert len(ff) == 1 and len(fp) == 1 and len(fc) == 1
    F = int(np.asarray(raw["kernels_front"]).shape[1])
    assert f"front_nodes={F}," in ff[0]
    assert f"/{F}, K=" in fp[0]
    lines = out.splitlines()
    assert lines[lines.index(fp[0]) + 1] == fc[0]
    assert not any("front" in w.lower() for w in warns)
