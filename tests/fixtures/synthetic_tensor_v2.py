"""Synthetic schema-2.0 tensor fixture (s35 A1F; layout L-sep, locked-spec-s35 §2).

Builds the REAL shipped shape — no optiland:

- the back block is the shipped layout (R=12, D=11) in the shipped 183 px
  back box (the loader never pins the back box, only the v1 rules; the
  shipped sha256 lens pins are build gate G-B, spec §2);
- the front block is ``F = 12`` distinctive asymmetric two-lobe blobs on the
  ruled FH2 ΔD list (Q2b) in its own larger odd box (default 203 px — the
  "larger odd front box" shape). The equal-box 183/183 tensor and the
  back-larger tensor (back box 203 > front box 183, the other E10 branch)
  are built through the same factory by the tests;
- ``front_defocus_ratios`` are the Q2c-b labels derived from the back curve
  via ``ray_kernel`` (never hard-coded here);
- every front blob keeps mass above 1e-9 outside the centre-crop of the
  back box (asserted on the stored float32 bytes when the back box is
  smaller), so the E10 non-copy rule is exercised through the mass test,
  never bypassed by a lucky crop match;
- the back kernels are deliberately asymmetric (off-centre peaks, sigma_y !=
  sigma_x) so the four E10 orientations are distinct kernels; a flipped copy
  of a symmetric blob would pass an identity-only check and prove nothing.

``write_synthetic_tensor_v1`` writes the same back bytes as a v1 file, so a
test can compare the v1 and v2 loads of identical ``kernels`` bytes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from summicron.psf_model import ray_kernel as rk

R_DEFAULT = 12
D_DEFAULT = 11          # 11 back nodes, focus delta first (file order)
H_BACK = 183            # real shipped back box (R = 12, D = 11)
H_FRONT = 203           # odd, > H_BACK (larger-odd-front-box shape; the
                        # equal-box 183/183 shape is exercised in the tests)
# The ruled FH2 list (Q2b/Q2c), D: 0.1 ... 2.0 -> F = 12.
FRONT_DIOPTERS = (0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0)
FOCUS_M = 0.7
FIXTURE_EFL_MM = 35.0
FIXTURE_PITCH_FACTOR = 1.4422   # literal on purpose: independent of convolve._PITCH_FACTOR


def fixture_pitch_um(corpus_ref, efl_mm=FIXTURE_EFL_MM) -> float:
    return efl_mm * 1000.0 * FIXTURE_PITCH_FACTOR / float(corpus_ref)


def fixture_scale_keys(R, D, corpus_ref, efl_mm=FIXTURE_EFL_MM) -> dict:
    return {"efl_mm": np.float64(efl_mm),
            "pixel_pitch_um": np.full((R, D), fixture_pitch_um(corpus_ref, efl_mm), np.float64)}


U2_NOTE = ("note: tensor schema 1.0 has no front-of-focus nodes; front_focus ignored, "
           "nearer-than-focus pixels use the folded back kernels")


def _gauss(size: int, cy: float, cx: float, sy: float, sx: float) -> np.ndarray:
    ys = np.arange(size, dtype=np.float64) - cy
    xs = np.arange(size, dtype=np.float64) - cx
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.exp(-(yy * yy / (2.0 * sy * sy) + xx * xx / (2.0 * sx * sx)))


def make_back_kernels(R: int = R_DEFAULT, D: int = D_DEFAULT, H: int = H_BACK) -> np.ndarray:
    """(R, D, H, H) float32: d=0 exact centre delta; d>=1 asymmetric blobs.

    Asymmetric on purpose (peak off-centre, sigma_y != sigma_x): the E10
    orientations identity/flipud/fliplr/rot180 then differ per kernel.
    """
    k = np.zeros((R, D, H, H), dtype=np.float64)
    c = H // 2
    k[:, 0, c, c] = 1.0
    for r in range(R):
        for d in range(1, D):
            oy = 1 + (d % 4) + (r % 3)          # never centred -> flips differ
            ox = -(1 + (d % 3) + (r % 2))
            sy = 1.5 + 0.35 * d + 0.08 * r       # sy != sx -> transpose differs
            sx = 2.1 + 0.22 * d + 0.05 * r
            g = _gauss(H, c + oy, c + ox, sy, sx)
            k[r, d] = g / g.sum()
    return k.astype(np.float32)


def make_front_kernels(
    R: int = R_DEFAULT,
    front_diopters: tuple[float, ...] = FRONT_DIOPTERS,
    H: int = H_FRONT,
    back_box: int = H_BACK,
) -> np.ndarray:
    """(R, F, H, H) float32 distinctive asymmetric two-lobe blobs, L1 = 1.

    The lobe peaks are strongly off-centre and each blob carries a broad
    diffuse tail (E10 sizes the front box to the PSF precisely because real
    front blobs have energy over the whole box). So every blob has mass
    above 1e-9 in the region outside the centre-crop of ``back_box`` —
    asserted on the stored float32 bytes when ``back_box < H``; with an
    equal or larger back box there is no outside region and the E10 mass
    rule does not apply to the smaller block. No blob is a delta, a flip or
    a reuse of a back kernel.
    """
    F = len(front_diopters)
    kf = np.zeros((R, F, H, H), dtype=np.float64)
    c = H // 2
    inside = None
    if back_box < H:
        start = (H - back_box) // 2
        stop = start + back_box
        inside = np.zeros((H, H), dtype=bool)
        inside[start:stop, start:stop] = True
    for r in range(R):
        for k in range(F):
            oy1 = 17 + 3 * k + (r % 4)
            ox1 = -(17 + 2 * k + (r % 3))
            oy2 = -(19 + 2 * k + ((r // 4) % 3))
            ox2 = 18 + 4 * k + ((r // 3) % 4)
            sy = 5.0 + 0.7 * k + 0.13 * r
            sx = 3.5 + 0.5 * k + 0.09 * r
            g = _gauss(H, c + oy1, c + ox1, sy, sx)
            g = g + (0.4 + 0.15 * k) * _gauss(H, c + oy2, c + ox2, sx, sy)
            g = g + 0.02 * _gauss(H, c, c, 38.0, 38.0)  # diffuse E10 tail
            kf[r, k] = g / g.sum()
    out = np.ascontiguousarray(kf.astype(np.float32))
    if inside is not None:
        # Same threshold as the E10 mass rule (ray_kernel._E10_OUTSIDE_EPS):
        # mass at or below 1e-9 counts as ZERO there, so a blob with only
        # sub-threshold outside mass would pass a strict-nonzero check here
        # while being silently bypassed by _e10_non_copy_check.
        eps = rk._E10_OUTSIDE_EPS
        for r in range(R):
            for k in range(F):
                if not np.any(np.abs(out[r, k][~inside]) > eps):
                    raise ValueError(
                        f"synthetic front blob (r={r}, k={k}) has no mass above {eps} "
                        f"outside the centre-crop of the back box; E10 must be "
                        f"exercised, not bypassed"
                    )
    return out


def make_synthetic_v1_dict(
    R: int = R_DEFAULT, D: int = D_DEFAULT, H: int = H_BACK
) -> dict:
    """npz-ready dict of the v1 keys (schema_version '1.0')."""
    return {
        "kernels": make_back_kernels(R=R, D=D, H=H),
        "radial_edges": (
            rk.RADIAL_EDGES.copy() if R == 12 else np.linspace(0.0, 1.0, R + 1)
        ),
        "defocus_ratios": np.linspace(0.0, 1.0, D),
        "object_distances_m": (
            rk.OBJECT_DISTANCES_M.copy() if D == 11 else np.linspace(0.7, 20.0, D)
        ),
        "focus_distance_m": np.array(FOCUS_M),
        "corpus_ref_long_edge": np.int64(5712),
        **fixture_scale_keys(R, D, 5712),
        "delta_guard_applied": np.array(True),
        "otf_norm_applied": np.array(False),
        "schema_version": np.array("1.0"),
    }


def make_synthetic_v2_dict(
    R: int = R_DEFAULT,
    D: int = D_DEFAULT,
    H: int = H_BACK,
    Hf: int = H_FRONT,
    front_diopters: tuple[float, ...] = FRONT_DIOPTERS,
) -> dict:
    """npz-ready dict of a schema 2.0 (L-sep) tensor with the v1 bytes above.

    Built through ``ray_kernel.assemble_front_block`` so the helper is on the
    happy path too (forces no delta, L1-normalises, derives the Q2c-b labels
    and the front distances from the back curve — never hard-coded here —
    and writes both sha256 pins plus the required ``front_transmission*``
    and ``front_build`` keys).
    """
    base = make_synthetic_v1_dict(R=R, D=D, H=H)
    F = len(front_diopters)
    kf = make_front_kernels(R=R, front_diopters=front_diopters, H=Hf, back_box=H)
    return rk.assemble_front_block(
        base,
        kf,
        np.asarray(front_diopters, dtype=np.float64),
        front_transmission=np.full((R, F), 0.98, dtype=np.float64),
        front_transmission_nominal_disc=np.full((R, F), 1.0, dtype=np.float64),
        front_pixel_pitch_um=np.full((R, F), fixture_pitch_um(5712), dtype=np.float64),
        front_build=np.array("optiland 0.9.1 seed=24 rays_grid=1600 git=s35-a1"),
    )


def write_synthetic_tensor_v1(
    path: str | Path, R: int = R_DEFAULT, D: int = D_DEFAULT, H: int = H_BACK
) -> Path:
    """Persist the synthetic v1 file (same back bytes as the v2 file)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(path), **make_synthetic_v1_dict(R=R, D=D, H=H))
    return path


def write_synthetic_tensor_v2(
    path: str | Path,
    R: int = R_DEFAULT,
    D: int = D_DEFAULT,
    H: int = H_BACK,
    Hf: int = H_FRONT,
    front_diopters: tuple[float, ...] = FRONT_DIOPTERS,
) -> Path:
    """Persist the synthetic v2 file (L-sep: v1 back bytes + front block)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(path),
        **make_synthetic_v2_dict(
            R=R, D=D, H=H, Hf=Hf, front_diopters=front_diopters
        ),
    )
    return path
