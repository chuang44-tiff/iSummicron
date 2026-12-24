# summicron/render/ -- Summicron PSF Renderer

Apply ray-traced 35 mm f/2 point-spread functions (US patent 3,006,249,
Example II, via optiland) to any input photo. Center stays sharp; edges and
corners pick up the blur character of the traced lens. `--lens 50` selects the
50 mm f/2 double-Gauss instead.

## Quick start

```bash
# Render an iPhone photo (HEIC, JPEG, or PNG). --lens defaults to 35 (wheel-shipped
# summicron/_artifacts/psf_lens35_us3006249_fu0.4.npz).
isummicron render --image ~/Photos/IMG_1234.HEIC --out-dir ./runs/render
```

Output lands in `runs/render/` as both JPEG (q95) and PNG.

## Pipeline overview

1. **Tensor build** (`scripts/build_psf/`, offline, optiland)
   -- ray-traces per-distance, per-radius PSFs into the
   `(R=12, D=11, H, W)` back block of the render tensors shipped in `../_artifacts/`. Since 0.5.3 the same files also carry a front-of-focus block `(R=12, F=12, Hf, Wf)` (schema 2.0, own box: 251 px for lens 35, 243 px for lens 50). Since 0.5.4 the back nodes are diopter nodes (0.1 ... 1.3786 D behind the focus), not geometric metres.
2. **Render** (`convolve.py`) -- loads the tensor and an input image, builds
   a defocus map from `depth_m` in meters (LiDAR or the depth model),
   partitions the image into 11 back defocus slots (1 in focus plus 10
   blurred, plus 12 front slots since 0.5.3) x
   12 radial slabs x 8 angular wedges, FFT-convolves each partition with a
   rotated kernel (P1.0), composites via cos^2 slab taper with partition-of-unity
   normalization (P1.1), and applies mask weights after convolution to avoid
   ghost-copy artifacts on extended objects (P1.3).

### Engines (0.5.2)

`--engine reference` (default) is the full-frame path, byte-identical to earlier releases. `--engine tiled` is opt-in: `_engine_tiled.py` convolves overlapping tiles (overlap-save, schedule in `_tile_schedule.py`) with the same kernel bank (12 radial bins x 11 slabs x 8 rotated wedges), weights computed on the fly, and tiles without bright pixels skip the bright inverse. It matches the reference in linear light with `e = |d|/max(ref,1)`: max e <= 1e-5, p99.9 <= 1e-6, energy ratio within 1e-5, u8 max|d| <= 1, over the full frame and the field-edge annulus (`radial_frac > 0.8`). That ceiling is hard on real scenes and on standard charts at L1 bright-stamp gain <= 4. For the stress family (peak stamp on HDR, large saturated LDR patches, 50x to 1000x lights, L1 gain >= 8, dense HDR fields, lens 50 peak on dense small frames) the only hard rule is: p99.9 of the tiled error against a float64 truth is no worse than 1.5x the reference's own float32 error against the same truth, full frame and annulus (user ruling 2026-11-13). The per-pixel max (absolute and ratio) is reported, not gated: it can exceed 1e-5 there, for the reference engine too, and in some rows the tiled engine is somewhat worse (example: lens 50 peak stamp 8x HDR, 1.04e-5 vs 8.0e-6). A single light at 100,000x white is outside the ruled stress range (up to 1000x) and is not gated: its measured p99.9 ratio against a float64 truth is 1.8 (tiled 4.7e-3 vs reference 2.6e-3 full frame), while in the field-edge annulus the tiled engine is more accurate (1.1e-7 vs 8.2e-4). The 4th digit of `bright_energy_ratio=` in the stdout line may differ by 1 at a rounding boundary (identical on the real goldens). `--engine gpu` (`_engine_gpu.py`, MLX on the Apple GPU) runs the same tile schedule and kernel bank with float32 kernel spectra computed on the GPU (user ruling 2026-11-14). Tier C ceilings, hard on real scenes and standard charts: max e <= 1e-4, p99.9 e <= 1e-5, energy within 1e-5, u8 max|d| <= 1, PSNR >= 70 dB, full frame and annulus. Stress family: only p99.9 vs float64 truth within 7x of the reference's own float32 error (MLX float32 FFTs are less precise than scipy's); per-pixel max is reported, not gated; a 100,000x light is out of scope. Deterministic per fixed batch configuration on one machine; never md5-pinned. Strict error (exit 2) when mlx or Metal is missing. Not available: `tiled` for kernel side > 255, non-square kernels or a non-standard pad (error, use `reference`). `--occlusion-compositing on` runs the reference engine and prints a `note:` line (for `tiled` and `gpu`).

## CLI commands

```bash
# Render (CLI subcommand; also `python -m summicron.render.convolve`)
isummicron render --image INPUT --out-dir ./runs/render/

# Rebuild a tensor (build-time tooling, needs the optiland env)
conda run -n optiland python scripts/build_psf/build_raytrace_tensor.py --help
```

## Direct Python usage

```python
from summicron.render._artifacts import default_tensor_path
from summicron.render.convolve import load_image, load_tensor, render, save_results
from pathlib import Path

image_srgb = load_image("photo.jpg")        # float32 [0,1] sRGB
tensor = load_tensor(default_tensor_path())  # wheel-shipped canonical tensor

# depth_m (meters, (H, W)) is REQUIRED and keyword-only. The tensor must
# carry object_distances_m metadata (the wheel-shipped canonical one does).
import numpy as np
H, W = image_srgb.shape[:2]
depth_meters = np.full((H, W), 2.0, dtype=np.float32)   # 2m flat scene
output_u8, output_linear = render(image_srgb, tensor, depth_m=depth_meters)

save_results(output_u8, "photo", Path("./output"))
```

### Typed API and probes

`RenderOptions.canonical_bench(image_path, focus_xy)` is the blessed
in-process entry for probes: it builds the exact canonical bench options
(same flags as `runs/vibe_bench/README.md`). Pass overrides as kwargs, e.g.
`return_linear=True` for linear-domain probes and `save=False` to skip
writing to disk:

```python
from summicron.render.api import RenderOptions, render_image
opts = RenderOptions.canonical_bench("IMG_6915.HEIC", (0.40, 0.45),
                                     return_linear=True, save=False)
result = render_image(opts)   # result.output_linear / result.output_u8
```

Since Run 6 the canonical bench is the new default look (guided LiDAR depth,
diopter mapping, input-lut tone). `old_look=True` builds the pre-flip look
(`CANONICAL_FLAGS_OLD`: linear depth x10, Core Image tone):

```python
opts = RenderOptions.canonical_bench("IMG_6915.HEIC", (0.40, 0.45),
                                     old_look=True, return_linear=True, save=False)
```

`RenderResult.diagnostics.resolved` reports what the `auto` modes resolved to.

When `--out-dir` is omitted, output goes to `./runs/render` under the
current working directory.

The renderer works in linear light internally (sRGB decode on input, re-encode
on output) and uses `scipy.signal.fftconvolve` per depth slab.

## What the output looks like

- **Center** stays sharp -- the defocus map is 0 at image center, so the
  kernel there is a near-delta (identity).
- **Edges and corners** pick up progressive blur shaped by the ray-traced PSF kernels
  (optiland). The blur is not a
  uniform Gaussian; it carries the asymmetric coma character of the traced lens,
  with tails pointing radially outward (P1.0 kernel rotation).
- Transitions are smooth thanks to triangular-weight blending across the defocus
  slots (11 back, plus 12 front since 0.5.3) combined with cos^2 slab taper across 12 radial slabs (P1.1), both with
  partition-of-unity normalization.

## Tensor evolution

**Halo fix (0.5.5):** `RenderOptions.back_halo` (`"off"`, `"on"`,
`"auto"`; default `"auto"`; API only, no CLI flag) reduces the halo just behind
the subject. `_halo.py` holds its two parts: a per-slab source mask in the back
gather and a depth-scaled spill taper on the final linear output. `auto` is on
in the tiled and gpu engines, and in the reference engine only when the memory
guard admits the render (otherwise off, with a `note:`). It is silently off with
occlusion compositing on, `back_blend="legacy"`, or a folded front mapping
(`front_focus=False` or a schema 1.0 tensor). It is also off, with a `note:`,
for a tensor whose blur grows faster than `_halo.AUTO_MAX_SLOPE` per diopter
(`petzval85`, or a `--tensor` file as strong), where the fix leaves a stair-stepped
edge; an explicit `"on"` still works there. `"off"` reproduces 0.5.4 byte for
byte, and `render()` keeps `"off"`. The tensors are unchanged.

**Current tensors (0.5.4):** ray-traced (optiland) PSF tensors, schema 2.0. The back
block is `kernels(R, D, H, W)` = `(12, 11, 183, 183)` float32 at iPhone pixel
pitch (`corpus_ref_long_edge=5712`). RAW (not OTF-normalized); center
`(r=0, d=0)` is an exact single-pixel delta, shared as the focus node. The 10
traced back nodes are at 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2 and
1.3786 D behind the focus (0.753 ... 20 m; 0.5.3 had geometric metres, 0.407 D
for the first node). Slab weights are linear hats in diopters on the signed
node list (`RenderOptions.back_blend`, default `"tent"`), and an even zoomed
kernel side gets one affine resample into K = Z + 1
(`RenderOptions.box_parity`, default `"odd"`). Both switches are API-only; the
`"legacy"` values reproduce 0.5.3 on a 0.5.3 tensor. The front
block is `kernels_front` = `(12, 12, Hf, Wf)`, one node per front diopter
0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0 D in front of the
0.70 m focus, with its own box. The two blocks are read through a signed index
map (`ray_kernel.signed_view`, 23 signed diopters, `focus_index` 10). Single
trace focus distance (0.70 m).

**Tap-to-focus and the wrap (Q5).** Under `--depth-mapping linear`
the tap moves the anchor with `depth/estimate.py::signed_tap_focus_shift`,
which keeps the sign of the offset. Under `diopter` the anchor comes from
`apply_tap_focus_shift` and the side is then decided by
`depth/diopter.py::signed_equivalent_depth`. Either way, for both depth
sources, pixels nearer than the anchor go to front nodes and nothing wraps or
folds. The old
wrap-around (near pixels folded onto the far side) remains only on the folded
path, which runs with a schema 1.0 tensor or with `front_focus=False`. Offsets
beyond the nearest front node (2.0 D) clamp to it and a `note:` line prints the
fraction.

**Note:** an earlier measured-PSF tensor `(6, 4, 129, 129)` came from the
removed measured-PSF pipeline (recoverable from tag `shelved-corpus-pipeline-v1`).
The live tensors are the two optiland ones in `_artifacts/`.

**Future — multi-focus-distance bank (P1.6):** 5 tensors at different
focus distances (0.7 m, 1.5 m, 3 m, 5 m, infinity). Tap-to-focus picks the
nearest tensor. The wrap-around is already gone on the default path (0.5.3);
folding remains only for schema 1.0 tensors or `front_focus=False`. Each tensor is
`(12, 11, 183, 183)` at ship pitch. See (dev-only planning doc, not shipped)
for the iPhone on-device plan (~125 MB bank at fp16).
(Note: P1.3 is the FFT convolve-then-blend fix, not this item. Multi-distance
bank was reprioritized to P1.6 after P1.2 distance-indexed renderer shipped.)

## Pixel-pitch kernel scaling (Day 6)

The renderer auto-scales PSF kernels to match the input image resolution.
The 4D tensor stores `corpus_ref_long_edge`. The live tensors use
5712 (iPhone long edge); the legacy corpus tensor used 5976 (M10 long edge).
At render time, `pix_scale = max(H, W) / corpus_ref_long_edge` shrinks the
183x183 (shipped) or 129x129 (legacy) kernels to the correct size for the working
image (e.g. ~44x44 at 2048px). The fallback default of 5976 fires a `load_tensor`
warning when the tensor lacks the `corpus_ref_long_edge` key. The FFT pad size
is derived dynamically from the scaled kernel rather than hardcoded.

## Known limitations

- **Simulated PSFs.** Kernels are ray-traced design prescriptions, not measured from a
  physical lens.
- **No LoCA (longitudinal chromatic aberration).** The same grayscale kernel
  is applied to R, G, and B identically. The green/magenta fringing
  Summicron shows at wide apertures is not modeled.
- **Per-pixel kernel rotation (P1.0, shipped 2026-04-15).** Each radial slab is
  partitioned into N_ANG=8 angular wedges (45° each). The kernel for each wedge
  is rotated by `-(theta + 90°)` from the tensor's native UP direction to follow
  the pixel's azimuth. Delta kernels (peak > 0.5 of L1) skip
  rotation; all 8 angular masks collapse into one FFT (angular merge, P1.1).
  Render time vs. pre-rotation: ~6× at 5712 px (334s vs 55s); working res
  (~2000×3000) is ~28s.
- **Slab-boundary ring artifact (fixed P1.1, shipped 2026-04-15).** Hard
  binary slab masks produced brightness/sharpness steps at each radial boundary.
  Replaced with cos^2 taper (half-width 0.5 slab-widths) with partition-of-unity
  normalization. A small residual seam (~38× 2nd-deriv vs median, pre-existing)
  remains at slab edges; tracked for P2 per-pixel interpolation.
- **Convolve-then-blend order (fixed P1.3, shipped 2026-04-16).** Prior
  architecture multiplied the mask into the image before FFT, cutting extended
  objects along slab/wedge boundaries and producing ghost copies ("double oval"
  artifact on bokeh discs). Fixed by applying all masks after convolution.
  See (dev-only planning doc, not shipped).
- **Off-axis in-focus Wiener artifacts (P0.1 F1).** The v3 `[r≥1, d=0]`
  Wiener-normalized kernels have peaks at the 183² patch edge rather than
  center. These are now selected for off-axis pixels on flat-defocus fixtures
  after P0.2. A `RuntimeWarning` fires when a flat-zero defocus map is
  detected. Fix tracked as P0.1 follow-up F1.
- **Memory guard.** Images above 36 MP (6000x6000) are rejected to keep
  RAM usage reasonable on the reference NumPy path.

## Tensor export contract

A `--tensor` / `tensor_path` file is an `.npz` written with `allow_pickle=False`.
The renderer refuses (one `render:` line, exit 2) a file that breaks the checked
rules below. The unchecked rules are just as binding: a file that breaks them
renders without error, but with the lens character in the wrong place.

### Required keys, every schema

- `kernels`: float32 `(R, D, H, W)`, `H == W`, odd; every `(r, d)` slice sums to 1 (L1);
  `kernels[:, 0]` is an exact centred single-pixel delta (the focus node).
- `radial_edges`: `R + 1` values, increasing, `0 ... 1`.
- `defocus_ratios`: exactly `linspace(0, 1, D)`, float64. It is a label, not a physical
  scalar; `[0]` is the focus delta. `D_KNEE_LAYERED = 0.10` is a threshold on it.
  (Checked only for finite and increasing.)
- `object_distances_m`: `D` values, increasing, `[0] == focus_distance_m`.
- `focus_distance_m`, `schema_version` (`"1.0"` or `"2.0"`),
  `otf_norm_applied = False`, `delta_guard_applied = True`.
- `corpus_ref_long_edge` (int). Kernels are scaled by `max(H, W) / corpus_ref_long_edge`
  of the photo; the pitch is never read for rendering.
- `efl_mm` (finite, > 0) and `pixel_pitch_um` (`(R, D)`), with
  `pitch_um = efl_mm * 1000 * 1.4422 / corpus_ref_long_edge` on every element to rtol 1e-3.
  1.4422 is the builder's iPhone 24 mm-equivalent framing factor
  (`scripts/build_psf/build_raytrace_tensor.py` `PITCH_FACTOR`). A file without
  `efl_mm` or `pixel_pitch_um` is refused.

### Field radius (unchecked; get it right)

- Row `r` is traced at field angle `tan(theta_r) = c_r * tan(half_field)`, where `c_r` is the
  midpoint of `radial_edges[r]` and `radial_edges[r + 1]`, and
  `half_field = atan(21.633 mm / efl_mm)` (the 24x36 half-diagonal at the lens EFL).
- The reader puts `r = 1` at the photo corner: `radial_frac = hypot(y, x) / hypot(cy, cx)`.
- Do NOT define `r = 1` as the frame half-diagonal at the stored pixel pitch
  (an `h_max_mm` convention). Such a file passes every check and puts swirl and cat-eye at
  the wrong radius.

### Kernel orientation (unchecked; get it right)

- Rows are meridional, columns tangential. Store the PSF for a field point straight above
  the image centre: outward (away from the centre) is toward decreasing row,
  `OUTWARD_ROW_SIGN = -1` (`summicron/psf_model/ray_kernel.py`).
- Do not pre-rotate; the reader rotates per azimuth. The front block follows the same rule.
- Kernels are monochrome.

### Schema 2.0 adds

- The full front block that `ray_kernel.validate_v2` checks, including
  `front_pixel_pitch_um` (same pitch rule, checked), `kernels_sha256` and
  `kernels_front_sha256`.
- Until the back-node grid is relaxed, schema 2.0 requires `D = 11` with `focus_index = 10`.
  Other grids ship as schema 1.0. With `front_focus` on, a 1.0 file prints a `note:` line
  and nearer-than-focus pixels use the folded back kernels.

### Optional

- `kernels_sha256` on schema 1.0 (verified when present).
- `lens_name` (0-d unicode; sanitised to `[A-Za-z0-9.-]`, 32 characters; else the file stem).
- `framing_equiv_focal_mm` (informational, 24).
- `back_diopters` (schema 2.0, 0.5.4): the `D - 1` traced back nodes in diopters behind
  the focus, without the leading 0. When present, `validate_v2` checks that it is strictly
  increasing, starts above 0 and equals `1/od[0] - 1/od[1:]` (to 1e-9 D), and it refuses
  any traced back node that is a byte copy of another, in any rotation or mirror.
  The back grid is read from `object_distances_m` either way; it need not be geometric.

### Never in the file

Inventor or assignee names, or any filesystem path.

### Identity

- Output filenames carry `_t-<name>-<first 8 hex of sha256 of the whole file>`.
  Re-compressing the file changes the tag.
- `resolved` carries `tensor_name`, `tensor_sha256`, `tensor_schema` and, when stored,
  `tensor_kernels_sha256`.
