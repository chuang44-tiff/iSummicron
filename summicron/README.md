# summicron/ -- Python package

Source code for the iSummicron renderer. Import name `summicron`, distribution and CLI `isummicron` (entry point `cli.py:main`).

The default lens (`--lens 35`) is a 35 mm f/2 ray-traced from the expired US patent 3,006,249, Example II, using optiland; `--lens 50` is a 50 mm f/2 double-Gauss. Both are traced design prescriptions, not measured lenses. Since 0.5.3 pixels nearer than the focus plane use traced front-of-focus kernels (`RenderOptions.front_focus`, API only, default on).

| Directory | Contents |
|---|---|
| `render/` | The renderer, the shared CLI argument definitions and the `RenderOptions` / `render_image` API. |
| `depth/` | LiDAR depth decode from Portrait HEIC, the Depth Anything V2 fallback, tap-to-focus. |
| `io/` | macOS HDR load and tonemap (Core Image). |
| `psf_model/` | Ray-traced PSFs to render tensor (`ray_kernel.py`, with the schema 2.0 front-block helpers); the build is `scripts/build_psf/`. |
| `eval/` | Image-quality metrics. |
| `tools/` | The focus-point picker (`anchor_picker`). |
| `_artifacts/` | The shipped PSF tensors, `psf_lens35_us3006249_fu0.4.npz` and `psf_lens50_doublegauss_fu0.4.npz` (schema 2.0: a 12 x 11 back block, retraced on a diopter grid in 0.5.4, plus a 12 x 12 front-of-focus block, 4.2 and 5.4 MB). |

See the repository README for installation and usage.
