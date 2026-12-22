# Python API

Back to the [README](../README.md). The CLI is a thin wrapper around two names: `RenderOptions` and `render_image`.

```python
from pathlib import Path
from summicron.render.api import RenderOptions, render_image

opts = RenderOptions(
    image_path=Path("iphoneImage/Demo_input.HEIC"),
    focus_xy=(0.40, 0.39), downres=2048,
    hdr_source="macos", out_dir=Path("runs/render"),
)
result = render_image(opts, on_progress=print)
print(result.output_path, result.mode, round(result.elapsed_s, 1))
```

Notes:

- The fields of `RenderOptions` mirror the [CLI flags](cli-reference.md) (`--depth-scale` is `depth_scale`, and so on). `image_path`, `tensor_path` and `out_path` are the names for `--image`, `--tensor` and `--output`.
- `lens` is `"35"`, `"50"`, `"petzval35"` or `None` (the default, which means the 35 mm lens). The accepted keys are the bundled lenses; an unknown key stops with a `ValueError` that lists them. It cannot be combined with `tensor_path`.
- `engine` is `"reference"` (the default), `"tiled"` or `"gpu"`, the same as `--engine`. The `"gpu"` value is accepted when the options are built and refused when the render starts if mlx or a Metal GPU is missing (`ValueError`, with the message the CLI prints). With `occlusion_compositing="on"` a fast engine runs the reference engine and reports a `note: engine ... -> reference` line through `on_progress`. See [Render engines](usage.md#render-engines).
- `front_focus` (since 0.5.3, Python only; there is no CLI flag) is `True` by default: content in front of the focus point gets its own front-of-focus lens shapes and its blur is laid over the subject behind it. `RenderOptions(front_focus=False)` folds front and back together as 0.5.2 did (with 0.5.4 weights). It must be a `bool` (anything else raises `ValueError`), and it has an effect only with a table that carries front shapes (all three bundled lenses do; a `tensor_path` table built by 0.5.2 or earlier always folds). With it on, `bright_stamp="peak"` is refused with a `ValueError` when the scene has pixels in front of focus; see [Troubleshooting](troubleshooting.md#bright-stamp-peak-is-refused). The low-level `summicron.render.convolve.render()` function keeps `front_focus=False` as its own default, so calling it directly does not run the front pass unless you pass `front_focus=True` (with a front mask).
- `back_blend` (since 0.5.4, Python only; no CLI flag) is `"tent"` by default: layers are blended with weights that are straight lines in diopters, at most two layers per pixel. `"legacy"` gives the 0.5.3 flat-topped smooth weights in meters. `box_parity` (since 0.5.4, Python only) is `"odd"` by default: a scaled shape with an even side is resampled once to the next odd side; `"legacy"` pads it around the center as 0.5.3 did. Both raise `ValueError` for any other value. `"legacy"` for both, together with a table built by 0.5.3, reproduces 0.5.3 output. The low-level `render()` function keeps the legacy values as its own defaults, as it does for `front_focus`.
- `back_halo` (since 0.5.5, Python only; no CLI flag) is `"auto"` by default and reduces the halo beside a subject that sits just behind the focus point. `"auto"` turns it on when the render fits the memory budget with the fix. With the bundled lenses, `engine="tiled"` and `"gpu"` fit up to the full 24 megapixels; `"reference"` fits at 2048 px but not at the full 24 megapixels, where the render runs without the fix and reports a `note: back_halo auto -> off` line through `on_progress`. `"off"` gives the 0.5.4.1 render. `"on"` never falls back: it raises an error if the render does not fit the budget, and `ValueError` together with `occlusion_compositing="on"`, `back_blend="legacy"`, `front_focus=False` or a table without front shapes (`"auto"` is silently off in those cases). The low-level `render()` function keeps `"off"` as its own default. See [Subject edges and occlusion](how-it-works.md#subject-edges-and-occlusion).
- `kernel_family`, `lens_aperture_mm` and `psf_norm` were removed in 0.5.0 and raise `TypeError`; use `lens`. Kernels are always L1-normalized.
- Invalid values raise `ValueError` when the options are constructed, with the same message the CLI prints.
- `render_image` returns a result with `output_u8` (always set, an `(H, W, 3)` uint8 array), `output_linear` (set for HDR renders, or when `RenderOptions(return_linear=True)`), `mode`, `elapsed_s` and `output_path`. Set `RenderOptions(save=False)` to skip every disk write.
- Pass `cancel=threading.Event()` and set it from another thread to stop a render; the call then raises `CancelledError`.
- `on_progress` receives one line of text per step.
