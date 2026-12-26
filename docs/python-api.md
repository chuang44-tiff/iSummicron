# Python API

Back to the [README](../README.md). The CLI is a thin wrapper around two names: `RenderOptions` and `render_image`.

```python
from pathlib import Path
from summicron.render.api import RenderOptions, render_image

opts = RenderOptions(
    image_path=Path("iphoneImage/Demo_tree_input.HEIC"),
    focus_xy=(0.41, 0.46), downres=2048,
    hdr_source="macos", out_dir=Path("runs/render"),
)
result = render_image(opts, on_progress=print)
print(result.output_path, result.mode, round(result.elapsed_s, 1))
```

Notes:

- The fields of `RenderOptions` mirror the [CLI flags](cli-reference.md) (`--depth-scale` is `depth_scale`, and so on). `image_path`, `tensor_path` and `out_path` are the names for `--image`, `--tensor` and `--output`.
- `lens` is `"35"`, `"50"`, `"petzval85"` (experimental) or `None` (the default, which means the 35 mm lens). The accepted keys are the bundled lenses; an unknown key stops with a `ValueError` that lists them, and `"petzval35"`, removed in 0.6.1, with one that names `"petzval85"`. It cannot be combined with `tensor_path`. `"petzval85"` renders up to 2713 px on the long edge, so set `downres=2048`; a larger render raises `ValueError`. With the other lenses, so does a photo clearly above 24 megapixels, such as 48 MP: set `downres=5712` or smaller.
- `engine` is `"reference"` (the default), `"tiled"` or `"gpu"`, the same as `--engine`. The `"gpu"` value is accepted when the options are built and refused when the render starts if mlx or a Metal GPU is missing (`ValueError`, with the message the CLI prints). With `occlusion_compositing="on"` a fast engine runs the reference engine and reports a `note: engine ... -> reference` line through `on_progress`. See [Render engines](usage.md#render-engines).
- `edge_layers` (since 0.6.0, Python only; no CLI flag) is `"auto"` by default: the photo is cut into layers where the depth jumps, each layer is blurred on its own, and they are stacked with the nearest on top. This works with every bundled lens and every engine.
  - `"auto"` draws the edges with the older 0.5.5 method where layers cannot apply: no clear depth step, estimated depth or `depth_mapping="linear"`, `occlusion_compositing="on"`, `front_focus=False`, a table without front shapes, a legacy `back_blend` or `box_parity`, `bright_stamp="peak"`, or an explicit `back_halo` of `"on"` or `"off"`. It never falls back because of memory: a render that does not fit the budget raises an error that names a smaller `downres`.
  - `"off"` always uses the 0.5.5 method. With `wedge_blend="legacy"` as well, everything is drawn the 0.5.5 way. The pixels still differ a little from 0.5.5 when the photo has a phone depth map, because 0.6.1 enlarges that map differently, and there is no switch for that.
  - `"on"` is strict. It raises `ValueError` for the settings above that rule layers out (`back_halo="off"` is allowed). A photo with no clear depth step still gets the 0.5.5 method.
  - The low-level `render()` function keeps `"off"` as its own default. See [Subject edges and occlusion](how-it-works.md#subject-edges-and-occlusion).
- `edge_lights` (since 0.6.1, Python only; no CLI flag) is `"auto"` by default: a small background light that touches the subject's edge becomes a lens disc partly covered by the subject, instead of a small sharp dot.
  - `"auto"` acts only where the edge layers are used, and only on a light with at least 16 similar lights near it (within 256 px in a 2048 px picture, each more than half as bright as this one at its peak). Photos without such lights are not changed by it.
  - `"off"` turns this off. It does not bring back the 0.6.0 render: 0.6.1 also enlarges the phone's depth map differently and reduces marks along the subject's edge, and these have no switch. Any other value, `"on"` included, raises `ValueError`.
  - The low-level `render()` function keeps `"off"` as its own default. See [Lights at the subject's edge](how-it-works.md#lights-at-the-subjects-edge).
- `wedge_blend` (since 0.6.0, Python only; no CLI flag) is `"linear"` by default: the lens shapes are turned to 64 directions around the frame, and each pixel blends the two nearest. `"legacy"` gives the 8 fixed 45° steps of 0.5.5 and earlier. Any other value raises `ValueError`. The low-level `render()` function keeps `"legacy"` as its own default. See [How it works](how-it-works.md#64-blended-directions-and-the-rotation).
- `front_focus` (since 0.5.3, Python only; there is no CLI flag) is `True` by default: content in front of the focus point gets its own front-of-focus lens shapes, and its blur covers the subject behind it. `RenderOptions(front_focus=False)` folds front and back together as 0.5.2 did (with 0.5.4 weights), and turns the edge layers off. It must be a `bool` (anything else raises `ValueError`), and it has an effect only with a table that carries front shapes (all bundled lenses do; a `tensor_path` table built by 0.5.2 or earlier always folds). With it on, `bright_stamp="peak"` is refused with a `ValueError` when the scene has pixels in front of focus; see [Troubleshooting](troubleshooting.md#bright-stamp-peak-is-refused). The low-level `summicron.render.convolve.render()` function keeps `front_focus=False` as its own default, so calling it directly does not run the front pass unless you pass `front_focus=True` (with a front mask).
- `back_blend` (since 0.5.4, Python only; no CLI flag) is `"tent"` by default: layers are blended with weights that are straight lines in diopters, at most two layers per pixel. `"legacy"` gives the 0.5.3 flat-topped smooth weights in meters. `box_parity` (since 0.5.4, Python only) is `"odd"` by default: a scaled shape with an even side is resampled once to the next odd side; `"legacy"` pads it around the center as 0.5.3 did. Both raise `ValueError` for any other value. `"legacy"` for both and for `wedge_blend`, together with a table built by 0.5.3, gives the 0.5.3 way of blurring (not its exact pixels, because of the depth change in 0.6.1). The low-level `render()` function keeps the legacy values as its own defaults, as it does for `front_focus`.
- `back_halo` (since 0.5.5, Python only; no CLI flag) is the older halo fix, `"auto"` by default. Since 0.6.0 it matters only for renders without edge layers. An explicit `"off"` or `"on"` also turns the `"auto"` edge layers off, so code that sets it keeps its method: `back_halo="off"` gives the 0.5.4.1 edges and `back_halo="on"` the 0.5.5 fix. In a render without layers, `"auto"` uses the fix when it fits the memory budget, and otherwise reports a `note: back_halo auto -> off` line through `on_progress`. It is also off for `"petzval85"`, whose blur is too strong for it. `"on"` never falls back: it raises an error if the render does not fit the budget, and `ValueError` together with `occlusion_compositing="on"`, `back_blend="legacy"`, `front_focus=False` or a table without front shapes. The low-level `render()` function keeps `"off"` as its own default.
- `kernel_family`, `lens_aperture_mm` and `psf_norm` were removed in 0.5.0 and raise `TypeError`; use `lens`. Kernels are always L1-normalized.
- Invalid values raise `ValueError` when the options are constructed, with the same message the CLI prints.
- `render_image` returns a result with `output_u8` (always set, an `(H, W, 3)` uint8 array), `output_linear` (set for HDR renders, or when `RenderOptions(return_linear=True)`), `mode`, `elapsed_s` and `output_path`. Set `RenderOptions(save=False)` to skip every disk write.
- Pass `cancel=threading.Event()` and set it from another thread to stop a render; the call then raises `CancelledError`.
- `on_progress` receives one line of text per step.
