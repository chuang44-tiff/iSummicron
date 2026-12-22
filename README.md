# iSummicron

[![CI](https://github.com/chuang44-tiff/iSummicron/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/chuang44-tiff/iSummicron/actions/workflows/ci.yml)

**Real-lens bokeh for iPhone Portrait photos: blur shapes ray-traced from public lens designs, changing with position in the frame and with depth.**

A phone's portrait mode computes its blur. A real lens doesn't: its blur spots have bright rims, and toward the frame edge they turn into eggs and cat's eyes that circle the center. iSummicron ray-traces three lens designs to get those shapes (their point spread functions, or PSFs), then paints them into your photo using its depth map.

[![Synthetic Christmas lights: the sharp input, a plain round disc and the real-lens 35 mm f/2 blur, bottom-left corner enlarged 2 times](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.5.5/fig_xmas_zoom_input_disc_35.jpg)](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.5.5/fig_xmas_zoom_input_disc_35.jpg)

Input (point lights enlarged for visibility) | plain round disc of matched size | real-lens blur, 35 mm default. A 2× crop of the bottom-left corner of one synthetic scene: point lights far behind a bauble that is in focus. The real lens turns each light into an oval or rounded box with a bright rim, tilted to face away from the frame center.

The sample Portrait photo, left to right: the input, the iPhone's own Portrait-mode image, and the render with the 50 mm and the default 35 mm lens (click for full size; rendered with 0.5.5). The iPhone panel is its Portrait image, upscaled from 600×800.

[![Kitchen photo: input, iPhone Portrait, iSummicron 50 mm f/2 and 35 mm f/2](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.5.5/fig_kitchen_4up.jpg)](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.5.5/fig_kitchen_4up.jpg)

**Who it's for:** lens designers and lens enthusiasts who want to see how a lens design's bokeh would look in a photo. iSummicron starts from the lens prescription itself and renders that design's look onto everyday iPhone Portrait photos, including the look of rare or historic lenses. That is why the PSFs are ray-traced from a prescription with optiland, not measured or learned: any published design can be traced, including lenses nobody owns or that are too rare to measure, and the bokeh character (cat-eye, swirl) follows from the optics.

Three designs ship. The default 35 mm f/2 (US 3,006,249, Example II) gives smaller blur and clips hard in the corners. The 50 mm f/2 double-Gauss (`--lens 50`, the optiland sample) gives larger shapes that flatten and turn along the swirl toward the edges; it is traced beyond its design field, so its edge effects are large by construction. The 35 mm f/2 Petzval (`--lens petzval35`, US 2,500,046, Fig. 2) is the swirly one: toward the frame edge its blur shapes are stretched into ovals along the circle around the center, more strongly than the 35 mm's. Its field is extended past the patent's, and the patent gives no aperture stop position, so the stop placement is an assumption. The 35 mm and 50 mm are [compared against plain discs](docs/how-it-works.md#christmas-lights-demo). To render another design, see [Your own lens](#your-own-lens).

**You need:** Python 3.12 and an iPhone Portrait-mode HEIC (other photos fall back to estimated depth). It is developed and tested on macOS with Apple Silicon; Linux and Windows are untested and render without HDR highlights. The distribution and CLI are `isummicron`; the Python import name is `summicron`.

**Scope:** bokeh only: blur shape, its variation across the frame, and in-focus to out-of-focus transitions. Color science and tone curves are out of scope. This is a solo-dev portfolio project, not a commercial product and not a paper.

> Summicron and Leica are trademarks of Leica Camera AG. iSummicron is not affiliated with, sponsored by, or endorsed by Leica Camera AG. The shipped PSFs are ray-traced design prescriptions, not measurements of any Leica lens.

## Install

macOS does not ship `python3.12`; install it first (for example `brew install python@3.12`).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install "isummicron[heic,hdr-macos] @ https://github.com/chuang44-tiff/iSummicron/releases/download/v0.5.5/isummicron-0.5.5-py3-none-any.whl"
```

Or from the tag: `pip install "isummicron[heic,hdr-macos] @ git+https://github.com/chuang44-tiff/iSummicron@v0.5.5"`. All three lenses' blur-shape tables are inside the wheel. Installing from source, the optional extras and running the tests are in the [usage guide](docs/usage.md#installing-from-source).

## Try it

Download the sample Portrait HEIC from this release and verify it:

```bash
mkdir -p iphoneImage && cd iphoneImage
curl -LO https://github.com/chuang44-tiff/iSummicron/releases/download/v0.5.5/Demo_input.HEIC
curl -LO https://github.com/chuang44-tiff/iSummicron/releases/download/v0.5.5/SHA256SUMS
shasum -a 256 -c --ignore-missing SHA256SUMS && cd ..
```

The sample has its location and time metadata stripped and shows a person; the release notes list what metadata remains. Then render it:

```bash
isummicron render --image iphoneImage/Demo_input.HEIC --focus-xy 0.40 0.39 --depth-source lidar --downres 2048 --hdr-source macos --out-dir runs/render
```

This takes about 75 seconds on an Apple M4 Max Mac (see [Speed](#speed) for the faster engines) and writes a `.jpg` and a `.png` into `runs/render`. The result, with the default 35 mm lens (click for full size; the second row is a 1:1 crop toward the right edge of the frame):

| Before | After |
| --- | --- |
| [![Before: the input](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.5.5/Demo_input_before.jpg)](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.5.5/Demo_input_before.jpg) | [![After: rendered with iSummicron](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.5.5/Demo_input_after.jpg)](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.5.5/Demo_input_after.jpg) |
| [![Before, edge crop](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.5.5/Demo_input_before_edge.jpg)](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.5.5/Demo_input_before_edge.jpg) | [![After, edge crop](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.5.5/Demo_input_after_edge.jpg)](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.5.5/Demo_input_after_edge.jpg) |

On your own Portrait photos on macOS, `isummicron render --image photo.HEIC --focus-xy X Y` picks the same depth and HDR settings automatically and renders at full size; add `--downres 2048` for the fast preview, `--lens 50` for the 50 mm lens and `--lens petzval35` for the Petzval. `--focus-xy X Y` is the in-focus point in normalized image coordinates (X is the column, Y the row, `(0, 0)` is the top-left); without it, the closest subject is in focus.

The [usage guide](docs/usage.md) covers the focus picker, depth, HDR, memory and the common flags; the [CLI reference](docs/cli-reference.md) lists every flag. The same photo next to the iPhone's own Portrait mode is under [On a real photo](docs/how-it-works.md#on-a-real-photo).

## Speed

`--engine {reference,tiled,gpu}` picks how the blur is computed; the lens shapes are the same in all three.

| Engine | What it is |
| --- | --- |
| `reference` (default) | The exact full-frame path. |
| `tiled` | Opt-in CPU engine: overlapping tiles, skips tiles where a depth layer has no pixels, highlight pass only on tiles with bright pixels. |
| `gpu` | Opt-in Apple-GPU engine (MLX): add `gpu` to the install extras (`isummicron[heic,hdr-macos,gpu]`), Apple silicon only. |

Since 0.5.3 the default render also blurs content in front of the focus point with its own lens shapes, and that costs time that grows with the area in front of focus. Measured on the sample photo, 35 mm lens, Apple M4 Max, with the 0.5.3 weights (0.5.4 changes the weights and the shape box, not what the front pass costs; on the same machine at `--downres 2048` the 0.5.4 times were about 41 s for `reference`, about 9 s for `tiled` and about 8 s for `gpu` at `--focus-xy 0.40 0.39`, and about 92 s, 15 s and 15 s at `--focus-xy 0.90 0.60`, indicative):

| Render | `reference` | `tiled` | `gpu` |
| --- | --- | --- | --- |
| `--downres 2048`, `--focus-xy 0.40 0.39` (2.7% in front of focus) | about 33 s | not measured | not measured |
| full size, `--focus-xy 0.90 0.60` (99.3% in front of focus) | about 1200–1290 s | 89–107 s | 95–115 s |

Since 0.5.5 the default render also reduces the halo beside the subject, which adds time. At `--downres 2048` and `--focus-xy 0.40 0.39`, `reference` goes from about 40 to about 77 s. At full size and the same focus point, `tiled` goes from about 43 to 47 s and `gpu` from about 38 to 44 s. At full size `reference` skips this fix, because it does not fit the default 12 GiB memory budget; use `tiled` or `gpu` there.

The full-size row covers both lenses for `tiled` and `gpu`. Peak memory at full size stays under the 12 GiB budget for all three engines. Read the times as rough: the 2048 time is the median of 3 runs, and the full-size ranges cover two runs per lens. `tiled` and `gpu` are not bit-identical to `reference`: they match it in linear light to within 1e-5 (`tiled`) or 1e-4 (`gpu`) relative on real photos, and every 8-bit output value is within 1 level. With `--occlusion-compositing on` the reference engine runs and a note is printed. An engine that cannot run is an error, never a silent fallback. Details are in the [usage guide](docs/usage.md#render-engines) and the [changelog](CHANGELOG.md).

## How it works

There is also an interactive explainer with a draggable animation and lens switches: [open it in your browser](https://chuang44-tiff.github.io/iSummicron/) (its [iPhone Portrait vs a real lens](https://chuang44-tiff.github.io/iSummicron/#phone) section is the same comparison, interactive). The same page is attached to each Release as [isummicron_pipeline.html](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.5.5/isummicron_pipeline.html), one self-contained file to download and open offline.

![Animation: a point light moves away from the 35 mm lens, then toward the frame corner, then around the frame, with the blur shape shown beside the ray drawing](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.5.5/fig_journey_35.gif)

The 35 mm design, traced: a point light moves from 0.7 m (in focus) out to 20 m, then to the frame corner, then once around the frame. Left: the rays through the lens. Right: the blur shape on the sensor.

A lens bends the rays from a point of light so that they meet again at one spot. If they meet in front of the sensor, they have spread out again by the time they arrive, and the dot becomes a disc. The lens's aberrations light that disc unevenly, which gives it a bright rim. Toward the frame edge the cone of light is tilted, and the rims of the glass cut it from two sides; what gets through is an off-center slice, the cat-eye.

<img src="https://github.com/chuang44-tiff/iSummicron/releases/download/v0.5.5/fig_psf_grid_35.png" width="560" alt="Grid of traced 35 mm blur shapes: five positions from the frame center to the corner, by five distances behind the focus, out to 20 m">

The 35 mm shapes the renderer uses. Rows: frame center (top) to corner (bottom). Columns: distance of the light behind the focus, out to 20 m, with focus at 0.7 m. Up is the direction away from the frame center.

The renderer turns each shape to face away from the frame center, so across a whole picture the shapes circle the center. That is swirly bokeh. Things nearer than the focus point get their own shapes, traced in front of the focus, and their blur is laid over the subject behind them. The shapes are made once, offline, with optiland, an open-source Python ray tracer; nothing is traced while you render a photo. Each photo is then blurred in depth layers, using its own depth map. On macOS the photo's HDR gain map is used, so a blurred lamp keeps its real brightness.

The trace, the render pipeline, the formulas and every figure are in [docs/how-it-works.md](docs/how-it-works.md).

## Your own lens

The renderer accepts any PSF table in the layout of the three shipped ones, each `(R=12 radial bins, D=11 distances, 183, 183)` float32 in an `.npz`, plus, since 0.5.3, an optional block of front-of-focus shapes: pass it with `--tensor my_tensor.npz`. A table without the front block renders as before 0.5.3, with front and back folded together. In a source checkout, `scripts/build_psf/` traces a new table from a lens prescription (a JSON file) with optiland. The file layout is under [Bring your own PSF tensor](docs/usage.md#bring-your-own-psf-tensor), and the build commands are under [Rebuilding the tables](docs/how-it-works.md#rebuilding-the-tables).

## What's new in 0.5.5

A smaller halo beside your subject, on by default. Where part of the subject sits just behind the focus point and the background is much farther away, the background's blur used to pick up the subject's edge and leave a halo beside it. That halo is now reduced, not fully removed. The three lenses and their tables are unchanged.

`--engine tiled` and `--engine gpu` apply the fix with all three lenses, up to full-size 24-megapixel photos. The default `reference` engine applies it when the render fits the memory budget: it does at `--downres 2048`, but a full-size 24-megapixel render runs without it and prints a note, so use `--engine tiled` for full-size renders. Renders take longer, most of all with `reference` (see [Speed](#speed)). From Python, `RenderOptions(back_halo="off")` gives the 0.5.4.1 look. Details and known limits are in [CHANGELOG.md](CHANGELOG.md) and [Subject edges and occlusion](docs/how-it-works.md#subject-edges-and-occlusion).

## What's new in 0.5.4.1

A third lens, `--lens petzval35`: a 35 mm f/2 Petzval, ray-traced from the expired US patent 2,500,046, using optiland (the Fig. 2 example). It is the swirly one. Toward the frame edge its blur shapes are stretched into ovals along the circle around the center, more strongly than with the 35 mm. The swirl shows only subtly on the sample kitchen photo and most clearly in out-of-focus point lights near the edges. The patent gives no aperture stop position (the stop placement is an assumption), and the field is extended beyond the patent's. The new table is 4.2 MB, the same schema 2.0 layout as the other two, and the two existing tables are unchanged, so renders with `--lens 35` and `--lens 50` are the same as in 0.5.4. Bokeh Lab lists the Petzval as a third lens card.

Adding a lens is now a short, checked list: the table file, one entry in each of three registry tables, and the lens JSON. The `--lens` choices, the wheel contents and the release checks follow from the registry. Test changes make the public CI run in parallel (`pytest-xdist`, in the `dev` extra).

## What's new in 0.5.4

The blur now grows steadily behind the focus plane. Before 0.5.4, a pixel just behind the subject stayed crisp with a halo and then switched to blur within a short distance. Both lenses' behind-focus shapes are re-traced with optiland at 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2 and 1.379 diopters behind the focus, the layers blend with weights that are straight lines in diopters, and scaled shapes get an odd side. Every render changes. The sharp zone around the focus is now narrow, and detail just in front of the focus is a little lower than in 0.5.3. The lens table files are a little smaller (4.2 MB for the 35 mm, 5.4 MB for the 50 mm), and the new switches `back_blend` and `box_parity` are Python only. A short report with before and after crops, [Back of the focus: 0.5.4](docs/reports/0.5.4.md), shows the change and what the optiland trace made possible. See "Migrating to 0.5.4" in [CHANGELOG.md](CHANGELOG.md) and [Behind the focus](docs/how-it-works.md#behind-the-focus).

`--tensor my_tensor.npz` (or `RenderOptions(tensor_path=...)` from Python) now takes any PSF table that passes the loader's checks, such as one traced with `scripts/build_psf/` from your own lens prescription. A table without the focal length, pixel pitch or `corpus_ref_long_edge` keys, or with a pitch that does not match the focal length, stops with one `render:` line instead of drawing bokeh at the wrong size. See [Your own lens](#your-own-lens).

This release also bundles a desktop app, Bokeh Lab. Install it with `pip install 'isummicron[gui]'` and start it with `isummicron gui`. It needs macOS on Apple silicon; elsewhere, or without pywebview, the command prints one `gui:` line and exits 2. It renders with the fast `tiled` engine, with front-of-focus blur always on, and refuses photos without LiDAR depth.

## What's new in 0.5.3

Front-of-focus blur, on by default. Both lenses now carry shapes traced for objects nearer than the focus point (12 distances, 0.1 to 2.0 diopters in front), and a blurred foreground is laid over the subject behind it. Renders with content in front of focus change; `--bright-stamp peak` is refused on such scenes. The lens table files grew from 1.2 MB to 4.7 MB (35 mm) and from 3.3 MB to 7.0 MB (50 mm). From Python, `RenderOptions(front_focus=False)` gives the 0.5.2 look. See "Migrating to 0.5.3" in [CHANGELOG.md](CHANGELOG.md) and [Objects in front of the focus](docs/how-it-works.md#objects-in-front-of-the-focus).

## Migrating from 0.4.x

0.5.0 replaces the bundled PSF table, so every render differs from 0.4.x. `--kernel-family`, `--lens-aperture-mm` and `--psf-norm` are removed, and any of them now stops with a one-line error; drop them and choose the lens with `--lens 35` (the default) or `--lens 50` (`--lens petzval35` since 0.5.4.1). The full table is under "Migrating to 0.5.0" in [CHANGELOG.md](CHANGELOG.md).

## Limits

- **Turning in 8 steps.** Shapes face away from the center to within ±22.5°, in 45° steps around the frame.
- **Blur crosses the subject's outline.** By default, background blur is not stopped there. Since 0.5.5 the halo this could leave beside the subject is reduced, but some of it can remain; see [Subject edges and occlusion](docs/how-it-works.md#subject-edges-and-occlusion).
- **HDR needs macOS.** Elsewhere renders are SDR and the brightest lights come out dimmer. Linux and Windows are untested.
- **No edge darkening.** The clipping at the frame edge changes the shape, but the renderer does not darken the corners to match.
- **One foreground group.** Everything in front of the focus point is added together as one layer, so a nearer foreground does not hide a farther one.
- **One color of light.** The trace uses green light (550 nm) only, so there is no color fringing in the bokeh.
- **Assumed rims.** The glass rim sizes follow a stated rule, not a measured lens. All three designs are public prescriptions, not measurements of any production lens.
- **Depth is the weak link.** The phone's depth sensor can read a window pane instead of what is behind it, and the blur can only be as right as the depth.
- **Photos without a depth map are unvalidated.** They render with estimated depth; results on such photos have not been checked with the current lens tables.

Each limit is explained in [How it works](docs/how-it-works.md#limits).

## Documentation

[How it works](docs/how-it-works.md) · [Usage guide](docs/usage.md) · [CLI reference](docs/cli-reference.md) · [Python API](docs/python-api.md) · [Troubleshooting](docs/troubleshooting.md) · [FAQ](docs/faq.md) · [0.5.4 report](docs/reports/0.5.4.md) · [CHANGELOG.md](CHANGELOG.md) · [Releases page](https://github.com/chuang44-tiff/iSummicron/releases)

## Prior art

**Learning Lens Blur Fields** (Lin et al., TPAMI 2025: [arXiv 2310.11535](https://arxiv.org/abs/2310.11535), [project page](https://blur-fields.github.io/), [code](https://github.com/estherlin/learning-lens-blur-fields)) published measured, spatially varying lens blur fields for several smartphones and Canon EF primes. It is the direct prior art for position- and depth-dependent PSF rendering. That work measures and learns the blur of specific physical devices, so it reproduces the cameras and lenses you have.

iSummicron starts from the other end: it simulates a lens design from its prescription, with PSFs ray-traced from public prescriptions, not measured. So it is aimed at lens designers and lens enthusiasts, and at the look of lenses you may not have. It also differs in shipping a discrete, inspectable `.npz` kernel bank and in rendering iPhone Portrait captures end to end (LiDAR depth, tap-to-focus, HDR highlights, depth-layered compositing).

## Credits and license

- **35 mm f/2 lens:** ray-traced from the expired US patent 3,006,249, Example II, using optiland.
- **50 mm f/2 lens:** the double-Gauss sample prescription that ships with optiland (MIT license).
- **35 mm f/2 Petzval lens:** ray-traced from the expired US patent 2,500,046, using optiland.
- **Ray tracing:** optiland (PyPI package `optiland`, MIT license), used offline to build the lens tables.
- **Images:** the Christmas-lights scene and the diagrams are synthetic. The kitchen crops come from the sample photo, with metadata removed.

The code and all three shipped tensors are Apache-2.0. The 50 mm tensor is traced from optiland's sample prescription, which stays under the MIT license. See `LICENSE` and `NOTICE`. Depth Anything V2 Small weights (Apache-2.0) are downloaded at runtime and are not redistributed.
