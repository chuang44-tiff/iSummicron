# iSummicron

[![CI](https://github.com/chuang44-tiff/iSummicron/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/chuang44-tiff/iSummicron/actions/workflows/ci.yml)

**Real-lens bokeh for iPhone Portrait photos: blur shapes ray-traced from public lens designs, changing with position in the frame and with depth.**

A phone's portrait mode computes its blur. A real lens doesn't: its blur spots have bright rims, and toward the frame edge they turn into eggs and cat's eyes that circle the center. iSummicron ray-traces four lens designs to get those shapes (their point spread functions, or PSFs), then paints them into your photo using its depth map.

[![Synthetic Christmas lights: the sharp input, a plain round disc and the real-lens 35 mm f/2 blur, bottom-left corner enlarged 2 times](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.0/fig_xmas_zoom_input_disc_35.jpg)](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.0/fig_xmas_zoom_input_disc_35.jpg)

Input (point lights enlarged for visibility) | plain round disc of matched size | real-lens blur, 35 mm default. A 2× crop of the bottom-left corner of one synthetic scene: point lights far behind a bauble that is in focus. The real lens turns each light into an oval or rounded box with a bright rim, tilted to face away from the frame center.

The sample Portrait photo: a person holding a "HIRE ME" sign next to a lit Christmas tree. Left to right: the input, the iPhone's own Portrait-mode image, and the render with the 50 mm and the default 35 mm lens (click for full size).

[![Person with a HIRE ME sign beside a lit Christmas tree: input, iPhone Portrait, iSummicron 50 mm f/2 and 35 mm f/2](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.0/fig_tree_4up.jpg)](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.0/fig_tree_4up.jpg)

The tree lights show the difference between lenses best. The same small piece of the tree, toward the lower right of the photo, with the 35 mm, the 50 mm and the 35 mm Petzval:

[![Tree lights near a red bauble, enlarged: 35 mm f/2, 50 mm f/2 and 35 mm f/2 Petzval](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.0/fig_tree_lenses_35_50_petzval35.jpg)](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.0/fig_tree_lenses_35_50_petzval35.jpg)

The 35 mm turns each light into a small, slightly pointed shape. The 50 mm makes larger, softer discs. The Petzval stretches the lights into tilted ovals that follow a circle around the frame center.

**Who it's for:** lens designers and lens enthusiasts who want to see how a lens design's bokeh would look in a photo. iSummicron starts from the lens prescription itself and renders that design's look onto everyday iPhone Portrait photos, including the look of rare or historic lenses. That is why the PSFs are ray-traced from a prescription with optiland, not measured or learned: any published design can be traced, including lenses nobody owns or that are too rare to measure, and the bokeh character (cat-eye, swirl) follows from the optics.

Four designs ship, one of them experimental. The default 35 mm f/2 (US 3,006,249, Example II) gives smaller blur and clips hard in the corners. The 50 mm f/2 double-Gauss (`--lens 50`, the optiland sample) gives larger shapes that flatten and turn along the swirl toward the edges; it is traced beyond its design field, so its edge effects are large by construction. The 35 mm f/2 Petzval (`--lens petzval35`, US 2,500,046, Fig. 2) is the swirly one: toward the frame edge its blur shapes are stretched into ovals along the circle around the center, more strongly than the 35 mm's. Its field is extended past the patent's, and the patent gives no aperture stop position, so the stop placement is an assumption. The **experimental** 85 mm f/2 Petzval (`--lens petzval85`, the same patent design scaled to 85 mm) gives by far the largest blur: far behind the focus its discs are a little under three times as wide as the 35 mm's, and they stay close to round across the frame. It renders up to 2713 px on the long edge, so add `--downres 2048`. The 35 mm and 50 mm are [compared against plain discs](docs/how-it-works.md#christmas-lights-demo). To render another design, see [Your own lens](#your-own-lens).

**You need:** Python 3.12 and an iPhone Portrait-mode HEIC (other photos fall back to estimated depth). It is developed and tested on macOS with Apple Silicon; Linux and Windows are untested and render without HDR highlights. The distribution and CLI are `isummicron`; the Python import name is `summicron`.

**Scope:** bokeh only: blur shape, its variation across the frame, and in-focus to out-of-focus transitions. Color science and tone curves are out of scope. This is a solo-dev portfolio project, not a commercial product and not a paper.

> Summicron and Leica are trademarks of Leica Camera AG. iSummicron is not affiliated with, sponsored by, or endorsed by Leica Camera AG. The shipped PSFs are ray-traced design prescriptions, not measurements of any Leica lens.

## Install

macOS does not ship `python3.12`; install it first (for example `brew install python@3.12`).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install "isummicron[heic,hdr-macos] @ https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.0/isummicron-0.6.0-py3-none-any.whl"
```

Or from the tag: `pip install "isummicron[heic,hdr-macos] @ git+https://github.com/chuang44-tiff/iSummicron@v0.6.0"`. All four lenses' blur-shape tables are inside the wheel. Installing from source, the optional extras and running the tests are in the [usage guide](docs/usage.md#installing-from-source).

## Try it

Download the sample Portrait HEIC from this release and verify it:

```bash
mkdir -p iphoneImage && cd iphoneImage
curl -LO https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.0/Demo_tree_input.HEIC
curl -LO https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.0/SHA256SUMS
shasum -a 256 -c --ignore-missing SHA256SUMS && cd ..
```

The sample has its location and time metadata stripped and shows a person; the release notes list what metadata remains. Then render it:

```bash
isummicron render --image iphoneImage/Demo_tree_input.HEIC --focus-xy 0.41 0.46 --depth-source lidar --downres 2048 --hdr-source macos --engine tiled --out-dir runs/render
```

This takes about 8 seconds on an Apple M4 Max Mac (see [Speed](#speed) for the other engines) and writes a `.jpg` and a `.png` into `runs/render`. The result, with the default 35 mm lens (click for full size; the second row is a 1:1 crop where the arm holding the sign meets the lit tree):

| Before | After |
| --- | --- |
| [![Before: the input](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.0/Demo_tree_input_before.jpg)](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.0/Demo_tree_input_before.jpg) | [![After: rendered with iSummicron](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.0/Demo_tree_input_after.jpg)](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.0/Demo_tree_input_after.jpg) |
| [![Before, edge crop](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.0/Demo_tree_input_before_edge.jpg)](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.0/Demo_tree_input_before_edge.jpg) | [![After, edge crop](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.0/Demo_tree_input_after_edge.jpg)](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.0/Demo_tree_input_after_edge.jpg) |

On your own Portrait photos on macOS, `isummicron render --image photo.HEIC --focus-xy X Y` picks the same depth and HDR settings automatically and renders at full size; add `--downres 2048` for the fast preview, `--lens 50` for the 50 mm lens and `--lens petzval35` for the 35 mm Petzval. The experimental 85 mm needs a smaller size: `--lens petzval85 --downres 2048`. `--focus-xy X Y` is the in-focus point in normalized image coordinates (X is the column, Y the row, `(0, 0)` is the top-left); without it, the closest subject is in focus.

The [usage guide](docs/usage.md) covers the focus picker, depth, HDR, memory and the common flags; the [CLI reference](docs/cli-reference.md) lists every flag. The same photo next to the iPhone's own Portrait mode is under [On a real photo](docs/how-it-works.md#on-a-real-photo).

## Speed

`--engine {reference,tiled,gpu}` picks how the blur is computed; the lens shapes are the same in all three.

| Engine | What it is |
| --- | --- |
| `reference` (default) | The exact full-frame path. |
| `tiled` | Opt-in CPU engine: overlapping tiles, skips tiles where a depth layer has no pixels, highlight pass only on tiles with bright pixels. |
| `gpu` | Opt-in Apple-GPU engine (MLX): add `gpu` to the install extras (`isummicron[heic,hdr-macos,gpu]`), Apple silicon only. |

Measured on the sample photo, 35 mm lens, Apple M4 Max: at 2048 px `gpu` took 6.0 s and `tiled` 7.5 s; at full size (24 megapixels) `gpu` took 22.9 s and `tiled` 34.9 s. That is one run each. `reference` is much slower: 99 s at 2048 px on another photo, the kitchen photo of the earlier releases.

For full-size photos, use `tiled` or `gpu`. With the 35 mm, 50 mm and 35 mm Petzval lenses, the default 12.5 GiB memory budget allows a full 24-megapixel photo on every engine, but `reference` is much slower at that size and is meant for smaller ones. The experimental 85 mm stops at 2713 px on the long edge with every engine.

`tiled` and `gpu` are not bit-identical to `reference`: they match it in linear light to within 1e-5 (`tiled`) or 1e-4 (`gpu`) relative on real photos, and every 8-bit output value is within 1 level. With `--occlusion-compositing on` the reference engine runs and a note is printed. An engine that cannot run is an error, never a silent fallback. Details are in the [usage guide](docs/usage.md#render-engines) and the [changelog](CHANGELOG.md).

## How it works

There is also an interactive explainer with a draggable animation and lens switches: [open it in your browser](https://chuang44-tiff.github.io/iSummicron/) (its [iPhone Portrait vs a real lens](https://chuang44-tiff.github.io/iSummicron/#phone) section makes the same kind of comparison on an earlier sample photo, a kitchen). The same page is attached to each Release as [isummicron_pipeline.html](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.0/isummicron_pipeline.html), one self-contained file to download and open offline.

![Animation: a point light moves away from the 35 mm lens, then toward the frame corner, then around the frame, with the blur shape shown beside the ray drawing](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.0/fig_journey_35.gif)

The 35 mm design, traced: a point light moves from 0.7 m (in focus) out to 20 m, then to the frame corner, then once around the frame. Left: the rays through the lens. Right: the blur shape on the sensor.

A lens bends the rays from a point of light so that they meet again at one spot. If they meet in front of the sensor, they have spread out again by the time they arrive, and the dot becomes a disc. The lens's aberrations light that disc unevenly, which gives it a bright rim. Toward the frame edge the cone of light is tilted, and the rims of the glass cut it from two sides; what gets through is an off-center slice, the cat-eye.

<img src="https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.0/fig_psf_grid_35.png" width="560" alt="Grid of traced 35 mm blur shapes: five positions from the frame center to the corner, by five distances behind the focus, out to 20 m">

The 35 mm shapes the renderer uses. Rows: frame center (top) to corner (bottom). Columns: distance of the light behind the focus, out to 20 m, with focus at 0.7 m. Up is the direction away from the frame center.

The renderer turns each shape to face away from the frame center, so across a whole picture the shapes circle the center. That is swirly bokeh. Things nearer than the focus point get their own shapes, traced in front of the focus. The shapes are made once, offline, with optiland, an open-source Python ray tracer; nothing is traced while you render a photo. Each photo is then cut into layers by its own depth map; each layer is blurred on its own, and they are stacked again with the nearest on top. On macOS the photo's HDR gain map is used, so a blurred lamp keeps its real brightness.

The trace, the render pipeline, the formulas and every figure are in [docs/how-it-works.md](docs/how-it-works.md).

## Your own lens

The renderer accepts any PSF table in the layout of the shipped ones, each `(R=12 radial bins, D=11 distances, 183, 183)` float32 in an `.npz`, plus, since 0.5.3, an optional block of front-of-focus shapes: pass it with `--tensor my_tensor.npz`. A table without the front block renders as before 0.5.3, with front and back folded together. In a source checkout, `scripts/build_psf/` traces a new table from a lens prescription (a JSON file) with optiland. The file layout is under [Bring your own PSF tensor](docs/usage.md#bring-your-own-psf-tensor), and the build commands are under [Rebuilding the tables](docs/how-it-works.md#rebuilding-the-tables).

## What's new in 0.6.0

**Cleaner subject edges with every lens.** The photo is now cut into layers by depth. Each layer is blurred on its own with the lens shapes, and the layers are stacked with the nearest on top. The background's blur no longer picks up the subject at the cut, and the subject keeps a soft edge from the lens itself. This replaces the halo fix of 0.5.5. It is on by default, with all lenses and all three engines, at every size they can render. Where the depth map shows no clear step, the edges render as in 0.5.5. Layered blur is an established method by others; the references and the limits are under [Subject edges and occlusion](docs/how-it-works.md#subject-edges-and-occlusion).

**Blur shapes turn smoothly around the frame.** They used to turn in 8 fixed steps, which could leave faint straight lines out from the image center. There are now 64 directions, and each pixel blends the two nearest.

**An experimental 85 mm.** `--lens petzval85` is an 85 mm f/2 Petzval, ray-traced from the expired US patent 2,500,046, using optiland. It gives by far the largest blur of the four lenses. It renders up to 2713 px on the long edge from the command line and Python, and up to 2048 px in Bokeh Lab.

**Bokeh Lab** uses the layers too, lists the 85 mm as experimental, and its progress bar no longer starts again for each layer.

**A new sample photo:** a person with a "HIRE ME" sign next to a lit Christmas tree, full of small lights for the lenses to shape.

From Python, `RenderOptions(edge_layers="off", wedge_blend="legacy")` gives the 0.5.5 render. Details are in [CHANGELOG.md](CHANGELOG.md).

## What's new in 0.5.5

A first fix for the halo beside the subject, inside a single picture. 0.6.0 replaces it with depth layers; it still runs where no clear depth step is found.

## What's new in 0.5.4.1

A third lens, `--lens petzval35`: a 35 mm f/2 Petzval, ray-traced from the expired US patent 2,500,046, using optiland (the Fig. 2 example). It is the swirly one. Toward the frame edge its blur shapes are stretched into ovals along the circle around the center, more strongly than with the 35 mm. The swirl shows only subtly on the kitchen photo that was the sample then and most clearly in out-of-focus point lights near the edges. The patent gives no aperture stop position (the stop placement is an assumption), and the field is extended beyond the patent's. The new table is 4.2 MB, the same schema 2.0 layout as the other two, and the two existing tables are unchanged, so renders with `--lens 35` and `--lens 50` are the same as in 0.5.4. Bokeh Lab lists the Petzval as a third lens card.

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

- **Edges depend on depth.** The layers are cut where the depth map jumps. Loose hair it misses is blurred away with the background, very thin straps can break up, and without a clear step there are no layers. What is behind the subject is guessed. See [Subject edges and occlusion](docs/how-it-works.md#subject-edges-and-occlusion).
- **The 85 mm is experimental.** It renders up to 2713 px on the long edge (2048 px in Bokeh Lab); larger renders are refused. Its stop position is an assumption, as for the 35 mm Petzval.
- **HDR needs macOS.** Elsewhere renders are SDR and the brightest lights come out dimmer. Linux and Windows are untested.
- **No edge darkening.** The clipping at the frame edge changes the shape, but the renderer does not darken the corners to match.
- **Only a few depth cuts.** The photo is cut at most five times. Foreground objects that end up in the same layer do not hide each other, and lights right beside a near object come out too dim or leave tiny sharp dots at the edge.
- **One color of light.** The trace uses green light (550 nm) only, so there is no color fringing in the bokeh.
- **Assumed rims.** The glass rim sizes follow a stated rule, not a measured lens. All four designs are public prescriptions, not measurements of any production lens.
- **Depth is the weak link.** The phone's depth sensor can read a window pane instead of what is behind it, and the blur can only be as right as the depth.
- **Photos without a depth map are unvalidated.** They render with estimated depth; results on such photos have not been checked with the current lens tables.

Each limit is explained in [How it works](docs/how-it-works.md#limits).

## Documentation

[How it works](docs/how-it-works.md) · [Usage guide](docs/usage.md) · [CLI reference](docs/cli-reference.md) · [Python API](docs/python-api.md) · [Troubleshooting](docs/troubleshooting.md) · [FAQ](docs/faq.md) · [0.5.4 report](docs/reports/0.5.4.md) · [CHANGELOG.md](CHANGELOG.md) · [Releases page](https://github.com/chuang44-tiff/iSummicron/releases)

## Prior art

**Learning Lens Blur Fields** (Lin et al., TPAMI 2025: [arXiv 2310.11535](https://arxiv.org/abs/2310.11535), [project page](https://blur-fields.github.io/), [code](https://github.com/estherlin/learning-lens-blur-fields)) published measured, spatially varying lens blur fields for several smartphones and Canon EF primes. It is the direct prior art for position- and depth-dependent PSF rendering. That work measures and learns the blur of specific physical devices, so it reproduces the cameras and lenses you have.

iSummicron starts from the other end: it simulates a lens design from its prescription, with PSFs ray-traced from public prescriptions, not measured. So it is aimed at lens designers and lens enthusiasts, and at the look of lenses you may not have. It also differs in shipping a discrete, inspectable `.npz` kernel bank and in rendering iPhone Portrait captures end to end (LiDAR depth, tap-to-focus, HDR highlights, depth-layered compositing).

Blurring depth layers separately and stacking them is also earlier work: it goes back to Scofield (1992) and the matte algebra of Porter and Duff (1984). The full list is under [Subject edges and occlusion](docs/how-it-works.md#subject-edges-and-occlusion).

## Credits and license

- **35 mm f/2 lens:** ray-traced from the expired US patent 3,006,249, Example II, using optiland.
- **50 mm f/2 lens:** the double-Gauss sample prescription that ships with optiland (MIT license).
- **35 mm f/2 and experimental 85 mm f/2 Petzval lenses:** ray-traced from the expired US patent 2,500,046, using optiland.
- **Ray tracing:** optiland (PyPI package `optiland`, MIT license), used offline to build the lens tables.
- **Images:** the Christmas-lights scene and the diagrams are synthetic. The photo figures come from the sample photo, with metadata removed.

The code and all four shipped tensors are Apache-2.0. The 50 mm tensor is traced from optiland's sample prescription, which stays under the MIT license. See `LICENSE` and `NOTICE`. Depth Anything V2 Small weights (Apache-2.0) are downloaded at runtime and are not redistributed.
