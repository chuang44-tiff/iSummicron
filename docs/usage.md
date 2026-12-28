# Usage guide

Back to the [README](../README.md). Every flag is listed in the [CLI reference](cli-reference.md).

## What you need

- **An iPhone Portrait HEIC with embedded depth.** This is the canonical input: the depth map comes from the HEIC's LiDAR-based depth image.
- **Any other image** (JPEG, PNG, or a HEIC without depth) uses monocular depth, which estimates relative depth with Depth Anything V2 Small. `--depth-source auto` (the default) falls back to it with a note when the file has no depth image. It needs the `depth` extra and downloads the model weights on first use.
- **HEIC support** needs the `heic` extra (pillow-heif). **HDR highlight headroom** needs macOS 15 or later and the `hdr-macos` extra.
- **At most 24 megapixels** (5712 × 4284), the full size of an iPhone Portrait photo. Larger photos, such as 48 MP, are not supported at their own size: use `--downres 5712` or smaller. The experimental 85 mm lens stops at 2713 px on the long edge.

## Opening the Mac app the first time

Bokeh Lab needs a Mac with an Apple chip (M1 or newer) and macOS 14 or newer. It is not signed with an Apple developer certificate, so the first start takes a few extra clicks:

1. Open the download and drag "Bokeh Lab" onto the "Applications" folder.
2. Open Applications, double-click "Bokeh Lab", then click "Done" on the message.
3. Open the Apple menu > System Settings > Privacy & Security. Scroll down and click "Open Anyway" next to "Bokeh Lab".
4. Confirm with your password, then click "Open Anyway" again. From now on a double-click is enough.

## Export size and memory

The largest export in the Mac app depends on the Mac's memory: 2048 px with 8 GB, 4096 px with 16 GB, full size with 24 GB or more, and always 2048 px for the 85 mm. These are estimates; the app has not been tested on real 8, 16 or 24 GB Macs. The app renders on the graphics chip, and on the CPU if the chip can't be used.

The app contains Apple's MLX (MIT) and the LGPL libraries libheif, libde265 and libquadmath; their sources are in [BokehLab-0.6.2-sources.zip](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.2/BokehLab-0.6.2-sources.zip).

## Install

For the command line and Python you need Python 3.12 (on a Mac, for example `brew install python@3.12`). iSummicron is developed and tested on macOS with Apple Silicon; Linux and Windows are untested and render without HDR highlights.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install "isummicron[heic,hdr-macos] @ https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.2/isummicron-0.6.2-py3-none-any.whl"
```

Or from the tag: `pip install "isummicron[heic,hdr-macos] @ git+https://github.com/chuang44-tiff/iSummicron@v0.6.2"`. To work from a source checkout, see [Installing from source](#installing-from-source).

## Try it

Download the sample photo from this release and verify it. It shows a person; its location and time metadata are removed.

```bash
mkdir -p iphoneImage && cd iphoneImage
curl -LO https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.2/Demo_tree_input.HEIC
curl -LO https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.2/SHA256SUMS
shasum -a 256 -c --ignore-missing SHA256SUMS && cd ..
```

Then render it. This took about 8 seconds with version 0.6.0 on an Apple M4 Max Mac, and writes a `.jpg` and a `.png` into `runs/render`:

```bash
isummicron render --image iphoneImage/Demo_tree_input.HEIC --focus-xy 0.41 0.46 --depth-source lidar --downres 2048 --hdr-source macos --engine tiled --out-dir runs/render
```

On your own Portrait photos on macOS, `isummicron render --image photo.HEIC --focus-xy X Y` picks the depth and HDR settings by itself. Three things to know:

- **Focus:** `--focus-xy X Y` is the point to keep sharp, from `0 0` (top left) to `1 1` (bottom right). Without it, the closest subject is in focus.
- **Speed:** add `--downres 2048` for a quick preview. For full size add `--engine tiled`, or `--engine gpu` on Apple silicon; the default engine is exact but much slower. See [Render engines](#render-engines).
- **Photo size:** up to 24 megapixels (5712 × 4284), the full size of an iPhone Portrait photo. Larger photos, such as 48 MP, need `--downres 5712` or smaller.

## Installing from source

[Install](#install) uses the release wheel. To work from a source checkout instead:

With conda:

```bash
git clone https://github.com/chuang44-tiff/iSummicron.git && cd iSummicron
git checkout v0.6.2
conda env create -f environment.yml && conda activate isummicron
pip install -e '.[heic,depth,hdr-macos,eval-quality,dev]'
```

With a plain virtual environment (Python 3.12):

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e '.[heic,hdr-macos]'
```

To run the tests from a source checkout:

```bash
python -m pytest tests/ -m "not slow" -p no:xdist -q    # FAST suite
ruff check summicron/
```

Tests that need sample images or developer-only assets skip themselves when those are absent. The suite imports `summicron` from the checkout, so install with `pip install -e`.

Core dependencies are numpy, scipy and pillow. Optional extras:

- `heic`: pillow-heif, for HEIC input.
- `depth`: torch and transformers, for the monocular Depth Anything V2 Small fallback.
- `hdr-macos`: pyobjc Quartz (which re-exports Core Image), darwin only.
- `eval-quality`: scikit-image.
- `gpu`: mlx, for `--engine gpu`. Apple silicon only; on other machines the extra installs nothing.
- `gui`: pywebview 6.2.1, for the Bokeh Lab desktop app (macOS). Add `gpu` as well and it renders on the GPU; otherwise it uses the CPU.
- `dev`: pytest, pytest-xdist, ruff and pyyaml.

A missing extra fails with an actionable `ImportError`.

In the conda environment, import numpy before torch in your own scripts: the conda-forge numpy/scipy and the pip torch wheel each bundle an OpenMP runtime, and importing torch first aborts with `OMP: Error #15` (see [Troubleshooting](troubleshooting.md#omp-error-15)).

Tested with: macOS 26/27 arm64, Python 3.12, torch 2.12, transformers 5.9, numpy 2.4, pyobjc 12.2.

Add `depth` to the extras of the release install for the monocular fallback. All versions are listed at https://github.com/chuang44-tiff/iSummicron/releases.

## The quick-start flags

The sample command in [Try it](#try-it) spells out three settings. On a Portrait HEIC on macOS, the defaults pick the same depth and HDR settings. The size is the exception: without `--downres` a render is full size.

- `--depth-source lidar` reads LiDAR depth from the HEIC's auxiliary image (strict: it errors without one). The default is `auto`: LiDAR when the HEIC carries a depth image, otherwise monocular depth with a note. The default look also refines the depth with a guided filter and maps it through a reciprocal (diopter) curve.
- `--downres 2048` renders a 2048 px preview (long edge). There is no default; without it the render is at the photo's own size.
- `--hdr-source macos` loads the HDR gain map, so specular highlights keep their headroom through the render (strict: it needs macOS and the `hdr-macos` extra). The default is `auto` (the gain map when the macOS loader and the data are present, otherwise SDR with a note). With `--tonemap auto` the final tone follows the input photo's own SDR tone through a measured luma lookup table (`input-lut`); pass `--tonemap ci` for the Apple Core Image tonemap instead.
- Kernels are always L1-normalized. The old `--psf-norm` flag was removed in 0.5.0.

## Common flags

| Flag | Meaning |
| --- | --- |
| `--focus-xy X Y` | In-focus point, normalized. |
| `--lens {35,50,petzval85}` | Bundled lens: `35` (default; 35 mm f/2, US 3,006,249, Example II), `50` (50 mm f/2 double-Gauss, optiland sample) or `petzval85` (experimental; 85 mm f/2 Petzval, US 2,500,046, up to 2713 px). Not combinable with `--tensor`. |
| `--downres N` | Long edge in pixels. 2048 is the fast preview, 5712 the largest supported size. |
| `--depth-source` | `auto` (default: LiDAR when the HEIC has a depth image, else monocular), `lidar` (strict), or `monocular` (Depth Anything V2 Small). |
| `--depth-gain` | `auto` (default: 1.0, physical) or a number in (0, 10]. Scales the diopter mapping; larger means more blur and a narrower sharp zone. |
| `--depth-scale` | Multiplier on the depth map in meters (only the linear depth mapping uses it; the default diopter mapping ignores it). |
| `--hdr-source` | `auto` (default) or `macos`: keep highlight headroom (macOS only); `none` is the 8-bit load. |
| `--bright-stamp`, `--bright-stamp-gain` | How highlights are painted. The default paints the lens shape at 2.0× the light's own energy; the gain takes a number in (0, 16]. `--bright-stamp peak` is refused on scenes with content in front of the focus point. |
| `--out-dir`, `--output` | Output directory, or one exact output file. |
| `--engine` | `reference` (default, exact), `tiled` (opt-in CPU, several times faster) or `gpu` (opt-in Apple GPU, needs the `gpu` extra). See [Render engines](#render-engines). |
| `--occlusion-compositing` | `on` is the older way to stack the picture front to back (off by default; see [Occlusion compositing](#occlusion-compositing)). |
| `--tensor` | Use your own PSF tensor; the format is under [Bring your own PSF tensor](#bring-your-own-psf-tensor). Not combinable with `--lens`. |

Every flag, with defaults and ranges, is in the [CLI reference](cli-reference.md). `isummicron render --help` prints the same list; `python -m summicron.render.convolve` accepts the identical set.

## Choosing the focus point

`--focus-xy X Y` takes normalized coordinates: X is the column, Y the row, `(0, 0)` is the top-left and `(1, 1)` the bottom-right. Aim at the subject's eye or face. The renderer shifts the depth map so that point lands on the tensor's in-focus slice (0.7 m for the shipped tensors).

To find the numbers, either read a pixel position in any viewer and divide by the width and height, or use the picker:

```bash
pip install matplotlib
python -m summicron.tools.anchor_picker --image iphoneImage/Demo_tree_input.HEIC
```

Click the subject. The picker prints a report and a developer-style command; copy only its `--focus-xy` values. It opens a Tk window, so it needs a Python with Tk.

Without `--focus-xy`, the closest subject (the 2nd percentile of the depth map) is in focus.

## Choosing the lens

`--lens 35` (the default) is a 35 mm f/2, ray-traced from the expired US patent 3,006,249, Example II, using optiland. `--lens 50` is a 50 mm f/2 double-Gauss from the optiland sample prescriptions. The 35 mm gives smaller blur and clips hard in the corners; the 50 mm gives larger blur and stronger swirl toward the edges. The lens changes the blur shapes only; it does not crop or reframe the photo.

`--lens petzval85` is **experimental**: an 85 mm f/2 Petzval, ray-traced from the expired US patent 2,500,046, using optiland, for very strong blur. Far behind the focus, its discs in the center of the frame are a little under three times as wide as the 35 mm's. Far lights near the frame edge become large ovals stretched around the center; it is easiest to see with small lights near the edge. Its field is extended past the patent's to cover full frame, and the patent gives no aperture stop position, so the stop placement is an assumption. It renders up to 2713 px on the long edge from the command line and Python (add `--downres 2048`), and up to 2048 px in Bokeh Lab. A larger render stops with an error.

`--lens petzval35`, the 35 mm Petzval of 0.5.4.1 to 0.6.0, was removed in 0.6.1. Its table from an older release still works with `--tensor`.

`--lens` cannot be combined with `--tensor`. [How it works](how-it-works.md) shows the shapes.

## Depth

- `--depth-source auto` (default) uses the depth image embedded in a Portrait HEIC when there is one, and otherwise falls back to monocular depth with a note.
- `--depth-source lidar` is strict: it decodes the embedded depth image, and a HEIC without it fails with the error `--depth-source=lidar but image has no embedded depth aux.`.
- `--depth-source monocular` runs Depth Anything V2 Small and produces relative depth.
- A file without a depth image renders with monocular depth and the linear mapping. Results with the 0.5.0 lens tables on such files are unvalidated. Estimated depth keeps the side of focus too, so content in front of the focus point gets the front shapes.
- The default look refines the depth map with a guided filter (`--depth-guided`) and maps it through a reciprocal (diopter) curve (`--depth-mapping`), which keeps far background at a believable distance instead of stretching it. The mapping is one to one by default (`--depth-gain auto` is 1.0): one diopter in the scene is one diopter for the lens. A larger `--depth-gain` gives more blur and a narrower sharp zone.
- `--depth-scale` multiplies the depth map, in meters, before the focus point is anchored. It only applies to the old linear mapping (`--depth-mapping linear`, usually with `--depth-scale 10`); with the default diopter mapping it is ignored with a warning.

Depth errors show up as wrong blur. A LiDAR depth image measures the nearest surface, so a window pane in front of a distant scene reads as near.

## Render engines

`--engine` chooses how the blur is computed. The lens kernels, the depth layers, the subject's edges and the highlight handling are the same in all three, so the blur shapes are the same.

- `reference` (default) is the exact full-frame path. With the front-of-focus pass off (`RenderOptions(front_focus=False)`) it folds front and back together as 0.5.2 did, but with the 0.5.4 weights and shape box, and without edge layers.
- `tiled` convolves in overlapping tiles on the CPU and skips tiles where a depth layer has no pixels, and runs the highlight pass only on tiles with bright pixels. It is several times faster than `reference`.
- `gpu` runs the tile convolutions on the Apple GPU with MLX. Install it by adding `gpu` to the extras of the release install command (`isummicron[heic,hdr-macos,gpu] @ <wheel URL>`, see [Install](#install)), or `pip install -e '.[gpu]'` from a source checkout. It needs Apple silicon; on other machines the extra installs nothing and `--engine gpu` stops with an error. mlx can be kept in its own virtual environment if you want the rest of your setup untouched.

```bash
isummicron render --image photo.HEIC --focus-xy 0.41 0.46 --engine tiled
```

```python
RenderOptions(image_path=..., engine="tiled")   # "reference" (default), "tiled" or "gpu"
```

With `--engine gpu`, most of the depth-layer work also runs on the Apple GPU: the search for the background pixels that fill the hidden area, the smoothing filters and the layer weights.

Precision. `reference` is the ground truth. `tiled` and `gpu` are checked against it in linear light, with `e = |difference| / max(reference, 1)` per pixel, on real photos and standard charts, over the whole frame and the ring near the frame edge:

| | max `e` | p99.9 `e` | total energy | 8-bit output | PSNR |
| --- | --- | --- | --- | --- | --- |
| `tiled` | at most 1e-5 | at most 1e-6 | within 1e-5 | within 1 level | |
| `gpu` | at most 1e-4 | at most 1e-5 | within 1e-5 | within 1 level | at least 70 dB |

With depth layers, on the sample photo at 2048 px with the 35 mm lens (measured with 0.6.0), the largest `e` was 6.0e-7 for `tiled` and 1.1e-6 for `gpu`, and the 8-bit output differed by at most 1 level in under 0.01% of the values. The engines are checked by tolerance, not by checksum, so their files can differ from `reference` in the last bit of some pixels; the difference is not visible. On extreme inputs (a peak-normalised bright stamp on HDR, large saturated patches, lights 16 to 1000 times white, a `--bright-stamp-gain` of 8 or more) the rule is looser: the p99.9 error is measured against a float64 calculation and compared with the reference's own float32 error. For `tiled` it is at most 1.5 times that error. For `gpu` the test limit is 7 times that error (8.5 times in 0.6.0 and 0.6.1); the worst we measured with 0.6.2 is 1.4 times. The errors themselves are tiny and not visible in a picture. `gpu` output is deterministic on one machine for fixed settings, and its bytes can differ across GPU families.

With `--occlusion-compositing on`, both fast engines run the reference engine instead and print `note: engine tiled -> reference (--occlusion-compositing on runs on the reference engine in 0.5.3)` (or `gpu`). An engine that cannot run stops the render with an error and exit 2; see [Troubleshooting](troubleshooting.md#engine-not-available). There is no silent fallback.

## Resolution, time and memory

Three things set the time: the output size, the engine, and how many depth layers the photo is cut into. On the sample photo with the default 35 mm lens (version 0.6.0, Apple M4 Max): at 2048 px `gpu` took 6.0 s and `tiled` 7.5 s; at full size (24 megapixels) `gpu` took 22.9 s and `tiled` 34.9 s. That is one run each. `reference` is much slower: 99 s at 2048 px on another photo, the kitchen photo of the earlier releases. The command line has not been timed again since.

Memory. With the 35 mm and 50 mm lenses, the default 12 GiB budget allows a full 24-megapixel photo on every engine, but `reference` is much slower at that size and is meant for smaller ones. The experimental `--lens petzval85` stops at 2713 px on the long edge with every engine.

Use `--downres 2048` while iterating on the focus point and flags. A built-in guard estimates peak memory before rendering and stops with an error that names a `--downres` that fits. It never switches to another edge method to save memory. The budget is 12 GiB (12.5 GiB in 0.6.0 and 0.6.1); change it with `ISUMMICRON_MAX_BYTES=<bytes>`.

```bash
export ISUMMICRON_MAX_BYTES=17179869184
```

## HDR

HDR matters for bokeh: a blurred light only looks like a light if the renderer knows how bright it really was. [How it works](how-it-works.md#why-hdr-matters-for-bokeh) shows the difference on the sample photo.

`--hdr-source macos` loads the HEIC's HDR gain map through Core Image and renders in linear light with the extra headroom, so bright highlights keep their punch. `--hdr-source auto` (the default) picks `macos` when the loader and a gain map are available and otherwise loads the 8-bit SDR image with a note. `--hdr-source none` always loads the SDR image.

The final tone follows the input photo's own SDR tone (`--tonemap input-lut`, chosen by `--tonemap auto` when there is HDR headroom): a luma curve measured from the input is applied to the render. `--tonemap ci` uses the Apple Core Image tonemap instead.

## Outputs

By default a render writes two files to `./runs/render`: `<stem>[_r<N>]_rendered[_ds<scale>].jpg` and a `.png`. The file name records the options used (for the quick start, `Demo_tree_input_r2048_rendered_gd_dio1.00_tlut.jpg`; `--lens 50` adds `_lens50`, and `--lens petzval85` adds `_lenspetzval85`). `--out-dir DIR` changes the directory. `--output FILE` writes exactly one file: PNG if it ends in `.png`, otherwise JPEG at quality 95.

## Subject edges

By default the photo is cut into layers by depth, each layer is blurred on its own, and the layers are stacked with the nearest on top. There is nothing to set. The render prints a `render: edge_layers on` line when it uses them. Where the depth map shows no clear step, the edges are drawn with the older 0.5.5 method. From Python, `RenderOptions(edge_layers="off")` always uses that older method; see the [Python API](python-api.md).

In photos with many small background lights, a light that touches the subject's edge becomes a lens disc partly covered by the subject (since 0.6.1). This is automatic too; the "Edge lights" switch in Bokeh Lab (since 0.6.2), or `RenderOptions(edge_lights="off")` in Python, turns it off.

What the method does and where it fails is under [Subject edges and occlusion](how-it-works.md#subject-edges-and-occlusion).

## Occlusion compositing

`--occlusion-compositing on` is an older option, off by default. It blurs the picture as one, then stacks the distance steps front to back so that nearer ones cover farther ones. It always runs on the `reference` engine, takes about 1.3–1.6× the render time of a plain render, and turns the edge layers off. The default edge layers already do this job, so most photos do not need it.

## Bring your own PSF tensor

A tensor is an `.npz` with these required keys (without `object_distances_m`, `isummicron render` fails with `depth_m requires tensor with object_distances_m metadata`):

| Key              | Shape          | Notes                                    |
| ---------------- | -------------- | ---------------------------------------- |
| `kernels`        | `(R, D, H, W)` | float32; H == W; odd-sided (checked at render); non-negative |
| `radial_edges`   | `(R+1,)`       | float64; strictly increasing (range `[0, 1]` expected, not checked) |
| `defocus_ratios` | `(D,)`         | float64; strictly increasing (range `[0, 1]` expected, not checked) |
| `object_distances_m` | `(D,)`     | float; object distances in meters, one per D node |
| `corpus_ref_long_edge` | scalar   | int; the image long edge in pixels that the kernels are sized for |
| `efl_mm`         | scalar         | float; focal length in mm, greater than 0 |
| `pixel_pitch_um` | `(R, D)`       | float; pixel pitch in micrometers (`front_pixel_pitch_um` for the front block of a schema 2.0 file) |

`pixel_pitch_um` must equal `efl_mm * 1000 * 1.4422 / corpus_ref_long_edge` on every element (relative tolerance 1e-3). A file that is missing one of the three scale keys, or whose pitch does not match, is refused with one `render:` line and exit 2 (see [Troubleshooting](troubleshooting.md)).

Recommended extra keys:

- `focus_distance_m`: the in-focus distance in meters. It must equal `object_distances_m[0]`, or loading fails with `TensorValidationError`. If it is missing, 0.7 m is assumed silently.
- `delta_guard_applied`: if it is missing, the loader warns that in-focus detail will smear.

Optional: `pitch_mult`, an integer. A value of 2 marks a coarse table whose shapes are stored at half the pixel resolution, as in the 85 mm table. Such a table is refused above about 0.95 times its `corpus_ref_long_edge`, because the renderer never enlarges a shape.

Add `schema_version='1.0'` to silence the legacy-layout warning. A schema 1.0 table has no front-of-focus shapes, so it renders front and back folded together, as before 0.5.3.

Pass it with `--tensor my_tensor.npz`. The loader validates the schema and never unpickles. The three shipped tensors in `summicron/_artifacts/` are working examples: each is `(R=12 radial bins, D=11 distances, 183, 183)` float32, plus, since 0.5.3, a schema 2.0 block of front-of-focus shapes, `kernels_front`, `(12, 12, 251, 251)` for the 35 mm, `(12, 12, 243, 243)` for the 50 mm and `(12, 12, 223, 223)` for the 85 mm Petzval, with its own distance keys. Since 0.5.4 the shipped files also store `back_diopters`, the 10 distances behind the focus in diopters (0.1 to 1.3786 D), and the renderer reads the distances from the file, so a table with a different behind-focus list works; a table without `back_diopters` (built by 0.5.3 or earlier) still loads and gets the same tent weights, with a fixed 0.1 D snap width. The build script writes that block when asked for schema 2 (see [Rebuilding the tables](how-it-works.md#rebuilding-the-tables)); 0.5.2 and earlier reject schema 2.0 files. `scripts/build_psf/` builds new ones with optiland; the commands are under [Rebuilding the tables](how-it-works.md#rebuilding-the-tables).

## Related

- [How it works](how-it-works.md) for the lens shapes and the pipeline
- [Python API](python-api.md) for scripting
- [Troubleshooting](troubleshooting.md) when something fails
- [FAQ](faq.md)
