# iSummicron

[![CI](https://github.com/chuang44-tiff/iSummicron/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/chuang44-tiff/iSummicron/actions/workflows/ci.yml)

**Real-lens bokeh for iPhone Portrait photos: blur shapes ray-traced from public lens designs, changing with position in the frame and with depth.**

A phone's portrait mode computes its blur. A real lens doesn't: its blur spots have bright rims, and toward the frame edge they turn into eggs and cat's eyes that circle the center. iSummicron ray-traces three lens designs to get those shapes (their point spread functions, or PSFs), then paints them into your photo using its depth map.

### [⬇ Download the Mac app](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.1/BokehLab-0.6.1-arm64.dmg)

Free and ready to install: no Python, no terminal. For Macs with an Apple chip and macOS 14 or newer. [How to open it the first time](#bokeh-lab-the-mac-app)

[![Synthetic Christmas lights: the sharp input, a plain round disc and the real-lens 35 mm f/2 blur, bottom-left corner enlarged 2 times](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.1/fig_xmas_zoom_input_disc_35.jpg)](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.1/fig_xmas_zoom_input_disc_35.jpg)

Input (point lights enlarged for visibility) | plain round disc of matched size | real-lens blur, 35 mm default. A 2× crop of the bottom-left corner of one synthetic scene: point lights far behind a bauble that is in focus. The real lens turns each light into an oval or rounded box with a bright rim, tilted to face away from the frame center.

The sample photo: the input, the iPhone's own Portrait-mode image, and iSummicron with the 50 mm and the default 35 mm lens (click for full size).

[![Person with a HIRE ME sign beside a lit Christmas tree: input, iPhone Portrait, iSummicron 50 mm f/2 and 35 mm f/2](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.1/fig_tree_4up.jpg)](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.1/fig_tree_4up.jpg)

**You need** an iPhone Portrait-mode photo, and either the Mac app or the [command-line and Python version](#install).

**Scope:** bokeh only, no color or tone changes. This is a solo-dev portfolio project, not a commercial product and not a paper.

> Summicron and Leica are trademarks of Leica Camera AG. iSummicron is not affiliated with, sponsored by, or endorsed by Leica Camera AG. The shipped PSFs are ray-traced design prescriptions, not measurements of any Leica lens.

## The lenses

| Lens | Look |
| --- | --- |
| `--lens 35` (default): 35 mm f/2, US 3,006,249, Example II | Smaller blur, clipped hard in the corners. |
| `--lens 50`: 50 mm f/2 double-Gauss, the optiland sample | Larger discs that flatten and turn along the swirl toward the edges. |
| `--lens petzval85`: 85 mm f/2 Petzval, US 2,500,046, Fig. 2, **experimental** | By far the largest blur. Far lights near the frame edge become large ovals. Up to 2713 px, so add `--downres 2048`. |

The same small piece of the tree with each lens, all rendered at 2048 px:

[![Tree lights near a red bauble, enlarged: 35 mm f/2, 50 mm f/2 and 85 mm f/2 Petzval](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.1/fig_tree_lenses_35_50_petzval85.jpg)](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.1/fig_tree_lenses_35_50_petzval85.jpg)

The shapes are ray-traced from the lens prescription, not measured or learned. So any published design can be tried, including lenses that are rare or that nobody owns: see [Your own lens](#your-own-lens).

## Bokeh Lab: the Mac app

Bokeh Lab is a free Mac app that does the same render in a window. Press Set focus, click what should be sharp, pick a lens, export the picture.

**Download:** [BokehLab-0.6.1-arm64.dmg](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.1/BokehLab-0.6.1-arm64.dmg)

**You need** a Mac with an Apple chip (M1 or newer), macOS 14 or newer, and the original Portrait photo. In Photos on the iPhone, tap Share, tap "Options", turn on "All Photos Data", and send it with AirDrop. Screenshots and copies saved by chat apps have lost the depth information.

**The first start takes a few extra clicks,** because the app is not signed with an Apple developer certificate:

1. Open the download and drag "Bokeh Lab" onto the "Applications" folder.
2. Open Applications, double-click "Bokeh Lab", then click "Done" on the message.
3. Open the Apple menu > System Settings > Privacy & Security. Scroll down and click "Open Anyway" next to "Bokeh Lab".
4. Confirm with your password, then click "Open Anyway" again. From now on a double-click is enough.

Your photos stay on your Mac; the app makes no internet connections. The largest export depends on memory: 2048 px with 8 GB, 4096 px with 16 GB, full size with 24 GB or more, and always 2048 px for the 85 mm. These are estimates; the app has not been tested on real 8 GB or 16 GB Macs.

The app contains the LGPL libraries libheif, libde265 and libquadmath. Their license texts are in the app, and their sources are in [BokehLab-0.6.1-sources.zip](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.1/BokehLab-0.6.1-sources.zip).

## Install

For the command line and Python you need Python 3.12 (on a Mac, for example `brew install python@3.12`). iSummicron is developed and tested on macOS with Apple Silicon; Linux and Windows are untested and render without HDR highlights.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install "isummicron[heic,hdr-macos] @ https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.1/isummicron-0.6.1-py3-none-any.whl"
```

Or from the tag: `pip install "isummicron[heic,hdr-macos] @ git+https://github.com/chuang44-tiff/iSummicron@v0.6.1"`. The [usage guide](docs/usage.md#installing-from-source) covers installing from source and the optional extras.

## Try it

Download the sample photo from this release and verify it. It shows a person; its location and time metadata are removed.

```bash
mkdir -p iphoneImage && cd iphoneImage
curl -LO https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.1/Demo_tree_input.HEIC
curl -LO https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.1/SHA256SUMS
shasum -a 256 -c --ignore-missing SHA256SUMS && cd ..
```

Then render it. This took about 8 seconds with version 0.6.0 on an Apple M4 Max Mac, and writes a `.jpg` and a `.png` into `runs/render`:

```bash
isummicron render --image iphoneImage/Demo_tree_input.HEIC --focus-xy 0.41 0.46 --depth-source lidar --downres 2048 --hdr-source macos --engine tiled --out-dir runs/render
```

On your own Portrait photos on macOS, `isummicron render --image photo.HEIC --focus-xy X Y` picks the depth and HDR settings by itself. Three things to know:

- **Focus:** `--focus-xy X Y` is the point to keep sharp, from `0 0` (top left) to `1 1` (bottom right). Without it, the closest subject is in focus.
- **Speed:** add `--downres 2048` for a quick preview. For full size add `--engine tiled`, or `--engine gpu` on Apple silicon; the default engine is exact but much slower. See [Render engines](docs/usage.md#render-engines).
- **Photo size:** up to 24 megapixels (5712 × 4284), the full size of an iPhone Portrait photo. Larger photos, such as 48 MP, need `--downres 5712` or smaller.

## How it works

![Animation: a point light moves away from the 35 mm lens, then toward the frame corner, then around the frame, with the blur shape shown beside the ray drawing](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.1/fig_journey_35.gif)

A point light moves away from the focus, then to the frame corner, then around the frame. Left: the rays through the 35 mm design. Right: the blur shape on the sensor.

A point that is out of focus lands on the sensor as a disc. The lens's aberrations light that disc unevenly, which gives it a bright rim. Toward the frame edge the rims of the glass cut the light from two sides, which gives the cat-eye. Because the shapes always face away from the center, they circle it across the picture: that is swirly bokeh.

These shapes are traced once, offline, with optiland. For each photo, iSummicron uses the depth map to cut the picture into layers, blurs each one with the right shapes, and stacks them with the nearest on top.

See it move in the [interactive explainer](https://chuang44-tiff.github.io/iSummicron/), or read [How it works](docs/how-it-works.md) for the trace, the pipeline and the formulas.

## Your own lens

`scripts/build_psf/` traces a new table from a lens prescription (a JSON file) with optiland, in a source checkout. Use it with `--tensor my_tensor.npz`. A table holds `(R=12 radial bins, D=11 distances, 183, 183)` shapes, plus an optional block for objects in front of the focus. See [the file layout](docs/usage.md#bring-your-own-psf-tensor) and [the build commands](docs/how-it-works.md#rebuilding-the-tables).

## What's new in 0.6.1

- **Removed: the 35 mm Petzval** (`--lens petzval35`). To keep it, stay on 0.6.0, or pass its table from an older release with `--tensor`.
- **Bokeh Lab is a Mac app** you can download.
- **Lights at the subject's edge** become lens discs partly covered by the subject, in photos with many small lights. Before, they stayed small sharp dots.
- **The 85 mm covers the full-frame field.**
- **Cleaner outlines,** and a clear message for photos that are too large.

Details and older versions are in [CHANGELOG.md](CHANGELOG.md).

## Limits

- **The blur is only as right as the phone's depth map.** Loose hair it misses is blurred away, very thin straps can break up, and a window pane can be read instead of what is behind it. Photos without a depth map use estimated depth, which has not been checked with the current lenses.
- **Small lights at an edge** can still stay sharp or come out too dim, and an earring or similar highlight can sometimes be blurred by mistake.
- **The 85 mm is experimental.** Its stop position is an assumption, and it is traced past the field the patent gives.
- **HDR needs macOS.** Elsewhere the brightest lights come out dimmer.
- **Simplified optics:** one color of light, so no color fringing; assumed glass rim sizes; no darkening toward the corners.

The full list is in [How it works](docs/how-it-works.md#limits).

## Documentation

[How it works](docs/how-it-works.md) · [Usage guide](docs/usage.md) · [CLI reference](docs/cli-reference.md) · [Python API](docs/python-api.md) · [Troubleshooting](docs/troubleshooting.md) · [FAQ](docs/faq.md) · [0.5.4 report](docs/reports/0.5.4.md) · [CHANGELOG.md](CHANGELOG.md) · [Releases page](https://github.com/chuang44-tiff/iSummicron/releases)

## Prior art

**Learning Lens Blur Fields** (Lin et al., TPAMI 2025: [arXiv 2310.11535](https://arxiv.org/abs/2310.11535), [project page](https://blur-fields.github.io/), [code](https://github.com/estherlin/learning-lens-blur-fields)) is the direct prior art for blur that depends on position and depth. It measures and learns the blur of real devices; iSummicron starts from a lens design instead.

Blurring depth layers separately and stacking them is also earlier work. It goes back to Scofield (1992) and the matte algebra of Porter and Duff (1984); the full list is under [Subject edges and occlusion](docs/how-it-works.md#subject-edges-and-occlusion).

## Credits and license

- **35 mm f/2 lens:** ray-traced from the expired US patent 3,006,249, Example II, using optiland.
- **50 mm f/2 lens:** the double-Gauss sample prescription that ships with optiland (MIT license).
- **Experimental 85 mm f/2 Petzval lens:** ray-traced from the expired US patent 2,500,046, using optiland.
- **Ray tracing:** optiland (PyPI package `optiland`, MIT license), used offline to build the lens tables.
- **Images:** the Christmas-lights scene and the diagrams are synthetic. The photo figures come from the sample photo, with metadata removed.

The code and all three shipped tensors are Apache-2.0. The 50 mm tensor is traced from optiland's sample prescription, which stays under the MIT license. See `LICENSE` and `NOTICE`. Depth Anything V2 Small weights (Apache-2.0) are downloaded at runtime and are not redistributed.
