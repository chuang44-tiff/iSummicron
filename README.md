# iSummicron

[![CI](https://github.com/chuang44-tiff/iSummicron/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/chuang44-tiff/iSummicron/actions/workflows/ci.yml)

**Real-lens bokeh for iPhone Portrait photos: blur shapes ray-traced from public lens designs, changing with position in the frame and with depth.**

A phone's portrait mode computes its blur. A real lens doesn't: its blur spots have bright rims, and toward the frame edge they turn into eggs and cat's eyes that circle the center. iSummicron ray-traces three lens designs to get those shapes (their point spread functions, or PSFs), then paints them into your photo using its depth map.

### [⬇ Download the Mac app](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.2/BokehLab-0.6.2-arm64.dmg)

Free and ready to install (about 107 MB): no Python, no terminal. For Macs with an Apple chip and macOS 14 or newer. [How to open it the first time](#bokeh-lab-the-mac-app)

[![Synthetic Christmas lights: the sharp input, a plain round disc and the real-lens 35 mm f/2 blur, bottom-left corner enlarged 2 times](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.2/fig_xmas_zoom_input_disc_35.jpg)](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.2/fig_xmas_zoom_input_disc_35.jpg)

Input (point lights enlarged for visibility) | plain round disc of matched size | real-lens blur, 35 mm default. A 2× crop of the bottom-left corner of one synthetic scene: point lights far behind a bauble that is in focus. The real lens turns each light into an oval or rounded box with a bright rim, tilted to face away from the frame center.

The sample photo: the input, the iPhone's own Portrait-mode image, and iSummicron with the 50 mm and the default 35 mm lens (click for full size).

[![Person with a HIRE ME sign beside a lit Christmas tree: input, iPhone Portrait, iSummicron 50 mm f/2 and 35 mm f/2](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.2/fig_tree_4up.jpg)](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.2/fig_tree_4up.jpg)

**You need** an iPhone Portrait-mode photo, and either the Mac app or the [command-line and Python version](docs/usage.md#install).

**Scope:** bokeh only, no color or tone changes. This is a solo-dev portfolio project, not a commercial product and not a paper.

> Summicron and Leica are trademarks of Leica Camera AG. iSummicron is not affiliated with, sponsored by, or endorsed by Leica Camera AG. The shipped PSFs are ray-traced design prescriptions, not measurements of any Leica lens.

## The lenses

| Lens | Look |
| --- | --- |
| `--lens 35` (default): 35 mm f/2, US 3,006,249, Example II | Smaller blur, clipped hard in the corners. |
| `--lens 50`: 50 mm f/2 double-Gauss, the optiland sample | Larger discs that flatten and turn along the swirl toward the edges. |
| `--lens petzval85`: 85 mm f/2 Petzval, US 2,500,046, Fig. 2, **experimental** | By far the largest blur. Far lights near the frame edge become large ovals. Up to 2713 px, so add `--downres 2048`. |

The same small piece of the tree with each lens, all rendered at 2048 px:

[![Tree lights near a red bauble, enlarged: 35 mm f/2, 50 mm f/2 and 85 mm f/2 Petzval](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.2/fig_tree_lenses_35_50_petzval85.jpg)](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.2/fig_tree_lenses_35_50_petzval85.jpg)

Any published lens design can be traced the same way: see [Your own lens](#your-own-lens).

## Bokeh Lab: the Mac app

[Download it](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.2/BokehLab-0.6.2-arm64.dmg), drag it to Applications, and open it. Press Set focus, click what should be sharp, pick a lens, export the picture.

**The first time, your Mac blocks it,** because the app is not signed with an Apple developer certificate: click "Done", then "Open Anyway" in System Settings > Privacy & Security ([step by step](docs/usage.md#opening-the-mac-app-the-first-time)).

**Use the original Portrait photo.** In Photos on the iPhone, tap Share, tap "Options", turn on "All Photos Data", and send it with AirDrop. Screenshots and copies saved by chat apps have lost the depth information.

Your photos stay on your Mac; the app makes no internet connections. The largest export [depends on the Mac's memory](docs/usage.md#export-size-and-memory).

Prefer the terminal or Python? See the [usage guide](docs/usage.md#install).

## How it works

![Animation: a point light moves away from the 35 mm lens, then toward the frame corner, then around the frame, with the blur shape shown beside the ray drawing](https://github.com/chuang44-tiff/iSummicron/releases/download/v0.6.2/fig_journey_35.gif)

Left: the rays through the 35 mm design as a point light moves. Right: the blur shape on the sensor.

The lens's aberrations give each blur spot its bright rim, and toward the frame edge the glass rims clip it into a cat-eye. The shapes face away from the center, so they circle it: that is swirly bokeh. They are traced once, offline, with optiland. For each photo, iSummicron uses the depth map to cut the picture into layers, blurs each one with the right shapes, and stacks them with the nearest on top.

See it move in the [interactive explainer](https://chuang44-tiff.github.io/iSummicron/), or read [How it works](docs/how-it-works.md) for the trace, the pipeline and the formulas.

## Your own lens

`scripts/build_psf/` traces a new table from a lens prescription (a JSON file) with optiland, in a source checkout. Use it with `--tensor my_tensor.npz`. A table holds `(R=12 radial bins, D=11 distances, 183, 183)` shapes, plus an optional block for objects in front of the focus. See [the file layout](docs/usage.md#bring-your-own-psf-tensor) and [the build commands](docs/how-it-works.md#rebuilding-the-tables).

## What's new in 0.6.2

- **The Mac app now renders on the graphics chip,** and holds less memory on Macs with 24 GB or less.
- **A few dim lights at the subject's edge** that used to stay sharp now blur like the rest of the background.
- **Edge lights can be switched off in the Mac app,** for photos where jewelry or wet hair gets blurred by mistake.

Older versions are in [CHANGELOG.md](CHANGELOG.md).

## Limits

- **The blur is only as good as the phone's depth map.** Loose hair can be blurred away, thin straps can break up, and a window pane can be read instead of what is behind it.
- **Small lights at an edge** can still stay sharp or come out too dim, and shiny things there, such as jewelry or wet hair, can be blurred by mistake. If that happens, turn edge lights off in Bokeh Lab.
- **The 85 mm is experimental.** Its stop position is an assumption, and it is traced past the field the patent gives.
- **Simplified optics:** no color fringing, assumed glass rim sizes, no darkening toward the corners.
- **HDR needs macOS.** Elsewhere the brightest lights come out dimmer.

The full list is in [How it works](docs/how-it-works.md#limits).

## Documentation

[How it works](docs/how-it-works.md) · [Usage guide](docs/usage.md) · [CLI reference](docs/cli-reference.md) · [Python API](docs/python-api.md) · [Troubleshooting](docs/troubleshooting.md) · [FAQ](docs/faq.md) · [0.5.4 report](docs/reports/0.5.4.md) · [CHANGELOG.md](CHANGELOG.md) · [Releases page](https://github.com/chuang44-tiff/iSummicron/releases)

## Prior art

**Learning Lens Blur Fields** (Lin et al., TPAMI 2025: [arXiv 2310.11535](https://arxiv.org/abs/2310.11535), [project page](https://blur-fields.github.io/), [code](https://github.com/estherlin/learning-lens-blur-fields)) is the direct prior art for blur that depends on position and depth. It measures and learns the blur of real devices; iSummicron starts from a lens design instead.

Blurring depth layers separately and stacking them is also earlier work by others; see [Subject edges and occlusion](docs/how-it-works.md#subject-edges-and-occlusion).

## Credits and license

- **35 mm f/2 lens:** ray-traced from the expired US patent 3,006,249, Example II, using optiland.
- **50 mm f/2 lens:** the double-Gauss sample prescription that ships with optiland (MIT license).
- **Experimental 85 mm f/2 Petzval lens:** ray-traced from the expired US patent 2,500,046, using optiland.
- **Ray tracing:** optiland (PyPI package `optiland`, MIT license), used offline to build the lens tables.
- **Images:** the Christmas-lights scene and the diagrams are synthetic. The photo figures come from the sample photo, with metadata removed.

The code and all three shipped tensors are Apache-2.0. The 50 mm tensor is traced from optiland's sample prescription, which stays under the MIT license. See `LICENSE` and `NOTICE`. Depth Anything V2 Small weights (Apache-2.0) are downloaded at runtime and are not redistributed.
