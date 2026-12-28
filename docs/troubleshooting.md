# Troubleshooting

Back to the [README](../README.md). Every CLI error prints one line starting with `render: ` on stderr and exits with code 2. Messages below are shown without that prefix, with paths and numbers replaced by `…`. To see the full traceback, run with `ISUMMICRON_DEBUG=1`.

```bash
export ISUMMICRON_DEBUG=1
```

## The render stops before it starts: memory budget

The estimated peak memory is above the budget (12 GiB by default).

```text
Render would exceed … GiB budget (estimated … GiB at H=… W=… D=…); …
pass --downres … to reduce
```

Fix: pass the `--downres` value the message names, or raise the budget with `ISUMMICRON_MAX_BYTES=<bytes>`. If the budget is tiny, the message says so instead:

```text
budget below the fixed platform overhead; raise ISUMMICRON_MAX_BYTES
```

The renderer never switches to another edge method to save memory. If the depth layers do not fit, it stops with this message. For a full-size photo, use `--engine tiled` or `--engine gpu`. The `reference` engine is much slower at that size and is meant for smaller ones.

A value that is not a positive integer is rejected up front:

```text
ISUMMICRON_MAX_BYTES must be an integer > 0 (bytes); got …
```

## The photo is larger than 24 megapixels

```text
this render is …x…; 24 MP (5712 x 4284) is the largest supported size, use --downres …
```

The blur shapes are stored for a photo 5712 px on its long edge, and the renderer never enlarges them. A photo clearly larger than that (above about 6012 px on the long edge, such as a 48 MP photo) is refused before the render starts. Fix: add `--downres 5712`, or a smaller value. Bokeh Lab reduces such a photo to 24 megapixels by itself.

## The 85 mm lens refuses the size

```text
lens tensor is a coarse build (pitch x…), correct up to … px long edge; this render is …x…; use --downres … (or <= …), or build a full-pitch tensor (scripts/build_psf --pitch-mult 1) and pass it with --tensor --engine reference
```

The table of the experimental `--lens petzval85` is stored at half the pixel resolution, so it is correct only up to 2713 px on the long edge. Fix: add `--downres 2048`. Bokeh Lab limits this lens to 2048 px by itself.

## The 35 mm Petzval is gone

```text
--lens … was removed; use …, or pass the … tensor file from an older release with --tensor
```

`--lens petzval35` was removed in 0.6.1; the message names `petzval85`, now the only Petzval. To keep the 35 mm one, stay on 0.6.0, or take the file `psf_lenspetzval35_us2500046_fu0.4.npz` from an older release (in the `summicron/_artifacts` folder of the wheel) and pass it with `--tensor`.

## Were depth layers used?

```text
render: edge_layers on, depth layers cut at … D
```

This line means the photo was cut into depth layers, at the listed distances from the focus in diopters (minus is in front). Without it, the edges were drawn with the older 0.5.5 method. The usual reason is that the depth map shows no clear step. Layers also need the photo's own depth map and are off with `--occlusion-compositing on`. See [Subject edges and occlusion](how-it-works.md#subject-edges-and-occlusion).

## Depth layers are off: edge_layers auto -> off

```text
note: edge_layers auto -> off (layers need …)
```

This is a note, not an error: the photo is rendered without depth layers. With `the diopter depth mapping` at the end, the photo has no depth map of its own, so its distances are only estimated, or you passed `--depth-mapping linear`. Such photos still render, just without the new edges. With `box_parity='odd'` at the end, your Python code sets the old `box_parity="legacy"`.

## The picture is darker than the input: total energy ratio

```text
Warning: edge_layers total energy ratio … is below 0.85
```

The render finished, but the whole picture came out more than 15% darker than the input. This can happen in a dark scene with a bright line of light right beside a near object. Look at the result. If it is too dark, use `RenderOptions(edge_layers="off")` from Python.

## The halo fix is skipped: back_halo auto -> off

```text
note: back_halo auto -> off (the memory guard of the effective engine does not admit this render with the halo terms; use --downres N)
note: back_halo auto -> off (this lens blurs too strongly for the halo fix)
```

These are notes, not errors. They can appear only when a photo is rendered without depth layers, so with the older halo fix of 0.5.5. The first means that fix does not fit the memory budget: use `--engine tiled`, pass a smaller `--downres`, or raise the budget with `ISUMMICRON_MAX_BYTES=<bytes>` if your Mac has the memory. The second is normal with `--lens petzval85`.

## A flag was removed in 0.5.0

```text
render: … was removed in 0.5.0; …. See 'Migrating to 0.5.0' in CHANGELOG.md.
```

The message starts with the flag: `--kernel-family`, `--lens-aperture-mm` or `--psf-norm`. For the first two the reason reads "the only PSF source is the ray-traced lens tensor (use --lens 35|50|petzval85 or --tensor PATH)"; for `--psf-norm` it reads "PSFs are always L1-normalised". Fix: remove the flag. Choose the lens with `--lens 35` (the default), `--lens 50` or `--lens petzval85`.

## Tensor not found

```text
tensor not found: … (bundled tensors changed in 0.5.0; see 'Migrating to 0.5.0' in CHANGELOG.md)
```

The `--tensor` path does not exist. The PSF table bundled with earlier versions is gone, so a path that pointed at it fails this way. Fix: drop `--tensor` to use the bundled lenses, or pass a tensor you built.

## Lens and tensor together

```text
--lens and --tensor are mutually exclusive
```

Fix: pass one of them. `--lens` picks a bundled lens; `--tensor` uses your own file.

## Tensor scale is missing or wrong

```text
render: …has no corpus_ref_long_edge; a --tensor file must store it …
render: …has no …; a --tensor file must store efl_mm and pixel_pitch_um …
render: …scale mismatch: … … um != efl_mm … x 1.4422 / corpus_ref_long_edge … = … um (rtol 1e-3); it would render at the wrong blur size
```

A `--tensor` file must store `corpus_ref_long_edge`, `efl_mm` and `pixel_pitch_um`, and the pitch must equal `efl_mm * 1000 * 1.4422 / corpus_ref_long_edge` to a relative 1e-3. Each line continues the text `tensor 'NAME' ` (the file's name), and the `…` stands for the file's own values; the message names which keys are missing or which value is off. The first two end with a pointer to `summicron/render/README.md`. `efl_mm` must also be finite and greater than 0, or the line says `has an invalid efl_mm`. Fix: add the keys, or rebuild the table with `scripts/build_psf/`, which writes them. See [Bring your own PSF tensor](usage.md#bring-your-own-psf-tensor).

## Engine not available

```text
engine 'gpu' is not available: … (install the [gpu] extra on Apple silicon, or use --engine reference or tiled)
```

`--engine gpu` needs the optional mlx package and a Metal GPU. The reason after the colon is `mlx is not importable` or `no Metal GPU device`. Fix: on an Apple-silicon Mac, install with the `gpu` extra (add `gpu` to the extras of the install command in the [usage guide](usage.md#install), for example `isummicron[heic,hdr-macos,gpu]`), or use `--engine tiled` (same speed class on the CPU) or the default `--engine reference`. The extra installs nothing on Intel Macs, Linux and Windows. There is no silent fallback to another engine.

```text
engine '…' is not available for …; use --engine reference
```

`tiled` and `gpu` handle kernels up to 255 pixels on a side, square, with the standard pad. A custom `--tensor` outside that range (all bundled lenses are inside it), or a table with fewer than 2 radial bins for `gpu`, stops with this error. Fix: use `--engine reference`.

With `--occlusion-compositing on` there is no error: the reference engine runs and one line is printed, `note: engine tiled -> reference (--occlusion-compositing on runs on the reference engine in 0.5.3)` (`gpu` in place of `tiled` if you asked for it). The `gpu` error above comes first when mlx is missing.

## Bright-stamp peak is refused

```text
--bright-stamp peak is refused with front focus on (the peak stamp does not conserve front-light energy); use --bright-stamp l1 (the default; render(): a float bright_stamp_gain) or, Python API only, front_focus=False
```

Since 0.5.3 the default render blurs content in front of the focus point with its own lens shapes. The peak-normalized highlight stamp does not keep the energy of a light in front of focus, so `--bright-stamp peak` stops the render (exit 2) when the scene has pixels in front of the focus point. Without `--focus-xy`, the nearest 2% of the frame is always in front, so this applies to nearly every untapped render. Fix: drop the flag or pass `--bright-stamp l1` (the default). From Python, `RenderOptions(front_focus=False)` turns the front pass off and allows the peak stamp again; a direct `render()` call can instead pass a float `bright_stamp_gain`.

## Image too large

```text
Image too large: …x… = … pixels > …; pass --downres … to reduce.
```

Fix: use the `--downres` value the message names.

## No depth in the HEIC

```text
--depth-source=lidar but image has no embedded depth aux.
```

The file is a HEIC without a depth image and you passed the strict `--depth-source lidar`. Use an iPhone Portrait HEIC, or drop the flag (the default `auto` falls back to monocular depth) or pass `--depth-source monocular`. For a JPEG or PNG, `--depth-source lidar` fails earlier with a reader message:

<!-- external -->
```text
Invalid input: No 'ftyp' box: File does not start with 'ftyp' box.
```

## HEIC does not open

Without the `heic` extra (pillow-heif), Pillow cannot read HEIC files. With `--hdr-source macos` the failure is a one-line error:

```text
_canonicalize_orientation: PIL failed to open …
```

With `--hdr-source none` it is an uncaught exception:

<!-- external -->
```text
PIL.UnidentifiedImageError: cannot identify image file …
```

Fix: `pip install "isummicron[heic]"` (or the same extras you installed, plus `heic`).

## macOS HDR loader requires …

```text
macOS HDR loader requires `pip install isummicron[hdr-macos]` (installs pyobjc-framework-Quartz, which provides Core Image). Use --hdr-source none to fall back to LDR sRGB load.
```

Fix: install the `hdr-macos` extra, or use `--hdr-source none`. `--hdr-source macos` needs macOS.

## Monocular depth needs the depth extra

```text
DA2 monocular depth requires `pip install isummicron[depth]` (installs torch + transformers; ~2 GB on first invocation). Use --depth-source lidar to avoid this dependency.
```

On the first monocular run the Depth Anything V2 Small weights are downloaded, so it needs a network connection. After the first download you can set `HF_HUB_OFFLINE=1` to stay offline.

## OMP: Error #15

If your own script imports torch before numpy in the conda environment, it aborts:

<!-- external -->
```text
OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already initialized.
```

Fix: import numpy before torch.

## Center SSIM warning

```text
Center SSIM … < 0.80
```

This `UserWarning` is printed on normal renders and is harmless.

## Exit codes

`0` means the render finished; `2` means an input or option error. Any other exit, with a traceback, is a bug: please report it with the output of `ISUMMICRON_DEBUG=1`.
