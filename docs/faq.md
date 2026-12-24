# FAQ

Back to the [README](../README.md).

## Is this a real Leica lens?

No. The blur shapes (PSFs) are ray-traced from public lens prescriptions, not measured from any lens:

- **35 mm f/2 (the default):** ray-traced from the expired US patent 3,006,249, Example II, using optiland.
- **50 mm f/2 (`--lens 50`):** the double-Gauss sample prescription that ships with optiland (MIT license).
- **35 mm f/2 Petzval (`--lens petzval35`):** ray-traced from the expired US patent 2,500,046, using optiland.
- **85 mm f/2 Petzval (`--lens petzval85`, experimental):** the same patent design, scaled to 85 mm.

The patents give curvatures and spacings but not the size of each piece of glass, so the rim sizes follow a stated rule. They are an assumption.

Summicron and Leica are trademarks of Leica Camera AG. iSummicron is not affiliated with, sponsored by, or endorsed by Leica Camera AG.

## Why is it called iSummicron?

It aims at Summicron-style rendering for iPhone photos. The name is a nod to that aim, not a claim of affiliation.

## Why does my render look darker than the input?

With the default look the final tone follows the input photo's own SDR tone (`--tonemap input-lut`), so the render should be close to the input's brightness. If you pass `--tonemap ci` (the Apple Core Image tonemap), the tonemap takes its headroom from the brightest pixel after rendering; blooming highlights raise that maximum and the whole frame can come out darker. Renders from before 0.4.0 used that tonemap.

## Where are the swirl and cat-eye shapes?

They are traced into the shipped blur shapes. Toward the frame edge the rims of the glass clip the cone of light, which gives the cat-eye, and the renderer turns each shape to face away from the frame center, which gives the swirl. Look at out-of-focus point lights near the edges of the frame; `--lens 50` shows the swirl strongly, `--lens petzval35` stretches the edge shapes more than the default 35 mm does, and the default 35 mm shows hard clipping in the corners.

One thing is not modelled: the corners are not darkened (each shape keeps its full brightness). The turn is a close approximation: 64 directions, with each pixel blending the two nearest. See [How it works](how-it-works.md#limits).

## Which lens should I pick?

The default 35 mm f/2 gives smaller blur and clips hard in the corners. `--lens 50` gives larger blur and stronger swirl toward the edges. `--lens petzval35` is a 35 mm f/2 Petzval: its shapes toward the edges are stretched into ovals along the circle around the center, more strongly than the 35 mm's, so it is the pick for swirly bokeh (the swirl is most visible in out-of-focus point lights near the frame edge). Its field is extended past the patent's and its aperture stop position is an assumption. `--lens petzval85` is an experimental 85 mm f/2 Petzval for very strong blur, with discs that stay close to round; it renders up to 2713 px on the long edge (2048 px in Bokeh Lab), so add `--downres 2048`. The lens changes the blur shapes only; it does not crop or reframe your photo.

## Why is there still a halo, or a cut-off strand of hair, at the edge of my subject?

Since 0.6.0 the photo is cut into layers where its depth map jumps, and the subject is stacked over the blurred background. The phone's depth map is much coarser than the photo, so the cut can miss the real outline: loose hair can blur away, thin straps can break up, and a strip of the subject left outside the cut can leave a halo. If the depth map shows no clear step, the edges are rendered as in 0.5.5. See [Subject edges and occlusion](how-it-works.md#subject-edges-and-occlusion) for the full list of limits.

## What happened to the older kernel options?

`--kernel-family`, `--lens-aperture-mm` and `--psf-norm` were removed in 0.5.0, and the bundled PSF table was replaced (kernels are always L1-normalized now). See "Migrating to 0.5.0" in the [CHANGELOG](../CHANGELOG.md).

## Does it run on Linux or Windows?

Untested. The HDR path (`--hdr-source macos`) is macOS-only. Development and testing are on macOS 26 and 27 with Apple Silicon.

## Can I use my own PSFs?

Yes: pass `--tensor my_tensor.npz` (not together with `--lens`). The required file layout is in the usage guide under [Bring your own PSF tensor](usage.md#bring-your-own-psf-tensor).

## Why is it not on PyPI?

Releases only, for now. Install the wheel from the GitHub Release (see the [README](../README.md#install)).

## Is the output deterministic?

Yes, for a given version, machine and set of options. Between versions output can change: 0.5.3 turned on the front pass, and 0.5.4 retraced the behind-focus shapes and changed the weights and the shape box, so every render differs from 0.5.3. 0.6.0 renders the subject's edge with depth layers and turns the shapes in 64 blended directions; `RenderOptions(edge_layers="off", wedge_blend="legacy")` gives the 0.5.5 look and `RenderOptions(back_halo="off", wedge_blend="legacy")` the 0.5.4.1 look. The 0.5.3 look is reachable from Python with a 0.5.3 table and `back_blend="legacy"`, `box_parity="legacy"`, `wedge_blend="legacy"`. The opt-in `tiled` and `gpu` engines are deterministic on one machine too, but they are not bit-identical to `reference`; they stay within 1 level of it in the 8-bit output. `gpu` bytes can differ across GPU families.

## Which engine should I use?

Keep the default `reference` for the exact result at `--downres 2048`. For full-size renders use `--engine tiled`: it is much faster, it fits a 24-megapixel photo in the default memory budget with the 35 mm, 50 mm and 35 mm Petzval lenses, and its difference from `reference` is not visible. `--engine gpu` (Apple silicon, installed with the `gpu` extra) does the same on the Apple GPU. All three draw the subject's edge the same way. The experimental 85 mm stops at 2713 px with every engine. With `--occlusion-compositing on` both fast engines run the reference engine. See [Render engines](usage.md#render-engines).

## What changes between versions?

See the [CHANGELOG](../CHANGELOG.md) and the [Releases page](https://github.com/chuang44-tiff/iSummicron/releases). Renders are not guaranteed to be identical between versions.
