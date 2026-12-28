# Changelog

All notable changes to **iSummicron** are documented in this file. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning follows [SemVer](https://semver.org/).

## [0.6.2] — 2026-12-28

Bokeh Lab, the Mac app, now renders on the Mac's graphics chip (GPU) and uses less memory on smaller Macs. A few dim lights right at the subject's edge no longer stay sharp. The lens tables are unchanged.

### Added

- **The Mac app renders on the GPU.** Everything it needs is in the download, which grows from 55 MB to about 107 MB. If the GPU can't be used, or runs out of memory, the app does the same render on the CPU by itself and says so. The picture is the same to within 1 level of 255.
- **An "Edge lights" switch in Bokeh Lab.** Turn it off if a chain, a ring or wet hair gets blurred by mistake. It is on by default and goes back to on for each new photo.
- **`isummicron gui` uses the GPU too** when the `gpu` extra is installed next to `gui`; without it, the CPU is used as before. Setting `ISUMMICRON_GUI_ENGINE=tiled` keeps Bokeh Lab on the CPU.

### Changed

- **The Mac app holds less memory on Macs with 24 GB or less.** It hands memory back as soon as a step is done. On the kitchen photo of the earlier releases, a full-size render peaked at about 8 GiB this way, and at about 13 GiB without it (0.6.1 needed just under 9 GiB on the CPU). That makes the render slower, about 17 s instead of 14 s, so Macs with more memory don't do it. The pictures are identical.
- **The default memory budget is 12 GiB** (12.5 GiB in 0.6.0 and 0.6.1). With the 35 mm and 50 mm lenses, iPhone photos at 4032 × 3024 and 5712 × 4284 work as before on every engine. Some unusual sizes are now refused, with a message that names a `--downres` that fits: 4:3 pictures just above 5712 px, and square pictures from about 4976 px. At a few other large sizes the automatic halo fix for photos without a clear depth step can switch off.
- **`--engine gpu` is more precise on extremely bright lights.** Its Fourier transforms no longer lose accuracy there. On ordinary photos the difference is not visible.

### Fixed

- **Dim lights at the subject's edge.** A few dim lights right at the subject's edge no longer stay sharp; they blur like the rest of the background. This needs a phone depth map. It was checked on two photos only: one shows the change, and the other has no such lights. `RenderOptions(edge_lights="off")` turns it off together with the rest of the edge-light step.

### Known limits

- The Mac app has not been tested on real Macs with 8, 16 or 24 GB; its memory use there was measured on a large Mac set to behave like a small one.
- On Macs with more than 24 GB, a full-size render in the app can use about 13 GiB, a little more than the 12 GiB budget.
- Not every small light at the subject's edge becomes a lens disc; some stay sharp, for example when the depth map places the light on the subject.
- In photos with many lights, shiny things at the subject's edge, such as jewelry or wet hair, can be mistaken for background lights and blurred, and fine strands there can vanish. We saw this on computer-made test scenes, not on a real photo. If it happens, turn edge lights off in Bokeh Lab, or set `edge_lights="off"` in Python.
- A light in the gap between two fingers can still stay sharp: the phone's depth map does not show the gap.
- The other 0.6.1 known limits stand, except the one about `reference` at full size: it now stays below the budget.

### Migrating to 0.6.2

| If you used | Now |
|---|---|
| The defaults | Nothing to change. Photos with small dim lights right at the subject's edge can look a little different there. |
| Bokeh Lab | Download the new version and drag it onto "Applications" again. It replaces the old one, and your Mac may ask for "Open Anyway" once more. |
| Large square pictures (from about 4976 px), or 4:3 pictures just above 5712 px | If the render is refused, use the `--downres` size the message names, or raise the budget with `ISUMMICRON_MAX_BYTES`. |

## [0.6.1] — 2026-12-25

Lights at the subject's edge become real lens discs, the 85 mm Petzval covers the full-frame field, and the 35 mm Petzval is removed. Bokeh Lab is now also a Mac app to download. The tables of the 35 mm and the 50 mm are unchanged, but photos with a phone depth map render a little differently at depth edges.

### Removed

- **`--lens petzval35`.** The 85 mm (`--lens petzval85`) is now the only Petzval. `--lens petzval35`, and `RenderOptions(lens="petzval35")`, stop with a message that names `petzval85`. To keep the 35 mm Petzval, stay on 0.6.0, or pass its table from an older release (`psf_lenspetzval35_us2500046_fu0.4.npz`) with `--tensor`.

### Added

- **Lights at the subject's edge, `RenderOptions.edge_lights`.** In photos with many small background lights, a light that touches the subject's edge now becomes a lens disc partly covered by the subject. Before, it stayed a small sharp dot.
  - Values are `"auto"` (the default) and `"off"`. It is Python only, with no command-line flag. The low-level `render()` function keeps `"off"` as its own default.
  - `"auto"` acts only where depth layers are used, and only on a light with at least 16 similar lights near it. A single lamp at the edge is not changed by it.
  - All three engines share one decision about which lights to change.
  - `"off"` does not bring back the 0.6.0 render, because the two edge changes below have no switch.
- **Bokeh Lab as a Mac app.** The desktop app is now also a download, for Macs with an Apple chip and macOS 14 or newer. It needs no Python and no terminal. It is not signed with an Apple developer certificate, so the first start needs "Open Anyway" in System Settings. The app limits the export size to what the Mac's memory allows; `isummicron gui` does not do this by itself.

### Changed

- **`--lens petzval85` covers the full-frame field.** The 85 mm Petzval is traced again over ±14.3°, the full-frame field of an 85 mm lens (±6° before). Far lights near the frame edge become large ovals stretched around the center; it is easiest to see with small lights near the edge. That field is past the roughly ±8 to 10° the patent gives, and the patent gives no aperture stop position, so the stop position is an assumption. (The 35 mm patent does not list the stop position as a number either; it was measured from that patent's Fig. 2.) The lens is still experimental and still renders up to 2713 px on the long edge. The table stays at 6.1 MB; its front-of-focus shapes are now 223 × 223 px.
- **The phone's depth map is enlarged in diopters, not in meters.** The old way pulled every depth step toward the far side and moved a subject's edge inward by a pixel or more. This changes most renders of Portrait photos a little, with every lens. There is no switch.
- **Fewer marks along arms and sleeves.** Small leftovers beside a moved edge now join the subject, so no background is painted over them. There is no switch.
- **24 megapixels is the largest supported size.** A photo above about 6012 px on the long edge, such as a 48 MP photo, is refused before the render starts, with one line that names `--downres 5712`. Bokeh Lab reduces such a photo to 24 megapixels by itself.
- **Bokeh Lab: the Set focus step is easier to see.** It is still never on by itself, and a plain click on the photo starts no render.
- **Bokeh Lab: plainer messages** when a photo can't be used, a file can't be opened, or memory runs out.

### Fixed

- **Bokeh Lab: the "Full size starts in…" countdown could repeat forever** when the automatic full-size render was refused or failed. It now tries once and then asks you to press F.
- `isummicron eval` no longer loads pickled data from its input files.

### Known limits

- A small lamp just off the subject's edge, or lights in tiny gaps between fingers, can stay sharp. A light inside hair can stay sharp too.
- A very large light that reaches deep over an edge, or several lights that touch each other there, can leave a small dent in the edge.
- In photos full of lights, an earring or a similar small highlight on the subject can sometimes be blurred by mistake.
- Other lights beside a near object can still come out too dim or stay behind as tiny sharp dots.
- On the sample photo at full size, two tiny steps remain in the subject's outline, and one lamp beside the sleeve looks less natural than the rest.
- A full 24-megapixel render with `reference` comes close to the default memory budget: 12.4 GiB of 12.5 GiB in one run.
- The Mac app's memory limits are estimates from a simulation. It has not been tested on real 8 GB or 16 GB Macs.
- The 0.6.0 known limits that are not about small lights at the edge stand.

### Migrating to 0.6.1

| If you used | Now |
|---|---|
| The defaults | Depth edges look a little different, and small lights at the subject's edge become discs. No flag to set. |
| `--lens petzval35` | Removed. Use `--lens petzval85 --downres 2048`, stay on 0.6.0, or pass the old table with `--tensor`. |
| `--lens petzval85` | New shapes toward the frame edge. The size limit is the same. |
| Photos above 24 megapixels | Add `--downres 5712` or smaller. |
| Python, and you want the 0.6.0 treatment of lights at the edge | `RenderOptions(edge_lights="off")`. The rest of the 0.6.1 changes stay. |
| Python switches that gave an older version's output | They still turn single changes off, but with a phone depth map the pixels no longer match the older version exactly. For that, install the older version. |
| `render()` called directly | Its own default is `edge_lights="off"`. |

## [0.6.0] — 2026-12-23

Cleaner subject edges with every lens, and an experimental 85 mm Petzval. The photo is now cut into layers by depth, each layer is blurred on its own, and the layers are stacked with the nearest on top. This replaces the halo fix of 0.5.5. It is on by default, so most renders change at the subject's edge. The blur shapes also turn smoothly around the frame instead of in 8 steps, which changes every render a little. The tables of the 35 mm, the 50 mm and the 35 mm Petzval are unchanged.

### Added

- **Depth layers, `RenderOptions.edge_layers`.** Values are `"auto"` (the default), `"on"` and `"off"`. It is Python only, with no command-line flag.
  - The photo is split where the depth jumps clearly: up to three times, plus up to two more for things in front of the focus. If the photo's own color shows that the subject ends a little outside the depth edge, the edge moves there, by at most 10 px at 2048 px. The hole behind a near layer is filled with the color of the nearest visible background. A small bright spot in dark surroundings is treated as a light: it is kept whole, and it is never used to fill in the hidden background. The color and the opacity of each layer are blurred with the same traced lens shapes, unmodified, and the layers are stacked.
  - The depth map decides where the layers are. Color corrects the outline, and brightness is used only to recognize small lights. The phone's cut-out of the person is not used.
  - `"off"` gives the 0.5.5 edges; add `wedge_blend="legacy"` for the full 0.5.5 render. `"on"` is strict: it raises `ValueError` together with settings that rule layers out. The low-level `render()` function keeps `"off"` as its own default.
- **`--lens petzval85`, an experimental 85 mm f/2 Petzval.** Ray-traced from the expired US patent 2,500,046, using optiland (the Fig. 2 example, scaled to 85 mm). It gives by far the largest blur of the four lenses, with discs that stay close to round across the frame. The field stays inside the patent's; the patent gives no aperture stop position, so the stop position is an assumption. The table is stored at half the pixel resolution (6.1 MB), so the lens renders up to 2713 px on the long edge from the command line and Python, and up to 2048 px in Bokeh Lab. A larger render stops with one `render:` line and exit 2; add `--downres 2048`.
- **Tables stored at half resolution.** A `--tensor` file may carry `pitch_mult`; a value of 2 marks such a table, and the renderer refuses sizes it is not correct for.

### Changed

- **One edge method everywhere.** All four lenses and all three engines use depth layers, at every size they can render. The renderer does not go back to the old method to save memory: a render that does not fit the budget stops and names a smaller `--downres`. With the 35 mm, 50 mm and 35 mm Petzval lenses, the default memory budget, now 12.5 GiB (it was 12), allows a full 24-megapixel photo on every engine. `reference` is much slower at that size and is meant for smaller ones.
- **Blur shapes turn in 64 blended directions, `RenderOptions.wedge_blend`.** Before, the frame was cut into 8 slices of 45°, and every pixel in a slice got the same turn. The jump from one slice to the next could leave faint straight lines out from the image center: horizontal, vertical and diagonal. Now there are 64 directions, 5.6° apart, and each pixel blends the results of the two nearest. This is on by default (`"linear"`) for all lenses and engines, and it costs render time. `"legacy"` gives the 8 steps back. Python only, with no command-line flag; the low-level `render()` function keeps `"legacy"` as its own default.
- **What still renders its edges the way 0.5.5 did.** A photo with no clear depth step, a photo with estimated depth, `--depth-mapping linear`, `--occlusion-compositing on`, `--bright-stamp peak`, `front_focus=False`, a table without front-of-focus shapes, the legacy `back_blend` and `box_parity` values, and any explicit `back_halo="on"` or `"off"`.
- **Things in front of the focus** are handled by the same layers. The separate front pass from 0.5.3 remains for photos without a clear depth step.
- **Render times** change with the number of layers and with the 64 blur directions. `reference` got slower. The two fast engines got faster on the sample photo (35 mm lens, Apple M4 Max, one run each; 0.5.5 first, then 0.6.0): `gpu` 10.9 s and 6.0 s at 2048 px, 55.4 s and 22.9 s at full size; `tiled` 10.7 s and 7.5 s at 2048 px, 57.1 s and 34.9 s at full size. `reference` takes 99 s at 2048 px on the kitchen photo.
- **Bokeh Lab** uses the layers too. It labels the 85 mm as experimental, estimates its memory correctly, and its progress bar no longer starts again for each layer.
- **New sample photo.** `Demo_tree_input.HEIC` and `Demo_tree_portraitmode.HEIC` replace the kitchen photo in the release and the docs. The interactive page still shows the kitchen photo.

### Speed

- **`--engine gpu` does the layer work on the Apple GPU.** The search for the background pixels that fill the hidden area, the smoothing filters and the layer weights now run there, not only the lens blur.

### Corrections

- **The `gpu` engine on extreme lights.** Since 0.5.2 the docs said that the p99.9 error of `--engine gpu` on extreme inputs is at most 7 times the reference engine's own float32 error. In our tests with the 50 mm lens and lights 16 to 100 times white it reaches about 8 times, in 0.5.5 too. The errors themselves are tiny (p99.9 about 4e-6 to 9e-6) and not visible in a picture.

### Known limits

- Loose hair that the depth map misses is blurred away with the background, and very thin straps can break up into pieces.
- A cut can run through a near object instead of around it, so its two parts are blurred as separate layers.
- The background behind the subject is guessed. If a strip of the subject was left outside the edge, the guess can copy its color, and the halo gets stronger.
- Lights right beside a near object lose energy, so they come out too dim. Where the cut misses the outline by a few pixels, a light can also stay behind as a tiny sharp dot; at full size the sample photo shows some at the sign, the fingers and the hair.
- Moving the edge needs clear contrast. An edge only about 3 px off is moved in some places and not in others, and one that lies outside the subject is never corrected.
- Sometimes no clear depth step is found, even where there is one. The edges are then rendered as in 0.5.5, halo fix included.
- On a synthetic test edge, an artificial hard depth step 3 px inside the subject comes out worse than in 0.5.5: a mean error of 11.3 against 8.9 brightness levels (35 mm) and 16.3 against 9.9 (50 mm). At 1 and 2 px they are slightly worse, too. On phone-like depth maps the layers did better, or the same where no step was found.
- The 85 mm is experimental, and its stop position is an assumption. The 0.5.5 halo fix is off for this lens, so a photo without a clear depth step can show a halo with it.
- The 0.5.4 and 0.5.4.1 known limits that are not about the subject's edge stand.

### Credits

Layered blur is earlier work by others. Blurring layers separately and compositing them goes back to Scofield (1992), using the matte algebra of Porter and Duff (1984). The full list is under "Subject edges and occlusion" in `docs/how-it-works.md`.

### Migrating to 0.6.0

| If you used | Now |
|---|---|
| The defaults | Subject edges look different, and the blur shapes turn smoothly around the frame. No flag to set. |
| Python, and you need the 0.5.5 output | `RenderOptions(edge_layers="off", wedge_blend="legacy")`. |
| `RenderOptions(back_halo="off")` | Still gives the 0.5.4.1 edges; an explicit `back_halo` value turns the layers off. Add `wedge_blend="legacy"` for the full 0.5.4.1 render. |
| `RenderOptions(back_halo="on")` | Still gives the 0.5.5 fix. Remove it to get the layers. |
| `render()` called directly | Nothing changes; its own defaults are `edge_layers="off"` and `wedge_blend="legacy"`. |
| `--lens petzval85` | New and experimental. Add `--downres 2048`. |
| Links to `Demo_input.HEIC` of the latest release | The sample is now `Demo_tree_input.HEIC`, focus `0.41 0.46`. |

## [0.5.5] — 2026-12-22

A smaller halo beside your subject. Where part of the subject sits just behind the focus point (an arm a little behind the face, for example) and the background is much farther away, the background's blur picked up the subject's edge and left a halo beside it. 0.5.5 reduces that halo. It is on by default. The three lenses and their tables are unchanged from 0.5.4.1.

### Changed

- **The halo fix, `RenderOptions.back_halo`.** Values are `"auto"` (the default), `"on"` and `"off"`. It is Python only, with no command-line flag. It has two parts: when a background layer is blurred, parts of the photo nearer to the focus no longer spill into it, and a narrow soft transition is put back at the edge, sized from the lens's own blur. `"off"` gives the 0.5.4.1 render, byte for byte with the `reference` engine. The low-level `render()` function keeps `"off"` as its own default.
- **Default renders change a little.** On the private test photo used as the regression check, 1.81% of the pixels change with the 35 mm lens and 2.59% with the 50 mm. The change is at edges with a large depth step behind the focus.
- **Where `"auto"` turns it on.** With `--engine tiled` and `--engine gpu`, for all three bundled lenses, up to full-size 24-megapixel photos. With the default `reference` engine, only when the render fits the memory budget with the fix. At 2048 px it fits. **A full-size 24-megapixel render with `reference` does not fit the default 12 GiB budget, so it runs without the fix** and prints a `note: back_halo auto -> off` line; use `--engine tiled` or a smaller `--downres` to get it. It is also off with `--occlusion-compositing on`, `back_blend="legacy"`, `front_focus=False` or a table without front-of-focus shapes; asking for `"on"` in those cases raises `ValueError`.
- **It costs time.** Full size, 35 mm lens, Apple M4 Max: `tiled` takes 1.7% to 7.4% longer (four test scenes) and `gpu` 16.5% to 19.9% longer (two scenes). `reference` at `--downres 2048` on the sample photo goes from about 40 to about 77 seconds.
- **Bokeh Lab** uses the fix too, and its memory estimate includes it.

### Known limits

- The halo is reduced, not removed. Along the lower arm on the sample photo some of it is still visible, because the depth map's edge does not follow the arm closely enough.
- The fix lowers the average edge error with all three lenses, but single spots can get worse. In composite test scenes with a known right answer, the share of pixels with a false edge rises from 0.75% to 1.26% (35 mm), 0.85% to 2.05% (50 mm) and 0.83% to 1.68% (Petzval).
- If a bright object in the background ends exactly at the subject's edge, the strip just outside the subject can look clearly worse than without the fix. From Python, `RenderOptions(back_halo="off")` restores the 0.5.4 edge.
- Where the depth changes gradually instead of in a step, the fix does not help, and up to 1.6% of the pixels in the test scenes come out slightly worse than before. At hard edges it is up to 0.41%.
- Lights on the subject's side of such a gradual edge keep their total light less exactly than before: the error grows by 1.7% (35 mm), 2.9% (Petzval) and 6.7% (50 mm).
- Fine hair can look a little heavier: in the hair test, thin strands widen from 2 to 5 px. Edges at a large depth step are about 1.5 times crisper than before.
- A faint step can remain about 4 pixels outside the subject's edge at 2048 px (about 12 at full size), where the transition ends. All three lenses can show it, the 50 mm most. On the sample photo with the 50 mm it shows only at about 400 to 500% zoom.
- All the 0.5.4 and 0.5.4.1 known limits stand.

### Migrating to 0.5.5

| If you used | Now |
|---|---|
| The defaults | The halo beside the subject is smaller. No flag to set. |
| Full-size renders with the default engine | Same as 0.5.4.1, plus a `note:` line. Add `--engine tiled` to get the fix. |
| Python, and you need the 0.5.4.1 output | `RenderOptions(back_halo="off")`. |
| `render()` called directly | Nothing changes; its own default is `back_halo="off"`. |

## [0.5.4.1] — 2026-12-19

A third lens. `--lens petzval35` is a 35 mm f/2 Petzval, ray-traced from the expired US patent 2,500,046, using optiland (the Fig. 2 example). It is the swirly lens: toward the frame edge its blur shapes are stretched into ovals along the circle around the center, more strongly than with the 35 mm. Renders with `--lens 35` and `--lens 50` are unchanged from 0.5.4.

### Added

- **`--lens petzval35`, a 35 mm f/2 Petzval.** A four-element Petzval-type design (a cemented doublet in front, then two single elements), ray-traced from the expired US patent 2,500,046, using optiland (the Fig. 2 example), at f/2 and traced in green light (550 nm) like the other two. The table has the same layout as the other two (schema 2.0): the in-focus slot, 10 traced distances behind the 0.7 m focus (0.1 to 1.379 D) and 12 in front (0.1 to 2.0 D), each 183 × 183 px, in 4.2 MB. The file is `summicron/_artifacts/psf_lenspetzval35_us2500046_fu0.4.npz`; the other two tables are byte-identical to 0.5.4. The same flag exists in the Python API (`RenderOptions(lens="petzval35")`) and in the output name (`_lenspetzval35`).
- **Two things to know about this lens.** The patent gives no aperture stop position, so the stop position is an assumption. And the field is set to about ±14.3°, past the roughly ±8 to 10° the patent gives. The trace records that about 64% of the light gets through in the corners (against 18 to 28% for the other two lenses); as for every lens, the renderer does not darken the corners. The swirl shows only subtly on the sample kitchen photo and most clearly in out-of-focus point lights near the edges. The 8 hard 45 degree boundaries of the field rotation (see "Known limits" under 0.5.4) are more visible on this lens than on the others.
- **Bokeh Lab lists the Petzval** as a third lens card with its own drawing.
- **Adding a lens is a short, checked list.** A shipped lens is now its table file plus one entry in each of three registry tables in `summicron/render/_artifacts.py`; the `--lens` choices, the wheel contents, the error text for an unknown lens and the release checks follow from the registry, and a few manual steps (a checksum line, the `--lens` help text, the lens JSON with its `lens_id`, the NOTICE credit, the GUI drawing) each have a test or release check that stays red until they are done, except the NOTICE credit, which is reviewed by hand. The build takes the lens by identity (`--lens-key`), so a new lens no longer inherits the 35 mm or 50 mm pins. `scripts/build_psf/lenses/us2500046_fig2.json` is the Petzval prescription.

### Changed

- `--lens` accepts `35`, `50` and `petzval35`. An unknown value still prints one `render:` line and exits 2, now listing all three.
- Tests and CI only: the public CI runs the FAST suite in parallel (`pytest-xdist`, pinned in the `dev` extra), and a few tests were fixed for the CI machines.

### Known limits

- The Petzval's stop position is an assumption and its field is wider than the patent's; its swirl is a property of this ray trace, not a measurement of any production lens.
- All the 0.5.4 known limits stand.

### Migrating to 0.5.4.1

| If you used | Now |
|---|---|
| `--lens 35` or `--lens 50` | Nothing changes; same renders and tables as 0.5.4. |
| `--lens petzval35` | New. Not combinable with `--tensor`, like the other lenses. |
| Code that lists the bundled lenses | Read the keys from the registry (`summicron.render._artifacts.LENS_ARTIFACTS`, an internal module whose layout may change) instead of assuming two. |
| Building your own table | Nothing changes for your own table. To build one under its own lens id, add `--lens-key ID --first-build`; the lens JSON must carry the same `lens_id` and a `half_field_deg`. See "Rebuilding the tables" in `docs/how-it-works.md`. |

## [0.5.4] — 2026-12-18

Back-of-focus transition fix. Before 0.5.4, a pixel just behind your subject stayed crisp with a halo and then switched to blur within a short distance. Now the blur grows steadily behind the focus plane. This is on by default, and every render changes.

### Changed

- **Behind-focus shapes retraced with optiland on a diopter list.** Both lenses keep the in-focus slot plus 10 traced distances behind it, now at 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2 and 1.3786 diopters behind the 0.7 m focus (about 0.753, 0.814, 0.886, 0.972, 1.077, 1.207, 1.591, 2.333, 4.375 and 20 m). In 0.5.3 the distances were spaced in meters, so the first traced blur shape sat 0.41 D from the focus with nothing between. Every node is a real trace (nothing interpolated, mirrored or copied). The far node (20 m, the 1.379 D cap) and the whole front block are byte-identical to 0.5.3, and the behind-focus box stays 183 × 183 px. The table files are a little smaller: the 35 mm from 4.7 MB to 4.2 MB, the 50 mm from 7.0 MB to 5.4 MB. The file layout is unchanged (schema 2.0) except for one new key, `back_diopters`.
- **Tent weights.** Layers are blended with weights that are straight lines in diopters on the whole list, back and front, so at most two layers overlap per pixel and the sharp copy is gone at the first blurred layer. Before, the weights were flat-topped smooth curves in meters, and the sharp copy kept weight out to about 0.7 D. `RenderOptions(back_blend="legacy")` brings the 0.5.3 weights back.
- **Odd shape box.** A scaled shape with an even side is now resampled once to the next odd side instead of being padded around the center. That removes a half-pixel shift and the seam where the behind-focus and in-front shapes meet. `RenderOptions(box_parity="legacy")` brings the 0.5.3 box back. Output sizes whose scaled shapes are under one pixel (`--downres 7`, `12`) still render.
- **Detail near the focus changes.** The in-focus zone is narrow: about 60 to 70% of the fine detail is kept 0.1 D either side of the focus. Front weights are tents too, so the detail kept 0.1 D in front of the focus is lower than in 0.5.3 (on a synthetic receding plane at 2048 px, the 35 mm lens goes from 0.95 to 0.81 of the input's fine detail and the 50 mm lens from 0.97 to 0.61).
- **The fast engines follow.** `tiled` and `gpu` stay within their 0.5.2 and 0.5.3 accuracy limits against `reference`, with no fallback. On the sample photo, a photo with content in front of focus and synthetic scenes, for both lenses, `tiled` stays within p99.9 error 1e-6 and `gpu` within 1e-5.
- `RenderOptions.back_blend` and `RenderOptions.box_parity` are Python only (no command-line flag). The low-level `render()` function keeps the 0.5.3 values as its own defaults, as it does for `front_focus`.
- A short report with before and after crops and the detail-against-distance curves is in [docs/reports/0.5.4.md](docs/reports/0.5.4.md).

- **Your own lens table: `--tensor` and `RenderOptions(tensor_path=...)` take any PSF table that passes the loader's checks**, for example one built with `scripts/build_psf/` from a lens prescription. The table must carry `efl_mm`, `pixel_pitch_um` (plus `front_pixel_pitch_um` for schema 2.0) and `corpus_ref_long_edge`, and the pitch must match the focal length within 0.1%; otherwise the render stops with one `render:` line instead of drawing bokeh at the wrong size. Tables built with `scripts/build_psf/` since 0.5.0 already qualify. A render from your own table adds `_t-<name>-<hash8>` to the output file name, and `--tensor` still cannot be combined with `--lens`. The file keys, including the new `back_diopters`, are listed in the export contract in the repository. An unknown `--lens` value now prints one `render:` line and exits 2.
- **A desktop app, Bokeh Lab.** `isummicron gui` opens a window on the real renderer: load a Portrait photo, tap the focus point and render. Install it with `pip install 'isummicron[gui]'` (adds pywebview 6.2.1). It needs macOS on Apple silicon; elsewhere, or without pywebview, `isummicron gui` prints one `gui:` line and exits 2. It renders with the fast `tiled` engine, with front-of-focus blur always on, and refuses photos without LiDAR depth.

### Known limits

- The in-focus zone is narrow, and detail just in front of the focus is lower than in 0.5.3.
- A thin object in front of the focus can have its blur cut at its own outline, because the fast engines gather the front blur only inside the object's silhouette. Planned for a later release.
- The 8 hard 45 degree boundaries of the field rotation are unchanged. Planned for a later release.
- A table built by hand is not checked for interpolated behind-focus nodes: the loader rejects an exact copy of another traced node, but not a blend of two neighbors.

### Migrating to 0.5.4

| If you used | Now |
|---|---|
| Any render | The output changes (new tables, tent weights, odd box). |
| The 0.5.3 look | Only from Python, with a 0.5.3 table through `tensor_path` and `RenderOptions(back_blend="legacy", box_parity="legacy")`. There is no command-line switch. |
| `--tensor` with a table built by 0.5.3 or earlier | Still loads. The renderer reads the distances from the file and renders with tent weights (a fixed 0.1 D snap width) and the odd box. |
| The new 0.5.4 table files in 0.5.3 or earlier | They load (the schema string is still 2.0) but render with the old weights, so they do not show the new transition. |
| Code that reads the behind-focus distances | Read them from the file (`object_distances_m`, `back_diopters`, `signed_diopters`). The grid is no longer geometric in meters. |
| Rebuilding a table with `scripts/build_psf/` | Add `--back-diopters 0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap` to the 0.5.3 build command for the 0.5.4 behind-focus list. Without it the build uses the 0.5.3 list. |

## [0.5.3.1] — 2026-12-05

### Fixed

- The public CI was cancelled by its time limit: the 0.5.3 test suite is larger and GitHub's macOS CI machines are about twice as slow as the development machine. The slowest front-of-focus tests moved to the slow set, which the CI does not run, and the CI time limit rose from 45 to 60 minutes, so the CI finishes. Tests and CI configuration only: no change to rendering, same outputs, tensors and checksums as 0.5.3.

## [0.5.3] — 2026-12-05

Front-of-focus blur. Things nearer than your subject now get their own ray-traced blur shapes, and their blur is laid over the subject behind them. This is on by default.

### Added

- **Front-of-focus shapes for both lenses.** Each bundled lens table now also holds shapes traced for objects nearer than the focus: 12 rings by 12 distances, at 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8 and 2.0 diopters in front of the 0.7 m focus (0.654 m to 0.292 m). They sit in a larger box than the behind-focus shapes: 251 × 251 px for the 35 mm and 243 × 243 px for the 50 mm, against 183 × 183 px. The behind-focus shapes are byte-identical to 0.5.2.
- **The side of focus counts.** The renderer keeps the sign of each pixel's diopter distance from the focus point. Nearer pixels use the front shapes; pixels at or behind focus use the behind-focus shapes exactly as before. This applies to depth-sensor and estimated depth. A pixel more than 2.0 D in front gets the 2.0 D shape, and the render prints a `note:` line with the fraction of front pixels that this applied to.
- **Foreground blur goes over the subject.** The front blur is spread out and laid over the sharp subject behind it, the way an out-of-focus foreground veils what is behind it, instead of stopping at its own outline. Foreground colour is kept out of the background blur, and the background hidden behind a foreground edge is filled in from nearby background.
- All three engines run the front pass. `tiled` and `gpu` stay within their 0.5.2 accuracy limits against `reference` and do not fall back to it. With `--occlusion-compositing on`, the reference engine runs and prints a `note:` line, as before.
- `RenderOptions(front_focus=...)` in the Python API, default `True`. There is no command-line flag. The low-level `render()` function keeps `front_focus=False` as its own default.
- The table build in `scripts/build_psf/` takes `--schema 2 --front-diopters LIST` to trace the front shapes, and `--self-test-front` to check that its front gates catch planted defects.

### Changed

- **Renders with content in front of the focus point change.** Without `--focus-xy`, the nearest 2% of the frame sets the focus, so that 2% is in front by definition and nearly every untapped render changes. On the sample photo at the quick-start focus (`--focus-xy 0.40 0.39`), 2.7% of the frame is in front of focus, all within 0.055 D of it, and the render changes little.
- **`--bright-stamp peak` is refused** when the front pass runs and the scene has pixels in front of focus: the peak stamp does not keep a front light's energy. The render stops with one `render:` line and exit 2. Use `--bright-stamp l1` (the default). From Python, `RenderOptions(front_focus=False)` also avoids it.
- The lens table files are now schema 2.0 and larger: the 35 mm grew from 1.2 MB to 4.7 MB, the 50 mm from 3.3 MB to 7.0 MB. The file names are unchanged.
- **Speed.** The front pass costs time, and the cost grows with the area in front of focus. Sample photo, default 35 mm lens, `reference` engine, Apple M4 Max: at `--downres 2048`, about 10 s becomes about 33 s at the quick-start focus (2.7% in front) and about 87 s with the focus on the far room (`--focus-xy 0.90 0.60`, 99.3% in front). At full size with the far-room focus, about 97 s becomes about 1200 to 1290 s. The fast engines are the way to go there: at full size, far-room focus, both lenses, `--engine tiled` took 89 to 107 s and `--engine gpu` 95 to 115 s. The fast engines were not timed at 2048 with the front pass.
- **Memory.** At full size with the front pass, every engine stays under the unchanged 12 GiB budget. With the far-room focus and the 50 mm lens the reference engine peaked at 10.5 GiB. The reference engine comes closest to the budget on the heaviest test photos but stays under it.

### Known limits of the front pass

- All front layers add together as one group, so a nearer foreground does not hide a farther one.
- With `--occlusion-compositing on`, foreground colour can leak into the background blur.

### Migrating to 0.5.3

| If you used | Now |
|---|---|
| Any render with content in front of the focus point (nearly every render without `--focus-xy`) | The output changes. From Python, `RenderOptions(front_focus=False)` gives the 0.5.2 behaviour, with front and back folded together. There is no command-line switch. |
| `--bright-stamp peak` | Refused (exit 2) on a scene with pixels in front of focus. Use `--bright-stamp l1`, the default. |
| `--tensor` with a table built by 0.5.2 or earlier (schema 1.0) | Still loads, and front and back are folded together as before. Only schema 2.0 tables get the front pass. |
| The new 0.5.3 table files in 0.5.2 or earlier | Rejected. Do not copy them into an older install. |
| Rebuilding a table with `scripts/build_psf/` | Add `--schema 2 --front-diopters 0.1,0.2,0.3,0.4,0.6,0.8,1.0,1.2,1.4,1.6,1.8,2.0` to the build command for a table with front shapes. Without it the build makes a schema 1.0 table. |

## [0.5.2.1] — 2026-11-15

### Fixed

- The FAST test suite no longer assumes that a batched FFT and a single FFT agree to the last bit. On GitHub's macOS CI machines two tests differed from the development machine by one float32 rounding step; they now compare at float rounding scale (relative 1e-6), and one of them also checks that the kernel sits at the origin of its spectrum. No change to rendering: same outputs, tensors and checksums as 0.5.2.

### Documentation

- `NOTICE` now lists MLX (MIT license, Apple Inc.), the optional dependency behind the `gpu` extra. MLX is installed from PyPI and is not bundled in the wheel.

### Packaging

- The `gpu` tests run when the environment variable `ISUMMICRON_REQUIRE_GPU` is set, instead of depending on a conda environment name.

## [0.5.2] — 2026-11-15

Speed. The default render is faster with the same output, and two opt-in engines are much faster.

### Added

- `--engine {reference,tiled,gpu}` (default `reference`), and `RenderOptions(engine=...)` in the Python API.
  - `reference` is the existing full-frame path. Its output is byte-identical to 0.5.1.
  - `tiled` is an opt-in CPU engine. It convolves in overlapping tiles with the same lens kernels as `reference` and skips tiles where a depth layer has no pixels, and runs the highlight pass only on tiles with bright pixels. On the sample photo at `--downres 2048` a render takes about 3.4 seconds instead of about 10; at full size about 14 seconds instead of about 100 (Apple M4 Max; a rough measurement, the machine was not idle).
  - `gpu` is an opt-in engine on the Apple GPU, using MLX. Install it by adding `gpu` to the extras of the install command, for example `isummicron[heic,hdr-macos,gpu]` (Apple silicon only). It uses the same tiles and lens kernels as `tiled`; on the sample photo it is about as fast as `tiled` at 2048 and a few percent faster at full size.
  - Precision. `tiled` and `gpu` are not bit-identical to `reference` and are not pinned by checksum. They are held to tolerances in linear light, measured per pixel as `e = |difference| / max(reference, 1)`, over the full frame and the field-edge ring (`radial_frac > 0.8`):
    - `tiled`: max `e` at most 1e-5, p99.9 `e` at most 1e-6, total energy within 1e-5, and after tone mapping every 8-bit value within 1 level of `reference`.
    - `gpu`: max `e` at most 1e-4, p99.9 `e` at most 1e-5, total energy within 1e-5, every 8-bit value within 1 level, PSNR at least 70 dB.
    - These hold on the sample photos and the standard test charts. Extreme stress inputs (a peak-normalised stamp on HDR, large saturated patches, lights 50 to 1000 times white, `--bright-stamp-gain` 8 and above) are held only to a relative rule: the p99.9 error against a float64 truth is at most 1.5 times (`tiled`) or 7 times (`gpu`) the reference's own float32 error. Single-pixel maxima can exceed 1e-5 there, for the reference too. A light 100,000 times white is out of scope.
    - The 4th digit of `bright_energy_ratio=` in the `bright-pass:` line can differ by 1 from `reference` when the ratio sits on a rounding boundary. `gpu` output is deterministic for a fixed batch configuration on one machine; bytes can differ across GPU families.
  - Selecting an engine that cannot run is an error with exit 2, never a silent fallback: `render: engine 'gpu' is not available: ...` when mlx or a Metal GPU is missing, and `render: engine 'tiled' is not available for ...; use --engine reference` for a kernel side above 255 (custom `--tensor` only), a non-square kernel or a non-standard pad.
  - With `--occlusion-compositing on`, both fast engines run the reference engine and print a `note: engine ... -> reference` line.
  - Peak memory: at `--downres 2048` the tiled engine is at or below the reference; at full size it is lower (about 9.0 GB for `tiled` and 9.5 GB for `gpu`, against 11 GB, on the sample photo).

### Changed

- The `reference` engine is about 1.7 to 1.9 times faster on the sample photo with occlusion compositing off, and about 1.2 times faster with it on, with byte-identical output (it skips work outside each blur shape's support and computes the radial blend once per pass). The loading, depth-smoothing, planning and tone-curve steps around the blur also run faster, with the same output. Tensor files and bench checksums are unchanged.

### Packaging

- New optional extra `gpu` (`mlx==0.32.4`, installed only on macOS with Apple silicon). Without it, `--engine gpu` stops with the error above and the `gpu`-marked tests skip.

## [0.5.1] — 2026-11-12

### Documentation

- The README now shows the sample photo next to the iPhone's own Portrait-mode image (input, iPhone Portrait, 50 mm, 35 mm); the iPhone panel is its Portrait image upscaled from 600×800.
- The interactive explainer opens in the browser at https://chuang44-tiff.github.io/iSummicron/; the Release asset `isummicron_pipeline.html` stays as a download.
- The wording about phone portrait modes is softened to what the comparison image shows: a phone's portrait mode computes its blur, and a real lens's blur spots have bright rims and turn into eggs and cat's eyes toward the frame edge.

No code or output changes; same tensors and pins as 0.5.0.

## [0.5.0] — 2026-11-12

### Breaking

- **The bundled PSF tensor is replaced.** The wheel now ships two ray-traced tensors built with optiland (PyPI package `optiland`): `psf_lens35_us3006249_fu0.4.npz` (default; a 35 mm f/2 ray-traced from the expired US patent 3,006,249, Example II) and `psf_lens50_doublegauss_fu0.4.npz` (a 50 mm f/2 double-Gauss from the optiland sample prescription). The previous bundled tensor is gone. **All render output changes.**
- `--kernel-family` (any value), `--lens-aperture-mm` (any value, including the presets `35/2`, `50/2` and `apple`) and `--psf-norm` (any value) are removed. They fail with exit 2 and a one-line error that points to this note. The run-time synthetic disc family they selected is gone.
- `RenderOptions(kernel_family=..., lens_aperture_mm=..., psf_norm=...)` raises `TypeError`; use `lens=`. `RenderOptions.canonical_bench(old_look=...)` is removed.
- The auto depth gain under `--depth-mapping diopter` is now a fixed 1.0 (physical), and `--bright-stamp auto` is now `l1` (gain 2.0), including monocular inputs. The 0.4 data-dependent auto gain is not reproducible; the nearest flags are `--bright-stamp peak --depth-gain N`.

### Added

- `--lens {35,50}` (default `35`) selects the bundled tensor. `--lens` and `--tensor` are mutually exclusive.
- `--tensor PATH` takes a tensor built with the new reproducible build in `scripts/build_psf/` (environment: `environment-optiland.yml`; run it with `conda run -n optiland python scripts/build_psf/build_raytrace_tensor.py --help`). optiland is used offline only; the render path never imports it.
- The two lens prescriptions as JSON in `scripts/build_psf/lenses/` and the field-dependent PSF tracing gates in `scripts/build_psf/_gates.py`.

### Migrating to 0.5.0

| If you used | Now |
|---|---|
| `--kernel-family` (any value, or no flag) | Remove the flag. The default is `--lens 35`. |
| `--lens-aperture-mm MM` or a preset (`35/2`, `50/2`, `apple`) | Removed. The two lenses are fixed ray-traced designs; pick `--lens 35` or `--lens 50`. |
| `--tensor` pointing at the old bundled tensor file | Fails with "tensor not found". Drop the flag, or build a tensor with `scripts/build_psf/`. A copy of the old tensor kept at another path may still load, but it is not supported. |
| `--psf-norm l1` / `--psf-norm peak` | Removed (L1 is the only normalisation; `peak` rendered dark with a halo). Any use exits 2 with one line pointing here. `RenderOptions(psf_norm=...)` and `render(psf_norm=...)` raise `TypeError`. Just drop the flag. |
| `--bright-stamp auto` | Now `l1` (gain 2.0). For the old peak stamp pass `--bright-stamp peak`. |
| `--depth-gain auto` (diopter) | Now 1.0. Pass `--depth-gain N` for another value. |
| `RenderOptions(kernel_family=..., lens_aperture_mm=...)` | `RenderOptions(lens="35"|"50")`. |
| The old synthetic cache `~/Library/Caches/isummicron/synth` | Safe to delete. `ISUMMICRON_CACHE_DIR` is no longer read. |

- Pre-0.5.0 pins and renders no longer reproduce; the pins are re-taken on the new tensors.
- Images without a LiDAR depth image use monocular depth with linear mapping. Results with the new tensors on such images are unvalidated in 0.5.0.

### Notes

- Occlusion compositing stays off by default: even with real-lens blur it only changes a hairline along the subject's outline and is not visible at normal viewing, while costing about 30–60% more render time (1.3–1.6×); guided depth and the in-focus snap already keep subject edges clean. Use `--occlusion-compositing on` for scenes with very bright light directly behind the subject's outline.
- The README and `docs/` are rewritten around the new lenses, with a new `docs/how-it-works.md`. The figures and an interactive page, `isummicron_pipeline.html`, are attached to the release.

## [0.4.0] — 2026-11-12

### Changed

- **Default look changed.** The defaults now use guided depth refinement (`--depth-guided`), reciprocal-depth (diopter) mapping (`--depth-mapping`), input-LUT tone and white balance (`--tonemap input-lut`), and `--hdr-source auto` (HDR gain map when the loader and the data are present, otherwise SDR with a note). Renders differ from earlier versions. The previous look stays reachable with `--depth-guided off --depth-mapping linear --tonemap ci --bright-pass-thresh 1.0` (plus `--depth-scale 10`).
- `--depth-source` now defaults to `auto`: LiDAR when the HEIC carries a depth image, otherwise monocular depth with a note (it was `lidar`, which errors without a depth image). Pass `--depth-source lidar` for the strict behaviour.

### Added

- Experimental flags `--kernel-family {codev,synthetic}`, `--lens-aperture-mm`, `--bright-stamp` and `--bright-stamp-gain` (synthetic defocus-disc kernel family, run-time cache). These are experimental and may change or be removed in a later release. The default output is unchanged.

## [0.3.0] — 2026-11-12

### Breaking

- `--dof-m` is removed from the CLI.
- The Python `render()` function now requires the keyword-only argument `depth_m=`. The kwargs `defocus_map`, `n_bins`, `layered_gather`, `r_blend_strength` and `radial_blend_mode` are removed.
- `RenderOptions` validates its fields in `__post_init__`: a bad value raises `ValueError` at construction time.

### Output change

- The in-focus kernel is now an exact single-pixel delta, unconditionally. Previously the render-time cubic zoom smeared it at reduced resolutions. **Renders are therefore not bit-identical to 0.2.0.** The shipped PSF tensor itself is unchanged (md5 `e6f50154…`).

### Changed

- The `--out-dir` default is now `./runs/render` under the current directory (it was a directory inside the installed package).
- The default depth-slab batch size is 1 (was 4), which lowers peak RAM.
- The memory guard's estimate is now structural and conservative: about 9.4 GiB at native iPhone resolution, under the 12 GiB default. The measured footprint is about 5.4 GB, down from 7.0 GB. The 12 GiB budget can be overridden with `ISUMMICRON_MAX_BYTES=<bytes>`. Guard messages now say what to change.
- `ISUMMICRON_DEBUG=1` prints a full traceback for CLI errors.
- `isummicron render` and `python -m summicron.render.convolve` share one argument parser and report identical one-line errors.
- The `hdr-macos` extra lists only `pyobjc-framework-Quartz` (it re-exports Core Image).
- The `depth` extra is bounded: `torch>=2.4,<3`, `transformers>=4.45,<6`.

### Added

- `--occlusion-compositing {off,on}` (default `off`): a premultiplied OVER compositor that removes milky halos at depth silhouettes. It survives infinite depth values; with `--psf-norm peak` it falls back to off with a warning.
- `--hdr-source macos` works on macOS 27.2 with pyobjc 12.2.
- The test suite, the `summicron/eval` metrics and the `summicron/tools` anchor picker now ship in the repository.
- A GitHub Actions workflow runs the FAST test suite on pushes to `main`, on pull requests and on manual runs.
- `docs/` (usage guide, CLI reference, Python API, troubleshooting, FAQ) and `scripts/gen_cli_reference.py`, which generates the CLI reference from the real argument definitions.
- The README now has a before/after gallery and a section on picking a focus point.
- `NOTICE`, and `LICENSE` / `NOTICE` inside the wheel metadata.

### Documentation

- The README now states the lens correctly: a generic ~100 mm f/2 double-Gauss (CODE V sample design `ag_dblgauss`), kernels 183×183 (not 50 mm and 47×47). This corrects the text only; the tensor file is the same as in 0.2.0.
- Trademark disclaimer and prior-art citation (Lin et al.) added.


## [0.2.0] — 2026-05-06

### Added

- `--slab-batch-size N` CLI flag — process depth slabs in serial batches; lower N = lower peak RAM, no speed cost. Default 4. Pass `D_total` to collapse to all-at-once (legacy single-batch behavior).
- Image-FFT hoist inside the renderer: per-channel `rfft2` of the padded image buffers is computed once per render and reused across every slab × radial-bin × angular-wedge inner-loop iteration. Cuts FFT work by ~3×.
- Parallel pocketfft via `scipy.fft.set_workers(-1)` wrapping the inner-loop FFTs. Scales smoothly across Apple Silicon P+E core asymmetry; sustained-workload tests show no thermal throttling.

### Changed

- Streaming holes-fill replaces the `(D, H, W, 3)` per-slab output buffers with a running `(H, W, 3)` `best_d_color` + `(H, W) int32 best_d_dist` argmin updated per batch. Bit-exact to the prior global-argmin path; saves ~1× `(D, H, W, 3)` of working memory at peak.
- `_estimate_peak_bytes` formula updated from `D × H × W × 4 × 8` (pre-batching envelope) to `min(_SLAB_BATCH_SIZE, D) × H × W × 4 × 8 + 2 × H × W × 4 × 4` (post-batching). Native iPhone resolution (5712×4284) projects 8.6 GB → 3.9 GB; previously cap-blocked, now feasible.
- README focuses on the canonical workflow: Portrait HEIC + `--focus-xy` + `--hdr-source macos`. Secondary use cases (monocular depth, K11 shadow-match, custom tensors) documented under `--help`.

### Performance

Canonical bench (M-series 12-core, 18 GB RAM):

| Resolution | 0.1.0 wall | 0.2.0 wall | speedup |
| --- | ---: | ---: | ---: |
| `--downres 2048` (iteration) | 231 s (3 min 51 s) | **63 s (1 min 3 s)** | **3.65×** |
| native 5712×4284 | cap-blocked (8 GB rejection) | **486 s (8 min 6 s)** | newly-feasible |

JPG output is bit-exact at md5 level across 0.1.0 ↔ 0.2.0 on the canonical bench (so the speedup is pure compute reorganization, not a quality compromise).

## [0.1.0] — 2026-05-04

### Added

- Initial public release.
- `isummicron render` console script.
- Spatially-varying convolution path: `(R=12, D=11, kH=47, kW=47)` 4D PSF tensor per pixel + 8 angular wedges.
- Wheel-shipped simulated double-gauss 50mm f/2 PSF tensor (`summicron/_artifacts/codev_render_v1.npz`).
- LiDAR depth extraction from iPhone Portrait HEIC auxiliary image.
- Monocular depth fallback via Depth Anything V2 (`--depth-source monocular`).
- macOS HDR tonemap via Apple Core Image (`--hdr-source macos`).
- Tap-to-focus via `--focus-xy X Y` (normalized image coordinates).
- Bring-your-own-tensor format documented in README.
- Memory guard rejects pathological renders with actionable `--downres N` suggestion.

[0.6.2]: https://github.com/chuang44-tiff/iSummicron/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/chuang44-tiff/iSummicron/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/chuang44-tiff/iSummicron/compare/v0.5.5...v0.6.0
[0.5.5]: https://github.com/chuang44-tiff/iSummicron/compare/v0.5.4.1...v0.5.5
[0.5.4.1]: https://github.com/chuang44-tiff/iSummicron/compare/v0.5.4...v0.5.4.1
[0.5.4]: https://github.com/chuang44-tiff/iSummicron/compare/v0.5.3.1...v0.5.4
[0.5.3.1]: https://github.com/chuang44-tiff/iSummicron/compare/v0.5.3...v0.5.3.1
[0.5.3]: https://github.com/chuang44-tiff/iSummicron/compare/v0.5.2.1...v0.5.3
[0.5.2.1]: https://github.com/chuang44-tiff/iSummicron/compare/v0.5.2...v0.5.2.1
[0.5.2]: https://github.com/chuang44-tiff/iSummicron/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/chuang44-tiff/iSummicron/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/chuang44-tiff/iSummicron/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/chuang44-tiff/iSummicron/releases/tag/v0.4.0
[0.3.0]: https://github.com/chuang44-tiff/iSummicron/releases/tag/v0.3.0
[0.2.0]: https://github.com/chuang44-tiff/iSummicron/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/chuang44-tiff/iSummicron/releases/tag/v0.1.0
