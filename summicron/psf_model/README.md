# summicron/psf_model/ -- ray-traced PSFs -> render tensor

The render tensor is built offline with optiland (PyPI package `optiland`)
by `scripts/build_psf/` (see `environment-optiland.yml`). This package holds only
the run-time-safe helpers that describe and assemble that tensor.

## Files

| File | Purpose |
|------|---------|
| `ray_kernel.py` | Tensor schema constants (object distances, radial edges, focus distance) and `assemble_tensor`, which packs traced per-(radius, distance) PSFs into the `(R=12, D=11, H, W)` render tensor with the single-pixel delta at `kernels[r, 0]`. Schema 2.0 (0.5.3) adds `assemble_front_block` (the front-of-focus block), `validate_v2` (numpy-only checks of the whole file) and `signed_view` (the signed index map over the back and front blocks). |

## Shipped tensors

Three tensors ship in `../_artifacts/` (selected with `--lens 35|50|petzval85`):

- `psf_lens35_us3006249_fu0.4.npz` -- 35 mm f/2, ray-traced from the expired
  US patent 3,006,249, Example II, using optiland (default).
- `psf_lens50_doublegauss_fu0.4.npz` -- 50 mm f/2 double-Gauss from the optiland sample prescription.
- `psf_lenspetzval85_us2500046_fu0.4.npz` -- 85 mm f/2 Petzval, ray-traced from the expired
  US patent 2,500,046, Fig. 2 (experimental), over the full field of the 36 x 24 mm format. A coarse build (`pitch_mult` 2, `corpus_ref_long_edge` 2856): refused
  above 2713 px long edge.

All are schema 2.0: the back block `(12, 11, 183, 183)` (the focus delta plus 10 traced nodes at 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2 and 1.3786 D behind the 0.7 m focus, stored as `back_diopters`, with `object_distances_m` 0.7, 0.7527, 0.8140, 0.8861, 0.9722, 1.0769, 1.2069, 1.5909, 2.3333, 4.375, 20.0 m) plus a front block `kernels_front` `(12, 12, Hf, Hf)` with 12 traced nodes at 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8 and 2.0 diopters in front of the focus (Hf = 251 for lens 35, 243 for lens 50, 223 for petzval85). The files are about 4.2, 5.4 and 6.1 MB. `kernels_sha256` and `kernels_front_sha256` are stored in each file.

Rebuild: `scripts/build_psf/build_raytrace_tensor.py` (the module docstring lists the exact command per lens). The v1 command, unchanged, still builds a schema 1.0 file. For the shipped schema 2.0 file, add the front flags (and, for the 0.5.4 back grid, `--back-diopters 0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap`, where `cap` is the 20 m far end, 1.3786 D) to the same command (lens 35 shown; for lens 50 keep its environment variables and `--patent-lens`):

```bash
conda run -n optiland python scripts/build_psf/build_raytrace_tensor.py \
    --patent-lens scripts/build_psf/lenses/us3006249_ex2.json \
    --fu 0.4 --rays-grid 1600 --seed 24 \
    --schema 2 --front-diopters 0.1,0.2,0.3,0.4,0.6,0.8,1.0,1.2,1.4,1.6,1.8,2.0 \
    --back-diopters 0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap \
    --self-test-front \
    --gt-python "conda run -n isummicron python" \
    --out <DIR>/psf_lens35_us3006249_fu0.4.npz
```

The front diopters must be positive and strictly increasing. Without `--back-diopters` the build checks the back block against the v1 hash (it must not change); with a custom back list that byte pin does not apply (reported N/A) and the far node and the front block are checked byte for byte against the 0.5.3 files instead. It then runs the front gates and, with `--self-test-front`, plants known defects to prove the gates catch them. The shipped files were built with grid 1600, seed 24 and optiland 0.6.3.

## Shelved measured-PSF pipeline

The measured-PSF modules (build / cherry / tensor4d / viz) and the
`harvest*` / `psf_extract` packages were removed from `main` in SHIP-3.
They are not part of this distribution.

## Related

- `../render/` -- consumes the tensor
- `../_artifacts/` -- where the wheel-shipped `.npz` tensors live
