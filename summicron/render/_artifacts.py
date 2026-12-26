"""Wheel-shipped tensor artifact resolver, and the checklist for adding a shipped lens.

Ray-traced PSF tensors are bundled inside the wheel at ``summicron/_artifacts/``.
Today three lenses ship: ``"35"`` (35 mm f/2, from the expired US patent 3,006,249,
Example II; the default), ``"50"`` (50 mm f/2 double-Gauss, optiland sample
objective) and ``"petzval85"`` (85 mm f/2 Petzval, ray-traced from the expired US
patent 2,500,046, a coarse-pitch build, refused above 2713 px long edge), all built by ``scripts/build_psf``. `default_tensor_path()` resolves a lens key to
the bundled file via ``importlib.resources``; a missing artifact (mis-built
wheel) raises a typed :class:`FileNotFoundError` with an actionable reinstall
message.

Adding a shipped lens
---------------------

Name rule: the file is ``summicron/_artifacts/psf_lens{key}_*.npz``. A key
matches ``^[a-z][a-z0-9_]*$`` (digit-first only for the legacy ``35`` and
``50``); ``custom`` and ``default`` are reserved; no name may start with
another key's ``psf_lens{other}_`` prefix.

The three entries, in the tables below (the names are read by the builder, the
release gates and the GUI, so they do not change): ``LENS_ARTIFACTS``,
``KERNELS_SHA256`` and ``KERNELS_FRONT_SHA256``. Everything else is derived from
them or from the npz: the wheel contents (a glob in ``pyproject.toml``), the
``--lens`` metavar and the "unknown lens" text, the release stage and wheel
sets, the builder's shipped-key set, the schema, box and scale checks.

Manual steps, each enforced by a test that stays red until it is done:

* M1 (lens author): one ``_bench.EXTRA_ARTIFACT_MD5["<npz name>"]`` line, the
  whole-file md5. Test: ``tests/unit/test_artifact_provenance.py::test_file_md5``.
  (``35``/``50`` use ``_bench.TENSOR_MD5`` / ``TENSOR_MD5_50``.)
* M2 (release step): one reviewed line in ``privacy_gate.LENS_NPZ``,
  ``{rel: (None, md5)}``, equal to M1. Gate: ``privacy_gate`` P1 and the
  ``release_checks`` G-npz checks.
  ``privacy_gate`` only cross-checks the ``EXTRA_ARTIFACT_MD5`` line when it is
  present; the M1 requirement itself is enforced by
  ``release_checks.lens_layout_problems`` (``ledger_bench_md5``) and
  ``tests/unit/test_artifact_provenance.py``, so the two gates together fail
  closed.
* M3 (lens author): the ``--lens`` help prose in ``_render_args.py`` and
  ``gen_cli_reference.DESCRIPTIONS["lens"]``, then regenerate
  ``release/public-overlay/docs/cli-reference.md``. Tests:
  ``test_s39b_registry_contract.py::test_help_covers_keys`` and
  ``::test_descriptions_cover_keys``, ``test_public_docs.py::test_t5_*``.
* M4 (lens author): the lens JSON with ``"lens_id": "<key>"`` in
  ``scripts/build_psf/lenses/``. Gate: a release check (``release_checks.py
  lens-jsons`` selects the shipped JSONs).
  Full field: the lens is traced over the whole field
  of the photo format it is made for, ``half_field_deg`` = atan(half diagonal /
  focal length); full frame: atan(21.633 mm / focal length), even past the
  design's own field. Another format states ``"format_half_diagonal_mm"`` in
  the JSON. Test: ``tests/unit/test_s51_full_field.py`` (0.05 deg; only the
  lenses listed there, shipped before the rule, fall short).
* M5 (release step): the NOTICE credit. No automated gate (legal text).
* M6 (GUI): the per-lens GUI icon ``summicron/gui/web/lenses/lens<key>.svg``.
  Test: ``tests/unit/test_s36_gui_lens_layout.py::test_page_maps_every_lens_id_to_an_existing_svg``.
  Two GUI generators list the lenses by hand and need the new key too:
  ``scripts/s36/make_lens_layouts.py`` (``LENSES``) and
  ``scripts/s36/make_mock_assets.py`` (``LENSES``).

Optional: a bench render pin in ``_bench.py``; never required.
"""
from __future__ import annotations

from importlib import resources
from pathlib import Path

LENS_ARTIFACTS: dict[str, str] = {
    "35": "psf_lens35_us3006249_fu0.4.npz",
    "50": "psf_lens50_doublegauss_fu0.4.npz",
    "petzval85": "psf_lenspetzval85_us2500046_fu0.4.npz",
}
DEFAULT_LENS = "35"

# Lenses that used to ship, old key -> the lens to use instead (one line per removal).
# Naming one is refused with :func:`removed_lens_message`, ahead of "unknown lens".
REMOVED_LENSES: dict[str, str] = {
    "petzval35": "petzval85",
}


def removed_lens_message(lens: object) -> str | None:
    """The one refusal line for a removed lens key, else None."""
    if not isinstance(lens, str) or lens not in REMOVED_LENSES:
        return None
    return (f"--lens {lens} was removed; use {REMOVED_LENSES[lens]}, or pass the {lens} "
            "tensor file from an older release with --tensor")

# Literal file name of the default artifact (read by the release privacy gate).
_ARTIFACT_NAME = "psf_lens35_us3006249_fu0.4.npz"

# sha256 of the float32 ``kernels`` array (``kernels.tobytes()``) of each
# shipped artifact: ties the artifact to the ``scripts/build_psf`` build.
KERNELS_SHA256: dict[str, str] = {
    "35": "845f39137280fab1a4f3bdf50cb4033d84c3ecdbb965540e27f752ab5ba4bd84",
    "50": "3de1385cb1e6f02efb800082994b8afc93f7e573c8ee984a8e0401e502909046",
    "petzval85": "99b21142168395de2a789a38398caf2243f5fc2c3e7cc7b9ce2e94225d9af302",
}

# sha256 of the float32 ``kernels_front`` array of each shipped schema-2.0
# artifact (the signed front block, layout L-sep).
KERNELS_FRONT_SHA256: dict[str, str] = {
    "35": "18ea0003b121f1a74c5ab7aa27978672ba6ebc0aa36809e4708603de79300636",
    "50": "69d557f0953cc130b6ac84c67aad2dee46c94889269db37c1f566dd6a6316c96",
    "petzval85": "27affd75e43448d1e5f91a3f90137886ceaa1c30decaef4b79bf72676c45eced",
}


def default_tensor_path(lens: str = DEFAULT_LENS) -> Path:
    """Return the filesystem path to the wheel-shipped tensor for ``lens``.

    Raises
    ------
    ValueError
        If ``lens`` is not a key of :data:`LENS_ARTIFACTS`.
    FileNotFoundError
        If the artifact is not present on the importable
        ``summicron._artifacts`` package (a wheel built without the
        ``_artifacts`` npz files, or a working tree missing the file).
        Message includes a "reinstall" action.
    """
    if removed_lens_message(lens):
        raise ValueError(removed_lens_message(lens))
    if lens not in LENS_ARTIFACTS:
        raise ValueError(
            f"unknown lens {lens!r}; choose one of {sorted(LENS_ARTIFACTS)}"
        )
    name = LENS_ARTIFACTS[lens]
    try:
        ref = resources.files("summicron._artifacts") / name
    except ModuleNotFoundError as e:
        raise FileNotFoundError(
            "summicron._artifacts package missing; reinstall isummicron "
            "(`pip install --force-reinstall isummicron`)."
        ) from e

    # ``resources.files`` returns a Traversable; for filesystem packages this
    # is a real Path. ``.is_file()`` works on every Traversable.
    if not ref.is_file():
        raise FileNotFoundError(
            f"Tensor artifact `{name}` is missing from the installed "
            f"`summicron._artifacts` package; reinstall isummicron "
            f"(`pip install --force-reinstall isummicron`)."
        )
    return Path(str(ref))

