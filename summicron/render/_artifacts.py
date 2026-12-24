"""Wheel-shipped tensor artifact resolver, and the checklist for adding a shipped lens.

Ray-traced PSF tensors are bundled inside the wheel at ``summicron/_artifacts/``.
Today four lenses ship: ``"35"`` (35 mm f/2, from the expired US patent 3,006,249,
Example II; the default), ``"50"`` (50 mm f/2 double-Gauss, optiland sample
objective) and ``"petzval35"`` (35 mm f/2 Petzval, ray-traced from the expired US
patent 2,500,046) and ``"petzval85"`` (85 mm f/2 Petzval from the same patent, a
coarse-pitch build, refused above 2713 px long edge), all built by ``scripts/build_psf``. `default_tensor_path()` resolves a lens key to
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
* M2 (publication session): one reviewed line in ``privacy_gate.LENS_NPZ``,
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
  ``scripts/build_psf/lenses/``. Gate: release check F5 (``release_checks.py
  lens-jsons`` selects the shipped JSONs).
* M5 (publication session): the NOTICE credit. No automated gate (legal text).
* M6 (GUI session): the per-lens GUI icon ``summicron/gui/web/lenses/lens<key>.svg``.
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
    "petzval35": "psf_lenspetzval35_us2500046_fu0.4.npz",
    "petzval85": "psf_lenspetzval85_us2500046_fu0.4.npz",
}
DEFAULT_LENS = "35"

# Literal file name of the default artifact (read by the release privacy gate).
_ARTIFACT_NAME = "psf_lens35_us3006249_fu0.4.npz"

# sha256 of the float32 ``kernels`` array (``kernels.tobytes()``) of each
# shipped artifact: ties the artifact to the ``scripts/build_psf`` build.
KERNELS_SHA256: dict[str, str] = {
    "35": "845f39137280fab1a4f3bdf50cb4033d84c3ecdbb965540e27f752ab5ba4bd84",
    "50": "3de1385cb1e6f02efb800082994b8afc93f7e573c8ee984a8e0401e502909046",
    "petzval35": "829d60e8d441e46d3515a3516653293f68f471144b458abb3134dff8e3bc21e8",
    "petzval85": "fae5dfa1ca7469476d8f43c0714f22b7242c29125cab5a1a3be5d9dae763f492",
}

# sha256 of the float32 ``kernels_front`` array of each shipped schema-2.0
# artifact (the signed front block, layout L-sep).
KERNELS_FRONT_SHA256: dict[str, str] = {
    "35": "18ea0003b121f1a74c5ab7aa27978672ba6ebc0aa36809e4708603de79300636",
    "50": "69d557f0953cc130b6ac84c67aad2dee46c94889269db37c1f566dd6a6316c96",
    "petzval35": "ba1807f92735eaa34e572e5e60efacbb677fb3e648d2a9f14373fe4cfc403783",
    "petzval85": "318e90e6c355abfd5fdbc32aad096b23ed61aab16ca7ab3977c0afbceb04d436",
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

