"""s37 tier D adversarial lens "flip" (locked-spec-s37-flip.md §5, §1, §4 P2/P3).

What the REPIN commit must deliver, attacked from the outside:

* POST-REPIN (skip until the shipped lens 35 artifact IS the accepted v3clean
  file, md5 ``331947ba3f65b4b0d10c74bfd2fca53b``; never an xfail):
  - a plain ``RenderOptions`` render equals the explicit one
    (``back_blend="tent"``, ``box_parity="odd"``) on both lenses, pixels (linear
    and u8) and progress lines, and both legacy switches stay reachable and
    DIFFER from the default (negative controls, so the equality is not vacuous);
  - a v2 and a v1 ``--tensor`` file render under the RULED path after the flip:
    tent with the fixed 0.10 D knee plus odd (R11.5 O-4a/b, Skeptic #13), not
    legacy, through the real CLI flag and through the API;
  - the shipped artifact md5s, npz sha256s and stored kernel shas equal the
    literals copied from the committed ``tensors-v3-manifest.json`` (v3clean,
    never the spike), and the ``_artifacts`` / ``_bench`` pins equal them;
  - the CLI and ``canonical_bench`` reach the flipped defaults.
* ALWAYS (hold before and after REPIN): ``render()`` keeps ``"legacy"``
  defaults (R11.5 O-7b; the engine entry points are covered by
  test_s37_engine_{tiled,gpu}.py); no ``--back-blend`` / ``--box-parity``
  / ``--wedge-blend`` CLI option (Q8: API-only); the CLI argument surface and the
  0.5.0 tombstones are unchanged from 3bf0b0b; ``wedge_blend`` (P9, s44) is
  API-only and absent from the CLI and the GUI; ``N_ANG`` stays 8.

Self-contained: synthetic PNG scenes and synthetic v1/v2 tensors are built in
``tmp_path``; only ``summicron.depth.estimate.extract_lidar_depth`` is patched
(the s35 FIXED SYNTHETIC ENTRY). The skip predicate reads only the shipped
package bytes (the manifest lives under ``doc/``, which the public tree drops).
No cross-FFT bit-identity is asserted: every pixel comparison is same-engine,
same-size reference renders in one process.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import inspect
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from summicron.psf_model import ray_kernel as rk
from summicron.render import _artifacts as art
from summicron.render import _bench as bench
from summicron.render import _render_args
from summicron.render import convolve as cv
from summicron.render.api import RenderOptions, render_image
from tests.fixtures.synthetic_tensor_v2 import (
    write_synthetic_tensor_v1,
    write_synthetic_tensor_v2,
)

# ---------------------------------------------------------------------------
# literals (copied from doc/plan/phase2/section37_back-retrace-054/tensors-v3-manifest.json)
# ---------------------------------------------------------------------------

V3 = {
    "35": {
        "file": "psf_lens35_us3006249_fu0.4.npz",
        "md5": "331947ba3f65b4b0d10c74bfd2fca53b",
        "npz_sha256": "5787357506dc2d9d48d3d71137aa386d7612d75fd21872808b6afe648c620007",
        "kernels_sha256": "845f39137280fab1a4f3bdf50cb4033d84c3ecdbb965540e27f752ab5ba4bd84",
        "kernels_front_sha256": "18ea0003b121f1a74c5ab7aa27978672ba6ebc0aa36809e4708603de79300636",
        "bytes": 4215112,
    },
    "50": {
        "file": "psf_lens50_doublegauss_fu0.4.npz",
        "md5": "a05163557c4b51a1253b0b0b714e66f0",
        "npz_sha256": "490fc660cf496d4cf3feaf0f86c93febef56d69a8345555750b609eca3c9588f",
        "kernels_sha256": "3de1385cb1e6f02efb800082994b8afc93f7e573c8ee984a8e0401e502909046",
        "kernels_front_sha256": "69d557f0953cc130b6ac84c67aad2dee46c94889269db37c1f566dd6a6316c96",
        "bytes": 5378530,
    },
}
# The superseded spike (same kernel shas as v3clean): must never ship.
SPIKE_MD5 = {"809337e3ad6bcafe86c67f6c3b1947ea", "24384a7e347ef37d3e447d73d86382f2"}
# The 0.5.3 shipped values: must be gone after REPIN.
OLD_TENSOR_MD5 = {"7c7eb26a3986a1e8979c942acff5b253", "bd1ba69a50afb4b7a88c06314ed242d3"}
OLD_KERNELS_SHA256 = {
    "827a4473fa5858ac98051c88e050a797601a35a530decd9472187d5fd2b89629",
    "3ee0545c80784b007fc480f722cf87cd037ccdbeb54ce228f71762f9db778308",
}
FOCUS = 0.7
# R1: 10 traced back nodes behind the 0.7 m focus, last = the 20 m cap.
R1_BACK_DD = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.0 / FOCUS - 1.0 / 20.0])
R1_OD = np.concatenate(([FOCUS], 1.0 / (1.0 / FOCUS - R1_BACK_DD)))

# The CLI argument surface at 3bf0b0b (summicron/render/_render_args.py).
BASE_OPTION_STRINGS = frozenset({
    "--bright-pass-floor", "--bright-pass-norm-pct", "--bright-pass-region-size",
    "--bright-pass-thresh", "--bright-stamp", "--bright-stamp-gain", "--depth-gain",
    "--depth-guided", "--depth-mapping", "--depth-scale", "--depth-source", "--downres",
    "--engine", "--focus-target-m", "--focus-xy", "--hdr-source", "--help", "--image",
    "--kernel-family", "--lens", "--lens-aperture-mm", "--occlusion-compositing",
    "--out-dir", "--output", "--psf-norm", "--shadow-band-hi", "--shadow-match-max-gain",
    "--shadow-match-mode", "--shadow-match-strength", "--slab-batch-size", "--tensor",
    "--tonemap", "-h",
})
# sha256 of the json dump of every action's (option_strings, dest, repr(default),
# choices, help-or-SUPPRESS) at 3bf0b0b (help text is unformatted, so the digest
# does not depend on the terminal width).
BASE_LENS_HELP = (
    "35 = 35 mm f/2 ray-traced from the expired US patent 3,006,249, "
    "Example II (default); 50 = 50 mm f/2 double-Gauss (optiland "
    "sample). Both ray-traced with optiland."
)
BASE_ACTIONS_SHA256 = "70220b3b7aae387f0877348adf9d7d6d64d3210d50ccff5492119d3a3cabad84"


def _md5(p: Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def _sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _repin_landed() -> bool:
    p = art.default_tensor_path("35")
    return p.is_file() and _md5(p) == V3["35"]["md5"]


post_repin = pytest.mark.skipif(
    not _repin_landed(),
    reason="pre-REPIN: shipped lens 35 artifact is not the v3clean file 331947ba "
           "(these tests go green at the s37 REPIN commit)",
)

# ---------------------------------------------------------------------------
# synthetic scene through the FIXED SYNTHETIC ENTRY
# ---------------------------------------------------------------------------

H_IMG, W_IMG = 192, 256          # long edge 256: back box 183 -> Z = 8 (even)
ANCHOR_M = 1.0


def _scene(tmp_path: Path):
    """Textured PNG with corner/edge point lights and a depth ramp from about
    +0.6 D in front of the tap anchor to far behind it (both front and back
    nodes engage; the tap at the centre sits on the anchor)."""
    rng = np.random.default_rng(37)
    img = rng.uniform(30, 160, (H_IMG, W_IMG, 3))
    for (y, x) in [(6, 6), (6, W_IMG - 7), (H_IMG - 7, 6), (H_IMG - 7, W_IMG - 7),
                   (H_IMG // 2, 5), (H_IMG // 2, W_IMG - 6), (5, W_IMG // 2),
                   (H_IMG - 6, W_IMG // 2)]:
        img[y - 1:y + 2, x - 1:x + 2] = 255
    p = tmp_path / "scene.png"
    Image.fromarray(img.astype(np.uint8), "RGB").save(p)
    # signed diopter offset vs the anchor: +0.6 D (in front) at the left edge,
    # -1.2 D (behind) at the right edge; 1/z = 1/anchor + dd.
    dd = np.linspace(0.6, -0.9, W_IMG)[None, :] * np.ones((H_IMG, 1))
    depth = (1.0 / (1.0 / ANCHOR_M + dd)).astype(np.float32)
    depth[:, -W_IMG // 6:] = 25.0       # far background past the back cap
    depth[H_IMG // 2 - 4:H_IMG // 2 + 4, W_IMG // 2 - 4:W_IMG // 2 + 4] = ANCHOR_M
    return p, depth


def _patch_depth(monkeypatch, depth):
    from summicron.depth import estimate as est

    monkeypatch.setattr(est, "extract_lidar_depth",
                        lambda p, target_hw=None, **kw: depth.copy())
    # s42: the tent/odd switches and knee lines checked here belong to the path
    # without edge layers, which the default takes when no depth step is found.
    from summicron.render import _layers
    monkeypatch.setattr(_layers, "find_cuts", lambda D, *a, **k: [])


SCENE_KW = dict(
    focus_xy=(0.5, 0.5), depth_source="lidar", depth_guided="off",
    depth_mapping="diopter", depth_gain=1.0, hdr_source="none", tonemap="ci",
    save=False, return_linear=True,
)


def _render(opts):
    msgs: list[str] = []
    res = render_image(opts, on_progress=msgs.append)
    return np.asarray(res.output_linear), np.asarray(res.output_u8), msgs


def _same(a, b) -> bool:
    return a[0].tobytes() == b[0].tobytes() and a[1].tobytes() == b[1].tobytes()


# ---------------------------------------------------------------------------
# ALWAYS: invariants that hold before and after the flip
# ---------------------------------------------------------------------------

def test_render_defaults_stay_legacy():
    """R11.5 O-7b: only RenderOptions flips; render() keeps legacy."""
    sig = inspect.signature(cv.render)
    assert sig.parameters["back_blend"].default == "legacy"
    assert sig.parameters["box_parity"].default == "legacy"
    assert sig.parameters["front_focus"].default is False
    w = sig.parameters["wedge_blend"]                 # s44
    assert w.default == "legacy" and w.kind is inspect.Parameter.KEYWORD_ONLY
    assert list(sig.parameters)[-1] == "wedge_blend"


def test_switch_values_closed_set():
    """Both switches accept exactly their two values; anything else is refused
    (a REPIN typo such as 'tents' or 'Odd' must not slip through)."""
    for bad in ("tents", "Tent", "odd", "", None, 1):
        with pytest.raises(ValueError):
            RenderOptions(image_path=Path("x.png"), back_blend=bad)
    for bad in ("Odd", "even", "tent", "", None, 1):
        with pytest.raises(ValueError):
            RenderOptions(image_path=Path("x.png"), box_parity=bad)
    for v in ("legacy", "tent"):
        assert RenderOptions(image_path=Path("x.png"), back_blend=v).back_blend == v
    for v in ("legacy", "odd"):
        assert RenderOptions(image_path=Path("x.png"), box_parity=v).box_parity == v


def test_no_wedge_blend_anywhere():
    """P9 (s44): an API-only switch; no CLI argument and nothing in the GUI."""
    fields = {f.name: f.default for f in dataclasses.fields(RenderOptions)}
    assert fields["wedge_blend"] == "linear"
    assert cv.N_ANG == 8
    with pytest.raises(ValueError, match="wedge_blend must be 'legacy' or 'linear'"):
        RenderOptions(image_path=Path("x.png"), wedge_blend="smooth")
    pkg = Path(cv.__file__).resolve().parents[1]
    cli = [pkg / "render" / "_render_args.py", *pkg.glob("*cli*.py")]
    hits = [str(p.relative_to(pkg)) for p in [*cli, *(pkg / "gui").rglob("*")]
            if p.is_file() and p.suffix in (".py", ".js", ".html")
            and any(t in p.read_text(encoding="utf-8", errors="replace") for t in ("wedge_blend", "wedge-blend"))]
    assert hits == [], f"wedge_blend found in {hits}"


def _base_parser():
    p = argparse.ArgumentParser()
    _render_args.add_render_arguments(p)
    return p


def test_cli_option_strings_unchanged_from_base():
    opts = {s for a in _base_parser()._actions for s in a.option_strings}
    added, removed = sorted(opts - BASE_OPTION_STRINGS), sorted(BASE_OPTION_STRINGS - opts)
    assert not added and not removed, f"CLI surface changed: added {added}, removed {removed}"


def test_cli_actions_unchanged_from_base():
    """dests, defaults, choices and help strings: byte-for-byte the 3bf0b0b
    surface (a failure lists every current flag for comparison)."""
    def _choices(a):
        # s39 (lens registry): --lens choices live in the metavar so a bad value gets the one-line render: error
        mv = a.metavar
        if not a.choices and isinstance(mv, str) and mv.startswith("{") and mv.endswith("}"):
            return mv[1:-1].split(",")
        return list(a.choices) if a.choices else None

    from summicron.render._artifacts import LENS_ARTIFACTS

    rows = []
    for a in _base_parser()._actions:
        choices = _choices(a)
        helptxt = a.help if a.help != argparse.SUPPRESS else "SUPPRESS"
        if "--lens" in a.option_strings:
            # s39b (TL10): the base surface froze the shipped pair. Normalise ONLY this row, and ONLY when the live
            # choices are exactly the registry keys; {"35","50"} staying a subset is asserted separately.
            assert {"35", "50"} <= set(choices), choices
            if choices == list(LENS_ARTIFACTS):
                choices = ["35", "50"]
                # s39b TL10b: a new lens extends the --lens help (M3); 35/50 clauses stay required
                for clause in (
                    "35 = 35 mm f/2 ray-traced from the expired US patent 3,006,249, Example II (default)",
                    "50 = 50 mm f/2 double-Gauss (optiland sample)",
                ):
                    assert clause in helptxt, (clause, helptxt)
                helptxt = BASE_LENS_HELP
        rows.append([list(a.option_strings), a.dest, repr(a.default), choices, helptxt])
    blob = json.dumps(rows, sort_keys=True, ensure_ascii=True)
    digest = hashlib.sha256(blob.encode()).hexdigest()
    assert digest == BASE_ACTIONS_SHA256, (
        "CLI actions changed vs 3bf0b0b; flags: "
        + ", ".join(r[0][0] if r[0] else r[1] for r in rows))


def test_cli_help_never_names_the_switches(capsys):
    for entry in ("convolve", "cli"):
        with pytest.raises(SystemExit) as ei:
            if entry == "convolve":
                cv.main(["--help"])
            else:
                from summicron import cli
                cli.main(["render", "--help"])
        assert ei.value.code == 0
        out = capsys.readouterr().out.lower()
        assert "--image" in out
        for tok in ("back-blend", "back_blend", "box-parity", "box_parity",
                    "wedge", "diopter tent", "'tent'", "parity"):
            assert tok not in out, f"{entry} --help mentions {tok!r}"


@pytest.mark.parametrize("flag", [
    ["--back-blend", "tent"], ["--back-blend=legacy"], ["--back-b", "legacy"],
    ["--box-parity", "odd"], ["--box-parity=legacy"], ["--box-p", "legacy"],
    ["--wedge-blend", "smooth"], ["--wedge", "x"],
])
@pytest.mark.parametrize("entry", ["convolve", "cli"])
def test_no_switch_cli_flag(entry, flag, capsys):
    """Q8 / R15.4: the switches are API-only; argparse refuses them (exit 2)
    on both entry points, prefixes included."""
    with pytest.raises(SystemExit) as ei:
        if entry == "convolve":
            cv.main(["--image", "x.png", *flag])
        else:
            from summicron import cli
            cli.main(["render", "--image", "x.png", *flag])
    assert ei.value.code == 2
    err = capsys.readouterr().err
    assert "unrecognized arguments" in err or "ambiguous option" in err, err


@pytest.mark.parametrize("args", [
    ["--kernel-family"], ["--kernel-family", "synthetic"],
    ["--lens-aperture-mm", "17.5"], ["--psf-norm"], ["--psf-norm", "l1"],
])
@pytest.mark.parametrize("entry", ["convolve", "cli"])
def test_tombstones_unchanged(entry, args, capsys):
    """The 0.5.0 tombstones: one ``render:`` line, exit 2, migration pointer."""
    def run():
        if entry == "convolve":
            return cv.main(["--image", "x.png", *args])
        from summicron import cli
        return cli.main(["render", "--image", "x.png", *args])

    try:
        rc = run()
    except SystemExit as e:
        rc = e.code
    assert rc == 2
    lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.strip()]
    assert len(lines) == 1, lines
    assert lines[0].startswith("render: ")
    assert "was removed in 0.5.0" in lines[0] and "Migrating to 0.5.0" in lines[0]


# ---------------------------------------------------------------------------
# POST-REPIN: shipped bytes and pins
# ---------------------------------------------------------------------------

@post_repin
@pytest.mark.parametrize("lens", ["35", "50"])
def test_shipped_artifact_bytes_equal_manifest(lens):
    p = art.default_tensor_path(lens)
    assert p.name == V3[lens]["file"]
    md5 = _md5(p)
    assert md5 not in SPIKE_MD5, \
        f"lens {lens}: the superseded spike shipped ({md5})"
    assert md5 not in OLD_TENSOR_MD5, f"lens {lens}: the 0.5.3 tensor is still shipped"
    assert md5 == V3[lens]["md5"]
    assert _sha256(p) == V3[lens]["npz_sha256"]
    assert p.stat().st_size == V3[lens]["bytes"]


@post_repin
@pytest.mark.parametrize("lens", ["35", "50"])
def test_shipped_kernel_shas_and_grid(lens):
    p = art.default_tensor_path(lens)
    with np.load(p, allow_pickle=False) as z:
        k, kf = z["kernels"], z["kernels_front"]
        stored_k = str(z["kernels_sha256"][()])
        stored_kf = str(z["kernels_front_sha256"][()])
        schema = str(z["schema_version"][()])
        bd = np.asarray(z["back_diopters"], dtype=np.float64)
        od = np.asarray(z["object_distances_m"], dtype=np.float64)
        ratios = np.asarray(z["defocus_ratios"], dtype=np.float64)
    assert schema == "2.0"                                   # R11.5 Q3
    assert rk.array_sha256(k) == stored_k == V3[lens]["kernels_sha256"]
    assert stored_k not in OLD_KERNELS_SHA256
    assert rk.array_sha256(kf) == stored_kf == V3[lens]["kernels_front_sha256"]
    assert art.KERNELS_SHA256[lens] == V3[lens]["kernels_sha256"]
    assert art.KERNELS_FRONT_SHA256[lens] == V3[lens]["kernels_front_sha256"]
    assert k.shape == (12, 11, 183, 183) and k.dtype == np.float32
    assert kf.shape[:2] == (12, 12)
    np.testing.assert_allclose(bd, R1_BACK_DD, rtol=0, atol=1e-12)
    np.testing.assert_allclose(od, R1_OD, rtol=0, atol=1e-9)
    np.testing.assert_allclose(ratios, np.linspace(0, 1, 11), rtol=0, atol=1e-12)
    # the loader accepts it and surfaces back_diopters (the v3 knee rule)
    t = cv.load_tensor(p)
    np.testing.assert_allclose(t["signed"]["back_diopters"], R1_BACK_DD, atol=1e-12)
    kb, kf_ = cv._tent_knees(t, t["object_distances_m"],
                             np.concatenate(([FOCUS], t["front"]["object_distances_m"])))
    assert kb == pytest.approx(0.1, abs=1e-9) and kf_ == pytest.approx(0.1, abs=1e-9)


@post_repin
def test_bench_tensor_pins_equal_manifest():
    assert bench.TENSOR_MD5 == V3["35"]["md5"]
    assert bench.TENSOR_MD5_50 == V3["50"]["md5"]
    assert bench.EXTRA_ARTIFACT_MD5[V3["50"]["file"]] == V3["50"]["md5"]


# ---------------------------------------------------------------------------
# POST-REPIN: the defaults reach every entry point
# ---------------------------------------------------------------------------

@post_repin
def test_renderoptions_defaults_flipped_both_switches():
    """Both switches flip together (never one alone)."""
    f = {x.name: x.default for x in dataclasses.fields(RenderOptions)}
    assert (f["back_blend"], f["box_parity"]) == ("tent", "odd")
    o = RenderOptions(image_path=Path("x.png"))
    assert (o.back_blend, o.box_parity) == ("tent", "odd")


@post_repin
@pytest.mark.parametrize("extra", [[], ["--lens", "50"], ["--tensor", "t.npz"],
                                   ["--occlusion-compositing", "on"],
                                   ["--engine", "tiled"]])
def test_cli_namespace_reaches_flipped_defaults(extra):
    ns = cv.build_parser().parse_args(["--image", "x.png", *extra])
    o = RenderOptions.from_argparse(ns)
    assert (o.back_blend, o.box_parity) == ("tent", "odd")


@post_repin
def test_canonical_bench_reaches_flipped_defaults():
    o = RenderOptions.canonical_bench("x.heic", (0.4, 0.45))
    assert (o.back_blend, o.box_parity) == ("tent", "odd")
    o50 = RenderOptions.canonical_bench("x.heic", (0.4, 0.45), lens="50")
    assert (o50.back_blend, o50.box_parity) == ("tent", "odd")


# ---------------------------------------------------------------------------
# POST-REPIN: plain == explicit on both shipped lenses (with negative controls)
# ---------------------------------------------------------------------------

@post_repin
@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
def test_plain_equals_explicit_tent_odd_on_shipped_lens(lens, tmp_path, monkeypatch):
    img, depth = _scene(tmp_path)
    _patch_depth(monkeypatch, depth)
    t = cv.load_tensor(art.default_tensor_path(lens))
    ref = int(np.asarray(t["corpus_ref_long_edge"]))
    z_back = int(round(t["kernels"].shape[-1] * W_IMG / ref))
    assert z_back % 2 == 0, f"scene must hit an even zoomed back side (Z={z_back})"

    base = RenderOptions(image_path=img, lens=lens, out_dir=tmp_path / "o", **SCENE_KW)
    plain = _render(base)
    explicit = _render(dataclasses.replace(base, back_blend="tent", box_parity="odd"))
    assert _same(plain, explicit), f"lens {lens}: plain render != explicit tent+odd"
    assert plain[2] == explicit[2]
    assert any("tent knee 0.1 D," in m for m in plain[2]), plain[2]
    assert np.isfinite(plain[0]).all()
    # negative controls: each legacy switch is reachable and acts on this scene
    leg_blend = _render(dataclasses.replace(base, back_blend="legacy"))
    leg_box = _render(dataclasses.replace(base, box_parity="legacy"))
    assert plain[0].tobytes() != leg_blend[0].tobytes(), "back_blend=legacy is a no-op"
    assert plain[0].tobytes() != leg_box[0].tobytes(), "box_parity=legacy is a no-op"
    assert any("D_KNEE_LAYERED" in m for m in leg_blend[2])


# ---------------------------------------------------------------------------
# POST-REPIN: v1 and v2 --tensor files follow the ruled path (tent 0.1 D + odd)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def old_tensors(tmp_path_factory):
    d = tmp_path_factory.mktemp("s37flip_tensors")
    return {"v1": write_synthetic_tensor_v1(d / "v1.npz"),
            "v2": write_synthetic_tensor_v2(d / "v2.npz")}


@post_repin
@pytest.mark.parametrize("ver", ["v1", pytest.param("v2", marks=pytest.mark.slow)])
def test_old_tensor_file_default_is_tent_odd_via_api(ver, old_tensors, tmp_path, monkeypatch):
    """R11.5 O-4a/b: a v1/v2 file under the flipped defaults renders tent with
    the FIXED 0.10 D knee (not its first traced node, 0.407 D on the 0.5.3
    grid) plus odd; legacy stays reachable through the API and differs."""
    img, depth = _scene(tmp_path)
    _patch_depth(monkeypatch, depth)
    path = old_tensors[ver]
    t = cv.load_tensor(path)
    assert "back_diopters" not in (t.get("signed") or {})
    n1 = 1.0 / float(t["object_distances_m"][0]) - 1.0 / float(t["object_distances_m"][1])
    assert n1 > 0.3, "fixture must be on the 0.5.3 grid (first back node far from 0.1 D)"
    z_back = int(round(t["kernels"].shape[-1] * W_IMG / int(np.asarray(t["corpus_ref_long_edge"]))))
    assert z_back % 2 == 0

    base = RenderOptions(image_path=img, tensor_path=path, out_dir=tmp_path / "o", **SCENE_KW)
    plain = _render(base)
    explicit = _render(dataclasses.replace(base, back_blend="tent", box_parity="odd"))
    assert _same(plain, explicit)
    assert plain[2] == explicit[2]
    assert any("α-blend: tent knee 0.1 D," in m for m in plain[2]), plain[2]
    legacy = _render(dataclasses.replace(base, back_blend="legacy", box_parity="legacy"))
    assert plain[0].tobytes() != legacy[0].tobytes(), f"{ver} default is still legacy"
    assert any("D_KNEE_LAYERED=0.1" in m for m in legacy[2])
    leg_box = _render(dataclasses.replace(base, box_parity="legacy"))
    assert plain[0].tobytes() != leg_box[0].tobytes(), f"{ver}: box_parity=legacy is a no-op"


@post_repin
@pytest.mark.parametrize("ver", ["v1", pytest.param("v2", marks=pytest.mark.slow)])
def test_old_tensor_file_default_is_tent_odd_via_cli(ver, old_tensors, tmp_path, monkeypatch):
    """The real ``--tensor`` flag: exit 0, the tent knee line on stdout, and
    the namespace carries tent+odd; the saved output equals an explicit
    tent+odd API render saved the same way."""
    img, depth = _scene(tmp_path)
    _patch_depth(monkeypatch, depth)
    path = old_tensors[ver]
    argv = ["--image", str(img), "--tensor", str(path), "--focus-xy", "0.5", "0.5",
            "--depth-source", "lidar", "--depth-guided", "off", "--depth-mapping", "diopter",
            "--depth-gain", "1.0", "--hdr-source", "none", "--tonemap", "ci",
            "--out-dir", str(tmp_path / "cli")]
    ns = cv.build_parser().parse_args(argv)
    o = RenderOptions.from_argparse(ns)
    assert (o.back_blend, o.box_parity) == ("tent", "odd")
    assert Path(o.tensor_path) == Path(path)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cv.main(argv)
    assert rc == 0
    out = buf.getvalue()
    assert "α-blend: tent knee 0.1 D," in out, out
    assert "D_KNEE_LAYERED" not in out
    cli_files = {f.name: f for f in (tmp_path / "cli").iterdir()}
    assert any("_rendered_" in n for n in cli_files), sorted(cli_files)
    o_exp = dataclasses.replace(o, back_blend="tent", box_parity="odd",
                                out_dir=tmp_path / "api")
    with contextlib.redirect_stdout(io.StringIO()):
        render_image(o_exp)
    api_files = {f.name: f for f in (tmp_path / "api").iterdir()}
    assert sorted(cli_files) == sorted(api_files)
    for name, f in cli_files.items():
        assert f.read_bytes() == api_files[name].read_bytes(), name
