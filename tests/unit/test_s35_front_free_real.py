"""s35 A5 (slow): real-scene FRONT-FREE byte-identity (Skeptic 3/28).

The kitchen (tap 0.40 0.39) and the bench (0.40 0.45) through the REAL
pipeline with ``extract_lidar_depth`` patched to ``max(depth, anchor +
margin)``, run with guided depth, the macOS HDR loader and ``input-lut``
(auto look), OFF and ``--occlusion-compositing on``, plus one native-
resolution render per lens AND per real scene (kitchen and bench). The fixture states its margin (starting at 0 m)
and raises it in fixed steps until the POST-GUIDING front mask is EMPTY —
an asserted and printed fixture precondition. If no margin up to 0.5 m
empties the mask the test FAILS with the count. Then v2 + switch ON is
byte-identical to v1 + switch OFF in the same process (linear, u8, stdout,
stderr — modulo the directory prefix of the ``Loading tensor:`` line, whose
file names are kept identical by Q7).
"""
from __future__ import annotations

import contextlib
import io
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from summicron.render.api import RenderOptions, render_image

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
KITCHEN = ROOT / "iphoneImage" / "Demo_input.HEIC"
BENCH = ROOT / "iphoneImage" / "IMG_6915.HEIC"
TENSOR_DIR_V1 = ROOT / "runs" / "s35_front" / "tensors" / "v1"
TENSOR_DIR_V2 = ROOT / "runs" / "s35_front" / "tensors" / "v2"
MANIFEST = ROOT / (
    "doc/plan/phase2/section35_front-focus-053/tensors-v2-manifest.json"
)

MARGIN_STEPS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
FOCUS = 0.7


def _tensor(lens: str, kind: str) -> Path:
    name = (f"psf_lens{lens}_us3006249_fu0.4.npz" if lens == "35"
            else f"psf_lens{lens}_doublegauss_fu0.4.npz")
    if kind == "v1":
        p = TENSOR_DIR_V1 / name
    else:
        if not TENSOR_DIR_V2.is_dir() or not MANIFEST.is_file():
            pytest.skip(f"v2 tensors absent ({TENSOR_DIR_V2}); run A3")
        p = TENSOR_DIR_V2 / json.loads(MANIFEST.read_text())["lenses"][lens]["file"]
    if not p.is_file():
        pytest.skip(f"{kind} tensor missing: {p}")
    return p


def _downres_shape(image_path, long_edge):
    """(H, W) after the pipeline's own ``downres_array`` at ``long_edge``."""
    from summicron.render import convolve
    return convolve.downres_array(
        convolve.load_image(image_path), long_edge
    ).shape[:2]


def _real_extract(path, hw, guided):
    from summicron.depth.estimate import extract_lidar_depth
    kw = {"depth_guided": "on"} if guided else {}
    return extract_lidar_depth(path, target_hw=hw, **kw)


def _front_free_depth(image_path, hw, focus_xy, *, guided=True):
    """Fixture precondition: raise the margin from 0 m in fixed steps until
    the POST-GUIDING float64 front mask is EMPTY. Returns (depth, margin).
    Fails with the count if 0.5 m does not empty it."""
    from summicron.depth.diopter import signed_equivalent_depth
    from summicron.depth.estimate import apply_tap_focus_shift

    real = _real_extract(image_path, hw, guided)
    _s, anchor0 = apply_tap_focus_shift(real, focus_xy, FOCUS)
    nodes = np.asarray(
        [0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
    )
    for margin in MARGIN_STEPS:
        depth = np.maximum(real, np.float32(anchor0 + margin)).astype(np.float32)
        _s2, anchor = apply_tap_focus_shift(depth, focus_xy, FOCUS)
        _zt, front, _b, _st = signed_equivalent_depth(
            depth, anchor, gain=1.0, z_focus=FOCUS, z_far=20.0,
            front_nodes_dp=nodes,
        )
        n = int(front.sum())
        print(f"margin {margin:.2f} m -> post-guiding front px = {n}")
        if n == 0:
            return depth, margin
    pytest.fail(
        f"no margin up to 0.5 m empties the post-guiding front mask "
        f"(final count {n} at margin {MARGIN_STEPS[-1]} m)"
    )


def _render_first(tmp_path, monkeypatch, image_path, tensor_p, **kw):
    """First render of a comparison; a missing macOS HDR capability or a
    non-HDR scene SKIPs with a printed reason (never silently passes)."""
    try:
        return _render(tmp_path, monkeypatch, image_path, tensor_p, **kw)
    except Exception as exc:  # noqa: BLE001 - classified right below
        msg = f"{type(exc).__name__}: {exc}"
        if "HDR" in msg or "macos" in msg.lower() or "Quartz" in msg:
            pytest.skip(f"macOS HDR / input-lut unavailable for {image_path}: {msg}")
        raise


def _render(tmp_path, monkeypatch, image_path, tensor_p, *, focus_xy,
            front_focus, occlusion, depth, downres):
    from summicron.depth import estimate as est

    monkeypatch.setattr(
        est, "extract_lidar_depth",
        lambda p, target_hw=None, **kw: depth.copy(),
    )
    opts = RenderOptions(
        image_path=image_path, tensor_path=Path(tensor_p),
        focus_xy=focus_xy, depth_source="lidar", depth_guided="on",
        depth_mapping="diopter", depth_gain=1.0,
        hdr_source="macos", tonemap="input-lut",
        occlusion_compositing=occlusion, front_focus=front_focus,
        edge_layers="off",      # s42: front-free identity of the front pass, which the layers replace
        back_halo="off", wedge_blend="legacy",   # the goldens predate back_halo (0.5.5) and blended angles
        downres=downres, save=False, return_linear=True,
        out_dir=tmp_path / "o",
    )
    out_buf, err_buf = io.StringIO(), io.StringIO()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            res = render_image(opts)
    return res, out_buf.getvalue(), err_buf.getvalue(), [str(m) for m in rec]


def _cmp_identity(a, sa, ea, wa, b, sb, eb, wb):
    assert a.output_u8.tobytes() == b.output_u8.tobytes()
    assert a.output_linear.tobytes() == b.output_linear.tobytes()
    # the "Loading tensor:" line differs only by the directory prefix; the
    # Q7 ruling keeps the FILE NAMES identical, so compare basenames there
    def norm(s):
        return "\n".join(
            ("Loading tensor: " + Path(l.split(": ", 1)[1].split(" (name=", 1)[0]).name)
            if l.startswith("Loading tensor:") else l
            for l in s.splitlines()
        )
    assert norm(sa) == norm(sb), (sa, sb)
    assert ea == eb
    assert wa == wb
    assert "front-focus" not in sa and "front-pass" not in sa


@pytest.mark.parametrize("lens", ["35", "50"])
@pytest.mark.parametrize("occlusion", ["off", "on"])
def test_kitchen_front_free_byte_identity(tmp_path, monkeypatch, lens,
                                          occlusion):
    if not KITCHEN.is_file():
        pytest.skip(f"kitchen scene absent: {KITCHEN}")
    long_edge = 512
    hw = _downres_shape(KITCHEN, long_edge)
    depth, margin = _front_free_depth(KITCHEN, hw, (0.40, 0.39))
    assert margin >= 0.0
    v1 = _tensor(lens, "v1")
    v2 = _tensor(lens, "v2")
    a = _render_first(tmp_path, monkeypatch, KITCHEN, v1,
                      focus_xy=(0.40, 0.39),
                      front_focus=False, occlusion=occlusion, depth=depth,
                      downres=long_edge)
    b = _render(tmp_path, monkeypatch, KITCHEN, v2, focus_xy=(0.40, 0.39),
                front_focus=True, occlusion=occlusion, depth=depth,
                downres=long_edge)
    _cmp_identity(*a, *b)


@pytest.mark.parametrize("lens", ["35", "50"])
def test_bench_front_free_byte_identity(tmp_path, monkeypatch, lens,
                                        ):
    if not BENCH.is_file():
        pytest.skip(f"bench scene absent: {BENCH}")
    long_edge = 512
    hw = _downres_shape(BENCH, long_edge)
    depth, _margin = _front_free_depth(BENCH, hw, (0.40, 0.45))
    v1 = _tensor(lens, "v1")
    v2 = _tensor(lens, "v2")
    for occlusion in ("off", "on"):
        a = _render_first(tmp_path, monkeypatch, BENCH, v1,
                          focus_xy=(0.40, 0.45),
                          front_focus=False, occlusion=occlusion, depth=depth,
                          downres=long_edge)
        b = _render(tmp_path, monkeypatch, BENCH, v2, focus_xy=(0.40, 0.45),
                    front_focus=True, occlusion=occlusion, depth=depth,
                    downres=long_edge)
        _cmp_identity(*a, *b)


_S35_SCRIPTS = ROOT / "scripts" / "s35"


def _load_s35_gate():
    """Load the FROZEN s35 gate under a unique module name (scripts/s33 has
    its own gate_exact, imported first by test_s33_gate_bytes.py in a full-
    suite run; plain ``import gate_exact`` would hand back the wrong one).
    Skips with a printed reason when the frozen tree is incomplete."""
    import importlib.util
    import sys

    if not (_S35_SCRIPTS / "gate_exact.py").is_file():
        pytest.skip(f"frozen gate absent: {_S35_SCRIPTS / 'gate_exact.py'}")
    if str(_S35_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(_S35_SCRIPTS))
    try:
        import _s35common as C

        spec = importlib.util.spec_from_file_location(
            "s35_gate_exact_under_test", _S35_SCRIPTS / "gate_exact.py"
        )
        ge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ge)
    except (ImportError, FileNotFoundError) as exc:
        pytest.skip(f"frozen gate not importable: {exc}")
    assert getattr(ge, "liveness", None) is not None, (
        "loaded gate is not the s35 front-free gate (wrong module?)"
    )
    assert getattr(ge, "main", None) is not None
    return C, ge


def test_gate_exact_front_free_liveness_fg():
    """Common obligation 6 (front-free half): the frozen
    ``scripts/s35/gate_exact.py`` front-free LIVENESS on the FG scenes
    (fg_p03/fg_p10 and both lenses — ``_s35common.FG_SCENES``) must be RUN
    so the gate's own log is part of the test record. Missing built
    artifacts / goldens SKIP with the gate's own reason; DEAD liveness
    FAILS."""
    C, ge = _load_s35_gate()
    assert C.front_field_present(), (
        "A5 regression: RenderOptions lost the front_focus field"
    )
    try:
        bad = ge.liveness(C.GOLDEN_DIR, "v2", "v1")
    except (C.Unavailable, FileNotFoundError) as exc:
        pytest.skip(f"gate inputs unavailable (A3 build / goldens): {exc}")
    assert not bad, (
        f"gate_exact front-free liveness DEAD for {bad} "
        f"(the switch is a no-op or the FG fixtures lack front pixels)"
    )


def test_gate_exact_v1_mode():
    """R5 (s39): v1 + switch ON vs the folded v1 goldens. Pixels byte-equal;
    stdout equal after dropping exactly one U2 note and the TL1 identity tail.
    The frozen harness is pinned to the s35 worktree, so this runs ONLY there
    (Team Lead probe, spec §7); elsewhere it skips."""
    import re
    from tests.fixtures.synthetic_tensor_v2 import U2_NOTE
    C, ge = _load_s35_gate()
    if C.ROOT.resolve() != C.EXPECTED_ROOT.resolve():
        pytest.skip(f"frozen s35 harness runs only in {C.EXPECTED_ROOT} (R5; spec §7)")
    assert C.front_field_present(), "A5 regression: RenderOptions lost front_focus"
    if not C.MANIFEST.is_file():
        pytest.skip(f"golden manifest missing: {C.MANIFEST}")
    C.assert_expected_root()
    fatal, nonauth = C.authority_problems(C.MANIFEST, C.GOLDEN_DIR, False,
                                          extra_frozen=("scripts/s33/_common.py",))
    assert not fatal and not nonauth, (fatal, nonauth)
    names = C.select_scenes(None)
    try:
        C.check_fixtures()
        C.tensor_file("v1", "35"); C.tensor_file("v1", "50")
    except (C.Unavailable, FileNotFoundError) as exc:
        pytest.skip(f"gate inputs unavailable: {exc}")
    errs = C.verify_manifest("v1", names)
    assert not errs, errs                      # goldens present but wrong = FAIL
    tail = re.compile(r"^(Loading tensor: .*) \(name=[A-Za-z0-9.-]{1,32}, "
                      r"sha256=[0-9a-f]{8}\)$", re.M)
    bad = {}
    for n in names:
        got = C.render_scene(n, "v1", True)
        ls = got["stdout"].splitlines(keepends=True)
        k = [i for i, ln in enumerate(ls) if ln.rstrip("\n") == U2_NOTE]
        assert len(k) == 1, (n, len(k))
        del ls[k[0]]
        got["stdout"] = tail.sub(r"\1", "".join(ls))
        if e := ge.compare(C.load_golden("v1", n), got, False):
            bad[n] = e
    assert not bad, bad


_NATIVE = [
    ("kitchen", KITCHEN, (0.40, 0.39)),
    ("bench", BENCH, (0.40, 0.45)),
]


@pytest.mark.parametrize("scene", _NATIVE, ids=["kitchen", "bench"])
@pytest.mark.parametrize("lens", ["35", "50"])
def test_native_front_free(tmp_path, monkeypatch, lens, scene):
    """One native-resolution render per lens AND per real scene (the spec
    sentence covers "the kitchen and the bench"; downres=None, no
    reduced-scale stand-in)."""
    _name, path, focus = scene
    if not path.is_file():
        pytest.skip(f"real scene absent: {path}")
    from PIL import Image
    with Image.open(path) as im:
        W0, H0 = im.size
    depth, _margin = _front_free_depth(path, (H0, W0), focus)
    v1 = _tensor(lens, "v1")
    v2 = _tensor(lens, "v2")
    a = _render_first(tmp_path, monkeypatch, path, v1, focus_xy=focus,
                      front_focus=False, occlusion="off", depth=depth,
                      downres=None)
    b = _render(tmp_path, monkeypatch, path, v2, focus_xy=focus,
                front_focus=True, occlusion="off", depth=depth, downres=None)
    _cmp_identity(*a, *b)
