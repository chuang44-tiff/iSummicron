"""s35 A5: the FIXED FRONT SWITCH — byte-identity and the engine contract.

locked-spec-s35.md §3 A5 "Proof" (switch) + §2 ("render() without a mask") +
§1 E8 (the E8 engine refusal was removed for tiled in C2 and for gpu in C3 —
OC-9 / locked-spec-s35-engines.md fact 10; the engines now RUN the front
pass within their ceilings, and the only engine refusal left is the §2.3
front-K > 255 / non-square / even-sided one).
Synthetic scenes drive the REAL CLI pipeline (``render_image`` ->
``convolve._run_render_pipeline``) with only
``summicron.depth.estimate.extract_lidar_depth`` patched (FIXED SYNTHETIC
ENTRY). With ``front_focus`` False, or a v1 tensor, every render stays
byte-identical to today: pixels, u8, stdout, stderr, warnings.
"""
from __future__ import annotations

import contextlib
import io
import warnings
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from summicron.render import convolve
from summicron.render._resolve import BACK_HALO_NOTE_ON, resolve_front
from summicron.render.api import RenderOptions, render_image
from tests.fixtures import front_engine_scenes as fes
from tests.fixtures.synthetic_tensor_v2 import (
    FRONT_DIOPTERS,
    U2_NOTE,
    write_synthetic_tensor_v1,
    write_synthetic_tensor_v2,
)

N = 96
ANCHOR = 2.0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _png(tmp_path: Path, seed: int = 3) -> Path:
    img = tmp_path / "in.png"
    rng = np.random.default_rng(seed)
    arr = (rng.random((N, N, 3)) * 127.0).astype(np.uint8)
    Image.fromarray(arr, "RGB").save(img)
    return img


def _depth_front(n: int = N) -> np.ndarray:
    """Flat anchor depth + two front pixels (dp 0.30 and 0.05 D)."""
    d = np.full((n, n), ANCHOR, dtype=np.float32)
    d[10, 10] = np.float32(1.0 / (1.0 / ANCHOR + 0.30))
    d[11, 12] = np.float32(1.0 / (1.0 / ANCHOR + 0.05))
    return d


def _depth_front_free(n: int = N) -> np.ndarray:
    """Uniform at the tap anchor: the 3x3-median anchor equals every pixel,
    so the float64 sign leaves NO front pixel (tap sits at 0.5, 0.5)."""
    return np.full((n, n), ANCHOR, dtype=np.float32)


def _drive(tmp_path, monkeypatch, tensor_path, *, front_focus, depth,
           engine="reference", n=N):
    """Run the real pipeline once; return (result, stdout, warnings)."""
    from summicron.depth import estimate as est

    img = _png(tmp_path, seed=5)
    monkeypatch.setattr(
        est, "extract_lidar_depth",
        lambda p, target_hw=None, **kw: depth.copy(),
    )
    opts = RenderOptions(
        image_path=img,
        tensor_path=Path(tensor_path),
        focus_xy=(0.5, 0.5),
        depth_source="lidar",
        depth_guided="off",
        depth_mapping="diopter",
        depth_gain=1.0,
        hdr_source="none",
        tonemap="ci",
        engine=engine,
        front_focus=front_focus,
        save=False,
        return_linear=True,
        out_dir=tmp_path / "out",
    )
    buf, ebuf = io.StringIO(), io.StringIO()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(ebuf):
            res = render_image(opts)
    return res, buf.getvalue(), ebuf.getvalue(), [str(w.message) for w in rec]


def _norm_stdout(s: str) -> str:
    """The ``Loading tensor:`` line carries the file path; tensor comparisons
    use identical file names (Q7), so compare that line by basename only.
    Every other stdout line is compared byte-for-byte."""
    return "\n".join(
        ("Loading tensor: " + Path(l.split(": ", 1)[1].split(" (name=", 1)[0]).name)
        if l.startswith("Loading tensor:") else l
        for l in s.splitlines()
    )


def _assert_identical(a, b, sa, sb, ea, eb, wa, wb):
    """Byte-identity across pixels (u8 + linear), stdout, stderr and
    warnings (spec §3 A5 Proof: all five, not a subset; the stdout tensor
    path is compared per _norm_stdout)."""
    assert a.output_u8.tobytes() == b.output_u8.tobytes()
    assert a.output_linear.tobytes() == b.output_linear.tobytes()
    assert _norm_stdout(sa) == _norm_stdout(sb)
    assert ea == eb
    assert wa == wb


# ---------------------------------------------------------------------------
# switch byte-identity (spec §3 A5 Proof, "Switch")
# ---------------------------------------------------------------------------

def _pair(tmp_path):
    """v1 and v2 files with the SAME file name (stdout carries the
    ``Loading tensor:`` line; the names are compared byte-identically)."""
    v1 = write_synthetic_tensor_v1(tmp_path / "a" / "psf.npz")
    v2 = write_synthetic_tensor_v2(tmp_path / "b" / "psf.npz")
    return v1, v2


def test_v1_tensor_on_is_byte_identical_to_off(tmp_path, monkeypatch):
    """v1 tensor, switch ON vs OFF: pixels identical; stdout differs by exactly the U2 note."""
    v1 = write_synthetic_tensor_v1(tmp_path / "v1.npz")
    depth = _depth_front()
    on, so, eo, wo = _drive(tmp_path, monkeypatch, v1, front_focus=True, depth=depth)
    off, sf, ef, wf = _drive(tmp_path, monkeypatch, v1, front_focus=False, depth=depth)
    assert on.output_u8.tobytes() == off.output_u8.tobytes()
    assert on.output_linear.tobytes() == off.output_linear.tobytes()
    assert (eo, wo) == (ef, wf)
    assert so.splitlines().count(U2_NOTE) == 1
    assert _norm_stdout(so.replace(U2_NOTE + "\n", "", 1)) == _norm_stdout(sf)
    # and no front text leaked into the v1 stdout at all
    assert "front-focus" not in so and "front-pass" not in so


def test_v2_off_equals_v1_render_of_same_kernels(tmp_path, monkeypatch):
    """v2 tensor, switch OFF == the v1 render of the same back ``kernels``."""
    v1, v2 = _pair(tmp_path)
    depth = _depth_front()
    r_v1, s_v1, e_v1, w_v1 = _drive(tmp_path, monkeypatch, v1, front_focus=False, depth=depth)
    r_v2, s_v2, e_v2, w_v2 = _drive(tmp_path, monkeypatch, v2, front_focus=False, depth=depth)
    _assert_identical(r_v1, r_v2, s_v1, s_v2, e_v1, e_v2, w_v1, w_v2)
    # the back bytes really are the same bytes (L-sep, G-B)
    k1 = np.load(v1)["kernels"]
    k2 = np.load(v2)["kernels"]
    assert k1.tobytes() == k2.tobytes()


def test_v2_on_front_free_equals_v1_off(tmp_path, monkeypatch):
    """v2 + switch ON on a FRONT-FREE scene == v1 + OFF (E6: no front lines;
    the only extra line is the back_halo note)."""
    v1, v2 = _pair(tmp_path)
    depth = _depth_front_free()
    r_v1, s_v1, e_v1, w_v1 = _drive(tmp_path, monkeypatch, v1, front_focus=False, depth=depth)
    r_v2, s_v2, e_v2, w_v2 = _drive(tmp_path, monkeypatch, v2, front_focus=True, depth=depth)
    # s40 A2.2: under the default back_halo="auto" the signed (v2, front on) run
    # turns the halo on and says so; the folded v1 run stays off and silent.
    assert BACK_HALO_NOTE_ON not in s_v1
    assert s_v2.splitlines().count(BACK_HALO_NOTE_ON) == 1
    s_v2 = s_v2.replace(BACK_HALO_NOTE_ON + "\n", "", 1)
    _assert_identical(r_v1, r_v2, s_v1, s_v2, e_v1, e_v2, w_v1, w_v2)
    assert "front-focus" not in s_v2
    assert "front-pass" not in s_v2
    assert not any("front" in m.lower() for m in w_v2)


def test_render_front_focus_without_mask_is_noop(tmp_path):
    """§2: render(front_focus=True, front_mask=None) == front_focus=False."""
    v2 = write_synthetic_tensor_v2(tmp_path / "v2.npz")
    tensor = convolve.load_tensor(v2)
    rng = np.random.default_rng(1)
    img = (rng.random((N, N, 3)) * 0.4).astype(np.float32)
    depth = np.full((N, N), 0.7, dtype=np.float32)
    depth[5, 5] = 0.5  # a nearer-than-focus depth value in the depth array
    with contextlib.redirect_stdout(io.StringIO()) as b1:
        u8_a, lin_a = convolve.render(img, tensor, depth_m=depth, front_focus=True)
    with contextlib.redirect_stdout(io.StringIO()) as b2:
        u8_b, lin_b = convolve.render(img, tensor, depth_m=depth, front_focus=False)
    assert u8_a.tobytes() == u8_b.tobytes()
    assert lin_a.tobytes() == lin_b.tobytes()
    assert b1.getvalue() == b2.getvalue()


# ---------------------------------------------------------------------------
# option validation + pure resolver
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [1, 0, "on", None, 1.0, np.True_])
def test_front_focus_must_be_bool(bad):
    with pytest.raises(ValueError, match="front_focus must be a bool"):
        RenderOptions(image_path=Path("x.png"), front_focus=bad)


def test_front_focus_defaults_true_and_round_trips():
    # REPIN flip (Q6 a): API-only, default True
    o = RenderOptions(image_path=Path("x.png"))
    assert o.front_focus is True
    o2 = RenderOptions(image_path=Path("x.png"), front_focus=False)
    assert o2.front_focus is False
    # from_argparse on a namespace without the attr -> default (API only,
    # no CLI flag; RULINGS Q6)
    import argparse

    ns = argparse.Namespace(image="x.png")
    o3 = RenderOptions.from_argparse(ns)
    assert o3.front_focus is True


@pytest.mark.parametrize(
    "ff, sv, want",
    [
        (True, "2.0", "signed"),
        (False, "2.0", "folded"),
        (True, "1.0", "folded"),
        (False, "1.0", "folded"),
        (True, None, "folded"),
        (False, None, "folded"),
        (True, "3.0", "folded"),
    ],
)
def test_resolve_front_table(ff, sv, want):
    assert resolve_front(ff, sv) == want


# ---------------------------------------------------------------------------
# engines with front pixels: they RUN (E8 removed for tiled in C2 and for
# gpu in C3, OC-9 / RULINGS 2026-11-22) and never fall back; the only
# refusal left is the §2.3 front-K > 255 / non-square / even-sided one
# ---------------------------------------------------------------------------

def _signed_inputs(tensor):
    """(z_t, front) with front pixels, from the A4 leaf functions (E2)."""
    from summicron.depth.diopter import signed_equivalent_depth

    depth = np.full((N, N), ANCHOR, dtype=np.float32)
    depth[10, 10] = np.float32(1.0 / (1.0 / ANCHOR + 0.30))
    nodes = np.asarray(tensor["front"]["signed_diopters"], dtype=np.float64)
    z_t, front, _beyond, _stats = signed_equivalent_depth(
        depth, ANCHOR, gain=1.0, z_focus=0.7, z_far=float(
            np.asarray(tensor["object_distances_m"])[-1]
        ),
        front_nodes_dp=nodes,
    )
    assert front.any()
    return z_t, front


def test_tiled_runs_front_pixels_within_ceilings(tmp_path):
    """OC-9 re-derivation (locked-spec-s35-engines.md fact 10 / §3 C2, RULINGS
    2026-11-22): replaces ``test_tiled_refuses_with_front_pixels``. From C2 on
    the TILED engine renders the front pass: with front pixels and the switch
    ON it exits normally, prints ``front-pass:`` (never "not implemented"),
    and its output is within the tiled ceilings against the reference engine
    on the SAME inputs (max e <= 1e-5, p99.9 <= 1e-6 — tier B, the 0.5.2
    ceilings; tests/fixtures/tolerance.py, never loosened)."""
    from tests.fixtures import tolerance

    v2 = write_synthetic_tensor_v2(tmp_path / "v2.npz")
    tensor = convolve.load_tensor(v2)
    rng = np.random.default_rng(2)
    img = (rng.random((N, N, 3)) * 0.4).astype(np.float32)
    z_t, front = _signed_inputs(tensor)

    prog = []
    with contextlib.redirect_stdout(io.StringIO()):
        u8_t, lin_t = convolve.render(
            img, tensor, depth_m=z_t, front_focus=True, front_mask=front,
            engine="tiled", on_progress=prog.append,
        )
    out = "\n".join(prog)
    assert "front-pass:" in out, out
    assert "not implemented" not in out, out

    with contextlib.redirect_stdout(io.StringIO()):
        u8_r, lin_r = convolve.render(
            img, tensor, depth_m=z_t, front_focus=True, front_mask=front,
            engine="reference",
        )
    res = tolerance.evaluate(lin_r, lin_t, tier="B", ref8=u8_r, test8=u8_t)
    assert res["ok"], tolerance.summary(res)


@pytest.mark.parametrize("engine,note", [
    ("tiled", "note: engine tiled -> reference"),
    ("gpu", "note: engine gpu -> reference"),
])
def test_occlusion_demoted_engine_runs_the_front_pass(tmp_path, engine, note):
    """E8 keys on the EFFECTIVE engine: with --occlusion-compositing on,
    resolve_engine demotes tiled/gpu to reference — that render IS a Tier A
    render, so it must RUN (front pass active, demotion note printed) and
    never refuse."""
    if engine == "gpu":
        from summicron.render import _engine_gpu

        reason = _engine_gpu.availability()
        if reason is not None:
            pytest.skip(f"gpu engine unavailable on this machine: {reason}")
    v2 = write_synthetic_tensor_v2(tmp_path / "v2.npz")
    tensor = convolve.load_tensor(v2)
    rng = np.random.default_rng(2)
    img = (rng.random((N, N, 3)) * 0.4).astype(np.float32)
    z_t, front = _signed_inputs(tensor)
    prog = []
    with contextlib.redirect_stdout(io.StringIO()):
        u8, _lin = convolve.render(
            img, tensor, depth_m=z_t, front_focus=True, front_mask=front,
            engine=engine, occlusion_compositing="on",
            on_progress=prog.append,
        )
    out = "\n".join(prog)
    assert note in out, out
    assert "front-pass: active_front_slabs=" in out, out
    assert "not implemented" not in out, out
    assert u8.shape == (N, N, 3)


@pytest.mark.gpu
def test_gpu_runs_front_pixels_within_ceilings(tmp_path):
    """OC-9 re-derivation (locked-spec-s35-engines.md fact 10 / §3 C3,
    RULINGS 2026-11-22): replaces ``test_gpu_refuses_with_front_pixels``.
    From C3 on the GPU engine renders the front pass (E8 removed for gpu):
    with front pixels and the switch ON it exits normally, prints
    ``front-pass:`` (never "not implemented"), and its output is within the
    gpu ceilings against the reference engine on the SAME inputs (max e
    <= 1e-4, p99.9 <= 1e-5, PSNR >= 70 — the tier C ceilings of the frozen
    0.5.2 metric, tests/fixtures/tolerance.py, never loosened; ruling 5:
    neither fast engine falls back to the reference). Marked ``gpu``: skips
    with a printed reason where mlx is absent on this machine."""
    from summicron.render import _engine_gpu
    from tests.fixtures import tolerance

    reason = _engine_gpu.availability()
    if reason is not None:
        pytest.skip(f"gpu engine unavailable on this machine: {reason}")
    v2 = write_synthetic_tensor_v2(tmp_path / "v2.npz")
    tensor = convolve.load_tensor(v2)
    rng = np.random.default_rng(2)
    img = (rng.random((N, N, 3)) * 0.4).astype(np.float32)
    z_t, front = _signed_inputs(tensor)

    prog = []
    with contextlib.redirect_stdout(io.StringIO()):
        u8_g, lin_g = convolve.render(
            img, tensor, depth_m=z_t, front_focus=True, front_mask=front,
            engine="gpu", on_progress=prog.append,
        )
    out = "\n".join(prog)
    assert "front-pass:" in out, out
    assert "not implemented" not in out, out

    with contextlib.redirect_stdout(io.StringIO()):
        u8_r, lin_r = convolve.render(
            img, tensor, depth_m=z_t, front_focus=True, front_mask=front,
            engine="reference",
        )
    res = tolerance.evaluate(lin_r, lin_g, tier="C", ref8=u8_r, test8=u8_g)
    assert res["ok"], tolerance.summary(res)


@pytest.mark.parametrize("engine", ["tiled", "gpu"])
def test_refusal_through_run_cli_render_is_one_line_exit2(capsys,
                                                          monkeypatch,
                                                          engine):
    """OC-9 re-derivation (locked-spec-s35-engines.md fact 10 / §3 C3,
    RULINGS 2026-11-22): the one-line exit-2 contract now runs on the §2.3
    front-K > 255 refusal on BOTH engines (the gpu E8 case is gone — gpu
    renders the front pass from C3; C2 had moved this contract to that
    case). Synthetic v2 tensor dict, front box 257 at pix_scale 1
    (``corpus_ref_long_edge`` equals the frame long edge): ONE ``render:``
    line, exit 2, the §2.3 text, never a fallback (Q12b: a shipped box
    >= 257 goes back to the user). The refusal raises BEFORE the memory
    guards, the tile schedule and any gather, so it needs no mlx; the gpu
    leg patches the mlx availability exactly as
    ``test_gpu_refuses_with_front_pixels`` used to, so what the CLI reports
    is the §2.3 refusal, not the unavailable-engine error."""
    if engine == "gpu":
        from summicron.render import _engine_gpu

        monkeypatch.setattr(_engine_gpu, "availability", lambda: None)
    tensor = fes.make_engine_tensor(N, box_f=31)
    # box 257 at pix_scale 1.0 with cheap kernels: the refusal reads the
    # SQUARE KERNEL SIDE of the front block (never convolves it — the
    # render raises first), so a delta stack keeps the leg small.
    tensor["front"]["kernels"] = np.zeros(
        (fes.R, len(fes.FRONT_DP), 257, 257), dtype=np.float32)
    tensor["front"]["kernels"][:, :, 128, 128] = 1.0
    tensor["front"]["box"] = 257
    rng = np.random.default_rng(2)
    img = (rng.random((N, N, 3)) * 0.4).astype(np.float32)
    depth = np.full((N, N), fes.FOCUS, dtype=np.float32)
    depth[10:14, 20:24] = fes.z_for_dp(0.6)          # front pixels
    front = depth < np.float32(fes.FOCUS - 1e-9)
    assert front.any()

    def run():
        convolve.render(
            img, tensor, depth_m=depth, front_focus=True, front_mask=front,
            engine=engine,
        )

    assert convolve.run_cli_render(run) == 2
    err = capsys.readouterr().err
    assert err == (
        f"render: engine '{engine}' is not available for a front kernel "
        f"side 257 > 255; use --engine reference\n"
    )


@pytest.mark.parametrize("engine", ["tiled", "gpu"])
def test_engines_run_normally_on_front_free_scenes(tmp_path, monkeypatch,
                                                   engine):
    """E8 tail: front-free scenes run the engine (their back pass is 0.5.2)
    — BOTH non-reference engines. gpu skips with a printed reason only where
    the machine genuinely lacks the engine (no bit-identity across engines
    is asserted — task rule)."""
    if engine == "gpu":
        from summicron.render import _engine_gpu

        reason = _engine_gpu.availability()
        if reason is not None:
            pytest.skip(f"gpu engine unavailable on this machine: {reason}")
    v2 = write_synthetic_tensor_v2(tmp_path / "v2.npz")
    depth = _depth_front_free()
    res, out, _e, _w = _drive(
        tmp_path, monkeypatch, v2, front_focus=True, depth=depth,
        engine=engine,
    )
    assert res.output_u8.shape == (N, N, 3)
    assert "front-focus" not in out
    assert "not implemented in engine" not in out


def test_folded_mask_ignored_when_switch_off(tmp_path):
    """front_focus=False ignores any front_mask completely (byte-identical)."""
    v2 = write_synthetic_tensor_v2(tmp_path / "v2.npz")
    tensor = convolve.load_tensor(v2)
    rng = np.random.default_rng(4)
    img = (rng.random((N, N, 3)) * 0.4).astype(np.float32)
    depth = np.full((N, N), 0.7, dtype=np.float32)
    z_t, front = _signed_inputs(tensor)
    with contextlib.redirect_stdout(io.StringIO()) as b1:
        u8_a, lin_a = convolve.render(
            img, tensor, depth_m=depth, front_focus=False, front_mask=front
        )
    with contextlib.redirect_stdout(io.StringIO()) as b2:
        u8_b, lin_b = convolve.render(img, tensor, depth_m=depth)
    assert u8_a.tobytes() == u8_b.tobytes()
    assert lin_a.tobytes() == lin_b.tobytes()
    assert b1.getvalue() == b2.getvalue()


def test_front_mask_shape_gate(tmp_path):
    v2 = write_synthetic_tensor_v2(tmp_path / "v2.npz")
    tensor = convolve.load_tensor(v2)
    rng = np.random.default_rng(6)
    img = (rng.random((N, N, 3)) * 0.4).astype(np.float32)
    depth = np.full((N, N), 0.7, dtype=np.float32)
    bad = np.zeros((N - 1, N - 1), dtype=bool)
    with pytest.raises(ValueError, match="front_mask shape"):
        convolve.render(
            img, tensor, depth_m=depth, front_focus=True, front_mask=bad
        )


def test_synthetic_front_diopter_list_matches_fixture():
    """Sanity: the ruled FH2 list the whole package keys off."""
    assert list(FRONT_DIOPTERS) == [0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0,
                                    1.2, 1.4, 1.6, 1.8, 2.0]
