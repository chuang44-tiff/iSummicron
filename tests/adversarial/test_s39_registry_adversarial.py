"""s39 lens registry: adversarial probes.

Spec: doc/plan/phase2/section39_lens-registry/locked-spec-s39-final.md (items
3, 4, 6, 7, 10, 11, 12). Goal under test: any proper ``--tensor`` renders,
an inconsistent one is refused loudly (one ``render:`` line, exit 2, no
path), the shipped 35/50 lenses stay byte-identical.

Genuine bugs are ``xfail(strict=True, reason="BUG: ...")``. Tests named
``test_finding_*`` pin a spec-conformant behaviour that the round report
flags (they are NOT endorsements; a later round may flip them).

All renders here are faked (pixel stage + save patched, LiDAR stand-in), so
the file runs in seconds.
"""
from __future__ import annotations

import functools
import hashlib
import os
import re
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from summicron import cli
from summicron.render import _artifacts as art
from summicron.render import convolve
from summicron.render.api import RenderOptions, render_image
from tests.fixtures.synthetic_tensor_v2 import (
    U2_NOTE,
    make_synthetic_v1_dict,
    make_synthetic_v2_dict,
)

N = 32
R = 2
D = 11
TAG = re.compile(r"_t-([A-Za-z0-9.-]{1,32})-([0-9a-f]{8})")
PF = 1.4422  # literal oracle, independent of convolve._PITCH_FACTOR


def _exp_pitch(efl, cr):
    return efl * 1000.0 * PF / cr


# ---------------------------------------------------------------- helpers
@functools.lru_cache(maxsize=1)
def _v2_items():
    return tuple(make_synthetic_v2_dict(R=R, H=31, Hf=183).items())


def _v1d(**over):
    d = make_synthetic_v1_dict(R=R, H=21)
    d.update(over)
    return d


def _v2d(**over):
    d = {k: np.array(v, copy=True) for k, v in _v2_items()}
    d.update(over)
    return d


def _save(dirpath, d, name="t.npz"):
    p = Path(dirpath) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(p), **d)
    return p


def _img(tmp_path):
    p = tmp_path / "i.png"
    if not p.exists():
        rng = np.random.default_rng(1)
        Image.fromarray((rng.random((N, N, 3)) * 127).astype(np.uint8), "RGB").save(p)
    return p


def _depth():
    return np.linspace(0.7, 4.0, N * N, dtype=np.float32).reshape(N, N)


def _fake_render(image, tensor, **k):
    h, w = image.shape[:2]
    return np.zeros((h, w, 3), np.uint8), np.zeros((h, w, 3), np.float32)


class _Fakes:
    """LiDAR stand-in + fake pixel stage + fake save; records save kwargs."""

    def __init__(self):
        self.saved: dict = {}

    def _save(self, u8, stem, out_dir, **k):
        self.saved.update(k)
        return Path(out_dir) / "x.jpg"

    def __enter__(self):
        self._ps = [
            patch("summicron.depth.estimate.extract_lidar_depth",
                  side_effect=lambda *a, **k: _depth()),
            patch("summicron.render.convolve.render", side_effect=_fake_render),
            patch("summicron.render.convolve.save_results", side_effect=self._save),
        ]
        for p in self._ps:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self._ps):
            p.stop()


def _render(tmp_path, **kw):
    msgs: list[str] = []
    opts = RenderOptions(
        image_path=_img(tmp_path), focus_xy=(0.5, 0.5), out_dir=tmp_path / "o",
        depth_source="lidar", depth_guided="off", depth_mapping="diopter",
        depth_gain=1.0, hdr_source="none", tonemap="ci", **kw)
    with _Fakes() as f:
        res = render_image(opts, on_progress=msgs.append)
    return res, msgs, f.saved


def _cli(entry, argv, capsys):
    full = ["--image", *argv]
    run = (lambda: cli.main(["render", *full])) if entry == "cli" else (
        lambda: convolve.main(full))
    try:
        code = run()
    except SystemExit as e:
        code = e.code
    cap = capsys.readouterr()
    return code, cap.err, cap.out


def _argv_refuse(tmp_path, tensor):
    # monocular: every refusal under test fires before any depth work
    return [str(_img(tmp_path)), "--hdr-source", "none", "--depth-source",
            "monocular", "--tensor", str(tensor), "--out-dir", str(tmp_path / "o")]


def _argv_lidar(tmp_path, tensor):
    return [str(_img(tmp_path)), "--hdr-source", "none", "--depth-source", "lidar",
            "--depth-guided", "off", "--depth-mapping", "diopter",
            "--tonemap", "ci", "--focus-xy", "0.5", "0.5",
            "--tensor", str(tensor), "--out-dir", str(tmp_path / "o")]


def _one_line(err, startswith="render: "):
    lines = [ln for ln in err.splitlines() if ln.strip()]
    assert len(lines) == 1, err
    assert lines[0].startswith(startswith), err
    return lines[0]


def _refused_cli(tmp_path, p, capsys, match):
    for entry in ("convolve", "cli"):
        code, err, _ = _cli(entry, _argv_refuse(tmp_path, p), capsys)
        assert code == 2, (entry, err)
        line = _one_line(err)
        assert re.search(match, line), (entry, line)
        assert str(tmp_path) not in line and os.sep not in line.split("'")[0], line


def _refused_everywhere(tmp_path, d, capsys, match, name="t.npz"):
    p = _save(tmp_path, d, name)
    with pytest.raises(ValueError, match=match):
        _render(tmp_path, tensor_path=p)
    _refused_cli(tmp_path, p, capsys, match)


def _passes(tmp_path, d, name="ok.npz"):
    res, _, saved = _render(tmp_path, tensor_path=_save(tmp_path, d, name))
    assert TAG.search(saved["name_suffix"])
    return res


# ======================================================= A. scale check
# ---- A1 efl_mm values
@pytest.mark.parametrize("efl", [
    np.float64(0.0), np.float64(-35.0), np.float64(np.nan), np.float64(np.inf),
    np.float64(-np.inf), np.array("abc"), np.array([]), np.array([35.0, 35.0]),
    np.zeros((1, 2)),
], ids=["zero", "neg", "nan", "inf", "-inf", "str-abc", "empty", "2elem", "1x2"])
def test_efl_invalid_refused(tmp_path, capsys, efl):
    match = "has no efl_mm" if np.size(efl) == 0 else "invalid efl_mm"
    _refused_everywhere(tmp_path, _v1d(efl_mm=efl), capsys, match)


@pytest.mark.parametrize("efl", [
    np.array([35.0]), np.array([[35.0]]), np.int64(35), np.float32(35.0),
], ids=["1elem", "1x1", "int", "f32"])
def test_efl_size1_forms_accepted(tmp_path, efl):
    _passes(tmp_path, _v1d(efl_mm=efl))


def test_finding_efl_as_numeric_string_accepted(tmp_path):
    """FINDING: a 0-d unicode efl_mm "35" is cast with float() and accepted.
    Spec §2 item 12 allows it (cast only fails on non-numerics); the README
    implies a number. Harmless: efl_mm never reaches the renderer."""
    _passes(tmp_path, _v1d(efl_mm=np.array("35")))


@pytest.mark.parametrize("efl", [1e306, 5e-324], ids=["huge", "denormal"])
def test_extreme_efl_refused_without_warning(tmp_path, efl):
    p = _save(tmp_path, _v1d(efl_mm=np.float64(efl)))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="scale mismatch|invalid efl_mm"):
            _render(tmp_path, tensor_path=p)
    assert not [x for x in w if issubclass(x.category, RuntimeWarning)], \
        [str(x.message) for x in w]


# ---- A2 corpus_ref_long_edge values (load_tensor runs first)
@pytest.mark.parametrize("cr", [
    np.int64(0), np.int64(-5712), np.float64(np.nan), np.array("abc"),
], ids=["zero", "neg", "nan", "str"])
def test_corpus_ref_invalid_refused_one_line(tmp_path, capsys, cr):
    p = _save(tmp_path, _v1d(corpus_ref_long_edge=cr))
    with pytest.raises((ValueError, convolve.TensorValidationError)):
        _render(tmp_path, tensor_path=p)
    for entry in ("convolve", "cli"):
        code, err, _ = _cli(entry, _argv_refuse(tmp_path, p), capsys)
        assert code == 2
        _one_line(err)


@pytest.mark.xfail(strict=True, raises=OverflowError, reason=(
    "BUG (pre-existing, load_tensor): corpus_ref_long_edge = inf -> int() "
    "raises OverflowError, which load_tensor does not catch and "
    "run_cli_render does not map: traceback, exit 1, instead of one "
    "render: line (convolve.py ~1141, `except (TypeError, ValueError)`)"))
def test_corpus_ref_inf_refused_one_line(tmp_path, capsys):
    p = _save(tmp_path, _v1d(corpus_ref_long_edge=np.float64(np.inf)))
    for entry in ("convolve", "cli"):
        code, err, _ = _cli(entry, _argv_refuse(tmp_path, p), capsys)
        assert code == 2
        _one_line(err)


# ---- A3 pixel pitch shape / dtype
@pytest.mark.parametrize("shape", [(), (1,), (D,), (R + 1, D), (1, 1)],
                         ids=["scalar", "1", "D", "R+1xD", "1x1"])
def test_finding_pitch_shape_unchecked(tmp_path, shape):
    """FINDING: the README says pixel_pitch_um is (R, D), but item 12 checks
    values only, so a scalar or any broadcastable/other shape of the right
    value passes. No mis-render (the renderer never reads the pitch)."""
    _passes(tmp_path, _v1d(pixel_pitch_um=np.full(shape, _exp_pitch(35.0, 5712))))


@pytest.mark.parametrize("shape", [(0,), (R, 0), (0, D)])
def test_empty_pitch_any_shape_is_missing(tmp_path, capsys, shape):
    _refused_everywhere(tmp_path, _v1d(pixel_pitch_um=np.zeros(shape)), capsys,
                        "has no pixel_pitch_um;")


def test_int_pitch_dtype(tmp_path, capsys):
    # efl 1000 mm, corpus_ref 14422 -> exp exactly 100 um
    keys = dict(efl_mm=np.float64(1000.0), corpus_ref_long_edge=np.int64(14422))
    _passes(tmp_path, _v1d(pixel_pitch_um=np.full((R, D), 100, np.int64), **keys))
    _refused_everywhere(tmp_path, _v1d(pixel_pitch_um=np.full((R, D), 101, np.int64),
                                       **keys), capsys, "scale mismatch: pixel_pitch_um")


def test_inf_pitch_cell_refused(tmp_path, capsys):
    p = np.full((R, D), _exp_pitch(35.0, 5712))
    p[1, 3] = np.inf
    _refused_everywhere(tmp_path, _v1d(pixel_pitch_um=p), capsys,
                        "scale mismatch: pixel_pitch_um")


def test_string_pitch_counts_as_missing(tmp_path, capsys):
    _refused_everywhere(tmp_path, _v1d(pixel_pitch_um=np.array(["abc"])), capsys,
                        "tensor 't' has no pixel_pitch_um;")


def test_empty_front_pitch_on_v1_named_refusal(tmp_path, capsys):
    _refused_everywhere(tmp_path, _v1d(front_pixel_pitch_um=np.zeros((0,))), capsys,
                        "tensor 't' ")


def test_v1_wrong_front_pitch_extra_key_refused(tmp_path, capsys):
    # v1 never renders a front block, but a stray wrong front pitch is still refused
    _refused_everywhere(tmp_path, _v1d(front_pixel_pitch_um=np.full((R, 12), 1.0)),
                        capsys, "scale mismatch: front_pixel_pitch_um")


# ---- A4 back vs front pitch on v2
def test_v2_back_wrong_front_right(tmp_path, capsys):
    d = _v2d()
    d["pixel_pitch_um"] = d["pixel_pitch_um"] * 1.5
    _refused_everywhere(tmp_path, d, capsys, "scale mismatch: pixel_pitch_um ")


def test_v2_both_wrong_reports_back_first(tmp_path):
    d = _v2d()
    d["pixel_pitch_um"] = d["pixel_pitch_um"] / 2
    d["front_pixel_pitch_um"] = d["front_pixel_pitch_um"] * 2
    with pytest.raises(ValueError, match="scale mismatch: pixel_pitch_um "):
        _render(tmp_path, tensor_path=_save(tmp_path, d))


def test_v2_nan_front_pitch_refused_one_line(tmp_path, capsys):
    d = _v2d()
    f = np.array(d["front_pixel_pitch_um"])
    f[0, 0] = np.nan
    d["front_pixel_pitch_um"] = f
    p = _save(tmp_path, d)
    with pytest.raises((ValueError, convolve.TensorValidationError)):
        _render(tmp_path, tensor_path=p)
    for entry in ("convolve", "cli"):
        code, err, _ = _cli(entry, _argv_refuse(tmp_path, p), capsys)
        assert code == 2
        _one_line(err)


# ---- A5 wrong polarity + tolerance edges, both directions
EXP = _exp_pitch(35.0, 5712)


@pytest.mark.parametrize("factor,ok", [
    (1 / 1.44, False), (1.44, False),                    # 1.44x too small / too large
    (PF / 1.44, False), (1.44 / PF, False),             # 1.44 vs 1.4422 factor, both ways
    (1 + 0.9e-3, True), (1 - 0.9e-3, True),             # just inside
    (1 + 1.1e-3, False), (1 - 1.1e-3, False),           # just outside
    (5712 / 5976, False), (5976 / 5712, False),         # wrong corpus_ref both ways
], ids=["small1.44", "large1.44", "pf-small", "pf-large", "in+", "in-", "out+",
        "out-", "cr-small", "cr-large"])
@pytest.mark.parametrize("which", ["back-v1", "back-v2", "front-v2"])
def test_pitch_polarity_and_rtol(tmp_path, factor, ok, which):
    if which == "back-v1":
        d = _v1d(pixel_pitch_um=np.full((R, D), EXP * factor))
        key = "pixel_pitch_um"
    else:
        d = _v2d()
        key = "pixel_pitch_um" if which == "back-v2" else "front_pixel_pitch_um"
        d[key] = np.full_like(d[key], EXP * factor)
    if ok:
        _passes(tmp_path, d)
    else:
        with pytest.raises(ValueError, match=f"scale mismatch: {key} "):
            _render(tmp_path, tensor_path=_save(tmp_path, d))


def test_polarity_refusals_one_line_both_entries(tmp_path, capsys):
    for i, f in enumerate((1 / 1.44, 1 - 1.1e-3)):
        _refused_everywhere(tmp_path, _v1d(pixel_pitch_um=np.full((R, D), EXP * f)),
                            capsys, "scale mismatch: pixel_pitch_um", f"p{i}.npz")


def test_single_cell_just_outside_refused(tmp_path):
    p = np.full((R, D), EXP)
    p[R - 1, D - 1] = EXP * (1 - 1.1e-3)
    with pytest.raises(ValueError, match="scale mismatch"):
        _render(tmp_path, tensor_path=_save(tmp_path, _v1d(pixel_pitch_um=p)))


def test_efl_corpus_swap_refused(tmp_path, capsys):
    """efl_mm and corpus_ref_long_edge swapped, pitch left as built: refused."""
    _refused_everywhere(tmp_path, _v1d(efl_mm=np.float64(5712.0),
                                       corpus_ref_long_edge=np.int64(35)),
                        capsys, "scale mismatch: pixel_pitch_um")


def test_finding_cancelling_rescale_passes(tmp_path):
    """FINDING (inherent limit of a consistency check): efl_mm x2 AND
    corpus_ref_long_edge x2 with the pitch unchanged is self-consistent and
    passes, yet pix_scale = long_edge / corpus_ref halves the blur. Only a
    builder that derives all three from the trace can prevent it."""
    res = _passes(tmp_path, _v1d(efl_mm=np.float64(70.0),
                                 corpus_ref_long_edge=np.int64(11424)))
    assert res.diagnostics.resolved["lens"] == "custom"


def test_load_tensor_default_5976_not_used_for_custom(tmp_path, capsys):
    """corpus_ref missing on a file whose pitch matches the 5976 default
    must still be refused (no fallback through load_tensor's default)."""
    d = _v1d(pixel_pitch_um=np.full((R, D), _exp_pitch(35.0, 5976)))
    del d["corpus_ref_long_edge"]
    _refused_everywhere(tmp_path, d, capsys, "has no corpus_ref_long_edge")


# ======================================================= B. identity / tag
@pytest.mark.parametrize("raw", [
    "", "_", "___", "ü日本", "../../etc/passwd", "a/b\\c", "x" * 40, "lens50",
    "_lens35", "lens35_", "x_lens50_y", "LENS50", " ", "-" * 40, "..", "35\n50",
])
def test_lens_name_tag_shape(tmp_path, raw):
    p = _save(tmp_path, _v1d(lens_name=np.array(raw)), "stemX.npz")
    res, msgs, saved = _render(tmp_path, tensor_path=p)
    s = saved["name_suffix"]
    m = TAG.search(s)
    assert m, s
    name = res.diagnostics.resolved["tensor_name"]
    assert re.fullmatch(r"[A-Za-z0-9.-]{1,32}", name), name
    assert m.group(1) == name
    assert m.group(2) == hashlib.sha256(p.read_bytes()).hexdigest()[:8]
    assert "_lens50" not in s and "_lens35" not in s, s
    assert "_lens" not in s, s
    assert os.sep not in name
    if raw == "":
        assert name == "stemX"          # empty lens_name falls back to the stem
    if raw in ("ü日本", " "):
        assert name == "tensor"         # sanitises to empty -> "tensor"


@pytest.mark.parametrize("stem", ["_lens50", "lens35", "x_lens50", "_"])
def test_stem_fallback_never_shipped_suffix(tmp_path, stem):
    _, _, saved = _render(tmp_path, tensor_path=_save(tmp_path, _v1d(), stem + ".npz"))
    s = saved["name_suffix"]
    assert TAG.search(s) and "_lens" not in s, s


def test_lens_name_0d_vs_1elem(tmp_path):
    r0 = _render(tmp_path, tensor_path=_save(tmp_path, _v1d(lens_name=np.array("nm")),
                                             "st0.npz"))[0]
    r1 = _render(tmp_path, tensor_path=_save(tmp_path, _v1d(lens_name=np.array(["nm"])),
                                             "st1.npz"))[0]
    assert r0.diagnostics.resolved["tensor_name"] == "nm"
    assert r1.diagnostics.resolved["tensor_name"] == "st1"


def test_symlink_to_custom_same_tag(tmp_path):
    p = _save(tmp_path, _v1d(), "real.npz")
    ln = tmp_path / "real_link.npz"
    ln.symlink_to(p)
    a = TAG.search(_render(tmp_path, tensor_path=p)[2]["name_suffix"]).group(0)
    b = TAG.search(_render(tmp_path, tensor_path=ln)[2]["name_suffix"]).group(0)
    assert a.split("-")[-1] == b.split("-")[-1]  # same bytes -> same sha8


def test_same_stem_different_bytes_different_tags(tmp_path):
    a = _save(tmp_path / "a", _v1d(lens_name=np.array("same")), "x.npz")
    b = _save(tmp_path / "b", _v1d(lens_name=np.array("same"), extra=np.array(1)), "x.npz")
    ta = TAG.search(_render(tmp_path, tensor_path=a)[2]["name_suffix"]).group(0)
    tb = TAG.search(_render(tmp_path, tensor_path=b)[2]["name_suffix"]).group(0)
    assert ta != tb and ta.startswith("_t-same-") and tb.startswith("_t-same-")


def test_identity_keys_and_loading_line_hold_no_path(tmp_path):
    p = _save(tmp_path, _v1d(lens_name=np.array("/abs/path/" + str(tmp_path))))
    res, msgs, _ = _render(tmp_path, tensor_path=p)
    r = res.diagnostics.resolved
    for k in ("tensor_name", "tensor_sha256", "tensor_schema"):
        assert str(tmp_path) not in r[k] and os.sep not in r[k]
    line = [m for m in msgs if m.startswith("Loading tensor:")]
    assert len(line) == 1
    assert re.search(r" \(name=[A-Za-z0-9.-]{1,32}, sha256=[0-9a-f]{8}\)$", line[0])


# ======================================================= C. shipped pin
@pytest.fixture
def bad_pin(monkeypatch):
    monkeypatch.setitem(art.KERNELS_SHA256, "35", "0" * 64)


def test_pin_symlink_to_shipped_refused(tmp_path, bad_pin):
    ln = tmp_path / "linked.npz"
    ln.symlink_to(art.default_tensor_path("35"))
    with pytest.raises(ValueError, match="shipped lens 35 tensor fails its pin"):
        _render(tmp_path, tensor_path=ln)


def test_pin_dotdot_path_refused(tmp_path, bad_pin):
    sp = art.default_tensor_path("35")
    dotted = sp.parent / ".." / sp.parent.name / sp.name
    assert ".." in str(dotted)
    with pytest.raises(ValueError, match="fails its pin"):
        _render(tmp_path, tensor_path=dotted)


def test_pin_relative_path_refused(tmp_path, bad_pin, monkeypatch):
    sp = art.default_tensor_path("35")
    monkeypatch.chdir(sp.parent)
    with pytest.raises(ValueError, match="fails its pin"):
        _render(tmp_path, tensor_path=Path(sp.name))


def test_pin_copy_elsewhere_is_custom(tmp_path, bad_pin):
    cp = tmp_path / "copy35.npz"
    cp.write_bytes(art.default_tensor_path("35").read_bytes())
    res, _, saved = _render(tmp_path, tensor_path=cp)
    assert res.diagnostics.resolved["lens"] == "custom"
    assert "_t-" in saved["name_suffix"]


@pytest.mark.parametrize("pin", ["KERNELS_SHA256", "KERNELS_FRONT_SHA256"])
@pytest.mark.parametrize("entry", ["convolve", "cli"])
def test_pin_mismatch_cli_one_line(tmp_path, monkeypatch, capsys, pin, entry):
    monkeypatch.setitem(getattr(art, pin), "50", "f" * 64)
    code, err, _ = _cli(entry, _argv_refuse(tmp_path, art.default_tensor_path("50")),
                        capsys)
    assert code == 2
    line = _one_line(err)
    assert line == "render: shipped lens 50 tensor fails its pin; reinstall isummicron"


def test_pin_mismatch_cli_lens_flag(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(art.KERNELS_SHA256, "35", "0" * 64)
    for entry in ("convolve", "cli"):
        code, err, _ = _cli(entry, [str(_img(tmp_path)), "--hdr-source", "none",
                                    "--depth-source", "monocular", "--lens", "35"], capsys)
        assert code == 2
        assert "fails its pin" in _one_line(err)


def test_pin_absent_is_refused(tmp_path, monkeypatch):
    """s39b item 4 (U-2): a registry entry with no pin row is refused, not
    skipped (was test_pin_absent_means_no_check)."""
    monkeypatch.delitem(art.KERNELS_SHA256, "35")
    monkeypatch.delitem(art.KERNELS_FRONT_SHA256, "35")
    with pytest.raises(ValueError, match="shipped lens 35 has no pin; reinstall isummicron"):
        _render(tmp_path, lens="35")


def test_v1_registry_entry_is_refused(tmp_path, monkeypatch, capsys):
    """s39b item 4 (was test_finding_v1_registry_entry_skips_pin_and_scale):
    a registry entry whose file is schema 1.0 is refused, with one
    ``render:`` line and exit 2 through both entry points."""
    v1 = _save(tmp_path, _v1d(pixel_pitch_um=np.full((R, D), 1.0)), "reg.npz")
    monkeypatch.setitem(art.LENS_ARTIFACTS, "60", "unused.npz")
    monkeypatch.setitem(art.KERNELS_SHA256, "60", "0" * 64)
    real = art.default_tensor_path
    monkeypatch.setattr(art, "default_tensor_path",
                        lambda lens=art.DEFAULT_LENS: v1 if lens == "60" else real(lens))
    msg = "shipped lens 60 is not a schema 2.0 tensor; reinstall isummicron"
    with pytest.raises(ValueError, match=msg):
        _render(tmp_path, lens="60")
    for entry in ("convolve", "cli"):
        code, err, _ = _cli(entry, [str(_img(tmp_path)), "--hdr-source", "none",
                                    "--depth-source", "monocular", "--lens", "60"], capsys)
        assert code == 2
        assert _one_line(err) == f"render: {msg}"


def test_missing_pin_registry_entry_is_refused(tmp_path, monkeypatch, capsys):
    """s39b item 4 twin: registry key "60" -> a real 35 copy, no pin rows."""
    import shutil

    cp = tmp_path / "psf_lens60_copy.npz"
    shutil.copyfile(art.default_tensor_path("35"), cp)
    monkeypatch.setitem(art.LENS_ARTIFACTS, "60", cp.name)
    real = art.default_tensor_path
    monkeypatch.setattr(art, "default_tensor_path",
                        lambda lens=art.DEFAULT_LENS: cp if lens == "60" else real(lens))
    assert "60" not in art.KERNELS_SHA256 and "60" not in art.KERNELS_FRONT_SHA256
    msg = "shipped lens 60 has no pin; reinstall isummicron"
    with pytest.raises(ValueError, match=msg):
        _render(tmp_path, lens="60")
    for entry in ("convolve", "cli"):
        code, err, _ = _cli(entry, [str(_img(tmp_path)), "--hdr-source", "none",
                                    "--depth-source", "monocular", "--lens", "60"], capsys)
        assert code == 2
        assert _one_line(err) == f"render: {msg}"


@pytest.mark.parametrize("kind", ["pin", "scale"])
def test_debug_env_reraises(tmp_path, monkeypatch, capsys, kind):
    monkeypatch.setenv("ISUMMICRON_DEBUG", "1")
    if kind == "pin":
        monkeypatch.setitem(art.KERNELS_SHA256, "35", "0" * 64)
        p = art.default_tensor_path("35")
    else:
        p = _save(tmp_path, _v1d(pixel_pitch_um=np.full((R, D), EXP * 2)))
    with pytest.raises(ValueError, match="fails its pin|scale mismatch"):
        convolve.main(["--image", *_argv_refuse(tmp_path, p)])
    with pytest.raises(ValueError):
        cli.main(["render", "--image", *_argv_refuse(tmp_path, p)])


# ======================================================= D. bad --lens CLI
@pytest.mark.parametrize("val", ["", " ", "35 ", " 35", "035", "35\n", "50.0",
                                 "Lens35", "35mm", "lens50", "../35"])
@pytest.mark.parametrize("entry", ["convolve", "cli"])
def test_bad_lens_one_line(tmp_path, capsys, val, entry):
    code, err, _ = _cli(entry, ["x.heic", "--lens", val], capsys)
    assert code == 2
    line = _one_line(err)
    assert line == (f"render: unknown --lens {val!r}; choose one of "
                    + ", ".join(art.LENS_ARTIFACTS))


@pytest.mark.parametrize("entry", ["convolve", "cli"])
def test_bad_lens_with_tensor_still_one_line(tmp_path, capsys, entry):
    code, err, _ = _cli(entry, ["x.heic", "--lens", "85", "--tensor", "y.npz"], capsys)
    assert code == 2
    assert _one_line(err).startswith("render: unknown --lens '85'")


@pytest.mark.parametrize("entry", ["convolve", "cli"])
def test_good_lens_values_not_refused_by_validate(entry):
    p = convolve.build_parser()
    for v in ("35", "50"):
        convolve._validate_args(p.parse_args(["--image", "x", "--lens", v]), p)


# ======================================================= E. U2 note
@pytest.mark.parametrize("entry", ["convolve", "cli"])
@pytest.mark.parametrize("schema", [1, 2])
def test_u2_note_cli_stdout(tmp_path, capsys, entry, schema):
    p = _save(tmp_path, _v1d() if schema == 1 else _v2d(), f"u{schema}.npz")
    with _Fakes():
        code, err, out = _cli(entry, _argv_lidar(tmp_path, p), capsys)
    assert code == 0, err
    assert out.count(U2_NOTE) == (1 if schema == 1 else 0), out
    assert U2_NOTE not in err


def test_u2_note_api_once_and_not_in_warnings(tmp_path):
    p = _save(tmp_path, _v1d())
    res, msgs, _ = _render(tmp_path, tensor_path=p)
    assert msgs.count(U2_NOTE) == 1
    assert U2_NOTE not in res.diagnostics.warnings
    assert not any("schema 1.0" in w for w in res.diagnostics.warnings)
    _, msgs, _ = _render(tmp_path, tensor_path=p, front_focus=False)
    assert msgs.count(U2_NOTE) == 0


def test_u2_note_never_for_shipped_lens(tmp_path):
    for k in ("35", "50"):
        assert _render(tmp_path, lens=k)[1].count(U2_NOTE) == 0


def test_u2_note_text_exact():
    assert convolve._U2_NOTE == U2_NOTE
    assert "front-focus" not in U2_NOTE and "front-pass" not in U2_NOTE


# ======================================================= F. API lens typing
@pytest.mark.parametrize("val", [35, 50, 35.0, "", " 35", "85", b"35", "035", True])
def test_api_bad_lens_value_error(val):
    with pytest.raises(ValueError, match="--lens"):
        RenderOptions(image_path=Path("x.heic"), lens=val)


@pytest.mark.parametrize("val", [["35"], {"35"}], ids=["list", "set"])
def test_api_unhashable_lens_value_error(val):
    with pytest.raises(ValueError, match="--lens"):
        RenderOptions(image_path=Path("x.heic"), lens=val)


def test_api_lens_with_tensor_path_value_error(tmp_path):
    with pytest.raises(ValueError):
        RenderOptions(image_path=Path("x.heic"), lens="50",
                      tensor_path=tmp_path / "t.npz")


def test_api_unknown_lens_with_tensor_path_value_error(tmp_path):
    with pytest.raises(ValueError):
        RenderOptions(image_path=Path("x.heic"), lens="85",
                      tensor_path=tmp_path / "t.npz")


def test_api_numpy_str_lens_accepted():
    assert RenderOptions(image_path=Path("x.heic"), lens=np.str_("50")).lens == "50"
