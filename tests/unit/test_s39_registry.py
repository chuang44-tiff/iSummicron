"""s39 lens registry: live --lens registry, identified --tensor input, export contract.

Spec: doc/plan/phase2/section39_lens-registry/locked-spec-s39-final.md §4.2.
"""
from __future__ import annotations

import functools
import hashlib
import inspect
import os
import re
import subprocess
import sys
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
    FIXTURE_PITCH_FACTOR,
    U2_NOTE,
    fixture_pitch_um,
    make_synthetic_v1_dict,
    make_synthetic_v2_dict,
)

N = 32
R = 2
TAG = re.compile(r"_t-([A-Za-z0-9.-]{1,32})-([0-9a-f]{8})")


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


def _save(tmp_path, d, name="t.npz"):
    p = tmp_path / name
    np.savez(str(p), **d)
    return p


def _img(tmp_path):
    p = tmp_path / "i.png"
    rng = np.random.default_rng(1)
    Image.fromarray((rng.random((N, N, 3)) * 127).astype(np.uint8), "RGB").save(p)
    return p


def _render(tmp_path, *, fake=True, **kw):
    """Drive render_image with a LiDAR stand-in. fake=True also fakes the
    pixel stage and the save, and returns the saved kwargs."""
    img = _img(tmp_path)
    depth = np.linspace(0.7, 4.0, N * N, dtype=np.float32).reshape(N, N)
    msgs: list[str] = []
    saved: dict = {}

    def fake_render(image, tensor, **k):
        h, w = image.shape[:2]
        return np.zeros((h, w, 3), np.uint8), np.zeros((h, w, 3), np.float32)

    def fake_save(u8, stem, out_dir, **k):
        saved.update(k)
        return out_dir / "x.jpg"

    if not fake:
        kw.update(save=False, return_linear=True)
    opts = RenderOptions(
        image_path=img, focus_xy=(0.5, 0.5), out_dir=tmp_path / "o",
        depth_source="lidar", depth_guided="off", depth_mapping="diopter",
        depth_gain=1.0, hdr_source="none", tonemap="ci", **kw)
    with patch("summicron.depth.estimate.extract_lidar_depth",
               side_effect=lambda *a, **k: depth.copy()):
        if fake:
            with patch("summicron.render.convolve.render", side_effect=fake_render), \
                 patch("summicron.render.convolve.save_results", side_effect=fake_save):
                res = render_image(opts, on_progress=msgs.append)
        else:
            res = render_image(opts, on_progress=msgs.append)
    return res, msgs, saved


def _cli(entry, argv, capsys):
    full = ["--image", *argv]
    run = (lambda: cli.main(["render", *full])) if entry == "cli" else (
        lambda: convolve.main(full))
    try:
        code = run()
    except SystemExit as e:
        code = e.code
    return code, capsys.readouterr().err


def _argv(tmp_path, tensor):
    return [str(_img(tmp_path)), "--hdr-source", "none", "--depth-source",
            "monocular", "--tensor", str(tensor)]


def _one_line(err, startswith="render: "):
    lines = [ln for ln in err.splitlines() if ln.strip()]
    assert len(lines) == 1, err
    assert lines[0].startswith(startswith), err
    return lines[0]


def _refused_everywhere(tmp_path, d, capsys, match):
    p = _save(tmp_path, d)
    with pytest.raises(ValueError, match=match):
        _render(tmp_path, tensor_path=p)
    for entry in ("convolve", "cli"):
        code, err = _cli(entry, _argv(tmp_path, p), capsys)
        assert code == 2
        assert re.search(match, _one_line(err)), err
        assert str(tmp_path) not in err


# 1
@pytest.mark.parametrize("entry", ["convolve", "cli"])
def test_bad_lens_one_line(entry, capsys):
    code, err = _cli(entry, ["x.heic", "--lens", "85"], capsys)
    assert code == 2
    assert _one_line(err) == ("render: unknown --lens '85'; choose one of "
                              + ", ".join(art.LENS_ARTIFACTS))


# 2
@pytest.mark.parametrize("entry", ["convolve", "cli"])
def test_help_lens_usage_unchanged(entry):
    cmd = ([sys.executable, "-m", "summicron.render.convolve"] if entry == "convolve"
           else [sys.executable, "-m", "summicron.cli", "render"])
    r = subprocess.run([*cmd, "--help"], capture_output=True, text=True)
    assert r.returncode == 0
    assert "[--lens {" + ",".join(art.LENS_ARTIFACTS) + "}]" in " ".join(r.stdout.split())


# 3
def test_registry_live(monkeypatch):
    monkeypatch.setitem(art.LENS_ARTIFACTS, "60", art.LENS_ARTIFACTS["35"])
    assert RenderOptions(image_path=Path("x.heic"), lens="60").lens == "60"
    p = convolve.build_parser()
    convolve._validate_args(p.parse_args(["--image", "x", "--lens", "60"]), p)
    with pytest.raises(ValueError, match="--lens"):
        RenderOptions(image_path=Path("x.heic"), lens="85")
    with pytest.raises(SystemExit):
        convolve._validate_args(p.parse_args(["--image", "x", "--lens", "85"]), p)


# 4
def test_default_tensor_path_signature():
    assert str(inspect.signature(art.default_tensor_path)) == "(lens: 'str' = '35') -> 'Path'"


# 5
def test_suffix_shipped(tmp_path):
    for lens, want in ((None, ""), ("35", ""), ("50", "_lens50")):
        _, _, saved = _render(tmp_path, lens=lens)
        s = saved["name_suffix"]
        assert "_t-" not in s
        assert ("_lens50" in s) == (want != "")
        assert s.count("_lens") == (1 if want else 0)


# 6
def test_custom_tag_never_shadows(tmp_path):
    shipped = art.default_tensor_path("50")
    copy = tmp_path / "psf_lens50.npz"
    copy.write_bytes(shipped.read_bytes())
    res, _, saved = _render(tmp_path, tensor_path=copy, fake=True)
    s = saved["name_suffix"]
    assert re.search(r"_t-psf-lens50-[0-9a-f]{8}", s), s
    assert "_lens50" not in s
    assert res.diagnostics.resolved["lens"] == "custom"
    for nm, want in (("35", "_t-35-"), ("x_lens50", "_t-x-lens50-")):
        p = _save(tmp_path, _v1d(lens_name=np.array(nm)), "n.npz")
        sha8 = hashlib.sha256(p.read_bytes()).hexdigest()[:8]
        _, _, saved = _render(tmp_path, tensor_path=p)
        assert (want + sha8) in saved["name_suffix"]
        assert "_lens" not in saved["name_suffix"]


# 7
def test_custom_tag_identity(tmp_path):
    def tag(d, name):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        p = _save(tmp_path, d, name)
        return TAG.search(_render(tmp_path, tensor_path=p)[2]["name_suffix"]).group(0)

    a = tag(_v1d(extra=np.array(1)), "same.npz")
    b = tag(_v1d(extra=np.array(2)), "same.npz")
    assert a != b
    (tmp_path / "x").mkdir()
    p1 = _save(tmp_path, _v1d(), "one.npz")
    p2 = tmp_path / "x" / "one.npz"
    p2.write_bytes(p1.read_bytes())
    assert (TAG.search(_render(tmp_path, tensor_path=p1)[2]["name_suffix"]).group(1, 2)
            == TAG.search(_render(tmp_path, tensor_path=p2)[2]["name_suffix"]).group(1, 2))
    (tmp_path / "a").mkdir()
    v1 = _save(tmp_path, _v1d(), "a/same.npz")
    v2 = _save(tmp_path, _v2d(), "same.npz")
    t1 = TAG.search(_render(tmp_path, tensor_path=v1)[2]["name_suffix"]).group(0)
    t2 = TAG.search(_render(tmp_path, tensor_path=v2)[2]["name_suffix"]).group(0)
    assert t1 != t2


# 8
@pytest.mark.parametrize("raw", [
    np.array(b"abc"), np.array(7), np.array(["a", "b"]),
    np.array({"a": 1}, dtype=object),
])
def test_lens_name_fallback_still_renders(tmp_path, raw):
    p = _save(tmp_path, _v1d(lens_name=raw), "stem7.npz")
    res, msgs, saved = _render(tmp_path, tensor_path=p)
    assert "_t-stem7-" in saved["name_suffix"]
    assert res.diagnostics.resolved["tensor_name"] == "stem7"


def test_lens_name_sanitised(tmp_path):
    p = _save(tmp_path, _v1d(lens_name=np.array("../ü x/" + "a" * 100)))
    name = _render(tmp_path, tensor_path=p)[0].diagnostics.resolved["tensor_name"]
    assert re.fullmatch(r"[A-Za-z0-9.-]{1,32}", name)
    p = _save(tmp_path, _v1d(lens_name=np.array("_")))
    assert _render(tmp_path, tensor_path=p)[0].diagnostics.resolved["tensor_name"] == "-"
    p = _save(tmp_path, _v1d(lens_name=np.array("")), "e.npz")
    assert _render(tmp_path, tensor_path=p)[0].diagnostics.resolved["tensor_name"] == "e"
    assert convolve._sanitise_name("") == "tensor"


# 9
def test_resolved_identity_keys(tmp_path):
    keys = ("tensor_name", "tensor_sha256", "tensor_schema")
    for i, d in enumerate((_v1d(), _v2d())):
        p = _save(tmp_path, d, f"k{i}.npz")
        r = _render(tmp_path, tensor_path=p)[0].diagnostics.resolved
        assert r["lens"] == "custom"
        assert re.fullmatch(r"[0-9a-f]{64}", r["tensor_sha256"])
        assert r["tensor_sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
        assert r["tensor_schema"] == ("2.0" if i else "1.0")
        for k in keys:
            assert str(tmp_path) not in r[k] and os.sep not in r[k]
    assert "tensor_kernels_sha256" in r
    r = _render(tmp_path, lens="35")[0].diagnostics.resolved
    assert not [k for k in r if k.startswith("tensor_")]


# 10
def test_loading_line_identity(tmp_path):
    p = _save(tmp_path, _v1d(), "ld.npz")
    sha8 = hashlib.sha256(p.read_bytes()).hexdigest()[:8]
    _, msgs, _ = _render(tmp_path, tensor_path=p)
    assert f"Loading tensor: {p} (name=ld, sha256={sha8})" in msgs
    _, msgs, _ = _render(tmp_path, lens="35")
    assert f"Loading tensor: {art.default_tensor_path('35')}" in msgs


# 11
@pytest.mark.parametrize("pin", ["KERNELS_SHA256", "KERNELS_FRONT_SHA256"])
def test_shipped_pin_mismatch_refused(tmp_path, monkeypatch, capsys, pin):
    monkeypatch.setitem(getattr(art, pin), "35", "0" * 64)
    with pytest.raises(ValueError, match="fails its pin"):
        _render(tmp_path, lens="35")
    with pytest.raises(ValueError, match="fails its pin"):
        _render(tmp_path, tensor_path=art.default_tensor_path("35"))
    code, err = _cli("convolve", _argv(tmp_path, art.default_tensor_path("35")), capsys)
    assert code == 2
    assert "fails its pin" in _one_line(err)


# 12
def test_v1_stored_sha(tmp_path):
    from summicron.psf_model import ray_kernel as rk

    d = _v1d()
    good = rk.array_sha256(d["kernels"].astype(np.float32))
    with pytest.raises(convolve.TensorValidationError):
        convolve.load_tensor(_save(tmp_path, {**d, "kernels_sha256": np.array("0" * 64)}))
    p = _save(tmp_path, {**d, "kernels_sha256": np.array(good)}, "g.npz")
    t = convolve.load_tensor(p)
    assert set(t) == set(convolve.load_tensor(_save(tmp_path, d, "n.npz")))
    r = _render(tmp_path, tensor_path=p)[0].diagnostics.resolved
    assert r["tensor_kernels_sha256"] == good


# 13
def test_v1_front_focus_note_once(tmp_path):
    def run(d, **kw):
        res, msgs, _ = _render(tmp_path, tensor_path=_save(tmp_path, d), fake=False, **kw)
        return res, msgs

    r_on, m_on = run(_v1d())
    assert m_on.count(U2_NOTE) == 1
    assert not any("front" in w for w in r_on.diagnostics.warnings)
    r_off, m_off = run(_v1d(), front_focus=False)
    assert m_off.count(U2_NOTE) == 0
    assert run(_v2d())[1].count(U2_NOTE) == 0
    assert r_on.output_u8.tobytes() == r_off.output_u8.tobytes()
    assert r_on.output_linear.tobytes() == r_off.output_linear.tobytes()


# 14
def test_shipped_pass_scale_check():
    for k in art.LENS_ARTIFACTS:
        f = convolve._npz_facts(art.default_tensor_path(k).read_bytes())
        for key in ("pixel_pitch_um", "front_pixel_pitch_um"):
            exp = float(f["efl_mm"]) * 1000 * 1.4422 / int(f["corpus_ref_long_edge"])
            assert np.max(np.abs(f[key] - exp)) / exp < 1e-12


def _mut_pitch2(d):
    d["pixel_pitch_um"] = d["pixel_pitch_um"] * 2


def _mut_front2(d):
    d["front_pixel_pitch_um"] = d["front_pixel_pitch_um"] * 2


def _mut_nan(d):
    p = np.array(d["pixel_pitch_um"])
    p[0, 1] = np.nan
    d["pixel_pitch_um"] = p


def _mut_pitch144(d):
    d["pixel_pitch_um"] = np.full_like(d["pixel_pitch_um"],
                                       fixture_pitch_um(5712) * 1.44 / 1.4422)


@pytest.mark.parametrize("mut,schema,match", [
    (_mut_pitch2, 1, "scale mismatch: pixel_pitch_um"),
    (_mut_front2, 2, "scale mismatch: front_pixel_pitch_um"),
    (_mut_nan, 1, "scale mismatch: pixel_pitch_um"),
    (_mut_pitch144, 1, "scale mismatch"),
    (lambda d: d.update(efl_mm=np.float64(0)), 1, "invalid efl_mm"),
    (lambda d: d.update(efl_mm=np.float64("nan")), 1, "invalid efl_mm"),
    (lambda d: d.update(efl_mm=np.array([35.0, 35.0])), 1, "invalid efl_mm"),
])
def test_scale_check_refused(tmp_path, capsys, mut, schema, match):
    d = _v1d() if schema == 1 else _v2d()
    mut(d)
    _refused_everywhere(tmp_path, d, capsys, match)


def test_scale_check_passes_and_corpus_ref(tmp_path, capsys):
    d = _v1d(pixel_pitch_um=np.full((R, 11), 35.0 * 1000 * 34.6125 / 24 / 5712))
    _render(tmp_path, tensor_path=_save(tmp_path, d))
    d = _v1d()
    del d["corpus_ref_long_edge"]
    p = _save(tmp_path, d, "nc.npz")
    assert convolve.load_tensor(p)["corpus_ref_long_edge"] == 5976
    _refused_everywhere(tmp_path, d, capsys, "no corpus_ref_long_edge")
    # W3 shape: override with both pitches recomputed passes; back only is refused
    d2 = _v2d(corpus_ref_long_edge=np.int64(128),
              pixel_pitch_um=np.full((R, 11), fixture_pitch_um(128)))
    with pytest.raises(ValueError, match="scale mismatch: front_pixel_pitch_um"):
        _render(tmp_path, tensor_path=_save(tmp_path, d2, "w3.npz"))
    d2["front_pixel_pitch_um"] = np.full_like(d2["front_pixel_pitch_um"], fixture_pitch_um(128))
    _render(tmp_path, tensor_path=_save(tmp_path, d2, "w3b.npz"))


# 15
@pytest.mark.parametrize("drop,keys", [
    (("efl_mm",), "efl_mm"),
    (("pixel_pitch_um",), "pixel_pitch_um"),
    (("efl_mm", "pixel_pitch_um"), "efl_mm, pixel_pitch_um"),
    (("EMPTY",), "pixel_pitch_um"),
])
def test_missing_efl_or_pitch(tmp_path, capsys, drop, keys):
    d = _v1d()
    for k in drop:
        if k == "EMPTY":
            d["pixel_pitch_um"] = np.zeros((0,))
        else:
            del d[k]
    _refused_everywhere(tmp_path, d, capsys, f"has no {re.escape(keys)};")


# 16
def test_pitch_factor_matches_builder():
    b = Path(__file__).resolve().parents[2] / "scripts/build_psf/build_raytrace_tensor.py"
    if not b.is_file():
        pytest.skip("builder absent (release tree)")
    assert "PITCH_FACTOR = 1.4422" in b.read_text()
    assert convolve._PITCH_FACTOR == FIXTURE_PITCH_FACTOR == 1.4422


# 17
def test_render_args_numpy_free_still():
    code = ("import sys; import summicron.render._render_args; "
            "sys.exit(int('numpy' in sys.modules))")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


# 18
@pytest.mark.parametrize("k", ["35", "50"])
def test_gui_shipped_path_pixels_unchanged(tmp_path, k):
    a = _render(tmp_path, lens=k, fake=False)[0]
    b = _render(tmp_path, tensor_path=art.default_tensor_path(k), fake=False)[0]
    assert a.output_u8.tobytes() == b.output_u8.tobytes()
    assert a.output_linear.tobytes() == b.output_linear.tobytes()
    assert b.diagnostics.resolved["lens"] == "custom"
    assert "tensor_sha256" in b.diagnostics.resolved and "tensor_sha256" not in a.diagnostics.resolved
