"""s41 R-HO: ``back_halo="auto"`` is off for a lens that blurs too strongly (``_halo.AUTO_MAX_SLOPE``).

The rule reads the tensor (``_halo.lsf_slope``), not the lens key. An explicit ``"on"`` still works.
"""
from __future__ import annotations

import contextlib
import io
import warnings
from functools import lru_cache

import numpy as np
import pytest

from summicron.gui import _core, messages
from summicron.render import _halo
from summicron.render import convolve as cv
from summicron.render._artifacts import LENS_ARTIFACTS
from summicron.render._resolve import BACK_HALO_NOTE_ON, BACK_HALO_NOTE_STRONG
from tests.fixtures import halo_truth as ht

WEAK = ("35", "50", "petzval35")
STRONG = ("petzval85",)


@lru_cache(maxsize=None)
def _tensor(lens):
    return ht.tensor(lens)


def _cliff(h=96, w=512):
    """A -0.12 D arm (right half) over a -1.15 D wall, noise texture."""
    img = np.random.default_rng(11).uniform(0.1, 0.9, (h, w, 3)).astype(np.float32)
    sd = np.where(np.arange(w)[None, :] >= w // 2, -0.12, -1.15) * np.ones((h, 1))
    return img, (1.0 / (1.0 / ht.F + sd)).astype(np.float32)


@lru_cache(maxsize=None)
def _render(lens, halo, engine):
    img, depth = _cliff()
    notes = []
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u8, lin = cv.render(img, _tensor(lens), depth_m=depth, back_blend="tent", box_parity="odd",
                            hdr_source="macos", engine=engine, front_focus=True,
                            front_mask=np.zeros(depth.shape, bool), back_halo=halo,
                            on_progress=notes.append)
    return np.asarray(u8), np.asarray(lin), tuple(notes)


def test_every_shipped_lens_is_on_the_expected_side():
    assert set(WEAK) | set(STRONG) == set(LENS_ARTIFACTS)
    for lens in WEAK:
        s = _halo.lsf_slope(_tensor(lens))
        assert s < _halo.AUTO_MAX_SLOPE and not _halo.auto_too_strong(s), (lens, s)
    for lens in STRONG:
        s = _halo.lsf_slope(_tensor(lens))
        assert s > _halo.AUTO_MAX_SLOPE and _halo.auto_too_strong(s), (lens, s)


@pytest.mark.parametrize("engine", ["reference", "tiled"])
def test_petzval85_auto_equals_off_and_prints_the_note_once(engine):
    off = _render("petzval85", "off", engine)
    auto = _render("petzval85", "auto", engine)
    assert auto[0].tobytes() == off[0].tobytes()
    assert auto[1].tobytes() == off[1].tobytes()
    assert auto[2].count(BACK_HALO_NOTE_STRONG) == 1
    assert BACK_HALO_NOTE_ON not in auto[2]
    assert not [n for n in off[2] if "back_halo" in n]


@pytest.mark.parametrize("engine", ["reference", "tiled"])
def test_petzval85_explicit_on_runs_and_differs_from_off(engine):
    off = _render("petzval85", "off", engine)
    on = _render("petzval85", "on", engine)
    assert on[1].tobytes() != off[1].tobytes()
    assert on[2].count(BACK_HALO_NOTE_ON) == 1
    assert BACK_HALO_NOTE_STRONG not in on[2]


@pytest.mark.parametrize("engine", ["reference", "tiled"])
def test_lens35_auto_still_equals_on(engine):
    off = _render("35", "off", engine)
    auto = _render("35", "auto", engine)
    on = _render("35", "on", engine)
    assert auto[1].tobytes() == on[1].tobytes()
    assert auto[1].tobytes() != off[1].tobytes()
    assert auto[2] == on[2]
    assert BACK_HALO_NOTE_STRONG not in auto[2]


def test_gui_estimate_for_petzval85_equals_the_renderers_guard_at_2048():
    h, w = 1536, 2048
    t = _tensor("petzval85")
    ps = w / t["corpus_ref_long_edge"]

    def scaled(k):
        return max(3, int(round(k * ps)) | 1) if ps < 0.95 else int(k)

    f = t["front"]
    kw = dict(kernel_size=scaled(int(t["kernels"].shape[2])), n_radial=int(t["kernels"].shape[0]),
              front_slabs=int(f["kernels"].shape[1]) + 1, front_kernel_size=scaled(int(f["box"])),
              engine="tiled")
    d = int(t["kernels"].shape[1])
    off = cv._estimate_peak_bytes(h, w, d, **kw)
    assert off != cv._estimate_peak_bytes(h, w, d, back_halo=True, **kw)   # the check can tell them apart
    # s42: edge layers act on this lens, so the GUI takes the larger of the two guards
    kw.pop("front_slabs")
    layers = cv._estimate_peak_bytes(h, w, d, edge_layers=True, **kw)
    # s44: the default blended PSF angles add the guard's layer term
    assert _core.estimate_peak_bytes(h, w, "petzval85") == max(off, layers + cv._EDGE_LAYERS_BLEND)


@pytest.mark.parametrize("lens,halo_terms", [("petzval85", False), ("35", True)])
def test_renderer_guard_gets_the_halo_terms_only_when_the_rule_admits(monkeypatch, lens, halo_terms):
    calls = []
    real = cv._memory_guard

    def spy(*a, **k):
        calls.append(k)
        return real(*a, **k)

    monkeypatch.setattr(cv, "_memory_guard", spy)
    _render.__wrapped__(lens, "auto", "tiled")
    assert calls
    assert all(bool(k.get("back_halo", False)) is halo_terms for k in calls)
    assert _core._tensor_shapes(lens)["halo_auto"] is halo_terms


def test_the_new_note_maps_to_a_stage():
    assert BACK_HALO_NOTE_STRONG.startswith("note: back_halo auto -> off (")
    assert "downres" not in BACK_HALO_NOTE_STRONG
    assert messages.map_line(BACK_HALO_NOTE_STRONG) == [{"code": "prepare", "params": {}}]
