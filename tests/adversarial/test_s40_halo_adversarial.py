"""s40 (0.5.5, Part H): the must-fail mutants of locked-spec-r9.md section 5.

Each test installs a mutant by monkeypatching Coder A's functions and asserts that the
named gate FAILS. A mutant that does not fail means the gate is too loose and must be
redesigned before coding continues (spec section 5 preamble).

The mutants that need the kitchen scene (G-H2K "V2b unmasked", G-HSM "the r4 snap build")
are run by ``scripts/s40/gates.py``; they need ``iphoneImage/Demo_input.HEIC`` and the
research snap code.

Patched names (Coder A's, looked up at call time by ``convolve``): ``_halo.spill_taper``,
``_halo.mask_weights``, ``_halo.coverage_combine`` and the ``src_mask`` keyword of
``convolve._layered_gather_diffuse`` (``emit_log=False`` marks the V2b gathers).
"""
from __future__ import annotations

import numpy as np
import pytest

from summicron.render import convolve as cv
from tests.fixtures import halo_truth as ht

pytestmark = pytest.mark.slow


def _halo():
    from summicron.render import _halo as h
    return h


def _taper_mutant(monkeypatch, **mut):
    monkeypatch.setattr(_halo(), "spill_taper", ht.mutant_taper(**mut))


def _bright_renormalised(monkeypatch):
    """The 'bright renormalised' mutant: the combine step divides the bright channel by the
    coverage as well (BRIGHT_NORM = True in effmask2)."""
    monkeypatch.setattr(
        _halo(), "coverage_combine",
        lambda out_m, out_bm, cov, support, fallback: ht.coverage_combine_ref(
            out_m, out_bm, cov, support, fallback, bright_norm=True))


def _v2b_unmasked(monkeypatch):
    """The V2b gathers (emit_log=False) run without the source mask."""
    orig = cv._layered_gather_diffuse

    def gather(**k):
        if not k.get("emit_log", True):
            k["src_mask"] = None
        return orig(**k)
    monkeypatch.setattr(cv, "_layered_gather_diffuse", gather)


# ---- the mutants must fail their gates ---------------------------------------------

def test_mutant_fixed_sigma_fails_g_hr_on_lens_50(monkeypatch):
    ok0, _ = ht.gate_hr("50")
    assert ok0, "the unmutated gate must pass first"
    _taper_mutant(monkeypatch, fixed_sigma=1.0)
    ok, detail = ht.gate_hr("50")
    assert not ok, detail


def test_mutant_fixed_sigma_fails_g_h0d(monkeypatch):
    _taper_mutant(monkeypatch, fixed_sigma=1.0)
    ok, detail = ht.gate_h0d("35")
    assert not ok, detail                      # [m] +.126


def test_mutant_mask_lo_02_fails_g_hk(monkeypatch):
    h = _halo()
    monkeypatch.setattr(h, "mask_weights", lambda dsrc, D_d: ht.mask_weights_ref(dsrc, D_d, lo=0.2))
    ok, detail = ht.gate_hk("35")
    assert not ok, detail


def test_mutant_bright_renormalised_fails_g_hs(monkeypatch):
    _bright_renormalised(monkeypatch)
    ok, detail = ht.gate_hs("35")
    assert not ok, detail                      # [m] +.0035 on the strip


def test_mutant_bright_renormalised_fails_g_he_ea(monkeypatch):
    _bright_renormalised(monkeypatch)
    cases = [("rim", s, o) for s in (2, 3) for o in range(-3, 4)]
    ok, detail = ht.gate_he("35", 100.0, cases=cases)
    assert not ok and detail["EA"] > ht.G.HE_EA, detail     # [m] EA +.042


def test_mutant_binary_j_fails_g_hj(monkeypatch):
    _taper_mutant(monkeypatch, binary_j=True)
    ok, detail = ht.gate_hj("35")
    assert not ok, detail


def test_mutant_wj_lower_edge_01_fails_g_hm(monkeypatch):
    _taper_mutant(monkeypatch, wj_lo=0.1)
    ok, detail = ht.gate_hm("35")
    assert not ok, detail


@pytest.mark.parametrize("mut", [dict(exclude_fm=False), dict(far_keeps_fm=True)],
                         ids=["near_and_far_leak", "far_only_leak"])
def test_mutant_no_front_mask_fails_g_hf_structural(monkeypatch, mut):
    """Both the full mutant and the half-mutant (~fm dropped from far only) fail the set check."""
    _taper_mutant(monkeypatch, **mut)
    ok, detail = ht.gate_hf_struct("35")
    assert not ok, detail


@pytest.mark.parametrize("lens", ht.LENSES)
def test_mutant_raw_sd_no_front_mask_fails_g_h3l_c(monkeypatch, lens):
    # render() hands the taper a depth whose front pixels sit at the focus, so the raw-sD
    # mutant gets the scene's own raw depth injected (see ht.mutant_taper)
    _taper_mutant(monkeypatch, exclude_fm=False, raw_sd=True,
                  depth_override=ht.strap_scene(lens, "hard").depth)
    (a, b, c), detail = ht.gate_h3l(lens, "hard")
    assert not c, detail                       # [m] +.070 .. +.074 vs <= .0054


@pytest.mark.parametrize("edge", ["hard", "ramp10"])
@pytest.mark.parametrize("lens", ht.LENSES)
def test_mutant_v2b_unmasked_fails_g_h3l_b(monkeypatch, lens, edge):
    _v2b_unmasked(monkeypatch)
    (a, b, c), detail = ht.gate_h3l(lens, edge)
    assert not b, detail                       # [m] 1.027 .. 1.048 x today in S_b


@pytest.mark.parametrize("lens", ["35", "petzval35"])
def test_mutant_v2b_unmasked_fails_g_hseam(monkeypatch, lens):
    """On the 3-layer strap today's seam is 0.31 and the unmasked-V2b seam 0.14, so the literal
    "<= today" cannot discriminate there (the kitchen run in scripts/s40/gates.py is the literal
    gate). The fixture gate is the tighter statement the spec's mechanism implies: with H on,
    B_m equals back_out across S_b (<= 1e-5); the mutant breaks it."""
    on = ht.seam_values(lens, "hard", halo="on")
    assert on <= ht.SEAM_ON_MAX, "the unmutated gate must pass first"
    _v2b_unmasked(monkeypatch)
    mut = ht.seam_values(lens, "hard", halo="on")
    assert mut > ht.SEAM_ON_MAX, mut
