"""s41 (item 11/12, A1.1): the GUI cap of a coarse-tensor lens (petzval85, pitch x2, max 2713 px, GUI 2048 px).

The synthetic tests make a registry lens look coarse by patching ``_core._tensor_shapes`` (pitch_mult 2,
corpus_ref 2856), so they do not depend on the real petzval85 npz; one test reads the real entry.
"""
from __future__ import annotations

import time

import pytest
from _s36_helpers import FakePool, events, make_bridge, make_real, wait_for

from summicron.gui import _core, bridge, lenses

COARSE = "petzval35"   # a registry lens that the fixtures below pretend is coarse


@pytest.fixture
def coarse(monkeypatch):
    real = _core._tensor_shapes

    def shapes(lens_id):
        t = dict(real(lens_id))
        if lens_id == COARSE:
            t.update(pitch_mult=2, corpus_ref=2856.0)
        return t

    monkeypatch.setattr(_core, "_tensor_shapes", shapes)


def _full(b, o, lens, size="full", **kw):
    r = b.startFullSize({"imageId": o["imageId"], "lensId": lens, "focusXY": [0.4, 0.4], "size": size, **kw})
    assert r["jobId"]
    wait_for(lambda: any(e["type"] in ("done", "error") and e.get("jobId") == r["jobId"] for e in events(b)), 15)
    time.sleep(0.05)
    done = [e for e in events(b, "done") if e["jobId"] == r["jobId"]]
    assert done, events(b)
    notes = [e for e in events(b, "note") if e.get("jobId") == r["jobId"] and e["code"] in ("reduced", "lens-limit")]
    return done[0], notes


def _real(tmp_path, monkeypatch, size):
    return make_real(tmp_path, monkeypatch, pool=FakePool(shape=(240, 320)), size=size)


# ---- _core ------------------------------------------------------------------------------------------------------

def test_lens_cap_px_only_for_coarse(coarse):
    assert _core.lens_cap_px(COARSE) == 2048 == _core.GUI_LENS_CAP_PX
    assert _core.lens_cap_px("35") is None
    assert _core.lens_cap_px("no-such-lens") is None


def test_cap_is_below_the_guard_maximum(coarse):
    from summicron.render import _scale_guard

    assert _core.GUI_LENS_CAP_PX <= _scale_guard.max_long_edge(2856.0, 2) == 2713


def test_auto_long_edge_capped_lens(coarse, monkeypatch):
    monkeypatch.setattr(_core, "physical_memory_bytes", lambda: 64 * 2**30)
    assert _core.auto_long_edge(5712, 4284, COARSE) == (True, 2048)
    assert _core.auto_long_edge(4284, 5712, COARSE) == (True, 2048)
    assert _core.auto_long_edge(2048, 1536, COARSE) == (True, None)     # within the cap: full size
    assert _core.auto_long_edge(1600, 1200, COARSE) == (True, None)
    assert _core.auto_long_edge(5712, 4284, "35")[1] in (None, 4096, 3072)   # an uncapped lens is untouched


def test_auto_long_edge_capped_lens_respects_memory(coarse, monkeypatch):
    monkeypatch.setattr(_core, "physical_memory_bytes", lambda: 1)
    assert _core.auto_long_edge(5712, 4284, COARSE) == (False, None)


# ---- listLenses ---------------------------------------------------------------------------------------------------

def test_list_row_carries_max_long_edge_only_for_the_capped_lens(coarse):
    rows = {r["id"]: r for r in (e.as_json() for e in lenses.list_lenses())}
    assert rows[COARSE]["maxLongEdge"] == 2048
    assert all("maxLongEdge" not in r for k, r in rows.items() if k not in (COARSE, "petzval85"))


def test_other_lenses_rows_unchanged_without_a_capped_lens():
    rows = [e.as_json() for e in lenses.list_lenses() if e.id in ("35", "50", "petzval35")]
    assert rows and all("maxLongEdge" not in r for r in rows)


# ---- RealBridge, G5 table --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("size", ["full", "auto", 4096, 3072, 2048])
def test_real_capped_lens_resolves_to_2048_with_lens_limit(coarse, tmp_path, monkeypatch, size):
    monkeypatch.setattr(_core, "physical_memory_bytes", lambda: 64 * 2**30)
    b, pool, o = _real(tmp_path, monkeypatch, (4284, 5712))
    try:
        done, notes = _full(b, o, COARSE, size)
        assert pool.reqs[-1]["downres"] == 2048
        assert done["reducedBy"] == "lens-limit"
        assert [n["code"] for n in notes] == ["lens-limit"] and notes[0]["params"] == {"px": 2048}
    finally:
        b._close()


def test_real_capped_lens_below_cap_size_is_not_tagged(coarse, tmp_path, monkeypatch):
    b, pool, o = _real(tmp_path, monkeypatch, (4284, 5712))
    try:
        done, notes = _full(b, o, COARSE, 1024)
        assert pool.reqs[-1]["downres"] == 1024
        assert done["reducedBy"] is None and notes == []
    finally:
        b._close()


@pytest.mark.parametrize("size", ["full", "auto", 2048])
def test_real_small_photo_on_capped_lens_stays_full_untagged(coarse, tmp_path, monkeypatch, size):
    monkeypatch.setattr(_core, "physical_memory_bytes", lambda: 64 * 2**30)
    b, pool, o = _real(tmp_path, monkeypatch, (1200, 1600))
    try:
        done, notes = _full(b, o, COARSE, size)
        assert pool.reqs[-1]["downres"] is None
        assert done["reducedBy"] is None and notes == []
    finally:
        b._close()


def test_real_uncapped_lens_unchanged(coarse, tmp_path, monkeypatch):
    b, pool, o = _real(tmp_path, monkeypatch, (4284, 5712))
    try:
        done, notes = _full(b, o, "35", "full")
        assert pool.reqs[-1]["downres"] is None
        assert done["reducedBy"] is None and notes == []
        done, notes = _full(b, o, "35", 2048)
        assert pool.reqs[-1]["downres"] == 2048 and done["reducedBy"] is None and notes == []
    finally:
        b._close()


def test_real_held_result_is_shared_across_sizes(coarse, tmp_path, monkeypatch):
    """full, auto and 4096 all resolve to the same render, so the second one is served from the held result."""
    b, pool, o = _real(tmp_path, monkeypatch, (4284, 5712))
    try:
        _full(b, o, COARSE, "full")
        n = len(pool.reqs)
        key = b._key(bridge._Job("full", o["imageId"], COARSE, (0.4, 0.4), 4096))
        assert key == b._key(bridge._Job("full", o["imageId"], COARSE, (0.4, 0.4), "full"))
        assert len(pool.reqs) == n
    finally:
        b._close()


# ---- StubBridge parity (full, auto, 4096 only) ---------------------------------------------------------------------------

@pytest.mark.parametrize("size", ["full", "auto", 4096, 2048])
def test_stub_capped_lens_mirrors_the_rule(coarse, tmp_path, size):
    b, _ = make_bridge(tmp_path)
    try:
        job = bridge._Job("full", "x", COARSE, (0.4, 0.4), size)
        px = b._target_px(job, False, 5712, 4284)
        assert px == 2048 and b._reduced_by(job, px, False, 5712, 4284) == "lens-limit"
        small = b._target_px(job, False, 1600, 1200)   # a photo within the cap: no clamp, never tagged
        assert small == (None if size in ("full", "auto") else size) and b._reduced_by(job, small, False, 1600, 1200) in (None, "guard")
    finally:
        b._close()


def test_stub_uncapped_and_synthetic_lenses_unchanged(tmp_path):
    b, _ = make_bridge(tmp_path)
    try:
        for lens in ("35", "synth-24"):
            job = bridge._Job("full", "x", lens, (0.4, 0.4), "full")
            assert b._target_px(job, False, 5712, 4284) is None
            assert b._reduced_by(job, None, False, 5712, 4284) is None
        job = bridge._Job("full", "x", "35", (0.4, 0.4), 2048)
        assert b._reduced_by(job, 2048, False, 5712, 4284) is None
    finally:
        b._close()


# ---- the real petzval85 entry -----------------------------------------------------------------------------------------

def test_real_petzval85_entry(monkeypatch):
    monkeypatch.setattr(_core, "physical_memory_bytes", lambda: 64 * 2**30)
    if "petzval85" not in _core.lens_ids():
        pytest.skip("petzval85 is not in the registry yet")
    try:
        _core.tensor_path("petzval85").stat()
    except OSError:
        pytest.skip("petzval85 npz absent")
    assert _core.lens_cap_px("petzval85") == 2048
    rows = {e.id: e.as_json() for e in lenses.list_lenses()}
    assert rows["petzval85"]["maxLongEdge"] == 2048
    assert all("maxLongEdge" not in r for k, r in rows.items() if k != "petzval85")
    assert _core.auto_long_edge(5712, 4284, "petzval85") == (True, 2048)
