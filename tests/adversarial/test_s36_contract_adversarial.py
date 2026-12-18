"""Bridge contract (roadmap section 5) under bad inputs: return ``{error}``, never raise across the bridge.

Also the section 6.3 pixel identity of ``fullSizeRegion`` crops against the source asset.
"""
from __future__ import annotations

import numpy as np
import pytest
from _s36_adv import events, make_bridge, req, wait_for
from PIL import Image

from summicron.gui.bridge import decode_png

NAN, INF = float("nan"), float("inf")
UNHASHABLE = ([1], {"a": 1})


def _call(fn, *a):
    """The bridge must return, not raise."""
    return fn(*a)


def _is_error(r):
    return isinstance(r, dict) and set(r) == {"error"} and isinstance(r["error"], str)


@pytest.fixture
def bridge(tmp_path):
    b, iid = make_bridge(tmp_path, scale=0.01)
    yield b, iid
    b._close()


def _full_done(b, iid):
    j = b.startFullSize(req(iid, size="full"))["jobId"]
    assert wait_for(lambda: any(e["type"] == "done" and e["jobId"] == j for e in events(b)), 20)
    return j, next(e for e in events(b, "done") if e["jobId"] == j)


# --------------------------------------------------------------------------- unknown ids


def test_unknown_image_id_returns_error(bridge):
    b, _ = bridge
    assert _is_error(b.startPreview(req("img-999")))
    assert _is_error(b.startFullSize(req("img-999", size="full")))
    assert _is_error(b.startFullSize(req("img-999", size="full", forExport=True)))
    assert b.focusInfo("img-999", 0.5, 0.5) == {"depthM": None, "snapXY": None}


@pytest.mark.parametrize("params", [None, [], "x", 1, {}, {"imageId": "img-1"}, {"focusXY": [0.5, 0.5]}])
def test_malformed_params_return_error(bridge, params):
    b, _ = bridge
    assert _is_error(b.startPreview(params))
    assert _is_error(b.startFullSize(params))


@pytest.mark.parametrize("jid", ["nope", "", "original:img-1", None, 0])
def test_unknown_job_id_everywhere(bridge, jid):
    b, _ = bridge
    assert b.cancel(jid) is None
    assert b.protect(jid) == {"ok": False}
    assert _is_error(b.saveFullSize(jid))
    assert _is_error(b.fullSizeRegion(jid, 0, 0, 10, 10))


@pytest.mark.parametrize("jid", UNHASHABLE, ids=["list", "dict"])
def test_unhashable_job_id_does_not_raise(bridge, jid):
    b, _ = bridge
    assert b.cancel(jid) is None
    assert b.protect(jid) == {"ok": False}
    assert _is_error(b.saveFullSize(jid))


def test_unknown_lens_id_returns_error(bridge):
    b, iid = bridge
    assert _is_error(b.startPreview(req(iid, lensId="zzz")))


# --------------------------------------------------------------------------- focusXY


@pytest.mark.parametrize("fxy", ["ab", None, 5, {"x": 1}, ["a", "b"], [None, 0.5]])
def test_focus_xy_wrong_type_returns_error(bridge, fxy):
    b, iid = bridge
    assert _is_error(b.startPreview(req(iid, focusXY=fxy)))
    assert _is_error(b.startFullSize(req(iid, focusXY=fxy, size="full")))


@pytest.mark.parametrize("fxy", [[0.5], []], ids=["len1", "len0"])
def test_focus_xy_short_list_returns_error(bridge, fxy):
    b, iid = bridge
    assert _is_error(b.startPreview(req(iid, focusXY=fxy)))


@pytest.mark.parametrize("fxy", [[NAN, 0.5], [0.5, INF], [1.5, 0.5], [-0.1, 0.5], [5, -3]],
                         ids=["nan", "inf", "gt1", "neg", "far"])
def test_focus_xy_out_of_range_returns_error(bridge, fxy):
    b, iid = bridge
    assert _is_error(b.startPreview(req(iid, focusXY=fxy)))


@pytest.mark.parametrize("xy", [(NAN, 0.5), (0.5, NAN)], ids=["nan-x", "nan-y"])
def test_focus_info_nan_does_not_raise(bridge, xy):
    b, iid = bridge
    r = b.focusInfo(iid, *xy)
    assert set(r) == {"depthM", "snapXY"}


@pytest.mark.parametrize("xy", [(0.5, INF), (-INF, 0.5)], ids=["inf", "-inf"])
def test_focus_info_inf_does_not_raise(bridge, xy):
    b, iid = bridge
    assert set(b.focusInfo(iid, *xy)) == {"depthM", "snapXY"}


@pytest.mark.parametrize("xy", [(-5, 0.5), (0.5, 9), ("a", 0.5), (None, None), (True, False)])
def test_focus_info_odd_values_do_not_raise(bridge, xy):
    b, iid = bridge
    r = b.focusInfo(iid, *xy)
    assert set(r) == {"depthM", "snapXY"}


def test_focus_info_unhashable_image_id_does_not_raise(bridge):
    b, _ = bridge
    assert b.focusInfo([1], 0.5, 0.5) == {"depthM": None, "snapXY": None}


# --------------------------------------------------------------------------- size enum


@pytest.mark.parametrize("size", ["huge", None, "", [4096]])
def test_size_wrong_type_returns_error(bridge, size):
    b, iid = bridge
    assert _is_error(b.startFullSize(req(iid, size=size)))


@pytest.mark.parametrize("size", [0, -5, 123, 1e9, True, 4096.5, "4096"], ids=str)
def test_size_outside_enum_returns_error(bridge, size):
    b, iid = bridge
    assert _is_error(b.startFullSize(req(iid, size=size)))


@pytest.mark.parametrize("size", ["full", "auto", 4096, 2048])
def test_size_enum_values_are_accepted(bridge, size):
    b, iid = bridge
    assert "jobId" in b.startFullSize(req(iid, size=size))


# --------------------------------------------------------------------------- fullSizeRegion


@pytest.mark.parametrize("xywh", [(NAN, 0, 10, 10), ("a", 0, 10, 10), (None, 0, 10, 10), (0, 0, INF, 10)],
                         ids=["nan", "str", "none", "inf"])
def test_full_size_region_bad_numbers_do_not_raise(bridge, xywh):
    b, iid = bridge
    j, _ = _full_done(b, iid)
    r = b.fullSizeRegion(j, *xywh)
    assert isinstance(r, dict) and ("error" in r or "url" in r)


@pytest.mark.parametrize("xywh", [(0, 0, 0, 0), (0, 0, -5, -5), (-50, -50, 10 ** 9, 10 ** 9),
                                  (10 ** 9, 10 ** 9, 10, 10), (5.7, 3.2, 10.9, 10.9)])
def test_full_size_region_clamps_and_returns_a_valid_crop(bridge, xywh):
    b, iid = bridge
    j, d = _full_done(b, iid)
    r = b.fullSizeRegion(j, *xywh)
    if "error" in r:
        return
    crop = decode_png(b._images.get(r["url"][5:-4]))
    h, w = crop.shape[:2]
    assert 1 <= w <= min(d["w"], 2048) and 1 <= h <= min(d["h"], 2048)


def test_full_size_region_is_lossless_and_exact(bridge, tmp_path):
    b, iid = bridge
    j, d = _full_done(b, iid)
    src = np.asarray(Image.open(tmp_path / "assets" / "kitchen" / "l35_fp0_full.png").convert("RGB"))
    assert src.shape[:2] == (d["h"], d["w"])
    rng = np.random.default_rng(0)
    boxes = [(0, 0, d["w"], d["h"]), (0, 0, 1, 1), (d["w"] - 1, d["h"] - 1, 1, 1), (d["w"] - 7, 3, 7, 11)]
    boxes += [(int(rng.integers(0, d["w"] - 20)), int(rng.integers(0, d["h"] - 20)), 20, 17) for _ in range(5)]
    for x, y, w, h in boxes:
        r = b.fullSizeRegion(j, x, y, w, h)
        data = b._images.get(r["url"][5:-4])
        crop = decode_png(data)
        assert crop.dtype == np.uint8 and crop.shape == (h, w, 3)
        assert np.array_equal(crop, src[y:y + h, x:x + w]), (x, y, w, h)
        # only IHDR/IDAT/IEND chunks (no colour tags)
        pos, chunks = 8, set()
        while pos < len(data):
            n = int.from_bytes(data[pos:pos + 4], "big")
            chunks.add(data[pos + 4:pos + 8].decode())
            pos += 12 + n
        assert chunks <= {"IHDR", "IDAT", "IEND"}, chunks


def test_full_size_region_edge_clamp_keeps_size_and_stays_exact(bridge, tmp_path):
    b, iid = bridge
    j, d = _full_done(b, iid)
    src = np.asarray(Image.open(tmp_path / "assets" / "kitchen" / "l35_fp0_full.png").convert("RGB"))
    r = b.fullSizeRegion(j, d["w"] - 5, d["h"] - 5, 30, 30)  # past the corner: shifted inside, same size
    crop = decode_png(b._images.get(r["url"][5:-4]))
    assert crop.shape == (30, 30, 3)
    assert np.array_equal(crop, src[d["h"] - 30:, d["w"] - 30:])


def test_full_size_region_on_a_preview_job_is_an_error(bridge):
    b, iid = bridge
    j = b.startPreview(req(iid))["jobId"]
    assert wait_for(lambda: any(e["type"] == "done" and e["jobId"] == j for e in events(b)))
    assert _is_error(b.fullSizeRegion(j, 0, 0, 10, 10))


def test_open_image_odd_paths_do_not_raise(bridge):
    b, _ = bridge
    for p in (None, 123, "", "/nonexistent/../../etc/passwd", "demo:christmas", "Ünïcødé.heic", ["x"]):
        r = b.openImage(p)
        assert isinstance(r, dict) and ("imageId" in r or "error" in r)
        if "imageId" in r:
            assert "stripCells" not in r
