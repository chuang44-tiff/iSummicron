"""Adversarial tests for the s36 zoomed viewer's Python surface (``fullSizeRegion`` tiles, held results).

The page fills the zoomed view from 1024 px tiles on a grid in RENDERED pixels of the held full-size job.
These tests use frames at the real demo sizes (4284 x 5712 portrait, 5712 x 4284 landscape) with a structured
pattern (every pixel's tile and position can be read back), not random noise.
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path

import numpy as np
import pytest
from _s36_adv import REPO, events, req, wait_for
from PIL import Image
from s36_assets import make_assets

from summicron.gui import bridge as bridge_mod
from summicron.gui.bridge import StubBridge, decode_png

TS = 1024
PORTRAIT = (5712, 4284)   # (h, w) of the kitchen frame
LANDSCAPE = (4284, 5712)  # (h, w) of the Christmas frame


def _pattern(h, w, salt):
    """Each pixel encodes its own position (mod 256) plus a per-picture salt, so a misplaced crop is visible."""
    y, x = np.indices((h, w))
    return np.stack([(x + salt) % 256, (y + 3 * salt) % 256, ((x // 97) * 7 + (y // 89) * 13 + salt) % 256],
                    axis=2).astype(np.uint8)


def _assets(root: Path, kitchen=PORTRAIT, christmas=LANDSCAPE) -> Path:
    """The fixture tree with the two full-size pictures of the first focus point at real demo sizes.

    The file names of the two scenes share their stems (``l35_fp0_full``), as the real mock assets do
    (``lens35_fp0_full`` in both scene folders)."""
    make_assets(root)
    m = json.loads((root / "manifest.json").read_text())
    for si, (sid, (h, w)) in enumerate((("kitchen", kitchen), ("christmas", christmas))):
        for li, lens in enumerate(("35", "50")):
            Image.fromarray(_pattern(h, w, 40 * si + 11 * li + 1)).save(root / sid / f"l{lens}_fp0_full.png",
                                                                         compress_level=1)
        m["scenes"][sid]["w"], m["scenes"][sid]["h"] = w, h
    (root / "manifest.json").write_text(json.dumps(m))
    return root


def _src(root, sid, lens):
    return np.asarray(Image.open(root / sid / f"l{lens}_fp0_full.png").convert("RGB"))


def _done(b, j, timeout=60):
    assert wait_for(lambda: any(e["type"] in ("done", "error", "cancelled") and e.get("jobId") == j
                                for e in events(b)), timeout), j
    return next(e for e in events(b) if e.get("jobId") == j and e["type"] in ("done", "error", "cancelled"))


def _full(b, iid, lens="35", size="full"):
    j = b.startFullSize(req(iid, lensId=lens, size=size, forExport=False))["jobId"]
    d = _done(b, j)
    assert d["type"] == "done", d
    return j, d


def _crop(b, j, x, y, w, h):
    r = b.fullSizeRegion(j, x, y, w, h)
    assert "url" in r, r
    return decode_png(b._images.get(r["url"][5:-4]))


def _assemble(b, j, W, H):
    """Fetch the page's tile grid (``needTile``: w = min(TS, W - tx*TS)) and stitch it."""
    out = np.zeros((H, W, 3), np.uint8)
    for ty in range(-(-H // TS)):
        for tx in range(-(-W // TS)):
            w, h = min(TS, W - tx * TS), min(TS, H - ty * TS)
            t = _crop(b, j, tx * TS, ty * TS, w, h)
            assert t.shape == (h, w, 3), (tx, ty, t.shape)
            out[ty * TS:ty * TS + h, tx * TS:tx * TS + w] = t
    return out


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    return _assets(tmp_path_factory.mktemp("zoomadv") / "assets")


@pytest.fixture
def bridge(tree):
    b = StubBridge(tree, time_scale=0.002)
    yield b
    b._close()


# --------------------------------------------------------------------------- tile grid at the real sizes


@pytest.mark.parametrize("sid,shape", [("kitchen", PORTRAIT), ("christmas", LANDSCAPE)])
def test_full_tile_grid_including_partial_last_row_and_column_is_pixel_identical(bridge, tree, sid, shape):
    iid = bridge.openImage(f"demo:{sid}")["imageId"]
    j, d = _full(bridge, iid)
    H, W = shape
    assert (d["h"], d["w"], d["scale"]) == (H, W, 1.0)
    assert W % TS and H % TS  # the last column and row really are partial
    assert np.array_equal(_assemble(bridge, j, W, H), _src(tree, sid, "35"))


@pytest.mark.parametrize("sid", ["kitchen", "christmas"])
def test_reduced_render_tile_grid_is_in_render_pixels(bridge, tree, sid):
    """size 2048: the grid is over done.w x done.h (scale < 1), every tile is a crop of the reduced picture."""
    iid = bridge.openImage(f"demo:{sid}")["imageId"]
    j, d = _full(bridge, iid, size=2048)
    W, H, s = d["w"], d["h"], d["scale"]
    sc = {"kitchen": PORTRAIT, "christmas": LANDSCAPE}[sid]
    assert max(W, H) == 2048 and s < 1 and abs(s * max(sc) - 2048) < 1
    assert (H > W) == (sc[0] > sc[1]), "reduced picture keeps the frame's orientation"
    whole = _crop(bridge, j, 0, 0, 2048, 2048)  # clamped to the picture
    assert whole.shape == (H, W, 3)
    assert np.array_equal(_assemble(bridge, j, W, H), whole)


def test_reduced_render_of_second_scene_is_not_the_first_scenes_pixels(bridge, tree):
    k = bridge.openImage("demo:kitchen")["imageId"]
    jk, dk = _full(bridge, k, size=2048)
    c = bridge.openImage("demo:christmas")["imageId"]
    jc, dc = _full(bridge, c, size=2048)
    whole = _crop(bridge, jc, 0, 0, 2048, 2048)
    assert whole.shape == (dc["h"], dc["w"], 3), (whole.shape, dc["w"], dc["h"])
    kitchen = _crop(bridge, jk, 0, 0, 2048, 2048)
    assert not np.array_equal(whole[:64, :64], kitchen[:64, :64])


# --------------------------------------------------------------------------- odd boxes


@pytest.mark.parametrize("w,h", [(0, 0), (-5, -5), (0, 300), (-1e9, 7)])
def test_zero_or_negative_size_is_a_one_pixel_minimum_and_stays_exact(bridge, tree, w, h):
    iid = bridge.openImage("demo:kitchen")["imageId"]
    j, _ = _full(bridge, iid)
    src = _src(tree, "kitchen", "35")
    t = _crop(bridge, j, 100, 200, w, h)
    ew, eh = max(int(w), 1), max(int(h), 1)
    assert t.shape == (eh, ew, 3) and np.array_equal(t, src[200:200 + eh, 100:100 + ew])


def test_huge_request_is_capped_at_2048(bridge, tree):
    iid = bridge.openImage("demo:kitchen")["imageId"]
    j, _ = _full(bridge, iid)
    t = _crop(bridge, j, -1e12, 1e12, 1e12, 1e12)
    src = _src(tree, "kitchen", "35")
    assert t.shape == (2048, 2048, 3) and np.array_equal(t, src[PORTRAIT[0] - 2048:, :2048])


@pytest.mark.parametrize("bad", [True, None, "10", [10], float("nan"), float("-inf")])
def test_non_numeric_box_values_are_bad_input(bridge, bad):
    iid = bridge.openImage("demo:kitchen")["imageId"]
    j, _ = _full(bridge, iid)
    for pos in range(4):
        args = [0, 0, 10, 10]
        args[pos] = bad
        assert bridge.fullSizeRegion(j, *args) == {"error": "bad-input"}


# --------------------------------------------------------------------------- concurrency and memory


def test_many_concurrent_tile_requests_all_return_their_own_pixels(bridge, tree):
    iid = bridge.openImage("demo:christmas")["imageId"]
    j35, _ = _full(bridge, iid, "35")
    j50, _ = _full(bridge, iid, "50")
    srcs = {j35: _src(tree, "christmas", "35"), j50: _src(tree, "christmas", "50")}
    H, W = LANDSCAPE
    jobs = [(j, tx, ty) for j in (j35, j50) for ty in range(-(-H // TS)) for tx in range(-(-W // TS))]
    # warm both pictures (cold decoding under concurrency is the separate test below)
    for j in (j35, j50):
        bridge.fullSizeRegion(j, 0, 0, 1, 1)
    res, errs = {}, []
    bar = threading.Barrier(len(jobs))
    gate = threading.Semaphore(16)  # fewer outstanding urls than the 48-entry byte cache holds

    def go(j, tx, ty):
        try:
            bar.wait()
            w, h = min(TS, W - tx * TS), min(TS, H - ty * TS)
            with gate:
                r = bridge.fullSizeRegion(j, tx * TS, ty * TS, w, h)
                res[(j, tx, ty)] = decode_png(bridge._images.get(r["url"][5:-4]))  # fetched at once, as the page does
        except Exception as e:  # noqa: BLE001
            errs.append(repr(e))

    th = [threading.Thread(target=go, args=a) for a in jobs]
    [t.start() for t in th]
    [t.join(120) for t in th]
    assert not errs, errs[:3]
    for (j, tx, ty), t in res.items():
        assert np.array_equal(t, srcs[j][ty * TS:ty * TS + t.shape[0], tx * TS:tx * TS + t.shape[1]]), (j, tx, ty)
    assert len(res) == len(jobs)


def test_concurrent_cold_tile_requests_decode_the_full_size_picture_once(bridge, monkeypatch):
    iid = bridge.openImage("demo:kitchen")["imageId"]
    j, _ = _full(bridge, iid)
    bridge._arrays.clear()
    n = [0]
    real = bridge_mod.decode_png

    def counting(data):
        n[0] += 1
        return real(data)

    monkeypatch.setattr(bridge_mod, "decode_png", counting)
    bar = threading.Barrier(4)

    def go(i):
        bar.wait()
        bridge.fullSizeRegion(j, i * TS, 0, TS, TS)

    th = [threading.Thread(target=go, args=(i,)) for i in range(4)]
    [t.start() for t in th]
    [t.join(60) for t in th]
    assert n[0] == 1, f"{n[0]} decodes of one picture"


# --------------------------------------------------------------------------- superseded, cancelled, lens polarity


def test_cancelled_full_size_job_gives_an_error_never_pixels(bridge):
    iid = bridge.openImage("demo:kitchen")["imageId"]
    j = bridge.startFullSize(req(iid, size="full", forExport=False))["jobId"]
    bridge.cancel(j)
    _done(bridge, j)
    r = bridge.fullSizeRegion(j, 0, 0, 10, 10)
    assert set(r) == {"error"}


def test_superseded_view_job_gives_an_error_never_the_newer_jobs_pixels(bridge, tree):
    iid = bridge.openImage("demo:kitchen")["imageId"]
    a = bridge.startFullSize(req(iid, lensId="35", size="full", forExport=False))["jobId"]
    b2 = bridge.startFullSize(req(iid, lensId="50", size="full", forExport=False))["jobId"]  # supersedes a
    da, db = _done(bridge, a), _done(bridge, b2)
    assert da["type"] == "cancelled" and db["type"] == "done"
    assert set(bridge.fullSizeRegion(a, 0, 0, 10, 10)) == {"error"}
    assert np.array_equal(_crop(bridge, b2, 0, 0, 64, 64), _src(tree, "kitchen", "50")[:64, :64])


def test_region_pixels_follow_the_jobs_lens_after_a_lens_switch(bridge, tree):
    """Wrong-polarity check: the job id of the CURRENT lens returns that lens's pixels, never the other lens's."""
    iid = bridge.openImage("demo:kitchen")["imageId"]
    j35, d35 = _full(bridge, iid, "35")
    j50, d50 = _full(bridge, iid, "50")
    assert (d35["lensId"], d50["lensId"]) == ("35", "50")
    s35, s50 = _src(tree, "kitchen", "35"), _src(tree, "kitchen", "50")
    assert not np.array_equal(s35[:256, :256], s50[:256, :256])
    for (x, y) in ((0, 0), (4 * TS, 5 * TS), (2 * TS, 3 * TS)):
        w, h = min(TS, PORTRAIT[1] - x), min(TS, PORTRAIT[0] - y)
        t50 = _crop(bridge, j50, x, y, w, h)
        assert np.array_equal(t50, s50[y:y + h, x:x + w]) and not np.array_equal(t50, s35[y:y + h, x:x + w])
    # and lens 35 again (the user flips back): the old job id still gives lens 35, not the newest render
    assert np.array_equal(_crop(bridge, j35, 0, 0, 128, 128), s35[:128, :128])


def test_evicted_held_result_is_an_error_not_another_jobs_pixels(bridge):
    """After eight newer full-size results the first one is forgotten: an error, never someone else's crop.
    (The page's reaction to that error is a separate, JS-side finding.)"""
    iid = bridge.openImage("demo:kitchen")["imageId"]
    first, _ = _full(bridge, iid, "35")
    for _ in range(8):
        _full(bridge, iid, "50")
    assert set(bridge.fullSizeRegion(first, 0, 0, 10, 10)) == {"error"}


# --------------------------------------------------------------------------- leftovers of the removed corner sheet


WEB = REPO / "summicron" / "gui" / "web"


def test_no_corner_sheet_code_or_strings_remain():
    assert not (REPO / "summicron" / "gui" / "edgecells.py").exists()
    for f in [*WEB.glob("*.js"), *WEB.glob("*.css"), *WEB.glob("*.html"), REPO / "summicron" / "gui" / "bridge.py"]:
        text = f.read_text()
        # comments and docstrings may record the removal; code may not use the names
        code = re.sub(r'(?s)/\*.*?\*/|//[^\n]*|#[^\n]*|""".*?"""', "", text) if f.suffix != ".html" else text
        for word in ("edgecells", "stripCells", "edgeCells", "loupe", "S-SHEET", "id=\"sheet\"", "#sheet", "S-CELL"):
            assert word not in code, (f.name, word)


def test_key_sheet_has_no_dead_keys():
    src = (WEB / "strings.js").read_text()
    rows = re.search(r'"K-ROWS":\s*\[(.*?)\n\s*\]', src, re.S).group(1)
    keys = [k for k, _ in re.findall(r'\["([^"]+)",\s*"([^"]*)"\]', rows)]
    assert keys, "key rows parsed"
    assert not any(k in ("L", "E", "C", "S", "\\") for k in keys), keys
    app = (WEB / "app.js").read_text()
    assert not re.search(r'case\s+"[le]"\s*:', app)


def test_open_image_no_longer_sends_strip_cells(tree):
    b = StubBridge(tree, time_scale=0.002)
    try:
        r = b.openImage("demo:kitchen")
        assert set(r) == {"imageId", "name", "w", "h", "hasDepth", "originalUrl"}
    finally:
        b._close()
