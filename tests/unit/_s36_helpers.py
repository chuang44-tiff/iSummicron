"""Shared helpers for the section 36 GUI tests."""
from __future__ import annotations

import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests" / "fixtures"))

from s36_assets import make_assets  # noqa: E402

from summicron.gui.bridge import StubBridge  # noqa: E402


def make_bridge(tmp_path, scale=0.01, **kw):
    root = make_assets(tmp_path / "assets")
    b = StubBridge(root, time_scale=scale, **kw)
    opened = b.openImage("demo:kitchen")
    return b, opened["imageId"]


def wait_for(pred, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def events(b, kind=None):
    ev = list(b._sent)
    return [e for e in ev if kind is None or e["type"] == kind]


# --------------------------------------------------------------------------- RealBridge fakes (Phase W)

import threading  # noqa: E402

import numpy as np  # noqa: E402

LINES = ["Loading image: demo.heic", "Downres: 5712x4284 -> 2048x1536", "Loading tensor: demo.npz",
         "Extracting LiDAR depth (target=2048x1536)...",
         "Resolved: hdr_source=macos depth_source=lidar depth_guided=on depth_mapping=diopter tonemap=input-lut",
         "  diopter: anchor_m=0.6180 gain=1.000 cap=1.3786 (physical)",
         "  front-focus: signed (schema 2.0), front_px=85628 (2.722%), max_dp=0.055 D, front_nodes=12, beyond_nearest_node=0.000%",
         "  Slab 1/3", "  Slab 2/3", "  Slab 3/3",
         "  layered_gather: active_slabs=7/11, acc_alpha mean=1.000, holes=0 pixels",
         "  front-pass: active_front_slabs=1/12, K=91",
         "  front-composite: front_px=2.722%, front_slabs=1/12, coverage_min=0.9840, front_energy_ratio=1.0051",
         "Done."]


class FakePool:
    """Stands in for ``worker.RenderPool`` (the frozen interface: run, cancel, close)."""

    def __init__(self, result=None, lines=LINES, hold: threading.Event | None = None, shape=(120, 160)):
        self.reqs: list[dict] = []
        self.cancels = 0
        self.closed = False
        self.result = result
        self.lines = lines
        self.hold = hold              # when set: run() blocks until cancel() or the event is set
        self.shape = shape
        self._cancel = threading.Event()
        self.active = 0
        self.max_active = 0

    def run(self, req, on_line):
        from PIL import Image

        self.reqs.append(dict(req))
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self._cancel.clear()
        try:
            for ln in self.lines:
                on_line(ln)
            if self.hold is not None:
                while not (self._cancel.is_set() or self.hold.is_set()):
                    time.sleep(0.005)
                if self._cancel.is_set():
                    return {"status": "cancelled"}
            if callable(self.result):
                return self.result(req)
            if self.result is not None:
                return self.result
            h, w = self.shape
            if req["downres"] and max(h, w) > req["downres"]:
                s = req["downres"] / max(h, w)
                h, w = max(1, round(h * s)), max(1, round(w * s))
            rng = np.random.default_rng(len(self.reqs))
            Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(req["out_png"])
            return {"status": "done", "png_path": req["out_png"], "w": w, "h": h, "scale": round(max(h, w) / 320, 4),
                    "meta": {"anchor_m": 0.618, "settings": {"depth": "lidar", "hdr": "macos", "toneMatched": True,
                                                              "engine": req["engine"]}}}
        finally:
            self.active -= 1

    def cancel(self):
        self.cancels += 1
        self._cancel.set()

    def close(self):
        self.closed = True
        self._cancel.set()


def make_real(tmp_path, monkeypatch, pool=None, depth=2.5, size=(240, 320), **kw):
    """A RealBridge over a FakePool and a fake photo probe (no HEIC, no renderer)."""
    from summicron.gui import _core
    from summicron.gui.bridge import RealBridge

    h, w = size

    def probe(path, display_px=2048):
        d = None if depth is None else np.full((8, 8), depth, np.float32)
        return _core.Photo(w, h, np.zeros((h // 2, w // 2, 3), np.uint8), d)

    monkeypatch.setattr(_core, "probe_photo", probe)
    photo = tmp_path / "photo.heic"
    photo.write_bytes(b"x")
    pool = pool or FakePool(shape=size)
    b = RealBridge(pool=pool, **kw)
    opened = b.openImage(str(photo))
    return b, pool, opened
