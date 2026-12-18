"""Synthetic mock-asset tree for the GUI stub tests (small arrays made at test time, never committed)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

LENSES = ("35", "50")


def _png(path: Path, h: int, w: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(path)


def make_assets(root: Path, full=(240, 320), prev=(120, 160)) -> Path:
    scenes = {}
    for si, sid in enumerate(("kitchen", "christmas")):
        fh, fw = full
        ph, pw = prev
        _png(root / sid / "original.png", ph, pw, si)
        np.save(root / sid / "depth.npy", np.full((8, 8), 1.5 + si, np.float32))
        points = []
        for k, xy in enumerate(((0.4, 0.4), (0.8, 0.7))):
            ent = {"anchorM": 0.6 + k, "xy": list(xy), "id": f"fp{k}", "lenses": {}}
            for li, lens in enumerate(LENSES):
                _png(root / sid / f"l{lens}_fp{k}_prev.png", ph, pw, 10 + k + li)
                e = {"preview": f"{sid}/l{lens}_fp{k}_prev.png", "previewShape": [ph, pw], "full": None}
                if k == 0:
                    _png(root / sid / f"l{lens}_fp{k}_full.png", fh, fw, 20 + li)
                    e["full"] = f"{sid}/l{lens}_fp{k}_full.png"
                ent["lenses"][lens] = e
            points.append(ent)
        scenes[sid] = {"id": sid, "name": f"{sid}.heic", "w": fw, "h": fh, "previewW": pw, "previewH": ph,
                       "original": f"{sid}/original.png", "depth": f"{sid}/depth.npy",
                       "focusPoints": points, "hasDepth": True,
                       "settings": {"depth": "lidar", "hdr": "macos", "toneMatched": True, "engine": "tiled"}}
    (root / "manifest.json").write_text(json.dumps({"manifestVersion": 1, "demoPredates": True, "scenes": scenes}))
    return root
