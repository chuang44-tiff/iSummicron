"""LiDAR disparity is resized as disparity (1/m) and inverted afterwards."""
import sys
import types

import numpy as np
from PIL import Image

from summicron.depth.estimate import extract_lidar_depth

_RAW = np.array([[255, 255, 0, 0]] * 2, dtype=np.uint8)  # near | far step
_D_MIN, _D_MAX = 0.05, 1.0  # 1/m


class _Depth:
    info = {"metadata": {"d_min": _D_MIN, "d_max": _D_MAX, "representation_type": 1}}

    def __array__(self, dtype=None, copy=None):
        return np.array(_RAW, dtype=dtype)


def _fake_heif(monkeypatch):
    heif = types.SimpleNamespace(info={"depth_images": [_Depth()]})
    monkeypatch.setitem(
        sys.modules, "pillow_heif",
        types.SimpleNamespace(open_heif=lambda *a, **k: heif),
    )


def _disp():
    return (_D_MIN + (_RAW / 255.0) * (_D_MAX - _D_MIN)).astype(np.float32)


def test_resize_happens_in_disparity(monkeypatch):
    _fake_heif(monkeypatch)
    got = extract_lidar_depth("x.heic", target_hw=(4, 16))
    disp = np.asarray(Image.fromarray(_disp(), mode="F").resize((16, 4), Image.BILINEAR))
    np.testing.assert_allclose(got, 1.0 / disp, rtol=1e-6)
    # Halfway in disparity is near the subject, not halfway in metres (10.5 m).
    assert ((got > 1.2) & (got < 3.0)).any()


def test_native_size_is_unchanged(monkeypatch):
    _fake_heif(monkeypatch)
    disp = _D_MIN + (_RAW.astype(np.float32) / 255.0) * (_D_MAX - _D_MIN)
    want = np.clip(1.0 / np.maximum(disp, 1e-6), 0.1, 1e3).astype(np.float32)
    for hw in (None, _RAW.shape):
        np.testing.assert_array_equal(extract_lidar_depth("x.heic", target_hw=hw), want)
