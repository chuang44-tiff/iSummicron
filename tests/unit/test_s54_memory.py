"""Memory savers that must not change any output. Small synthetic inputs only."""
import itertools
import os

import numpy as np
import pytest

from summicron.gui import _core, worker
from summicron.render import _front, _layers
from summicron.render import convolve as cv

_H, _W = 64, 160


def _toy_tensor():
    def disc(sigma):
        r = np.arange(-10, 11)
        k = np.exp(-(r[:, None] ** 2 + r[None, :] ** 2) / (2 * sigma ** 2))
        return (k / k.sum()).astype(np.float32)

    delta = np.zeros((21, 21), np.float32)
    delta[10, 10] = 1.0

    def stack(ks):
        return np.repeat(np.stack(ks)[None], 2, axis=0).astype(np.float32)

    return {"kernels": stack([delta, disc(2.0), disc(3.0)]),
            "object_distances_m": [0.7, 1 / (1 / 0.7 - 0.5), 1 / (1 / 0.7 - 1.2)],
            "front": {"kernels": stack([disc(2.5)]), "signed_diopters": np.array([1.0])}}


def _layered(gather=None, blended=False):
    """Three flat bands (near, middle, far) cut twice. ``blended``: every
    pixel between two of the 64 wedges, the wedges going round the frame."""
    rng = np.random.default_rng(3)
    img = rng.uniform(0.0, 0.8, (_H, _W, 3)).astype(np.float32)
    D = np.full((_H, _W), 1.2, np.float32)
    D[:, :50], D[:, 50:100] = -1.0, 0.5
    zeros = np.zeros((_H, _W), np.int32)
    wedge = _geometry(_H, _W)[1] if blended else zeros
    out, _ = _layers.render_layered(
        img, D, [-0.25, 0.85], bright_weight=np.zeros((_H, _W), np.float32),
        bright_thresh=1.0, gain=1.0, tensor=_toy_tensor(),
        radial_frac_map=zeros.astype(np.float32), r_centers=np.array([0.25, 0.75]),
        wedge_idx=wedge, pix_scale=1.0, gather=gather)
    return out


def test_freed_memory_is_released_before_every_peel_and_blur(monkeypatch):
    events = []

    def spy(name, real):
        def run(*args, **kwargs):
            events.append(name)
            try:
                return real(*args, **kwargs)
            finally:
                events.append("end")
        return run

    monkeypatch.setattr(_front, "_release_freed_memory", lambda: events.append("release"))
    monkeypatch.setattr(_layers, "peel", spy("peel", _layers.peel))
    monkeypatch.setattr(_layers, "blur_surface", spy("blur", _layers.blur_surface))
    _layered()

    steps, since = [], []
    for e in events:
        if e in ("peel", "blur"):
            steps.append(e)
            assert "release" in since, f"no release before step {len(steps)} ({e})"
        if e == "end":
            since = []
        else:
            since.append(e)
    assert steps == ["peel", "blur", "peel", "blur", "blur"]


def test_layered_output_does_not_depend_on_the_release(monkeypatch):
    real = _layered()
    monkeypatch.setattr(_front, "_release_freed_memory", lambda: None)
    assert _layered().tobytes() == real.tobytes()


# --- blended angles: basis planes rebuilt per bin instead of held ------------

_RC = np.array([0.08, 0.3, 0.55, 0.8, 0.95])


def _geometry(h, w):
    ys = np.arange(h, dtype=np.float32) - (h - 1) / 2
    xs = np.arange(w, dtype=np.float32) - (w - 1) / 2
    rf = (np.hypot(ys[:, None], xs[None, :])
          / np.float32(np.hypot((h - 1) / 2, (w - 1) / 2))).astype(np.float32)
    theta = np.arctan2(ys[:, None], xs[None, :])
    wedge = np.mod((theta + np.pi) / (2 * np.pi) * cv.N_ANG_BLEND - 0.5,
                   cv.N_ANG_BLEND).astype(np.float32)
    return rf, wedge


def _pasted(crops, h, w):
    """The plane as the scatter loop puts it together."""
    plane = np.zeros((h, w), np.float32)
    for y0, y1, x0, x1, crop in crops:
        plane[y0:y1, x0:x1] = crop
    return plane


def _held_plane(basis, wedge):
    """The plane from per-angle bounding-box copies, as the builder that held
    them made it."""
    crops = []
    for a in range(cv.N_ANG_BLEND):
        m = (basis > 0) & (cv._angle_weight(wedge, a) > 0)
        rows, cols = np.flatnonzero(m.any(axis=1)), np.flatnonzero(m.any(axis=0))
        if rows.size:
            y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
            crops.append((y0, y1, x0, x1, basis[y0:y1, x0:x1].copy()))
    return _pasted(crops, *basis.shape)


@pytest.mark.parametrize("shape", [(96, 144), (144, 96)])
@pytest.mark.parametrize("rc", [_RC, _RC[:2], _RC[:1]], ids=["5", "2", "1"])
def test_rebuilt_planes_byte_equal_to_held(shape, rc):
    rf, wedge = _geometry(*shape)
    planes = cv._build_basis_crops(rf, rc, wedge)
    dense = cv._radial_basis_weights(rf, rc)
    assert len(planes) == len(rc)
    # iteration must end by itself; islice only keeps a failure from hanging
    got = [_pasted(crops, *shape) for crops in itertools.islice(planes, len(rc) + 1)]
    assert len(got) == len(rc)
    for ri, plane in enumerate(got):
        assert plane.tobytes() == _held_plane(dense[ri], wedge).tobytes()
        assert plane.tobytes() == _pasted(planes[ri], *shape).tobytes()  # again
    for bad in (len(rc), -len(rc) - 1):
        with pytest.raises(IndexError):
            planes[bad]


def test_no_planes_are_held():
    h, w = 96, 144
    rf, wedge = _geometry(h, w)
    planes = cv._build_basis_crops(rf, _RC, wedge)
    for ri in range(len(_RC)):
        planes[ri]                                          # nothing is cached

    def nbytes(v):
        if isinstance(v, np.ndarray):
            return v.nbytes
        if isinstance(v, dict):
            v = list(v.values())
        return sum(map(nbytes, v)) if isinstance(v, (list, tuple)) else 0

    # the bin index (int32) and fraction (float32) per pixel, whatever Nr is
    assert nbytes(vars(planes)) == 2 * h * w * 4


def test_integer_wedges_still_hold_crops():
    rf, wedge = _geometry(96, 144)
    assert isinstance(cv._build_basis_crops(rf, _RC, wedge.astype(np.int32) // 8), list)


# --- reference layer gather: release inside the angle loop --------------------

def _releases(monkeypatch, threshold):
    """Output and release-call count of one blended-angle layered render on the
    reference gather."""
    calls = []
    monkeypatch.setattr(_front, "_release_freed_memory", lambda: calls.append(1))
    monkeypatch.setattr(cv, "_LAYER_RELEASE_PIXELS", threshold)
    return _layered(gather=cv._reference_layers_gather, blended=True), len(calls)


def test_layer_gather_releases_every_few_angles_only_when_large(monkeypatch):
    small, n_small = _releases(monkeypatch, _H * _W + 1)
    large, n_large = _releases(monkeypatch, _H * _W)
    assert large.tobytes() == small.tobytes()
    monkeypatch.setattr(cv, "_LAYER_RELEASE_ANGLES", 10**9)     # no release by angle
    _, n_bins_only = _releases(monkeypatch, _H * _W)
    monkeypatch.setattr(cv, "_LAYER_RELEASE_ANGLES", 1)
    _, n_every = _releases(monkeypatch, _H * _W)
    assert n_small < n_bins_only                                # the per-bin ones
    assert n_bins_only < n_large < n_every                      # plus every 8th angle
    monkeypatch.setattr(cv, "_LAYER_RELEASE_ANGLES", 1)
    assert _releases(monkeypatch, _H * _W + 1)[1] == n_small    # small: none added


# --- on a small Mac the app's render child starts with malloc's large-block cache off ---------

GIB = 1024**3


def _ram(monkeypatch, gib):
    """``gib``: the memory the GUI reads, or an exception it raises instead. Never the real one."""
    def read():
        if isinstance(gib, Exception):
            raise gib
        return int(gib * GIB)

    monkeypatch.setattr(_core, "physical_memory_bytes", read)


@pytest.mark.parametrize("gib,off", [
    (8, True), (16, True), (18, True), (24, True),
    (24 + 1 / GIB, False), (25, False), (32, False), (128, False),
    (OSError("no sysconf"), True), (ValueError("unknown name"), True),
], ids=["8", "16", "18", "24", "just-over-24", "25", "32", "128", "unreadable-os", "unreadable-value"])
def test_the_large_cache_is_off_only_on_a_small_mac(monkeypatch, gib, off):
    monkeypatch.delenv("MallocLargeCache", raising=False)
    _ram(monkeypatch, gib)
    with worker._child_env():
        assert os.environ.get("MallocLargeCache") == ("0" if off else None)
    assert "MallocLargeCache" not in os.environ


@pytest.mark.parametrize("gib", [8, 128])
@pytest.mark.parametrize("own", ["0", "1"])
def test_the_users_own_value_wins(monkeypatch, gib, own):
    monkeypatch.setenv("MallocLargeCache", own)
    _ram(monkeypatch, gib)
    with worker._child_env():
        assert os.environ["MallocLargeCache"] == own
    assert os.environ["MallocLargeCache"] == own


def child_env_job(req, on_line, cancel):
    """``job_fn`` run inside the pool's child: what it was started with."""
    return {"status": "done", "value": os.environ.get("MallocLargeCache"), "pid": os.getpid()}


@pytest.mark.parametrize("gib,own,seen", [(16, None, "0"), (64, None, None), (16, "1", "1")],
                         ids=["small", "large", "set-by-the-user"])
def test_every_render_child_gets_it_and_the_parent_is_left_alone(monkeypatch, tmp_path, gib, own, seen):
    monkeypatch.delenv("MallocLargeCache", raising=False)
    if own is not None:
        monkeypatch.setenv("MallocLargeCache", own)
    _ram(monkeypatch, gib)
    req = {"out_png": str(tmp_path / "out.png")}
    with worker.RenderPool(job_fn=f"{__name__}:child_env_job", recycle_every=1) as pool:
        first = pool.run(req, lambda line: None)
        second = pool.run(req, lambda line: None)           # the replacement child
    assert first["pid"] != second["pid"]
    assert [first["value"], second["value"]] == [seen] * 2
    assert os.environ.get("MallocLargeCache") == own        # the parent's is as it was


@pytest.mark.parametrize("value,mode", [("0", "off"), ("1", "on"), (None, "on")])
def test_the_job_reports_which_way_it_was_started(monkeypatch, tmp_path, value, mode):
    from types import SimpleNamespace

    from summicron.render import api

    monkeypatch.delenv("MallocLargeCache", raising=False)
    if value is not None:
        monkeypatch.setenv("MallocLargeCache", value)
    done = SimpleNamespace(output_u8=np.zeros((4, 6, 3), np.uint8),
                           diagnostics=SimpleNamespace(resolved={}, warnings=()))
    monkeypatch.setattr(api, "render_image", lambda opts, on_progress, cancel: done)
    res = worker.render_job({"image_path": str(tmp_path / "x.heic"), "lens_id": "35", "focus_xy": [0.4, 0.4],
                             "downres": 2048, "engine": "tiled", "out_png": str(tmp_path / "o.png")},
                            lambda line: None, None)
    assert res["meta"]["settings"]["mallocLargeCache"] == mode
