"""The gpu engine's own 2-D FFT (``summicron/render/_gpu_fft.py``).

Truth is a float64 numpy transform. Every gpu test skips where mlx is missing;
no photos and no stored output bytes are used. The first two tests also run
without mlx.
"""
from __future__ import annotations

import ast
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from summicron.render import _gpu_fft as gf

REPO = Path(__file__).resolve().parents[2]
REL_RMS = 2.5e-7


def _mx():
    return pytest.importorskip("mlx.core")


def _rel_rms(got, truth):
    return float(np.sqrt((np.abs(got - truth) ** 2).mean() / (np.abs(truth) ** 2).mean()))


def _images(batch, n, seed=0):
    """Noise with one very bright block per plane."""
    a = np.random.default_rng(seed).uniform(0, 1, (batch, n, n)).astype(np.float32)
    a[:, n // 8: n // 8 + 3, n // 10: n // 10 + 3] = 100.0
    return a


def _spectra(batch, n, seed=0):
    return np.fft.rfft2(_images(batch, n, seed).astype(np.float64)).astype(np.complex64)


def _same(a, b):
    a, b = np.array(a), np.array(b)
    assert a.shape == b.shape and a.dtype == b.dtype, (a.shape, a.dtype, b.shape, b.dtype)
    assert a.tobytes() == b.tobytes()


# -- without mlx -------------------------------------------------------------

def test_module_has_no_import_time_mlx():
    tree = ast.parse(Path(gf.__file__).read_text())
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
            assert not any(n.split(".")[0] == "mlx" for n in names), node.lineno
    code = ("import sys\nimport summicron.render._gpu_fft\n"
            "assert not [m for m in sys.modules if m.split('.')[0] == 'mlx']\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True,
                       text=True, timeout=120, env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, r.stderr


def test_supported_sizes():
    for n in (2, 4, 6, 12, 18, 96, 128, 324, 512, 972, 1024):
        assert gf.supported(n), n
    for n in (0, 1, 3, 9, 27, 40, 45, 50, 98, 1152, 1296, 2048):
        assert not gf.supported(n), n
    assert 16 * gf.N_MAX <= 32768          # threadgroup memory of the two arrays


# -- accuracy ----------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize("n", [2, 4, 6, 12, 18, 96, 128, 192, 216, 256, 324, 512, 972, 1024])
def test_forward_and_inverse_match_float64(n):
    mx = _mx()
    a = _images(3, n) if n >= 24 else np.random.default_rng(n).uniform(0, 1, (3, n, n)).astype(np.float32)
    truth = np.fft.rfft2(a.astype(np.float64))
    assert _rel_rms(np.array(gf.rfft2(mx.array(a))), truth) <= REL_RMS
    spec = truth.astype(np.complex64)
    back = np.fft.irfft2(spec.astype(np.complex128), s=(n, n))
    out = gf.irfft2(mx.array(spec), s=(n, n))
    assert out.dtype == mx.float32
    assert _rel_rms(np.array(out), back) <= REL_RMS


@pytest.mark.gpu
@pytest.mark.parametrize("n", [324, 512])
def test_imaginary_dc_and_nyquist_are_ignored_like_a_real_inverse(n):
    mx = _mx()
    rng = np.random.default_rng(3)
    x = (rng.normal(size=(2, n, n // 2 + 1)) + 1j * rng.normal(size=(2, n, n // 2 + 1)))
    x = x.astype(np.complex64)                   # not the spectrum of a real image
    truth = np.fft.irfft2(x.astype(np.complex128), s=(n, n))
    assert _rel_rms(np.array(gf.irfft2(mx.array(x), s=(n, n))), truth) <= 4 * REL_RMS


@pytest.mark.gpu
@pytest.mark.parametrize("n", [324, 512])
def test_same_result_for_any_batch_size(n):
    mx = _mx()
    a, x = _images(12, n), _spectra(12, n)
    fwd, inv = np.array(gf.rfft2(mx.array(a))), np.array(gf.irfft2(mx.array(x), s=(n, n)))
    for b in (1, 5):
        for i in range(0, 12, b):
            _same(gf.rfft2(mx.array(a[i:i + b])), fwd[i:i + b])
            _same(gf.irfft2(mx.array(x[i:i + b]), s=(n, n)), inv[i:i + b])
    # more leading axes, and none
    _same(gf.rfft2(mx.array(a.reshape(4, 3, n, n))), fwd.reshape(4, 3, n, n // 2 + 1))
    _same(gf.irfft2(mx.array(x[7]), s=(n, n)), inv[7])
    # an input that is not row contiguous
    _same(gf.rfft2(mx.array(np.swapaxes(a, 1, 2).copy()).swapaxes(1, 2)), fwd)


# -- nz and rows -------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize("nz", [0, 1, 66, 67, 323, 324])
def test_nz_rows_are_zero(nz):
    mx = _mx()
    n = 324
    zeroed = _images(3, n)
    zeroed[:, nz:] = 0
    want = gf.rfft2(mx.array(zeroed))
    _same(gf.rfft2(mx.array(zeroed), nz=nz), want)
    junk = zeroed.copy()
    junk[:, nz:] = 7.0                           # beyond nz: counted as zero
    _same(gf.rfft2(mx.array(junk), nz=nz), want)


@pytest.mark.gpu
def test_nz_and_rows_ranges_are_checked():
    mx = _mx()
    a = mx.array(_images(1, 96))
    x = mx.array(_spectra(1, 96))
    for nz in (-1, 97):
        with pytest.raises(ValueError):
            gf.rfft2(a, nz=nz)
    with pytest.raises(TypeError):
        gf.rfft2(a, nz=3.0)
    for rows in ((-1, 4), (0, 0), (0, 97), (90, 7)):
        with pytest.raises(ValueError):
            gf.irfft2(x, s=(96, 96), rows=rows)


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [(0, 1), (95, 1), (30, 31), (31, 30), (66, 258), (0, 324), (323, 1)])
def test_requested_rows_equal_the_full_inverse(rows):
    mx = _mx()
    n = 324
    x = mx.array(_spectra(3, n))
    first, count = rows
    full = np.array(gf.irfft2(x, s=(n, n)))
    part = np.array(gf.irfft2(x, s=(n, n), rows=rows))
    assert part.shape == full.shape
    _same(part[:, first:first + count], full[:, first:first + count])


@pytest.mark.gpu
@pytest.mark.parametrize("tile_n", [96, None])        # None: the production size, 324
def test_undefined_rows_never_reach_the_render(tile_n, monkeypatch):
    mx = _mx()
    from tests.unit.test_s33_gpu_core import _run_gpu
    from tests.unit.test_s33_tiled_core import _scene

    kw = _scene(130, 110, seed=5, K=67)
    extra = {"_tile_n": tile_n} if tile_n else {}
    want, _ = _run_gpu(kw, **extra)
    real, poisoned = gf.irfft2, []

    def poison(X, s, rows=None):
        out = real(X, s=s, rows=rows)
        if rows is None:
            return out
        first, count = rows
        row = mx.arange(s[0])[:, None]
        poisoned.append(rows)
        return mx.where((row >= first) & (row < first + count), out, mx.array(np.nan, mx.float32))

    monkeypatch.setattr(gf, "irfft2", poison)
    got, _ = _run_gpu(kw, **extra)
    assert poisoned, "the engine asked for no row range: this test checks nothing"
    for w, g in zip(want, got):
        assert np.isfinite(g).all()
        _same(g, w)


# -- fallback ----------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize("shape", [
    (40, 40), (45, 45), (98, 98), (1296, 1296), (48, 96), (96, 48),
])
def test_other_shapes_go_to_mx_fft(shape):
    mx = _mx()
    h, w = shape
    a = mx.array(np.random.default_rng(1).uniform(0, 1, (2, h, w)).astype(np.float32))
    before = dict(gf._KERNELS)
    spec = gf.rfft2(a, nz=h)
    _same(spec, mx.fft.rfft2(a))
    _same(gf.irfft2(spec, s=(h, w)), mx.fft.irfft2(spec, s=(h, w)))
    _same(gf.irfft2(spec, s=(h, w), rows=(1, 3)), mx.fft.irfft2(spec, s=(h, w)))
    assert gf._KERNELS == before


@pytest.mark.gpu
def test_padding_truncation_and_other_dtypes_go_to_mx_fft():
    mx = _mx()
    x = mx.array(_spectra(1, 96))
    _same(gf.irfft2(x, s=(128, 128)), mx.fft.irfft2(x, s=(128, 128)))
    a = mx.array(np.random.default_rng(2).integers(0, 9, (96, 96)).astype(np.int32))
    _same(gf.rfft2(a), mx.fft.rfft2(a))


# -- state shared between renders ------------------------------------------

@pytest.mark.gpu
def test_renders_in_a_row_cancel_and_threads_give_the_same_bytes():
    mx = _mx()
    from summicron.render.api import CancelledError
    from tests.unit.test_s33_gpu_core import _run_gpu
    from tests.unit.test_s33_tiled_core import _scene

    kw = _scene(130, 110, seed=7, K=67)
    mx.clear_cache()
    limit = mx.set_cache_limit(1 << 33)
    try:
        def check_limit():
            assert mx.set_cache_limit(1 << 33) == 1 << 33

        first, _ = _run_gpu(kw, _tile_n=96)
        check_limit()
        second, _ = _run_gpu(kw, _tile_n=96)
        check_limit()

        cancel = threading.Event()

        def stop_at_second_slab(msg):
            if msg.startswith("  Slab 2/"):
                cancel.set()

        k = dict(kw, fft_state=None, on_progress=stop_at_second_slab, cancel=cancel)
        from summicron.render import _engine_gpu as eg
        with pytest.raises(CancelledError):
            eg.gpu_layered_gather(**k, _tile_n=96)
        check_limit()
        third, _ = _run_gpu(kw, _tile_n=96)
        check_limit()

        gf._KERNELS.clear()                 # both threads start without kernels
        out, errors = {}, []

        def run(i):
            try:
                out[i] = _run_gpu(kw, _tile_n=96)[0]
            except Exception as e:           # reported in the main thread
                errors.append(e)

        threads = [threading.Thread(target=run, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(300)
        assert not errors, errors
        check_limit()
        for res in (second, third, out[0], out[1]):
            for w, g in zip(first, res):
                _same(g, w)
    finally:
        mx.set_cache_limit(limit)
