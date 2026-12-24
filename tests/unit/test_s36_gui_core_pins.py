"""Signature pins of the core callables the GUI uses (read only, through summicron.gui._core)."""
import inspect

from summicron.gui import _core

PINS = {
    "load_image": "(path: 'str | Path') -> 'np.ndarray'",
    "downres_array": "(image: 'np.ndarray', target_long_edge: 'int') -> 'np.ndarray'",
    "extract_lidar_depth": ("(heic_path: 'str | Path', target_hw: 'tuple[int, int] | None' = None, *, "
                            "depth_guided: 'str' = 'off', depth_matte: 'str' = 'off') -> 'np.ndarray | None'"),
    "_estimate_peak_bytes": ("(h: 'int', w: 'int', d: 'int', *, occlusion: 'bool' = False, kernel_size: 'int' = 183, "
                             "n_radial: 'int' = 12, slab_batch_size: 'int | None' = None, "
                             "front_slabs: 'int' = 0, front_kernel_size: 'int' = 183, "
                             "engine: 'str' = 'reference', back_halo: 'bool' = False, edge_layers: 'bool' = False) -> 'int'"),
    "default_tensor_path": "(lens: 'str' = '35') -> 'Path'",
    "render_image": ("(opts: 'RenderOptions', *, on_progress: 'Callable[[str], None] | None' = None, "
                     "cancel: 'threading.Event | None' = None, _eval_sink: 'dict | None' = None) -> 'RenderResult'"),
}


def test_signatures_pinned():
    got = _core.pinned_callables()
    assert set(got) == set(PINS)
    for name, sig in PINS.items():
        assert str(inspect.signature(got[name])) == sig, name


def _renderer_derivation(lens_id, h, w):
    """What ``convolve.render`` passes to its second ``_memory_guard`` (front block present), read from load_tensor."""
    from summicron.render import _halo
    from summicron.render.convolve import _EDGE_LAYERS_BLEND, _estimate_peak_bytes, load_tensor

    t = load_tensor(_core.tensor_path(lens_id))
    ref = t["corpus_ref_long_edge"]
    ps = max(h, w) / ref

    def scaled(k):
        return max(3, int(round(k * ps)) | 1) if ps < 0.95 else int(k)

    f = t["front"]
    too_strong = _halo.auto_too_strong(_halo.lsf_slope(t))
    geom = dict(kernel_size=scaled(int(t["kernels"].shape[2])), n_radial=int(t["kernels"].shape[0]),
                front_kernel_size=scaled(int(f["box"])), engine="tiled")
    d = int(t["kernels"].shape[1])
    est = _estimate_peak_bytes(h, w, d, front_slabs=int(f["kernels"].shape[1]) + 1,
                               back_halo=not too_strong, **geom)
    # s42: edge layers act for every lens; their guard runs when the photo has a depth step
    # s44: the default blended PSF angles add the guard's layer term
    return max(est, _estimate_peak_bytes(h, w, d, edge_layers=True, **geom) + _EDGE_LAYERS_BLEND)


def test_gui_estimate_replicates_the_renderers_front_derivation():
    for lens_id in _core.lens_ids():
        for h, w in ((1536, 2048), (3072, 4096), (4284, 5712), (600, 800)):
            assert _core.estimate_peak_bytes(h, w, lens_id) == _renderer_derivation(lens_id, h, w), (lens_id, h, w)


def test_front_slabs_and_box_come_from_the_tensor():
    t = _core._tensor_shapes("35")
    assert (t["front_slabs"], t["front_k"]) == (13, 251)      # 12 front rows plus the focus row; box 251
    assert _core._tensor_shapes("50")["front_k"] == 243
