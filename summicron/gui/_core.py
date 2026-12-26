"""The ONLY module of the GUI package that imports ``summicron.render`` or ``summicron.depth`` names.

At first it served lens metadata only; it now also does the photo probe, the memory estimate and
the tiled-refusal preflight (all read-only uses of the renderer). Signatures of every
core callable the GUI uses are pinned by ``test_s36_gui_core_pins.py``
(``pinned_callables``). Imports of the heavy modules are lazy, so importing this module
stays cheap.
"""
from __future__ import annotations

import functools
import os
from pathlib import Path

import numpy as np

from summicron.render import _artifacts

_META_KEYS = ("efl_mm", "epd_mm", "lens_citation", "apertures_assumed", "framing_equiv_focal_mm",
              "schema_version")


def lens_ids() -> list[str]:
    """Lens ids in registry order."""
    return list(_artifacts.LENS_ARTIFACTS)


def tensor_path(lens_id: str) -> Path:
    return _artifacts.default_tensor_path(lens_id)


def kernels_sha256(lens_id: str) -> str | None:
    return _artifacts.KERNELS_SHA256.get(lens_id)


def lens_meta(lens_id: str) -> dict:
    """The npz scalars the rack needs (a missing key is simply absent). Never ``aperture_note``."""
    out: dict = {}
    with np.load(tensor_path(lens_id), allow_pickle=False) as z:
        for k in _META_KEYS:
            if k in z.files:
                v = z[k]
                out[k] = v.item() if v.shape == () else v.tolist()
    return out


def pinned_callables() -> dict:
    """The core callables whose signatures are pinned (resolved lazily)."""
    from summicron.depth.estimate import extract_lidar_depth
    from summicron.render.api import render_image
    from summicron.render.convolve import _estimate_peak_bytes, downres_array, load_image

    return {"load_image": load_image, "downres_array": downres_array,
            "extract_lidar_depth": extract_lidar_depth, "_estimate_peak_bytes": _estimate_peak_bytes,
            "default_tensor_path": _artifacts.default_tensor_path, "render_image": render_image}


def depth_at(grid: np.ndarray, x: float, y: float) -> float | None:
    """Nearest-sample depth in metres of a held depth grid at frame fractions (x, y); None if invalid."""
    h, w = grid.shape[:2]
    xi = int(min(max(round(float(x) * (w - 1)), 0), w - 1))
    yi = int(min(max(round(float(y) * (h - 1)), 0), h - 1))
    v = float(grid[yi, xi])
    return round(v, 3) if np.isfinite(v) and v > 0 else None


# --------------------------------------------------------------------------- photo and memory

DISPLAY_PX = 2048           # the long edge of the registered "before" picture (matches the preview render)
MEM_FRACTION = 0.5          # an auto-started view may use half of the physical memory
K_FACTOR = 1.0              # correction factor k: measured peak / estimate, floored at 1.0
AUTO_EDGES = (None, 4096, 3072)   # full, then 4096, then 3072 (None = no downres)
GUI_LENS_CAP_PX = 2048      # a coarse-pitch lens (tensor pitch_mult > 1) renders at most this long edge in the GUI
TILED_MAX_K = 255           # mirrors summicron.render._tile_schedule.MAX_K (a kernel side above it refuses tiled)


class UnreadableError(Exception):
    """The file could not be decoded as a photo (type only; its text is never shown)."""


class Photo:
    """What ``openImage`` keeps of a photo: size, the display-size original (u8) and the depth grid."""

    def __init__(self, w: int, h: int, original_u8: np.ndarray, depth: np.ndarray | None):
        self.w, self.h, self.original_u8, self.depth = w, h, original_u8, depth


def probe_photo(path, display_px: int = DISPLAY_PX) -> Photo:
    """Load the oriented photo once, keep only the display-size u8 and the depth grid (metres).

    ``depth`` is ``None`` for a photo without LiDAR (the caller refuses it). Raises
    :class:`UnreadableError` when the file cannot be decoded.
    """
    from summicron.depth.estimate import extract_lidar_depth

    from PIL import Image

    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    # The same open as ``load_image`` (so the same oriented frame), but kept in uint8 and resized with the
    # same Lanczos call as ``downres_array``'s LDR path: no float32 copy of the full frame in the parent.
    try:
        with Image.open(str(path)) as im:
            im = im.convert("RGB")
            w, h = im.size
            long_edge = max(h, w)
            if long_edge > int(display_px):
                s = int(display_px) / long_edge
                im = im.resize((max(1, int(round(w * s))), max(1, int(round(h * s)))), Image.LANCZOS)
            u8 = np.asarray(im, dtype=np.uint8).copy()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:   # includes PIL.UnidentifiedImageError
        raise UnreadableError(type(exc).__name__) from None
    try:
        depth = extract_lidar_depth(path)
    except Exception:  # noqa: BLE001  (a file without a HEIF depth image, such as a JPEG, has no LiDAR)
        depth = None
    return Photo(int(w), int(h), u8, None if depth is None else np.asarray(depth, dtype=np.float32))


@functools.lru_cache(maxsize=8)
def _tensor_shapes(lens_id: str) -> dict:
    """Shapes the estimate and the tiled preflight need, from the npz (the only render import is the small ``_halo`` helper)."""
    with np.load(tensor_path(lens_id), allow_pickle=False) as z:
        kernels = z["kernels"]                    # decompressed once
        ks = kernels.shape
        out = {"R": int(ks[0]), "D": int(ks[1]), "kH": int(ks[2]), "kW": int(ks[3]),
               "corpus_ref": float(z["corpus_ref_long_edge"]) if "corpus_ref_long_edge" in z.files else 0.0,
               "pitch_mult": int(z["pitch_mult"]) if "pitch_mult" in z.files else 1,
               "front_slabs": 0, "front_k": 0, "front_square": True}
        if "kernels_front" in z.files:
            fs = z["kernels_front"].shape
            out.update(front_slabs=int(fs[1]) + 1, front_k=int(fs[-1]), front_square=fs[-1] == fs[-2])
        # The renderer's own ``back_halo="auto"`` rule, for the estimate.
        out["halo_auto"] = out["layers"] = False
        if out["front_slabs"] > 0 and out["corpus_ref"] > 0:
            from summicron.render import _halo

            from summicron.render._resolve import edge_layers_auto_acts

            too_strong = _halo.auto_too_strong(_halo.lsf_slope(
                {"kernels": kernels, "object_distances_m": z["object_distances_m"],
                 "corpus_ref_long_edge": out["corpus_ref"]}))
            out["halo_auto"] = not too_strong
            out["layers"] = edge_layers_auto_acts("auto")   # the renderer's own rule
    return out


def supported_size(w: int, h: int) -> tuple[int, int, int | None]:
    """``(w, h, downres)`` the app works with: a photo the renderer would refuse as too large counts as its
    reduction to the largest supported size, which "full size" renders must then ask for. Else ``downres`` None."""
    from summicron.render import _scale_guard

    ref = _scale_guard.SUPPORTED_LONG_EDGE
    long_edge = max(int(w), int(h))
    if _scale_guard.fits_full_pitch(long_edge, ref):
        return int(w), int(h), None
    s = ref / long_edge
    return int(round(w * s)), int(round(h * s)), ref


def lens_cap_px(lens_id: str) -> int | None:
    """The GUI's long-edge cap for this lens: ``GUI_LENS_CAP_PX`` when its tensor is a coarse build
    (``pitch_mult`` > 1, so the render guard refuses long edges above ``max_long_edge``), else None.
    An id that has no tensor (the stub's synthetic lenses) has no cap."""
    from summicron.render import _scale_guard

    try:
        t = _tensor_shapes(lens_id)
    except (KeyError, ValueError, OSError):
        return None
    mx = _scale_guard.max_long_edge(t["corpus_ref"] or None, t["pitch_mult"])
    if mx is None:
        return None
    assert GUI_LENS_CAP_PX <= mx, f"GUI cap {GUI_LENS_CAP_PX} above the lens maximum {mx}"
    return GUI_LENS_CAP_PX


def _scaled_side(k: int, long_edge: int, corpus_ref: float) -> int:
    """The renderer's own scaled kernel side (convolve: ``pix_scale``, odd, never below 3)."""
    ps = long_edge / corpus_ref if corpus_ref > 0 else 1.0
    return max(3, int(round(k * ps)) | 1) if ps < 0.95 else int(k)


def estimate_peak_bytes(h: int, w: int, lens_id: str) -> int:
    """The renderer's own projected peak for an ``h`` x ``w`` render with this lens.

    ``front_slabs`` and ``front_kernel_size`` are derived the way ``convolve.render`` derives them for
    its second memory guard: ``front_slabs`` is the tensor's front kernel rows plus the focus row
    (``kernels_front.shape[1] + 1``) and ``front_kernel_size`` the front box scaled by ``pix_scale``
    (odd, at least 3, only when ``pix_scale < 0.95``). The renderer adds the front phase only when the
    frame has front pixels; the GUI cannot know that before rendering, so it always includes it
    (conservative). A schema 1.0 tensor has no front block and gets ``front_slabs = 0``.

    ``engine`` and ``back_halo`` follow the same guard: the GUI renders with the tiled engine and the
    default ``back_halo="auto"``, which the renderer turns on only for a front block (a schema 1.0
    tensor folds) with a stored ``corpus_ref_long_edge`` and a blur strength within
    ``_halo.AUTO_MAX_SLOPE``. The GUI includes the halo terms whenever those hold (conservative: the
    renderer drops them again if its guard does not admit them).

    Where ``edge_layers="auto"`` acts (``_resolve.edge_layers_auto_acts``, asked by the renderer too)
    the renderer uses the layers' estimate when the photo has a depth step and today's when it has
    none; the GUI cannot know which, so it takes the larger.

    The layers' estimate also carries the renderer's term for its default blended PSF angles
    (``convolve._EDGE_LAYERS_BLEND``; the tiled engine has no such term without layers).

    The estimate is for the tiled engine. It does not model the page's retry with the exact
    (reference) engine after a tiled refusal; no shipped lens triggers that retry.
    """
    from summicron.render.convolve import _EDGE_LAYERS_BLEND, _estimate_peak_bytes

    t = _tensor_shapes(lens_id)
    long_edge = max(int(h), int(w))
    kw = {"kernel_size": _scaled_side(t["kH"], long_edge, t["corpus_ref"]), "n_radial": t["R"],
          "engine": "tiled"}
    if t["front_slabs"] > 0:
        kw["front_slabs"] = t["front_slabs"]
        kw["front_kernel_size"] = _scaled_side(t["front_k"], long_edge, t["corpus_ref"])
        kw["back_halo"] = t["halo_auto"]
    est = _estimate_peak_bytes(int(h), int(w), t["D"], **kw)
    if t["layers"]:
        est = max(est, _estimate_peak_bytes(
            int(h), int(w), t["D"], kernel_size=kw["kernel_size"], n_radial=t["R"],
            front_kernel_size=kw["front_kernel_size"], engine="tiled", edge_layers=True)
            + _EDGE_LAYERS_BLEND)
    return int(est)


def physical_memory_bytes() -> int:
    return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))


def auto_long_edge(w: int, h: int, lens_id: str) -> tuple[bool, int | None]:
    """``(fits, long_edge)`` for an auto-started view. ``long_edge`` None = full size.

    A lens with a cap (``lens_cap_px``) tries one size only, ``min(full, cap)`` (None when full is within the cap).
    The largest of {full, 4096, 3072} whose ``K_FACTOR * estimate <= MEM_FRACTION * memory``; ``(False, None)``
    when none fits (the page then waits for ``F``).
    """
    budget = MEM_FRACTION * physical_memory_bytes()
    full = max(int(w), int(h))
    cap = lens_cap_px(lens_id)
    edges = AUTO_EDGES
    if cap is not None:
        edges = (None,) if full <= cap else (cap,)   # a capped lens: full size when it is within the cap, else the cap only
    for edge in edges:
        if edge is not None and edge >= full:
            continue
        s = 1.0 if edge is None else edge / float(full)
        hh, ww = max(1, round(h * s)), max(1, round(w * s))
        if K_FACTOR * estimate_peak_bytes(hh, ww, lens_id) <= budget:
            return True, edge
    return False, None


def memory_max_px(w: int, h: int) -> int | None:
    """The largest export size the renderer's memory limit allows for a ``w`` x ``h`` photo: None when full
    size fits (always so under the default limit), else 4096 or 2048."""
    from summicron.render.convolve import MAX_BYTES, _budget_bytes

    budget = _budget_bytes()
    if budget >= MAX_BYTES:
        return None
    full = max(int(w), int(h))
    for edge in (None, 4096):
        if edge is not None and edge >= full:
            continue
        s = 1.0 if edge is None else edge / float(full)
        hh, ww = max(1, round(h * s)), max(1, round(w * s))
        if max(estimate_peak_bytes(hh, ww, lens_id) for lens_id in lens_ids()) <= budget:
            return edge
    return 2048


def tiled_refused(lens_id: str) -> bool:
    """True when the tiled engine would refuse this lens's kernels (side above 255, non-square or even
    front kernel); never the case for the shipped tensors. The bridge answers it with the ``tiled-refused``
    error so the page can retry on the exact engine."""
    t = _tensor_shapes(lens_id)
    if t["kH"] > TILED_MAX_K or t["kH"] != t["kW"]:
        return True
    return t["front_slabs"] > 0 and (t["front_k"] > TILED_MAX_K or not t["front_square"] or t["front_k"] % 2 == 0)
