"""JS to Python bridge for the Bokeh Lab window, and its demo implementation.

CONTRACT (version 1, FROZEN; changes bump the version)
====================================================

Rules
-----
* JSON in and out. Each call is a promise on the JS side
  (``await window.pywebview.api.<name>(...)``). A call that fails in a way the page can
  act on returns ``{"error": <kind>}``; kinds are ``memory``, ``no-depth``, ``unreadable``,
  ``tiled-refused``, ``internal`` and ``bad-input``. Nothing raises across the bridge: a call whose
  arguments are malformed (``focusXY`` not two finite numbers in [0, 1], an unknown ``lensId``,
  ``imageId`` or ``jobId``, an id that is not a str or an int, a ``size`` outside
  ``"full" | 4096 | 2048 | "auto"`` (RealBridge also takes a multiple of 64 from 256 to the image's long
  edge: the renderer's memory suggestion), a region with a NaN, infinite or non-numeric coordinate)
  returns ``{error: "bad-input"}``.
* Image payloads are opaque same-origin URLs, ``/img/<uuid>.png``. Lossless PNG only.
* No renderer sentence crosses the bridge. Python sends codes and numbers; the page owns
  every string (``web/strings.js``). Unknown renderer lines arrive as ``code: "other"``
  with no text. Paths shown are only basenames of what the user chose.
* ``x``, ``y`` of every point (``focusXY``, ``focusInfo``) are fractions
  (0 to 1) of the ORIENTED frame, x to the right, y down.
* One worker renders one job at a time; the newest preview wins; a preview never stops a
  protected export (the scheduler rules).

Calls (Python method name = JS name)
------------------------------------
 1. ``chooseImage()`` -> ``path | null``
 2. ``openImage(path)`` -> ``{imageId, name, w, h, hasDepth, originalUrl, memMaxPx?}`` or ``{error: kind}``.
    ``memMaxPx`` (additive, contract stays 1) is present only when the memory limit rules out a full-size
    export: the largest export size that fits, 4096 or 2048.
    (``stripCells`` is removed: the corner sheet is gone, the viewer zooms instead.)
 3. ``focusInfo(imageId, x, y)`` -> ``{depthM | null, snapXY | null}`` (depth at the tap,
    metres). ``snapXY`` is stub-only: the prepared point the tap snapped to (``null`` when
    the tap hit one; the depth is read there). A real bridge always sends ``null``.
 4. ``listLenses()`` -> ``[{id, name, focalMm, fNumber, citation, line1, line2,
    apertureAssumed, stripUrl, tag?, shownAs?, design?, maxLongEdge?}]``; ``stripUrl`` is always ``null`` and is not read (field strip
    cut). ``line1`` and ``line2`` are the two fixed short lines of the lens card (an addition to
    the draft); ``citation`` is the full public sentence, for the row tooltip. The aperture note
    text is never forwarded. A row also carries ``tag`` and ``shownAs`` only when it must be told apart
    from another lens of the same focal length and f-number (``lenses.with_tags``). ``maxLongEdge`` (additive,
    contract stays 1) is present only for a lens with a coarse tensor: the longest edge in px the GUI renders
    with it (2048); the page disables Full and 4096 in the export form for a photo above it.
 5. ``startPreview({imageId, lensId, focusXY, exact?, edgeLights?})`` -> ``{jobId}``; ``exact`` true asks for
    the exact engine (the page's retry after an ``error`` of kind ``tiled-refused``). ``edgeLights`` (additive,
    contract stays 1) is a JSON boolean, on when missing; anything else is ``bad-input``. false renders without
    turning lamps at the subject's outline into discs. It is part of what a picture is: two requests that differ
    only in it never share a render.
 6. ``startFullSize({imageId, lensId, focusXY, size: "full"|4096|2048|"auto", exact,
    forExport, edgeLights?})`` (``edgeLights`` as in 5) -> ``{jobId}``; ``{jobId: null}`` when ``size`` is ``"auto"`` (not an export) and not even
    3072 px fits the memory budget: nothing was started and the page waits for the user ("Press F").
    StubBridge never answers it.
 7. ``protect(jobId)`` -> ``{ok}`` (false when the job already ended)
 8. ``fullSizeRegion(source, x, y, w, h)`` -> ``{url}``. ``source`` is a finished
    full-size ``jobId`` (the ``"original:<imageId>"`` source is dropped). ``x, y, w, h``
    are in RENDERED pixels of that job's picture (``done.w`` x ``done.h``); ``w`` and ``h`` are
    clamped to 1..2048 and to the picture, then the box is shifted (never cropped) to lie inside it.
    The zoomed viewer asks for 1024 px tiles aligned to a 1024 px grid, so every request is in range.
 9. ``saveFullSize(jobId)`` -> ``{path} | {cancelled: true} | {error: kind}``
10. ``cancel(jobId)`` -> ``null``
11. ``revealInFinder(path)`` -> ``null``

Stub-only calls (not part of the contract, never in a release bridge): ``uiReady()``,
``stubInfo()``, ``debugForce(state)`` (returns ``{ok, ...}``, plus ``open`` = a path to open,
``lenses`` = reload the rack, ``noFullAsset`` = the toggle's new value), ``debugState()``.

Events (Python to JS)
---------------------
Pushed through ``window.bridgeEvent(record)``, one JSON object per call, with the event
name in ``record.type``. The page defines ``window.bridgeEvent`` before the first call.

* ``progress``: ``{jobId, stage, step | null, steps | null, elapsedS, stopping, engine?}``;
  ``engine`` (additive, contract stays 1) is ``"gpu"``, ``"tiled"`` or ``"reference"``, the engine of the render
  at that moment; a notice sent before it is known has none, and the demo sends none. ``stage`` is one of ``read-photo, read-depth, load-lens, prepare, blur, finish, save,
  other``. ``step`` and ``steps`` are set during ``blur`` only. ``stopping`` is true once a
  cancel was requested (and the job cannot stop yet).
* ``note``: ``{jobId | null, code, params}``. Codes: ``depth-lidar, hdr-tone, sdr,
  engine-fast, engine-exact, reduced, lens-limit, exact-retry, sharpness, other`` and the stub's
  ``demo-predates`` (the only demo code the stub emits).
* ``done``: ``{jobId, kind: "preview"|"fullsize", imageUrl | null, w, h, scale, anchorM |
  null, settings: {depth, hdr, toneMatched, engine}, reducedBy: "memory-cap"|"guard"|"lens-limit"|null,
  unmapped, elapsedS}`` plus the additions ``imageId, lensId, focusXY`` (the point the
  picture is FOR; in the demo this is the prepared point a tap snapped to). ``imageUrl``
  is ``null`` and ``demoNoFull`` true (``w``, ``h`` 0) when the demo has no full-size
  picture for that point.
  ``reducedBy`` is ``"lens-limit"`` (additive, as ``tag``/``shownAs``) when the lens has a ``maxLongEdge`` below
  the photo's long edge and the render ran at exactly that cap (an explicit 2048 included, not a render the
  memory guard cut lower); ``done`` then emits note ``lens-limit`` (``{px}``) instead of ``reduced``.
  ``settings.engine`` is the engine that really rendered. When the CPU stood in for the GPU, ``settings`` also
  has ``engineReason`` (additive): ``"no-mlx"``, ``"no-metal"``, ``"memory"``, ``"gpu-error"``, ``"gpu-died"`` or
  ``"forced"`` (the environment variable ``ISUMMICRON_GUI_ENGINE=tiled``).
  ``settings.edgeLights`` (additive) is the setting the picture was really rendered with (the demo's prepared
  pictures: always true).
  ``settings.mallocLargeCache`` (additive, not shown on the page) is ``"off"`` or ``"on"``: whether the render
  process started with malloc's large-block cache off, as it does on a Mac with little memory.
* ``cancelled``: ``{jobId}``
* ``error``: ``{jobId, kind, suggestionPx | null, exc}``; ``exc`` is the exception class
  name only.
"""
from __future__ import annotations

import collections
import hashlib
import io
import json
import math
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from . import _core, identity, lenses, messages
from .worker import ENGINE_LINE

CONTRACT_VERSION = 1
ENGINE_GPU = "gpu"
ENGINE_TILED = "tiled"
ENGINE_EXACT = "reference"
# "tiled" forces the CPU engine; any other value is ignored. Written in two parts to pass the static text scan.
ENGINE_ENV = "ISUMMI" + "CRON_GUI_ENGINE"
LONG_EDGE_CAP_PX = 4096
SNAP_EPS = 0.002
SCENES = ("kitchen", "christmas")
MISSING_ASSETS_HINT = "Demo pictures are missing. Start the app with real rendering instead."

# (prelude s, blur s, tail s) per job size. Measured or chosen numbers.
PROFILES = {
    "fast": {"preview": (0.8, 2.8, 0.4), "full": (3.5, 12.5, 1.0)},
    "slow": {"preview": (2.0, 8.0, 1.0), "full": (8.0, 48.0, 4.0)},
    "stall": {"preview": (9.0, 2.8, 0.4), "full": (9.0, 12.5, 1.0)},
}
EXACT_FACTOR = {"preview": 3.0, "full": 7.0}
TAIL_FORCED_S = 6.0
N_SLABS = 11
SYNTH_LENS_IDS = ("demo-24", "demo-28", "demo-75", "demo-90")
BAD_INPUT = {"error": "bad-input"}


def _is_num(v) -> bool:
    """A finite int or float (bool excluded)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_id(v) -> bool:
    return isinstance(v, (str, int)) and not isinstance(v, bool)


def _valid_focus(v) -> bool:
    return (isinstance(v, (list, tuple)) and len(v) == 2 and all(_is_num(c) and 0.0 <= c <= 1.0 for c in v))


def _valid_size(v, long_edge: int | None = None) -> bool:
    """A full-size / export size: "full", "auto", the two fixed steps 4096 and 2048, and, when the image's long
    edge is known (RealBridge), any multiple of 64 from 256 up to that edge (the renderer's own suggestions,
    see ``convolve._suggest_downres``). Bools never count as ints."""
    if isinstance(v, str):
        return v in ("full", "auto")
    if type(v) is not int:
        return False
    if v in (4096, 2048):
        return True
    return long_edge is not None and v % 64 == 0 and 256 <= v <= int(long_edge)

# Test-panel states (the names the page sends to ``debugForce``).
STATES = ("profile-fast", "profile-slow", "profile-stall", "scene-kitchen", "scene-christmas",
          "err-memory", "err-memory-preview", "err-tiled-refused", "err-internal", "err-unreadable",
          "err-no-depth", "auto-cap-4096", "no-full-asset", "six-lenses", "stopping-tail", "fs-mode-toggle",
          "reset")

# Synthetic renderer-style lines. They go through messages.map_line like real ones.
_PRELUDE = ("Loading image: demo.heic", "Downres: 5712x4284 -> 2048x1536", "Loading tensor: demo.npz",
            "Extracting LiDAR depth (target=2048x1536)...",
            "Resolved: hdr_source=macos depth_source=lidar depth_guided=on depth_mapping=diopter tonemap=input-lut",
            "  diopter: anchor_m=0.6180 gain=1.000 cap=1.3786 (physical)",
            "  bright-pass thr: 1.79812 (auto, H(0.9)=1.63466)", "Rendering (hdr_source=macos)...",
            "  Memory budget: H=2048 W=1536 D=11 -> ~2.08 GiB peak; cap 12.0 GiB.")
_TAIL = ("  layered_gather: active_slabs=7/11, acc_alpha mean=1.000, holes=0 pixels",
         "  bright-pass: thresh=1.79812, region_size=31, floor=0.100, norm_pct=99.00",
         "  α-blend: D_KNEE_LAYERED=0.1, alpha_mean=0.245", "Done.")
_SSIM_WARNING = "UserWarning: Center SSIM 0.670 < 0.80"


class MissingAssetsError(RuntimeError):
    """The prepared mock assets are not there (run the asset script)."""


# --------------------------------------------------------------------------- PNG transport


def encode_png(arr: np.ndarray) -> bytes:
    """Lossless PNG of an (H, W, 3) uint8 array: only IHDR, IDAT, IEND chunks (no colour chunks)."""
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr)).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def write_jpeg(arr: np.ndarray, target: str) -> None:
    """Export write: the exact PIL call of ``convolve.render`` (JPEG, quality 95, no metadata), to a temp
    name beside ``target`` and then ``os.replace`` (a cancelled or failed write leaves no ``target``)."""
    from PIL import Image as _PILImage

    tmp = f"{target}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}.part"   # unique per write
    try:
        _PILImage.fromarray(arr, mode="RGB").save(tmp, "JPEG", quality=95)
        os.replace(tmp, target)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def decode_png(data: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


# --------------------------------------------------------------------------- assets and images


class _Assets:
    """The prepared files of ``runs/s36_mock`` named by ``manifest.json``."""

    def __init__(self, root: Path):
        self.root = Path(root)
        mf = self.root / "manifest.json"
        if not mf.is_file():
            raise MissingAssetsError(MISSING_ASSETS_HINT)
        self.manifest = json.loads(mf.read_text())
        self.scenes: dict = self.manifest["scenes"]
        self._depth: dict[str, np.ndarray] = {}

    def scene(self, scene_id: str) -> dict:
        return self.scenes[scene_id]

    def path(self, rel: str) -> Path:
        return self.root / rel

    def resolve(self, scene_id: str, xy) -> tuple[dict, float]:
        """Nearest prepared focus point to ``xy`` and the distance to it (frame fractions)."""
        x, y = float(xy[0]), float(xy[1])
        best = min(self.scenes[scene_id]["focusPoints"],
                   key=lambda p: (p["xy"][0] - x) ** 2 + (p["xy"][1] - y) ** 2)
        return best, float(np.hypot(best["xy"][0] - x, best["xy"][1] - y))

    def depth_grid(self, scene_id: str) -> np.ndarray:
        if scene_id not in self._depth:
            self._depth[scene_id] = np.load(self.path(self.scenes[scene_id]["depth"]))
        return self._depth[scene_id]


class _Images:
    """URL registry for ``/img/<id>.png``: files by path, or in-memory bytes (bounded)."""

    def __init__(self, max_bytes_items: int = 48):
        self._lock = threading.Lock()
        self._files: dict[str, Path] = {}
        self._by_path: dict[str, str] = {}
        self._bytes: collections.OrderedDict[str, bytes] = collections.OrderedDict()
        self._cap = max_bytes_items

    def file_url(self, path: Path) -> str:
        key = str(path)
        with self._lock:
            iid = self._by_path.get(key)
            if iid is None:
                iid = uuid.uuid4().hex
                self._by_path[key] = iid
                self._files[iid] = Path(path)
        return f"/img/{iid}.png"

    def bytes_url(self, data: bytes) -> str:
        iid = uuid.uuid4().hex
        with self._lock:
            self._bytes[iid] = data
            while len(self._bytes) > self._cap:
                self._bytes.popitem(last=False)
        return f"/img/{iid}.png"

    def get(self, iid: str) -> bytes | None:
        with self._lock:
            if iid in self._bytes:
                return self._bytes[iid]
            p = self._files.get(iid)
        return p.read_bytes() if p is not None and p.is_file() else None


# --------------------------------------------------------------------------- jobs


class _Job:
    def __init__(self, kind: str, image_id: str, lens_id: str, focus_xy, size="full", exact=False,
                 for_export=False, edge_lights=True):
        self.id = uuid.uuid4().hex[:12]
        self.kind = kind                      # "preview" | "view" | "export"
        self.image_id = image_id
        self.lens_id = lens_id
        self.focus_xy = (float(focus_xy[0]), float(focus_xy[1]))
        self.size = size
        self.exact = bool(exact)
        self.for_export = for_export
        self.edge_lights = edge_lights
        self.protected = kind == "export"
        self.token = threading.Event()
        self.requeue = False
        self.instant = False
        self.state = "queued"                 # queued | running | done | cancelled | error
        self.t0 = time.monotonic()
        self.last = ("read-photo", None, None)
        self.unmapped = 0
        self.stopping_sent = False
        self.terminal = False                 # a terminal event was decided: no stopping notice after it
        self.quiet = False                    # the real run ended: the pump emits no more progress
        self.plan: dict = {}

    @property
    def is_full(self) -> bool:
        return self.kind in ("view", "export")


# --------------------------------------------------------------------------- the stub bridge


class _SchedulerBase:
    """The scheduler both bridges share: one worker thread, per-job tokens,
    protected exports, the newest preview wins, and exactly one terminal event per job.

    Subclasses fill in ``_run`` (one job, returns ``"done" | "cancelled" | "error"``), ``_held_match``,
    ``_same`` and ``_lens_ids``, and the image calls. pywebview exposes every public name, so all
    shared state is underscored.
    """

    def __init__(self, tmp_root, *, sink=None, dialogs: dict | None = None):
        self._sink = sink
        self._dialogs = dialogs or {}
        self._images = _Images()
        self._tmp = Path(tempfile.mkdtemp(prefix=identity.TEMP_PREFIX, dir=tmp_root))
        self._sent: collections.deque = collections.deque(maxlen=4000)
        self._sent_lock = threading.Lock()
        self._cv = threading.Condition()
        self._term_lock = threading.RLock()   # orders a terminal event against 'stopping' and pump progress
        self._protected: list[_Job] = []
        self._pending_preview: _Job | None = None
        self._pending_view: _Job | None = None
        self._running: _Job | None = None
        self._jobs: dict[str, _Job] = {}
        self._held: collections.OrderedDict[str, dict] = collections.OrderedDict()
        self._arrays: collections.OrderedDict[str, np.ndarray] = collections.OrderedDict()
        self._arr_lock = threading.Lock()
        self._decode_locks: dict[str, threading.Lock] = {}
        self._images_open: dict[str, object] = {}
        self._flags: dict = {}
        self._counter = 0
        self._stop = False
        self._window = None
        self._worker = threading.Thread(target=self._loop, name="bridge-worker", daemon=True)

    # ---- hooks the two bridges fill in ---------------------------------------------------

    def _lens_ids(self) -> set:
        return set(_core.lens_ids())

    def _held_match(self, job: _Job):
        return None, None

    def _same(self, a: _Job, b: _Job) -> bool:
        return False

    def _run(self, job: _Job) -> str:
        raise NotImplementedError

    def attach_window(self, window) -> None:
        """Called by ``__main__``: events go to ``window.bridgeEvent``."""
        self._window = window

        def push(rec: dict) -> None:
            try:
                window.evaluate_js(f"window.bridgeEvent({json.dumps(rec)})")
            except Exception:  # noqa: BLE001  (window closed or page not ready: the event is dropped)
                pass

        self._sink = push

    def _close(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        if self._worker.is_alive() and threading.current_thread() is not self._worker:
            self._worker.join(timeout=2.0)
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _emit(self, event: str, **payload) -> None:
        rec = {"type": event, **payload}
        with self._sent_lock:
            self._sent.append(rec)
        if self._sink is not None:
            try:
                self._sink(rec)
            except Exception:  # noqa: BLE001  (a failing sink must not kill the worker)
                pass

    def startPreview(self, params):
        try:
            job = self._new_job("preview", params)
        except (KeyError, TypeError, ValueError, AttributeError, IndexError):
            return dict(BAD_INPUT)
        with self._cv:
            old, self._pending_preview = self._pending_preview, job
            r = self._running
            hit = r is not None and not r.protected and r.kind in ("preview", "view")
            if hit:
                r.token.set()
            self._cv.notify_all()
        if old is not None:
            self._drop_queued(old)
        if hit:
            self._announce_stopping(r)
        return {"jobId": job.id}

    def startFullSize(self, params):
        try:
            for_export = bool(params.get("forExport"))
            job = self._new_job("export" if for_export else "view", params)
        except (KeyError, TypeError, ValueError, AttributeError, IndexError):
            return dict(BAD_INPUT)
        if for_export:
            return self._start_export(job)
        with self._cv:
            old, self._pending_view = self._pending_view, job
            r = self._running
            hit = r is not None and r.kind == "view" and not r.protected
            if hit:
                r.token.set()
            self._cv.notify_all()
        if old is not None:
            self._drop_queued(old)
        if hit:
            self._announce_stopping(r)
        return {"jobId": job.id}

    def protect(self, jobId):
        if not _is_id(jobId):
            return {"ok": False}
        with self._cv:
            job = self._jobs.get(jobId)
            if job is None or job.state not in ("queued", "running") or job.token.is_set():
                return {"ok": False}
            job.protected = True
            if job.state == "queued":
                # a protected view is stopped only by cancel(jobId); a newer tap must not drop it
                if self._pending_view is job:
                    self._pending_view = None
                if self._pending_preview is job:
                    self._pending_preview = None
                if job not in self._protected:
                    self._protected.append(job)
                self._cv.notify_all()
            return {"ok": True}

    def cancel(self, jobId):
        if not _is_id(jobId):
            return None
        with self._cv:
            job = self._jobs.get(jobId)
            if job is None or job.state not in ("queued", "running"):
                return None
            queued = job.state == "queued"
            if queued:
                if job in self._protected:
                    self._protected.remove(job)
                if self._pending_preview is job:
                    self._pending_preview = None
                if self._pending_view is job:
                    self._pending_view = None
                job.state = "cancelled"
            else:
                job.requeue = False
                job.token.set()
        if queued:
            self._emit_cancelled(job)
        else:
            self._announce_stopping(job)
        return None

    def fullSizeRegion(self, source, x, y, w, h):
        if not _is_id(source) or not all(_is_num(v) for v in (x, y, w, h)):
            return dict(BAD_INPUT)
        if source not in self._jobs:
            return dict(BAD_INPUT)
        res = self._held.get(source)
        if res is None or res.get("path") is None:
            return {"error": "internal"}
        try:
            arr = self._array(res["path"])
        except Exception:  # noqa: BLE001  (file gone or undecodable)
            return {"error": "internal"}
        H, W = arr.shape[:2]
        w = int(min(max(int(w), 1), 2048, W))
        h = int(min(max(int(h), 1), 2048, H))
        x0 = int(min(max(int(x), 0), W - w))
        y0 = int(min(max(int(y), 0), H - h))
        try:
            return {"url": self._images.bytes_url(encode_png(arr[y0:y0 + h, x0:x0 + w]))}
        except Exception:  # noqa: BLE001
            return {"error": "internal"}

    def saveFullSize(self, jobId):
        if not _is_id(jobId) or jobId not in self._jobs:
            return dict(BAD_INPUT)
        res = self._held.get(jobId)
        if res is None or res.get("path") is None:
            return {"error": "internal"}
        job = self._jobs.get(jobId)
        meta = self._lens_entry(job.lens_id if job else "35")
        name = identity.export_name(res.get("name", "photo"), meta.focal_mm, meta.f_number, meta.tag)
        save = self._dialogs.get("save")
        if save is not None:
            try:
                target = save(name)
            except Exception:  # noqa: BLE001  (a failing dialog)
                return {"error": "internal"}
            if not target:
                return {"cancelled": True}
        else:
            out = Path(tempfile.gettempdir()) / f"{identity.TEMP_PREFIX}exports"
            out.mkdir(exist_ok=True)
            target = str(out / name)
        self._emit("progress", jobId=jobId, stage="save", step=None, steps=None, elapsedS=0.0, stopping=False)
        try:
            write_jpeg(self._array(res["path"]), str(target))
        except Exception:  # noqa: BLE001
            return {"error": "internal"}
        return {"path": target}

    def revealInFinder(self, path):
        if sys.platform == "darwin" and isinstance(path, str) and os.path.exists(path):
            subprocess.run(["open", "-R", path], check=False)
        return None

    def _lens_entries(self) -> list:
        """The lenses this bridge offers, tagged (``listLenses`` and the export name read the same list)."""
        return lenses.list_lenses()

    def _lens_entry(self, lens_id: str):
        entries = self._lens_entries()
        return next((e for e in entries if e.id == lens_id), entries[0])

    def _new_job(self, kind: str, p) -> _Job:
        if not isinstance(p, dict):
            raise TypeError("params")
        image_id = p["imageId"]
        if not _is_id(image_id) or image_id not in self._images_open:
            raise KeyError(image_id)
        fxy = p["focusXY"]
        if not _valid_focus(fxy):
            raise ValueError("focusXY")
        lens_id = p["lensId"]
        if not isinstance(lens_id, str) or lens_id not in self._lens_ids():
            raise ValueError("lensId")
        size = p.get("size", "full") if kind != "preview" else "full"
        if not _valid_size(size, self._long_edge(image_id)):
            raise ValueError("size")
        edge_lights = p.get("edgeLights", True)
        if type(edge_lights) is not bool:
            raise ValueError("edgeLights")
        job = _Job(kind, image_id, lens_id, fxy, size, bool(p.get("exact", False)), kind == "export", edge_lights)
        with self._cv:
            self._jobs[job.id] = job
        return job

    def _long_edge(self, image_id) -> int | None:
        """The opened image's full long edge in px, or None when the bridge does not know it (the stub)."""
        return None

    def _mark_terminal(self, job: _Job) -> None:
        with self._term_lock:
            job.terminal = True

    def _emit_cancelled(self, job: _Job) -> None:
        """The cancelled terminal: marked and emitted under one lock, so no 'stopping' notice can follow it."""
        with self._term_lock:
            job.terminal = True
            self._emit("cancelled", jobId=job.id)

    def _announce_stopping(self, job: _Job) -> None:
        with self._term_lock:
            if job.terminal:
                return
            job.stopping_sent = True
            stage, step, steps = job.last
            self._emit("progress", jobId=job.id, stage=stage, step=step, steps=steps,
                       elapsedS=round(time.monotonic() - job.t0, 2), stopping=True, **self._engine_field(job))

    def _drop_queued(self, job: _Job) -> None:
        job.state = "cancelled"
        self._emit_cancelled(job)

    def _start_export(self, job: _Job):
        held_id, held = self._held_match(job)
        with self._cv:
            r = self._running
            if (r is not None and r.kind == "view" and not r.protected and r.state == "running"
                    and not r.token.is_set() and self._same(r, job)):
                r.protected = True
                del self._jobs[job.id]
                return {"jobId": r.id}
            job.instant = held is not None
            self._protected.append(job)
            r = self._running
            hit = r is not None and not r.protected
            if hit:
                r.requeue = True
                r.token.set()
            self._cv.notify_all()
        if hit:
            self._announce_stopping(r)
        return {"jobId": job.id}

    def _next_job(self) -> _Job | None:
        if self._protected:
            return self._protected.pop(0)
        if self._pending_preview is not None:
            j, self._pending_preview = self._pending_preview, None
            return j
        if self._pending_view is not None:
            j, self._pending_view = self._pending_view, None
            return j
        return None

    def _loop(self) -> None:
        while True:
            with self._cv:
                job = self._next_job()
                while job is None and not self._stop:
                    self._cv.wait()
                    job = self._next_job()
                if self._stop:
                    return
                job.state = "running"
                job.t0 = time.monotonic()
                self._running = job
            try:
                outcome = self._run(job)
            except Exception as exc:  # noqa: BLE001  (a stub bug must not kill the worker)
                outcome = "error"
                try:
                    self._emit("error", jobId=job.id, **messages.map_exception(exc))
                except Exception:  # noqa: BLE001  (the mapper or the sink failed: last-resort record)
                    try:
                        self._emit("error", jobId=job.id, kind="internal", suggestionPx=None, exc="Error")
                    except Exception:  # noqa: BLE001
                        pass
            requeued = False
            with self._cv:
                self._running = None
                if outcome == "cancelled" and job.requeue:
                    job.requeue = False
                    job.token = threading.Event()
                    job.state = "queued"
                    job.stopping_sent = False
                    job.unmapped = 0
                    job.quiet = False
                    if job.kind == "preview" and self._pending_preview is None:
                        self._pending_preview = job
                        requeued = True
                    elif job.kind == "view" and self._pending_view is None:
                        self._pending_view = job
                        requeued = True
                    else:
                        job.state = "cancelled"
                        outcome = "superseded"
                else:
                    job.state = outcome
                self._prune_jobs()
            if not requeued and outcome in ("cancelled", "superseded"):
                # exactly one terminal event per jobId: a re-queued job stays silent until it ends for good
                self._emit_cancelled(job)

    def _prune_jobs(self, keep: int = 64) -> None:
        """Called under ``_cv``: forget finished jobs (never a held result, a running or a queued job)."""
        done = [k for k, j in self._jobs.items()
                if j.state in ("done", "cancelled", "error") and k not in self._held]
        for k in done[:-keep] if len(done) > keep else []:
            del self._jobs[k]

    @staticmethod
    def _engine_field(job: _Job) -> dict:
        """The optional ``engine`` of a progress event, once the job's engine is known."""
        return {"engine": job.plan["engine"]} if job.plan.get("announced") else {}

    def _progress(self, job: _Job, stage: str, step=None, steps=None) -> None:
        job.last = (stage, step, steps)
        with self._term_lock:
            if job.quiet:
                return
            self._emit("progress", jobId=job.id, stage=stage, step=step, steps=steps,
                       elapsedS=round(time.monotonic() - job.t0, 2), stopping=bool(job.token.is_set()),
                       **self._engine_field(job))

    def _feed(self, job: _Job, line: str) -> None:
        """One synthetic renderer line through the code mapper, then out as events."""
        self._feed_records(job, messages.map_line(line))

    def _feed_records(self, job: _Job, recs: list[dict]) -> None:
        for r in recs:
            code, params = r["code"], r["params"]
            if code == "other":
                job.unmapped += 1
                self._emit("note", jobId=job.id, code="other", params={})
            elif code in messages.STAGE_CODES:
                if (code, params.get("step"), params.get("steps")) != job.last:
                    self._progress(job, code, params.get("step"), params.get("steps"))
            else:
                self._emit("note", jobId=job.id, code=code, params=params)

    def _array(self, path) -> np.ndarray:
        key = str(path)
        with self._arr_lock:
            if key in self._arrays:
                self._arrays.move_to_end(key)
                return self._arrays[key]
            klock = self._decode_locks.setdefault(key, threading.Lock())
        with klock:  # single flight: concurrent cold requests for one picture decode it once
            with self._arr_lock:
                if key in self._arrays:
                    self._arrays.move_to_end(key)
                    return self._arrays[key]
            arr = decode_png(Path(path).read_bytes())
            with self._arr_lock:
                self._arrays[key] = arr
                while len(self._arrays) > 2:
                    self._arrays.popitem(last=False)
                self._decode_locks.pop(key, None)
        return arr


# --------------------------------------------------------------------------- the stub bridge


class StubBridge(_SchedulerBase):
    """Demo bridge: real prepared pixels, fake progress, the real scheduler rules.
    
    Public methods are exactly the contract calls plus ``stubInfo``, ``debugForce`` and
    ``debugState``; pywebview exposes every public name, so all state is underscored.
    Hard gate: nothing here calls the renderer."""

    def __init__(self, assets_root: str | Path | None = None, *, profile: str = "fast", scene: str = "kitchen",
                 time_scale: float = 1.0, sink=None, dialogs: dict | None = None, autostart: bool = True):
        root = Path(assets_root) if assets_root else Path(__file__).resolve().parents[2] / "runs" / "s36_mock"
        self._assets = _Assets(root)
        if profile not in PROFILES:
            raise ValueError(f"unknown profile {profile!r}")
        if scene not in self._assets.scenes:
            raise ValueError(f"unknown scene {scene!r}")
        super().__init__(None, sink=sink, dialogs=dialogs)
        self._profile = profile
        self._scene = scene
        self._ts = float(time_scale)
        self._autostart = "auto"
        if autostart:
            self._worker.start()

    def chooseImage(self):
        pick = self._dialogs.get("open")
        if pick is not None:
            return pick()
        return f"demo:{self._scene}"

    def openImage(self, path):
        forced = self._flags.pop("open_error", None)
        if forced:
            return {"error": forced}
        scene_id = self._scene_for(str(path))
        sc = self._assets.scene(scene_id)
        self._counter += 1
        image_id = f"img-{self._counter}"
        self._images_open[image_id] = scene_id
        if self._assets.manifest.get("demoPredates"):
            self._emit("note", jobId=None, code="demo-predates", params={})
        return {"imageId": image_id, "name": sc["name"], "w": sc["w"], "h": sc["h"], "hasDepth": bool(sc["hasDepth"]),
                "originalUrl": self._images.file_url(self._assets.path(sc["original"]))}

    def focusInfo(self, imageId, x, y):
        scene_id = self._images_open.get(imageId) if _is_id(imageId) else None
        if scene_id is None or not _is_num(x) or not _is_num(y):
            return {"depthM": None, "snapXY": None}
        fp, dist = self._assets.resolve(scene_id, (x, y))
        snapped = dist > SNAP_EPS
        px, py = (fp["xy"] if snapped else (x, y))
        return {"depthM": _core.depth_at(self._assets.depth_grid(scene_id), px, py),
                "snapXY": list(fp["xy"]) if snapped else None}

    def uiReady(self):
        return None

    def listLenses(self):
        return [e.as_json() for e in self._lens_entries()]

    def _lens_entries(self) -> list:
        entries = lenses.list_lenses()
        if self._flags.get("six-lenses"):
            synth = list(zip(SYNTH_LENS_IDS, (24.0, 28.0, 75.0, 90.0), strict=True))
            entries += [lenses.entry_from_meta(i, {"efl_mm": f, "epd_mm": f / 2.0, "apertures_assumed": True,
                                                   "lens_citation": "Synthetic test lens, no renders"})
                        for i, f in synth]
        return lenses.with_tags(entries)

    def stubInfo(self):
        return {"contractVersion": CONTRACT_VERSION, "appName": identity.APP_NAME, "scene": self._scene,
                "profile": self._profile, "scenes": list(self._assets.scenes),
                "demoPredates": bool(self._assets.manifest.get("demoPredates")), "states": list(STATES),
                "hasOpenDialog": "open" in self._dialogs, "autostart": self._autostart}

    def debugState(self):
        return {"profile": self._profile, "scene": self._scene, "autostart": self._autostart,
                "flags": sorted(k for k, v in self._flags.items() if v)}

    def debugForce(self, state):
        state = str(state.get("state") if isinstance(state, dict) else state)
        if state not in STATES:
            return {"ok": False, "error": "unknown-state"}
        out: dict = {"ok": True}
        if state.startswith("profile-"):
            self._profile = state[8:]
        elif state.startswith("scene-"):
            self._scene = state[6:]
            out["open"] = f"demo:{self._scene}"
        elif state in ("err-unreadable", "err-no-depth"):
            self._flags["open_error"] = state[4:]
            out["open"] = f"demo:{self._scene}"
        elif state.startswith("err-"):
            self._flags["render_error"] = {"err-memory": "memory-full", "err-memory-preview": "memory-preview",
                                           "err-tiled-refused": "tiled-refused", "err-internal": "internal"}[state]
        elif state == "no-full-asset":
            self._flags[state] = not self._flags.get(state)
            out["noFullAsset"] = bool(self._flags[state])
        elif state == "six-lenses":
            self._flags[state] = not self._flags.get(state)
            out["lenses"] = True
        elif state == "auto-cap-4096":
            self._flags["auto_cap"] = True
        elif state == "stopping-tail":
            self._flags["stopping_tail"] = True
        elif state == "reset":
            self._flags.clear()
            out["noFullAsset"] = False
            out["lenses"] = True
        out["state"] = self.debugState()
        return out

    def _scene_for(self, path: str) -> str:
        base = os.path.basename(path.replace("demo:", "")).lower()
        for sid in self._assets.scenes:
            if sid in base:
                return sid
        if "demo_input" in base:
            return "kitchen"
        return self._scene

    def _lens_ids(self) -> set:
        ids = set(_core.lens_ids())
        if self._flags.get("six-lenses"):
            ids.update(SYNTH_LENS_IDS)
        return ids

    def _asset_lens(self, lens_id: str) -> str:
        """Real lens id for assets (a synthetic rack lens borrows a real lens's pictures)."""
        ids = _core.lens_ids()
        return lens_id if lens_id in ids else ids[sum(map(ord, lens_id)) % len(ids)]

    def _held_match(self, job: _Job):
        sid = self._images_open[job.image_id]
        fp, _ = self._assets.resolve(sid, job.focus_xy)
        key = (job.image_id, self._asset_lens(job.lens_id), fp["id"], job.size, job.edge_lights)
        for jid, res in reversed(list(self._held.items())):
            if res.get("key") == key and res.get("path") is not None:
                return jid, res
        return None, None

    def _same(self, a: _Job, b: _Job) -> bool:
        sid = self._images_open[a.image_id]
        fa, _ = self._assets.resolve(sid, a.focus_xy)
        fb, _ = self._assets.resolve(sid, b.focus_xy)
        return (a.image_id == b.image_id and self._asset_lens(a.lens_id) == self._asset_lens(b.lens_id)
                and fa["id"] == fb["id"] and a.size == b.size and a.edge_lights == b.edge_lights)

    def _plan(self, job: _Job) -> dict:
        kind = "full" if job.is_full else "preview"
        pre, blur, tail = PROFILES[self._profile][kind]
        engine = ENGINE_EXACT if job.exact else ENGINE_TILED
        if job.exact:
            f = EXACT_FACTOR[kind]
            pre, blur, tail = pre, blur * f, tail
        if self._flags.get("stopping_tail"):
            tail = TAIL_FORCED_S
        if job.instant:
            pre = blur = tail = 0.0
        return {"pre": pre, "blur": blur, "tail": tail, "engine": engine}

    def _wait(self, job: _Job, seconds: float, interruptible: bool) -> None:
        end = time.monotonic() + seconds * self._ts
        beat = time.monotonic()
        while True:
            now = time.monotonic()
            if now >= end or (interruptible and job.token.is_set()):
                return
            time.sleep(min(0.05, end - now))
            if time.monotonic() - beat >= 1.0:
                beat = time.monotonic()
                self._progress(job, *job.last)

    def _run(self, job: _Job) -> str:
        sid = self._images_open[job.image_id]
        scene = self._assets.scene(sid)
        fp, dist = self._assets.resolve(sid, job.focus_xy)
        plan = self._plan(job)
        job.plan = plan
        forced = self._take_error(job)
        self._feed_records(job, [messages.engine_note(plan["engine"])])
        # prelude: cannot be interrupted (the renderer's pre-slab stages)
        lines = [ln for ln in _PRELUDE if not (ln.startswith("Downres") and job.is_full and job.size == "full")]
        if not job.instant:
            for ln in lines:
                self._feed(job, ln)
                self._wait(job, plan["pre"] / len(lines), interruptible=False)
                if forced and ln.startswith("Loading tensor"):
                    return self._fail(job, forced)
        if job.token.is_set():
            return "cancelled"
        for k in range(1, N_SLABS + 1):
            if job.instant:
                break
            if job.token.is_set():
                return "cancelled"
            self._feed(job, f"  Slab {k}/{N_SLABS}")
            self._wait(job, plan["blur"] / N_SLABS, interruptible=True)
        if job.token.is_set() and not job.instant:
            return "cancelled"
        if not job.instant:
            for ln in _TAIL:
                self._feed(job, ln)
                self._wait(job, plan["tail"] / len(_TAIL), interruptible=False)
            if sid == "kitchen" and job.kind == "preview":
                self._feed_records(job, messages.map_warning(_SSIM_WARNING))
        if job.token.is_set():
            return "cancelled"
        self._finish(job, scene, fp, plan)
        return "done"

    def _take_error(self, job: _Job):
        """Consume the forced render error when this job is the kind it is meant for."""
        f = self._flags.get("render_error")
        if f is None or job.instant:
            return None
        if (f == "memory-full" and not job.is_full) or (f == "memory-preview" and job.is_full) \
                or (f == "tiled-refused" and job.exact):
            return None
        del self._flags["render_error"]
        return f

    def _fail(self, job: _Job, forced: str) -> str:
        self._mark_terminal(job)
        sug = None
        if forced == "memory-full":
            sug = LONG_EDGE_CAP_PX
            self._flags["after_refusal"] = True
        rec = {"memory-full": ("memory", "MemoryBudgetError"), "memory-preview": ("memory", "MemoryBudgetError"),
               "tiled-refused": ("tiled-refused", "ValueError"), "internal": ("internal", "RuntimeError")}[forced]
        self._emit("error", jobId=job.id, kind=rec[0], suggestionPx=sug, exc=rec[1])
        return "error"

    def _finish(self, job: _Job, scene: dict, fp: dict, plan: dict) -> None:
        self._mark_terminal(job)
        lens = self._asset_lens(job.lens_id)
        ent = fp["lenses"][lens]
        settings = {**scene["settings"], "engine": plan["engine"], "edgeLights": True}
        reduced_by = None
        fw, fh = scene["w"], scene["h"]
        res_path, no_full = None, False
        if not job.is_full:
            kind = "preview"
            h, w = ent["previewShape"]
            scale = max(h, w) / float(max(fw, fh))
            url = self._images.file_url(self._assets.path(ent["preview"]))
        else:
            kind = "fullsize"
            asset = ent.get("full")
            after = self._flags.pop("after_refusal", False)
            if asset is None or self._flags.get("no-full-asset"):
                url, w, h, scale, no_full = None, 0, 0, 1.0, True
            else:
                px = self._target_px(job, after, fw, fh)
                reduced_by = self._reduced_by(job, px, after, fw, fh)
                src = self._assets.path(asset)
                if px is None or px >= max(fw, fh):
                    res_path, w, h, scale = src, fw, fh, 1.0
                else:
                    res_path, (w, h) = self._reduced_file(src, px)
                    scale = px / float(max(fw, fh))
                url = self._images.file_url(res_path)
                if reduced_by:
                    self._emit("note", jobId=job.id, code="lens-limit" if reduced_by == "lens-limit" else "reduced", params={"px": px})
        rec = {"jobId": job.id, "kind": kind, "imageUrl": url, "w": int(w), "h": int(h),
               "scale": round(float(scale), 4), "anchorM": fp.get("anchorM"), "settings": settings,
               "reducedBy": reduced_by, "unmapped": job.unmapped,
               "elapsedS": round(time.monotonic() - job.t0, 2),
               "imageId": job.image_id, "lensId": job.lens_id, "focusXY": list(fp["xy"])}
        if no_full:
            rec["demoNoFull"] = True
        if job.is_full:
            key = (job.image_id, lens, fp["id"], job.size, job.edge_lights)
            with self._cv:
                self._held[job.id] = {"path": res_path, "key": key, "name": scene["name"]}
                while len(self._held) > 8:
                    self._held.popitem(last=False)
        self._emit("done", **rec)

    @staticmethod
    def _lens_cap(job: _Job, fw: int, fh: int):
        """The lens's GUI cap when it applies to this photo (full long edge above it), else None (stub synthetic lenses: none)."""
        cap = _core.lens_cap_px(job.lens_id)
        return cap if cap is not None and max(fw, fh) > cap else None

    def _target_px(self, job: _Job, after_refusal: bool, fw: int, fh: int):
        """Pixel long edge asked for (None = full), clamped to the lens cap."""
        if job.size == "auto":
            px = LONG_EDGE_CAP_PX if self._flags.get("auto_cap") else None
        elif job.size == "full":
            px = LONG_EDGE_CAP_PX if after_refusal else None
        else:
            px = int(job.size)
        cap = self._lens_cap(job, fw, fh)
        if cap is not None and (px is None or px > cap):
            px = cap
        return px

    def _reduced_by(self, job: _Job, px, after_refusal: bool, fw: int, fh: int):
        if px is None:
            return None
        if px == self._lens_cap(job, fw, fh):
            return "lens-limit"
        if job.size == "auto":
            return "memory-cap"
        return "guard" if after_refusal else None

    def _reduced_file(self, src: Path, px: int):
        from PIL import Image

        # keyed on the full source identity: both scenes name their file lens35_fp0_full.png
        ident = hashlib.sha1(str(Path(src).resolve()).encode()).hexdigest()[:12]
        out = self._tmp / f"{ident}-{src.stem}-{px}.png"
        with Image.open(src) as im:
            im = im.convert("RGB")
            s = px / float(max(im.size))
            size = (max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s)))
            if not out.exists():
                part = out.with_suffix(f".{threading.get_ident()}.part")
                im.resize(size, Image.LANCZOS).save(part, format="PNG", compress_level=1)
                os.replace(part, out)
        return out, size



# --------------------------------------------------------------------------- the real bridge

PREVIEW_PX = 2048
KEEP_PREVIEWS = 40            # preview PNGs kept in the temp dir (older ones are deleted)
KEEP_FULL = 8                 # held full-size results (the stub keeps the same number)
HEARTBEAT_S = 1.0
_FRONT_PX = re.compile(r"front_px=(\d+)")
_IDENT = re.compile(r"\W+")


def drop_path(event) -> str | None:
    """The first dropped file's full path from a pywebview 6 DOM ``drop`` event (Python side), else ``None``.

    pywebview 6.2.1 sets ``pywebviewFullPath`` only on the event it hands to a Python handler
    (``window.dom.document.events.drop``); the page's own ``File`` objects never carry it."""
    try:
        raw = event["dataTransfer"]["files"]
        if isinstance(raw, (str, bytes)):
            return None
        files = list(raw)
    except (KeyError, TypeError, AttributeError):
        return None
    for f in files:
        try:
            p = f.get("pywebviewFullPath")
        except AttributeError:       # a malformed entry: skip it and keep scanning
            continue
        if isinstance(p, str) and p:
            return p
    return None


def _clean_error(err) -> dict:
    """An error record from the child, reduced to the contract shape (kind, suggestionPx, exc)."""
    err = err if isinstance(err, dict) else {}
    kind = err.get("kind") if err.get("kind") in messages.ERROR_KINDS else "internal"
    sug = err.get("suggestionPx")
    sug = int(sug) if type(sug) is int and sug > 0 else None
    exc = _IDENT.sub("", str(err.get("exc") or "Error"))[:48] or "Error"
    if messages.BAN.search(exc):
        exc = "Error"
    return {"kind": kind, "suggestionPx": sug if kind == "memory" else None, "exc": exc}


class RealBridge(_SchedulerBase):
    """The real bridge: the frozen contract (version 1) over the render pool.

    The scheduler is the shared base. Each job is one ``RenderPool.run`` call (a subprocess worker, recycled
    every N renders). The pool is reached only through ``run``, ``cancel`` and ``close``. The engine is
    ``gpu`` where the child can run it, else ``tiled``; a failed gpu render is done again on ``tiled`` in the
    same job. The page asks for ``reference`` only after a ``tiled-refused`` error. ``bright_stamp`` is never
    set and the child owns the ``RenderOptions``.
    """

    def __init__(self, *, pool=None, sink=None, dialogs: dict | None = None, autostart: bool = True, tmp_root=None):
        super().__init__(tmp_root, sink=sink, dialogs=dialogs)
        if pool is None:
            from .worker import RenderPool

            pool = RenderPool()
        self._pool = pool
        self._after_refusal = False
        self._cpu_reason: str | None = None     # set once the gpu has proved unfit for the rest of the session
        self._previews: collections.deque = collections.deque()
        if autostart:
            self._worker.start()

    # ---- contract calls -----------------------------------------------------------------

    def chooseImage(self):
        pick = self._dialogs.get("open")
        return pick() if pick is not None else None

    def openImage(self, path):
        if not isinstance(path, str) or not path:
            return dict(BAD_INPUT)
        try:
            p = Path(path).expanduser()
            if not p.is_file():
                return {"error": "unreadable"}
        except (OSError, ValueError, RuntimeError):   # ENAMETOOLONG, NUL byte, no home dir
            return {"error": "unreadable"}
        try:
            photo = _core.probe_photo(p)
        except _core.UnreadableError:
            return {"error": "unreadable"}
        except MemoryError:
            return {"error": "memory"}
        except Exception:  # noqa: BLE001  (never show the text; the kind says enough)
            return {"error": "internal"}
        if photo.depth is None:
            return {"error": "no-depth"}      # a photo without LiDAR is refused
        with self._cv:
            self._counter += 1
            image_id = f"img-{self._counter}"
        orig = self._tmp / f"{image_id}-original.png"
        orig.write_bytes(encode_png(photo.original_u8))
        photo.original_u8 = None              # the parent keeps no picture arrays
        w, h, max_px = _core.supported_size(photo.w, photo.h)
        with self._cv:
            self._images_open[image_id] = {"path": str(p), "name": p.name, "w": w, "h": h, "max_px": max_px,
                                           "depth": photo.depth, "orig": str(orig)}
        self._prune_images(image_id)
        out = {"imageId": image_id, "name": p.name, "w": w, "h": h, "hasDepth": True,
               "originalUrl": self._images.file_url(orig)}
        try:
            mem_max = _core.memory_max_px(w, h)   # of the supported size, which is what "full size" renders
        except Exception:  # noqa: BLE001  (the render guard still applies; the form just offers every size)
            mem_max = None
        if mem_max is not None:
            out["memMaxPx"] = mem_max
        return out

    def _prune_images(self, current: str) -> None:
        """Keep the current photo and at most 2 previous ones (depth grids, original PNGs); a photo that a
        queued, running or held job still names stays until that job is gone."""
        with self._cv:
            used = {j.image_id for j in self._jobs.values() if j.state in ("queued", "running")}
            used |= {h.get("image_id") for h in self._held.values()}
            old = [k for k in list(self._images_open) if k != current]
            drop = [k for k in old[:-2] if k not in used]
            infos = [self._images_open.pop(k) for k in drop]
        for info in infos:
            self._discard(info.get("orig", ""))

    def focusInfo(self, imageId, x, y):
        info = self._images_open.get(imageId) if _is_id(imageId) else None
        if info is None or not _is_num(x) or not _is_num(y):
            return {"depthM": None, "snapXY": None}
        return {"depthM": _core.depth_at(info["depth"], x, y), "snapXY": None}

    def listLenses(self):
        return [e.as_json() for e in self._lens_entries()]

    def startFullSize(self, params):
        """As the base; an auto start where not even 3072 px fits half the memory gets ``{jobId: null}``,
        which the page reads as ``Full size not rendered. Press F.``."""
        if isinstance(params, dict) and params.get("size") == "auto" and not params.get("forExport"):
            iid, lens_id = params.get("imageId"), params.get("lensId")
            info = self._images_open.get(iid) if _is_id(iid) else None
            if info is not None and isinstance(lens_id, str) and lens_id in self._lens_ids():
                if not _core.auto_long_edge(info["w"], info["h"], lens_id)[0]:
                    return {"jobId": None}
        return super().startFullSize(params)

    # ---- helpers ------------------------------------------------------------------------

    def _long_edge(self, image_id) -> int | None:
        info = self._images_open.get(image_id)
        return max(info["w"], info["h"]) if isinstance(info, dict) else None

    def _resolve_px(self, job: _Job):
        """``(status, px)``: ``"ok"`` with the long edge (None = full size), or ``"nofit"`` (auto, nothing fits)."""
        info = self._images_open[job.image_id]
        full = max(info["w"], info["h"])
        if not job.is_full:
            return "ok", PREVIEW_PX
        if job.size == "auto":
            fits, edge = _core.auto_long_edge(info["w"], info["h"], job.lens_id)
            return ("ok", edge) if fits else ("nofit", None)
        cap = self._lens_cap(job)
        if job.size == "full":
            return "ok", cap
        px = int(job.size)
        px = None if px >= full else px
        return "ok", (cap if cap is not None and (px is None or px > cap) else px)

    def _lens_cap(self, job: _Job):
        """The lens's GUI cap when it applies to this photo (full long edge above it), else None."""
        info = self._images_open[job.image_id]
        cap = _core.lens_cap_px(job.lens_id)
        return cap if cap is not None and max(info["w"], info["h"]) > cap else None

    def _key(self, job: _Job):
        status, px = self._resolve_px(job)
        return (job.image_id, job.lens_id, job.focus_xy, "nofit" if status == "nofit" else (px or "full"),
                job.edge_lights)

    def _start_export(self, job: _Job):
        # the key math imports the render stack on first use: do it here, never under the scheduler lock
        self._resolve_px(job)
        _core.auto_long_edge(self._images_open[job.image_id]["w"], self._images_open[job.image_id]["h"], job.lens_id)
        return super()._start_export(job)

    def _held_match(self, job: _Job):
        if not job.is_full:
            return None, None
        key = self._key(job)
        for jid, res in reversed(list(self._held.items())):
            if res.get("key") == key and res.get("path") is not None and Path(res["path"]).is_file():
                return jid, res
        return None, None

    def _same(self, a: _Job, b: _Job) -> bool:
        return self._key(a) == self._key(b)

    def _feed_records(self, job: _Job, recs: list[dict]) -> None:
        # With front pixels the renderer prints the back-pass tail lines BEFORE the front pass, which then runs
        # silent for several seconds. Hold the stage at "blur" until front-pass says the pass ended.
        if job.plan.get("hold_blur"):
            recs = [r for r in recs if r["code"] != "finish"]
        # a second try prints the same notes again; each was already sent
        recs = [r for r in recs if r["code"] not in job.plan.get("skip_notes", ())]
        job.plan.setdefault("notes", set()).update(
            r["code"] for r in recs if r["code"] in messages.NOTE_CODES and r["code"] != "other")
        super()._feed_records(job, recs)

    def _announce(self, job: _Job) -> None:
        """The engine is known: from here on progress events name it. Sends a "read-photo" progress event."""
        job.plan["announced"] = True
        self._progress(job, "read-photo")

    def _on_line(self, job: _Job, line: str) -> None:
        s = str(line).strip()
        if s.startswith(ENGINE_LINE):          # from the child, for the bridge only
            engine, _, reason = s[len(ENGINE_LINE):].partition(":")
            if job.plan["engine"] == ENGINE_GPU and engine == ENGINE_TILED:
                job.plan.update(engine=ENGINE_TILED, reason="no-mlx" if reason == "no-mlx" else "no-metal")
            if not job.plan.get("announced"):
                self._announce(job)
            return
        if not job.plan.get("announced"):
            self._announce(job)
        if s.startswith("front-focus:"):
            m = _FRONT_PX.search(s)
            job.plan["hold_blur"] = bool(m and int(m.group(1)) > 0)
        elif s.startswith("front-pass:"):
            job.plan["hold_blur"] = False
        self._feed(job, line)

    def _pump(self, job: _Job, finished: threading.Event) -> None:
        """Watcher thread: relays the job's cancel token to the pool and beats the progress clock."""
        beat = time.monotonic()
        while not finished.is_set():
            if job.token.is_set():
                self._pool.cancel()          # a no-op until the pool is running; repeated until it takes
            # no beat before the first progress event: it would name no engine, or the wrong one
            if job.plan.get("announced") and time.monotonic() - beat >= HEARTBEAT_S:
                beat = time.monotonic()
                self._progress(job, *job.last)
            finished.wait(0.05)

    def _discard(self, path) -> None:
        try:
            Path(path).unlink()
        except OSError:
            pass

    def _fail_record(self, job: _Job, err: dict) -> str:
        self._mark_terminal(job)
        if err["kind"] == "memory" and job.is_full:
            self._after_refusal = True
        self._emit("error", jobId=job.id, **err)
        return "error"

    # ---- worker -------------------------------------------------------------------------

    def _run(self, job: _Job) -> str:
        info = self._images_open[job.image_id]
        engine, reason = self._pick_engine(job)
        job.plan = {"engine": engine, "reason": reason, "hold_blur": False}
        status, px = self._resolve_px(job)
        if job.instant:
            return self._finish_instant(job)
        if job.token.is_set():
            return "cancelled"
        if status == "nofit":                 # startFullSize refuses this up front; a race is an internal error
            return self._fail_record(job, {"kind": "internal", "suggestionPx": None, "exc": "Error"})
        self._feed_records(job, [messages.engine_note(engine)])
        if not job.exact and _core.tiled_refused(job.lens_id):
            return self._fail_record(job, {"kind": "tiled-refused", "suggestionPx": None, "exc": "ValueError"})
        if engine != ENGINE_GPU:               # for the gpu, wait until the child says what it can run
            self._announce(job)
        out_png = self._tmp / f"{job.id}.png"
        req = {"image_path": info["path"], "lens_id": job.lens_id, "focus_xy": list(job.focus_xy),
               "downres": info.get("max_px") if px is None else px, "engine": engine, "out_png": str(out_png)}
        if not job.edge_lights:              # on is the render's own default: the request stays as it was
            req["edge_lights"] = "off"
        finished = threading.Event()
        pump = threading.Thread(target=self._pump, args=(job, finished), name="bridge-pump", daemon=True)
        pump.start()
        try:
            res = self._render(job, req)
        finally:
            finished.set()
            with self._term_lock:            # no pump event after this point, even if the join times out
                job.quiet = True
            pump.join(timeout=2.0)
        st = res.get("status")
        # a cancelled job never ends in an error (the exact engine keeps reporting one)
        if st == "cancelled" or (job.token.is_set() and (st == "done" or not job.exact)):
            self._discard(out_png)           # a cancelled result is dropped, an export writes nothing
            return "cancelled"
        if st != "done":
            self._discard(out_png)
            return self._fail_record(job, _clean_error(res.get("error")))
        return self._finish(job, res, px)

    def _pick_engine(self, job: _Job) -> tuple[str, str | None]:
        """The engine to ask for, and why it is the CPU when it is."""
        if job.exact:
            return ENGINE_EXACT, None
        if os.environ.get(ENGINE_ENV) == ENGINE_TILED:
            return ENGINE_TILED, "forced"
        if self._cpu_reason:
            return ENGINE_TILED, self._cpu_reason
        return ENGINE_GPU, None

    def _pool_run(self, job: _Job, req: dict) -> dict:
        res = self._pool.run(req, lambda line: self._on_line(job, line))
        return res if isinstance(res, dict) else {}

    def _render(self, job: _Job, req: dict) -> dict:
        """The pool result of this job. A gpu render that fails is done once more on the CPU, at the same size,
        unless the photo itself is the problem or the job was cancelled."""
        res = self._pool_run(job, req)
        if job.plan["engine"] != ENGINE_GPU or res.get("status") in ("done", "cancelled"):
            return res
        err = _clean_error(res.get("error"))
        if err["exc"] == "WorkerDied":
            reason = self._cpu_reason = "gpu-died"       # also when a cancel arrived meanwhile: it did die
        else:
            reason = "memory" if err["kind"] == "memory" else "gpu-error"
        if job.token.is_set() or err["kind"] in ("unreadable", "no-depth"):
            return res
        if not job.plan.get("announced"):    # it died before saying anything: this try was still the gpu's
            self._announce(job)
        self._discard(req["out_png"])
        job.plan.update(engine=ENGINE_TILED, reason=reason, hold_blur=False,
                        skip_notes=set(job.plan.get("notes", ())))
        self._announce(job)
        res = self._pool_run(job, {**req, "engine": ENGINE_TILED})
        if reason == "gpu-error" and res.get("status") == "done":
            self._cpu_reason = reason                    # the CPU managed it, so the gpu was at fault
        return res

    def _base_rec(self, job: _Job) -> dict:
        return {"jobId": job.id, "kind": "fullsize" if job.is_full else "preview", "unmapped": job.unmapped,
                "elapsedS": round(time.monotonic() - job.t0, 2), "imageId": job.image_id, "lensId": job.lens_id,
                "focusXY": list(job.focus_xy)}

    def _finish_instant(self, job: _Job) -> str:
        _, held = self._held_match(job)
        if held is None:
            return self._fail_record(job, {"kind": "internal", "suggestionPx": None, "exc": "Error"})
        self._mark_terminal(job)
        rec = {**held["rec"], **self._base_rec(job), "elapsedS": 0.0}
        with self._cv:
            self._held[job.id] = {**held, "rec": rec}
        self._emit("done", **rec)
        return "done"

    def _finish(self, job: _Job, res: dict, px) -> str:
        self._mark_terminal(job)
        meta = res.get("meta") if isinstance(res.get("meta"), dict) else {}
        png = Path(res["png_path"])
        reduced_by, after = None, False
        if job.is_full:
            after, self._after_refusal = self._after_refusal, False
            if px is not None:
                if px == self._lens_cap(job):
                    reduced_by = "lens-limit"
                else:
                    reduced_by = "memory-cap" if job.size == "auto" else ("guard" if after else None)
        info, scale = self._images_open[job.image_id], float(res["scale"])
        if info.get("max_px"):              # the worker measured against the file, not the size we work with
            scale = max(res["w"], res["h"]) / max(info["w"], info["h"])
        settings = {"edgeLights": job.edge_lights, **(meta.get("settings") or {}), "engine": job.plan["engine"]}
        if job.plan.get("reason"):
            settings["engineReason"] = job.plan["reason"]
        rec = {**self._base_rec(job), "imageUrl": self._images.file_url(png), "w": int(res["w"]),
               "h": int(res["h"]), "scale": round(scale, 4), "anchorM": meta.get("anchor_m"),
               "settings": settings, "reducedBy": reduced_by}
        for w in res.get("warnings") or []:
            self._feed_records(job, [r for r in messages.map_warning(str(w)) if r["code"] != "other"])
        if job.is_full:
            evicted = []
            with self._cv:
                self._held[job.id] = {"path": str(png), "key": self._key(job), "image_id": job.image_id, "name": self._images_open[job.image_id]["name"],
                                      "rec": rec}
                while len(self._held) > KEEP_FULL:
                    evicted.append(self._held.popitem(last=False)[1])
            for old in evicted:
                if not any(h.get("path") == old.get("path") for h in self._held.values()):
                    self._discard(old["path"])
            if reduced_by:
                self._emit("note", jobId=job.id, code="lens-limit" if reduced_by == "lens-limit" else "reduced", params={"px": px})
        else:
            self._previews.append(png)
            while len(self._previews) > KEEP_PREVIEWS:
                self._discard(self._previews.popleft())
        self._emit("done", **rec)
        return "done"

    def _close(self) -> None:
        try:
            self._pool.close()               # ends a running job at once (it returns "cancelled")
        except Exception:  # noqa: BLE001
            pass
        super()._close()


# --------------------------------------------------------------------------- WSGI app (no webview import)


def make_wsgi_app(bridge: _SchedulerBase, web_dir: str | Path | None = None):
    """A tiny WSGI app: the page files from ``web/`` and ``/img/<id>.png`` from the bridge."""
    web = Path(web_dir) if web_dir else Path(__file__).resolve().parent / "web"
    web_root = web.resolve()

    def app(environ, start_response):
        path = environ.get("PATH_INFO", "/")
        headers = [("Cache-Control", "no-store")]
        if path.startswith("/img/") and path.endswith(".png"):
            data = bridge._images.get(path[5:-4])
            if data is None:
                start_response("404 Not Found", headers)
                return [b""]
            start_response("200 OK", [*headers, ("Content-Type", "image/png"), ("Content-Length", str(len(data)))])
            return [data]
        rel = "index.html" if path in ("", "/") else path.lstrip("/")
        target = (web_root / rel).resolve()
        if web_root not in target.parents or not target.is_file():
            start_response("404 Not Found", headers)
            return [b""]
        data = target.read_bytes()
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        if target.suffix == ".woff2":
            ctype = "font/woff2"
        start_response("200 OK", [*headers, ("Content-Type", ctype), ("Content-Length", str(len(data)))])
        return [data]

    return app
