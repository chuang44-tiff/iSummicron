"""Resolution of the ``auto`` render modes (Run 6 default flip, spec 1.2).

Pure and stdlib-only: ``resolve_auto`` maps (options, facts about the input)
to concrete modes plus the one-line notes the pipeline emits. Explicit
values are never overridden; ``auto`` is only ever the default.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ResolvedModes:
    hdr_source: str
    depth_source: str
    depth_guided: str
    depth_mapping: str
    tonemap: str
    notes: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    any_auto: bool = False

    def resolved_line(self) -> str:
        return (
            f"Resolved: hdr_source={self.hdr_source} "
            f"depth_source={self.depth_source} "
            f"depth_guided={self.depth_guided} "
            f"depth_mapping={self.depth_mapping} tonemap={self.tonemap}"
        )


# Gain of the energy-honest ``l1`` bright stamp when none is given.
DEFAULT_BRIGHT_STAMP_GAIN = 2.0


@dataclass(frozen=True)
class ResolvedStamp:
    bright_stamp: str
    bright_stamp_gain: float | None


def resolve_stamp(opts) -> ResolvedStamp:
    """Resolve the bright-stamp flags (pure).

    Stamp: ``auto`` -> ``l1``. Gain:
    ``None`` under a ``peak`` stamp, else the explicit value or 2.0 (``is
    None`` idiom, not truthiness).
    """
    stamp = opts.bright_stamp
    if stamp == "auto":
        stamp = "l1"
    if stamp == "peak":
        gain = None
    else:
        gain = (
            DEFAULT_BRIGHT_STAMP_GAIN if opts.bright_stamp_gain is None
            else opts.bright_stamp_gain
        )
    return ResolvedStamp(bright_stamp=stamp, bright_stamp_gain=gain)


PEAK_FRONT_REFUSAL = (
    "--bright-stamp peak is refused with front focus on (the peak stamp does "
    "not conserve front-light energy); use --bright-stamp l1 (the default; "
    "render(): a float bright_stamp_gain) or, Python API only, "
    "front_focus=False"
)


def refuse_peak_front(front_runs, bright_stamp_gain, bright_thresh) -> None:
    """OB-16 ruling A (user 2026-12-02), pure: refuse the peak bright stamp
    (``bright_stamp_gain is None``) when the front pass runs and the bright
    pass is on (``bright_thresh < 1e9``; 1e9 is the bright-pass-off sentinel).

    "The default" in ``PEAK_FRONT_REFUSAL`` refers to the CLI and
    ``RenderOptions``; a direct ``render()`` call defaults to
    ``front_focus=False``, so it reaches this refusal only when the caller
    passes ``front_focus=True`` with a front mask and no gain.
    """
    if front_runs and bright_stamp_gain is None and bright_thresh < 1e9:
        raise ValueError(PEAK_FRONT_REFUSAL)


def resolve_front(front_focus: bool, schema_version) -> str:
    """s35 A5 (locked-spec-s35.md §3): the fixed front switch, resolved. Pure.

    Returns ``"signed"`` iff ``front_focus`` is truthy AND the tensor declares
    schema ``"2.0"`` (the only schema that carries traced front nodes);
    every other combination — including a missing/foreign schema — returns
    ``"folded"`` (today's |Δdp| path, byte-identical). ``resolved_line()`` is
    untouched; the caller additionally requires a non-None, non-empty front
    mask before any front code runs (spec §2 "render() without a mask", E4).
    """
    if bool(front_focus) and str(schema_version) == "2.0":
        return "signed"
    return "folded"


MONOCULAR_NOTE = (
    "note: depth_source auto -> monocular (no LiDAR depth in input); "
    "relative depth, pass --depth-scale N for stronger blur"
)


def resolve_hdr_source(
    requested: str, *, loader_available: bool, has_hdr_data: bool
) -> tuple[str, str | None]:
    """Resolve ``--hdr-source`` (Rev 3). Returns ``(value, note_or_None)``.

    Explicit ``macos`` / ``none`` are returned unchanged (``macos`` stays
    strict: the loader errors as before if unavailable). ``auto`` picks
    ``macos`` iff the loader is available AND the photo carries HDR data;
    otherwise ``none`` plus one fallback note.
    """
    if requested != "auto":
        return requested, None
    if loader_available and has_hdr_data:
        return "macos", None
    reason = (
        "HDR loader unavailable (needs macOS + pyobjc-framework-Quartz)"
        if not loader_available else "no HDR gain map in input"
    )
    return "none", f"note: hdr_source auto -> none ({reason})"


def resolve_auto(
    opts, *, has_lidar: bool, hdr_headroom: bool,
    hdr_source: str | None = None, nonfinite: bool = False,
) -> ResolvedModes:
    """Resolve every ``auto`` in ``opts``.

    ``has_lidar``: the LiDAR extraction returned an array.
    ``hdr_headroom``: the loaded (post-downres) buffer has a finite
    ``max > 1.001``.
    ``hdr_source``: the already-resolved HDR source (the pipeline passes it);
    defaults to ``opts.hdr_source`` (an unresolved ``auto`` counts as none).
    ``nonfinite``: the HDR buffer has NaN/Inf pixels (tonemap auto -> ci).
    Raises ``ValueError`` for explicit requests the input cannot satisfy.
    """
    notes: list[str] = []
    warns: list[str] = []
    hdr = hdr_source if hdr_source is not None else opts.hdr_source
    if hdr == "auto":
        hdr = "none"
    src_in, gd_in, map_in, tm_in = (
        opts.depth_source, opts.depth_guided, opts.depth_mapping, opts.tonemap,
    )
    any_auto = "auto" in (src_in, gd_in, map_in, tm_in, opts.hdr_source)

    # ---- depth source
    if src_in == "lidar":
        if not has_lidar:
            raise ValueError(
                "--depth-source=lidar but image has no embedded depth aux."
            )
        src = "lidar"
    elif src_in == "monocular":
        src = "monocular"
    else:
        src = "lidar" if has_lidar else "monocular"
        if src == "monocular":
            notes.append(MONOCULAR_NOTE)

    # ---- guided / mapping
    if gd_in == "auto":
        gd = "on" if src == "lidar" else "off"
    else:
        gd = gd_in
    if map_in == "auto":
        mp = "diopter" if src == "lidar" else "linear"
    else:
        mp = map_in
    if src != "lidar" and src_in == "auto":
        if map_in == "diopter":
            raise ValueError(
                "--depth-mapping diopter requires LiDAR depth; the image has "
                "no depth aux image (pass --depth-source monocular only with "
                "--depth-mapping linear)"
            )
        if gd_in == "on":
            raise ValueError(
                "--depth-guided on requires LiDAR depth; the image has no "
                "depth aux image"
            )
    if (
        map_in == "auto" and mp == "linear"
        and not isinstance(opts.depth_gain, str)
    ):
        w = (
            f"--depth-gain {opts.depth_gain:g} is ignored: depth mapping "
            "resolved to linear (no LiDAR depth)"
        )
        warns.append(w)

    # ---- tonemap
    if tm_in == "auto":
        if hdr == "none":
            tm = "ci"
        elif opts.shadow_match_mode == "on":
            tm = "ci"
            notes.append(
                "note: tonemap auto -> ci (--shadow-match-mode on uses the "
                "Core Image path)"
            )
        elif nonfinite:
            tm = "ci"
            notes.append(
                "note: tonemap auto -> ci (non-finite pixels in the HDR buffer)"
            )
        elif not hdr_headroom:
            tm = "ci"
            notes.append("note: tonemap auto -> ci (no HDR headroom in input)")
        else:
            tm = "input-lut"
    else:
        tm = tm_in
    if opts.bright_pass_thresh == "auto" and tm == "ci":
        notes.append(
            "note: bright_pass_thresh auto -> 1.0 (tonemap resolved to ci)"
        )

    return ResolvedModes(
        hdr_source=hdr, depth_source=src, depth_guided=gd, depth_mapping=mp, tonemap=tm,
        notes=tuple(notes), warnings=tuple(warns), any_auto=any_auto,
    )


# S33 engine switch. The note is printed only when a non-reference engine is
# requested together with --occlusion-compositing on.
ENGINE_NAMES = ("reference", "tiled", "gpu")
ENGINE_ON_NOTE = (
    "note: engine tiled -> reference (--occlusion-compositing on runs on the "
    "reference engine in 0.5.3)"
)
ENGINE_ON_NOTE_GPU = (
    "note: engine gpu -> reference (--occlusion-compositing on runs on the "
    "reference engine in 0.5.3)"
)


def resolve_engine(engine: str, occlusion_compositing: str):
    """Pure. Returns ``(effective_engine, note_or_None)``.

    ``tiled`` / ``gpu`` with occlusion compositing ON fall back to
    ``reference`` with ``ENGINE_ON_NOTE`` / ``ENGINE_ON_NOTE_GPU``; every other combination is returned unchanged with no
    note (the default engine never prints a note).
    """
    if engine == "tiled" and occlusion_compositing == "on":
        return "reference", ENGINE_ON_NOTE
    if engine == "gpu" and occlusion_compositing == "on":
        return "reference", ENGINE_ON_NOTE_GPU
    return engine, None


# s40 (0.5.5) ``back_halo``: H-a per-slab source mask + H-c spill taper.
BACK_HALO_VALUES = ("off", "on", "auto")
BACK_HALO_NOTE_ON = "note: back_halo on (per-slab source mask + depth-scaled spill taper)"
BACK_HALO_NOTE_GUARD = (
    "note: back_halo auto -> off (the memory guard of the effective engine does "
    "not admit this render with the halo terms; use --downres N)"
)
BACK_HALO_NOTE_STRONG = (
    "note: back_halo auto -> off (this lens blurs too strongly for the halo fix)"
)

# s42 (0.6.0) ``edge_layers``: depth-ordered edge layers, replacing the halo fix and the front pass.
EDGE_LAYERS_VALUES = ("off", "on", "auto")
EDGE_LAYERS_LINE_ON = "render: edge_layers on, depth layers cut at {cuts} D"
EDGE_LAYERS_NOTE_SKIP = "note: edge_layers auto -> off (layers need {})"


def resolve_back_halo(back_halo: str, occlusion_compositing: str,
                      back_blend: str, engine: str,
                      front_focus: bool = True) -> str:
    """Pure. ``engine`` is the EFFECTIVE engine (after ``resolve_engine``); it is currently UNUSED by
    the resolution (every engine resolves alike since the T2 ports) and is kept for the callers.

    Returns ``"off"``, ``"on"`` or ``"auto"`` (an ``auto`` candidate that
    still has to pass the memory guard of the effective engine). ``auto`` is off, silently,
    under occlusion compositing on or ``back_blend="legacy"`` (amendment
    r9-A1.3). An
    explicit ``"on"`` raises ``ValueError`` with occlusion compositing on or
    ``back_blend="legacy"``.
    The blur-strength rule (``_halo.AUTO_MAX_SLOPE``) needs the tensor, so ``render``
    applies it to an ``"auto"`` result; it never changes an explicit ``"on"``.
    Fold mode (A2.2): ``front_focus`` here is the mapping that actually runs
    (signed), not the user's flag; when it is False (folded mapping: flag off,
    a schema-1.0 tensor, or no front mask) ``auto`` is off and ``"on"`` raises
    ``ValueError``, because folded near pixels would be masked as background.
    """
    if not isinstance(back_halo, str) or back_halo not in BACK_HALO_VALUES:
        raise ValueError("back_halo must be 'off', 'on' or 'auto'")
    if back_halo == "off":
        return "off"
    if back_halo == "on":
        if occlusion_compositing == "on":
            raise ValueError(
                "back_halo='on' cannot be combined with --occlusion-compositing on"
            )
        if back_blend == "legacy":
            raise ValueError("back_halo='on' requires back_blend='tent'")
        if not front_focus:
            # A2.2: folded near pixels would be masked as if background.
            raise ValueError("back_halo='on' requires front_focus=True")
        return "on"
    if (occlusion_compositing == "on" or back_blend == "legacy"
            or not front_focus):
        return "off"
    return "auto"


def edge_layers_auto_acts(back_halo_mode: str) -> bool:
    """Pure. Whether ``edge_layers="auto"`` acts for this render (before the options of
    :func:`edge_layers_auto_skip`): every lens, when ``back_halo`` resolves to "auto".
    It does not for an explicit ``back_halo`` value (the 0.5.5 path stays reachable),
    occlusion compositing, a legacy blend or fold mode. The renderer and the GUI memory
    estimate both ask here.
    """
    return back_halo_mode == "auto"


def edge_layers_auto_skip(*, linear_depth: bool, box_parity: str,
                          peak_stamp: bool) -> str | None:
    """Pure. The ``note:`` line when ``"auto"`` acts for this render but layers cannot
    apply, or None. A legacy blend, occlusion and fold mode are silent: ``back_halo``
    "auto" is silent there too.
    """
    if linear_depth:
        return EDGE_LAYERS_NOTE_SKIP.format("the diopter depth mapping")
    if box_parity == "legacy":
        return EDGE_LAYERS_NOTE_SKIP.format("box_parity='odd'")
    if peak_stamp:
        return EDGE_LAYERS_NOTE_SKIP.format("the l1 bright stamp, not peak")
    return None


def edge_layers_refusal(*, occlusion_compositing: str, back_blend: str, box_parity: str,
                        back_halo: str, front_focus: bool, peak_stamp: bool) -> str | None:
    """Pure. Why ``edge_layers="on"`` cannot be honoured, or None.

    ``front_focus`` is the mapping that actually runs (signed), not the flag:
    False covers fold mode, a schema 1.0 tensor and a missing front mask.
    """
    if occlusion_compositing == "on":
        return "edge_layers='on' cannot be combined with --occlusion-compositing on"
    if back_blend == "legacy":
        return "edge_layers='on' requires back_blend='tent'"
    if box_parity == "legacy":
        return "edge_layers='on' requires box_parity='odd'"
    if back_halo == "on":
        return "edge_layers='on' cannot be combined with back_halo='on'"
    if not front_focus:
        return "edge_layers='on' requires front_focus=True and a schema 2.0 tensor"
    if peak_stamp:
        return "edge_layers='on' requires the l1 bright stamp, not peak"
    return None
