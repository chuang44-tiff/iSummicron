"""Canonical bench spec — PRIVATE, DEV-ONLY (HYG-0).

Single source of truth for the canonical bench argv and its md5 pins.
Consumed by ``summicron.tools.anchor_picker`` (emitted command template),
``tests/unit/test_back_compat_canonical.py`` (G1 gate) and mirrored by
``runs/vibe_bench/README.md``. It ships in the wheel only because
``anchor_picker`` imports it; it is NOT a public API and is intentionally
not re-exported from ``summicron.render``.

``CANONICAL_FLAGS`` omits ``--image``, ``--focus-xy``, ``--output`` and
``--tensor`` / ``--lens`` (the renderer defaults to the wheel-shipped 35 mm
f/2 tensor). Stdlib-only: no imports.
"""

CANONICAL_FLAGS = (
    "--depth-source", "lidar",
    "--downres", "2048",
    "--hdr-source", "macos",
)

G1_IMAGE = "iphoneImage/IMG_6915.HEIC"
G1_FOCUS_XY = (0.40, 0.45)

# OFF (default) canonical render md5 — G1 SHOWSTOPPER pin (35 mm f/2 default).
G1_MD5 = "4080d854669f2d0108065b58af3f9794"
# Same argv + ``--occlusion-compositing on``.
ON_MD5 = "998396b41401d3330780831e7a78cfe9"
# Same argv + ``--lens 50`` (OFF).
LENS50_MD5 = "c174103b408a1c9a3c01d843b3478d41"
# md5 of the shipped tensor files (default_tensor_path("35") / ("50")).
TENSOR_MD5 = "331947ba3f65b4b0d10c74bfd2fca53b"
TENSOR_MD5_50 = "a05163557c4b51a1253b0b0b714e66f0"
# Non-default shipped artifacts: file name -> md5 (read by the release gate).
EXTRA_ARTIFACT_MD5 = {
    "psf_lens50_doublegauss_fu0.4.npz": "a05163557c4b51a1253b0b0b714e66f0",
    "psf_lenspetzval35_us2500046_fu0.4.npz": "3027acbf32d91bd12606b6d2674f970e",
}

# s35 (0.5.3) front-content pin (Q14): the public kitchen image tapped at
# 0.90 0.60 (99 % of its pixels are nearer than the focus), canonical flags,
# default 35 mm f/2 tensor (OFF), front_focus default True.
KITCHEN_FRONT_IMAGE = "iphoneImage/Demo_input.HEIC"
KITCHEN_FRONT_XY = (0.90, 0.60)
KITCHEN_FRONT_MD5 = "e222e3cfeabb9787ae31b076ce6afd7c"
