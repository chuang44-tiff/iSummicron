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
G1_MD5 = "fb3fa6dec678604ff6a26bb2dc2b714b"
# Same argv + ``--occlusion-compositing on``.
ON_MD5 = "0786293178b678091b2de1b8eb540083"
# Same argv + ``--lens 50`` (OFF).
LENS50_MD5 = "8cdf5cb9471f21d3a87b88d400b6e066"
# md5 of the shipped tensor files (default_tensor_path("35") / ("50")).
TENSOR_MD5 = "7c7eb26a3986a1e8979c942acff5b253"
TENSOR_MD5_50 = "bd1ba69a50afb4b7a88c06314ed242d3"
# Non-default shipped artifacts: file name -> md5 (read by the release gate).
EXTRA_ARTIFACT_MD5 = {"psf_lens50_doublegauss_fu0.4.npz": "bd1ba69a50afb4b7a88c06314ed242d3"}

# s35 (0.5.3) front-content pin (Q14): the public kitchen image tapped at
# 0.90 0.60 (99 % of its pixels are nearer than the focus), canonical flags,
# default 35 mm f/2 tensor (OFF), front_focus default True.
KITCHEN_FRONT_IMAGE = "iphoneImage/Demo_input.HEIC"
KITCHEN_FRONT_XY = (0.90, 0.60)
KITCHEN_FRONT_MD5 = "bb3b77acb60b3d275ac989c028283915"
