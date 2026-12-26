"""Canonical bench spec, PRIVATE, DEV-ONLY.

Single source of truth for the canonical bench argv and its md5 pins.
Consumed by ``summicron.tools.anchor_picker`` (emitted command template),
``tests/unit/test_back_compat_canonical.py`` (the canonical-bench md5 test) and mirrored by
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

# OFF (default) canonical render md5: G1 pin, any change is a showstopper (35 mm f/2 default).
G1_MD5 = "32da4c3113748b4485e2c2df579e88af"
# Same argv + ``--occlusion-compositing on``.
ON_MD5 = "289bae408dc4a6f5db8364544ebd909e"
# Same argv + ``--lens 50`` (OFF).
LENS50_MD5 = "869545e6737f05ed99547bc8ba78b9e0"
# md5 of the shipped tensor files (default_tensor_path("35") / ("50")).
TENSOR_MD5 = "331947ba3f65b4b0d10c74bfd2fca53b"
TENSOR_MD5_50 = "a05163557c4b51a1253b0b0b714e66f0"
# Non-default shipped artifacts: file name -> md5 (read by the release gate).
EXTRA_ARTIFACT_MD5 = {
    "psf_lens50_doublegauss_fu0.4.npz": "a05163557c4b51a1253b0b0b714e66f0",
    "psf_lenspetzval85_us2500046_fu0.4.npz": "3cad300b66c294fb86ac35195b1b9ecc",
}

# Front-content pin (0.5.3): the public kitchen image tapped at
# 0.90 0.60 (99 % of its pixels are nearer than the focus), canonical flags,
# default 35 mm f/2 tensor (OFF), front_focus default True.
KITCHEN_FRONT_IMAGE = "iphoneImage/Demo_input.HEIC"
KITCHEN_FRONT_XY = (0.90, 0.60)
KITCHEN_FRONT_MD5 = "e0d307eba56475553c44d063ee8b48d7"
