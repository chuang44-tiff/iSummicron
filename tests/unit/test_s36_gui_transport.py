"""L1 pixel gate: PNG encode/decode is byte-exact and carries no colour chunks."""
import struct

import numpy as np

from summicron.gui.bridge import decode_png, encode_png


def _chunks(data: bytes):
    pos, out = 8, []
    while pos < len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        out.append(data[pos + 4:pos + 8].decode())
        pos += 12 + n
    return out


def test_roundtrip_ramp_noise_constant():
    ramp = np.tile(np.arange(256, dtype=np.uint8)[None, :, None], (8, 1, 3))
    noise = np.random.default_rng(3).integers(0, 256, (37, 53, 3), dtype=np.uint8)
    const = np.full((16, 16, 3), 77, np.uint8)
    for a in (ramp, noise, const):
        png = encode_png(a)
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        assert set(_chunks(png)) <= {"IHDR", "IDAT", "IEND"}
        assert np.array_equal(decode_png(png), a)
