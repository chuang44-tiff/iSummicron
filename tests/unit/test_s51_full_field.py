"""Standing rule: a lens is traced over the full field of the photo format it is
made for, half field = atan(half diagonal / focal length); full frame 24 x 36 mm: 21.633 mm."""
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from summicron.render._artifacts import LENS_ARTIFACTS, default_tensor_path

LENSES = Path(__file__).resolve().parents[2] / "scripts" / "build_psf" / "lenses"
FULL_FRAME_HALF_DIAGONAL_MM = math.hypot(36.0, 24.0) / 2.0
TOL_DEG = 0.05

# Lenses that already ship with less than the full field. Never add a new lens here.
SHORT_FIELD: set[str] = set()

SPECS = {d["lens_id"]: d for d in (json.loads(p.read_text()) for p in sorted(LENSES.glob("*.json")))}


def _focal_mm(spec):
    if spec.get("efl_mm"):
        return float(spec["efl_mm"])
    m = re.search(r"ISUMMICRON_BUILD_PSF_EFL_MM=([0-9.]+)", spec.get("build_env") or "")
    if m:
        return float(m.group(1))
    with np.load(default_tensor_path(spec["lens_id"]), allow_pickle=False) as z:
        return float(z["efl_mm"])


def _full_field_deg(spec):
    half_diag = float(spec.get("format_half_diagonal_mm", FULL_FRAME_HALF_DIAGONAL_MM))
    return math.degrees(math.atan(half_diag / _focal_mm(spec)))


def test_every_shipped_lens_has_a_json():
    assert set(LENS_ARTIFACTS) <= set(SPECS)


@pytest.mark.parametrize("lens_id", sorted(SPECS))
def test_half_field_covers_the_format(lens_id):
    spec = SPECS[lens_id]
    short_by = _full_field_deg(spec) - float(spec["half_field_deg"])
    if lens_id in SHORT_FIELD:
        assert short_by > TOL_DEG, f"{lens_id} covers the full field now: remove it from SHORT_FIELD"
    else:
        assert short_by <= TOL_DEG, (
            f"{lens_id}: half field {spec['half_field_deg']} deg, the format needs "
            f"{_full_field_deg(spec):.3f} deg")
