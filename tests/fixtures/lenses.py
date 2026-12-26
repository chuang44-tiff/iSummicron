"""Shipped-lens ids shared by tests that truly need one particular kind of lens."""
import json
from pathlib import Path

# The one shipped Petzval (also the only coarse-pitch tensor). Change here when it is replaced.
PETZVAL_LENS = "petzval85"

# An unpinned lens for the builder identity rules (not a shipped lens).
NEWLENS = {
    "name": "Test-only lens for the builder identity rules (not a shipped lens)",
    "lens_id": "newlens",
    "half_field_deg": 14.2775,
    "citation": "ray-traced from the expired US patent 2,500,046, using optiland",
    "gs_reference": "scan",
    "prescription_variant": "patent",
    "units": ("patent units, F = 100 mm, aperture f/2.0 (Fig. 3); field +-8 to 10 deg (text), Fig. 4 "
        "plotted to 7 deg; last thickness = patent BF 56.5 (refocused by the builder)"),
    "modified_from_patent": False,
    "stop_assumed": True,
    "surfaces": [
        {"id": "R1", "radius": 70.97, "thickness": 15.0, "nd": 1.523, "vd": 58.6},
        {"id": "R2", "radius": -56.79, "thickness": 4.5, "nd": 1.617, "vd": 38.5},
        {"id": "R3", "radius": "inf", "thickness": 18.9, "nd": None, "vd": None},
        {"id": "STOP", "radius": None, "thickness": 30.4, "nd": None, "vd": None, "stop": True},
        {"id": "R4", "radius": 119.91, "thickness": 3.8, "nd": 1.649, "vd": 33.8},
        {"id": "R5", "radius": 40.87, "thickness": 0.9, "nd": None, "vd": None},
        {"id": "R6", "radius": 46.87, "thickness": 7.5, "nd": 1.697, "vd": 56.1},
        {"id": "R7", "radius": -282.05, "thickness": 56.5, "nd": None, "vd": None},
    ],
}


def write_newlens(directory):
    """``NEWLENS`` as a lens JSON file in ``directory``; returns its path."""
    path = Path(directory) / "lens_newlens.json"
    path.write_text(json.dumps(NEWLENS, indent=2))
    return path
