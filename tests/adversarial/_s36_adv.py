"""Shared helpers for the section 36 adversarial tests (imports the unit helpers)."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "tests" / "unit", REPO / "tests" / "fixtures", REPO / "scripts" / "s36"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from _s36_helpers import events, make_bridge, wait_for  # noqa: E402,F401


def req(iid, **kw):
    return {"imageId": iid, "lensId": "35", "focusXY": [0.4, 0.4], **kw}


def strings(obj):
    """Every string inside a JSON-like object (keys and values)."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from strings(k)
            yield from strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from strings(v)
