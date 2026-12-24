"""s41: the page's clampXsize() must restore the user's export size after a capped lens (node-driven).

The real source lines (``lens``, ``lensOverCap``, ``clampXsize``) are cut out of app.js and run in node
against a stub state S. Skipped when node is absent.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[2] / "summicron" / "gui" / "web" / "app.js"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")


def _snippet() -> str:
    src = APP.read_text()
    parts = []
    for pat in (r"^const lens = .*$", r"^const lensOverCap = .*$", r"^function clampXsize\(\) \{.*\}$"):
        m = re.search(pat, src, re.M)
        assert m, pat
        parts.append(m.group(0))
    return "\n".join(parts)


def _run(steps):
    js = f"""
let S = {{ lenses: [{{id: "35"}}, {{id: "petzval85", maxLongEdge: 2048}}], lensId: "35",
          photo: {{w: 4284, h: 5712}}, xsize: "full", xwant: "full" }};
{_snippet()}
const out = [];
for (const st of {json.dumps(steps)}) {{
  if (st.lens) S.lensId = st.lens;
  if (st.pick) {{ S.xsize = S.xwant = st.pick; }}   /* what the segment click does */
  if (st.photo) S.photo = st.photo;
  clampXsize();
  out.push(S.xsize);
}}
console.log(JSON.stringify(out));
"""
    r = subprocess.run([NODE, "-e", js], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_full_survives_a_round_trip_through_a_capped_lens():
    assert _run([{"lens": "petzval85"}, {"lens": "35"}]) == ["2048", "full"]


def test_user_pick_4096_is_restored_too():
    assert _run([{"pick": "4096"}, {"lens": "petzval85"}, {"lens": "35"}]) == ["4096", "2048", "4096"]


def test_small_photo_is_never_clamped():
    assert _run([{"lens": "petzval85", "photo": {"w": 1500, "h": 2000}}]) == ["full"]


def test_pick_made_on_the_capped_lens_stays_after_switching_back():
    assert _run([{"lens": "petzval85", "pick": "2048"}, {"lens": "35"}]) == ["2048", "2048"]


def test_source_has_xwant_state_and_click_sets_it():
    src = APP.read_text()
    assert 'xwant: "full"' in src and "S.xsize = S.xwant = b.dataset.v" in src
