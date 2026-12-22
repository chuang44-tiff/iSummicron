"""Trademark and text fence: nothing the window can show carries a brand or option syntax."""
import ast
import json
import re
from pathlib import Path

import pytest
from _s36_helpers import events, make_bridge, wait_for

from summicron.gui import bridge, identity, lenses, messages

REPO = Path(__file__).resolve().parents[2]
CORPUS = REPO / "tests" / "fixtures" / "s36_progress_corpus.txt"
BRAND = re.compile(r"summicron|leica|leitz", re.I)
UI_BAN = re.compile(r"summicron|leica|leitz|--[a-z]|ISUMMICRON_|pip install", re.I)


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _strings(k)
            yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v)


def _check(obj, where):
    bad = [s for s in _strings(obj) if UI_BAN.search(s)]
    assert not bad, (where, bad)


def _corpus():
    rows = []
    for ln in CORPUS.read_text().splitlines():
        kind, _, text = ln.partition("\t")
        rows.append((kind, ast.literal_eval(text)))
    return rows


def test_corpus_really_contains_the_brand():
    assert any(BRAND.search(t) for _, t in _corpus())


def test_mapper_output_over_recorded_corpus_is_clean():
    codes = set()
    for kind, text in _corpus():
        recs = messages.map_line(text) if kind == "progress" else messages.map_warning(text)
        _check(recs, text)
        codes |= {r["code"] for r in recs}
    assert {"read-photo", "read-depth", "load-lens", "prepare", "blur", "finish", "depth-lidar", "hdr-tone",
            "sharpness"} <= codes
    assert messages.map_line("Loading image: /x/y.heic") == [{"code": "read-photo", "params": {}}]
    assert messages.map_line("  Slab 4/11") == [{"code": "blur", "params": {"step": 4, "steps": 11}}]
    assert messages.map_line("something new") == [{"code": "other", "params": {}}]


def test_back_halo_notes_map_to_a_stage():
    from summicron.render._resolve import BACK_HALO_NOTE_GUARD, BACK_HALO_NOTE_ON

    for line in (BACK_HALO_NOTE_ON, BACK_HALO_NOTE_GUARD):
        assert messages.map_line(line) == [{"code": "prepare", "params": {}}], line


def test_negative_control_raw_line_fails_the_fence():
    raw = [t for k, t in _corpus() if t.startswith("Loading tensor")][0]
    with pytest.raises(AssertionError):
        _check({"code": "load-lens", "text": raw}, "raw")


def test_constructed_exceptions_and_warnings():
    class MemoryBudgetError(RuntimeError):
        def __init__(self):
            super().__init__("estimated 13 GiB exceeds --max-bytes; set ISUMMICRON_MAX_BYTES; summicron")
            self.suggested_downres = 4096

    class SummicronError(Exception):
        pass

    m = messages.map_exception(MemoryBudgetError())
    assert m == {"kind": "memory", "suggestionPx": 4096, "exc": "MemoryBudgetError"}
    _check(m, "memory")
    e = messages.map_exception(SummicronError("x"))
    assert e["kind"] == "internal" and e["exc"] == "Error"
    _check(e, "brand class")
    _check(messages.map_warning("UserWarning: Center SSIM 0.670 < 0.80"), "ssim")
    _check(messages.map_warning("UserWarning: pass --tonemap ci; see summicron docs"), "other")
    # the aperture note holds option syntax and must never be forwarded
    from summicron.gui import _core
    assert "aperture_note" not in _core.lens_meta("35")


def test_identity_and_lenses_are_clean():
    _check([identity.APP_NAME, identity.BUNDLE_ID, identity.TEMP_PREFIX,
            identity.export_name("IMG_1.HEIC", 35, 2.0)], "identity")
    assert identity.export_name("Demo_input.HEIC", 35.0, 2.0) == "Demo_input-35mm-f2.jpg"
    assert identity.export_name("a/b.heic", 50, 1.4) == "b-50mm-f1.4.jpg"
    _check([e.as_json() for e in lenses.list_lenses()], "lenses")


def test_stub_payloads_over_every_state_are_clean(tmp_path):
    b, iid = make_bridge(tmp_path, scale=0.003)
    sweep = [b.listLenses(), b.stubInfo(), b.chooseImage()]
    req = {"imageId": iid, "lensId": "35", "focusXY": [0.4, 0.4]}
    for state in bridge.STATES:
        sweep.append(b.debugForce(state))
        if state.startswith("err-") and state not in ("err-unreadable", "err-no-depth"):
            for r in (b.startPreview(req), b.startFullSize({**req, "size": "auto", "forExport": False})):
                wait_for(lambda: b._running is None and not b._pending_preview and not b._pending_view)
            wait_for(lambda: b._running is None)
        if state in ("err-unreadable", "err-no-depth"):
            sweep.append(b.openImage("demo:kitchen"))
    b.debugForce("reset")
    sweep.append(b.openImage("demo:christmas"))
    for kw in ({"size": "full"}, {"size": 4096, "exact": True}):
        j = b.startFullSize({**req, "forExport": False, **kw})["jobId"]
        wait_for(lambda: any(e["jobId"] == j and e["type"] in ("done", "error") for e in events(b)
                             if "jobId" in e))
        sweep.append(b.fullSizeRegion(j, 0, 0, 16, 16))
        sweep.append(b.saveFullSize(j))
    wait_for(lambda: b._running is None)
    sweep.append(list(b._sent))
    json.dumps(sweep)
    for item in sweep:
        for s in _strings(item):
            if s.startswith(("/var/", "/tmp/", "/private/")):  # a saved export path: the user's own folder
                continue
            assert not UI_BAN.search(s), s
    b._close()


def _py_strings(path: Path):
    tree = ast.parse(path.read_text())
    docs = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            d = node.body[0] if node.body else None
            if isinstance(d, ast.Expr) and isinstance(getattr(d, "value", None), ast.Constant) \
                    and isinstance(d.value.value, str):
                docs.add(id(d.value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            yield node.value


def test_static_scan_of_gui_and_scripts_strings():
    files = [*(REPO / "summicron" / "gui").glob("*.py"), *(REPO / "scripts" / "s36").glob("*.py")]
    assert files
    bad = []
    for f in files:
        for s in _py_strings(f):
            if BRAND.search(s):
                bad.append((f.name, s[:80]))
    assert not bad, bad


def test_static_scan_negative_control(tmp_path):
    f = tmp_path / "x.py"
    f.write_text('"""doc"""\nX = "Loading tensor: /work/iSummicron/a.npz"\n')
    assert any(BRAND.search(s) for s in _py_strings(f))


def test_static_scan_of_web_files():
    web = REPO / "summicron" / "gui" / "web"
    files = [p for p in web.rglob("*") if p.suffix in (".js", ".html", ".css")] if web.is_dir() else []
    if not files:
        pytest.skip("summicron/gui/web has no js/html/css yet")
    bad = [(p.name, m.group(0)) for p in files for m in BRAND.finditer(p.read_text())]
    assert not bad, bad
