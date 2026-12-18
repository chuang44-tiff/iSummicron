"""Text fence (roadmap section 6.2) under hostile renderer lines, exceptions and stub states."""
from __future__ import annotations

import re
import time
from pathlib import Path

import pytest
from _s36_adv import REPO, events, make_bridge, req, strings, wait_for

from summicron.gui import messages as M

BAN = re.compile(r"summicron|leica|leitz", re.I)
UI_BAN = re.compile(r"summicron|leica|leitz|--[a-z]|ISUMMICRON_|pip install", re.I)
ABS_PATH = re.compile(r"(?:^|[\s'\"(=:])(?:/(?:Users|Volumes|home|private|tmp|var|opt|etc|Library)\b|~/|[A-Za-z]:\\)")
TRACE = re.compile(r"Traceback|File \"|line \d+, in", re.I)
HOME = str(Path.home())
# Path pieces are joined at run time so this file carries no literal machine path (privacy gate).
U, V, P = "/" + "Users/", "/" + "Volumes/", "/" + "private/var/" + "folders/"
REPO_NAME, REPO_PARENT = REPO.name, REPO.parent.name

HOSTILE_LINES = [
    f"Loading image: {U}someone/Pictures/Leica M10/summicron-35.heic",
    f"Loading image: {HOME}/Desktop/IMG_0001.HEIC",
    f"Loading image: {V}Media/Fotos/\u00dcrlaub/Caf\u00e9\u2013Stra\u00dfe/\u5199\u771f.heic",
    f"Loading tensor: {REPO}/summicron/_artifacts/psf_lens35.npz",
    "Downres: 5712x4284 -> 2048x1536 (--downres 2048)",
    f"Extracting LiDAR depth from {P}xx/LEITZ.heic ...",
    f"Resolved: hdr_source={U}x/summicron depth_source=lidar tonemap=input-lut lens=/tmp/LEICA.npz",
    "  diopter: anchor_m=0.6180 gain=1.000 (ISUMMICRON_MAX_BYTES=1)",
    f"  Slab 3/11 {U}someone/summicron",
    "Traceback (most recent call last):",
    f'  File "{REPO}/summicron/render/convolve.py", line 2742, in render',
    "summicron.render.convolve.MemoryBudgetError: needs 30 GiB; try --downres 2048 (pip install summicron)",
    "render: Leica Summicron-M 35 f/2 ASPH. not supported",
    f"Done. wrote {HOME}/runs/render/out.jpg",
    "LEICA", "lEiTz", "SuMmIcRoN", "\x00\x1b[31mred\x1b[0m summicron", "Slab 1/1\nsummicron " + "/etc/passwd",
    "", " ", "\u2028summicron\u2029",
]


def _clean(obj):
    for s in strings(obj):
        assert not UI_BAN.search(s), s
        assert not ABS_PATH.search(s), s
        assert not TRACE.search(s), s
        assert HOME not in s, s


@pytest.mark.parametrize("line", HOSTILE_LINES)
def test_map_line_never_lets_raw_text_through(line):
    recs = M.map_line(line)
    _clean(recs)
    for r in recs:
        assert set(r) == {"code", "params"}
        assert r["code"] in M.STAGE_CODES + M.NOTE_CODES
        for v in r["params"].values():
            assert isinstance(v, (int, float)), r


@pytest.mark.parametrize("line", HOSTILE_LINES)
def test_map_warning_never_lets_raw_text_through(line):
    _clean(M.map_warning(line))


@pytest.mark.parametrize("text", ["Center SSIM 1.2.3 < 0.80", "Center SSIM . < 0.8", "Center SSIM 0.5 < ..."])
def test_map_warning_with_malformed_number_does_not_raise(text):
    _clean(M.map_warning(text))


def test_map_line_accepts_non_str_input():
    for obj in (None, 12, ("Loading image: " + U + "x/summicron.heic").encode(), ["summicron"], {"a": U}):
        _clean(M.map_line(obj))


@pytest.mark.parametrize("cls_name", ["LeicaError", "summicronFail", "LEITZ", "X" * 200, "Ünïcødé", "_", "a b"])
def test_exc_name_is_clean_and_bounded(cls_name):
    exc_t = type(cls_name, (Exception,), {})
    e = exc_t(U + "someone/Leica/summicron.heic\nTraceback (most recent call last)")
    rec = M.map_exception(e)
    _clean(rec)
    assert len(rec["exc"]) <= 48 and re.fullmatch(r"\w+", rec["exc"])
    assert rec["kind"] in M.ERROR_KINDS


def test_map_exception_never_reads_str_exc():
    class Boom(Exception):
        def __str__(self):
            raise AssertionError("str(exc) was read")

        __repr__ = __str__

    assert M.map_exception(Boom())["exc"] == "Boom"


@pytest.mark.parametrize("sug", [U + "x/summicron", "abc", float("nan"), float("inf"), [1, 2]])
def test_map_exception_with_hostile_suggested_downres_does_not_raise(sug):
    exc_t = type("MemoryBudgetError", (Exception,), {})
    e = exc_t("x")
    e.suggested_downres = sug
    rec = M.map_exception(e)
    assert rec["kind"] == "memory" and rec["suggestionPx"] is None


def test_hostile_lines_fed_through_the_stub_emit_clean_events(tmp_path):
    """Area 4 through the bridge: each hostile line goes through StubBridge._feed, then every sent event is scanned."""
    from summicron.gui.bridge import _Job

    b, iid = make_bridge(tmp_path, autostart=False)
    try:
        job = _Job("preview", iid, "35", (0.4, 0.4))
        n0 = len(events(b))
        for line in HOSTILE_LINES:
            b._feed(job, line)
        for w in HOSTILE_LINES:
            b._feed_records(job, M.map_warning(w))
        evs = events(b)[n0:]
        assert evs, "the feed must emit events"
        for e in evs:
            _clean(e)
            assert e["type"] in ("progress", "note")
            if e["type"] == "note":
                assert e["code"] in M.NOTE_CODES
                assert all(isinstance(v, (int, float)) for v in e["params"].values())
        assert job.unmapped > 0
    finally:
        b._close()


def test_every_stub_event_over_every_state_is_clean(tmp_path):
    b, iid = make_bridge(tmp_path, scale=0.005)
    try:
        ret = [b.stubInfo(), b.listLenses(), b.focusInfo(iid, 0.4, 0.4)]
        for st in b.stubInfo()["states"]:
            ret.append(b.debugForce(st))
            o = b.openImage("demo:kitchen")
            ret.append(o)
            i2 = o.get("imageId", iid)
            ret.append(b.listLenses())
            for kw in ({}, {"exact": True}):
                ret.append(b.startPreview(req(i2, **kw)))
                ret.append(b.startFullSize(req(i2, size="auto", **kw)))
                ret.append(b.startFullSize(req(i2, size="full", forExport=True, **kw)))
            wait_for(lambda: b._running is None and b._pending_preview is None and not b._protected
                     and b._pending_view is None, 20)
        time.sleep(0.2)
        evs = events(b)
        assert {e["type"] for e in evs} >= {"progress", "note", "done", "cancelled", "error"}
        for e in evs:
            _clean({k: v for k, v in e.items() if k != "imageUrl"})
            if e.get("imageUrl") is not None:
                assert re.fullmatch(r"/img/[0-9a-f]{32}\.png", e["imageUrl"]), e
        for e in events(b, "error"):
            assert re.fullmatch(r"\w{1,48}", e["exc"]) and not BAN.search(e["exc"])
        for r in ret:
            _clean({k: v for k, v in (r.items() if isinstance(r, dict) else enumerate(r))
                    if k not in ("originalUrl",)})
    finally:
        b._close()


# --------------------------------------------------------------------------- static scan of web/

WEB = REPO / "summicron" / "gui" / "web"


def _cli_flags():
    src = (REPO / "summicron" / "render" / "_render_args.py").read_text()
    flags = set(re.findall(r"""["'](--[a-z][a-z0-9-]+)["']""", src))
    assert len(flags) > 15
    return flags


def _web_files():
    return [p for p in WEB.rglob("*") if p.is_file() and p.suffix.lower() in (".js", ".html", ".css", ".txt", ".json")]


def test_web_files_have_no_banned_word_any_case():
    hits = []
    for p in _web_files():
        for n, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
            if BAN.search(line) or re.search(r"isummicron_|pip install|conda run|python -m", line, re.I):
                hits.append(f"{p.name}:{n}: {line.strip()[:100]}")
    assert not hits, hits


def test_web_files_have_no_cli_flag_any_case():
    flags = _cli_flags()
    hits = []
    for p in _web_files():
        text = p.read_text(errors="replace").lower()
        for f in flags:
            if re.search(r"(?<![\w-])" + re.escape(f) + r"(?![\w-])", text):
                hits.append((p.name, f))
    assert not hits, hits


def test_web_files_have_no_absolute_path_or_home_dir():
    hits = []
    for p in _web_files():
        text = p.read_text(errors="replace")
        for n, line in enumerate(text.splitlines(), 1):
            if ABS_PATH.search(line) or HOME in line or Path.home().name in line \
                    or REPO_PARENT in line or REPO_NAME + "/" in line:
                hits.append(f"{p.name}:{n}: {line.strip()[:100]}")
    assert not hits, hits


def test_strings_js_every_value_is_ui_clean():
    js = (WEB / "strings.js").read_text()
    vals = re.findall(r"""(?:"((?:[^"\\]|\\.)*)"|'((?:[^'\\]|\\.)*)'|`((?:[^`\\]|\\.)*)`)""", js)
    vals = [a or b or c for a, b, c in vals]
    assert len(vals) > 50
    bad = [v for v in vals if UI_BAN.search(v) or ABS_PATH.search(v) or TRACE.search(v)]
    assert not bad, bad
