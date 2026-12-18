"""Colour tokens of the page: every grey has R=G=B; exactly two non-grey accents, yellow for focus and blue for activity
(RULINGS I4, amended 2026-12-05)."""
import re
from pathlib import Path

import pytest

CSS = Path(__file__).resolve().parents[2] / "summicron" / "gui" / "web" / "app.css"


def test_tokens():
    if not CSS.is_file():
        pytest.skip("summicron/gui/web/app.css is not present yet")
    toks = dict(re.findall(r"(--[\w-]+)\s*:\s*(#[0-9a-fA-F]{6})\b", CSS.read_text()))
    assert toks, "no hex colour tokens found"
    accents = []
    for name, hx in toks.items():
        r, g, b = (int(hx[i:i + 2], 16) for i in (1, 3, 5))
        if not (r == g == b):
            accents.append(name)
    assert sorted((n, toks[n].lower()) for n in accents) == [("--active", "#0a84ff"), ("--scale", "#e2c044")], accents
    # translucent tokens are neutral (R=G=B) or the activity blue itself
    for name, r, g, b in re.findall(r"(--[\w-]+)\s*:\s*rgba\(\s*(\d+),\s*(\d+),\s*(\d+),", CSS.read_text()):
        assert r == g == b or (r, g, b) == ("10", "132", "255"), name


# ---- no colour literal outside the :root token block (yellow + blue accents only, no red) ----
WEB = CSS.parent
NAMED = set("""aliceblue antiquewhite aqua aquamarine azure beige bisque black blanchedalmond blue blueviolet brown
burlywood cadetblue chartreuse chocolate coral cornflowerblue cornsilk crimson cyan darkblue darkcyan darkgoldenrod
darkgray darkgreen darkgrey darkkhaki darkmagenta darkolivegreen darkorange darkorchid darkred darksalmon darkseagreen
darkslateblue darkslategray darkslategrey darkturquoise darkviolet deeppink deepskyblue dimgray dimgrey dodgerblue
firebrick floralwhite forestgreen fuchsia gainsboro ghostwhite gold goldenrod gray green greenyellow grey honeydew
hotpink indianred indigo ivory khaki lavender lavenderblush lawngreen lemonchiffon lightblue lightcoral lightcyan
lightgoldenrodyellow lightgray lightgreen lightgrey lightpink lightsalmon lightseagreen lightskyblue lightslategray
lightslategrey lightsteelblue lightyellow lime limegreen linen magenta maroon mediumaquamarine mediumblue mediumorchid
mediumpurple mediumseagreen mediumslateblue mediumspringgreen mediumturquoise mediumvioletred midnightblue mintcream
mistyrose moccasin navajowhite navy oldlace olive olivedrab orange orangered orchid palegoldenrod palegreen
paleturquoise palevioletred papayawhip peachpuff peru pink plum powderblue purple rebeccapurple red rosybrown royalblue
saddlebrown salmon sandybrown seagreen seashell sienna silver skyblue slateblue slategray slategrey snow springgreen
steelblue tan teal thistle tomato turquoise violet wheat white whitesmoke yellow yellowgreen""".split())
_LIT = re.compile(r"(?<![&\w-])#[0-9a-fA-F]{3,8}\b|\b(?:rgba?|hsla?|hwb|lab|lch|oklab|oklch|color)\(", re.I)
_NAME = re.compile(r"(?<![\w-])(" + "|".join(sorted(NAMED)) + r")(?![\w-])", re.I)
_COMMENT = re.compile(r"/\*.*?\*/|<!--.*?-->", re.S)
_ROOT = re.compile(r":root\s*\{[^}]*\}")


def colour_hits(name: str, text: str) -> list[str]:
    """Colour literals and named colours outside the :root block (comments ignored)."""
    text = _COMMENT.sub("", text)
    if name.endswith(".css"):
        text = _ROOT.sub("", text)
    return [m.group(0) for m in _LIT.finditer(text)] + [m.group(0) for m in _NAME.finditer(text)]


def _web_files():
    return sorted(p for p in WEB.rglob("*") if p.suffix in (".css", ".js", ".html"))


def test_no_colour_literal_outside_root_tokens():
    files = _web_files()
    if not CSS.is_file():
        pytest.skip("summicron/gui/web/app.css is not present yet")
    assert {p.suffix for p in files} == {".css", ".js", ".html"}
    bad = {str(p.relative_to(WEB)): h for p in files if (h := colour_hits(p.name, p.read_text()))}
    assert not bad, bad


@pytest.mark.parametrize("name,text", [
    ("app.css", ".a { color: #c00; }"), ("app.css", ".a { color: #cc0000ff; }"), ("app.css", ".a { color: red; }"),
    ("app.css", ".a { border: 1px solid rgb(200,0,0); }"), ("app.css", ".a { fill: hsl(0 80% 40%); }"),
    ("app.js", 'ctx.fillStyle = "red";'), ("app.js", "ctx.fillStyle = 'rgba(255,0,0,.5)';"),
    ("index.html", '<svg fill="#f00"></svg>'), ("app.js", 'x.style.color = "Tomato";'),
])
def test_colour_scan_negative_control(name, text):
    assert colour_hits(name, text)


@pytest.mark.parametrize("name,text", [
    ("app.css", ":root { --a: #123456; } .a { color: var(--a); white-space: nowrap; stroke: var(--black); }"),
    ("app.js", 'x = "var(--black)"; /* red */ // plain'), ("index.html", "<p>&#8212; <!-- red --></p>"),
])
def test_colour_scan_allows_tokens(name, text):
    assert not colour_hits(name, text.replace("// plain", ""))
