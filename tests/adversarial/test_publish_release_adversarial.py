"""Tests for scripts/release/publish_release.sh and its helpers.

Never touches GitHub: the "public" remote is a scratch bare repo reached by a file URL,
and `gh` is a stub on PATH that records its argv and keeps release state on disk.
"""
from __future__ import annotations

import atexit
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
REL = ROOT / "scripts" / "release"
PUBLISH = REL / "publish_release.sh"
if not PUBLISH.is_file():
    pytest.skip("scripts/release/publish_release.sh not present (public tree)", allow_module_level=True)
sys.path.insert(0, str(REL))
import changelog_section as cs  # noqa: E402
import demo_photo as dp  # noqa: E402
import render_notes as rn  # noqa: E402

sys.path.insert(0, str(REL))
import privacy_gate as _pg  # noqa: E402

# a small SYNTHETIC single tensor with a neutral name (a psf_lens*.npz would, fail closed, be a two-lens stage)
NPZ_NAME = "synthetic_single.npz"
_NPZ_DIR = Path(tempfile.mkdtemp(prefix="pub_syn_"))
atexit.register(shutil.rmtree, _NPZ_DIR, ignore_errors=True)
NPZ_SRC = _NPZ_DIR / NPZ_NAME
np.savez(NPZ_SRC, kernels=np.full((2, 2, 3, 3), 0.1, np.float32), radial_edges=np.linspace(0, 1, 3),
         defocus_ratios=np.linspace(0, 1, 2))
V = "0.4.9"   # below 0.5.0: the single-tensor gate rules (>= 0.5.0 publishes with --lens-layout)
AUTHOR = "T <1+chuang44-tiff@users.noreply.github.com>"
NOREPLY = "1+chuang44-tiff@users.noreply.github.com"
SCHEME_FILE = "file" + ":" + "//"
SCHEME_HTTPS = "ht" + "tps" + ":" + "//"
PERSONAL = "me" + "@" + "example.com"  # built at runtime: the privacy gate scans shipped files for literal emails
PH = "{{" + "VERSION}}"
HOOK = "#!/bin/sh\nexit 1\n"
ASSET_NAMES = rn.assets(V)
GALLERY_JPEGS = ["Demo_input_before.jpg", "Demo_input_after.jpg",
                 "Demo_input_before_edge.jpg", "Demo_input_after_edge.jpg"]
HEIC_NAMES = ["Demo_input.HEIC", "Demo_portraitmode.HEIC"]
NOTES_SRC = """Lead sentence.

## Highlights

- one

## Gallery

![a](https://github.com/chuang44-tiff/iSummicron/releases/download/v{{VERSION}}/Demo_input_after.jpg)

## Install

pip install the wheel from v{{VERSION}}.

## Try it

run it

## Upgrading from 9.9.8

- nothing

## What changed

{{CHANGELOG_SECTION}}

## Known limitations

1. some

## Credits

- some

## Images and privacy

{{DISCLOSURE}}

## Checksums

{{SHA256SUMS}}
"""
CHANGELOG = """# Changelog

## [0.4.9] - 2026-01-03

### Added

- newest thing

## [9.9.8] - 2026-01-02

- middle thing

## [9.9.7] - 2026-01-01

- oldest thing

[9.9.8]: ./compare-a-b
[9.9.7]: ./tag-v9.9.7
"""

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="release tooling uses macOS md5/sed")


def _git(*a, cwd=None, env=None, check=True):
    e = {"PATH": "/usr/bin:/bin", "HOME": str(cwd or "/"), "GIT_CONFIG_GLOBAL": "/dev/null",
         "GIT_CONFIG_SYSTEM": "/dev/null"}
    e.update(env or {})
    return subprocess.run(["git", *a], cwd=cwd, env=e, capture_output=True, text=True, check=check)


def _ident(who=NOREPLY):
    return {"GIT_AUTHOR_NAME": "T", "GIT_AUTHOR_EMAIL": who, "GIT_COMMITTER_NAME": "T",
            "GIT_COMMITTER_EMAIL": who}


STUB_GH = r"""#!/bin/bash
echo "$*" >> "$GH_LOG"
S="$GH_STATE"; mkdir -p "$S/assets"
has() { local x; for x in "$@"; do [ "$x" = "$NEEDLE" ] && return 0; done; return 1; }
case "$1 $2" in
  "auth status") exit 0 ;;
  "release view")
    [ -f "$S/exists" ] || exit 1
    draft=false; [ -f "$S/draft" ] && draft=true
    out=""; for f in "$S"/assets/*; do [ -e "$f" ] || continue
      out="$out{\"name\":\"$(basename "$f")\",\"size\":$(cat "$f")},"; done
    echo "{\"tagName\":\"v0.4.9\",\"isDraft\":$draft,\"assets\":[${out%,}]}" ;;
  "release create")
    NEEDLE=--verify-tag; has "$@" || exit 99
    NEEDLE=--clobber; has "$@" && exit 99
    touch "$S/exists"; NEEDLE=--draft; has "$@" && touch "$S/draft"; exit 0 ;;
  "release upload")
    NEEDLE=--clobber; has "$@" && exit 99
    f="${@: -1}"; wc -c < "$f" | tr -d ' ' > "$S/assets/$(basename "$f")" ;;
  "release edit") NEEDLE=--draft=false; has "$@" && rm -f "$S/draft"; exit 0 ;;
  "pr create") touch "$S/pr" ;;
  "pr view") [ -f "$S/pr" ] || exit 1; echo '{"url":"x","state":"OPEN"}' ;;
  "pr checks") [ -f "$S/checks" ] || exit 1; cat "$S/checks"; NEEDLE=x; [ "$(cat "$S/checks")" = '[{"name":"test","bucket":"pass"}]' ] ;;
  *) exit 98 ;;
esac
"""


class World:
    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.fake = tmp / "fake.git"
        self.root = tmp / "relroot"
        self.clone = self.root / "public-clone"
        self.ws = self.root / "abcdef012345"
        self.gh_log = tmp / "gh.log"
        self.gh_state = tmp / "ghstate"
        self.bin = tmp / "bin"
        self._build()
        self.prime()

    def prime(self, checks='[{"name":"test","bucket":"pass"}]'):
        """State after a successful --open-pr: release branch on the public remote, a PR, CI checks."""
        _git("push", "-q", "--no-verify", str(self.fake), f"{self.tip}:refs/heads/release/{V}", cwd=self.clone)
        self.gh_state.mkdir(parents=True, exist_ok=True)
        (self.gh_state / "pr").touch()
        (self.gh_state / "checks").write_text(checks)

    def unprime(self):
        _git("push", "-q", "--no-verify", str(self.fake), f":refs/heads/release/{V}", cwd=self.clone)
        (self.gh_state / "pr").unlink()
        (self.gh_state / "checks").unlink()

    def _build(self):
        t = self.tmp
        _git("init", "-q", "--bare", "-b", "main", str(self.fake))
        seed = t / "seed"
        seed.mkdir()
        _git("init", "-q", "-b", "main", cwd=seed)
        (seed / "README.md").write_text("base\n")
        _git("add", "-A", cwd=seed)
        _git("commit", "-q", "-m", "base", cwd=seed, env=_ident())
        _git("push", "-q", str(self.fake), "main", cwd=seed)
        self.root.mkdir()
        _git("clone", "-q", str(self.fake), str(self.clone))
        _git("remote", "remove", "origin", cwd=self.clone)
        _git("config", "push.default", "nothing", cwd=self.clone)
        hp = self.clone / ".git" / "hooks" / "pre-push"
        hp.parent.mkdir(exist_ok=True)
        hp.write_text(HOOK)
        hp.chmod(0o755)
        _git("checkout", "-q", "-b", f"release/{V}", cwd=self.clone)
        (self.clone / "pyproject.toml").write_text(f'[project]\nname = "isummicron"\nversion = "{V}"\n')
        (self.clone / "summicron").mkdir()
        (self.clone / "summicron" / "__init__.py").write_text(f'__version__ = "{V}"\n')
        (self.clone / "CHANGELOG.md").write_text(CHANGELOG)
        _git("add", "-A", cwd=self.clone)
        _git("commit", "-q", "-m", f"release: {V} (2026-01-03)", cwd=self.clone, env=_ident())
        self.tip = self.rev(f"release/{V}")
        self.base = self.rev(f"release/{V}~1")
        tree = _git("rev-parse", f"{self.tip}^{{tree}}", cwd=self.clone).stdout.strip()
        # workspace
        (self.ws / "dist").mkdir(parents=True)
        (self.ws / "assets").mkdir()
        (self.ws / "gates-passed").write_text(tree + "\n")
        (self.ws / "tree.sha").write_text(tree + "\n")
        whl = self.ws / "dist" / ASSET_NAMES[0]
        sd = self.ws / "dist" / ASSET_NAMES[1]
        whl.write_bytes(b"wheel-bytes")
        sd.write_bytes(b"sdist-bytes!!")
        (self.ws / "wheel.md5").write_text(self.md5(whl) + "\n")
        (self.ws / "sdist.md5").write_text(self.md5(sd) + "\n")
        for n, b in zip(HEIC_NAMES, (b"heic-one", b"heic-two-xx")):
            (self.ws / "assets" / n).write_bytes(b)
        (self.ws / "assets" / "MANIFEST.txt").write_text(
            "".join(f"{self.md5(self.ws / 'assets' / n)}  {n}\n"
                    for n in HEIC_NAMES)
            + "post-checks (i)-(v): all passed\n")
        from PIL import Image
        for n in GALLERY_JPEGS:  # real, metadata-free JPEGs
            Image.new("RGB", (8, 6), (90, 90, 90)).save(self.ws / "assets" / n, "JPEG")
            subprocess.run(["exiftool", "-q", "-overwrite_original", "-all=", str(self.ws / "assets" / n)], check=True)
        (self.ws / "assets" / "GALLERY.txt").write_text(
            f"version: {V}\n" + "".join(f"{n} md5: {self.md5(self.ws / 'assets' / n)}\n" for n in GALLERY_JPEGS)
            + "gallery post-checks (i)-(v): all passed\n")
        (self.ws / "notes-src.md").write_text(NOTES_SRC)
        (self.ws / "notes-src.md5").write_text(self.md5(self.ws / "notes-src.md") + "\n")
        # minimal stage that passes the REAL privacy gate
        st = self.ws / "stage"
        (st / "summicron/render").mkdir(parents=True)
        (st / "summicron/_artifacts").mkdir(parents=True)
        shutil.copyfile(NPZ_SRC, st / "summicron/_artifacts" / NPZ_NAME)
        md5 = self.md5(NPZ_SRC)
        (st / "summicron/render/_bench.py").write_text(f'TENSOR_MD5 = "{md5}"\n')
        (st / "summicron/render/_artifacts.py").write_text('_ARTIFACT_NAME = "' + NPZ_NAME + '"\n')
        # stub gh + env
        self.bin.mkdir()
        gh = self.bin / "gh"
        gh.write_text(STUB_GH)
        gh.chmod(0o755)
        (self.bin / "exiftool").symlink_to(shutil.which("exiftool"))  # the privacy gate needs it
        self.gh_log.write_text("")
        self.env = {
            "PATH": f"{self.bin}:/usr/bin:/bin:/sbin", "HOME": str(t), "GH_CONFIG_DIR": str(t / "ghcfg"),
            "GH_LOG": str(self.gh_log), "GH_STATE": str(self.gh_state),
            "ISUMMICRON_PUBLISH_TEST": "1", "PUBLISH_PY": sys.executable,
            "PUBLIC_URL": SCHEME_FILE + str(self.fake), "GH_REPO": "test-owner/test-repo",
            "RELEASE_AUTHOR": AUTHOR, "RELEASE_ROOT": str(self.root), "CI_LOCAL_SKIP": "1",
        }

    @staticmethod
    def md5(p: Path) -> str:
        return subprocess.run(["/sbin/md5", "-q", str(p)], capture_output=True, text=True).stdout.strip()

    def rev(self, ref: str) -> str:
        return _git("rev-parse", ref, cwd=self.clone).stdout.strip()

    def run(self, *args, inp: str | None = "", env_drop=(), env_set=None, version=V, mode="--finish"):
        env = {k: v for k, v in self.env.items() if k not in env_drop}
        env.update(env_set or {})
        kw = {"stdin": subprocess.DEVNULL} if inp is None else {"input": inp}
        if not any(a in ("--open-pr", "--finish", "--bogus") for a in args) and mode:
            args = (mode, *args)  # the publisher refuses a run without a phase
        return subprocess.run(["bash", str(PUBLISH), version, *args], env=env, capture_output=True,
                              text=True, timeout=300, **kw)

    def refs(self) -> str:
        return _git("for-each-ref", cwd=self.fake).stdout

    def log(self) -> list[str]:
        return [ln for ln in self.gh_log.read_text().splitlines() if ln]

    def mutating(self) -> list[str]:
        return [ln for ln in self.log() if re.match(r"(release (create|upload|edit)|pr create)", ln)]


@pytest.fixture
def w(tmp_path):
    if shutil.which("exiftool") is None:
        pytest.skip("exiftool missing (the privacy gate fails closed without it)")
    return World(tmp_path)


def _clone_pristine(w: World):
    assert _git("remote", cwd=w.clone).stdout.strip() == ""
    assert (w.clone / ".git/hooks/pre-push").read_text() == HOOK


# ---------------------------------------------------------------- numbered tests 1-4
def test_t1_dry_run_is_offline_and_touches_nothing(w):
    before = w.refs()
    r = w.run("--dry-run")
    assert r.returncode == 0, r.stderr + r.stdout
    out = r.stdout
    assert "DRY RUN" in out
    assert re.search(r'git .*push --no-verify "?file:/{2}\S+ [0-9a-f]{40}:refs/heads/main', out)
    assert "gh release create v0.4.9" in out and "--verify-tag" in out
    for n in ASSET_NAMES:
        assert n in out
    assert w.log() == []
    assert w.refs() == before
    assert _git("tag", "-l", cwd=w.clone).stdout.strip() == ""
    assert _git("for-each-ref", "refs/publish", cwd=w.clone).stdout.strip() == ""
    _clone_pristine(w)


def test_t2_dry_run_needs_no_stdin_or_author(w):
    r = w.run("--dry-run", inp=None, env_drop=("RELEASE_AUTHOR",))
    assert r.returncode == 0, r.stderr + r.stdout


def test_t3_confirm_mismatch(w):
    before = w.refs()
    r = w.run(inp="9.9.8\n")
    assert r.returncode == 3, r.stderr + r.stdout
    assert w.refs() == before
    assert not w.mutating()  # read-only gh calls (auth, pr view/checks) precede the confirmation
    assert _git("tag", "-l", cwd=w.clone).stdout.strip() == ""


def test_t4_confirm_eof(w):
    before = w.refs()
    r = w.run(inp="")
    assert r.returncode == 3, r.stderr + r.stdout
    assert w.refs() == before
    assert not w.mutating()  # read-only gh calls (auth, pr view/checks) precede the confirmation
    assert _git("tag", "-l", cwd=w.clone).stdout.strip() == ""


# ---------------------------------------------------------------- tests 5-7
def _check_published(w: World):
    assert _git("rev-parse", "refs/heads/main", cwd=w.fake).stdout.strip() == w.tip
    assert _git("cat-file", "-t", f"refs/tags/v{V}", cwd=w.fake).stdout.strip() == "tag"
    assert _git("rev-parse", f"refs/tags/v{V}^{{commit}}", cwd=w.fake).stdout.strip() == w.tip
    tagger = [ln for ln in _git("cat-file", "-p", f"refs/tags/v{V}", cwd=w.fake).stdout.splitlines()
              if ln.startswith("tagger ")][0]
    assert f"<{NOREPLY}>" in tagger
    assert (w.gh_state / "exists").exists() and not (w.gh_state / "draft").exists()
    assert sorted(p.name for p in (w.gh_state / "assets").iterdir()) == sorted(ASSET_NAMES)
    _clone_pristine(w)


def test_t5_happy_path(w):
    r = w.run(inp=f"{V}\n")
    assert r.returncode == 0, r.stderr + r.stdout
    _check_published(w)
    mut = w.mutating()
    assert mut[0].startswith("release create") and "--draft" in mut[0] and "--verify-tag" in mut[0]
    n = len(ASSET_NAMES)
    assert [m.split()[1] for m in mut[1:1 + n]] == ["upload"] * n
    assert all("--clobber" not in m for m in mut)
    assert mut[1 + n].startswith("release edit") and "--draft=false" in mut[1 + n] and len(mut) == n + 2


def test_t26_fix_a2_locale_independent_sort(w):
    """The sort must not depend on the caller's locale (LANG=en_US.UTF-8, LC_ALL unset)."""
    r = w.run(inp=f"{V}\n", env_drop=("LC_ALL",), env_set={"LANG": "en_US.UTF-8"})
    assert r.returncode == 0, r.stderr + r.stdout
    _check_published(w)


def test_t27_fix_a3_two_line_marker_accepted(w):
    """The rel04 tooling writes tree id + a second line; only the first line is compared."""
    tree = (w.ws / "tree.sha").read_text().strip()
    (w.ws / "gates-passed").write_text(tree + "\nsecond line from the rel04 tooling\n")
    r = w.run("--dry-run")
    assert r.returncode == 0, r.stderr + r.stdout
    (w.ws / "gates-passed").write_text("deadbeef\n" + tree + "\n")  # tree only on line 2: refused
    r = w.run("--dry-run")
    assert r.returncode == 4 and "no all-gates marker" in r.stderr


def test_t6_idempotent_rerun(w):
    assert w.run(inp=f"{V}\n").returncode == 0
    refs, log = w.refs(), w.log()
    r = w.run(inp=f"{V}\n")
    assert r.returncode == 0, r.stderr + r.stdout
    assert r.stdout.count("SKIP") >= 3
    assert len(w.mutating()) == len(ASSET_NAMES) + 2
    assert w.refs() == refs
    assert [ln for ln in w.log()[len(log):] if not ln.startswith(("auth", "release view"))] == []


def test_t7_resume_after_partial(w):
    assert w.run(inp=f"{V}\n").returncode == 0
    # simulate a crash: back to a draft holding 2 of the assets
    (w.gh_state / "draft").touch()
    for n in ASSET_NAMES[2:]:
        (w.gh_state / "assets" / n).unlink()
    n0 = len(w.mutating())
    r = w.run(inp=f"{V}\n")
    assert r.returncode == 0, r.stderr + r.stdout
    new = w.mutating()[n0:]
    assert [m.split()[1] for m in new] == ["upload"] * (len(ASSET_NAMES) - 2) + ["edit"]
    _check_published(w)


# ---------------------------------------------------------------- tests 8-13
def test_t8_refuse_to_move_remote_tag(w):
    _git("tag", f"v{V}", w.base, cwd=w.fake)
    before = w.refs()
    r = w.run(inp=f"{V}\n")
    assert r.returncode == 5 and "refusing to move existing tag" in r.stderr, r.stderr
    assert w.refs() == before
    assert not any(ln.startswith("release create") for ln in w.log())


def test_t9_refuse_to_move_local_tag(w):
    _git("tag", f"v{V}", w.base, cwd=w.clone)
    before = w.refs()
    r = w.run(inp=f"{V}\n")
    assert r.returncode == 5 and "refusing to move existing tag" in r.stderr, r.stderr
    assert w.refs() == before


def _mk_tag(w, *args, env=None):
    _git("-c", "tag.gpgsign=false", "tag", *args, cwd=w.clone, env=env)


def test_t22_fix_b2_local_tag_must_be_annotated_noreply(w):
    before = w.refs()
    _mk_tag(w, f"v{V}", str(w.tip))  # lightweight
    for args in (("--dry-run",), ()):
        r = w.run(*args, inp=f"{V}\n")
        assert r.returncode == 5 and "not an annotated tag" in r.stderr and "tag -d" in r.stderr, r.stderr
    _git("tag", "-d", f"v{V}", cwd=w.clone)
    _mk_tag(w, "-a", f"v{V}", "-m", f"iSummicron {V}", str(w.tip), env=_ident(PERSONAL))  # personal tagger
    r = w.run("--dry-run")
    assert r.returncode == 5 and "noreply" in r.stderr, r.stderr
    _git("tag", "-d", f"v{V}", cwd=w.clone)
    _mk_tag(w, "-a", f"v{V}", "-m", "wrong message", str(w.tip),
            env={"GIT_COMMITTER_NAME": "x", "GIT_COMMITTER_EMAIL": NOREPLY})
    r = w.run("--dry-run")
    assert r.returncode == 5 and "message" in r.stderr, r.stderr
    assert w.refs() == before


def test_t23_fix_b1_extra_commit_below_tip_refused(w):
    # personal-identity commit under a correct release commit, remote has only base
    _git("checkout", "-q", "-b", "tmp", w.base, cwd=w.clone)
    (w.clone / "x.txt").write_text("x\n")
    _git("add", "-A", cwd=w.clone)
    _git("commit", "-q", "-m", "hand edit", cwd=w.clone, env=_ident(PERSONAL))
    _git("cherry-pick", w.tip, cwd=w.clone, env={"GIT_COMMITTER_NAME": "x", "GIT_COMMITTER_EMAIL": NOREPLY})
    _git("branch", "-f", f"release/{V}", "HEAD", cwd=w.clone)
    _git("checkout", "-q", f"release/{V}", cwd=w.clone)
    tip = w.rev(f"release/{V}")
    tree = _git("rev-parse", f"{tip}^{{tree}}", cwd=w.clone).stdout.strip()
    (w.ws / "gates-passed").write_text(tree + "\n")
    (w.ws / "tree.sha").write_text(tree + "\n")
    before = w.refs()
    r = w.run(inp=f"{V}\n")
    assert r.returncode == 4 and "not a noreply address; nothing was pushed" in r.stderr, r.stderr
    assert w.refs() == before and not w.mutating()


def test_t24_empty_changelog_section_refused(w):
    # section header present but body empty
    chg = "# Changelog\n\n## [0.4.9] - 2026-01-03\n\n## [0.0.1] - 2025-01-01\n\n- old\n"
    (w.clone / "CHANGELOG.md").write_text(chg)
    _git("add", "-A", cwd=w.clone)
    _git("commit", "-q", "--amend", "--no-edit", cwd=w.clone, env=_ident())
    tip = w.rev(f"release/{V}")
    tree = _git("rev-parse", f"{tip}^{{tree}}", cwd=w.clone).stdout.strip()
    (w.ws / "gates-passed").write_text(tree + "\n")
    (w.ws / "tree.sha").write_text(tree + "\n")
    r = w.run("--dry-run")
    assert r.returncode == 4 and "empty" in r.stderr, r.stderr


def test_t25_test_mode_rejects_canonical_gh_repo(w):
    r = w.run("--dry-run", env_set={"GH_REPO": "chuang44-tiff/iSummicron"})
    assert r.returncode == 4 and "GH_REPO" in r.stderr, r.stderr


def test_t10_missing_marker(w):
    (w.ws / "gates-passed").unlink()
    for args in ((), ("--dry-run",)):
        r = w.run(*args)
        assert r.returncode == 4 and "no all-gates marker" in r.stderr, r.stderr
    assert w.log() == []


def test_t11_marker_mismatch_and_ambiguous(w):
    (w.ws / "gates-passed").write_text("deadbeef\n")
    r = w.run("--dry-run")
    assert r.returncode == 4 and "no all-gates marker" in r.stderr
    tree = (w.ws / "tree.sha").read_text()
    (w.ws / "gates-passed").write_text(tree)
    other = w.root / "0123456789ab"
    other.mkdir()
    (other / "gates-passed").write_text(tree)
    r = w.run("--dry-run")
    assert r.returncode == 4 and "ambiguous" in r.stderr, r.stderr


def test_t12_artefact_tamper(w):
    (w.ws / "dist" / ASSET_NAMES[0]).write_bytes(b"tampered")
    assert w.run("--dry-run").returncode == 4
    (w.tmp / "second").mkdir()
    w2 = World(w.tmp / "second")
    (w2.ws / "assets" / "Demo_input.HEIC").write_bytes(b"different")
    assert w2.run("--dry-run").returncode == 4


def test_t13_diverged_main(w):
    other = w.tmp / "other"
    other.mkdir()
    _git("init", "-q", "-b", "main", cwd=other)
    (other / "x").write_text("x\n")
    _git("add", "-A", cwd=other)
    _git("commit", "-q", "-m", "unrelated", cwd=other, env=_ident())
    _git("push", "-q", "--no-verify", "--force", str(w.fake), "main", cwd=other)
    before = w.refs()
    r = w.run(inp=f"{V}\n")
    assert r.returncode == 6, r.stderr + r.stdout
    assert w.refs() == before
    assert not any(ln.startswith("release create") for ln in w.log())


# ---------------------------------------------------------------- test 14
def test_t14_guard_rails(w):
    r = w.run("--dry-run", env_set={"PUBLIC_URL": SCHEME_HTTPS + "x.invalid/x.git"})
    assert r.returncode == 4
    r = w.run("--dry-run", env_drop=("ISUMMICRON_PUBLISH_TEST",))
    assert r.returncode == 4
    for bad in ("0.3.0.dev0", "v0.3.0", "1.2"):
        assert w.run("--dry-run", version=bad).returncode == 2
    assert w.run("--bogus").returncode == 2


def test_t14d_static_scan_of_publisher():
    code = [ln for ln in PUBLISH.read_text().splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    banned = ["remote add", "--force", "push -f", "tag -f", "tag -d", "--delete", "--clobber",
              "release delete", "config --unset", "refs/tags/+", "\"+refs"]
    for ln in code:
        for b in banned:
            assert b not in ln, (b, ln)
        assert not ("rm " in ln and "hooks" in ln), ln
        assert not re.search(r"""['" ]\+refs/""", ln), ln
        if re.search(r"(\bgit\b|\bG)\s+(-C\s+\S+\s+)?push\b", ln):
            assert "--no-verify" in ln and "$PUBLIC_URL" in ln, ln


# ---------------------------------------------------------------- test 15
def _stale_ref_world(w):
    """refs/publish/public-main is stale (at the old base); public main moved on by a non-noreply commit
    that the release commit sits on top of. Only the stale-ref range scan would refuse this."""
    _git("update-ref", "refs/publish/public-main", w.base, cwd=w.clone)
    _git("checkout", "-q", "-b", "tmp", w.base, cwd=w.clone)
    (w.clone / "x.txt").write_text("x\n")
    _git("add", "-A", cwd=w.clone)
    _git("commit", "-q", "-m", "already public", cwd=w.clone, env=_ident(PERSONAL))
    c = w.rev("tmp")
    _git("push", "-q", "--no-verify", "--force", str(w.fake), f"{c}:refs/heads/main", cwd=w.clone)
    _git("cherry-pick", w.tip, cwd=w.clone, env={"GIT_COMMITTER_NAME": "x", "GIT_COMMITTER_EMAIL": NOREPLY})
    _git("branch", "-f", f"release/{V}", "HEAD", cwd=w.clone)
    _git("checkout", "-q", f"release/{V}", cwd=w.clone)
    tip = w.rev(f"release/{V}")
    tree = _git("rev-parse", f"{tip}^{{tree}}", cwd=w.clone).stdout.strip()
    (w.ws / "gates-passed").write_text(tree + "\n")
    (w.ws / "tree.sha").write_text(tree + "\n")
    _git("push", "-q", "--no-verify", "--force", str(w.fake), f"{tip}:refs/heads/release/{V}", cwd=w.clone)
    return tip


@pytest.mark.parametrize("mode", ["--open-pr", "--finish"])
def test_stale_public_main_ref_does_not_refuse_on_identity(w, mode):
    tip = _stale_ref_world(w)
    before = w.refs()
    r = w.run(mode, "--dry-run", inp=None, env_drop=("RELEASE_AUTHOR",))
    assert "is not a noreply address" not in r.stderr, r.stderr
    assert r.returncode == 0, r.stderr + r.stdout
    assert w.log() == [] and w.refs() == before
    assert tip in r.stdout


def test_stale_public_main_ref_finish_proceeds(w):
    _stale_ref_world(w)
    r = w.run("--finish", inp=f"{V}\n")
    assert "is not a noreply address" not in r.stderr, r.stderr
    assert r.returncode == 0, r.stderr + r.stdout


def test_non_noreply_release_commit_refused_offline(w):
    # the release commit itself carries a personal identity: refused in step PS1, before any remote contact
    _git("checkout", "-q", f"release/{V}", cwd=w.clone)
    _git("commit", "-q", "--amend", "--no-edit", "--reset-author", cwd=w.clone, env=_ident(PERSONAL))
    tip = w.rev(f"release/{V}")
    tree = _git("rev-parse", f"{tip}^{{tree}}", cwd=w.clone).stdout.strip()
    (w.ws / "gates-passed").write_text(tree + "\n")
    (w.ws / "tree.sha").write_text(tree + "\n")
    r = w.run("--finish", "--dry-run", inp=None, env_drop=("RELEASE_AUTHOR",))
    assert r.returncode == 4 and "is not a noreply address" in r.stderr, r.stderr + r.stdout
    assert w.log() == []


def _pushed_refs(w):
    return set(ln.split()[-1] for ln in w.refs().splitlines())


def test_t15_open_pr_pushes_only_the_release_branch(w):
    w.unprime()
    main0 = _git("rev-parse", "refs/heads/main", cwd=w.fake).stdout.strip()
    r = w.run("--open-pr", inp=f"{V}\n")
    assert r.returncode == 0, r.stderr + r.stdout
    assert "CI_LOCAL_SKIP=1" in r.stderr  # the loud warning
    assert _git("rev-parse", f"refs/heads/release/{V}", cwd=w.fake).stdout.strip() == w.tip
    assert _git("rev-parse", "refs/heads/main", cwd=w.fake).stdout.strip() == main0
    assert any("pr create" in ln and "--base main" in ln and f"--head release/{V}" in ln
               and f"--title release: {V}" in ln and "--body-file" in ln for ln in w.log())
    assert not any(ln.startswith("release") and "create" in ln for ln in w.log())
    assert _git("tag", "-l", cwd=w.fake).stdout.strip() == ""
    assert "PR:" in r.stdout and "--finish" in r.stdout
    # idempotent: branch and PR exist, nothing is duplicated
    r = w.run("--open-pr", inp=f"{V}\n")
    assert r.returncode == 0, r.stderr + r.stdout
    assert sum("pr create" in ln for ln in w.log()) == 1
    assert "already done" in r.stdout
    assert _git("rev-parse", "refs/heads/main", cwd=w.fake).stdout.strip() == main0


def test_open_pr_dry_run_is_offline_and_plans_no_main_push(w):
    w.unprime()
    before = w.refs()
    r = w.run("--open-pr", "--dry-run", inp=None, env_drop=("RELEASE_AUTHOR",))
    assert r.returncode == 0, r.stderr + r.stdout
    assert w.log() == [] and w.refs() == before
    assert f"refs/heads/release/{V}:refs/heads/release/{V}" in r.stdout
    assert not re.search(r"refs/heads/\S+:refs/heads/main", r.stdout)


def test_open_pr_confirm_mismatch_pushes_nothing(w):
    w.unprime()
    before = w.refs()
    r = w.run("--open-pr", inp="nope\n")
    assert r.returncode == 3, r.stderr + r.stdout
    assert w.refs() == before and not w.mutating()


def test_open_pr_runs_ci_local_and_refuses_when_it_fails(w):
    w.unprime()
    before = w.refs()
    # no CI_LOCAL_SKIP: the staged tree of the test world has no .github/workflows/ci.yml, so ci_local.sh fails
    r = w.run("--open-pr", inp=f"{V}\n", env_drop=("CI_LOCAL_SKIP",))
    assert r.returncode == 4, r.stderr + r.stdout
    assert "ci_local" in r.stderr
    assert w.refs() == before and not w.mutating()


def test_no_mode_is_refused_and_never_pushes_to_main(w):
    w.unprime()
    before = w.refs()
    for extra in ((), ("--dry-run",)):
        r = subprocess.run(["bash", str(PUBLISH), V, *extra], env=w.env, input=f"{V}\n",
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 2, r.stderr + r.stdout
        assert "--open-pr" in r.stderr and "--finish" in r.stderr
    assert w.refs() == before and w.log() == []
    r = subprocess.run(["bash", str(PUBLISH), V, "--pr"], env=w.env, input="", capture_output=True, text=True)
    assert r.returncode == 2  # the old --pr flag is gone
    r = subprocess.run(["bash", str(PUBLISH), V, "--open-pr", "--finish"], env=w.env, input="", capture_output=True, text=True)
    assert r.returncode == 2


@pytest.mark.parametrize("checks", ['[{"name":"test","bucket":"fail"}]', '[{"name":"test","bucket":"pending"}]',
                                    '[{"name":"a","bucket":"pass"},{"name":"test","bucket":"cancel"}]', "[]"])
def test_finish_refuses_without_green_checks(w, checks):
    (w.gh_state / "checks").write_text(checks)
    before = w.refs()
    r = w.run("--finish", inp=f"{V}\n")
    assert r.returncode == 4, r.stderr + r.stdout
    assert w.refs() == before and not w.mutating()
    assert _git("tag", "-l", cwd=w.fake).stdout.strip() == ""


def test_finish_refuses_when_checks_cannot_be_read(w):
    (w.gh_state / "checks").unlink()
    before = w.refs()
    r = w.run("--finish", inp=f"{V}\n")
    assert r.returncode == 4, r.stderr + r.stdout
    assert w.refs() == before and not w.mutating()


def test_finish_refuses_without_open_pr(w):
    (w.gh_state / "pr").unlink()
    r = w.run("--finish", inp=f"{V}\n")
    assert r.returncode == 4, r.stderr + r.stdout
    assert not w.mutating()


def test_finish_refuses_when_branch_not_at_release_commit(w):
    _git("push", "-q", "--no-verify", "--force", str(w.fake), f"{w.base}:refs/heads/release/{V}", cwd=w.clone)
    r = w.run("--finish", inp=f"{V}\n")
    assert r.returncode == 4, r.stderr + r.stdout
    assert _git("rev-parse", "refs/heads/main", cwd=w.fake).stdout.strip() == w.base


def test_finish_refuses_non_fast_forward(w):
    # public main moved on after the PR was opened (a commit that is not an ancestor of the release commit)
    _git("checkout", "-q", "-b", "side", w.base, cwd=w.clone)
    (w.clone / "side.txt").write_text("x\n")
    _git("add", "-A", cwd=w.clone)
    _git("commit", "-q", "-m", "side", cwd=w.clone, env=_ident())
    side = w.rev("side")
    _git("push", "-q", "--no-verify", "--force", str(w.fake), f"{side}:refs/heads/main", cwd=w.clone)
    _git("checkout", "-q", f"release/{V}", cwd=w.clone)
    before = w.refs()
    r = w.run("--finish", inp=f"{V}\n")
    assert r.returncode == 6, r.stderr + r.stdout
    assert w.refs() == before and not w.mutating()


def test_finish_confirm_mismatch_changes_nothing(w):
    before = w.refs()
    r = w.run("--finish", inp="9.9.8\n")
    assert r.returncode == 3, r.stderr + r.stdout
    assert w.refs() == before and not w.mutating()


def test_finish_fast_forwards_exact_sha_then_deletes_branch(w):
    r = w.run("--finish", inp=f"{V}\n")
    assert r.returncode == 0, r.stderr + r.stdout
    _check_published(w)
    assert f"refs/heads/release/{V}" not in _pushed_refs(w)
    assert any(ln.startswith("pr checks") for ln in w.log())


def test_finish_dry_run_is_offline(w):
    before = w.refs()
    r = w.run("--finish", "--dry-run", inp=None, env_drop=("RELEASE_AUTHOR",))
    assert r.returncode == 0, r.stderr + r.stdout
    assert w.log() == [] and w.refs() == before
    assert "gh pr checks" in r.stdout and re.search(r"[0-9a-f]{40}:refs/heads/main", r.stdout)


def test_open_pr_then_finish_end_to_end(w):
    w.unprime()
    assert w.run("--open-pr", inp=f"{V}\n").returncode == 0
    (w.gh_state / "checks").write_text('[{"name":"test","bucket":"pass"}]')
    r = w.run("--finish", inp=f"{V}\n")
    assert r.returncode == 0, r.stderr + r.stdout
    _check_published(w)


# ---------------------------------------------------------------- tests 16-17
def test_t16_changelog_extraction():
    assert cs.section(CHANGELOG, "0.4.9") == "### Added\n\n- newest thing"
    assert cs.section(CHANGELOG, "9.9.8") == "- middle thing"
    assert cs.section(CHANGELOG, "9.9.7") == "- oldest thing"  # link refs excluded
    with pytest.raises(ValueError):
        cs.section(CHANGELOG.replace("[0.4.9]", "[0x4x9]"), "0.4.9")
    with pytest.raises(ValueError):
        cs.section("## [1.0.0]\n\n## [0.9.0]\n- a\n", "1.0.0")
    with pytest.raises(ValueError):
        cs.section(CHANGELOG, "1.2.3")
    ov = ROOT / "release" / "public-overlay" / "CHANGELOG.md"
    if ov.is_file():
        body = cs.section(ov.read_text(), "0.3.0")
        assert body.startswith("### Breaking") and "## [0.2.0]" not in body
        assert not re.search(r"(?m)^\[[^\]]+\]:", body)


def test_t17_notes_and_sums(w):
    assert w.run("--dry-run").returncode == 0
    notes = (w.ws / "publish" / "notes.md").read_text()
    disc = (REL / "release-notes-disclosure.md").read_text()
    sums_txt = (w.ws / "publish" / "SHA256SUMS").read_text()
    expect = rn.render(NOTES_SRC, V, CHANGELOG, disc, sums_txt) + "\n"
    assert notes == expect
    assert cs.section(CHANGELOG, V) in notes and disc.strip("\n") in notes and sums_txt.strip("\n") in notes
    sums = sums_txt.splitlines()
    assert [ln.split()[-1] for ln in sums] == ASSET_NAMES[:-1]
    for ln in sums:  # digests verified against the files themselves
        d, n = ln.split()
        src = w.ws / ("dist" if n.startswith("isummicron") else "assets") / n
        assert subprocess.run(["shasum", "-a", "256", str(src)], capture_output=True,
                              text=True).stdout.split()[0] == d


# ---------------------------------------------------------------- tests 18-19
OVERLAY_README = ROOT / "release" / "public-overlay" / "README.md"
OVERLAY_USAGE = ROOT / "release" / "public-overlay" / "docs" / "usage.md"
needs_overlay = pytest.mark.skipif(not OVERLAY_README.is_file(), reason="no overlay")


@needs_overlay
def test_t18_readme_placeholders():
    rd, usage = OVERLAY_README.read_text(), OVERLAY_USAGE.read_text()
    base = "https://github.com/chuang44-tiff/iSummicron"
    assert f"{base}/releases/download/v{PH}/BokehLab-{PH}-arm64.dmg" in rd
    assert "](docs/usage.md#install)" in rd
    assert f"{base}/releases/download/v{PH}/isummicron-{PH}-py3-none-any.whl" in usage
    assert f"git+{base}@v{PH}" in usage
    assert f"{base}/releases/download/v{PH}/{dp.demo().input}" in usage
    assert f"{base}/releases/download/v{PH}/SHA256SUMS" in usage
    assert f"{base}/releases" in rd
    for text in (rd, usage):
        assert not re.search(r"releases/download/v\d", text) and not re.search(r"isummicron-\d", text)
        assert not re.search(r"@v\d", text)


@needs_overlay
@pytest.mark.skipif(shutil.which("sed") is None, reason="no sed")
def test_t19_readme_stamp_simulation(tmp_path):
    cp, cpu = tmp_path / "README.md", tmp_path / "usage.md"
    shutil.copyfile(OVERLAY_README, cp)
    shutil.copyfile(OVERLAY_USAGE, cpu)
    subprocess.run(["sed", "-i", "", f"s/{PH}/{V}/g", str(cp), str(cpu)], check=True)
    rd, usage = cp.read_text(), cpu.read_text()
    assert PH not in rd and PH not in usage
    assert f"/v{V}/BokehLab-{V}-arm64.dmg" in rd
    assert f"/v{V}/isummicron-{V}-py3-none-any.whl" in usage
    sys.path.insert(0, str(ROOT))
    from summicron.render._bench import CANONICAL_FLAGS

    try_it = usage.split("\n## Try it\n")[1].split("\n## ")[0]
    cmd = re.search(r"```bash\n(isummicron render[^\n]*)\n```", try_it).group(1)
    toks = cmd.split()
    assert toks[toks.index("--image") + 1] == f"iphoneImage/{dp.demo().input}"
    assert toks[toks.index("--focus-xy") + 1:][:2] == list(dp.demo().focus)
    i = toks.index(CANONICAL_FLAGS[0])
    assert tuple(toks[i:i + len(CANONICAL_FLAGS)]) == tuple(CANONICAL_FLAGS)


# ---------------------------------------------------------------- test 20
def _nopush_static(release_dir: Path) -> subprocess.CompletedProcess:
    txt = (REL / "build_release.sh").read_text()
    m = re.search(r"(?ms)^nopush_static\(\) \{.*?^\}\n", txt)
    assert m
    script = f'HERE="{release_dir}"\n{m.group(0)}\nnopush_static\n'
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True)


def test_t20_build_static_gate_with_publisher_present(tmp_path):
    copy = tmp_path / "rel"
    shutil.copytree(REL, copy, ignore=shutil.ignore_patterns("__pycache__"))
    assert (copy / "publish_release.sh").is_file()
    r = _nopush_static(copy)
    assert r.returncode == 0, r.stdout + r.stderr
    # another script that invokes the publisher must trip the gate
    (copy / "evil.sh").write_text('bash "$HERE/publish_release.sh" 1.0.0\n')
    r = _nopush_static(copy)
    assert r.returncode != 0
    (copy / "evil.sh").unlink()
    # and a push line in any other file still trips it
    (copy / "evil.sh").write_text("git push origin main\n")
    assert _nopush_static(copy).returncode != 0


# ---------------------------------------------------------------- test 21
def _mk_sdist(tmp: Path, stage: Path, *, drop=None, extra=None, mutate=None, version=V, info=None):
    top = f"isummicron-{version}"
    out = tmp / f"{top}.tar.gz"
    pkg = info if info is not None else f"Metadata-Version: 2.4\nName: isummicron\nVersion: {version}\n"
    with tarfile.open(out, "w:gz") as tf:
        def add(name: str, data: bytes):
            ti = tarfile.TarInfo(f"{top}/{name}")
            ti.size = len(data)
            import io
            tf.addfile(ti, io.BytesIO(data))
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                n = p.relative_to(stage).as_posix()
                if n == drop:
                    continue
                add(n, b"changed" if n == mutate else p.read_bytes())
        add("PKG-INFO", pkg.encode())
        if extra:
            add(extra, b"x")
    return out


def _sdist_check(tgz: Path, stage: Path, version=V) -> int:
    return subprocess.run([sys.executable, str(REL / "release_checks.py"), "sdist", "--sdist", str(tgz),
                           "--stage", str(stage), "--version", version, "--dev-repo", str(ROOT)],
                          capture_output=True, text=True).returncode


def test_t21_sdist_check(tmp_path):
    stage = tmp_path / "stage"
    (stage / "summicron").mkdir(parents=True)
    (stage / "pyproject.toml").write_text("x\n")
    (stage / "summicron" / "a.py").write_text("a = 1\n")
    (tmp_path / "ok").mkdir()
    assert _sdist_check(_mk_sdist(tmp_path / "ok", stage), stage) == 0
    for i, kw in enumerate([
        {"drop": "summicron/a.py"}, {"extra": "stray.txt"}, {"mutate": "pyproject.toml"},
        {"info": "Name: isummicron\nVersion: 0.0.1\n"},
        {"info": f"Name: isummicron\nVersion: {V}\nAuthor-email: a <a@b.c>\n"},
    ]):
        d = tmp_path / f"bad{i}"
        d.mkdir()
        assert _sdist_check(_mk_sdist(d, stage, **kw), stage) != 0, kw


# ---------------------------------------------------------------- gallery refusals (docs round)
def test_gallery_preview_marker_refused(w):
    g = w.ws / "assets" / "GALLERY.txt"
    g.write_text(g.read_text().replace(f"version: {V}\n", f"version: {V}\nPREVIEW: not for publish\n"))
    r = w.run("--dry-run")
    assert r.returncode == 4 and "PREVIEW" in r.stderr, r.stderr


def test_gallery_jpeg_with_metadata_refused(w):
    jp = w.ws / "assets" / GALLERY_JPEGS[0]
    subprocess.run(["exiftool", "-q", "-overwrite_original", "-Artist=someone", str(jp)], check=True)
    g = w.ws / "assets" / "GALLERY.txt"  # keep the md5 line honest so only the metadata check can refuse
    g.write_text(f"version: {V}\n" + "".join(
        f"{n} md5: {w.md5(w.ws / 'assets' / n)}\n" for n in GALLERY_JPEGS) + "gallery post-checks (i)-(v): all passed\n")
    r = w.run("--dry-run")
    assert r.returncode == 4 and "metadata" in r.stderr, r.stderr


def test_gallery_missing_or_tampered_refused(w):
    (w.ws / "assets" / GALLERY_JPEGS[1]).write_bytes(b"x")
    r = w.run("--dry-run")
    assert r.returncode == 4 and "GALLERY.txt" in r.stderr, r.stderr
    (w.ws / "assets" / GALLERY_JPEGS[1]).unlink()
    r = w.run("--dry-run")
    assert r.returncode == 4 and "missing" in r.stderr, r.stderr


def test_notes_source_tamper_refused(w):
    (w.ws / "notes-src.md").write_text(NOTES_SRC + "\nextra\n")
    r = w.run("--dry-run")
    assert r.returncode == 4 and "notes-src" in r.stderr, r.stderr


# ── release date: heading, commit message and publisher agree ────────────────
def test_date_publish_heading_commit_mismatch_refused(w):
    chg = (w.clone / "CHANGELOG.md").read_text().replace("## [0.4.9] - 2026-01-03", "## [0.4.9] - 2026-01-04")
    (w.clone / "CHANGELOG.md").write_text(chg)
    _git("add", "-A", cwd=w.clone)
    _git("commit", "-q", "--amend", "-m", f"release: {V} (2026-01-03)", cwd=w.clone, env=_ident())
    r = w.run("--dry-run")
    assert r.returncode != 0 and "heading date" in r.stderr, (r.returncode, r.stderr)


def test_date_publish_later_day_warns_and_continues(w):
    r = w.run("--dry-run")  # the fixture is dated 2026-01-03, long before today
    assert r.returncode == 0, r.stderr + r.stdout
    assert "WARNING" in r.stderr and "2026-01-03" in r.stderr and "RELEASE_DATE=" in r.stderr
    import datetime
    assert datetime.date.today().isoformat() in r.stderr


# ---------------------------------------------------------------- 0.6.0: tree photo, two-lens gate, figures
@pytest.fixture
def w060(tmp_path, monkeypatch):
    return _tree_world(tmp_path, monkeypatch, "0.6.0")


def _tree_world(tmp_path, monkeypatch, ver):
    """The same fake repo and workspace as ``w``, built for 0.6.0.

    0.5.0 and later need the real lens tensors in the stage (the privacy gate runs as its own process) and the
    staged figures; the figures are synthetic and staged by the real stage_figures.sh with a synthetic page.
    """
    if shutil.which("exiftool") is None:
        pytest.skip("exiftool missing (the privacy gate fails closed without it)")
    if not all((ROOT / rel).is_file() for rel in _pg.LENS_NPZ):
        pytest.skip("lens artifacts not present")
    from PIL import Image

    photo, here = dp.TREE, sys.modules[__name__]
    monkeypatch.setattr(here, "V", ver)
    monkeypatch.setattr(here, "ASSET_NAMES", rn.assets(ver))
    monkeypatch.setattr(here, "HEIC_NAMES", list(photo.heics))
    monkeypatch.setattr(here, "GALLERY_JPEGS", list(photo.gallery))
    monkeypatch.setattr(here, "NOTES_SRC", NOTES_SRC.replace("Demo_input_after.jpg", photo.gallery[1]))
    monkeypatch.setattr(here, "CHANGELOG", CHANGELOG.replace("[0.4.9]", f"[{ver}]"))
    w = World(tmp_path)

    st = w.ws / "stage"
    (st / "summicron/_artifacts" / NPZ_NAME).unlink()
    for rel in (*_pg.LENS_NPZ, _pg.BENCH_PY, _pg.ARTIFACTS_PY):
        shutil.copyfile(ROOT / rel, st / rel)

    figs = tmp_path / "figs"
    figs.mkdir()
    for i, n in enumerate(x for x in rn.extras(ver) if x not in rn.pages(ver)):
        fmt = {"jpg": "JPEG", "png": "PNG", "gif": "GIF"}[n.rsplit(".", 1)[1]]
        Image.new("RGB", (8, 6), (5 * i, 200 - 4 * i, 90)).save(figs / n, fmt)
    pages, lines = [], ""
    for i, (name, other) in enumerate(zip(rn.pages(ver), rn.pages(ver)[::-1])):
        page = tmp_path / f"page{i}.html"
        page.write_text(f'<!doctype html><title>t</title><a href="{other}">other</a>\n')
        lines += f"{hashlib.sha256(page.read_bytes()).hexdigest()}  {name}\n"
        pages.append(str(page))
    pin = tmp_path / "page.sha256"
    pin.write_text(lines)
    w.env["PAGE_SHA256_FILE"] = str(pin)
    r = subprocess.run(["bash", str(REL / "stage_figures.sh"), ver, str(figs), str(w.ws / "assets"),
                        "--page", pages[0], "--layers-page", pages[1]], env=w.env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
    return w


def test_060_dry_run_plans_the_tree_assets(w060):
    before = w060.refs()
    r = w060.run("--dry-run", version="0.6.0")
    assert r.returncode == 0, r.stderr + r.stdout
    assert "DRY RUN" in r.stdout and "gh release create v0.6.0" in r.stdout
    uploads = [ln.split()[-1].rsplit("/", 1)[-1] for ln in r.stdout.splitlines() if "gh release upload" in ln]
    assert "--finish" in r.stdout and sorted(uploads) == sorted(rn.assets("0.6.0"))
    assert "Demo_tree_input_after_edge.jpg" in uploads and "fig_tree_4up.jpg" in uploads
    assert "isummicron_pipeline.html" in uploads and "isummicron_layers.html" in uploads
    assert not [n for n in uploads if n.startswith(("Demo_input", "Demo_portrait")) or "kitchen" in n]
    assert w060.log() == [] and w060.refs() == before
    _clone_pristine(w060)


@pytest.mark.parametrize("name", ["isummicron_pipeline.html", "isummicron_layers.html"])
def test_060_dry_run_refuses_a_missing_or_changed_page(w060, name):
    f = w060.ws / "assets" / name
    f.write_text(f.read_text() + "edited\n")
    r = w060.run("--dry-run", version="0.6.0")
    assert r.returncode == 4 and name in r.stderr, r.stderr + r.stdout
    f.unlink()
    r = w060.run("--dry-run", version="0.6.0")
    assert r.returncode == 4 and name in r.stderr, r.stderr + r.stdout
    assert w060.log() == []


def test_060_dry_run_refuses_a_missing_gallery_file(w060):
    before = w060.refs()
    (w060.ws / "assets" / dp.TREE.gallery[3]).unlink()
    r = w060.run("--dry-run", version="0.6.0")
    assert r.returncode == 4, r.stderr + r.stdout
    assert "missing" in r.stderr and dp.TREE.gallery[3] in r.stderr, r.stderr
    assert w060.log() == [] and w060.refs() == before

# ------------------------------------------------------------- 0.6.1: the Mac app files
@pytest.fixture()
def w061(tmp_path, monkeypatch):
    return _tree_world(tmp_path, monkeypatch, "0.6.1")


def _put_app_files(assets: Path) -> list[str]:
    """Stand-in app files plus the APP.txt stage_app.sh writes (its own checks: tests/unit/test_stage_app.py)."""
    names = rn.app_files("0.6.1")
    lines = ""
    for n in names:
        (assets / n).write_bytes(f"stand-in {n}".encode())
        lines += f"{hashlib.sha256((assets / n).read_bytes()).hexdigest()}  {n}\n"
    (assets / "APP.txt").write_text(f"version: 0.6.1\n{lines}app post-checks: all passed\n")
    return names


def test_061_dry_run_uploads_and_sums_the_app_files(w061):
    names = _put_app_files(w061.ws / "assets")
    r = w061.run("--dry-run", version="0.6.1")
    assert r.returncode == 0, r.stderr + r.stdout
    uploads = [ln.split()[-1].rsplit("/", 1)[-1] for ln in r.stdout.splitlines() if "gh release upload" in ln]
    assert sorted(uploads) == sorted(rn.assets("0.6.1")) and set(names) < set(uploads)
    sums = (w061.ws / "publish" / "SHA256SUMS").read_text()
    for n in names:
        assert f"{hashlib.sha256((w061.ws / 'assets' / n).read_bytes()).hexdigest()}  {n}" in sums


@pytest.mark.parametrize("n", ["BokehLab-0.6.1-arm64.dmg", "BokehLab-0.6.1-sources.zip", "APP.txt"])
def test_061_dry_run_refuses_without_the_app_files(w061, n):
    before = w061.refs()
    r = w061.run("--dry-run", version="0.6.1")
    assert r.returncode == 4 and "stage_app.sh" in r.stderr, r.stderr + r.stdout
    _put_app_files(w061.ws / "assets")
    (w061.ws / "assets" / n).unlink()
    r = w061.run("--dry-run", version="0.6.1")
    assert r.returncode == 4 and n in r.stderr, r.stderr + r.stdout
    assert w061.log() == [] and w061.refs() == before
