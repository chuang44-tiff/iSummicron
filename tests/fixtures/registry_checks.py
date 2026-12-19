"""s39b: pure registry-consistency checks (spec items 2 and 6).

Each ``check_*`` returns a list of problem strings (empty = pass), so the
contract test asserts "no problems" on the live registry and the adversarial
test feeds deliberately broken registries and asserts the specific message.
No literal key list and no count lives here.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

KEY_RE = re.compile(r"^[a-z][a-z0-9_]*$")
LEGACY_DIGIT_KEYS = frozenset({"35", "50"})
RESERVED_KEYS = frozenset({"custom", "default"})
MAX_BOX = 255


def check_tables(reg, kpins, fpins) -> list[str]:
    if set(reg) == set(kpins) == set(fpins):
        return []
    return [f"registry/pin tables disagree: LENS_ARTIFACTS={sorted(reg)} "
            f"KERNELS_SHA256={sorted(kpins)} KERNELS_FRONT_SHA256={sorted(fpins)}"]


def check_default(reg, default, art_name) -> list[str]:
    out = []
    if default not in reg:
        out.append(f"DEFAULT_LENS {default!r} not in LENS_ARTIFACTS")
    elif art_name != reg[default]:
        out.append(f"_ARTIFACT_NAME {art_name!r} != LENS_ARTIFACTS[DEFAULT_LENS]")
    return out


def check_key(key) -> list[str]:
    if key in RESERVED_KEYS:
        return [f"lens key {key!r} is reserved"]
    if not isinstance(key, str) or not KEY_RE.match(key):
        if isinstance(key, str) and key in LEGACY_DIGIT_KEYS:
            return []
        return [f"lens key {key!r} does not match ^[a-z][a-z0-9_]*$"]
    return []


def check_names(reg) -> list[str]:
    out = []
    names = list(reg.values())
    if len(set(names)) != len(names):
        out.append("duplicate npz name in LENS_ARTIFACTS")
    for key, name in reg.items():
        if not (name.startswith(f"psf_lens{key}_") and name.endswith(".npz")):
            out.append(f"name {name!r} does not match psf_lens{key}_*.npz")
        for other in reg:
            if other != key and name.startswith(f"psf_lens{other}_"):
                out.append(f"name {name!r} also matches the prefix of lens {other!r}")
    return out


def check_boxes(back_side: int, front_side: int) -> list[str]:
    out = []
    for what, n in (("back", back_side), ("front", front_side)):
        if n % 2 == 0 or n > MAX_BOX:
            out.append(f"{what} kernel box {n} must be odd and <= {MAX_BOX}")
    return out


def check_dir(reg, art_dir: Path) -> list[str]:
    have = {p.name for p in Path(art_dir).glob("*.npz")}
    want = set(reg.values())
    if have == want:
        return []
    return [f"artifact dir npz set != registry: stray={sorted(have - want)} "
            f"missing={sorted(want - have)}"]


def check_tracked(reg, art_dir: Path):
    """Problems, or ``None`` when ``art_dir`` is not in a git checkout."""
    art_dir = Path(art_dir)
    try:
        r = subprocess.run(["git", "ls-files", "--", "."], cwd=art_dir,
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    tracked = {Path(ln).name for ln in r.stdout.splitlines()}
    return [f"registry file {n!r} is not tracked by git (git add it)"
            for n in reg.values() if n not in tracked]


def check_file(key, path: Path, kpin, fpin, load_tensor, validate_v2,
               npz_facts, check_scale) -> list[str]:
    """Schema 2.0 + validate_v2 + stored shas == pins + boxes + scale facts."""
    import numpy as np

    out: list[str] = []
    data = Path(path).read_bytes()
    t = load_tensor(path)
    sg = t.get("signed")
    if sg is None:
        return [f"lens {key}: not a schema 2.0 tensor (no signed block)"]
    with np.load(path, allow_pickle=False) as z:
        try:
            validate_v2(z)
        except ValueError as e:
            out.append(f"lens {key}: validate_v2 failed: {e}")
        back, front = int(z["kernels"].shape[-1]), int(z["kernels_front"].shape[-1])
    for what, stored, pin in (("kernels_sha256", sg["kernels_sha256"], kpin),
                              ("kernels_front_sha256", sg["kernels_front_sha256"], fpin)):
        if stored != pin:
            out.append(f"lens {key}: stored {what} != pin")
    out += [f"lens {key}: {p}" for p in check_boxes(back, front)]
    try:
        check_scale(npz_facts(data), key)
    except ValueError as e:
        out.append(f"lens {key}: scale check failed: {e}")
    return out
