"""s35 Tier C (C2 + C3): G-C4 tiled half AND gpu half — the front bank the
fast engines transform IS the reference bank (locked-spec-s35-engines.md §4
G-C4). The gpu half mirrors the tiled capture through the engine's own
entries (``gpu_front_call`` arguments record the row and call kind;
``_gpu_kernel_spectra`` labels record the transformed kernels, the float32
GPU transforms of the ruling 2026-11-14); it is marked ``gpu`` and skips
with a printed reason where mlx is absent.

TEST spies only (§4 G-C4: "TEST spy on ``_kernel_spectra`` / arguments, which
also records the call kind"); nothing is patched in production. For every
recorded front call the sha256 of every kernel the tiled engine transforms
equals the sha256 of the kernel the reference front pass transforms for the
SAME row and label — the reference's are captured with a spy on
``convolve._kernel_rfft2_staged`` / ``sp_fft.rfft2`` exactly as
``tests/unit/test_s33_tiled_core._capture_reference_bank`` does (both
``_STAGED_FFT`` branches). Compared PER LABEL, never by unit count (the
bright-sparse and joint-support skips change the set, R-B3).

The call kinds (colour / coverage / inpaint colour / inpaint coverage) and
the row ``j`` are recorded from the ``tiled_front_call`` arguments; the
gather's own bank labels stay ``(d, ri, a | "delta", "diffuse" | "bright")``.
The back gather and the two V2b gathers' BACK labels are checked the same
way (G-C4 "and for the V2b gathers (back labels)").

Asserted: all 12 radial bins appear; every non-delta wedge label is in 0..7
with an 8-wedge unit present on the dense block; row 0 is the delta unit
(``_make_delta``); rows 1..F are ``kernels_front[:, j-1]`` in file order
(independent sha256 of the source array — the Tier A live-test pattern).
"""
from __future__ import annotations

import contextlib
import hashlib
import io

import numpy as np
import pytest

from summicron.render import convolve
from summicron.render import _engine_tiled as eng_mod
from tests.fixtures import front_engine_scenes as fes
from tests.fixtures import front_expect as fx

KINDS = ("colour", "coverage", "inpaint_colour", "inpaint_coverage")


@pytest.fixture(autouse=True)
def _live_modules():
    """W3 (RULINGS 2026-11-19): rebind the live modules every test."""
    import importlib
    g = globals()
    g["convolve"] = importlib.import_module("summicron.render.convolve")
    g["eng_mod"] = importlib.import_module("summicron.render._engine_tiled")
    g["gpu_mod"] = importlib.import_module("summicron.render._engine_gpu")
    yield


def _sha(a):
    return hashlib.sha256(
        np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()


def _render(engine, scene, **kw):
    """Bright pass ON (thresh 0.5, L1 stamp gain 2.0): both STAMPS of every
    unit must be transformed and compared, not only the diffuse kernel
    (G-C4: "diffuse and bright" for every (row, ri, a))."""
    tensor, u8, depth, mask = scene
    img = u8.astype(np.float32) / 255.0
    lines = []
    kw.setdefault("bright_thresh", 0.5)
    kw.setdefault("bright_stamp_gain", 2.0)
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = convolve.render(
            img, tensor, depth_m=depth.astype(np.float32),
            front_focus=True, front_mask=mask, engine=engine,
            on_progress=lines.append, **kw)
    return lin, lines


# ---------------------------------------------------------------------------
# tiled capture: (j, kind) per front call + transformed-kernel hashes
# ---------------------------------------------------------------------------

def _capture_tiled(scene):
    tensor = scene[0]
    fbox = int(tensor["front"]["box"])
    back_log, front_records, basis_records = [], [], []
    open_recs = [None]           # list the CURRENT front call collects into
    open_basis = [None]

    real_spec = eng_mod._kernel_spectra

    def spec_spy(arrays, n, labels=None, workers=1):
        if labels is not None:
            tgt = open_recs[0] if open_recs[0] is not None else back_log
            for a, lab in zip(arrays, labels):
                tgt.append((tuple(lab), _sha(a), int(n)))
        return real_spec(arrays, n, labels, workers)

    real_tfc = eng_mod.tiled_front_call

    def tfc_spy(**kw):
        recs, brecs = [], []
        open_recs[0], open_basis[0] = recs, brecs
        try:
            out = real_tfc(**kw)
        finally:
            open_recs[0] = open_basis[0] = None
        front_records.append((kw["j"], kw["kind"], recs))
        for (ri, rsha, scaled) in brecs:
            basis_records.append((len(front_records) - 1, ri, rsha, scaled))
        return out

    # slab_bank calls _build_basis_kernel through ITS OWN bound convolve
    # module (``_tile_schedule._cv``); a test earlier in the suite may pop and
    # re-import ``summicron.render.convolve``, so spy there, not on the
    # freshly rebound ``convolve``.
    import importlib
    cv_ts = importlib.import_module("summicron.render._tile_schedule")._cv
    real_bbk = cv_ts._build_basis_kernel

    def bbk_spy(ri, d, use_idx, defocus_ratios, kernels, kH, kW, pix_scale,
                scaled_ksize):
        kb = real_bbk(ri, d, use_idx, defocus_ratios, kernels, kH, kW,
                      pix_scale, scaled_ksize)
        if open_basis[0] is not None and int(kH) == fbox:
            open_basis[0].append(
                (int(ri), _sha(np.asarray(kernels)[int(ri), int(d)]),
                 int(scaled_ksize)))
        return kb

    eng_mod._kernel_spectra = spec_spy
    eng_mod.tiled_front_call = tfc_spy
    cv_ts._build_basis_kernel = bbk_spy
    try:
        lin, lines = _render("tiled", scene)
    finally:
        eng_mod._kernel_spectra = real_spec
        eng_mod.tiled_front_call = real_tfc
        cv_ts._build_basis_kernel = real_bbk
    return {"lin": lin, "lines": lines, "front": front_records,
            "back": back_log, "basis": basis_records, "tensor": tensor}


# ---------------------------------------------------------------------------
# reference capture: scatter calls in executor order, per-label hashes
# ---------------------------------------------------------------------------

def _capture_reference(scene):
    tensor = scene[0]
    n = scene[2].shape[0]
    _wedge = fx.radial_and_wedge(n, n)[1]
    scatter_log = []
    state = {"entry": None, "apply": None}

    real_scatter = convolve._scatter_one_slab_fixed_d_basis

    def scatter_spy(d_idx, *args, **kw):
        ent = {"d_idx": int(d_idx), "kH": int(kw["kH"]), "applies": []}
        scatter_log.append(ent)
        prev = state["entry"]
        state["entry"] = ent
        try:
            return real_scatter(d_idx, *args, **kw)
        finally:
            state["entry"] = prev

    real_apply = convolve._apply_kernel

    def apply_spy(kernel_base, w, *args, **kw):
        rec = {"kernel_base": kernel_base, "w": w, "hashes": []}
        ent = state["entry"]
        if ent is not None:
            # _scatter_one_slab_fixed_d_basis walks ri ascending and the
            # frame-wide `w.max() < 0.01` skip never fires for a full-field
            # frame (canary asserted below), so the apply index IS the ri.
            rec["ri"] = len(ent["applies"])
            ent["applies"].append(rec)
        prev = state["apply"]
        state["apply"] = rec
        try:
            return real_apply(kernel_base, w, *args, **kw)
        finally:
            state["apply"] = prev

    def _hash(x):
        rec = state["apply"]
        if (rec is not None and np.ndim(x) == 2
                and x.shape == rec["kernel_base"].shape):
            rec["hashes"].append(_sha(x))

    staged_real = None
    if convolve._STAGED_FFT:
        staged_real = convolve._kernel_rfft2_staged

        def k_spy(k, fshape):
            _hash(k)
            return staged_real(k, fshape)

        convolve._kernel_rfft2_staged = k_spy
    else:
        rfft_real = convolve.sp_fft.rfft2

        def k_spy(x, *a, **kw):
            _hash(x)
            return rfft_real(x, *a, **kw)

        convolve.sp_fft.rfft2 = k_spy
    convolve._scatter_one_slab_fixed_d_basis = scatter_spy
    convolve._apply_kernel = apply_spy
    try:
        lin, lines = _render("reference", scene)
    finally:
        convolve._scatter_one_slab_fixed_d_basis = real_scatter
        convolve._apply_kernel = real_apply
        if convolve._STAGED_FFT:
            convolve._kernel_rfft2_staged = staged_real
        else:
            convolve.sp_fft.rfft2 = rfft_real

    lab_map, back_map = {}, {}
    front_ents = [e for e in scatter_log if e["kH"] == int(tensor["front"]["box"])]
    for pos, ent in enumerate(front_ents):
        assert len(ent["applies"]) == fes.R, (
            "the frame-wide bin skip fired (a bin never reached 0.01): the "
            "ri-index canary of the spy is invalid"
        )
        kind = KINDS[pos % len(KINDS)]
        for ap in ent["applies"]:
            kb, w = ap["kernel_base"], ap["w"]
            hs = ap["hashes"]
            if float(kb.max()) > 0.5 * float(kb.sum()):
                assert len(hs) == 3 and len(set(hs)) == 1, hs
                lab_map[(ent["d_idx"], kind, ap["ri"], "delta", "diffuse")] = \
                    hs[0]
            else:
                act = [a for a in range(fx.N_ANG)
                       if float((w * (_wedge == a)).max()) >= 0.01]
                assert len(hs) == 2 * len(act), (hs, act)
                for idx, a in enumerate(act):
                    lab_map[(ent["d_idx"], kind, ap["ri"], a, "diffuse")] = \
                        hs[2 * idx]
                    lab_map[(ent["d_idx"], kind, ap["ri"], a, "bright")] = \
                        hs[2 * idx + 1]
    for ent in scatter_log:
        if ent["kH"] == int(tensor["front"]["box"]):
            continue
        for ap in ent["applies"]:
            kb, w, hs = ap["kernel_base"], ap["w"], ap["hashes"]
            if float(kb.max()) > 0.5 * float(kb.sum()):
                back_map[(ent["d_idx"], ap["ri"], "delta", "diffuse")] = hs[0]
            else:
                act = [a for a in range(fx.N_ANG)
                       if float((w * (_wedge == a)).max()) >= 0.01]
                for idx, a in enumerate(act):
                    back_map[(ent["d_idx"], ap["ri"], a, "diffuse")] = \
                        hs[2 * idx]
                    back_map[(ent["d_idx"], ap["ri"], a, "bright")] = \
                        hs[2 * idx + 1]
    return {"lin": lin, "lines": lines, "labels": lab_map, "back": back_map}


# ---------------------------------------------------------------------------
# module-level capture cache (one sweep render pair serves every test here)
# ---------------------------------------------------------------------------

_CACHE = {}


def _sweep_captures():
    if "sweep" not in _CACHE:
        scene = fes.row_sweep()
        _CACHE["sweep"] = (_capture_tiled(scene), _capture_reference(scene))
    return _CACHE["sweep"]


def _dense_capture():
    if "dense" not in _CACHE:
        _CACHE["dense"] = _capture_tiled(fes.dense_block(dp=0.6, light=21))
    return _CACHE["dense"]


# ---------------------------------------------------------------------------
# the real-v2-tensor bank leg (C5 scale method; skip with a printed reason
# where the workflow-provided tensors are absent)
# ---------------------------------------------------------------------------

def _bin_centre_pts(n):
    """One point at the centre radius of each radial bin (bins 8..11 near a
    corner, on the diagonals) — all 12 bins reach 0.01 frame-wide, so the
    reference spy's ri canary holds on the real scene too."""
    cy = cx = (n - 1) / 2.0
    rmax = float(np.hypot(cy, cx))
    pts = []
    for i in range(fes.R):
        rf = (i + 0.5) / fes.R
        ang = (np.deg2rad(i * 45.0 + 22.5) if i < 8
               else np.deg2rad(45.0 + (i - 8) * 90.0))
        y = int(round(cy + rf * rmax * np.sin(ang)))
        x = int(round(cx + rf * rmax * np.cos(ang)))
        pts.append((min(max(y, 1), n - 2), min(max(x, 1), n - 2)))
    return pts


def _real_bank_scene(lens, *, scale):
    """Small-frame scene on the REAL v2 tensor: ``scale="2048"`` renders at
    pix_scale 0.35854 (scaled front K 91 / 87), ``scale="native"`` at
    pix_scale 1.0 (the shipped front box 251 / 243 as K, N = 512)."""
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    v2_dir = root / "runs" / "s35_front" / "tensors" / "v2"
    man = (root / "doc/plan/phase2/section35_front-focus-053"
           / "tensors-v2-manifest.json")
    if not (v2_dir.exists() and man.exists()):
        pytest.skip("real v2 tensors not present (workflow-provided)")
    entry = json.loads(man.read_text())["lenses"][lens]
    p = v2_dir / entry["file"]
    if not p.exists():
        pytest.skip(f"real v2 tensor {p.name} not present")
    t = dict(convolve.load_tensor(p))
    n = 160
    ps = (2048.0 / 5712.0) if scale == "2048" else 1.0
    t["corpus_ref_long_edge"] = np.int64(int(round(n / ps)))
    focus = float(t["focus_distance_m"])
    dps = np.asarray(t["front"]["signed_diopters"], dtype=np.float64)
    u8 = fes.scene_image(n, seed=7)
    depth = np.full((n, n), focus, dtype=np.float32)
    z_mid = np.float32(1.0 / (1.0 / focus + float(dps[len(dps) // 2])))
    depth[60:100, 60:100] = z_mid                 # dense central plane
    u8[60:100, 60:100] = 170
    one_dp = float(dps[2])                        # ONE node: 2-3 active rows
    z_node = np.float32(1.0 / (1.0 / focus + one_dp))
    for (y, x) in _bin_centre_pts(n):
        depth[y - 1:y + 2, x - 1:x + 2] = z_node
        u8[y - 1:y + 2, x - 1:x + 2] = 200
    mask = depth < np.float32(focus - 1e-9)
    return t, u8, depth, mask


_REAL_K = {"35": (91, 251), "50": (87, 243)}


_BANK_K_LEGS = (
    # (tag, flat-field kwargs): K = box at pix_scale 1.0; the corpus_ref
    # (C5) override lands the scaled K 91 / 87 through the shrink branch.
    ("k251", dict(box_f=251)),
    ("k243", dict(box_f=243)),
    # corpus_ref = round(n * box / K) lands ps = n/cr = K/box exactly-ish:
    ("k91", dict(box_f=251, corpus_ref=int(round(64 * 251.0 / 91.0)))),
    ("k87", dict(box_f=243, corpus_ref=int(round(64 * 243.0 / 87.0)))),
)


@pytest.mark.slow
@pytest.mark.parametrize("tag,kw", _BANK_K_LEGS)
def test_bank_hashes_at_ruled_front_k(tag, kw):
    """The ruled G-C4 front-K geometry (91/87/251/243) hash-compares
    UNCONDITIONALLY on the hand-built tensor — the real-v2 leg above may
    only skip when the gitignored tensors are absent, so it can never be
    the ONLY exercise of this geometry. The flat field reaches every radial
    bin frame-wide (the reference spy's ri canary) and banks every unit."""
    scene = fes.flat_fg(0.3, n=64, **kw)
    tensor = scene[0]
    box = int(tensor["front"]["box"])
    ps = 64.0 / float(tensor["corpus_ref_long_edge"])
    k_f = max(3, int(round(box * ps)) | 1) if ps < 0.95 else box
    assert k_f == int(tag[1:]), (tag, box, ps, k_f)
    tiled = _capture_tiled(scene)
    ref = _capture_reference(scene)
    assert _compare_front_hashes(tiled, ref) > 20
    assert _compare_back_hashes(tiled, ref) > 10


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
@pytest.mark.parametrize("scale", ["2048", "native"])
def test_real_v2_tensor_bank_hashes_match_reference(lens, scale):
    """G-C4 on the REAL v2 tensor at both ruled scales: the bank the tiled
    engine transforms (scaled front K 91/87 at the 2048-geometry scale, the
    shipped 251/243 at pix_scale 1.0, N 512) must hash equal to the
    reference's, per label — front labels and back/V2b labels."""
    scene = _real_bank_scene(lens, scale=scale)
    box = int(scene[0]["front"]["box"])
    k_f = (max(3, int(round(box * (2048.0 / 5712.0))) | 1)
           if scale == "2048" else box)
    assert k_f in _REAL_K[lens], (lens, scale, box, k_f)
    tiled = _capture_tiled(scene)
    ref = _capture_reference(scene)
    assert _compare_front_hashes(tiled, ref) > 20
    assert _compare_back_hashes(tiled, ref) > 10


# ---------------------------------------------------------------------------
# the gates
# ---------------------------------------------------------------------------

def _compare_front_hashes(tiled, ref):
    """Every kernel the tiled engine transforms on a front call must equal
    the reference's for the same (row j, kind, ri, wedge, stamp) label;
    returns the number of compared engine labels."""
    eng_seen = 0
    for (j, kind, recs) in tiled["front"]:
        for (lab, sha, _n) in recs:
            _d, ri, a, stamp = lab        # d is always 0 (one-row stack)
            assert _d == 0, lab
            key = (j, kind, ri, a, stamp)
            assert key in ref["labels"], (
                f"engine transformed label {key} the reference never did"
            )
            assert sha == ref["labels"][key], f"bank hash mismatch at {key}"
            eng_seen += 1
    return eng_seen


def _compare_back_hashes(tiled, ref):
    """Same for the back/V2b (d, ri, a, stamp) labels; returns the count."""
    n = 0
    for (lab, sha, _nn) in tiled["back"]:
        assert lab in ref["back"], f"back label {lab} absent from reference"
        assert sha == ref["back"][lab], f"back bank hash mismatch at {lab}"
        n += 1
    return n


@pytest.mark.slow
def test_front_bank_matches_reference_per_label():
    """G-C4: for every recorded front call and every kernel the tiled engine
    transforms, the hash equals the reference's for the same
    (row j, kind, ri, wedge, stamp) label."""
    tiled, ref = _sweep_captures()
    assert tiled["front"], "the tiled engine made no front call"
    assert _compare_front_hashes(tiled, ref) > 20


@pytest.mark.slow
def test_back_and_v2b_labels_match_reference():
    """G-C4 for the back gather and the two V2b gathers (back labels): every
    (d, ri, a, stamp) the tiled engine transforms equals the reference's."""
    tiled, ref = _sweep_captures()
    assert tiled["back"], "no back/V2b spectra recorded"
    assert _compare_back_hashes(tiled, ref) > 10


@pytest.mark.slow
def test_all_12_radial_bins_present():
    tiled, _ref = _sweep_captures()
    ris = {lab[1] for (_j, _k, recs) in tiled["front"] for (lab, _, _) in recs}
    assert ris == set(range(fes.R)), ris


@pytest.mark.slow
def test_wedges_within_eight_dense_block_reaches_eight():
    tiled, _ref = _sweep_captures()
    per = {}
    for (j, _k, recs) in tiled["front"]:
        for (lab, _, _) in recs:
            if lab[2] != "delta":
                per.setdefault((j, lab[1]), set()).add(lab[2])
    assert per, "no non-delta unit was ever banked"
    assert all(v <= set(range(fx.N_ANG)) for v in per.values()), per
    dense = _dense_capture()
    dper = {}
    for (j, _k, recs) in dense["front"]:
        for (lab, _, _) in recs:
            if lab[2] != "delta":
                dper.setdefault((j, lab[1]), set()).add(lab[2])
    assert max(len(v) for v in dper.values()) == fx.N_ANG, dper


@pytest.mark.slow
def test_row0_is_the_delta_unit():
    """Row 0 of the shared plan is ``_make_delta(Hf)`` (D-B10): every unit of
    its calls is the is_delta unit at the scaled front K."""
    tiled, _ref = _sweep_captures()
    j0 = [r for r in tiled["front"] if r[0] == 0]
    assert j0, "row 0 never ran (the focus light is missing?)"
    want = _sha(convolve._make_delta(fes.BOX_F))
    for (_j, _kind, recs) in j0:
        for (lab, sha, _n) in recs:
            assert lab[2] == "delta", lab
            assert sha == want, f"row-0 kernel is not the delta at K: {lab}"


@pytest.mark.slow
def test_rows_are_front_kernels_file_order(tmp_path):
    """Rows 1..F are ``kernels_front[:, j-1]`` in file order (never a
    mirrored, flipped or reused back kernel): the source row the tiled engine
    fed to the shared builder per (row, ri) is byte-equal to the tensor array
    (independent hash of the source, Tier A live-test pattern). The expected
    rows are re-``np.load``ed from an on-disk v2-style npz, never read from
    the live in-memory array."""
    tiled, _ref = _sweep_captures()
    kf_src = np.asarray(tiled["tensor"]["front"]["kernels"], dtype=np.float32)
    np.savez(tmp_path / "front_kernels.npz", kernels_front=kf_src)
    kf = np.load(tmp_path / "front_kernels.npz")["kernels_front"]
    F = kf.shape[1]
    rows_seen = set()
    for (tfc_idx, ri, rsha, scaled) in tiled["basis"]:
        j = tiled["front"][tfc_idx][0]
        if j == 0:
            assert rsha == _sha(convolve._make_delta(fes.BOX_F))
            continue
        rows_seen.add(j)
        assert rsha == _sha(kf[:, j - 1][ri]), (
            f"row {j} bin {ri}: engine kernel is not "
            f"kernels_front[:, {j - 1}]"
        )
        assert scaled == fes.BOX_F
    assert rows_seen >= set(range(1, F + 1)), (
        f"front rows missing from the sweep: "
        f"{set(range(1, F + 1)) - rows_seen}"
    )


# ---------------------------------------------------------------------------
# gpu half (C3, locked-spec-s35-engines.md §3 C3 "the gpu halves of
# test_s35_front_bank.py"): the same G-C4 gates for the gpu engine, through
# its OWN entries — a TEST spy on ``_gpu_kernel_spectra`` (labels are the
# gather's own bank labels) and on ``gpu_front_call`` (records (j, kind),
# the C3 mirror of the ``tiled_front_call`` spy above). ``_kernel_spectra``
# / the gather are not patched in production (G-C13). Marked ``gpu``: every
# leg skips with a printed reason where mlx is absent; on a gpu machine it
# must run.
# ---------------------------------------------------------------------------

def _need_gpu():
    from summicron.render import _engine_gpu
    reason = _engine_gpu.availability()
    if reason is not None:
        pytest.skip(f"gpu engine unavailable on this machine: {reason}")


def _capture_gpu(scene):
    """The gpu capture, structurally identical to ``_capture_tiled``: the
    same dict shape, so the two compare helpers work for both engines."""
    _need_gpu()
    tensor = scene[0]
    fbox = int(tensor["front"]["box"])
    back_log, front_records, basis_records = [], [], []
    open_recs = [None]           # list the CURRENT front call collects into
    open_basis = [None]

    real_spec = gpu_mod._gpu_kernel_spectra

    def spec_spy(arrays, n, labels=None):
        if labels is not None:
            tgt = open_recs[0] if open_recs[0] is not None else back_log
            for a, lab in zip(arrays, labels):
                tgt.append((tuple(lab), _sha(a), int(n)))
        return real_spec(arrays, n, labels)

    real_gfc = gpu_mod.gpu_front_call

    def gfc_spy(**kw):
        recs, brecs = [], []
        open_recs[0], open_basis[0] = recs, brecs
        try:
            out = real_gfc(**kw)
        finally:
            open_recs[0] = open_basis[0] = None
        front_records.append((kw["j"], kw["kind"], recs))
        for (ri, rsha, scaled) in brecs:
            basis_records.append((len(front_records) - 1, ri, rsha, scaled))
        return out

    # slab_bank calls _build_basis_kernel through ITS OWN bound convolve
    # module (``_tile_schedule._cv``), exactly as for the tiled capture:
    # the shared bank builder is the single source of the kernels (fact 4).
    import importlib
    cv_ts = importlib.import_module("summicron.render._tile_schedule")._cv
    real_bbk = cv_ts._build_basis_kernel

    def bbk_spy(ri, d, use_idx, defocus_ratios, kernels, kH, kW, pix_scale,
                scaled_ksize):
        kb = real_bbk(ri, d, use_idx, defocus_ratios, kernels, kH, kW,
                      pix_scale, scaled_ksize)
        if open_basis[0] is not None and int(kH) == fbox:
            open_basis[0].append(
                (int(ri), _sha(np.asarray(kernels)[int(ri), int(d)]),
                 int(scaled_ksize)))
        return kb

    gpu_mod._gpu_kernel_spectra = spec_spy
    gpu_mod.gpu_front_call = gfc_spy
    cv_ts._build_basis_kernel = bbk_spy
    try:
        lin, lines = _render("gpu", scene)
    finally:
        gpu_mod._gpu_kernel_spectra = real_spec
        gpu_mod.gpu_front_call = real_gfc
        cv_ts._build_basis_kernel = real_bbk
    return {"lin": lin, "lines": lines, "front": front_records,
            "back": back_log, "basis": basis_records, "tensor": tensor}


def _gpu_sweep_captures():
    """(gpu capture, reference capture) on the row-sweep scene — the
    reference side is the SAME cached capture the tiled gates compare
    against (the builders are deterministic, fixed seeds)."""
    if "sweep_gpu" not in _CACHE:
        _ref = _sweep_captures()[1]
        _CACHE["sweep_gpu"] = (_capture_gpu(fes.row_sweep()), _ref)
    return _CACHE["sweep_gpu"]


def _gpu_dense_capture():
    if "dense_gpu" not in _CACHE:
        _CACHE["dense_gpu"] = _capture_gpu(fes.dense_block(dp=0.6, light=21))
    return _CACHE["dense_gpu"]


@pytest.mark.gpu
@pytest.mark.slow
def test_gpu_front_bank_matches_reference_per_label():
    """G-C4 gpu: for every recorded front call and every kernel the gpu
    engine transforms, the hash equals the reference's for the same
    (row j, kind, ri, wedge, stamp) label."""
    gpu, ref = _gpu_sweep_captures()
    assert gpu["front"], "the gpu engine made no front call"
    assert _compare_front_hashes(gpu, ref) > 20


@pytest.mark.gpu
@pytest.mark.slow
def test_gpu_back_and_v2b_labels_match_reference():
    """G-C4 for the gpu back gather and the two gpu V2b gathers (back
    labels): every (d, ri, a, stamp) equals the reference's."""
    gpu, ref = _gpu_sweep_captures()
    assert gpu["back"], "no back/V2b spectra recorded"
    assert _compare_back_hashes(gpu, ref) > 10


@pytest.mark.gpu
@pytest.mark.slow
def test_gpu_all_12_radial_bins_present():
    gpu, _ref = _gpu_sweep_captures()
    ris = {lab[1] for (_j, _k, recs) in gpu["front"] for (lab, _, _) in recs}
    assert ris == set(range(fes.R)), ris


@pytest.mark.gpu
@pytest.mark.slow
def test_gpu_wedges_within_eight_dense_block_reaches_eight():
    gpu, _ref = _gpu_sweep_captures()
    per = {}
    for (j, _k, recs) in gpu["front"]:
        for (lab, _, _) in recs:
            if lab[2] != "delta":
                per.setdefault((j, lab[1]), set()).add(lab[2])
    assert per, "no non-delta unit was ever banked"
    assert all(v <= set(range(fx.N_ANG)) for v in per.values()), per
    dense = _gpu_dense_capture()
    dper = {}
    for (j, _k, recs) in dense["front"]:
        for (lab, _, _) in recs:
            if lab[2] != "delta":
                dper.setdefault((j, lab[1]), set()).add(lab[2])
    assert max(len(v) for v in dper.values()) == fx.N_ANG, dper


@pytest.mark.gpu
@pytest.mark.slow
def test_gpu_row0_is_the_delta_unit():
    """Row 0 of the shared plan is ``_make_delta(Hf)`` (D-B10): every unit
    of its gpu calls is the is_delta unit at the scaled front K."""
    gpu, _ref = _gpu_sweep_captures()
    j0 = [r for r in gpu["front"] if r[0] == 0]
    assert j0, "row 0 never ran (the focus light is missing?)"
    want = _sha(convolve._make_delta(fes.BOX_F))
    for (_j, _kind, recs) in j0:
        for (lab, sha, _n) in recs:
            assert lab[2] == "delta", lab
            assert sha == want, f"row-0 kernel is not the delta at K: {lab}"


@pytest.mark.gpu
@pytest.mark.slow
def test_gpu_rows_are_front_kernels_file_order(tmp_path):
    """Rows 1..F are ``kernels_front[:, j-1]`` in file order (never a
    mirrored, flipped or reused back kernel), verified for the gpu engine
    through the shared builder spy + an independent re-``np.load`` hash."""
    gpu, _ref = _gpu_sweep_captures()
    kf_src = np.asarray(gpu["tensor"]["front"]["kernels"], dtype=np.float32)
    np.savez(tmp_path / "front_kernels.npz", kernels_front=kf_src)
    kf = np.load(tmp_path / "front_kernels.npz")["kernels_front"]
    F = kf.shape[1]
    rows_seen = set()
    for (tfc_idx, ri, rsha, scaled) in gpu["basis"]:
        j = gpu["front"][tfc_idx][0]
        if j == 0:
            assert rsha == _sha(convolve._make_delta(fes.BOX_F))
            continue
        rows_seen.add(j)
        assert rsha == _sha(kf[:, j - 1][ri]), (
            f"row {j} bin {ri}: gpu engine kernel is not "
            f"kernels_front[:, {j - 1}]"
        )
        assert scaled == fes.BOX_F
    assert rows_seen >= set(range(1, F + 1)), (
        f"front rows missing from the gpu sweep: "
        f"{set(range(1, F + 1)) - rows_seen}"
    )


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("tag,kw", _BANK_K_LEGS)
def test_gpu_bank_hashes_at_ruled_front_k(tag, kw):
    """The ruled G-C4 front-K geometry (91/87/251/243) hash-compared
    UNCONDITIONALLY on the gpu engine, hand-built tensor (the same legs as
    the tiled gate above)."""
    _need_gpu()
    scene = fes.flat_fg(0.3, n=64, **kw)
    tensor = scene[0]
    box = int(tensor["front"]["box"])
    ps = 64.0 / float(tensor["corpus_ref_long_edge"])
    k_f = max(3, int(round(box * ps)) | 1) if ps < 0.95 else box
    assert k_f == int(tag[1:]), (tag, box, ps, k_f)
    gpu = _capture_gpu(scene)
    ref = _capture_reference(scene)
    assert _compare_front_hashes(gpu, ref) > 20
    assert _compare_back_hashes(gpu, ref) > 10


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("lens", ["35", "50"])
@pytest.mark.parametrize("scale", ["2048", "native"])
def test_gpu_real_v2_tensor_bank_hashes_match_reference(lens, scale):
    """G-C4 gpu on the REAL v2 tensor at both ruled scales (91/87 at the
    2048-geometry scale, the shipped 251/243 at pix_scale 1.0, N 512):
    front labels and back/V2b labels, per label."""
    _need_gpu()
    scene = _real_bank_scene(lens, scale=scale)
    box = int(scene[0]["front"]["box"])
    k_f = (max(3, int(round(box * (2048.0 / 5712.0))) | 1)
           if scale == "2048" else box)
    assert k_f in _REAL_K[lens], (lens, scale, box, k_f)
    gpu = _capture_gpu(scene)
    ref = _capture_reference(scene)
    assert _compare_front_hashes(gpu, ref) > 20
    assert _compare_back_hashes(gpu, ref) > 10
