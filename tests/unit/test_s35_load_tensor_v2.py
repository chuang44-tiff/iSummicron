"""s35 A1F (locked-spec-s35.md §3): schema-v2 (L-sep) load_tensor tests.

Proof obligations from the spec, plus the review-A1 fix items (real shape
and table-rule coverage):

- the v2 back view equals the v1 load of the same ``kernels`` bytes
  (``array_equal`` and ``tobytes``);
- a v2 load emits no warning and no stdout (``recwarn``, ``capsys``);
- each corruption in the A1 list is rejected with a clear ``ValueError``
  (``TensorValidationError`` is a ``ValueError``): an even box; non-ascending
  ``front_signed_diopters``; a distance mismatch; a delta in the front
  block; a front kernel equal to any back kernel of the same r after
  centre-crop in any of the four E10 orientations (byte, or allclose
  atol 1e-9); ``focus_distance_m`` missing; ``kernels_sha256`` or
  ``kernels_front_sha256`` not matching; a value below -1e-6; a NaN;
  ``focus_index`` != 10; ``signed_diopters`` inconsistent with the two
  blocks;
- the E10 branches at the REAL shipped shape: equal boxes 183/183
  (mirrored copy, rot180 copy, reused back kernel) and the back-larger
  branch (back box 203 > front box 183), including the 1e-12 outside-mass
  case that must count as zero (review-A1 fix 3);
- the §2 table rules: ``front_defocus_ratios`` must equal the Q2c-b
  back-curve labels (a x3 scaling is rejected), ``front_build`` is
  required and carries no filesystem path, the ``front_transmission*``
  arrays are required, and the <U64/f64 dtypes are checked on the raw
  stored arrays (review-A1 fix 2);
- the v1 return dict is unchanged (the existing key-set lock in
  ``tests/adversarial/test_p1_9_3_adversarial.py`` passes untouched);
- ``signed_view`` round trip over all 11+F indices.

Speed (review-A1 fix 1): the tensors are built at the real shape exactly
once per module/class through module-scoped fixtures; every corruption is a
shallow dict copy with the mutated array copied first.

New file only (Skeptic 27 naming); protected tests are not edited.
"""
from __future__ import annotations

import re

import numpy as np
import pytest

from summicron.psf_model import ray_kernel as rk
from summicron.render.convolve import TensorValidationError, load_tensor
from tests.fixtures.synthetic_tensor_v2 import (
    D_DEFAULT,
    FRONT_DIOPTERS,
    H_BACK,
    H_FRONT,
    R_DEFAULT,
    make_front_kernels,
    make_synthetic_v1_dict,
    make_synthetic_v2_dict,
    write_synthetic_tensor_v1,
    write_synthetic_tensor_v2,
)

F_DEFAULT = len(FRONT_DIOPTERS)          # FH2: F = 12
H_BACK_BIG = 203                         # back box larger than the 183 front box

# Today's (v1) load_tensor return keys — identical to EXPECTED_DICT_KEYS in
# tests/adversarial/test_p1_9_3_adversarial.py (that lock must stay green).
V1_KEYS = {
    "kernels", "radial_edges", "defocus_ratios", "corpus_ref_long_edge",
    "delta_guard_applied", "object_distances_m", "focus_distance_m", "R", "D",
}


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """One v1 + one v2 file sharing the exact same back kernels bytes."""
    tmp = tmp_path_factory.mktemp("s35_v2")
    v1p = write_synthetic_tensor_v1(tmp / "v1.npz")
    v2p = write_synthetic_tensor_v2(tmp / "v2.npz")
    return v1p, v2p


@pytest.fixture(scope="module")
def seed(pair):
    """Raw arrays of the default-shape v2 file, read once for the module.

    Every corruption test takes a shallow ``dict(seed)`` copy and copies
    each array before mutating it, so the cached arrays are never modified.
    """
    return _read(pair[1])


def _read(path):
    with np.load(str(path), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _save(path, d, *, rehash=True):
    """Write ``d``; by default recompute both sha256 pins from the stored
    bytes so a planted content defect trips its intended rule and not the
    hash guard (advice: hash checks last)."""
    d = dict(d)
    if rehash:
        if "kernels" in d:
            d["kernels_sha256"] = np.array(rk.array_sha256(d["kernels"]))
        if "kernels_front" in d:
            d["kernels_front_sha256"] = np.array(rk.array_sha256(d["kernels_front"]))
    np.savez(str(path), **d)
    return path


def _corrupted(seed, tmp_path, name, mutate, *, rehash=True):
    d = dict(seed)
    mutate(d)
    return _save(tmp_path / name, d, rehash=rehash)


def _centre_crop(arr, out_box):
    """Centre-crop a square array to ``out_box`` (contiguous copy)."""
    n = arr.shape[0]
    if n == out_box:
        return np.ascontiguousarray(arr)
    s = (n - out_box) // 2
    return np.ascontiguousarray(arr[s:s + out_box, s:s + out_box])


# ---------------------------------------------------------------------------
# happy path: back view, bytes, emissions, key sets
# ---------------------------------------------------------------------------


class TestBackViewAndBytes:
    def test_v2_back_view_equals_v1_load(self, pair):
        v1p, v2p = pair
        t1 = load_tensor(v1p)
        t2 = load_tensor(v2p)
        assert np.array_equal(t1["kernels"], t2["kernels"])
        assert t1["kernels"].tobytes() == t2["kernels"].tobytes()
        assert t1["kernels"].dtype == t2["kernels"].dtype == np.float32
        assert (t2["R"], t2["D"]) == (t1["R"], t1["D"]) == (R_DEFAULT, D_DEFAULT)
        for key in ("radial_edges", "defocus_ratios", "object_distances_m"):
            assert np.array_equal(t1[key], t2[key]), key
        assert t1["focus_distance_m"] == t2["focus_distance_m"]

    def test_v2_front_bytes_equal_raw_npz(self, pair):
        _, v2p = pair
        raw = _read(v2p)
        t = load_tensor(v2p)
        assert np.array_equal(t["front"]["kernels"], raw["kernels_front"])
        assert np.array_equal(t["front"]["signed_diopters"], raw["front_signed_diopters"])
        assert np.array_equal(t["front"]["object_distances_m"], raw["front_object_distances_m"])
        assert np.array_equal(t["front"]["labels"], raw["front_defocus_ratios"])
        assert t["front"]["box"] == int(raw["front_kernel_box"]) == H_FRONT

    def test_v2_back_box_is_the_shipped_183(self, pair):
        _, v2p = pair
        t = load_tensor(v2p)
        # real shipped shape: R = 12, D = 11, back box 183, FH2 front nodes
        assert (t["R"], t["D"]) == (12, 11)
        assert t["kernels"].shape == (12, 11, H_BACK, H_BACK)
        assert t["front"]["signed_diopters"].shape == (12,)

    def test_signed_hashes_match_raw_bytes(self, pair):
        _, v2p = pair
        raw = _read(v2p)
        t = load_tensor(v2p)
        assert t["signed"]["kernels_sha256"] == rk.array_sha256(raw["kernels"])
        assert t["signed"]["kernels_front_sha256"] == rk.array_sha256(raw["kernels_front"])
        assert re.fullmatch(r"[0-9a-f]{64}", t["signed"]["kernels_sha256"])
        assert re.fullmatch(r"[0-9a-f]{64}", t["signed"]["kernels_front_sha256"])

    def test_v2_load_from_compressed_npz(self, seed, tmp_path):
        # the shipped artifacts are savez_compressed: exercise the
        # inflate-once view (review-A1 fix 5) against deflated members.
        p = tmp_path / "v2_compressed.npz"
        d = dict(seed)
        d["kernels_sha256"] = np.array(rk.array_sha256(d["kernels"]))
        d["kernels_front_sha256"] = np.array(rk.array_sha256(d["kernels_front"]))
        np.savez_compressed(str(p), **d)
        t = load_tensor(p)
        assert t["schema_version"] == "2.0"
        assert np.array_equal(t["kernels"], seed["kernels"])
        assert np.array_equal(t["front"]["kernels"], seed["kernels_front"])

    def test_front_labels_are_q2c_b_back_curve(self, pair):
        _, v2p = pair
        t = load_tensor(v2p)
        expected = rk.front_labels_from_back_curve(
            t["object_distances_m"], t["defocus_ratios"],
            t["focus_distance_m"], t["front"]["signed_diopters"],
        )
        assert np.allclose(t["front"]["labels"], expected, rtol=0.0, atol=1e-9)


class TestEmissions:
    def test_v2_load_emits_no_warning_or_stdout(self, pair, recwarn, capsys):
        _, v2p = pair
        load_tensor(v2p)
        msgs = [str(w.message) for w in recwarn.list]
        assert msgs == [], f"v2 load must emit no warnings, got {msgs}"
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""

    def test_v1_load_with_schema_key_emits_no_new_warning(self, pair, recwarn):
        v1p, _ = pair
        load_tensor(v1p)
        msgs = [str(w.message) for w in recwarn.list]
        assert msgs == [], f"valid v1 load must emit no warnings, got {msgs}"


class TestReturnKeySet:
    def test_v1_return_dict_unchanged(self, pair):
        v1p, _ = pair
        t = load_tensor(v1p)
        assert set(t.keys()) == V1_KEYS
        assert t.get("front") is None and t.get("signed") is None
        assert "schema_version" not in t

    def test_v2_return_key_set(self, pair):
        _, v2p = pair
        t = load_tensor(v2p)
        assert set(t.keys()) == V1_KEYS | {"schema_version", "front", "signed"}
        assert t["schema_version"] == "2.0"
        assert set(t["front"].keys()) == {
            "kernels", "signed_diopters", "object_distances_m", "labels", "box",
        }
        assert set(t["signed"].keys()) == {
            "signed_diopters", "focus_index", "kernels_sha256", "kernels_front_sha256",
        }
        # types: consumers rely on int/str, not numpy scalars.
        assert type(t["front"]["box"]) is int
        assert type(t["signed"]["focus_index"]) is int
        assert isinstance(t["signed"]["kernels_sha256"], str)
        assert isinstance(t["signed"]["kernels_front_sha256"], str)
        assert t["front"]["kernels"].shape == (R_DEFAULT, F_DEFAULT, H_FRONT, H_FRONT)
        assert t["front"]["signed_diopters"].shape == (F_DEFAULT,)
        assert t["signed"]["signed_diopters"].shape == (D_DEFAULT + F_DEFAULT,)
        assert t["signed"]["focus_index"] == 10

    def test_consumer_predicate_front_not_none(self, pair):
        v1p, v2p = pair
        assert load_tensor(v1p).get("front") is None
        assert load_tensor(v2p).get("front") is not None


# ---------------------------------------------------------------------------
# validate_v2 standalone (numpy-only helper; builder + s34 fork path)
# ---------------------------------------------------------------------------


class TestValidateV2Helper:
    def test_accepts_npzfile_and_mapping(self, pair, seed):
        _, v2p = pair
        with np.load(str(v2p), allow_pickle=False) as z:
            assert rk.validate_v2(z) is None
        assert rk.validate_v2(dict(seed)) is None

    def test_rejects_foreign_schema_string(self, seed):
        d = dict(seed)
        d["schema_version"] = np.array("1.0")
        with pytest.raises(ValueError, match="schema_version"):
            rk.validate_v2(d)

    def test_loader_error_for_schema2_without_front_block_names_schema_version(self, tmp_path):
        # Mirrors tests/adversarial/test_v050_default_adversarial.py:273 —
        # a "2.0" file missing the front keys must stay a TensorValidationError
        # whose text contains "schema_version" (and lists the missing keys).
        d = make_synthetic_v1_dict()
        d["schema_version"] = np.array("2.0")
        p = _save(tmp_path / "no_front.npz", d, rehash=False)
        with pytest.raises(TensorValidationError, match="schema_version") as ei:
            load_tensor(p)
        msg = str(ei.value)
        assert "kernels_front" in msg and "front_signed_diopters" in msg


# ---------------------------------------------------------------------------
# signed_view round trip (all 11+F indices, spec §2 signed index map)
# ---------------------------------------------------------------------------


class TestSignedView:
    def test_round_trip_over_all_indices(self, pair):
        _, v2p = pair
        t = load_tensor(v2p)
        sv = rk.signed_view(t)
        assert len(sv) == D_DEFAULT + F_DEFAULT == 11 + F_DEFAULT
        for i in range(D_DEFAULT + F_DEFAULT):
            if i < 10:
                expected = t["kernels"][:, 10 - i]
            elif i == 10:
                expected = t["kernels"][:, 0]
            else:
                expected = t["front"]["kernels"][:, i - 11]
            assert np.array_equal(sv[i], expected), f"signed index {i}"

    def test_v1_dict_rejected(self, pair):
        v1p, _ = pair
        with pytest.raises(ValueError, match="front"):
            rk.signed_view(load_tensor(v1p))


# ---------------------------------------------------------------------------
# corruptions (each must raise a clear ValueError)
# ---------------------------------------------------------------------------


def _mut_even_box(d):
    kf = np.ascontiguousarray(d["kernels_front"][:, :, : H_FRONT - 1, : H_FRONT - 1])
    d["kernels_front"] = kf
    d["front_kernel_box"] = np.int64(H_FRONT - 1)


def _mut_nonascending_fd(d):
    # Reverse the (F >= 2) ΔD list: strictly descending diff -> the
    # "strictly ascending" rule must fire (F-agnostic so it holds at F = 12).
    fd = d["front_signed_diopters"][::-1].copy()
    d["front_signed_diopters"] = fd


def _mut_distance_mismatch(d):
    od = d["front_object_distances_m"].copy()
    od[0] *= 1.01  # still strictly decreasing; breaks the 1/od <-> dD rule
    d["front_object_distances_m"] = od


def _mut_delta_in_front(d):
    kf = d["kernels_front"].copy()
    kf[3, 0] = 0.0
    kf[3, 0, H_FRONT // 2, H_FRONT // 2] = 1.0
    d["kernels_front"] = kf


_E10_FLIPS = {
    "identity": lambda a: a,
    "flipud": lambda a: a[::-1, :],
    "fliplr": lambda a: a[:, ::-1],
    "rot180": lambda a: a[::-1, ::-1],
}


def _make_copy_mutator(orient):
    """Plant a centre-crop copy of back node (r=2, d=4) at front (2, 1).

    The default shape has front box > back box, so this exercises the
    front-larger branch of the E10 check (the copy has no mass outside the
    crop: the surrounding ring is zeroed).
    """
    def mutate(d):
        src = d["kernels"][2, 4]  # back node d >= 1 at r = 2
        flip = _E10_FLIPS["identity"] if orient == "allclose" else _E10_FLIPS[orient]
        crop = np.ascontiguousarray(flip(src))
        if orient == "allclose":
            # not byte-equal, but within atol 1e-9: proves the allclose arm.
            # 1e-13 keeps the planted node's L1 error at ~3.1e-7, inside the
            # front L1 rule (the v1 G-T tolerance 1e-6), so this test rejects
            # on E10 and not on L1.
            ramp = np.outer(np.arange(H_BACK, dtype=np.float32) + 1.0,
                            np.ones(H_BACK, dtype=np.float32))
            crop = np.ascontiguousarray(crop + ramp * np.float32(1e-13))
        kf = d["kernels_front"].copy()
        c = H_FRONT // 2
        h = H_BACK // 2
        kf[2, 1] = 0.0
        kf[2, 1, c - h: c + h + 1, c - h: c + h + 1] = crop
        d["kernels_front"] = kf
    return mutate


def _mut_missing_focus(d):
    d.pop("focus_distance_m")


def _mut_negative(d):
    kf = d["kernels_front"].copy()
    kf[0, 1, 6, 6] = -1e-3
    d["kernels_front"] = kf


def _mut_nan(d):
    kf = d["kernels_front"].copy()
    kf[0, 0, 5, 5] = np.nan
    d["kernels_front"] = kf


def _mut_focus_index(d):
    d["focus_index"] = np.int64(9)


def _mut_signed_inconsistent(d):
    sd = d["signed_diopters"].copy()
    sd[-1] += 1.0  # still strictly ascending; breaks the tail-vs-front match
    d["signed_diopters"] = sd


class TestCorruptions:
    def test_even_front_box_rejected(self, seed, tmp_path):
        p = _corrupted(seed, tmp_path, "even.npz", _mut_even_box)
        with pytest.raises(ValueError, match="odd"):
            load_tensor(p)

    def test_nonascending_front_diopters_rejected(self, seed, tmp_path):
        p = _corrupted(seed, tmp_path, "desc.npz", _mut_nonascending_fd)
        with pytest.raises(ValueError, match="front_signed_diopters must be strictly ascending"):
            load_tensor(p)

    def test_front_distance_mismatch_rejected(self, seed, tmp_path):
        p = _corrupted(seed, tmp_path, "dist.npz", _mut_distance_mismatch)
        with pytest.raises(ValueError, match="front_object_distances_m inconsistent"):
            load_tensor(p)

    def test_delta_in_front_block_rejected(self, seed, tmp_path):
        p = _corrupted(seed, tmp_path, "delta.npz", _mut_delta_in_front)
        with pytest.raises(ValueError, match="exact delta"):
            load_tensor(p)

    @pytest.mark.parametrize("orient", ["identity", "flipud", "fliplr", "rot180", "allclose"])
    def test_front_copy_of_back_kernel_rejected(self, seed, tmp_path, orient):
        # E10: allclose(atol=1e-9, rtol=0) (byte-equality is its atol=0
        # subset), any of the four orientations, after centre-crop in the
        # same r.
        p = _corrupted(seed, tmp_path, f"copy_{orient}.npz", _make_copy_mutator(orient))
        with pytest.raises(ValueError, match="equals back kernels"):
            load_tensor(p)

    def test_missing_focus_distance_rejected(self, seed, tmp_path):
        p = _corrupted(seed, tmp_path, "nofocus.npz", _mut_missing_focus)
        with pytest.raises(ValueError, match="focus_distance_m"):
            load_tensor(p)

    def test_kernels_sha256_mismatch_rejected(self, seed, tmp_path):
        d = dict(seed)
        d["kernels_sha256"] = np.array("0" * 64)
        p = _save(tmp_path / "sha1.npz", d, rehash=False)
        with pytest.raises(ValueError, match="kernels_sha256 does not match"):
            load_tensor(p)

    def test_kernels_front_sha256_mismatch_rejected(self, seed, tmp_path):
        d = dict(seed)
        d["kernels_front_sha256"] = np.array("f" * 64)
        p = _save(tmp_path / "sha2.npz", d, rehash=False)
        with pytest.raises(ValueError, match="kernels_front_sha256 does not match"):
            load_tensor(p)

    def test_value_below_floor_rejected(self, seed, tmp_path):
        p = _corrupted(seed, tmp_path, "neg.npz", _mut_negative)
        with pytest.raises(ValueError, match=r"below -1e-6"):
            load_tensor(p)

    def test_nan_rejected(self, seed, tmp_path):
        p = _corrupted(seed, tmp_path, "nan.npz", _mut_nan)
        with pytest.raises(ValueError, match="non-finite"):
            load_tensor(p)

    def test_focus_index_wrong_rejected(self, seed, tmp_path):
        p = _corrupted(seed, tmp_path, "fi.npz", _mut_focus_index)
        with pytest.raises(ValueError, match="focus_index must be 10"):
            load_tensor(p)

    def test_signed_diopters_inconsistent_rejected(self, seed, tmp_path):
        p = _corrupted(seed, tmp_path, "sd.npz", _mut_signed_inconsistent)
        with pytest.raises(ValueError, match="signed_diopters inconsistent"):
            load_tensor(p)

    def test_corruptions_are_value_errors_not_keyerrors(self, seed, tmp_path):
        # "a clear ValueError": TensorValidationError subclasses ValueError;
        # none of the corruptions may escape as KeyError/AssertionError.
        p = _corrupted(seed, tmp_path, "any.npz", _mut_focus_index)
        with pytest.raises(ValueError):
            load_tensor(p)


# ---------------------------------------------------------------------------
# review-A1 fix 1: E10 at the REAL shipped shapes
# ---------------------------------------------------------------------------


class TestE10EqualBoxes183:
    """Equal boxes 183/183: the branch with no crop and no outside ring."""

    @pytest.fixture(scope="class")
    def eq_dict(self):
        return make_synthetic_v2_dict(Hf=H_BACK)

    def test_equal_box_tensor_loads(self, eq_dict, tmp_path):
        p = _save(tmp_path / "eq_ok.npz", eq_dict)
        t = load_tensor(p)
        assert t["kernels"].shape[2] == t["front"]["box"] == H_BACK == 183

    @pytest.mark.parametrize(
        "orient",
        ["identity", "flipud", "fliplr", "rot180"],
        ids=["reused-back-kernel", "mirrored-flipud", "mirrored-fliplr", "rot180"],
    )
    def test_equal_box_back_copy_rejected(self, eq_dict, tmp_path, orient):
        def mutate(d):
            kf = d["kernels_front"].copy()
            kf[2, 1] = _E10_FLIPS[orient](d["kernels"][2, 4])
            d["kernels_front"] = kf
        p = _corrupted(eq_dict, tmp_path, f"eq_{orient}.npz", mutate)
        with pytest.raises(ValueError, match="equals back kernels"):
            load_tensor(p)

    def test_equal_box_front_l1_uses_abs_sum(self, eq_dict, tmp_path):
        # review-A1 fix 5: the L1 rule is an abs-sum. Plant a node whose
        # signed sum is exactly 1 but whose abs-sum is 1 + 2 * 5e-7 * 18300
        # ~ 1.018 (many pixels at -5e-7, still above the -1e-6 floor): the
        # old plain-sum rule passed it, the abs-sum rule rejects it.
        def mutate(d):
            kf = d["kernels_front"].copy()
            m = H_BACK * H_BACK
            n = 18300
            a = (1.0 + 5e-7 * n) / (m - n)
            node = np.full(m, a, dtype=np.float64)
            node[:n] = -5e-7
            kf[2, 1] = node.reshape(H_BACK, H_BACK).astype(np.float32)
            d["kernels_front"] = kf
        p = _corrupted(eq_dict, tmp_path, "eq_abs1.npz", mutate)
        with pytest.raises(ValueError, match="L1 ="):
            load_tensor(p)


class TestE10BackLarger:
    """Back box 203 > front box 183: the back-larger E10 branch."""

    @pytest.fixture(scope="class")
    def big_dict(self):
        return make_synthetic_v2_dict(H=H_BACK_BIG, Hf=H_BACK)

    def test_back_larger_tensor_loads(self, big_dict, tmp_path):
        p = _save(tmp_path / "bl_ok.npz", big_dict)
        t = load_tensor(p)
        assert t["kernels"].shape[2] == H_BACK_BIG
        assert t["front"]["box"] == H_BACK

    @pytest.mark.parametrize("orient", ["identity", "flipud", "fliplr", "rot180"])
    def test_back_larger_copy_rejected(self, big_dict, tmp_path, orient):
        def mutate(d):
            kf = d["kernels_front"].copy()
            kf[2, 1] = _centre_crop(_E10_FLIPS[orient](d["kernels"][2, 4]), H_BACK)
            d["kernels_front"] = kf
        p = _corrupted(big_dict, tmp_path, f"bl_{orient}.npz", mutate)
        with pytest.raises(ValueError, match="equals back kernels"):
            load_tensor(p)

    def test_back_larger_tiny_outside_mass_still_checked(self, big_dict, tmp_path):
        # review-A1 fix 3: a back copy with 1e-12 outside mass escaped the
        # old strict-nonzero rule; outside values <= 1e-9 now count as zero
        # and the pair is still compared.
        def mutate(d):
            k = d["kernels"].copy()
            k[2, 4, 0, 0] = np.float32(1e-12)  # outside the 183 centre-crop
            d["kernels"] = k
            kf = d["kernels_front"].copy()
            kf[2, 1] = _centre_crop(k[2, 4], H_BACK)
            d["kernels_front"] = kf
        p = _corrupted(big_dict, tmp_path, "bl_1e12.npz", mutate)
        with pytest.raises(ValueError, match="equals back kernels"):
            load_tensor(p)

    def test_back_larger_outside_mass_above_eps_skips(self, big_dict, tmp_path):
        # the flip side: 5e-7 outside mass (above the 1e-9 threshold) marks
        # the back node as impossible-to-copy, and the tensor stays valid.
        # The planted front node is the EXACT centre crop of the back node
        # (no renormalisation), so only the outside-mass skip lets it load.
        # The crop's L1 error is about 5e-7, inside the 1e-6 front L1 rule.
        planted = {}

        def mutate(d):
            k = d["kernels"].copy()
            k[2, 4, 0, 0] = np.float32(5e-7)
            k[2, 4] = k[2, 4] / k[2, 4].sum(dtype=np.float64)
            d["kernels"] = k
            kf = d["kernels_front"].copy()
            crop = _centre_crop(k[2, 4], H_BACK)
            kf[2, 1] = crop
            d["kernels_front"] = kf
            planted["crop"] = crop
            planted["node"] = kf[2, 1].copy()
        p = _corrupted(big_dict, tmp_path, "bl_5e7.npz", mutate)
        assert np.allclose(planted["node"], planted["crop"], atol=1e-9, rtol=0)
        assert load_tensor(p)["front"]["box"] == H_BACK


class TestE10FrontLargerTinyOutsideMass:
    def test_front_larger_tiny_outside_mass_still_checked(self, seed, tmp_path):
        # same rule in the front-larger branch (review-A1 fix 3).
        def mutate(d):
            kf = d["kernels_front"].copy()
            c = H_FRONT // 2
            h = H_BACK // 2
            kf[2, 1] = 0.0
            kf[2, 1, c - h: c + h + 1, c - h: c + h + 1] = d["kernels"][2, 4]
            kf[2, 1, 2, 3] = np.float32(1e-12)  # outside the crop, <= 1e-9
            d["kernels_front"] = kf
        p = _corrupted(seed, tmp_path, "fl_1e12.npz", mutate)
        with pytest.raises(ValueError, match="equals back kernels"):
            load_tensor(p)


# ---------------------------------------------------------------------------
# review-A1 fix 2: the §2 table rules validate_v2 must not skip
# ---------------------------------------------------------------------------


class TestTableRules:
    def test_front_defocus_ratios_x3_scaling_rejected(self, seed, tmp_path):
        def mutate(d):
            d["front_defocus_ratios"] = d["front_defocus_ratios"].copy() * 3.0
        p = _corrupted(seed, tmp_path, "labels3x.npz", mutate)
        with pytest.raises(ValueError, match="Q2c-b"):
            load_tensor(p)

    def test_front_defocus_ratios_within_tol_accepted(self, seed, tmp_path):
        def mutate(d):
            d["front_defocus_ratios"] = d["front_defocus_ratios"].copy() + 1e-10
        p = _corrupted(seed, tmp_path, "labelstol.npz", mutate)
        assert load_tensor(p)["schema_version"] == "2.0"

    @pytest.mark.parametrize("key", [
        "front_transmission", "front_transmission_nominal_disc", "front_pixel_pitch_um",
        "front_build",
    ])
    def test_required_front_keys_rejected_when_missing(self, seed, tmp_path, key):
        def mutate(d):
            d.pop(key)
        p = _corrupted(seed, tmp_path, f"no_{key}.npz", mutate, rehash=False)
        with pytest.raises(ValueError, match="missing required keys"):
            load_tensor(p)

    @pytest.mark.parametrize("value", [
        "/Us" + "ers/optiland/build/tensor.npz",
        "/Vol" + "umes/NAS/psf/kernels_front",
        "C:\\\\psf\\kernels.npz",
        "~/build/optiland",
        "%USERPROFILE%\\psf",
        "$HOME/psf",
    ], ids=["users", "volumes", "drive", "tilde", "env-pct", "env-dollar"])
    def test_front_build_path_rejected(self, seed, tmp_path, value):
        def mutate(d):
            d["front_build"] = np.array(value)
        p = _corrupted(seed, tmp_path, "fb_path.npz", mutate)
        with pytest.raises(ValueError, match="front_build must contain no filesystem path"):
            load_tensor(p)

    def test_front_build_bytes_rejected(self, seed, tmp_path):
        # §2 table pins <U; a bytes-typed provenance string must not pass
        # the 0-d string gate (the sha pins reject non-<U64 the same way).
        def mutate(d):
            d["front_build"] = np.array(
                b"optiland 0.9.1 seed=24 rays_grid=1600 git=a1")
        p = _corrupted(seed, tmp_path, "fb_bytes.npz", mutate)
        with pytest.raises(ValueError, match="front_build must be a 0-d <U string scalar"):
            load_tensor(p)

    def test_front_build_empty_rejected(self, seed, tmp_path):
        def mutate(d):
            d["front_build"] = np.array(" ")
        p = _corrupted(seed, tmp_path, "fb_empty.npz", mutate)
        with pytest.raises(ValueError, match="front_build must be a non-empty"):
            load_tensor(p)

    def test_front_build_nonascii_rejected(self, seed, tmp_path):
        def mutate(d):
            d["front_build"] = np.array("optiland 0.9.1 ／Users/b")
        p = _corrupted(seed, tmp_path, "fb_nonascii.npz", mutate)
        with pytest.raises(ValueError, match="front_build must be ASCII"):
            load_tensor(p)

    @pytest.mark.parametrize("key", [
        "front_signed_diopters", "front_object_distances_m", "front_defocus_ratios",
        "signed_diopters",
    ])
    def test_f64_dtype_enforced_on_raw_arrays(self, seed, tmp_path, key):
        def mutate(d):
            d[key] = d[key].astype(np.float32)
        p = _corrupted(seed, tmp_path, f"{key}_f32.npz", mutate)
        with pytest.raises(ValueError, match="must be float64"):
            load_tensor(p)

    def test_front_transmission_f64_dtype_enforced(self, seed, tmp_path):
        def mutate(d):
            d["front_transmission"] = d["front_transmission"].astype(np.float32)
        p = _corrupted(seed, tmp_path, "trans_f32.npz", mutate)
        with pytest.raises(ValueError, match="front_transmission.*must be float64"):
            load_tensor(p)

    @pytest.mark.parametrize("key", ["focus_index", "front_kernel_box"])
    def test_int_scalar_keys_reject_float_string_and_shape(self, seed, tmp_path, key):
        # §2 table: int () — no truncation of a float, no parsing of a
        # string, no 1-element list.
        for bad in (np.array(10.7), np.array("10"), np.asarray([10])):
            d = dict(seed)
            d[key] = bad
            p = _save(tmp_path / f"{key}_dt.npz", d, rehash=False)
            with pytest.raises(ValueError, match="0-d integer scalar"):
                load_tensor(p)

    @pytest.mark.parametrize("key", ["kernels_sha256", "kernels_front_sha256"])
    def test_sha256_must_be_u64_string(self, seed, tmp_path, key):
        for bad in (np.array("0" * 64, dtype=np.dtype("S64")),
                    np.array("0" * 32),
                    np.array(["0" * 64, "0" * 64])):
            d = dict(seed)
            d[key] = bad
            p = _save(tmp_path / f"{key}_dt.npz", d, rehash=False)
            with pytest.raises(ValueError, match="<U64"):
                load_tensor(p)

    def test_assemble_front_block_requires_the_table_keys(self):
        base = make_synthetic_v1_dict()
        kf = make_front_kernels()
        fd = np.asarray(FRONT_DIOPTERS, dtype=np.float64)
        kwargs = dict(
            front_transmission=np.full((R_DEFAULT, len(FRONT_DIOPTERS)), 0.98),
            front_transmission_nominal_disc=np.full((R_DEFAULT, len(FRONT_DIOPTERS)), 1.0),
            front_pixel_pitch_um=np.full((R_DEFAULT, len(FRONT_DIOPTERS)), 0.8),
            front_build=np.array("optiland 0.9.1 seed=24 rays_grid=1600 git=s35-a1"),
        )
        rk.assemble_front_block(base, kf, fd, **kwargs)  # happy path
        for missing in kwargs:
            bad = {k: v for k, v in kwargs.items() if k != missing}
            with pytest.raises(ValueError, match=missing):
                rk.assemble_front_block(base, kf, fd, **bad)
