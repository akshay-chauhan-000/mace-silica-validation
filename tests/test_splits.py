import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from mlipval import splits

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "configs" / "split_v1.json"
RAW = ROOT / "data" / "raw" / "sio2_gap22" / "sio2_potential_data" / "database" / "dataset.scan.2.xyz"
AUDIT = ROOT / "results" / "week1_data_audit.json"


def toy_density(n=120, n_family=20):
    """Triplet start index -> density, with the family crowded at low density."""
    rng = np.random.default_rng(1)
    starts = [10 + 3 * k for k in range(n)]
    density = {s: float(rho) for s, rho in zip(starts, rng.uniform(2.0, 3.0, n))}
    family = starts[:n_family]
    for s in family:
        density[s] = 2.0 + 0.5 * (density[s] - 2.0)
    return density, family


def toy_split():
    density, family = toy_density()
    triplets = splits.split_triplets(density, family, n_test=12, n_val=6, sizes=(5, 20), seed=3)
    triplets["family"] = family
    blocks = {"quartz@400": range(400, 500), "coesite@500": range(500, 600)}
    split = {
        "triplets": triplets,
        "crystal": splits.split_blocks(blocks, n_test=5, n_val=3, seed=3),
        "always_train": list(range(0, 8)),
        "dropped": [8, 9] + list(range(370, 400)),
    }
    return split, 600


def test_find_triplets_needs_order_and_shared_cell():
    kinds = ["bulk_cryst", "liquid", "quench", "bulk_amo", "liquid", "quench", "bulk_amo", "liquid", "bulk_amo", "quench"]
    cells = ["x", "a", "a", "a", "b", "b", "c", "d", "d", "d"]
    assert splits.find_triplets(kinds, cells) == [1]


def test_stratified_pick_takes_one_per_stratum():
    units = list(range(100, 160))
    values = [u / 10 for u in units]
    picked = splits.stratified_pick(units, values, 6, np.random.default_rng(0))
    assert [(u - 100) // 10 for u in picked] == [0, 1, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        splits.stratified_pick(units, values, 61, np.random.default_rng(0))


def test_split_is_deterministic_and_seed_dependent():
    density, family = toy_density()
    a = splits.split_triplets(density, family, n_test=12, n_val=6, sizes=(5, 20), seed=3)
    b = splits.split_triplets(dict(reversed(density.items())), family[::-1], n_test=12, n_val=6, sizes=(5, 20), seed=3)
    c = splits.split_triplets(density, family, n_test=12, n_val=6, sizes=(5, 20), seed=4)
    assert a == b
    assert a["test"] != c["test"]


def test_split_sizes_nesting_and_family_placement():
    split, n_frames = toy_split()
    t = split["triplets"]
    family = set(t["family"])
    assert (len(t["test"]), len(t["val"]), len(t["train"]["n5"]), len(t["train"]["n20"])) == (12, 6, 5, 20)
    assert len(t["train"]["all"]) == 120 - 18
    assert set(t["train"]["n5"]) < set(t["train"]["n20"]) < set(t["train"]["all"])
    assert family <= set(t["train"]["all"])
    assert not family & (set(t["test"]) | set(t["val"]) | set(t["train"]["n20"]))
    splits.check_split(split, n_frames)


def test_held_out_triplets_span_the_density_range():
    density, family = toy_density()
    t = splits.split_triplets(density, family, n_test=12, n_val=6, sizes=(5, 20), seed=3)
    for name in ("test", "val"):
        rho = [density[s] for s in t[name]]
        assert min(rho) < 2.2 and max(rho) > 2.8


def test_split_blocks_holds_out_per_block():
    out = splits.split_blocks({"a@0": range(0, 100), "b@100": range(100, 200)}, n_test=5, n_val=3, seed=0)
    for lo in (0, 100):
        assert sum(lo <= i < lo + 100 for i in out["test"]) == 5
        assert sum(lo <= i < lo + 100 for i in out["val"]) == 3
    assert len(out["train"]) == 184
    with pytest.raises(ValueError):
        splits.split_blocks({"a@0": range(8)}, n_test=5, n_val=3)


def leak_triplet_into_train(s):
    s["triplets"]["train"]["all"].append(s["triplets"]["test"][0])


def leak_family_into_test(s):
    s["triplets"]["test"][0] = s["triplets"]["family"][0]
    s["triplets"]["train"]["all"].remove(s["triplets"]["family"][0])


def leak_family_into_small_subset(s):
    s["triplets"]["train"]["n5"][0] = s["triplets"]["family"][0]


def leak_one_frame_of_a_triplet(s):
    # index-disjoint at the triplet level, but the quench frame of a test triplet is in training
    s["always_train"].append(s["triplets"]["test"][0] + 1)


def break_nesting(s):
    outside = sorted(set(s["triplets"]["train"]["all"]) - set(s["triplets"]["train"]["n20"]) - set(s["triplets"]["family"]))
    s["triplets"]["train"]["n5"][0] = outside[0]


def lose_a_frame(s):
    s["always_train"].pop()


def leak_crystal_frame(s):
    s["crystal"]["train"].append(s["crystal"]["test"][0])


@pytest.mark.parametrize(
    "damage",
    [leak_triplet_into_train, leak_family_into_test, leak_family_into_small_subset, leak_one_frame_of_a_triplet,
     break_nesting, lose_a_frame, leak_crystal_frame],
)
def test_check_split_catches_each_leak(damage):
    split, n_frames = toy_split()
    damaged = copy.deepcopy(split)
    damage(damaged)
    with pytest.raises(AssertionError):
        splits.check_split(damaged, n_frames)


def test_frozen_split_is_leak_free_and_has_the_planned_sizes():
    split = json.loads(FROZEN.read_text(encoding="utf-8"))
    splits.check_split(split, split["n_frames"])
    t = split["triplets"]
    assert (len(t["test"]), len(t["val"]), len(t["family"])) == (30, 15, 96)
    assert {k: len(v) for k, v in t["train"].items()} == {"all": 268, "n40": 40, "n10": 10}
    sizes = {name: len(splits.frame_indices(split, name)) for name in ("test", "val", "train_n10", "train_n40", "train_all")}
    assert sizes == {"test": 90, "val": 45, "train_n10": 2158, "train_n40": 2248, "train_all": 2932}
    assert split["crystal"]["test"] == split["crystal"]["val"] == [] and len(split["crystal"]["train"]) == 1900
    assert sizes["test"] + sizes["val"] + sizes["train_all"] + len(split["dropped"]) == split["n_frames"] == 3074


@pytest.mark.skipif(not (RAW.exists() and AUDIT.exists()), reason="needs the downloaded dataset and the audit JSON")
def test_frozen_split_is_reproduced_from_the_data():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import prepare_data
    finally:
        sys.path.pop(0)
    frames, split = prepare_data.build(RAW, AUDIT)
    assert split == json.loads(FROZEN.read_text(encoding="utf-8"))
    for name, n_bins in (("test", 10), ("val", 5)):
        rho = [frames[k].density for k in split["triplets"][name]]
        counts, _ = np.histogram(rho, bins=n_bins, range=(2.0, 3.0 + 1e-2))
        assert counts.min() >= 2, (name, counts)
