"""Deterministic, unit-based train/val/test split of SiO2-GAP-22.

A frame-level split leaks: the liquid, quench and bulk_amo frames are 313
consecutive triplets, one melt-quench run each, and 96 of those triplets are
structurally related to each other (scripts/inspect_data.py). So:

* The unit for disordered frames is the triplet, identified by the file index
  of its first frame.
* The related family goes to training only, and only in the "all" subset.
* Test and validation triplets are drawn from the independent triplets, one
  from each of ``n`` equal-count density strata, so both cover the density range.
* Training subsets are nested: n=10 ⊂ n=40 ⊂ all, where n counts disordered
  training triplets. Small subsets hold independent triplets only.
* Crystal frames come in blocks of 100 (one polymorph, one generation), each a
  volume scan or distortion series, so a hold-out inside a block would be
  interpolation. All of them go to training. Every non-disordered frame is in
  every training subset; test and validation hold disordered triplets only.

The functions here work on indices and densities only. The split actually used
is frozen in configs/split_v1.json by scripts/prepare_data.py.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

SUBSETS = ("n10", "n40", "all")


def find_triplets(config_types: Sequence[str], cells: Sequence[object]) -> list[int]:
    """Start indices of consecutive (liquid, quench, bulk_amo) frames sharing one cell."""
    want = ("liquid", "quench", "bulk_amo")
    return [
        k
        for k in range(len(config_types) - 2)
        if tuple(config_types[k : k + 3]) == want and cells[k] == cells[k + 1] == cells[k + 2]
    ]


def stratified_pick(units: Sequence[int], values: Sequence[float], n: int, rng: np.random.Generator) -> list[int]:
    """One unit from each of ``n`` equal-count strata of ``values``. Returned sorted."""
    if not 0 < n <= len(units):
        raise ValueError(f"cannot pick {n} of {len(units)}")
    order = sorted(range(len(units)), key=lambda i: (values[i], units[i]))
    return sorted(units[int(rng.choice(stratum))] for stratum in np.array_split(order, n))


def split_triplets(
    density: dict[int, float],
    family: Sequence[int],
    *,
    n_test: int = 30,
    n_val: int = 15,
    sizes: Sequence[int] = (10, 40),
    seed: int = 0,
) -> dict:
    """Split triplets (start index -> density) into test, val and nested training subsets."""
    family = sorted(family)
    if set(family) - set(density):
        raise ValueError("family members missing from density")
    rng = np.random.default_rng(seed)
    pool = sorted(set(density) - set(family))

    def take(source: list[int], n: int) -> list[int]:
        return stratified_pick(source, [density[u] for u in source], n, rng)

    test = take(pool, n_test)
    pool = [u for u in pool if u not in set(test)]
    val = take(pool, n_val)
    pool = [u for u in pool if u not in set(val)]

    train = {"all": sorted(pool + family)}
    source = pool
    for n in sorted(sizes, reverse=True):  # largest first, each drawn from the one before
        source = take(source, n)
        train[f"n{n}"] = source
    return {"test": test, "val": val, "train": train}


def split_blocks(blocks: dict[str, Sequence[int]], *, n_test: int = 0, n_val: int = 0, seed: int = 0) -> dict:
    """Hold out ``n_test`` and ``n_val`` random frames from each block; the rest train.

    The frozen split holds out none (the defaults).
    """
    rng = np.random.default_rng(seed)
    out = {"test": [], "val": [], "train": []}
    for name in sorted(blocks):
        frames = [int(i) for i in rng.permutation(sorted(blocks[name]))]
        if len(frames) <= n_test + n_val:
            raise ValueError(f"block {name} is too small to hold out {n_test + n_val} frames")
        out["test"] += frames[:n_test]
        out["val"] += frames[n_test : n_test + n_val]
        out["train"] += frames[n_test + n_val :]
    return {k: sorted(v) for k, v in out.items()}


def build_split(frames: Sequence, family: Sequence[int], dropped: Sequence[int], *, seed: int = 0) -> dict:
    """Full split of the training file from ``mlipval.labels.Frame`` objects.

    ``family`` holds the start indices of the related triplets, ``dropped`` the
    frames to leave out of every set.
    """
    starts = find_triplets([f.config_type for f in frames], [f.info["Lattice"] for f in frames])
    in_triplet = {k + j for k in starts for j in range(3)}
    blocks: dict[str, list[int]] = {}
    always_train = []
    previous = None
    for f in frames:
        key = None
        if f.index in in_triplet or f.index in set(dropped):
            pass
        elif f.config_type == "bulk_cryst" and f.symbols.count("O") == 2 * f.symbols.count("Si"):
            key = (f.info.get("sub_simulation_type"), f.info.get("simulation_state"), len(f.symbols))
            if key != previous:
                name = f"{key[0]}@{f.index}"
                blocks[name] = []
            blocks[name].append(f.index)
        else:
            always_train.append(f.index)  # diamond Si, dimers, clusters, isolated atoms
        previous = key
    triplets = split_triplets({k: frames[k].density for k in starts}, family, seed=seed)
    triplets["family"] = sorted(family)
    split = {
        "seed": seed,
        "n_frames": len(frames),
        "triplets": triplets,
        "crystal": split_blocks(blocks, seed=seed),
        "crystal_blocks": {name: [members[0], len(members)] for name, members in blocks.items()},
        "always_train": always_train,
        "dropped": sorted(dropped),
    }
    check_split(split, len(frames))
    return split


def frame_indices(split: dict, name: str) -> list[int]:
    """File indices of the frames in ``test``, ``val`` or ``train_<subset>``."""
    if name in ("test", "val"):
        triplets, rest = split["triplets"][name], split["crystal"][name]
    elif name.startswith("train_") and name[6:] in split["triplets"]["train"]:
        triplets = split["triplets"]["train"][name[6:]]
        rest = split["crystal"]["train"] + split["always_train"]
    else:
        raise KeyError(name)
    return sorted([k + j for k in triplets for j in range(3)] + list(rest))


def check_split(split: dict, n_frames: int) -> None:
    """Raise AssertionError if the split leaks or does not account for every frame."""
    t, c = split["triplets"], split["crystal"]
    family = set(t["family"])
    held_out = set(t["test"]) | set(t["val"])
    assert not set(t["test"]) & set(t["val"]), "a triplet is in both test and val"
    assert not held_out & family, "a related-family triplet is held out"
    for name, members in t["train"].items():
        assert not held_out & set(members), f"train {name} shares a triplet with test or val"
        if name != "all":
            assert not family & set(members), f"train {name} contains family triplets"
    nested = sorted(t["train"].values(), key=len)
    for small, large in zip(nested[:-1], nested[1:]):
        assert set(small) < set(large), "training subsets are not nested"

    names = ["test", "val"] + [f"train_{k}" for k in t["train"]]
    sets = {name: frame_indices(split, name) for name in names}
    for name, frames in sets.items():
        assert len(frames) == len(set(frames)), f"{name} repeats a frame"
    assert not set(sets["test"]) & set(sets["val"]), "test and val share a frame"
    for name in names[2:]:
        assert not set(sets[name]) & (set(sets["test"]) | set(sets["val"])), f"{name} shares a frame with test or val"
    used = set(sets["test"]) | set(sets["val"]) | set(sets["train_all"])
    dropped = set(split["dropped"])
    assert not used & dropped, "a dropped frame is in a set"
    assert used | dropped == set(range(n_frames)), "frames unaccounted for"
    assert not set(c["test"]) & set(c["val"]) and not (set(c["test"]) | set(c["val"])) & set(c["train"])
