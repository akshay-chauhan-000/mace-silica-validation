"""Relabel SiO2-GAP-22 for MACE and write the frozen train/val/test files.

Reads the raw training file and the related-triplet family found by
scripts/inspect_data.py, builds the split (mlipval.splits), compares it with
the frozen configs/split_v1.json, and writes data/processed/*.xyz.

Usage:
    python -I scripts/prepare_data.py            # fails if the split differs from the frozen one
    python -I scripts/prepare_data.py --freeze   # write configs/split_v1.json (first time only)
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

from ase.io import read, write

from mlipval import labels, splits

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "sio2_gap22" / "sio2_potential_data" / "database" / "dataset.scan.2.xyz"
SETS = ("test", "val", "train_n10", "train_n40", "train_all")


def build(raw: Path, audit: Path, seed: int = 0) -> tuple[list[labels.Frame], dict]:
    frames = labels.read_raw(raw)
    (family,) = json.loads(audit.read_text(encoding="utf-8"))["training_set"]["melt_quench"]["related_groups"]
    split = splits.build_split(frames, family, labels.inconsistent_dimers(frames), seed=seed)
    split = {"source": raw.name, "source_md5": hashlib.md5(raw.read_bytes()).hexdigest(), **split}
    return frames, split


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--audit", type=Path, default=ROOT / "results" / "week1_data_audit.json")
    ap.add_argument("--split", type=Path, default=ROOT / "configs" / "split_v1.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--freeze", action="store_true", help="write the split file instead of checking against it")
    args = ap.parse_args()

    frames, split = build(args.raw, args.audit)
    if args.freeze:
        if args.split.exists():
            raise SystemExit(f"{args.split} exists; delete it by hand to refreeze")
        args.split.write_text(json.dumps(split, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
        print(f"froze {args.split}")
    elif json.loads(args.split.read_text(encoding="utf-8")) != split:
        raise SystemExit(f"regenerated split differs from {args.split}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{'set':10s} {'frames':>6s} {'atoms':>7s} {'stress':>6s}  config_type")
    for name in SETS:
        atoms = [labels.to_mace(frames[i]) for i in splits.frame_indices(split, name)]
        path = args.out_dir / f"{name}.xyz"
        write(path, atoms, format="extxyz")

        back = read(path, index=":", format="extxyz")  # what a reader actually gets
        assert len(back) == len(atoms)
        for a in back:
            assert "REF_energy" in a.info and "REF_forces" in a.arrays and a.calc is None, a.info["source_index"]
            assert not {"energy", "free_energy", "stress", "virials"} & set(a.info)
            assert ("REF_stress" in a.info) == (a.info["config_type"] in labels.BULK)
        kinds = collections.Counter(a.info["config_type"] for a in back)
        print(f"{name:10s} {len(back):6d} {sum(map(len, back)):7d} {sum('REF_stress' in a.info for a in back):6d}  {dict(sorted(kinds.items()))}")


if __name__ == "__main__":
    main()
