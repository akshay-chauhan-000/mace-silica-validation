"""Stress-sign check: REF_stress labels vs zero-shot MACE-MP-0 on crystal frames.

The labels (SCAN) and MACE-MP-0 (PBE) differ in magnitude but must agree in
sign. A strongly positive correlation means REF_stress follows the ASE/MACE
convention sigma = (1/V) dE/d(eps); a negative one means the sign is flipped.
Stishovite is included because its REF_stress was built from +virials/V.

Usage:
    python -I scripts/check_stress_sign.py            # needs mace-torch; CPU is enough
    python -I scripts/check_stress_sign.py --per 5 --min-corr 0.9
"""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from ase.io import iread

ROOT = Path(__file__).resolve().parents[1]
EV_A3_TO_GPA = 160.21766208
POLYMORPHS = ("stishovite", "low_quartz", "coesite", "low_cristobalite")


def pressure_gpa(stress: np.ndarray) -> np.ndarray:
    """P = -tr(sigma)/3 for an array of 3x3 stresses in eV/A^3."""
    return -np.trace(stress, axis1=1, axis2=2) / 3 * EV_A3_TO_GPA


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--file", type=Path, default=ROOT / "data" / "processed" / "train_n10.xyz")
    ap.add_argument("--per", type=int, default=5, help="frames per polymorph")
    ap.add_argument("--model", default="small")
    ap.add_argument("--min-corr", type=float, default=0.9)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "stress_sign_check.json")
    args = ap.parse_args()

    from mace.calculators import mace_mp

    picked: dict[str, list] = {p: [] for p in POLYMORPHS}
    for atoms in iread(str(args.file), ":"):
        t = atoms.info.get("sub_simulation_type")
        if t in picked and len(picked[t]) < args.per:
            picked[t].append(atoms)
        if all(len(v) == args.per for v in picked.values()):
            break
    missing = [p for p, v in picked.items() if len(v) < args.per]
    if missing:
        raise SystemExit(f"not enough frames for {missing} in {args.file}")

    calc = mace_mp(model=args.model, device="cpu", default_dtype="float64")
    report: dict = {"file": args.file.name, "model": f"MACE-MP-0 {args.model}",
                    "mace_torch": version("mace-torch"), "torch": version("torch"), "polymorphs": {}}
    all_ref, all_pred = [], []
    for name, frames in picked.items():
        ref = np.array([np.asarray(a.info["REF_stress"], float).reshape(3, 3) for a in frames])
        pred = []
        for a in frames:
            b = a.copy()
            b.calc = calc
            pred.append(b.get_stress(voigt=False))
        pred = np.array(pred)
        corr = float(np.corrcoef(ref.ravel(), pred.ravel())[0, 1])
        report["polymorphs"][name] = {
            "corr": round(corr, 4),
            "P_label_GPa": np.round(pressure_gpa(ref), 2).tolist(),
            "P_mace_GPa": np.round(pressure_gpa(pred), 2).tolist(),
        }
        print(f"{name:18s} corr={corr:+.3f}  P_label={report['polymorphs'][name]['P_label_GPa']}  "
              f"P_mace={report['polymorphs'][name]['P_mace_GPa']}")
        all_ref.append(ref.ravel())
        all_pred.append(pred.ravel())
    corr_all = float(np.corrcoef(np.concatenate(all_ref), np.concatenate(all_pred))[0, 1])
    report["corr_all"] = round(corr_all, 4)
    report["pass"] = corr_all >= args.min_corr
    print(f"ALL {sum(len(v) for v in picked.values())} frames: corr={corr_all:+.3f}  "
          f"({'PASS' if report['pass'] else 'FAIL'}, threshold {args.min_corr})")
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
