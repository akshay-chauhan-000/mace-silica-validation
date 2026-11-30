"""Week-1 audit of the SiO2-GAP-22 archive.

Part 1, training set (parsed directly, independent of ASE's extxyz reader):
  config_type breakdown, stress/virial coverage, isolated atoms, which labels
  the published GAP was fitted to, the sign convention of the stress labels
  (exact test on dimers), and which frames belong to the same melt-quench run.

Part 2, the melt-quenched glasses shipped in the archive: density, Si-O
  length, coordination, bond angles and the neutron S(q) first peak, as an
  end-to-end check of mlipval.observables on real cells.

Usage:
    python -I scripts/inspect_data.py [--data-dir DIR] [--out results/week1_data_audit.json]
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np
from ase.io import read

from mlipval import observables as obs

ROOT = Path(__file__).resolve().parents[1]
KEY_VALUE = re.compile(r'(\w+)=("([^"]*)"|\S+)')
Z_OF_TYPE = {1: 8, 2: 14}  # Masses section of every shipped file: type 1 = 16 (O), type 2 = 28 (Si)
CUTOFF = obs.SI_O_CUTOFF
DISORDERED = ("liquid", "quench", "bulk_amo")
RELATED_BELOW = 1.15  # Å; sits in the empty gap of the triplet-triplet distance distribution
SQ = dict(q_max=12.0, dq=0.05)


def read_headers(path: Path) -> list[dict]:
    frames = []
    with path.open(encoding="ascii", errors="replace") as f:
        while line := f.readline():
            n = int(line)
            info = {m.group(1): m.group(3) if m.group(3) is not None else m.group(2) for m in KEY_VALUE.finditer(f.readline())}
            rows = [f.readline().split() for _ in range(n)]
            species = collections.Counter(r[0] for r in rows)
            cell = np.array(info["Lattice"].split(), float).reshape(3, 3)
            info.update(n=n, species=dict(species), volume=abs(np.linalg.det(cell)), index=len(frames))
            if n == 2:  # dimers: keep geometry and forces for the virial sign test
                info["pos"] = np.array([r[1:4] for r in rows], float)
                info["forces"] = np.array([r[4:7] for r in rows], float)
            if info["config_type"] in DISORDERED:  # fractional coordinates per species, for the similarity test
                frac = np.linalg.solve(cell.T, np.array([r[1:4] for r in rows], float).T).T
                symbols = np.array([r[0] for r in rows])
                info["frac"] = {s: frac[symbols == s] for s in ("Si", "O")}
            frames.append(info)
    return frames


def structural_distance(a: dict, b: dict) -> float:
    """Mean distance (Å) from each atom of ``a`` to the nearest same-species atom of ``b``.

    Compared in fractional coordinates, so a rescaled copy of a structure still
    reads as close. About 1.45 Å for two unrelated 192-atom silica cells, 0 for
    identical ones; independent of atom order.
    """
    nearest = []
    for s in ("Si", "O"):
        d = a["frac"][s][:, None, :] - b["frac"][s][None, :, :]
        d -= np.round(d)
        nearest.append(np.sqrt((d**2).sum(-1)).min(axis=1))
    return float(np.concatenate(nearest).mean() * 0.5 * (a["volume"] ** (1 / 3) + b["volume"] ** (1 / 3)))


def related_groups(triplets: list[list[dict]], threshold: float) -> tuple[list[list[int]], np.ndarray]:
    """Connected components of triplets whose closest pair of members is below ``threshold``."""
    n = len(triplets)
    dist = np.full((n, n), np.inf)
    for a in range(n):
        for b in range(a + 1, n):
            dist[a, b] = dist[b, a] = min(structural_distance(x, y) for x in triplets[a] for y in triplets[b])
    label = list(range(n))
    for a, b in np.argwhere(np.triu(dist < threshold, 1)):
        old, new = label[b], label[a]
        label = [new if x == old else x for x in label]
    groups = collections.defaultdict(list)
    for k, g in enumerate(label):
        groups[g].append(k)
    return sorted(groups.values(), key=len, reverse=True), dist[np.triu_indices(n, 1)]


def virial(frame: dict) -> np.ndarray:
    return np.array(frame["virials"].split(), float).reshape(3, 3)


def gap_fit_settings(xml: Path) -> dict:
    """e0 and label names recorded by gap_fit in the published potential file."""
    head = xml.read_text(encoding="ascii", errors="replace")  # 0.7 MB; the command line is at the end
    out = {"e0": {int(z): float(v) for z, v in re.findall(r'<e0 Z="(\d+)" value="([^"]+)"', head) if float(v) != 0.0}}
    for key in ("energy_parameter_name", "force_parameter_name", "virial_parameter_name"):
        out[key] = sorted(set(re.findall(rf"{key}=(\S+)", head)))
    return out


def audit_training_set(path: Path, gap_xml: Path) -> dict:
    frames = read_headers(path)
    out = {"frames": len(frames), "atoms": sum(f["n"] for f in frames)}
    print(f"\n== training set: {path.name} ==")
    print(f"frames {out['frames']}, atoms {out['atoms']}")

    table = collections.defaultdict(lambda: collections.Counter())
    for f in frames:
        row = table[f["config_type"]]
        row["frames"] += 1
        row["atoms"] += f["n"]
        row["stress"] += "stress" in f
        row["virials"] += "virials" in f
        row["non_SiO2"] += f["species"].get("O", 0) != 2 * f["species"].get("Si", 0)
    print(f"\n{'config_type':12s} {'frames':>6s} {'atoms':>7s} {'stress':>6s} {'virials':>7s} {'non-SiO2':>8s}")
    for name, row in sorted(table.items(), key=lambda kv: -kv[1]["frames"]):
        print(f"{name:12s} {row['frames']:6d} {row['atoms']:7d} {row['stress']:6d} {row['virials']:7d} {row['non_SiO2']:8d}")
    out["config_type"] = {k: dict(v) for k, v in table.items()}

    missing = collections.Counter(
        (f["config_type"], f.get("sub_simulation_type"), f.get("simulation_state")) for f in frames if "stress" not in f
    )
    print("\nframes without a stress key (all have virials):")
    for key, n in missing.items():
        print(f"  {n:4d}  {key}")
    out["no_stress_key"] = {"/".join(map(str, k)): n for k, n in missing.items()}

    rel = max(
        np.abs(np.array(f["stress"].split(), float) - np.array(f["virials"].split(), float) / f["volume"]).max()
        / np.abs(np.array(f["stress"].split(), float)).max()
        for f in frames
        if "stress" in f
    )
    print(f"\nstress vs virials/V, max relative difference: {rel:.1e}  (so stress = +virials/V)")

    print("\nisolated atoms:")
    out["isolated_atoms"] = {}
    for f in frames:
        if f["n"] == 1:
            (symbol,) = f["species"]
            print(f"  {symbol:2s}  energy {f['energy']} eV   free_energy {f['free_energy']} eV   cell volume {f['volume']:.0f} Å^3")
            out["isolated_atoms"][symbol] = {"energy": float(f["energy"]), "free_energy": float(f["free_energy"])}
    differ = sum(f["energy"] != f["free_energy"] for f in frames)
    print(f"frames where energy != free_energy: {differ} of {len(frames)}")
    out["energy_ne_free_energy"] = differ

    gap = gap_fit_settings(gap_xml)
    print()
    print(f"published GAP ({gap_xml.name}): e0 {gap['e0']}, energy label {gap['energy_parameter_name']}, "
          f"virial label {gap['virial_parameter_name']}")
    out["gap_fit"] = gap

    # Sign of the stress labels. For an isolated dimer the strain derivative is
    # exact: dE/dε = -sum_i r_i ⊗ f_i, so tr(dE/dε) = -(r_2 - r_1) · f_2.
    # ASE and MACE define stress = +(1/V) dE/dε, and MACE virials = -dE/dε.
    print()
    print("stress sign, dimers: slope of tr(virials) against tr(dE/dε) = -r·f   (+1: virials = +dE/dε)")
    out["dimer_virial_slope"] = {}
    for kind in ("Si-Si", "Si-O", "O-O"):
        dimers = [f for f in frames if f["n"] == 2 and f.get("sub_simulation_type") == kind]
        de = np.array([-(f["pos"][1] - f["pos"][0]) @ f["forces"][1] for f in dimers])
        tr = np.array([np.trace(virial(f)) for f in dimers])
        bad = np.abs(tr - de) > 0.5
        slope = np.polyfit(de[~bad], tr[~bad], 1)[0]
        print(f"  {kind:5s}  n={len(dimers):2d}  slope {slope:+.4f}   frames off by > 0.5 eV (excluded from the fit): {int(bad.sum())}")
        out["dimer_virial_slope"][kind] = {"slope": float(slope), "inconsistent_frames": int(bad.sum())}

    # Same question on the bulk: pressure falls as volume grows, so a positive
    # correlation of tr(virials)/3V with V means virials/V = -P, the ASE stress sign.
    corr = []
    groups = collections.defaultdict(list)
    for f in frames:
        if f["config_type"] == "bulk_cryst":
            groups[(f.get("sub_simulation_type"), f.get("simulation_state"))].append(f)
    for group in groups.values():
        v = np.array([f["volume"] / f["n"] for f in group])
        p = np.array([np.trace(virial(f)) / (3 * f["volume"]) for f in group])
        corr.append(np.corrcoef(v, p)[0, 1])
    print(f"stress sign, bulk: corr(tr(virials)/3V, V) over {len(corr)} crystal families: min {min(corr):+.2f}, median {np.median(corr):+.2f}")
    out["bulk_virial_volume_corr"] = {"min": float(min(corr)), "median": float(np.median(corr))}

    # Melt-quench runs: liquid, quench and bulk_amo frames sit in the file as
    # consecutive triplets in one cell. A frame-level split would put snapshots
    # of the same run on both sides of the train/test boundary. Some triplets are
    # also related to each other, which the structural distance picks up.
    triplets = [
        frames[k : k + 3]
        for k in range(len(frames) - 2)
        if tuple(f["config_type"] for f in frames[k : k + 3]) == DISORDERED and len({f["Lattice"] for f in frames[k : k + 3]}) == 1
    ]
    disordered = [f for f in frames if f["config_type"] in DISORDERED]
    density = lambda f: f["n"] / 3 * 60.084 * obs.AMU_PER_A3_TO_G_PER_CM3 / f["volume"]  # noqa: E731
    rho = [density(f) for f in disordered]
    print()
    print(f"melt-quench runs: {len(triplets)} consecutive (liquid, quench, bulk_amo) triplets sharing one cell, "
          f"covering {3 * len(triplets)} of {len(disordered)} disordered frames")
    print(f"disordered cells: {len({f['Lattice'] for f in disordered})} distinct, density {min(rho):.2f} to {max(rho):.2f} g/cm^3")
    within = [structural_distance(t[1], t[2]) for t in triplets]
    print(f"structural distance, quench -> bulk_amo inside a triplet: median {np.median(within):.2f} Å")

    groups, pair_dist = related_groups(triplets, RELATED_BELOW)
    gap = (pair_dist[pair_dist < RELATED_BELOW].max(), pair_dist[pair_dist >= RELATED_BELOW].min())
    print(f"structural distance between triplets: {int((pair_dist < RELATED_BELOW).sum())} pairs below {RELATED_BELOW} Å "
          f"(largest {gap[0]:.2f}), the rest above (smallest {gap[1]:.2f}, median {np.median(pair_dist[pair_dist >= RELATED_BELOW]):.2f})")
    sizes = collections.Counter(len(g) for g in groups)
    print(f"groups of related triplets, size: count = {dict(sorted(sizes.items()))}")
    out["melt_quench"] = {"triplets": len(triplets), "group_sizes": {str(k): v for k, v in sorted(sizes.items())}, "related_groups": []}
    for g in groups:
        if len(g) > 1:
            rho_g = [density(triplets[k][0]) for k in g]
            print(f"  group of {len(g)} triplets ({3 * len(g)} frames): density {min(rho_g):.2f} to {max(rho_g):.2f} g/cm^3")
            # first frame index (0-based, file order) of every triplet in the group
            out["melt_quench"]["related_groups"].append([triplets[k][0]["index"] for k in g])
    return out


def describe_glass(path: Path, reference: obs.StructureFactor | None) -> tuple[dict, obs.StructureFactor]:
    """Observables of one glass. ``reference`` is the S(q) of the large cell made with the same potential."""
    atoms = read(path, format="lammps-data", Z_of_type=Z_OF_TYPE)
    si = obs.neighbor_counts(atoms, "Si", "O", CUTOFF)
    o = obs.neighbor_counts(atoms, "O", "Si", CUTOFF)
    r, g = obs.partial_rdf(atoms, "Si", "O", r_max=3.0, n_bins=150)
    row = {
        "n_atoms": len(atoms),
        "density": obs.mass_density(atoms),
        "si_o": float(obs.bond_lengths(atoms, "Si", "O", CUTOFF).mean()),
        "si4": float((si == 4).mean()),
        "o2": float((o == 2).mean()),
        "o_si_o": float(obs.bond_angles(atoms, "Si", "O", CUTOFF).mean()),
        "si_o_si": float(obs.bond_angles(atoms, "O", "Si", CUTOFF).mean()),
        # g_SiO inside the window around the cutoff: zero means the cutoff sits in a clean gap
        "g_sio_gap_max": float(g[(r > CUTOFF - 0.1) & (r < CUTOFF + 0.2)].max()),
    }
    if reference is None:
        sf = obs.structure_factor(atoms, **SQ, max_vectors_per_bin=300)
        low = (sf.q > 1.0) & (sf.q < 2.2)
        peak = np.argmax(np.where(low, sf.total, -np.inf))
        row.update(fsdp_q=float(sf.q[peak]), fsdp_s=float(sf.total[peak]))
    else:
        # R-factor of a 192-atom replica against the 5184-atom glass of the same
        # potential: the scatter the headline S(q) metric has at this cell size.
        sf = obs.structure_factor(atoms, **SQ)
        row["r_vs_large"] = obs.r_factor(reference.q, reference.total, sf.q, sf.total)
    return row, sf


def audit_glasses(root: Path) -> dict:
    out = {}
    large_sf = {}
    print(f"\n== shipped melt-quenched glasses (Si-O cutoff {CUTOFF} Å; S(q) to {SQ['q_max']} 1/Å in bins of {SQ['dq']}) ==")
    print(f"{'structure':22s} {'N':>5s} {'rho':>6s} {'Si-O':>6s} {'Si4':>6s} {'O2':>6s} {'O-Si-O':>7s} {'Si-O-Si':>8s} {'gap':>5s} {'q_FSDP':>7s} {'S_FSDP':>7s} {'R vs large':>10s}")
    for path in sorted(root.glob("large/*.data")) + sorted(root.glob("small/*/*.data")):
        large = path.parent.name == "large"
        key = path.stem if large else path.parent.name.lower()
        row, sf = describe_glass(path, None if large else large_sf[key])
        if large:
            large_sf[key] = sf
        name = str(path.relative_to(root)).replace("\\", "/").removesuffix(".data")
        out[name] = row
        sq = f"{row['fsdp_q']:7.2f} {row['fsdp_s']:7.2f}" if large else f"{'':15s} {row['r_vs_large']:10.3f}"
        print(
            f"{name:22s} {row['n_atoms']:5d} {row['density']:6.3f} {row['si_o']:6.3f} {row['si4']:6.3f} {row['o2']:6.3f} "
            f"{row['o_si_o']:7.2f} {row['si_o_si']:8.2f} {row['g_sio_gap_max']:5.2f} {sq}"
        )
    for key in sorted(large_sf):
        rows = [v for k, v in out.items() if k.lower().startswith(f"small/{key}/")]
        r = [v["r_vs_large"] for v in rows]
        rho = [v["density"] for v in rows]
        print(f"  {key:10s} five 192-atom replicas: density {np.mean(rho):.3f} ± {np.std(rho, ddof=1):.3f} g/cm^3, R vs large {np.mean(r):.3f} ± {np.std(r, ddof=1):.3f}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "sio2_gap22" / "sio2_potential_data")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "week1_data_audit.json")
    args = ap.parse_args()
    summary = {
        "training_set": audit_training_set(
            args.data_dir / "database" / "dataset.scan.2.xyz", args.data_dir / "potential" / "silica_gap.xml"
        ),
        "glasses": audit_glasses(args.data_dir / "amorphous"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
