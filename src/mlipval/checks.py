"""Calculator-agnostic consistency checks: F = -dE/dR, stress = (1/V) dE/dε,
rotation and translation invariance.

Every function takes an ``ase.Atoms`` with a calculator attached and returns
the worst-case error, so the same code runs on ASE's LennardJones in CI and on
each trained MACE model later.
"""

from __future__ import annotations

import numpy as np
from ase import Atoms

_VOIGT = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]


def _with_calc(atoms: Atoms) -> Atoms:
    copy = atoms.copy()
    copy.calc = atoms.calc
    return copy


def fd_force_error(atoms: Atoms, h: float = 1e-4, n_atoms: int | None = None, seed: int = 0) -> float:
    """Max |F_calc - F_fd| (eV/Å) by central differences with step ``h`` (Å).

    Checks ``n_atoms`` randomly chosen atoms (all if None), three directions each.
    """
    forces = atoms.get_forces()
    index = np.arange(len(atoms))
    if n_atoms is not None and n_atoms < len(atoms):
        index = np.random.default_rng(seed).choice(len(atoms), n_atoms, replace=False)
    work = _with_calc(atoms)
    worst = 0.0
    for i in index:
        for d in range(3):
            energy = []
            for sign in (+1, -1):
                pos = atoms.positions.copy()
                pos[i, d] += sign * h
                work.positions = pos
                energy.append(work.get_potential_energy())
            fd = -(energy[0] - energy[1]) / (2.0 * h)
            worst = max(worst, abs(fd - forces[i, d]))
    return worst


def fd_stress_error(atoms: Atoms, eps: float = 1e-5) -> float:
    """Max |σ_calc - σ_fd| (eV/Å^3) over the six Voigt components.

    σ_ij = (1/V) dE/dε_ij (ASE sign convention), from symmetric strains ±eps
    applied to cell and positions together.
    """
    stress = atoms.get_stress(voigt=True)
    volume = atoms.get_volume()
    work = _with_calc(atoms)
    worst = 0.0
    for n, (i, j) in enumerate(_VOIGT):
        energy = []
        for sign in (+1, -1):
            strain = np.eye(3)
            if i == j:
                strain[i, i] += sign * eps
            else:
                strain[i, j] += 0.5 * sign * eps
                strain[j, i] += 0.5 * sign * eps
            work.set_cell(atoms.cell.array @ strain, scale_atoms=False)
            work.positions = atoms.positions @ strain
            energy.append(work.get_potential_energy())
        fd = (energy[0] - energy[1]) / (2.0 * eps * volume)
        worst = max(worst, abs(fd - stress[n]))
    return worst


def random_rotation(seed: int = 0) -> np.ndarray:
    """A proper rotation matrix (det = +1) drawn uniformly at random."""
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def rotation_error(atoms: Atoms, seed: int = 0) -> tuple[float, float]:
    """(|ΔE|, max |ΔF|) after rotating cell and positions together.

    Forces must rotate with the frame: F' = F R^T.
    """
    rot = random_rotation(seed)
    energy, forces = atoms.get_potential_energy(), atoms.get_forces()
    work = _with_calc(atoms)
    work.set_cell(atoms.cell.array @ rot.T, scale_atoms=False)
    work.positions = atoms.positions @ rot.T
    d_e = abs(work.get_potential_energy() - energy)
    d_f = np.abs(work.get_forces() - forces @ rot.T).max()
    return float(d_e), float(d_f)


def translation_error(atoms: Atoms, seed: int = 0) -> tuple[float, float]:
    """(|ΔE|, max |ΔF|) after a random rigid translation of all atoms."""
    shift = np.random.default_rng(seed).uniform(-1.0, 1.0, size=3) * atoms.cell.lengths().max()
    energy, forces = atoms.get_potential_energy(), atoms.get_forces()
    work = _with_calc(atoms)
    work.positions = atoms.positions + shift
    d_e = abs(work.get_potential_energy() - energy)
    d_f = np.abs(work.get_forces() - forces).max()
    return float(d_e), float(d_f)
