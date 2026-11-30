"""The consistency checks themselves, exercised on ASE's Lennard-Jones.

A deliberately broken calculator shows each check can fail.
"""

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.lj import LennardJones

from mlipval import checks


def lj():
    return LennardJones(sigma=3.4, epsilon=0.0104, rc=8.5, smooth=True)


@pytest.fixture
def argon():
    atoms = bulk("Ar", "fcc", a=5.3, cubic=True).repeat(3)
    atoms.rattle(stdev=0.15, seed=1)
    # triclinic, so that off-diagonal stress components are non-trivial
    atoms.set_cell(atoms.cell.array @ (np.eye(3) + [[0, 0.03, 0], [0, 0, -0.02], [0.01, 0, 0]]), scale_atoms=True)
    atoms.calc = lj()
    return atoms


class Broken(Calculator):
    """LJ with forces and stress scaled by 1.02, plus an orientation-dependent energy."""

    implemented_properties = ["energy", "forces", "stress"]

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        ref = atoms.copy()
        ref.calc = lj()
        tilt = 1e-3 * np.abs(atoms.positions[0] - atoms.positions[1])[0]
        self.results = {
            "energy": ref.get_potential_energy() + tilt,
            "forces": 1.02 * ref.get_forces(),
            "stress": 1.02 * ref.get_stress(),
        }


def test_fd_forces(argon):
    assert np.abs(argon.get_forces()).max() > 1e-2
    assert checks.fd_force_error(argon, n_atoms=10) < 1e-7


def test_fd_stress(argon):
    stress = argon.get_stress()
    assert np.abs(stress).min() > 1e-6  # all six components are exercised
    assert checks.fd_stress_error(argon) < 1e-8


def test_rotation_and_translation(argon):
    rot = checks.random_rotation(3)
    assert rot @ rot.T == pytest.approx(np.eye(3), abs=1e-12)
    assert np.linalg.det(rot) == pytest.approx(1.0)
    assert max(checks.rotation_error(argon, seed=3)) < 1e-9
    assert max(checks.translation_error(argon, seed=3)) < 1e-9


def test_checks_detect_a_broken_calculator(argon):
    argon.calc = Broken()
    assert checks.fd_force_error(argon, n_atoms=10) > 1e-4
    assert checks.fd_stress_error(argon) > 1e-6
    assert checks.rotation_error(argon, seed=3)[0] > 1e-6
