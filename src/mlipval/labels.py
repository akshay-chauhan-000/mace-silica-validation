"""Read the SiO2-GAP-22 training file and rewrite its labels for MACE.

The raw file is parsed directly rather than through ASE's extxyz reader, which
moves ``energy``/``forces``/``stress`` into a calculator and would have to deal
with a per-atom column that is also called ``stress`` in 210 frames.

Conventions written out (see the README audit section for the evidence):

* ``REF_energy`` = ``free_energy`` (what the published GAP was fitted to).
* ``REF_forces`` = ``forces``.
* ``REF_stress`` = ``stress`` where present, else ``virials / V``; both are
  +(1/V) dE/dε, the ASE and MACE sign. Written for bulk frames only, so cluster
  frames carry no stress label.
* The two single-atom frames get ``config_type=IsolatedAtom``.
* The raw ``energy``, ``stress`` and ``virials`` keys are not copied, so no
  reader can pick up the wrong-sign virials by default.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase import Atoms

KEY_VALUE = re.compile(r'(\w+)=("([^"]*)"|\S+)')
DISORDERED = ("liquid", "quench", "bulk_amo")
BULK = ("bulk_cryst",) + DISORDERED
SIO2_AMU = 60.084
AMU_PER_A3_TO_G_PER_CM3 = 1.66053906660
STRESS_RTOL = 1e-6
DIMER_VIRIAL_TOL = 0.5  # eV; the consistent dimers agree to < 0.01 eV, the bad ones are off by > 0.5


@dataclass
class Frame:
    index: int  # 0-based position in the raw file
    symbols: list[str]
    positions: np.ndarray
    forces: np.ndarray
    cell: np.ndarray
    pbc: tuple[bool, bool, bool]
    info: dict[str, str]

    @property
    def config_type(self) -> str:
        return self.info["config_type"]

    @property
    def volume(self) -> float:
        return float(abs(np.linalg.det(self.cell)))

    @property
    def density(self) -> float:
        """Mass density in g/cm³, for SiO2 stoichiometry."""
        return len(self.symbols) / 3 * SIO2_AMU * AMU_PER_A3_TO_G_PER_CM3 / self.volume

    def matrix(self, key: str) -> np.ndarray | None:
        return np.array(self.info[key].split(), float).reshape(3, 3) if key in self.info else None


def read_raw(path: Path) -> list[Frame]:
    frames = []
    with Path(path).open(encoding="ascii") as f:
        while line := f.readline():
            n = int(line)
            info = {m.group(1): m.group(3) if m.group(3) is not None else m.group(2) for m in KEY_VALUE.finditer(f.readline())}
            if not info["Properties"].startswith("species:S:1:pos:R:3:forces:R:3"):
                raise ValueError(f"frame {len(frames)}: unexpected Properties {info['Properties']!r}")
            rows = [f.readline().split() for _ in range(n)]
            frames.append(
                Frame(
                    index=len(frames),
                    symbols=[r[0] for r in rows],
                    positions=np.array([r[1:4] for r in rows], float),
                    forces=np.array([r[4:7] for r in rows], float),
                    cell=np.array(info["Lattice"].split(), float).reshape(3, 3),
                    pbc=tuple(x == "T" for x in info["pbc"].split()),
                    info=info,
                )
            )
    return frames


def reference_stress(frame: Frame) -> np.ndarray:
    """+(1/V) dE/dε in eV/Å³: the file's ``stress`` if present, else ``virials / V``.

    Raises if a frame has both and they disagree, so the fallback formula is
    checked on every frame where it can be.
    """
    from_virials = frame.matrix("virials") / frame.volume
    stress = frame.matrix("stress")
    if stress is None:
        return from_virials
    if not np.allclose(stress, from_virials, rtol=STRESS_RTOL, atol=STRESS_RTOL * np.abs(stress).max()):
        raise ValueError(f"frame {frame.index}: stress and virials/V disagree")
    return stress


def dimer_virial_mismatch(frame: Frame) -> float:
    """|tr(virials) - tr(dE/dε)| in eV for a dimer, where tr(dE/dε) = -(r2 - r1)·f2 exactly."""
    if len(frame.symbols) != 2:
        raise ValueError("not a dimer")
    exact = -(frame.positions[1] - frame.positions[0]) @ frame.forces[1]
    return float(abs(np.trace(frame.matrix("virials")) - exact))


def inconsistent_dimers(frames: list[Frame]) -> list[int]:
    """Indices of dimers whose virials do not follow from their forces."""
    return [f.index for f in frames if len(f.symbols) == 2 and dimer_virial_mismatch(f) > DIMER_VIRIAL_TOL]


def to_mace(frame: Frame) -> Atoms:
    atoms = Atoms(symbols=frame.symbols, positions=frame.positions, cell=frame.cell, pbc=frame.pbc)
    atoms.arrays["REF_forces"] = frame.forces
    atoms.info["REF_energy"] = float(frame.info["free_energy"])
    atoms.info["config_type"] = "IsolatedAtom" if len(frame.symbols) == 1 else frame.config_type
    if frame.config_type in BULK:
        # nine plain numbers, like the raw file; the tensor is symmetric, so order does not matter
        atoms.info["REF_stress"] = reference_stress(frame).ravel()
    for key in ("sub_simulation_type", "simulation_state"):
        if key in frame.info:
            atoms.info[key] = frame.info[key]
    atoms.info["source_index"] = frame.index
    return atoms
