"""Structural and dynamical observables for periodic atomistic configurations.

Units: lengths in Å, time in ps, energy in eV, density in g/cm^3.
Structure functions take ``ase.Atoms`` (one frame or a sequence); dynamics
functions take plain arrays. Nothing here imports torch.

Conventions worth knowing before comparing numbers with other codes:

* Same-species g(r) is normalised by N(N-1), not N^2, so an ideal gas gives
  exactly 1 at any N.
* S(q) is the Faber-Ziman total structure factor, obtained by direct summation
  over the q-vectors commensurate with the periodic cell. It is not a Fourier
  transform of g(r), so it has no r_max = L/2 truncation ripple and the first
  sharp diffraction peak is not broadened by the analysis.
* MSD needs unwrapped positions at fixed cell (NVT/NVE). ASE MD does not wrap
  positions, so its trajectories qualify as written.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from ase import Atoms
from ase.data import atomic_masses
from ase.neighborlist import neighbor_list

AMU_PER_A3_TO_G_PER_CM3 = 1.66053906660
A2_PER_PS_TO_CM2_PER_S = 1.0e-4

#: Default Si-O bond cutoff (Å). Lies in the gap of g_SiO between the first
#: peak (~1.6 Å) and the second (~4 Å); always pass it explicitly in analysis
#: scripts so the choice is on record.
SI_O_CUTOFF = 2.0

#: Bound coherent neutron scattering lengths (fm), natural isotopic abundance.
#: NIST Center for Neutron Research table,
#: https://www.ncnr.nist.gov/resources/activation/scattering_table.html
#: (retrieved 2026-11-30). Sears, Neutron News 3(3), 26 (1992),
#: doi:10.1080/10448639208218770, is the classic compilation behind the
#: commonly quoted 4.1491 (Si) and 5.803 (O).
NEUTRON_B_FM = {"O": 5.8037, "Si": 4.15071}


def _as_frames(frames: Atoms | Sequence[Atoms]) -> list[Atoms]:
    return [frames] if isinstance(frames, Atoms) else list(frames)


def _symbols(atoms: Atoms) -> np.ndarray:
    return np.array(atoms.get_chemical_symbols())


def perpendicular_widths(cell: np.ndarray) -> np.ndarray:
    """Distance between opposite faces of the cell, one value per lattice vector."""
    cell = np.asarray(cell, dtype=float)
    cross = np.cross(cell[[1, 2, 0]], cell[[2, 0, 1]])
    return abs(np.linalg.det(cell)) / np.linalg.norm(cross, axis=1)


# --------------------------------------------------------------------------
# Density, g(r), coordination, bonds, angles
# --------------------------------------------------------------------------


def mass_density(atoms: Atoms) -> float:
    """Mass density in g/cm^3 from standard atomic weights (not file masses)."""
    return float(atomic_masses[atoms.numbers].sum() / atoms.get_volume() * AMU_PER_A3_TO_G_PER_CM3)


def partial_rdf(
    frames: Atoms | Sequence[Atoms], a: str, b: str, r_max: float, n_bins: int = 200
) -> tuple[np.ndarray, np.ndarray]:
    """Partial radial distribution function g_ab(r), averaged over frames.

    Each frame is normalised by its own volume, so NPT frames are handled.
    ``r_max`` may not exceed half the smallest perpendicular cell width.
    Returns bin centres and g.
    """
    frames = _as_frames(frames)
    edges = np.linspace(0.0, r_max, n_bins + 1)
    shell = 4.0 / 3.0 * np.pi * np.diff(edges**3)
    g = np.zeros(n_bins)
    for atoms in frames:
        if not atoms.pbc.all():
            raise ValueError("partial_rdf needs full periodic boundary conditions")
        half = 0.5 * perpendicular_widths(atoms.cell.array).min()
        if r_max > half:
            raise ValueError(f"r_max={r_max} exceeds half the smallest cell width ({half:.3f} Å)")
        sym = _symbols(atoms)
        n_a, n_b = int((sym == a).sum()), int((sym == b).sum())
        n_pairs = n_a * (n_a - 1) if a == b else n_a * n_b
        if n_pairs == 0:
            raise ValueError(f"no {a}-{b} pairs in frame")
        i, j, d = neighbor_list("ijd", atoms, r_max)
        keep = (sym[i] == a) & (sym[j] == b)
        hist = np.histogram(d[keep], bins=edges)[0]
        g += hist * atoms.get_volume() / (n_pairs * shell)
    return 0.5 * (edges[1:] + edges[:-1]), g / len(frames)


def neighbor_counts(atoms: Atoms, center: str, neighbor: str, cutoff: float) -> np.ndarray:
    """Number of ``neighbor`` atoms within ``cutoff`` of each ``center`` atom."""
    sym = _symbols(atoms)
    i, j = neighbor_list("ij", atoms, cutoff)
    keep = (sym[i] == center) & (sym[j] == neighbor)
    return np.bincount(i[keep], minlength=len(atoms))[sym == center]


def coordination_fractions(counts: np.ndarray) -> dict[int, float]:
    """Fraction of atoms at each coordination number, e.g. ``{4: 0.99, 5: 0.01}``."""
    values, n = np.unique(np.asarray(counts), return_counts=True)
    return {int(v): float(c) / len(counts) for v, c in zip(values, n)}


def bond_lengths(atoms: Atoms, a: str, b: str, cutoff: float) -> np.ndarray:
    """All a-b distances below ``cutoff``, each bond counted once."""
    sym = _symbols(atoms)
    i, j, d = neighbor_list("ijd", atoms, cutoff)
    keep = (sym[i] == a) & (sym[j] == b)
    if a == b:
        keep &= i < j
    return d[keep]


def bond_angles(atoms: Atoms, center: str, neighbor: str, cutoff: float) -> np.ndarray:
    """Angles neighbor-center-neighbor in degrees, each triplet counted once.

    ``bond_angles(a, "Si", "O", rc)`` gives O-Si-O; ``("O", "Si")`` gives Si-O-Si.
    """
    sym = _symbols(atoms)
    i, j, vec = neighbor_list("ijD", atoms, cutoff)
    keep = (sym[i] == center) & (sym[j] == neighbor)
    i, vec = i[keep], vec[keep]
    order = np.argsort(i, kind="stable")
    i, vec = i[order], vec[order]
    unit = vec / np.linalg.norm(vec, axis=1, keepdims=True)
    _, start, n_nb = np.unique(i, return_index=True, return_counts=True)
    out = []
    for k in np.unique(n_nb):
        if k < 2:
            continue
        idx = start[n_nb == k][:, None] + np.arange(k)[None, :]
        u = unit[idx]  # (n_centres, k, 3)
        p, q = np.triu_indices(k, 1)
        cos = np.einsum("nij,nij->ni", u[:, p], u[:, q])
        out.append(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))).ravel())
    return np.concatenate(out) if out else np.empty(0)


# --------------------------------------------------------------------------
# Structure factor
# --------------------------------------------------------------------------


def commensurate_q_vectors(cell: np.ndarray, q_max: float) -> tuple[np.ndarray, np.ndarray]:
    """All q = 2π (h, k, l) · cell^-T with 0 < |q| <= q_max, one of each ±q pair.

    Returns ``(q_vectors, hkl)``.
    """
    cell = np.asarray(cell, dtype=float)
    recip = 2.0 * np.pi * np.linalg.inv(cell).T  # rows b_i, with a_i · b_j = 2π δ_ij
    # h_i = q · a_i / 2π, hence |h_i| <= q_max |a_i| / 2π
    n_max = np.floor(q_max * np.linalg.norm(cell, axis=1) / (2.0 * np.pi)).astype(int)
    grids = np.meshgrid(
        np.arange(-n_max[0], n_max[0] + 1, dtype=np.int32),
        np.arange(-n_max[1], n_max[1] + 1, dtype=np.int32),
        np.arange(0, n_max[2] + 1, dtype=np.int32),
        indexing="ij",
    )
    hkl = np.stack([g.ravel() for g in grids], axis=1)
    h, k, l = hkl.T
    half_space = (l > 0) | ((l == 0) & (k > 0)) | ((l == 0) & (k == 0) & (h > 0))
    hkl = hkl[half_space]
    q = hkl @ recip
    keep = np.einsum("ij,ij->i", q, q) <= q_max**2
    return q[keep], hkl[keep]


def density_modes(positions: np.ndarray, q_vectors: np.ndarray, chunk: int = 2_000_000) -> np.ndarray:
    """rho(q) = sum_i exp(-i q · r_i) for each q-vector."""
    positions = np.asarray(positions, dtype=float)
    out = np.empty(len(q_vectors), dtype=complex)
    step = max(1, chunk // max(1, len(positions)))
    for s in range(0, len(q_vectors), step):
        phase = q_vectors[s : s + step] @ positions.T
        out[s : s + step] = np.exp(-1j * phase).sum(axis=1)
    return out


def faber_ziman_weights(
    concentrations: dict[str, float], b: dict[str, float]
) -> dict[tuple[str, str], float]:
    """Weights w_ab = (2 - δ_ab) c_a c_b b_a b_b / <b>^2 over unordered pairs.

    They sum to 1, so the weighted total S(q) -> 1 at large q.
    """
    species = sorted(concentrations)
    b_mean = sum(concentrations[s] * b[s] for s in species)
    weights = {}
    for m, sa in enumerate(species):
        for sb in species[m:]:
            mult = 1.0 if sa == sb else 2.0
            weights[(sa, sb)] = mult * concentrations[sa] * concentrations[sb] * b[sa] * b[sb] / b_mean**2
    return weights


@dataclass(frozen=True)
class StructureFactor:
    q: np.ndarray  #: mean |q| of the vectors in each populated bin (1/Å)
    total: np.ndarray  #: weighted Faber-Ziman total S(q)
    partials: dict[tuple[str, str], np.ndarray]  #: Faber-Ziman partials S_ab(q)
    weights: dict[tuple[str, str], float]
    n_vectors: np.ndarray  #: q-vectors per bin, summed over frames


def structure_factor(
    frames: Atoms | Sequence[Atoms],
    q_max: float,
    dq: float = 0.05,
    b: dict[str, float] | None = None,
    max_vectors_per_bin: int | None = None,
    seed: int = 0,
) -> StructureFactor:
    """Total and partial Faber-Ziman structure factors by direct summation.

    ``b`` maps species to scattering length; default is ``NEUTRON_B_FM``
    (neutron-weighted). Pass ``{s: 1.0 ...}`` for the unweighted S(q).
    ``max_vectors_per_bin`` randomly subsamples crowded |q| shells (seeded),
    which keeps large cells affordable; low-q shells are always complete.
    Frames may have different cells but must share one composition.
    """
    frames = _as_frames(frames)
    sym0 = _symbols(frames[0])
    species = sorted(set(sym0))
    n_atoms = len(sym0)
    conc = {s: float((sym0 == s).sum()) / n_atoms for s in species}
    if b is None:
        b = {s: NEUTRON_B_FM[s] for s in species}
    pairs = [(sa, sb) for m, sa in enumerate(species) for sb in species[m:]]

    n_bins = int(np.ceil(q_max / dq)) + 1
    acc = {p: np.zeros(n_bins) for p in pairs}
    count = np.zeros(n_bins)
    q_sum = np.zeros(n_bins)
    rng = np.random.default_rng(seed)

    for atoms in frames:
        sym = _symbols(atoms)
        if len(sym) != n_atoms or any((sym == s).sum() != (sym0 == s).sum() for s in species):
            raise ValueError("all frames must have the same composition")
        if not atoms.pbc.all():
            raise ValueError("structure_factor needs full periodic boundary conditions")
        q_vec, _ = commensurate_q_vectors(atoms.cell.array, q_max)
        q_norm = np.linalg.norm(q_vec, axis=1)
        bins = np.floor(q_norm / dq).astype(int)
        if max_vectors_per_bin is not None:
            order = np.lexsort((rng.random(len(bins)), bins))
            sorted_bins = bins[order]
            rank = np.arange(len(order)) - np.searchsorted(sorted_bins, sorted_bins, side="left")
            sel = order[rank < max_vectors_per_bin]
            q_vec, q_norm, bins = q_vec[sel], q_norm[sel], bins[sel]
        rho = {s: density_modes(atoms.positions[sym == s], q_vec) for s in species}
        for sa, sb in pairs:
            val = (rho[sa] * rho[sb].conj()).real / n_atoms
            acc[(sa, sb)] += np.bincount(bins, weights=val, minlength=n_bins)
        count += np.bincount(bins, minlength=n_bins)
        q_sum += np.bincount(bins, weights=q_norm, minlength=n_bins)

    used = count > 0
    weights = faber_ziman_weights(conc, b)
    partials = {}
    total = np.zeros(int(used.sum()))
    for sa, sb in pairs:
        mean = acc[(sa, sb)][used] / count[used]
        self_term = conc[sa] if sa == sb else 0.0
        partials[(sa, sb)] = 1.0 + (mean - self_term) / (conc[sa] * conc[sb])
        total += weights[(sa, sb)] * partials[(sa, sb)]
    return StructureFactor(
        q=q_sum[used] / count[used],
        total=total,
        partials=partials,
        weights=weights,
        n_vectors=count[used].astype(int),
    )


def r_factor(q_ref: np.ndarray, s_ref: np.ndarray, q: np.ndarray, s: np.ndarray) -> float:
    """R = sqrt( sum (S_ref - S)^2 / sum (S_ref - 1)^2 ) on the reference q grid.

    The model curve is linearly interpolated onto the reference points that lie
    inside its q range. Normalising by S - 1 rather than S keeps the flat
    high-q baseline from diluting the mismatch.
    """
    q_ref, s_ref = np.asarray(q_ref, float), np.asarray(s_ref, float)
    inside = (q_ref >= q[0]) & (q_ref <= q[-1])
    if not inside.any():
        raise ValueError("no overlap between reference and model q ranges")
    diff = s_ref[inside] - np.interp(q_ref[inside], q, s)
    return float(np.sqrt((diff**2).sum() / ((s_ref[inside] - 1.0) ** 2).sum()))


# --------------------------------------------------------------------------
# Dynamics: MSD, diffusion, energy drift
# --------------------------------------------------------------------------


def remove_com_drift(positions: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Subtract the centre-of-mass trajectory from unwrapped positions (T, N, 3)."""
    positions = np.asarray(positions, dtype=float)
    masses = np.asarray(masses, dtype=float)
    com = np.einsum("tnd,n->td", positions, masses) / masses.sum()
    return positions - com[:, None, :]


def msd(positions: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Mean-squared displacement vs lag, averaged over atoms and time origins.

    ``positions`` is unwrapped, shape (T, N, 3), uniformly spaced in time.
    Returns an array of length T (lag 0 .. T-1 frames). FFT algorithm, O(T log T).
    """
    x = np.asarray(positions, dtype=float)
    n_t, n_atoms, _ = x.shape
    norm = n_t - np.arange(n_t)
    total = np.zeros(n_t)
    for s in range(0, n_atoms, chunk):
        xc = x[:, s : s + chunk, :]
        # S2(m) = sum_t r(t) · r(t+m), via the autocorrelation theorem
        f = np.fft.rfft(xc, n=2 * n_t, axis=0)
        s2 = np.fft.irfft(f * f.conj(), n=2 * n_t, axis=0)[:n_t].sum(axis=2)
        # S1(m) = sum_t [ r(t)^2 + r(t+m)^2 ], by recursion
        sq = (xc**2).sum(axis=2)
        csum = np.concatenate([np.zeros((1, sq.shape[1])), np.cumsum(sq, axis=0)])
        s1 = csum[n_t - np.arange(n_t)] + (csum[n_t] - csum[np.arange(n_t)])
        total += ((s1 - 2.0 * s2) / norm[:, None]).sum(axis=1)
    return total / n_atoms


def msd_by_species(
    positions: np.ndarray, symbols: Sequence[str], masses: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """MSD per species. If ``masses`` is given, system COM drift is removed first."""
    x = np.asarray(positions, dtype=float)
    if masses is not None:
        x = remove_com_drift(x, masses)
    sym = np.asarray(symbols)
    return {str(s): msd(x[:, sym == s, :]) for s in sorted(set(sym))}


def diffusion_coefficient(t: np.ndarray, msd_values: np.ndarray, fit_range: tuple[float, float]) -> float:
    """Self-diffusion coefficient from a linear fit MSD = 6 D t + c on ``fit_range``.

    Returns D in (length unit)^2 / (time unit); Å^2/ps for the units used here
    (multiply by ``A2_PER_PS_TO_CM2_PER_S`` for cm^2/s). No finite-size
    correction is applied.
    """
    t = np.asarray(t, dtype=float)
    sel = (t >= fit_range[0]) & (t <= fit_range[1])
    if sel.sum() < 2:
        raise ValueError("fit_range selects fewer than two points")
    slope = np.polyfit(t[sel], np.asarray(msd_values)[sel], 1)[0]
    return float(slope / 6.0)


def energy_drift(t_ps: np.ndarray, total_energy_ev: np.ndarray, n_atoms: int) -> float:
    """Linear drift of the total energy in meV/atom/ps (least-squares slope)."""
    slope = np.polyfit(np.asarray(t_ps, float), np.asarray(total_energy_ev, float), 1)[0]
    return float(1000.0 * slope / n_atoms)
