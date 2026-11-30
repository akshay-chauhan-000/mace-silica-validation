import numpy as np
import pytest
from ase import Atoms
from ase.spacegroup import crystal

from mlipval import observables as obs

A_CRISTOBALITE = 7.16  # Å, ideal Fd-3m beta-cristobalite
TETRAHEDRAL = np.degrees(np.arccos(-1.0 / 3.0))

CUBIC = 10.0 * np.eye(3)
TRICLINIC = np.array([[10.0, 0.0, 0.0], [3.0, 11.0, 0.0], [-2.0, 1.5, 12.0]])


def ideal_gas(rng, cell, symbols):
    frac = rng.random((len(symbols), 3))
    return Atoms(symbols, positions=frac @ cell, cell=cell, pbc=True)


@pytest.fixture(scope="module")
def cristobalite():
    """Ideal beta-cristobalite: Si on 8a, O on 16c of Fd-3m (origin choice 1)."""
    atoms = crystal(
        ["Si", "O"],
        [(0.0, 0.0, 0.0), (0.125, 0.125, 0.125)],
        spacegroup=227,
        setting=1,
        cellpar=[A_CRISTOBALITE] * 3 + [90.0] * 3,
    )
    assert atoms.get_chemical_symbols().count("Si") == 8
    assert atoms.get_chemical_symbols().count("O") == 16
    return atoms.repeat(2)


# ---------------------------------------------------------------- g(r)


@pytest.mark.parametrize("cell", [CUBIC, TRICLINIC], ids=["cubic", "triclinic"])
@pytest.mark.parametrize("pair", [("Si", "Si"), ("Si", "O")])
def test_rdf_ideal_gas_is_one_at_small_n(cell, pair):
    # 12 atoms of each species: an N^2 normalisation would read 1 - 1/12 = 0.917
    # for the like pair, far outside the tolerance.
    rng = np.random.default_rng(1)
    frames = [ideal_gas(rng, cell, ["Si"] * 12 + ["O"] * 12) for _ in range(600)]
    r, g = obs.partial_rdf(frames, *pair, r_max=4.5, n_bins=30)
    shell = r**2
    assert np.average(g, weights=shell) == pytest.approx(1.0, abs=0.015)
    assert np.abs(g[r > 2.0] - 1.0).max() < 0.15


def test_rdf_rejects_rmax_beyond_half_box():
    atoms = ideal_gas(np.random.default_rng(0), TRICLINIC, ["Si"] * 10)
    with pytest.raises(ValueError, match="half the smallest cell width"):
        obs.partial_rdf(atoms, "Si", "Si", r_max=5.2)


def test_rdf_integrates_to_coordination_number(cristobalite):
    n_bins, r_max = 400, 4.0
    edges = np.linspace(0.0, r_max, n_bins + 1)
    shell = 4.0 / 3.0 * np.pi * np.diff(edges**3)
    volume = cristobalite.get_volume()
    n_si = cristobalite.get_chemical_symbols().count("Si")
    n_o = 2 * n_si

    r, g = obs.partial_rdf(cristobalite, "Si", "O", r_max, n_bins)
    first = r < 2.0
    assert (g[first] * shell[first]).sum() * n_o / volume == pytest.approx(4.0)
    assert r[np.argmax(g)] == pytest.approx(A_CRISTOBALITE * np.sqrt(3) / 8, abs=r_max / n_bins)

    # Si-Si: four neighbours at a*sqrt(3)/4 = 3.10 Å; next shell is at 5.06 Å
    r, g = obs.partial_rdf(cristobalite, "Si", "Si", r_max, n_bins)
    assert (g * shell).sum() * (n_si - 1) / volume == pytest.approx(4.0)


# ---------------------------------------------------------------- crystal


def test_cristobalite_coordination(cristobalite):
    si = obs.neighbor_counts(cristobalite, "Si", "O", obs.SI_O_CUTOFF)
    o = obs.neighbor_counts(cristobalite, "O", "Si", obs.SI_O_CUTOFF)
    assert len(si) == 64 and len(o) == 128
    assert obs.coordination_fractions(si) == {4: 1.0}
    assert obs.coordination_fractions(o) == {2: 1.0}


def test_cristobalite_bonds_and_angles(cristobalite):
    bonds = obs.bond_lengths(cristobalite, "Si", "O", obs.SI_O_CUTOFF)
    assert len(bonds) == 64 * 4
    assert bonds == pytest.approx(A_CRISTOBALITE * np.sqrt(3) / 8)

    o_si_o = obs.bond_angles(cristobalite, "Si", "O", obs.SI_O_CUTOFF)
    assert len(o_si_o) == 64 * 6
    assert o_si_o == pytest.approx(TETRAHEDRAL)

    si_o_si = obs.bond_angles(cristobalite, "O", "Si", obs.SI_O_CUTOFF)
    assert len(si_o_si) == 128
    assert si_o_si == pytest.approx(180.0, abs=1e-4)


def test_like_pair_bonds_counted_once():
    atoms = Atoms("Si2", positions=[[0, 0, 0], [1.5, 0, 0]], cell=CUBIC, pbc=True)
    assert obs.bond_lengths(atoms, "Si", "Si", 2.0) == pytest.approx([1.5])


def test_density(cristobalite):
    expected = 8 * (28.085 + 2 * 15.999) * obs.AMU_PER_A3_TO_G_PER_CM3 / A_CRISTOBALITE**3
    assert obs.mass_density(cristobalite) == pytest.approx(expected, rel=1e-4)
    assert 2.1 < expected < 2.25


# ---------------------------------------------------------------- S(q)


def test_q_vectors_are_commensurate_and_unique():
    q, hkl = obs.commensurate_q_vectors(TRICLINIC, q_max=3.0)
    assert np.allclose(q @ TRICLINIC.T / (2 * np.pi), hkl, atol=1e-9)
    norm = np.linalg.norm(q, axis=1)
    assert norm.min() > 0 and norm.max() <= 3.0
    both = np.vstack([hkl, -hkl])
    assert len(np.unique(both, axis=0)) == 2 * len(hkl)  # one of each ±q pair
    # half of the reciprocal-lattice points in the sphere, minus the origin
    expected = 0.5 * (4 / 3 * np.pi * 3.0**3) * abs(np.linalg.det(TRICLINIC)) / (2 * np.pi) ** 3
    assert len(q) == pytest.approx(expected, rel=0.05)


def test_simple_cubic_bragg_peaks():
    n, a = 4, 2.0
    grid = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
    q, hkl = obs.commensurate_q_vectors(n * a * np.eye(3), q_max=2 * np.pi / a * 1.8)
    s = np.abs(obs.density_modes(a * grid, q)) ** 2 / len(grid)
    bragg = (hkl % n == 0).all(axis=1)
    assert bragg.sum() >= 3 + 6  # {100} and {110}, half space
    assert s[bragg] == pytest.approx(n**3)
    assert s[~bragg] == pytest.approx(0.0, abs=1e-9)


def test_neutron_weights_sum_to_one():
    w = obs.faber_ziman_weights({"Si": 1 / 3, "O": 2 / 3}, obs.NEUTRON_B_FM)
    assert set(w) == {("O", "O"), ("O", "Si"), ("Si", "Si")}
    assert sum(w.values()) == pytest.approx(1.0)
    b_si, b_o = obs.NEUTRON_B_FM["Si"], obs.NEUTRON_B_FM["O"]
    assert w[("O", "Si")] == pytest.approx(2 * (1 / 3) * (2 / 3) * b_si * b_o / (b_si / 3 + 2 * b_o / 3) ** 2)
    # tabulated lengths, in fm
    assert 4.14 < b_si < 4.16 and 5.80 < b_o < 5.81


def brute_force_total(atoms, b, q_max):
    """Independent reference: S = 1 + ( |sum_i b_i e^{-iq.r_i}|^2 / N - <b^2> ) / <b>^2."""
    b_i = np.array([b[s] for s in atoms.get_chemical_symbols()])
    q, _ = obs.commensurate_q_vectors(atoms.cell.array, q_max)
    amp = np.array([(b_i * np.exp(-1j * atoms.positions @ qv)).sum() for qv in q])
    s = 1.0 + (np.abs(amp) ** 2 / len(atoms) - (b_i**2).mean()) / b_i.mean() ** 2
    return np.linalg.norm(q, axis=1), s


def test_total_structure_factor_matches_direct_formula():
    atoms = ideal_gas(np.random.default_rng(3), TRICLINIC, ["Si"] * 20 + ["O"] * 40)
    q_max, dq = 2.5, 0.25
    q_norm, s_ref = brute_force_total(atoms, obs.NEUTRON_B_FM, q_max)
    bins = np.floor(q_norm / dq).astype(int)
    expected = np.array([s_ref[bins == k].mean() for k in np.unique(bins)])

    sf = obs.structure_factor(atoms, q_max, dq)
    assert sf.total == pytest.approx(expected)
    assert sf.n_vectors.sum() == len(q_norm)
    recombined = sum(sf.weights[p] * sf.partials[p] for p in sf.partials)
    assert sf.total == pytest.approx(recombined)


def test_single_species_reduces_to_unweighted():
    atoms = ideal_gas(np.random.default_rng(4), CUBIC, ["Si"] * 50)
    q_max, dq = 3.0, 0.3
    q, _ = obs.commensurate_q_vectors(atoms.cell.array, q_max)
    plain = np.abs(obs.density_modes(atoms.positions, q)) ** 2 / len(atoms)
    bins = np.floor(np.linalg.norm(q, axis=1) / dq).astype(int)
    expected = np.array([plain[bins == k].mean() for k in np.unique(bins)])

    neutron = obs.structure_factor(atoms, q_max, dq)
    unit = obs.structure_factor(atoms, q_max, dq, b={"Si": 1.0})
    assert neutron.total == pytest.approx(expected)
    assert unit.total == pytest.approx(expected)
    assert neutron.weights == {("Si", "Si"): pytest.approx(1.0)}


def test_structure_factor_tends_to_one_at_large_q():
    rng = np.random.default_rng(5)
    frames = [ideal_gas(rng, CUBIC, ["Si"] * 30 + ["O"] * 60) for _ in range(4)]
    sf = obs.structure_factor(frames, q_max=10.0, dq=0.5, max_vectors_per_bin=4000, seed=1)
    high = sf.q > 6.0
    assert sf.total[high] == pytest.approx(1.0, abs=0.06)
    assert sf.total[high].mean() == pytest.approx(1.0, abs=0.02)
    for partial in sf.partials.values():
        assert partial[high].mean() == pytest.approx(1.0, abs=0.05)


def test_subsampling_is_capped_and_seeded():
    atoms = ideal_gas(np.random.default_rng(6), CUBIC, ["Si"] * 10 + ["O"] * 20)
    full = obs.structure_factor(atoms, q_max=6.0, dq=0.5)
    a = obs.structure_factor(atoms, q_max=6.0, dq=0.5, max_vectors_per_bin=50, seed=7)
    b = obs.structure_factor(atoms, q_max=6.0, dq=0.5, max_vectors_per_bin=50, seed=7)
    assert a.n_vectors.max() == 50
    assert np.array_equal(a.n_vectors, np.minimum(full.n_vectors, 50))
    assert np.array_equal(a.total, b.total)
    complete = full.n_vectors <= 50  # shells below the cap are untouched
    assert a.total[complete] == pytest.approx(full.total[complete])


def test_r_factor():
    q = np.linspace(0.5, 10.0, 200)
    s = 1.0 + np.exp(-((q - 1.5) ** 2))
    assert obs.r_factor(q, s, q, s) == 0.0
    assert obs.r_factor(q, s, q, 1.0 + 0.9 * (s - 1.0)) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        obs.r_factor(q, s, q + 20.0, s)


# ---------------------------------------------------------------- dynamics


def random_walk(rng, n_steps, n_walkers, d_coeff, dt):
    steps = rng.normal(scale=np.sqrt(2.0 * d_coeff * dt), size=(n_steps, n_walkers, 3))
    return np.concatenate([np.zeros((1, n_walkers, 3)), np.cumsum(steps, axis=0)])


def test_msd_matches_brute_force():
    x = random_walk(np.random.default_rng(8), 40, 7, 0.3, 1.0)
    brute = np.array([((x[m:] - x[: len(x) - m]) ** 2).sum(axis=2).mean() for m in range(len(x))])
    assert obs.msd(x) == pytest.approx(brute, abs=1e-9)
    assert obs.msd(x, chunk=3) == pytest.approx(brute, abs=1e-9)


def test_random_walk_recovers_diffusion_coefficient():
    d_in, dt, n_walkers = 0.25, 0.01, 400
    x = random_walk(np.random.default_rng(9), 4000, n_walkers, d_in, dt)
    t = dt * np.arange(len(x))
    d_out = obs.diffusion_coefficient(t, obs.msd(x), fit_range=(0.5, 4.0))
    # ~10 independent 4 ps windows x 3 x 400 coordinates -> ~1.3 % standard error
    assert d_out == pytest.approx(d_in, rel=0.05)


def test_com_drift_is_removed_and_species_are_separated():
    rng = np.random.default_rng(10)
    dt, n = 0.01, 300
    x = np.concatenate(
        [random_walk(rng, 3000, n, 0.1, dt), random_walk(rng, 3000, n, 0.4, dt)], axis=1
    )
    t = dt * np.arange(len(x))
    symbols = ["Si"] * n + ["O"] * n
    masses = np.array([28.085] * n + [15.999] * n)
    drifting = x + (t[:, None] * np.array([3.0, -2.0, 1.0]))[:, None, :]

    raw = obs.msd_by_species(drifting, symbols)
    fixed = obs.msd_by_species(drifting, symbols, masses)
    fit = (0.5, 3.0)
    assert obs.diffusion_coefficient(t, raw["Si"], fit) > 1.0  # drift dominates
    assert obs.diffusion_coefficient(t, fixed["Si"], fit) == pytest.approx(0.1, rel=0.07)
    assert obs.diffusion_coefficient(t, fixed["O"], fit) == pytest.approx(0.4, rel=0.07)


def test_energy_drift_units():
    t = np.linspace(0.0, 20.0, 2001)
    n_atoms = 648
    noise = np.random.default_rng(11).normal(scale=1e-3, size=t.size)
    energy = -5000.0 + 0.002 * n_atoms * 1e-3 * t + noise  # 0.002 meV/atom/ps
    assert obs.energy_drift(t, energy, n_atoms) == pytest.approx(0.002, rel=0.02)
