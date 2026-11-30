import numpy as np
import pytest
from ase.io import read, write

from mlipval import labels

CELL = "10.0 0.0 0.0 0.0 10.0 0.0 0.0 0.0 10.0"


def flat(m):
    return " ".join(repr(float(x)) for x in np.asarray(m).ravel())


def frame_text(rows, config_type, virials, *, stress=None, energy=-1.0, free_energy=-1.5, extra_column=False):
    props = "species:S:1:pos:R:3:forces:R:3" + (":stress:R:1" if extra_column else "")
    head = f'Lattice="{CELL}" Properties={props} config_type={config_type} virials="{flat(virials)}" '
    if stress is not None:
        head += f'stress="{flat(stress)}" '
    head += f'energy={energy} free_energy={free_energy} pbc="T T T"'
    body = [" ".join([s, *map(repr, map(float, xyz + f))]) + (" 0.0" if extra_column else "") for s, xyz, f in rows]
    return "\n".join([str(len(rows)), head, *body]) + "\n"


def dimer(r=1.6, f=2.0, virial_trace_error=0.0):
    """Two atoms along x with force ±f; virials = +dE/dε = -Σ r⊗f, optionally corrupted."""
    virials = np.zeros((3, 3))
    virials[0, 0] = -r * f + virial_trace_error
    rows = [("Si", [0.0, 0.0, 0.0], [-f, 0.0, 0.0]), ("O", [r, 0.0, 0.0], [f, 0.0, 0.0])]
    return rows, virials


@pytest.fixture
def raw(tmp_path):
    v_bulk = np.diag([-30.0, -20.0, -10.0]) + 1.5 * (np.ones((3, 3)) - np.eye(3))
    bulk_rows = [("Si", [0.0, 0.0, 0.0], [0.1, 0.0, 0.0]), ("O", [1.6, 0.0, 0.0], [-0.1, 0.0, 0.0]), ("O", [0.0, 1.6, 0.0], [0.0, 0.0, 0.0])]
    good, v_good = dimer()
    bad, v_bad = dimer(r=4.0, virial_trace_error=1.0)
    text = (
        frame_text(bulk_rows, "bulk_cryst", v_bulk, stress=v_bulk / 1000.0)
        + frame_text(bulk_rows, "bulk_cryst", v_bulk, extra_column=True)  # like stishovite: virials only
        + frame_text(good, "cluster", v_good, stress=v_good / 1000.0)
        + frame_text(bad, "cluster", v_bad, stress=v_bad / 1000.0)
        + frame_text([("O", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])], "cluster", np.zeros((3, 3)), energy=-0.66, free_energy=-0.74)
    )
    path = tmp_path / "raw.xyz"
    path.write_text(text, encoding="ascii", newline="\n")
    return path


def test_read_raw_parses_every_frame(raw):
    frames = labels.read_raw(raw)
    assert [len(f.symbols) for f in frames] == [3, 3, 2, 2, 1]
    assert [f.index for f in frames] == [0, 1, 2, 3, 4]
    assert frames[0].volume == pytest.approx(1000.0)
    assert frames[0].forces[0, 0] == 0.1 and frames[1].forces[1, 0] == -0.1
    assert frames[0].pbc == (True, True, True)


def test_density_of_a_known_cell(raw):
    frame = labels.read_raw(raw)[0]  # one SiO2 unit in 1000 Å³
    assert frame.density == pytest.approx(60.084 * 1.66053906660 / 1000.0)


def test_stress_falls_back_to_virials_over_volume(raw):
    with_key, without_key = labels.read_raw(raw)[:2]
    assert "stress" not in without_key.info
    assert np.allclose(labels.reference_stress(without_key), labels.reference_stress(with_key))
    assert labels.reference_stress(with_key)[0, 0] == pytest.approx(-0.030)  # same sign as virials


def test_stress_that_disagrees_with_virials_is_refused(raw):
    frame = labels.read_raw(raw)[0]
    frame.info["stress"] = flat(-frame.matrix("virials") / frame.volume)  # opposite sign
    with pytest.raises(ValueError):
        labels.reference_stress(frame)


def test_inconsistent_dimers_are_found(raw):
    frames = labels.read_raw(raw)
    assert labels.dimer_virial_mismatch(frames[2]) == pytest.approx(0.0, abs=1e-12)
    assert labels.dimer_virial_mismatch(frames[3]) == pytest.approx(1.0)
    assert labels.inconsistent_dimers(frames) == [3]


def test_to_mace_labels_survive_an_extxyz_round_trip(raw, tmp_path):
    frames = labels.read_raw(raw)
    out = tmp_path / "out.xyz"
    write(out, [labels.to_mace(f) for f in frames], format="extxyz")
    back = read(out, index=":", format="extxyz")

    assert [a.info["config_type"] for a in back] == ["bulk_cryst", "bulk_cryst", "cluster", "cluster", "IsolatedAtom"]
    assert [a.info["REF_energy"] for a in back] == [-1.5, -1.5, -1.5, -1.5, -0.74]  # free_energy, not energy
    assert [a.info["source_index"] for a in back] == [0, 1, 2, 3, 4]
    for a, f in zip(back, frames):
        assert a.calc is None  # nothing landed in a calculator under ASE's reserved names
        assert not {"energy", "free_energy", "stress", "virials"} & (set(a.info) | set(a.arrays))
        assert np.array_equal(a.arrays["REF_forces"], f.forces)
        assert ("REF_stress" in a.info) == (f.config_type == "bulk_cryst")
    for a in back[:2]:
        assert np.allclose(np.asarray(a.info["REF_stress"]).reshape(3, 3), frames[0].matrix("virials") / 1000.0)
