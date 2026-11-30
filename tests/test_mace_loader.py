"""The processed files as MACE's own loader reads them.

Skipped unless mace-torch is installed and data/processed/ exists
(run scripts/prepare_data.py first). Counts follow configs/split_v1.json.
"""

from collections import Counter
from pathlib import Path

import pytest

u = pytest.importorskip("mace.data.utils")

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
GAP_E0 = {8: -0.74034032, 14: -4.14568432}


def keyspec():
    ks = u.KeySpecification.from_defaults()
    ks.update(info_keys={"energy": "REF_energy", "stress": "REF_stress"}, arrays_keys={"forces": "REF_forces"})
    return ks


def load(name, **kw):
    path = PROCESSED / name
    if not path.exists():
        pytest.skip(f"{path} missing; run scripts/prepare_data.py")
    return u.load_from_xyz(str(path), key_specification=keyspec(), **kw)


@pytest.mark.parametrize("name, n_disordered_triplets", [("train_n10.xyz", 10), ("train_n40.xyz", 40), ("train_all.xyz", 268)])
def test_train_files(name, n_disordered_triplets):
    e0, cfgs = load(name, extract_atomic_energies=True)
    assert e0 == pytest.approx(GAP_E0, abs=1e-8)
    types = Counter(c.config_type for c in cfgs)
    assert types == {"bulk_cryst": 2000, "cluster": 126, "liquid": n_disordered_triplets,
                     "quench": n_disordered_triplets, "bulk_amo": n_disordered_triplets}
    for c in cfgs:
        assert c.properties.get("energy") is not None
        has_stress = c.properties.get("stress") is not None
        assert has_stress == (c.config_type != "cluster")
        assert c.property_weights.get("stress", 1.0) == (1.0 if has_stress else 0.0)


@pytest.mark.parametrize("name, n", [("val.xyz", 15), ("test.xyz", 30)])
def test_eval_files(name, n):
    e0, cfgs = load(name, extract_atomic_energies=True)
    assert e0 == {}
    assert Counter(c.config_type for c in cfgs) == {"liquid": n, "quench": n, "bulk_amo": n}
    assert all(c.properties.get("stress") is not None for c in cfgs)
