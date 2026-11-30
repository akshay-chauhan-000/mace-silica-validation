# mace-silica-validation

Does force RMSE predict glass structure? Fine-tuned vs from-scratch MACE on
amorphous SiO2, judged by melt-quench structure and MD behaviour.

Status: week 1 (data, observables, labels, frozen split, tests). No models trained yet.

## Setup

```
uv sync                      # numpy, ase, pytest (torch/mace-torch not locked yet)
python -I data/fetch.py      # SiO2-GAP-22, md5-checked, into data/raw/
uv run pytest
uv run python -I scripts/inspect_data.py   # week-1 data audit, about 5 minutes
uv run python -I scripts/prepare_data.py   # MACE labels + split files into data/processed/
```

## Layout

```
configs/split_v1.json     frozen train/val/test split (file indices into the raw training set)
data/fetch.py             download + md5 check + safe extract
src/mlipval/
  observables.py          g(r), coordination, angles, neutron S(q), MSD/D, NVE drift
  checks.py               finite-difference force/stress, rotation/translation invariance
  labels.py               raw-file parser and label conversion for MACE
  splits.py               unit-based split and its leak checks
  train.py md.py          stubs
scripts/inspect_data.py   label audit of the training set; observables on the shipped glasses
scripts/prepare_data.py   relabel, check the split against the frozen file, write data/processed/
tests/
results/                  summaries only
```

## Licence

Code: MIT (see `LICENSE`). The dataset is not redistributed here; it is CC BY 4.0
(citation below), and `configs/split_v1.json` and the numbers in `results/` are
derived from it.

## Data

SiO2-GAP-22: Erhard, Rohrer, Albe & Deringer, npj Comput. Mater. 8, 90 (2022),
[doi:10.1038/s41524-022-00768-w](https://doi.org/10.1038/s41524-022-00768-w).
Archive: [Zenodo 6353684](https://zenodo.org/records/6353684), CC BY 4.0.

## Conventions

- Lengths in Å, time in ps, energy in eV, density in g/cm³.
- Same-species g(r) is normalised by N(N-1), so an ideal gas gives exactly 1.
- S(q) is the Faber-Ziman total, computed by direct summation over the
  q-vectors commensurate with the cell (no Fourier transform of g(r)).
- Neutron coherent scattering lengths (Si 4.15071 fm, O 5.8037 fm) are from the
  [NIST NCNR table](https://www.ncnr.nist.gov/resources/activation/scattering_table.html),
  retrieved 2026-11-30.
- Stress follows ASE and MACE: σ = (1/V) dE/dε, in eV/Å³, negative under compression.
- The S(q) R-factor is sqrt(Σ(S_ref - S)² / Σ(S_ref - 1)²) on the reference grid.

## Labels and split

Written by `scripts/prepare_data.py`. The split is frozen in
`configs/split_v1.json` (indices derived from SiO2-GAP-22, CC BY 4.0); a test
regenerates it from the data and compares.

Labels in `data/processed/*.xyz`

- `REF_energy` = `free_energy`; `REF_forces` = `forces`.
- `REF_stress` = `stress`, else `virials / V` (the 200 stishovite frames). The
  audit found the two agree on all 2864 frames that have both; the conversion
  rechecks this on the bulk frames it labels and refuses a frame where they
  do not. Bulk frames only: dimers, clusters and atoms carry no
  stress label.
- The two single-atom frames are relabelled `config_type=IsolatedAtom`.
- The 7 inconsistent Si-O dimers are dropped.
- The raw `energy`, `stress` and `virials` keys and the per-atom `stress` column
  of the 210 stress-less frames are not copied.

| file | frames | disordered triplets | crystal frames | other |
|---|---|---|---|---|
| `test.xyz` | 90 | 30 | 0 | 0 |
| `val.xyz` | 45 | 15 | 0 | 0 |
| `train_n10.xyz` | 2158 | 10 | 1900 | 228 |
| `train_n40.xyz` | 2248 | 40 | 1900 | 228 |
| `train_all.xyz` | 2932 | 268 | 1900 | 228 |

- The unit for disordered frames is the triplet. Test and validation triplets
  are independent ones, one per equal-count density stratum, so both span 2.0 to
  3.0 g/cm³. The independent triplets cover that range evenly (18 to 23 per
  0.1 g/cm³).
- The 96-triplet related family is in `train_all` only. n10 ⊂ n40 ⊂ all, and
  n10 and n40 hold independent triplets only.
- "Other" is diamond Si (100), dimers and clusters (126) and the two atoms;
  it is in every training file.
- **All crystal frames are in training.** The crystals are 20 blocks of 100
  frames (polymorph × generation), each a volume scan or distortion series of
  one structure, so a hold-out inside a block would be interpolation. Test and
  validation hold disordered triplets only; no crystal test error is reported.

## What the data audit found

Output of `scripts/inspect_data.py`; numbers are in `results/week1_data_audit.json`.
Everything below was measured from the archive. The paper's methods section
was not consulted for it.

| config_type | frames | atoms | has `stress` | has `virials` |
|---|---|---|---|---|
| bulk_cryst | 2000 | 87,500 | 1800 | 2000 |
| liquid | 313 | 60,096 | 313 | 313 |
| quench | 313 | 60,096 | 313 | 313 |
| bulk_amo | 313 | 60,096 | 313 | 313 |
| cluster | 135 | 330 | 125 | 135 |

Labels

- **Stress sign.** `stress` equals `+virials/V` wherever both exist. On 108 of
  the 115 dimers, tr(`virials`) equals tr(dE/dε) = -r·f with slope +1.000, so
  `virials` is +dE/dε and `stress` is +(1/V) dE/dε. That is the ASE and MACE
  sign for stress, and the opposite of MACE's sign for virials (MACE source,
  `main` branch, read 2026-11-30; recheck on the pinned release).
- **Missing stress.** 210 frames have `virials` but no `stress` key: 200
  stishovite and 10 O₆ clusters.
- **Inconsistent dimers.** The other 7 dimers (all Si-O, 3.3 to 5.0 Å) have
  virials that do not match their forces.
- **Energy.** `energy` and `free_energy` differ in 613 frames, by up to
  0.7 meV/atom in bulk cells and up to 77 meV/atom in clusters.
- **What the published GAP used.** The gap_fit command line stored in
  `silica_gap.xml` records `energy_parameter_name=free_energy`,
  `virial_parameter_name=NOTUSED`, and e0 = -0.74034032 eV (O),
  -4.14568432 eV (Si). Those e0 are the `free_energy` values of the two
  single-atom frames.
- **Isolated atoms** are present (one O, one Si, 20 Å box), labelled
  `config_type=cluster`, not `IsolatedAtom`.
- **Non-SiO₂ frames**: 100 diamond Si, 115 dimers, 18 small clusters, 2 atoms.

Structure of the disordered set

- The 939 disordered frames are 313 consecutive (liquid, quench, bulk_amo)
  triplets, each in one 192-atom cubic cell at 2.00 to 3.00 g/cm³. The quench
  and bulk_amo frames of a triplet are visibly the same structure (0.62 Å mean
  nearest-atom distance, against 1.44 Å for unrelated cells).
- 96 of the triplets (288 frames, 2.00 to 2.56 g/cm³) are all related to each
  other by the same measure. The other 217 are unrelated to everything else.
  The two populations are cleanly separated (largest related distance 1.09 Å,
  smallest unrelated 1.23 Å).
- So a leak-free split treats a triplet as one unit and the 96-triplet family
  as one unit. Their frame indices are in the JSON.

Shipped glasses (check of the observables on real cells)

| 5184-atom glass | density g/cm³ | Si-O Å | 4-fold Si | O-Si-O | Si-O-Si | first S(q) peak 1/Å |
|---|---|---|---|---|---|---|
| GAP | 2.197 | 1.619 | 0.997 | 109.4° | 140.8° | 1.47 |
| CHIK | 2.210 | 1.630 | 0.999 | 109.4° | 148.6° | 1.53 |
| BKS | 2.631 | 1.612 | 0.982 | 109.3° | 147.7° | 1.82 |
| Vashishta | 2.560 | 1.612 | 0.992 | 109.4° | 141.7° | 1.77 |
| Munetoh | 2.316 | 1.655 | 0.778 | 108.7° | 143.1° | 1.58 |

- g_SiO is zero around the 2.0 Å cutoff in the 4-fold networks, so coordination
  does not depend on the cutoff there.
- **Noise at 192 atoms.** The five 192-atom GAP glasses span 2.02 to 2.26 g/cm³
  (2.193 ± 0.102). Against the 5184-atom glass of the same potential, a single
  192-atom frame has an S(q) R-factor of 0.35 to 0.88 (bins of 0.05 1/Å, q up to
  12 1/Å). How the small cells were made is not documented in the archive.
