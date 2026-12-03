# Any spin model from a model file: `system = spin_model`

`spin_solver` runs any spin Hamiltonian written as a `spin_model/1` file, in its classical limit. The
`spin_model/1` format is one JSON description of a spin model that several spin codes read (exact
diagonalization, DMRG, quantum and classical Monte Carlo). Its reference reader, the Python package
`spin_model`, specifies the format (`docs/spec.md` there), expands lattice descriptions into explicit site lists,
and computes the model hash and the classical energy that this code is tested against.

```ini
system = spin_model
model_file = triangular_chirality.json   # explicit form, JSON
model_spin_length = S                    # S (default) or quantum
simulation_mode = parallel_tempering     # any Monte Carlo or dynamics mode
T_start = 1.0
T_end = 0.05
output_dir = out
```

Reading the file is done in C++ (`src/core/spin_model_file.cpp`); no Python runs during a simulation.

## What the file describes

H = constant + Σ_t c_t O_t. Each c_t is a real or complex coefficient. Each O_t is a product of single-site spin
operators S^x, S^y, S^z, S^+ = S^x + iS^y, S^- = S^x − iS^y and the identity, on any set of sites. Site s has spin
S_s = 1/2, 1, 3/2, … (sites may differ) and an optional local frame: a rotation whose rows are the site's local
x, y, z axes in global coordinates. Every operator of a site acts in that site's frame.

The file has two forms:
- **Explicit form**: `N`, `S`, `terms` with site indices, `constant`, optional `frames`. `spin_solver` reads this
  form. Terms are products (`{"c": c, "ops": [["Sz", 0], ["Sp", 1]], "hc": true}`) or the shortcuts `exchange`
  (any 3 × 3 matrix on two sites), `field` (h · S_i, written exactly as it enters H), `single_ion` (S^T D S, or
  D (S^z)² for a number) and `chirality` (χ S_i · (S_j × S_k)). Shortcuts with `"frame": "global"` are rotated into
  the sites' frames.
- **Lattice form**: a unit cell, bonds by neighbour shell or by pairs, and a cluster. `spin_solver` refuses it and
  prints the command that expands it with the reference reader:
  `python -c "import spin_model as sm; sm.load('lattice.json').save('explicit.json')"`.
  The expansion stores the site positions in `geometry.positions`, which `spin_solver` uses for structure factors.

## The classical limit

Each spin becomes a vector of fixed length, and each operator becomes the matching component of that vector in the
site's frame: S^a → S^a, S^± → S^x ± iS^y, identity → 1. A product of operators becomes the product of the
components; classical components commute, so the order of factors does not matter. For a Hermitian H the energy is
real.

**Spin length.** `model_spin_length = S` (the default) gives every spin the length |S_i| = S_i. With
`model_spin_length = quantum` the length is |S_i| = √(S_i(S_i + 1)). The reference reader uses the same two
conventions (`spin_model.classical_energy(model, spins, length="S" | "quantum")`).

**Same-site products.** A product of two operators on one site, such as D (S^z)², becomes D (S^z)² of the classical
vector. It is not a constant even for S = 1/2, where the quantum operator (S^z)² = 1/4 is. Only the symmetric part
of a same-site product matters classically: i[S^x, S^y] = −S^z quantum mechanically, but its classical limit is zero.
This is the classical limit of the file as written, the same as the reference reader's.

### What the engine treats, and what it refuses

The classical engine evaluates energies, single-spin moves and equations of motion for these products (after
identity factors are dropped):

| product | example | engine term |
|---|---|---|
| no operator | the constant, `Id` products | added to the total energy (`Lattice::energy_offset`) |
| one factor on one site | a field | linear term −B · S_i |
| two factors on one site | single-ion anisotropy | S_i^T A S_i (A symmetric) |
| one factor on each of two sites | Heisenberg, XXZ, Kitaev, Γ, Dzyaloshinskii–Moriya | S_i^T J S_j, any 3 × 3 J |
| one factor on each of three sites | scalar chirality, other three-spin terms | Σ T^{abc} S_i^a S_j^b S_k^c |

Everything else is **refused before the run starts**, and the error lists the offending terms:
- products of four or more spins (ring exchange);
- three or more factors on one site (for example (S^z)³ or (S^z)⁴ for S ≥ 2);
- a site that appears more than once in a product of several spins (for example S^z_i S^z_i S^z_j);
- a non-Hermitian H, an infinite model (`"bc": "infinite"`, tile it first with `spin_model.tile`), and anything
  that is not valid `spin_model/1` (unknown keys, bad indices, spins that are not half-integers, frames that are not
  rotations).

No term is ever dropped silently.

## How the model maps onto the engine

- The cluster is one unit cell holding all N sites, with every coupling inside it; `lattice_size` is 1, 1, 1 (the
  default for this system; other values are refused). The cell vectors are the cluster periods from `geometry`
  when the file has them, otherwise the unit vectors.
- Spins are stored in each site's local frame, so `spins_final.txt` and other spin outputs are in local
  frames. The sublattice frame of site s is R_s^T, so global observables (magnetisation, structure factors) are in
  global coordinates. Pulse polarisations (`pump_direction`) are global.
- **All sites have the same S:** the engine's spin length is that length, and every mode runs: simulated
  annealing, population annealing, parallel tempering, molecular dynamics (Landau–Lifshitz, with damping and
  Langevin noise), pump-probe and 2DCS. Parameter sweeps run over the typed keys (temperatures, times, pulses).
- **Sites with different S:** the engine's spins are unit vectors and the lengths are folded into the
  couplings, so energies are exact and every Monte Carlo mode runs. The dynamics modes need one spin length and
  are refused for such models. Spin outputs are then unit vectors.
- Keys that would change the Hamiltonian are refused with `system = spin_model`: `spin_length`,
  `field_strength`, `g_factor`, `use_twist_boundary` and every model parameter (`J`, `K`, …). The dynamics keys
  `alpha_gilbert` and `langevin_temperature` are accepted.
- Every per-sublattice output becomes per site. For large clusters, parallel tempering's per-sample sublattice
  magnetisation series (N × 3 numbers per sample) grows with N; keep the number of measurements moderate.
- GPU dynamics (`use_gpu = true`) has no three-spin terms; a model with them stops with that reason.

## Provenance

`output_dir/run_info.txt` records the model file, its name, its number of sites, its energy unit, the spin-length
convention and the **model hash**. The model hash is the SHA-256 of the canonical explicit form (spin_model's
`docs/spec.md` §4), so the same Hamiltonian has the same hash in every code that reads the file. For files written
by the reference reader, `spin_solver`'s hash equals spin_model's (tested on every example). A shortcut with
`"frame": "global"` is rotated in C++, which can round differently in the last bit; expand such files with the
reference reader when the hash must match across codes.

Energies are reported in the file's `energy_unit` and include its constant.

## The old `custom` system

`system = custom` was listed in the configuration but never implemented: it always stopped with "not implemented".
`system = spin_model` replaces it, and `system = custom` now stops with a message that points here.

## Tests

`tests/test_spin_model_file.cpp` (ctest `physics_test_spin_model_file`):
- the engine's energy equals the term-by-term classical energy for files that use every term kind, both spin
  lengths, mixed S, local and global frames; single-site energy changes equal total-energy differences; the
  Landau–Lifshitz flow conserves energy and |S_i|;
- on the spin_model examples and the ground-state models in `tests/data/spin_model`, the model hash equals
  spin_model's, and the energies of 100 configurations equal spin_model's classical energies to 10⁻¹² (relative
  to max(1, |E|)) for both spin lengths; the ring-exchange example is refused with its reason;
- known classical ground states, built exactly and reached by annealing: the triangular 120° state (−S²/2 per
  bond), the square Néel state (−S² per bond), the honeycomb Γ model (E/N = −|Γ|S², Rousochatzakis and Perkins,
  Phys. Rev. Lett. 118, 147204 (2017), doi:10.1103/PhysRevLett.118.147204; see `knowledge/`) and the Kitaev–Γ model
  at K = Γ < 0 (E/N = −(3/2)|K|S²);
- every refusal above, and the configuration rules.

`tests/smoke/run_smoke.sh` runs `spin_solver` with model files in every mode (annealing, parallel tempering on 4
ranks, population annealing, molecular dynamics, pump-probe), reruns `run_info.txt` bitwise, and checks the
refusals end to end. `tests/spin_model/make_reference.py` regenerates `tests/data/spin_model` from the reference
reader.
