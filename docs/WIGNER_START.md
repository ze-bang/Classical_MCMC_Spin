# Truncated-Wigner (zero-point) start for spin dynamics

`initial_state = wigner` starts every trial of `molecular_dynamics` or `pump_probe` from an independent
sample of the quantum zero-point (or thermal) fluctuations about an ordered seed, instead of the bare seed.
The classical equations of motion then carry these fluctuations, which is the truncated Wigner
approximation (TWA): for the harmonic part of the problem (linear spin waves) the ensemble average of any
observable follows the quantum dynamics exactly. In particular a drive creates magnon pairs spontaneously,
at the quantum (golden-rule) rate, where classical dynamics from the bare ordered state creates none.

Implementation: `include/classical_spin/dynamics/wigner_start.h` (the sampler, independent of any lattice
class), `include/classical_spin/lattice/lattice_wigner.h` (the SU(2) `Lattice` adapter), the runners in
`src/apps/runners_lattice.cpp`. Tests: `tests/test_wigner_start.cpp` (ctest `physics_test_wigner_start`),
the `*_wigner*` cases of `tests/smoke/run_smoke.sh`, and the dynamics checks of
`tests/validate_wigner_dynamics.cpp` (built as `validate_wigner_dynamics`, not run by ctest: a few
minutes on 16 cores).

## Keys

| Key | Default | Meaning |
|---|---|---|
| `initial_state` | `seed` | `seed`: the loaded or prepared configuration (unchanged behaviour). `wigner`: Wigner samples about the loaded seed. |
| `wigner_T` | 0 | Temperature T of the Bose occupation n_B(ε, T) = 1/(exp(ε/T) − 1), k_B = 1, energy units of the Hamiltonian. 0 = zero-point fluctuations only. |
| `wigner_seed` | 0 | Master seed of the sample streams; 0 = the run's `seed`. Trial k uses stream k, so a trial's sample does not depend on the MPI layout. |
| `wigner_cutoff` | 0 | Mode-energy cutoff ε_c. Modes with ε ≤ ε_c are left at the seed (no fluctuation) and counted as cut. 0 = refuse any mode of zero energy. |
| `wigner_spin_S` | 0 | Spin S of the expansion; 0 = the classical spin length. See "Spin length" below. |
| `wigner_torque_tol` | 1e-4 | Largest accepted transverse energy gradient at the seed, relative to the largest gradient. |

Requirements (checked when the configuration is read): `simulation_mode = molecular_dynamics` or
`pump_probe`, an SU(2) `Lattice` system (not `tmfeo3`, not `ncto`), `initial_spin_config` set (the seed),
and no `dssf_samples`. With `initial_state = seed` a `wigner_*` key set away from its default is refused
(the run would ignore it); at its default it is accepted, so a written `run_info.txt`, which lists every key,
reads back as a valid configuration. With `T_zero = true`
the loaded seed is first relaxed by the T = 0 quench.

## What is sampled

Each spin is written as S_i = S_i n_i + δ_i, where n_i is the seed direction, S_i the spin length of the
expansion, and δ_i = √S_i (q_i u_i + p_i v_i) the transverse deviation in a right-handed local frame
(u_i, v_i, n_i). The code's equation of motion dS/dt = ∂E/∂S × S makes q_i and p_i canonical. To second
order the energy is E_seed + ½ ξᵀ M ξ with ξ = (q_1, p_1, …, q_N, p_N) and

    M_(iα)(jβ) = √(S_i S_j) f_iα · (∂²E / ∂S_i ∂S_j) f_jβ − δ_ij δ_αβ (∂E/∂S_i · n_i),   f_i0 = u_i, f_i1 = v_i.

The second derivatives come from central differences of the code's own energy gradient
(`Lattice::get_local_field_flat`), exact to round-off for every term the `Lattice` supports (exchange with
twisted boundaries, single-ion, Zeeman, three-spin). Quantised with [q_i, p_i] = i (ħ = 1), this is linear
spin-wave theory on the full simulated lattice, for any magnetic unit cell. Its mode energies ε_k are the
frequencies of the linearised classical motion. Each mode's two quadratures are drawn from a Gaussian of
variance n_B(ε_k, T) + ½, mapped back to transverse deviations, and each spin S_i n_i + δ_i is rescaled to
the run's spin length (the dynamics conserves every |S_i|).

Linear algebra: the covariance of ξ is M^(−1/2) g(|A|) M^(−1/2) with A = M^(1/2) J M^(1/2), J the
symplectic unit and g(ε) = ε (n_B + ½); the sampler diagonalises M and AᵀA (dense, 2N × 2N). Cost
O((2N)³) in time and about five 2N × 2N matrices of memory: seconds for N ≈ 1000 spins, minutes for
N ≈ 3000, about 0.6 GB at N = 2000. Every rank that runs trials builds the same sampler once.

## Refusals

The run stops with the reason when

- the seed is not stationary (`wigner_torque_tol`): relax it, for instance with `T_zero = true`;
- the seed is not a local energy minimum (M has a negative eigenvalue): there is no ground state to sample;
- a mode has zero energy and `wigner_cutoff = 0`. Zero-energy modes are Goldstone modes of a continuous
  symmetry (for example the k = 0 and k = (π, π) modes of the Heisenberg antiferromagnet on the square
  lattice) or a marginal seed. Their zero-point state is not normalisable. With `wigner_cutoff > 0` they and
  every other mode with ε ≤ ε_c stay at the seed. The sample then has no component along exact
  zero-energy deformations (such as a global rotation); for a mode without a normalisable ground state any
  choice is a convention, and the energy is the same.

## Output

`output_dir/wigner_start.txt` (rank 0, one file per run): the seed energy per site, the spin lengths, the
number of modes and of modes cut, the sampled mode-energy range, the harmonic zero-point energy per site
Σ_k ε_k (n_B + ½) / N over the sampled modes, the seed's residual torque, the relative size of the
deviations (`rms_deviation_over_S`) and the mean alignment of the rescaled spins with the seed. The title of
`trial_summary.txt` repeats the seed energy, the zero-point energy and the number of modes cut; its energy
column is each trial's sampled initial energy per site. `sample_<k>/initial_spins.txt` holds trial k's sample.

## Spin length and the 1/S caveat

TWA with Gaussian spin waves is a large-S method. The sampler reports `rms_deviation_over_S`
= √(⟨|δ_i|²⟩ / S_i²), about √((1 + 2⟨a†a⟩)/S); above 0.5 it warns. Rescaling each spin to the run's
length shortens its mean projection on the seed by about ⟨|δ_i|²⟩ / 2S = ½ + ⟨a†a⟩:

- With the run's length L = √(S(S+1)) and `wigner_spin_S = S`, the mean moment along the seed is about
  S − ⟨a†a⟩, as in spin-wave theory, and the magnon energies of the evolving ensemble match the sampled
  ones at leading order. This is the usual TWA identification of the classical length.
- With `wigner_spin_S` unset the expansion uses the run's length itself. The Gaussian is then exactly the
  stationary state of the linearised dynamics of the run's spins, but after rescaling the mean moment is
  about L − ½ − ⟨a†a⟩, which lowers the magnon energies of the evolving ensemble by a relative
  O(1/(2L)).

With `wigner_spin_S` set, the gradient and the second derivatives are evaluated at the seed directions
rescaled to S, so the seed must be stationary at that length too. That holds automatically when the energy
is a sum of bilinear and single-ion terms; with a field or three-spin terms the stationary directions can
depend on the length, and the run is refused if they do.

## Validation

- `physics_test_wigner_start` (ctest): one spin in a field (ε = h, ⟨δ²⟩ = S/2 per component,
  (h/2) coth(h/2T) at temperature T); a single-ion easy axis (ε = 2|D|S); the Néel state of the square-lattice
  XXZ antiferromagnet, L = 8, Δ = 1.3, S = 1/2 and 5/2, where every mode energy JSz√(Δ² − γ_k²), the
  zero-point energy and every equal-time transverse correlation ⟨δS_0^a δS_r^a⟩ equal the closed-form
  spin-wave values to 1e-8, and 40 000 samples reproduce them to 1 % of the on-site value; the Heisenberg
  point with its two Goldstone modes cut; the refusals; for S = 200 the mean sampled energy above the seed
  equals the harmonic zero-point energy to 5 %.
- `validate_wigner_dynamics`: (a) with no drive the ensemble's mean energy is constant to 1e-6 relative
  over 1000 time units; (b) a weak modulation of the bonds along x, J_x(t) = J (1 + δ sin Ωt), at a
  frequency inside the two-magnon band of the square-lattice Heisenberg antiferromagnet makes the spin
  energy grow at the rate of quantum second-order perturbation theory (golden rule) for the same finite
  lattice, while the same run from the bare Néel state absorbs nothing. Each sample is run with +δ and −δ
  and the two absorbed energies are averaged, which cancels the first-order work exactly and leaves the
  second-order (pair-creation) part. TWA is exact only for the harmonic part of the dynamics, so the check is
  made as a series in S (5/2, 5, 10, 20, 40, with L = √(S(S+1)) and `wigner_spin_S = S`): the rate must
  agree to 10 % for S ≥ 10 and in the extrapolation S → ∞ of a fit a + b/S. At small S the classical
  nonlinearity changes the rate by O(1/S) (the program prints the series); the quantum spin's own
  corrections at that order differ, so a run at small S carries that uncertainty.
