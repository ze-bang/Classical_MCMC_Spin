# Example Configuration Files

This directory contains example configuration files for the unified simulation framework, organized by physical system.

## Directory Structure

```
example_configs/
├── Kitaev/         # Kitaev honeycomb model configurations
├── Pyrochlore/     # Pyrochlore lattice configurations
├── param_sweeps/   # N-dimensional parameter sweep examples
└── spin_model/     # any model from a spin_model/1 file
```

## System Coverage

### spin_model (any model from a model file)
- `spin_model/tetrahedron.json`: a hand-written `spin_model/1` file (explicit form): four spins S = 1 with
  Heisenberg, Dzyaloshinskii–Moriya, field and single-ion terms.
- `spin_model/pt_tetrahedron.param` (parallel tempering) and `spin_model/md_tetrahedron.param` (annealing, then
  Landau–Lifshitz dynamics); run them from that directory.
- Any lattice: write the model in the lattice form and expand it with the reference reader `spin_model`
  (`docs/SPIN_MODEL.md`).

### Kitaev (Kitaev Honeycomb Model)

| Example Config | Simulation Mode | Description |
|----------------|-----------------|-------------|
| `Kitaev/md_kitaev.param` | `molecular_dynamics` | Standard Kitaev MD |
| `Kitaev/2dcs_kitaev.param` | `pump_probe_2dcs` | 2D coherent spectroscopy |

**Key Features:**
- Pure Kitaev interactions with K, Gamma, Gammap parameters
- Optional Heisenberg exchange (J)
- Pump-probe and 2DCS capabilities
- Field direction typically along [111]

### Pyrochlore

| Example Config | Simulation Mode | Description |
|----------------|-----------------|-------------|
| `Pyrochlore/md_pyrochlore.param` | `molecular_dynamics` | Pyrochlore MD |
| `Pyrochlore/field_scan.param` | `simulated_annealing` | Magnetic field scan |

**Key Features:**
- Exchange anisotropy (Jxx, Jyy, Jzz)
- g-tensor anisotropy (gxx, gyy, gzz, theta)
- Magnetic field scans with MPI parallelization
- Multiple field direction options (001, 110, 1-10, 111)

### Parameter Sweeps (N-Dimensional)

The `param_sweeps/` directory contains examples for systematic parameter space exploration:

| Example Config | Dimensions | Parameters | Base Simulation |
|----------------|------------|------------|-----------------|
| `parameter_sweep_example.param` | 1D | J1xy | Simulated annealing |
| `field_sweep_example.param` | 1D | field_strength | Molecular dynamics |
| `2d_parameter_sweep_example.param` | 2D | J1xy × field | Simulated annealing |
| `3d_parameter_sweep_example.param` | 3D | K × Γ × field | Simulated annealing |
| `2dcs_chii_sweep.param` | 1D | Kminus_2y | 2DCS spectroscopy |
| `pump_amplitude_sweep.param` | 1D | pump_amplitude | Pump-probe |
| `2d_pump_probe_sweep_example.param` | 2D | pump × probe | Pump-probe |

**Key Features:**
- Support for 1D, 2D, 3D, and higher-dimensional sweeps
- Any Hamiltonian or simulation parameter can be swept
- MPI-parallelized distribution of sweep points
- Each sweep point runs independently
- Organized output directory structure

## How to Use

### 1. Single Simulation

```bash
# Compile first
cmake --build build -j$(nproc)

# Run simulation
./build/spin_solver example_configs/Kitaev/md_kitaev.param
```

### 2. Parallel Tempering (MPI)

```bash
# Run with N MPI processes (one per temperature replica)
mpirun -np 4 ./build/spin_solver example_configs/Pyrochlore/pt_pyrochlore.param
```

### 3. Parameter Sweeps (MPI)

```bash
# 1D sweep (sweep points distributed across MPI ranks)
mpirun -np 8 ./build/spin_solver example_configs/param_sweeps/parameter_sweep_example.param

# 2D sweep (creates grid of sweep points)
mpirun -np 16 ./build/spin_solver example_configs/param_sweeps/2d_parameter_sweep_example.param

# 3D phase diagram sweep
mpirun -np 32 ./build/spin_solver example_configs/param_sweeps/3d_parameter_sweep_example.param
```

### 4. Field Scans

```bash
# MPI processes will distribute field values
mpirun -np 20 ./build/spin_solver example_configs/Pyrochlore/field_scan.param
```

### 4. GPU-Accelerated Simulations

```bash
# Set use_gpu = true in the config file (build with -DENABLE_CUDA=ON)
./build/spin_solver example_configs/Kitaev/md_kitaev.param
```

## Configuration File Format

Config files use a simple `key = value` format:

```ini
# Comments start with #
parameter_name = value

# Arrays use commas
field_direction = 0,1,0

# Booleans
use_gpu = true
```

### Common Parameters

**All Systems:**
- `system`: `bcao_honeycomb`, `kitaev_honeycomb`, `pyrochlore`, `tmfeo3`
- `simulation_mode`: `simulated_annealing`, `molecular_dynamics`, `parallel_tempering`, `pump_probe`, `pump_probe_2dcs`
- `lattice_size`: Lx,Ly,Lz (integers)
- `output_dir`: Directory for output files

**Temperature/Annealing:**
- `T_start`: Starting temperature (K)
- `T_end`: Final temperature (K)
- `annealing_steps`: Number of MC sweeps
- `cooling_rate`: Exponential cooling factor (0-1)
- `overrelaxation_rate`: Frequency of overrelaxation moves

**Molecular Dynamics (Lattice systems):**
- `md_time_start`, `md_time_end`, `md_timestep`
- `md_save_interval`: output every `md_save_interval * md_timestep` time units; samples
  lie exactly on `md_time_start + k * dt_save` (also for adaptive integrators)
- `md_integrator` (an unknown name is a configuration error):
  - geometric, fixed step `md_timestep`, `|S_i|` exact — recommended for long runs:
    `spherical_midpoint` (symplectic implicit midpoint, any Hamiltonian, Langevin),
    `depondt` (explicit rotation Heun, Langevin),
    `color_split` / `color_split4` (sublattice Suzuki-Trotter, 2nd/4th order, exact energy
    conservation; no single-ion anisotropy, no damping or bath)
  - fixed-step Runge-Kutta: `euler`, `rk2`, `rk4`, `adams_bashforth`, `adams_moulton`
  - error-controlled (`md_timestep` is the initial step, tolerances `md_abs_tol`,
    `md_rel_tol`): `dopri5` (default), `bulirsch_stoer`, `rk5` (Cash-Karp), `rk78`
- `alpha_gilbert`: damping constant, default 0
- `damping_form`: `landau_lifshitz` (default; λ = α) or `gilbert` (precession and
  damping divided by 1 + α²)
- `langevin_temperature`: stochastic LLG bath temperature (k_B = 1), default 0; needs
  `alpha_gilbert > 0` and `spherical_midpoint` or `depondt`; samples the Gibbs state
- Output `sample_<trial>/trajectory.h5`: `/trajectory/{times, magnetization_*, spins,
  energy_density, max_norm_error}`, `/metadata/dt_save`; `final_spins.txt`
- `initial_spin_config`: used as-is in every trial (no annealing)
- Dynamical structure factor: `dssf_samples` (> 0 enables it), `dssf_q_points`
  (`h,k,l` triples in reciprocal-lattice units), `dssf_temperature` (default `T_end`),
  `dssf_t_equilibrate`, `dssf_t_decorrelate`, `dssf_alpha` (sampling thermostat),
  `dssf_hann_window`. Each sample is a Langevin-equilibrated state evolved without
  damping by `md_integrator` over `md_time_end - md_time_start`; output
  `sample_<trial>/dssf.h5`: `/dssf/{q, omega, S_re, S_im, S_err, S_static_re,
  S_static_im, classical_to_quantum}` (S^{ab}(q, ω) in the global frame, the
  frequency sum rule ∫ S dω = S(q) holds exactly)
- `use_gpu`: Enable CUDA acceleration

**Pump-Probe/2DCS:**
- `pump_direction`: Field direction vector(s). Can be:
  - Single 3-vector for all sublattices: `0,1,0`
  - Per-sublattice directions: `1,1,1,1,-1,-1,-1,1,-1,-1,-1,1` (4 sublattices × 3 components)
  - Directions are global-frame vectors; the drive acting on the spin variables of
    sublattice a is `F_a^T B` (F_a the sublattice frame, S_global = F_a S)
- `pump_amplitude`, `pump_width`, `pump_frequency`
- `pump_time`: Pump pulse center time
- `probe_amplitude`, `probe_width`, `probe_frequency`, `probe_time`, `probe_direction`:
  the probe of `pump_probe` runs (set `probe_amplitude = 0` for a pump-only run)
- `tau_start`, `tau_end`, `tau_step`: Delay time scan (2DCS); every trajectory is sampled
  on `md_time_start + k * md_timestep`, so `M_NL = M01 - M0 - M1` is defined sample by sample
- `reuse_m0_for_m1`, `stationarity_tol`: synthesise M1 by time translation when the
  ground state is stationary (relative torque below the tolerance), the delay is a
  multiple of `md_timestep` and the probe window starts after `md_time_start`
- `pump_probe_abs_tol`, `pump_probe_rel_tol`: tolerances of the error-controlled integrators

## Advanced Features

### Twist Boundary Conditions

```ini
use_twist_boundary = true
```

### Gaussian Spin Updates

```ini
gaussian_move = true
```

### Custom g-tensors (BCAO)

```ini
g_factor = 4.8,4.85,2.5  # gx, gy, gz
```

### Mixed Lattice Parameters (TmFeO3)

```ini
# SU(2) spins (Fe)
J1ab = 4.92
Kminus_2y = 0.05

# SU(3) spins (Tm)
e1 = 0.97
e2 = 3.97
tm_alpha_scale = 1.0
tm_beta_scale = 1.0
```

## Validation

These configurations were checked against the per-material programs they replaced (`legacy/run_scripts`, kept at tag `pre-prune-2026-12`). Key checks:

1. ✅ **Energy Matching**: Ground state energies match within numerical precision
2. ✅ **Spin Configurations**: Equilibrium spin patterns are identical
3. ✅ **Observables**: Magnetization, structure factors, correlation functions agree
4. ✅ **Dynamics**: MD trajectories follow the same evolution

## Troubleshooting

### MPI Issues
```bash
# Check MPI processes
mpirun -np 4 hostname

# Run with debugging
mpirun -np 4 --mca btl_base_verbose 10 ./build/spin_solver config.param
```

### CUDA Issues
```bash
# Check available GPUs
nvidia-smi

# Disable CUDA if needed
use_gpu = false
```

### File Not Found
```bash
# Use absolute paths
./build/spin_solver $(pwd)/example_configs/Kitaev/md_kitaev.param
```

## Creating New Configurations

1. Copy an existing config from the appropriate system directory
2. Modify parameters as needed
3. Run with `./build/spin_solver your_config.param`
4. Check `output_dir/simulation_parameters.txt` for verification

## References

- Source code: `/src/apps/spin_solver.cpp`
- Build instructions: `CMakeLists.txt`
