#ifndef SPIN_CONFIG_H
#define SPIN_CONFIG_H

#include <string>
#include <array>
#include <cstdint>
#include <vector>
#include <map>
#include <set>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <iostream>
#include <filesystem>
#include <algorithm>
#include <cmath>

using namespace std;

// Enum for lattice/system types
enum class SystemType {
    HONEYCOMB_BCAO,           // Ba3CoAl2O9 honeycomb
    HONEYCOMB_KITAEV,         // Generic Kitaev honeycomb
    PYROCHLORE,               // Pyrochlore lattice (Kramers)
    PYROCHLORE_NON_KRAMER,    // Pyrochlore lattice (non-Kramers, Jpm/Jzz/Jpmpm)
    TMFEO3,                   // TmFeO3 (mixed SU2+SU3)
    TMFEO3_FE,                // TmFeO3 Fe-only (SU2 only, no Tm)
    TMFEO3_TM,                // TmFeO3 Tm-only (SU3 only, no Fe)
    NCTO,                     // NCTO spin-phonon coupled honeycomb
    TRIANGULAR_ANISOTROPIC,   // NMAO triangular: Jzz, Jpm, Jpmpm, Jzpm (YbMgGaO4-type)
    SPIN_MODEL,               // Any spin model from a spin_model/1 file (model_file), in its classical limit
    CUSTOM                    // Never implemented: rejected, use SPIN_MODEL (docs/SPIN_MODEL.md)
};

// Enum for simulation methods
enum class SimulationType {
    SIMULATED_ANNEALING,
    PARALLEL_TEMPERING,
    MOLECULAR_DYNAMICS,
    PUMP_PROBE,
    TWOD_COHERENT_SPECTROSCOPY,  // 2DCS / pump-probe spectroscopy
    PARAMETER_SWEEP,             // Sweep over any Hamiltonian parameter
    POPULATION_ANNEALING,        // Annealing of a replica population with Boltzmann resampling
    KINETIC_BARRIER_ANALYSIS,    // removed mode (GNEB barriers): its names are refused by validation_errors()
    CUSTOM
};

// Configuration structure for spin simulations
struct SpinConfig {
    // System specification
    SystemType system = SystemType::HONEYCOMB_BCAO;
    array<size_t, 3> lattice_size = {24, 24, 1};   // system = spin_model: 1,1,1 (the file lists every site)
    float spin_length = 1.0;
    // system = spin_model: the spin_model/1 file (explicit form, JSON) and the
    // classical spin length, "S" (|S_i| = S_i, default) or "quantum"
    // (|S_i| = sqrt(S_i(S_i+1))). See docs/SPIN_MODEL.md.
    string model_file = "";
    string model_spin_length = "S";
    float spin_length_su3 = 1.0;  // Magnitude of SU(3) spin vectors (for mixed lattice systems)
    
    // Simulation method
    SimulationType simulation = SimulationType::SIMULATED_ANNEALING;
    
    // General simulation parameters
    int num_trials = 1;
    // Master RNG seed. 0 = draw one from std::random_device on rank 0 (it is
    // printed and written to the output directory so the run can be repeated).
    uint64_t seed = 0;
    // Local Monte Carlo update: "metropolis" (uniform proposals; Gaussian if
    // gaussian_move = true), "gaussian" (adaptive-width Gaussian proposals)
    // or "heat_bath" (rejection-free, SO(3) spins).
    std::string local_update = "metropolis";
    // State space of the SU(3) (qutrit) sites in Monte Carlo (MixedLattice and
    // 8-component Lattice systems such as tmfeo3_tm): "cp2" (pure states,
    // Fubini-Study measure), "sphere" (legacy S^7 of radius spin_length_su3 /
    // spin_length); empty = cp2, or sphere under su3_legacy_convention.
    // See docs/MIGRATION.md.
    std::string su3_mc_manifold = "";
    string output_dir = "output";
    double initial_step_size = 0.5;
    bool use_twist_boundary = false;
    size_t twist_sweep_count = 100;  // Number of twist boundary sweeps per MC sweep
    
    // Temperature parameters
    double T_start = 10.0;
    double T_end = 0.001;
    size_t annealing_steps = 100000;
    size_t equilibration_steps = 1000;
    double cooling_rate = 0.9;
    bool gaussian_move = false;
    bool save_observables = true;
    bool deterministic = false;
    bool T_zero = false;
    size_t n_deterministics = 1000;
    bool adiabatic_phonons = false;  // If true, relax phonons at each temperature step (Born-Oppenheimer)
    bool relax_phonons = true;       // If true, relax phonons to equilibrium before dynamics (ignored if adiabatic_phonons is true)
    bool phonon_only_relax = false;  // If true, only relax phonons without updating spins in relax_joint
    
    // Molecular dynamics parameters
    double md_time_start = 0.0;
    double md_time_end = 100.0;
    double md_timestep = 0.01;
    size_t md_save_interval = 1;  // MD output spacing dt_save = md_save_interval * md_timestep
    // Integrators (Lattice family; parsed once, an unknown name is an error —
    // see dynamics/ode_method.h). MD output is always on the uniform grid
    // md_time_start + k dt_save; pump-probe/2DCS output on md_time_start + k md_timestep.
    //   geometric, fixed step md_timestep, |S_i| exact (recommended for long runs):
    //   spherical_midpoint - implicit midpoint on the sphere: symplectic, no energy
    //                        drift, any Hamiltonian, Langevin-capable
    //   depondt            - explicit rotation Heun, 2nd order, Langevin-capable
    //   color_split(4)     - sublattice Suzuki-Trotter splitting (2nd/4th order), exact
    //                        energy conservation; no single-ion anisotropy, alpha = T = 0
    //   fixed-step Runge-Kutta / multistep (step md_timestep):
    //   euler, rk2/midpoint, rk4, adams_bashforth/ab, adams_moulton/am
    //   error-controlled (md_timestep = initial step; md_*_tol / pump_probe_*_tol):
    //   dopri5 (default) and bulirsch_stoer/bs use dense output;
    //   rk5/rkck54 (= rk54/rkf54, Cash-Karp 5(4)) and rk78/rkf78 step onto each sample.
    //   rosenbrock4 / implicit_euler were removed (dense N x N Jacobian): use spherical_midpoint.
    // Related Hamiltonian-style keys read by the dynamics runners:
    //   alpha_gilbert        - damping (Landau-Lifshitz form, lambda = alpha), default 0
    //   langevin_temperature - stochastic LLG bath temperature (k_B = 1), default 0;
    //                          needs alpha_gilbert > 0 and spherical_midpoint/depondt
    string md_integrator = "dopri5";
    // Normalisation of the damped equation of motion (Lattice): "landau_lifshitz"
    // (dS/dt = S x B - (alpha/s) S x (S x B), default) or "gilbert" (the same
    // divided by 1 + alpha^2).
    string damping_form = "landau_lifshitz";
    // Dynamical structure factor (Lattice, simulation_mode = molecular_dynamics):
    // dssf_samples > 0 replaces the single trajectory per trial by S^{ab}(q, w)
    // from dssf_samples thermal states at dssf_temperature (Langevin sampling with
    // damping dssf_alpha), each evolved by md_integrator for md_time_end -
    // md_time_start, sampled every md_save_interval * md_timestep; output
    // sample_<trial>/dssf.h5 (see Lattice::dynamical_structure_factor).
    size_t dssf_samples = 0;
    vector<vector<double>> dssf_q_points;  // (h, k, l) in units of the reciprocal lattice vectors
    double dssf_temperature = -1.0;        // < 0: use T_end
    double dssf_t_equilibrate = 50.0;
    double dssf_t_decorrelate = 10.0;
    double dssf_alpha = 0.1;
    bool dssf_hann_window = true;
    bool use_gpu = false;

    // ----------------------------------------------------------------
    // Adaptive ODE tolerances (Ingredient XVIII).
    //
    // The previous defaults were a hard-coded 1e-10 inside the
    // pump-probe / 2DCS drivers and 1e-6 inside the MD driver. The
    // 1e-10 spectroscopy default was overkill: typical 2DCS responses
    // are ~10⁻³ of |M|, so ~5 significant figures in the trajectory
    // (≈ 10⁻⁸ abs) is more than the analysis needs. With dopri5 the
    // accepted step size scales as dt ∝ tol^{1/5}, so relaxing
    // tol from 1e-10 to 1e-8 gives ~2.5× larger steps and a
    // matching ~2.5× fewer RHS calls per integration.
    //
    // Users can restore tighter tolerances per-run via the params
    // file (`pump_probe_abs_tol = 1e-10`, `pump_probe_rel_tol = 1e-10`).
    // ----------------------------------------------------------------
    double md_abs_tol = 1e-6;            ///< abs tol for run_molecular_dynamics
    double md_rel_tol = 1e-6;            ///< rel tol for run_molecular_dynamics
    double pump_probe_abs_tol = 1e-8;    ///< abs tol for *_pulse_drive (2DCS / pump-probe)
    double pump_probe_rel_tol = 1e-8;    ///< rel tol for *_pulse_drive (2DCS / pump-probe)
    
    // Parallel tempering parameters
    size_t num_replicas = 8;
    size_t pt_sweeps_per_exchange = 10;  // deprecated alias of pt_exchange_frequency (was never read)
    size_t pt_exchange_frequency = 50;   // MC steps between DEO exchange rounds (1-10 is usually best)
    size_t pt_equilibration_steps = 0;   // MC steps before measuring (0 = annealing_steps)
    size_t pt_measurement_steps = 0;     // MC steps while measuring (0 = annealing_steps)
    size_t overrelaxation_rate = 0;
    size_t probe_rate = 2000;
    vector<int> ranks_to_write = {0};
    int pt_ranks_per_point = 0;  // Number of MPI ranks per sweep point for parallel tempering (0 = auto)
    bool pt_accumulate_correlations = false;  // Accumulate real-space correlations for S(q)
    size_t pt_n_bond_types = 3;               // Number of bond types for dimer correlations
    
    // Population annealing (simulation = population_annealing; T_start / T_end
    // bound the schedule, see mc/population_annealing.h)
    size_t pa_population = 1000;         // replicas over all ranks
    size_t pa_sweeps = 10;               // MC steps per replica and temperature
    size_t pa_temperatures = 100;        // schedule points T_start..T_end (linear_beta / geometric)
    string pa_schedule = "linear_beta";  // linear_beta | geometric | adaptive
    double pa_target_ess = 0.9;          // adaptive: effective sample size kept by every step
    size_t pa_max_temperatures = 100000; // adaptive: cap on the number of steps

    // Optimized temperature grid parameters
    bool pt_optimize_temperatures = true;          // Tune the ladder before the production run
    string pt_temperature_optimizer = "nrpt";      // "nrpt" (equal rejection, Syed et al. JRSS-B 2022) or
                                                   // "katzgraber" (label-flow feedback, J. Stat. Mech. P03018);
                                                   // "gradient" (removed) maps to nrpt with a warning
    double pt_target_acceptance = 0.45;            // Unused by the tuners (mean acceptance is fixed by R and the range)
    size_t pt_optimization_warmup = 500;           // Warm-up MC steps before tuning
    size_t pt_optimization_sweeps = 500;           // MC steps of the first tuning round (doubles per round, up to 16x)
    size_t pt_optimization_iterations = 20;        // Maximum number of tuning rounds
    double pt_optimization_tolerance = 0.05;       // Stop when no temperature moves more than this x its spacing
    
    // Pump-probe parameters (SU2 / default)
    string pump_table_file = "";  // Optional two-column pulse table for mixed 2DCS
    double pump_amplitude = 1.0;
    double pump_width = 10.0;
    double pump_frequency = 0.0;
    double pump_time = 0.0;
    vector<vector<double>> pump_directions = {{0, 1, 0}};  // Per-sublattice pump directions (general, dimension inferred from lattice)
    vector<vector<double>> pump_directions_2 = {};  // Optional distinct SU2 direction for the SECOND (probe @ tau) pulse in 2DCS. Empty = same as pump_directions.
    
    // SU3-specific pump parameters (for mixed lattice systems)
    double pump_amplitude_su3 = 1.0;
    double pump_width_su3 = 10.0;
    double pump_frequency_su3 = 0.0;
    double pump_frequency_su3_2 = 0.0;  // Optional 2nd SU3 carrier color (two-color CEF drive); 0 = single color
    vector<vector<double>> pump_directions_su3 = {{0, 0, 1, 0, 0, 0, 0, 0}};  // Per-sublattice pump directions for SU3 sublattice in mixed systems
    vector<vector<double>> pump_directions_su3_2 = {};  // Optional distinct SU3 direction for the SECOND (probe @ tau) pulse in 2DCS. Empty = same as pump_directions_su3.
    bool auto_su3_pump = false;  // Auto-compute SU3 pulse from physical 3D direction using mu_act and g_ratio_tm
    
    double probe_amplitude = 0.1;
    double probe_width = 10.0;
    double probe_frequency = 0.0;
    double probe_time = 50.0;
    vector<double> probe_direction = {0, 1, 0};  // Probe direction (dimension inferred from lattice)
    
    // 2DCS spectroscopy parameters (delay time scan)
    double tau_start = -200.0;
    double tau_end = 200.0;
    double tau_step = 1.0;
    bool parallel_tau = true;  // If true, parallelize tau loop across MPI ranks when num_trials == 1

    // ============================================================
    // 2DCS performance optimisations (W1, W2, W3) — see
    // docs/optimization_notes.tex Ingredient XV.
    //
    // All three are SAFE BY CONSTRUCTION when the underlying dynamics
    // is deterministic LLG from a true ground state (the standard
    // T = 0 spectroscopy use case). They cut the wall-time of a 2DCS
    // scan by ≈ 3-6× without changing physics:
    //   - W1: build M1(τ) by time-shifting M0 instead of integrating
    //     a fresh single-pulse trajectory per τ. Guarded by a
    //     stationarity check so finite-T / non-equilibrium runs
    //     transparently fall back to integration.
    //   - W2: parallelise the τ loop over OpenMP threads on a single
    //     node (orthogonal to and composable with MPI tau-parallelism).
    //   - W3: chunk each integrator call into pulse-active and free-
    //     evolution segments and let the controlled stepper take
    //     larger steps in the free segments.
    // ============================================================
    bool reuse_m0_for_m1 = true;        // W1: opt-in time-shift of M0 → M1(τ).
                                        //     Disabled automatically if the ground
                                        //     state is not stationary (max ‖dS/dt‖_∞
                                        //     > stationarity_tol).
    double stationarity_tol = 1e-6;     // W1 guard: treat the configuration as an
                                        //     equilibrium below this residual (Lattice:
                                        //     relative torque max|S x H| / max(|S||H|);
                                        //     MixedLattice/PhononLattice: max |dS/dt|).
    bool pulse_window_chunking = true;  // W3: split each integration around the
                                        //     pulse window (MixedLattice/PhononLattice;
                                        //     ignored by Lattice, which integrates each
                                        //     trajectory once on the exact time grid).
    int pump_probe_omp_threads = 0;     // W2: outer OpenMP threads for the τ loop
                                        //     in the non-MPI / single-rank entry
                                        //     point. 0 = use all available threads.
    
    // Parameter sweep parameters
    string sweep_parameter = "";      // Name of parameter to sweep (deprecated, use sweep_parameters)
    double sweep_start = 0.0;          // Starting value (deprecated)
    double sweep_end = 1.0;            // Ending value (deprecated)
    double sweep_step = 0.1;           // Step size (deprecated)
    
    // N-dimensional parameter sweep
    vector<string> sweep_parameters;   // Names of parameters to sweep
    vector<double> sweep_starts;       // Starting values for each parameter
    vector<double> sweep_ends;         // Ending values for each parameter
    vector<double> sweep_steps;        // Step sizes for each parameter
    
    SimulationType sweep_base_simulation = SimulationType::SIMULATED_ANNEALING;  // Simulation to run at each sweep point
    
    // GNEB kinetic barrier analysis parameters
    size_t gneb_n_images = 16;              // Number of images on the MEP
    double gneb_spring_constant = 1.0;      // Spring constant for NEB
    size_t gneb_max_iterations = 1000;      // Maximum GNEB iterations
    double gneb_force_tolerance = 1e-4;     // Convergence tolerance on force
    double gneb_step_size = 0.01;            // FIRE initial dt / steepest descent step
    double gneb_fire_dtmax = 0.5;            // FIRE maximum dt
    double gneb_max_strain_amplitude = 10.0;  // Maximum allowed strain amplitude in GNEB
    size_t gneb_climbing_start = 100;        // Iteration to enable climbing image
    size_t gneb_redistribution_freq = 0;     // Path redistribution interval (0=disabled)
    bool gneb_use_climbing_image = true;    // Use climbing image NEB
    double gneb_climbing_threshold = 0.1;   // When to switch to climbing image
    size_t gneb_analysis_steps = 100;       // Number of time steps for barrier evolution analysis
    double gneb_phonon_amplitude_max = 1.0; // Maximum phonon amplitude for sweep
    bool gneb_save_path_evolution = true;   // Save MEP at each time step
    string gneb_initial_state_file = "";    // Path to initial state config (if empty, will anneal)
    string gneb_final_state_file = "";      // Path to final state config (if empty, will anneal)
    
    // GNEB strain sweep parameters
    bool gneb_strain_sweep = false;         // Enable barrier vs external strain sweep
    size_t gneb_n_strain_steps = 20;        // Number of strain steps in sweep
    double gneb_strain_max = -1.0;          // Max external strain amplitude (-1 = auto from zigzag relaxation)
    double gneb_strain_direction = 0.0;     // Angle of Eg strain in radians (0 = Eg1 only, π/6 = 30°, etc.)
    int gneb_zigzag_domain = 2;             // Zigzag domain for bias: 0=x, 1=y, 2=z
    bool gneb_fixed_strain = true;          // Use fixed strain (true) vs adiabatic relaxation (false)
    bool gneb_dynamic_strain = false;       // Use GNEBStrainOptimizer: strain as dynamic GNEB DOF
    bool gneb_adiabatic_strain = false;      // Born-Oppenheimer: relax strain at each GNEB step
    bool gneb_pin_Eg2_zero = false;          // Pin ε_Eg2=0 in BO relaxation (constrain MEP to single C₃ channel)
    bool gneb_polish_endpoints = true;       // Relax loaded endpoint spins to nearest local min on adiabatic PES before GNEB
    size_t gneb_polish_max_iter = 2000;      // Max FIRE iterations for endpoint polish
    double gneb_polish_force_tol = 1e-5;     // Force tolerance for endpoint polish (projected |∇E|)
    double gneb_weight_strain = 1.0;        // Metric weight for strain vs spin distance in dynamic strain GNEB
    string gneb_initial_path_dir = "";       // Directory with intermediate spin_strain_config files for initial path
    
    // Fixed-strain annealing parameters (Born-Oppenheimer scan)
    bool fix_strain = false;                // If true, hold strain fixed during annealing (no relax_strain)
    double external_strain_Eg1 = 0.0;       // Fixed Eg1 strain component: ε_xx = Eg1, ε_yy = -Eg1
    double external_strain_Eg2 = 0.0;       // Fixed Eg2 strain component: ε_xy = Eg2
    
    // Static drive force on Eg phonon (for GNEB barrier calculations)
    // H_drive = -Σ_b [F1 * Q_Eg1(b) + F2 * Q_Eg2(b)]
    // where Q_Eg1 = (ε_xx - ε_yy)/2, Q_Eg2 = ε_xy
    double drive_F_Eg1 = 0.0;              // Drive force along Eg1 (orthorhombic)
    double drive_F_Eg2 = 0.0;              // Drive force along Eg2 (monoclinic)
    
    // Field parameters
    double field_strength = 0.0;
    vector<double> field_direction = {0, 1, 0};  // Field direction (dimension inferred from lattice)
    vector<double> g_factor = {1.0, 1.0, 1.0};  // g-factors or anisotropy (dimension inferred from lattice)
    
    // Hamiltonian parameters (generic storage for system-specific parameters)
    map<string, double> hamiltonian_params;
    
    // Initial configuration
    string initial_spin_config = "";  // Empty means random
    string local_field_config = "";   // Directions file for the local_field_h triple-q stabiliser (empty: loaded spins)
    string pinning_field_config = ""; // Optional rows: site Bx By Bz
    string nn_exchange_disorder_config = ""; // Optional rows: site partner scale
    string nn_exchange_channel_disorder_config = ""; // Optional rows: site partner dJ dK dGamma dGammap
    string plaquette_j7_disorder_config = ""; // Optional rows: plaquette_index dJ7
    bool use_ferromagnetic_init = false;
    vector<double> ferromagnetic_direction = {0, 0, 1};  // Ferromagnetic init direction (dimension inferred from lattice)

    // Initial state of the dynamics modes (molecular_dynamics, pump_probe; SU(2)
    // Lattice systems). "seed" (default): the loaded or prepared configuration.
    // "wigner": truncated-Wigner start, each trial an independent sample of the
    // loaded seed (initial_spin_config) plus Gaussian linear-spin-wave
    // fluctuations with n_B + 1/2 quanta per mode (docs/WIGNER_START.md).
    string initial_state = "seed";
    double wigner_T = 0.0;            // temperature of n_B (k_B = 1); 0 = zero-point fluctuations only
    uint64_t wigner_seed = 0;         // sample streams; 0 = derived from seed
    double wigner_cutoff = 0.0;       // modes with energy <= cutoff stay at the seed; 0 = refuse zero-energy modes
    double wigner_spin_S = 0.0;       // spin S of the expansion; 0 = the classical spin length
    double wigner_torque_tol = 1e-4;  // accepted transverse energy gradient at the seed (relative)
    
    // MPI parameters
    bool use_mpi = true;

    // Escape hatch for keys this version does not know (e.g. read by an external
    // tool): store them as Hamiltonian parameters with a warning instead of
    // rejecting the file. Off by default, so a typo is an error.
    bool allow_unknown_keys = false;

    // ----------------------------------------------------------------
    // Key/value interface. Every key a config file may contain is either
    //   - a typed key (a field above, possibly under an alias such as
    //     `dt` for md_timestep), or
    //   - a registered Hamiltonian parameter: a key read through get_param /
    //     has_param by a unit-cell builder, a model factory or a runner
    //     (see is_hamiltonian_key; the registry lives in spin_config.cpp and
    //     tests/test_config.cpp checks it against the sources).
    // ----------------------------------------------------------------

    /**
     * Parse a configuration file (`key = value` or `key: value` lines, `#`
     * comments). Every line goes through set(). Unknown keys are an error
     * naming file, line and the nearest known key, unless allow_unknown_keys
     * is set. Throws std::runtime_error. `verbose` prints warnings
     * (deprecated keys, duplicates); MPI callers pass rank == 0.
     */
    static SpinConfig from_file(const string& filename, bool verbose = true);

    /// Same as from_file for configuration text; `source` names it in messages.
    static SpinConfig from_string(const string& text, const string& source = "<string>",
                                  bool verbose = true);

    /**
     * Set one key from its text value: the single entry point shared by the
     * file parser and parameter sweeps. Returns false, changing nothing, when
     * `key` is neither a typed key nor a registered Hamiltonian parameter.
     * Throws std::invalid_argument naming the key for a malformed value
     * (integers accept "1e5" or "100000.0" only when integral and in range;
     * booleans are true/false/yes/no/on/off/1/0).
     */
    bool set(const string& key, const string& value);

    /// set() with a numeric value printed losslessly (%.17g); throws
    /// std::invalid_argument for an unknown key (with a suggestion).
    void set_value(const string& key, double value);

    /// Canonical text of a typed key or Hamiltonian parameter, as written by
    /// to_file (accepted by set). Throws std::invalid_argument if unknown/unset.
    string get(const string& key) const;

    /// Canonical names of every typed key, in to_file order.
    static vector<string> typed_keys();
    /// Typed key or alias.
    static bool is_typed_key(const string& key);
    /// Registered Hamiltonian / model parameter (literal name or a key family
    /// such as mode<i>_omega, Kminus<orbit>_<lambda><axis>).
    static bool is_hamiltonian_key(const string& key);
    static bool is_known_key(const string& key) { return is_typed_key(key) || is_hamiltonian_key(key); }
    /// Nearest known key by edit distance, or "" if nothing is close.
    static string suggest_key(const string& key);

    /// Write every typed key and Hamiltonian parameter at full precision;
    /// from_file(to_file(c)) reproduces c.
    void to_file(const string& filename) const;
    void write(std::ostream& out) const;

    // Get specific Hamiltonian parameters with defaults
    double get_param(const string& key, double default_val = 0.0) const {
        auto it = hamiltonian_params.find(key);
        return (it != hamiltonian_params.end()) ? it->second : default_val;
    }

    bool has_param(const string& key) const {
        return hamiltonian_params.find(key) != hamiltonian_params.end();
    }

    // Keys given explicitly (canonical names, typed fields included), so a caller can
    // tell "absent, use the model default" from "set to the generic SpinConfig default".
    std::set<string> explicit_keys;
    bool was_set(const string& key) const {
        return explicit_keys.count(key) > 0 || has_param(key);
    }

    // Set Hamiltonian parameter (programmatic use; no registry check)
    void set_param(const string& key, double value) {
        hamiltonian_params[key] = value;
    }

    /// One axis of a parameter sweep: the key and its grid.
    struct SweepAxis {
        string name;
        vector<double> values;
    };
    /// Validated sweep axes (sweep_parameters with their grids, see sweep_grid);
    /// throws std::invalid_argument if the sweep keys are inconsistent.
    vector<SweepAxis> sweep_axes() const;

    /// Every problem that would make a run fail, hang or silently misbehave
    /// (empty = valid). Pure: no output, identical on every MPI rank.
    vector<string> validation_errors() const;

    // Validate configuration (prints validation_errors() to stderr)
    bool validate() const;

    // Print configuration
    void print() const;
};

/// Simulation types implemented for a system (the driver's dispatch table).
bool simulation_supported(SystemType system, SimulationType simulation);

/**
 * Grid of a parameter sweep built by index: n = llround((end - start) / step) + 1
 * points start + k * step, so the endpoint is kept and no round-off accumulates
 * (repeated addition dropped 2.0 from 0 -> 2 step 0.1). Throws
 * std::invalid_argument for a non-finite value, step == 0, a step pointing away
 * from `end`, or a range that is not a whole number of steps (to 1e-6 steps).
 */
vector<double> sweep_grid(double start, double end, double step, const string& name = "sweep");

// Utility functions for parsing
inline string trim(const string& str) {
    size_t first = str.find_first_not_of(" \t\n\r");
    if (first == string::npos) return "";
    size_t last = str.find_last_not_of(" \t\n\r");
    return str.substr(first, last - first + 1);
}

inline SystemType parse_system(const string& str) {
    string s = trim(str);
    if (s == "honeycomb_bcao" || s == "HONEYCOMB_BCAO" || s == "BCAO") return SystemType::HONEYCOMB_BCAO;
    if (s == "honeycomb_kitaev" || s == "HONEYCOMB_KITAEV" || s == "KITAEV") return SystemType::HONEYCOMB_KITAEV;
    if (s == "pyrochlore" || s == "PYROCHLORE") return SystemType::PYROCHLORE;
    if (s == "pyrochlore_non_kramer" || s == "PYROCHLORE_NON_KRAMER" || s == "non_kramer") return SystemType::PYROCHLORE_NON_KRAMER;
    if (s == "tmfeo3" || s == "TMFEO3" || s == "TmFeO3") return SystemType::TMFEO3;
    if (s == "tmfeo3_fe" || s == "TMFEO3_FE" || s == "TmFeO3_Fe") return SystemType::TMFEO3_FE;
    if (s == "tmfeo3_tm" || s == "TMFEO3_TM" || s == "TmFeO3_Tm") return SystemType::TMFEO3_TM;
    if (s == "ncto" || s == "NCTO" || s == "Na2Co2TeO6") return SystemType::NCTO;
    if (s == "triangular_anisotropic" || s == "TRIANGULAR_ANISOTROPIC" ||
        s == "triangular" || s == "nmao") return SystemType::TRIANGULAR_ANISOTROPIC;
    if (s == "spin_model" || s == "SPIN_MODEL") return SystemType::SPIN_MODEL;
    if (s == "custom" || s == "CUSTOM") return SystemType::CUSTOM;
    throw runtime_error("Unknown system type: " + str);
}

/**
 * Convert SystemType enum to string (inverse of parse_system)
 */
inline string system_type_to_string(SystemType sys) {
    switch (sys) {
        case SystemType::HONEYCOMB_BCAO: return "honeycomb_bcao";
        case SystemType::HONEYCOMB_KITAEV: return "honeycomb_kitaev";
        case SystemType::PYROCHLORE: return "pyrochlore";
        case SystemType::PYROCHLORE_NON_KRAMER: return "pyrochlore_non_kramer";
        case SystemType::TMFEO3: return "tmfeo3";
        case SystemType::TMFEO3_FE: return "tmfeo3_fe";
        case SystemType::TMFEO3_TM: return "tmfeo3_tm";
        case SystemType::NCTO: return "ncto";
        case SystemType::TRIANGULAR_ANISOTROPIC: return "triangular_anisotropic";
        case SystemType::SPIN_MODEL: return "spin_model";
        case SystemType::CUSTOM: return "custom";
        default: return "unknown";
    }
}

inline SimulationType parse_simulation(const string& str) {
    string s = trim(str);
    if (s == "simulated_annealing" || s == "SA" || s == "annealing") return SimulationType::SIMULATED_ANNEALING;
    if (s == "parallel_tempering" || s == "PT" || s == "tempering") return SimulationType::PARALLEL_TEMPERING;
    if (s == "molecular_dynamics" || s == "MD" || s == "dynamics") return SimulationType::MOLECULAR_DYNAMICS;
    if (s == "pump_probe" || s == "PUMP_PROBE" || s == "pump-probe") return SimulationType::PUMP_PROBE;
    if (s == "2dcs" || s == "2DCS" || s == "spectroscopy" || s == "pump_probe_spectroscopy") return SimulationType::TWOD_COHERENT_SPECTROSCOPY;
    if (s == "parameter_sweep" || s == "PARAMETER_SWEEP" || s == "sweep") return SimulationType::PARAMETER_SWEEP;
    if (s == "population_annealing" || s == "PA" || s == "pa") return SimulationType::POPULATION_ANNEALING;
    if (s == "kinetic_barrier" || s == "KINETIC_BARRIER" || s == "gneb" || s == "GNEB" || s == "barrier_analysis") return SimulationType::KINETIC_BARRIER_ANALYSIS;
    if (s == "custom" || s == "CUSTOM") return SimulationType::CUSTOM;
    throw runtime_error("Unknown simulation type: " + str);
}

/**
 * Parse a vector of doubles from a comma-separated string (general dimension)
 * Format: "1,0,0" or "[1, 0, 0]" or "(1, 0, 0)"
 */
inline vector<double> parse_vector(const string& str) {
    vector<double> vec;
    string s = trim(str);
    // Remove parentheses and brackets
    s.erase(std::remove(s.begin(), s.end(), '('), s.end());
    s.erase(std::remove(s.begin(), s.end(), ')'), s.end());
    s.erase(std::remove(s.begin(), s.end(), '['), s.end());
    s.erase(std::remove(s.begin(), s.end(), ']'), s.end());
    
    stringstream ss(s);
    string item;
    while (getline(ss, item, ',')) {
        string trimmed = trim(item);
        if (!trimmed.empty()) {
            vec.push_back(stod(trimmed));
        }
    }
    return vec;
}

// Legacy function for backwards compatibility
inline array<double, 3> parse_vector3(const string& str) {
    vector<double> v = parse_vector(str);
    array<double, 3> vec = {0, 0, 0};
    for (size_t i = 0; i < min(v.size(), size_t(3)); ++i) {
        vec[i] = v[i];
    }
    return vec;
}

inline array<size_t, 3> parse_size_vector3(const string& str) {
    array<size_t, 3> vec = {0, 0, 0};
    string s = trim(str);
    s.erase(std::remove(s.begin(), s.end(), '('), s.end());
    s.erase(std::remove(s.begin(), s.end(), ')'), s.end());
    s.erase(std::remove(s.begin(), s.end(), '['), s.end());
    s.erase(std::remove(s.begin(), s.end(), ']'), s.end());
    
    stringstream ss(s);
    string item;
    int i = 0;
    while (getline(ss, item, ',') && i < 3) {
        vec[i++] = stoull(trim(item));
    }
    return vec;
}

/**
 * Parse a list of N-vectors from a comma-separated string (general dimension)
 * The dimension is inferred from the specified spin_dim parameter.
 * Supports two formats:
 * 1. Single vector: "1,0,0" -> applies to all sublattices
 * 2. Multiple vectors: "1,0,0,0,1,0,-1,0,0" -> one per sublattice (for spin_dim=3)
 * 
 * @param str Input string with comma-separated values
 * @param spin_dim Dimension of each vector (e.g., 3 for SU2, 8 for SU3)
 * @return Vector of vectors, each with spin_dim components
 */
inline vector<vector<double>> parse_vectorN_list(const string& str, size_t spin_dim) {
    vector<vector<double>> result;
    string s = trim(str);
    // Remove parentheses and brackets
    s.erase(std::remove(s.begin(), s.end(), '('), s.end());
    s.erase(std::remove(s.begin(), s.end(), ')'), s.end());
    s.erase(std::remove(s.begin(), s.end(), '['), s.end());
    s.erase(std::remove(s.begin(), s.end(), ']'), s.end());
    
    // Parse all values
    vector<double> values;
    stringstream ss(s);
    string item;
    while (getline(ss, item, ',')) {
        string trimmed = trim(item);
        if (!trimmed.empty()) {
            values.push_back(stod(trimmed));
        }
    }
    
    // Group into N-vectors
    if (values.size() % spin_dim != 0) {
        throw runtime_error("pump_direction must have a multiple of " + to_string(spin_dim) + 
                           " values (got " + to_string(values.size()) + ")");
    }
    
    for (size_t i = 0; i < values.size(); i += spin_dim) {
        vector<double> vec(spin_dim);
        for (size_t j = 0; j < spin_dim; ++j) {
            vec[j] = values[i + j];
        }
        result.push_back(vec);
    }
    
    return result;
}

/**
 * Parse a list of vectors from a comma-separated string (dimension auto-detected from total count)
 * If total values divisible by expected_dim, use that; otherwise treat all values as one vector.
 */
inline vector<vector<double>> parse_vectorN_list_auto(const string& str, size_t expected_dim = 3) {
    vector<vector<double>> result;
    string s = trim(str);
    // Remove parentheses and brackets
    s.erase(std::remove(s.begin(), s.end(), '('), s.end());
    s.erase(std::remove(s.begin(), s.end(), ')'), s.end());
    s.erase(std::remove(s.begin(), s.end(), '['), s.end());
    s.erase(std::remove(s.begin(), s.end(), ']'), s.end());
    
    // Parse all values
    vector<double> values;
    stringstream ss(s);
    string item;
    while (getline(ss, item, ',')) {
        string trimmed = trim(item);
        if (!trimmed.empty()) {
            values.push_back(stod(trimmed));
        }
    }
    
    if (values.empty()) {
        return result;
    }
    
    // If divisible by expected_dim, group accordingly
    if (values.size() % expected_dim == 0) {
        for (size_t i = 0; i < values.size(); i += expected_dim) {
            vector<double> vec(expected_dim);
            for (size_t j = 0; j < expected_dim; ++j) {
                vec[j] = values[i + j];
            }
            result.push_back(vec);
        }
    } else {
        // Otherwise, treat the whole thing as a single vector
        result.push_back(values);
    }
    
    return result;
}

// Legacy function for backwards compatibility (parse_vector3_list)
inline vector<array<double, 3>> parse_vector3_list(const string& str) {
    auto vecs = parse_vectorN_list(str, 3);
    vector<array<double, 3>> result;
    for (const auto& v : vecs) {
        array<double, 3> arr = {0, 0, 0};
        for (size_t i = 0; i < min(v.size(), size_t(3)); ++i) {
            arr[i] = v[i];
        }
        result.push_back(arr);
    }
    return result;
}

// Legacy function for backwards compatibility (parse_vector8_list)
inline vector<array<double, 8>> parse_vector8_list(const string& str) {
    auto vecs = parse_vectorN_list(str, 8);
    vector<array<double, 8>> result;
    for (const auto& v : vecs) {
        array<double, 8> arr = {0, 0, 0, 0, 0, 0, 0, 0};
        for (size_t i = 0; i < min(v.size(), size_t(8)); ++i) {
            arr[i] = v[i];
        }
        result.push_back(arr);
    }
    return result;
}

inline vector<int> parse_int_list(const string& str) {
    vector<int> result;
    string s = trim(str);
    
    // Check for special "FULL" or "ALL" keyword (case-insensitive)
    string s_upper = s;
    std::transform(s_upper.begin(), s_upper.end(), s_upper.begin(), ::toupper);
    if (s_upper == "FULL" || s_upper == "ALL") {
        // Return sentinel value -1 to indicate all ranks should write
        result.push_back(-1);
        return result;
    }
    
    s.erase(std::remove(s.begin(), s.end(), '['), s.end());
    s.erase(std::remove(s.begin(), s.end(), ']'), s.end());
    
    stringstream ss(s);
    string item;
    while (getline(ss, item, ',')) {
        result.push_back(stoi(trim(item)));
    }
    return result;
}

inline vector<double> parse_double_list(const string& str) {
    vector<double> result;
    string s = trim(str);
    s.erase(std::remove(s.begin(), s.end(), '['), s.end());
    s.erase(std::remove(s.begin(), s.end(), ']'), s.end());
    
    stringstream ss(s);
    string item;
    while (getline(ss, item, ',')) {
        result.push_back(stod(trim(item)));
    }
    return result;
}

/**
 * Check if a rank should write based on ranks_to_write list
 * Returns true if:
 *   - ranks_to_write contains -1 (FULL mode, all ranks write)
 *   - ranks_to_write contains the specific rank
 */
inline bool should_rank_write(int rank, const vector<int>& ranks_to_write) {
    // Check for FULL mode (sentinel value -1)
    if (!ranks_to_write.empty() && ranks_to_write[0] == -1) {
        return true;
    }
    // Check if rank is in the list
    return std::find(ranks_to_write.begin(), ranks_to_write.end(), rank) != ranks_to_write.end();
}

inline vector<string> parse_string_list(const string& str) {
    vector<string> result;
    string s = trim(str);
    s.erase(std::remove(s.begin(), s.end(), '['), s.end());
    s.erase(std::remove(s.begin(), s.end(), ']'), s.end());
    
    stringstream ss(s);
    string item;
    while (getline(ss, item, ',')) {
        result.push_back(trim(item));
    }
    return result;
}

inline bool parse_bool(const string& str) {
    string s = trim(str);
    return (s == "true" || s == "True" || s == "TRUE" || s == "1" || s == "yes" || s == "Yes" || s == "YES");
}

// Implementation of config file parsing



#endif // SPIN_CONFIG_H
