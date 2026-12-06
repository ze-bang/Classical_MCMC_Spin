#pragma once
/**
 * wigner_start.h — truncated-Wigner (zero-point) initial states for classical
 * spin dynamics.
 *
 * Linear spin-wave theory about a stationary seed configuration: every spin is
 * written as
 *
 *     S_i = S_i n_i + δ_i,   δ_i = sqrt(S_i) (q_i u_i + p_i v_i),
 *
 * with (u_i, v_i, n_i) a right-handed local frame and S_i the spin length of
 * the expansion. The equation of motion of the code, dS/dt = ∂E/∂S × S, has
 * the spin Poisson bracket {S^a, S^b} = ε_abc S^c, so {q_i, p_i} = 1 to
 * leading order. To second order in the deviations the energy is
 *
 *     E = E_seed + ½ ξᵀ M ξ,          ξ = (q_1, p_1, ..., q_N, p_N),
 *     M_(iα)(jβ) = sqrt(S_i S_j) f_iα · (∂²E/∂S_i∂S_j) f_jβ − δ_ij δ_αβ (∂E/∂S_i · n_i),
 *
 * with f_i0 = u_i, f_i1 = v_i (the second term is the curvature of the sphere).
 * Quantised with [q_i, p_i] = i (ħ = 1), this is linear spin-wave theory: its
 * normal-mode energies ε_k are the square roots of the eigenvalues of AᵀA,
 * A = M^{1/2} J M^{1/2} (J the symplectic unit, J_(i0)(i1) = 1 = -J_(i1)(i0)),
 * each mode appearing twice, and they are the frequencies of the linearised
 * classical motion. The thermal state at temperature T (T = 0: the ground
 * state) has a Gaussian Wigner function of covariance
 *
 *     ⟨ξ ξᵀ⟩ = M^{-1/2} g(|A|) M^{-1/2},     g(ε) = ε (n_B(ε, T) + ½),
 *
 * so every normal-mode quadrature carries the variance n_B + ½. A sample is
 * ξ = M^{-1/2} V g(ε)^{1/2} z, with V the eigenvectors of AᵀA and z standard
 * normal; each S_i n_i + δ_i is then rescaled to the spin's length in the run.
 * Evolved by the classical equations of motion, the ensemble reproduces the
 * quantum dynamics of the harmonic (linear spin-wave) problem exactly,
 * including spontaneous magnon-pair creation by a drive, which classical
 * dynamics from the bare seed lacks (truncated Wigner approximation;
 * A. Polkovnikov, Ann. Phys. 325, 1790 (2010)). Terms beyond second order act
 * at the classical level.
 *
 * Refusals (WignerRefused, with the reason):
 *   - the seed is not stationary (a transverse energy gradient above
 *     torque_tol relative to the largest gradient);
 *   - the seed is not a local energy minimum (M has a negative eigenvalue);
 *   - a mode has zero energy (a Goldstone mode of a continuous symmetry, or a
 *     marginal seed) and no cutoff is set. With cutoff ε_c > 0, every mode
 *     with ε ≤ ε_c is left at the seed (no fluctuation) and counted as cut.
 *     The sample then has no component along exact zero-energy deformations
 *     (it lies in the range of M); a mode of zero energy has no normalisable
 *     ground state, so any such choice is a convention.
 *
 * Spin length. The expansion uses length S_i = spin_S when spin_S > 0, else
 * the seed's own length. The seed directions are kept; with spin_S > 0 the
 * energy gradient and Hessian are evaluated at the seed rescaled to spin_S, so
 * the seed must be stationary there too (automatic when the energy is a sum of
 * bilinear and single-ion terms). Taking the run's length as sqrt(S(S+1)) and
 * spin_S = S keeps the ensemble consistent at leading order in 1/S: the mean
 * moment along the seed after rescaling is then about S - ⟨a†a⟩, as in spin-wave
 * theory. With spin_S equal to the run's length the rescaling shortens the
 * mean moment by about ½ + ⟨a†a⟩, an O(1/S) shift of the magnon energies.
 *
 * Cost: two symmetric eigendecompositions and a few products of dense
 * 2N × 2N matrices, O((2N)³) time and about five such matrices of memory
 * (N = 2000 sites: 4000 × 4000, about 0.6 GB). The energy gradient is
 * evaluated 4N + 1 times.
 */

#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

namespace classical_spin::dynamics {

struct WignerOptions {
    double temperature = 0.0;  // T in n_B(ε, T) (k_B = 1); 0 = zero-point fluctuations only
    double cutoff = 0.0;       // ε_c: modes with ε <= ε_c stay at the seed; 0 = refuse any zero-energy mode
    double spin_S = 0.0;       // spin length of the expansion; 0 = each seed spin's own length
    double torque_tol = 1e-4;  // largest accepted max_i |∂E/∂S_i ⊥ n_i| / max_i |∂E/∂S_i| at the seed
};

/// What the sampler found and built (energies in the units of E).
struct WignerReport {
    size_t n_sites = 0;
    size_t n_modes = 0;                 // = n_sites (two quadratures per spin)
    size_t n_modes_cut = 0;             // modes with ε <= max(cutoff, numerical zero), left unsampled
    size_t n_zero_modes = 0;            // modes with ε numerically zero (Goldstone), all cut
    size_t n_hessian_zero = 0;          // zero eigenvalues of M (flat directions of the seed)
    double eps_min = 0.0;               // lowest sampled mode energy
    double eps_max = 0.0;               // highest mode energy
    double eps_cut_max = 0.0;           // highest cut mode energy (0 if none)
    double zero_point_energy = 0.0;     // Σ over sampled modes of ε (n_B + ½): mean of ½ ξᵀMξ (total, not per site)
    double max_rel_torque = 0.0;        // max_i |∂E/∂S_i ⊥| / max_i |∂E/∂S_i| at the seed
    double hessian_asymmetry = 0.0;     // max |M - Mᵀ| / max |M| before symmetrisation
    double hessian_min_rel = 0.0;       // lowest eigenvalue of M / largest |eigenvalue|
    double rms_deviation_over_S = 0.0;  // sqrt(mean_i <|δ_i|²> / S_i²)
    double max_deviation_over_S = 0.0;  // max_i sqrt(<|δ_i|²>) / S_i
    double mean_alignment = 0.0;        // <S_i · n_i> / |S_i| after rescaling (estimate from 16 samples)
    double build_seconds = 0.0;
};

class WignerRefused : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// 64-bit seed of an independent sample stream: (master seed, stream index) -> seed.
uint64_t wigner_stream_seed(uint64_t master, uint64_t stream);

class WignerSampler {
public:
    /**
     * Energy gradient of the model: G[3i + a] = ∂E/∂S_i^a for every site i of
     * the configuration x (3N doubles, spin i at x[3i..3i+2]). The sampler
     * calls it 4N + 1 times, displacing one spin at a time.
     */
    using GradientFn = std::function<void(const double* x, double* G)>;

    /**
     * Build the sampler for `seed` (N spins; each spin's length is its length
     * in the run). Throws WignerRefused with the reason if the seed or the
     * options do not allow a zero-point state (see the file comment).
     */
    WignerSampler(const std::vector<Eigen::Vector3d>& seed, const GradientFn& grad, const WignerOptions& opt);

    size_t n_sites() const { return N_; }
    const WignerReport& report() const { return report_; }
    const WignerOptions& options() const { return opt_; }

    /// Draw the quadratures ξ (2N) of one sample from the stream `stream_seed`.
    Eigen::VectorXd draw_quadratures(uint64_t stream_seed) const;
    /// Transverse deviations δ_i = sqrt(S_i) (ξ_2i u_i + ξ_2i+1 v_i) of quadratures ξ.
    std::vector<Eigen::Vector3d> deviations(const Eigen::VectorXd& xi) const;
    /// Spins S_i n_i + δ_i rescaled to each spin's run length.
    std::vector<Eigen::Vector3d> spins_from_quadratures(const Eigen::VectorXd& xi) const;
    /// One sample: spins_from_quadratures(draw_quadratures(stream_seed)).
    std::vector<Eigen::Vector3d> sample(uint64_t stream_seed) const;

    /// Exact ensemble covariance <δ_i δ_jᵀ> (3 × 3, Cartesian) of the deviations.
    Eigen::Matrix3d deviation_covariance(size_t i, size_t j) const;
    /// Factor L (2N × n_sampled) of the quadrature covariance <ξ ξᵀ> = L Lᵀ.
    const Eigen::MatrixXd& factor() const { return L_; }
    /// All 2N normal-mode energies ε ascending (each mode twice); the first n_cut_quadratures() are cut.
    const std::vector<double>& mode_energies() const { return eps_; }
    size_t n_cut_quadratures() const { return n_cut_q_; }
    const Eigen::Vector3d& direction(size_t i) const { return n_[i]; }
    const Eigen::Vector3d& frame_u(size_t i) const { return u_[i]; }
    const Eigen::Vector3d& frame_v(size_t i) const { return v_[i]; }
    double expansion_length(size_t i) const { return S_[i]; }

    /// Mode energy weight ε (n_B(ε, T) + ½) = (ε/2) coth(ε / 2T) (ε/2 at T = 0).
    static double thermal_weight(double eps, double T);

private:
    size_t N_ = 0;
    WignerOptions opt_;
    WignerReport report_;
    std::vector<Eigen::Vector3d> n_, u_, v_;
    std::vector<double> S_, len_;
    std::vector<double> eps_;
    size_t n_cut_q_ = 0;
    Eigen::MatrixXd L_;
};

}  // namespace classical_spin::dynamics
