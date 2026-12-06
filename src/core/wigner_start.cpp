// wigner_start.cpp — truncated-Wigner initial states; see dynamics/wigner_start.h.
#include "classical_spin/dynamics/wigner_start.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>

#include <Eigen/Eigenvalues>

namespace classical_spin::dynamics {

namespace {

// Relative tolerances of the linear algebra (scales: the largest |eigenvalue|
// of M, the largest mode energy, the largest entry of M).
constexpr double kNegativeHessian = 1e-6;  // M eigenvalue < -this * max|mu|: the seed is not a minimum
constexpr double kZeroHessian = 1e-9;      // M eigenvalues below this * max|mu| are exact zeros
constexpr double kZeroMode = 1e-6;         // mode energies below this * eps_max are zero modes
constexpr double kAsymmetry = 1e-6;        // largest accepted max|M - M^T| / max|M|
constexpr double kStep = 1e-3;             // finite-difference displacement, in units of S_i

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

/// Standard normal deviates by Box-Muller on std::mt19937_64 (whose output
/// the standard fixes), so a stream seed gives the same sample everywhere.
class NormalStream {
public:
    explicit NormalStream(uint64_t seed) : eng_(seed) {}
    double operator()() {
        if (have_spare_) {
            have_spare_ = false;
            return spare_;
        }
        const double u1 = (double(eng_() >> 11) + 0.5) * 0x1.0p-53;  // (0, 1)
        const double u2 = double(eng_() >> 11) * 0x1.0p-53;          // [0, 1)
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double phi = 2.0 * M_PI * u2;
        spare_ = r * std::sin(phi);
        have_spare_ = true;
        return r * std::cos(phi);
    }

private:
    std::mt19937_64 eng_;
    bool have_spare_ = false;
    double spare_ = 0.0;
};

std::string fmt(double x) {
    std::ostringstream s;
    s << std::setprecision(6) << x;
    return s.str();
}

[[noreturn]] void refuse(const std::string& why) {
    throw WignerRefused("Wigner start refused: " + why);
}

/// Right-handed frame (u, v, n): u ⊥ n built from the axis least aligned with n.
void local_frame(const Eigen::Vector3d& n, Eigen::Vector3d& u, Eigen::Vector3d& v) {
    Eigen::Index axis = 0;
    n.cwiseAbs().minCoeff(&axis);
    Eigen::Vector3d e = Eigen::Vector3d::Zero();
    e(axis) = 1.0;
    u = (e - e.dot(n) * n).normalized();
    v = n.cross(u);
}

}  // namespace

uint64_t wigner_stream_seed(uint64_t master, uint64_t stream) {
    uint64_t s = master ^ 0x5749474E45525354ull;  // "WIGNERST": decorrelates from other uses of the master seed
    uint64_t a = splitmix64(s);
    uint64_t t = stream;
    const uint64_t b = splitmix64(t);
    uint64_t mixed = a ^ (b + 0x9E3779B97F4A7C15ull + (a << 6) + (a >> 2));
    return splitmix64(mixed);
}

double WignerSampler::thermal_weight(double eps, double T) {
    if (!(T > 0.0)) return 0.5 * eps;
    const double x = eps / (2.0 * T);
    if (x > 40.0) return 0.5 * eps;
    if (x < 1e-8) return T;  // classical limit (eps / 2) coth(eps / 2T) -> T
    return 0.5 * eps / std::tanh(x);
}

WignerSampler::WignerSampler(const std::vector<Eigen::Vector3d>& seed, const GradientFn& grad,
                             const WignerOptions& opt)
    : N_(seed.size()), opt_(opt) {
    const auto t_start = std::chrono::steady_clock::now();
    if (N_ == 0) refuse("the seed configuration is empty");
    if (!std::isfinite(opt.temperature) || opt.temperature < 0.0) refuse("wigner_T must be finite and >= 0");
    if (!std::isfinite(opt.cutoff) || opt.cutoff < 0.0) refuse("wigner_cutoff must be finite and >= 0");
    if (!std::isfinite(opt.spin_S) || opt.spin_S < 0.0) refuse("wigner_spin_S must be finite and >= 0");
    if (!(opt.torque_tol > 0.0) || !std::isfinite(opt.torque_tol)) refuse("wigner_torque_tol must be > 0");

    const size_t N = N_, n2 = 2 * N_;
    report_.n_sites = N;
    report_.n_modes = N;
    n_.resize(N);
    u_.resize(N);
    v_.resize(N);
    S_.resize(N);
    len_.resize(N);
    for (size_t i = 0; i < N; ++i) {
        const double r = seed[i].norm();
        if (!(r > 0.0) || !std::isfinite(r)) refuse("seed spin " + std::to_string(i) + " has zero or non-finite length");
        len_[i] = r;
        n_[i] = seed[i] / r;
        S_[i] = (opt.spin_S > 0.0) ? opt.spin_S : r;
        local_frame(n_[i], u_[i], v_[i]);
    }

    // Expansion point: the seed directions at the expansion lengths.
    std::vector<double> x(3 * N), G0(3 * N), Gp(3 * N), Gm(3 * N);
    for (size_t i = 0; i < N; ++i)
        for (int a = 0; a < 3; ++a) x[3 * i + a] = S_[i] * n_[i](a);
    grad(x.data(), G0.data());

    // Stationarity: the gradient must be parallel to every spin.
    double g_max = 0.0, torque_max = 0.0;
    size_t worst = 0;
    for (size_t i = 0; i < N; ++i) {
        const Eigen::Vector3d g(G0[3 * i], G0[3 * i + 1], G0[3 * i + 2]);
        if (!g.allFinite()) refuse("the energy gradient at site " + std::to_string(i) + " is not finite");
        g_max = std::max(g_max, g.norm());
        const double t = (g - g.dot(n_[i]) * n_[i]).norm();
        if (t > torque_max) {
            torque_max = t;
            worst = i;
        }
    }
    if (!(g_max > 0.0)) refuse("the energy gradient vanishes at every site (no couplings): every mode has zero energy");
    report_.max_rel_torque = torque_max / g_max;
    if (report_.max_rel_torque > opt.torque_tol)
        refuse("the seed is not stationary: the energy gradient at site " + std::to_string(worst) +
               " has a component perpendicular to the spin of " + fmt(report_.max_rel_torque) +
               " of the largest gradient (wigner_torque_tol = " + fmt(opt.torque_tol) +
               "). Relax the seed first (e.g. the T = 0 quench, T_zero = true)" +
               (opt.spin_S > 0.0 ? ", at the expansion length wigner_spin_S, or leave wigner_spin_S unset" : ""));

    // Transverse Hessian by central differences of the gradient: exact (to
    // round-off) for every energy at most quadratic in each single spin.
    Eigen::MatrixXd M(n2, n2);
    for (size_t j = 0; j < N; ++j) {
        const double h = kStep * S_[j];
        const double xs[3] = {x[3 * j], x[3 * j + 1], x[3 * j + 2]};
        for (int beta = 0; beta < 2; ++beta) {
            const Eigen::Vector3d& w = beta ? v_[j] : u_[j];
            for (int a = 0; a < 3; ++a) x[3 * j + a] = xs[a] + h * w(a);
            grad(x.data(), Gp.data());
            for (int a = 0; a < 3; ++a) x[3 * j + a] = xs[a] - h * w(a);
            grad(x.data(), Gm.data());
            for (int a = 0; a < 3; ++a) x[3 * j + a] = xs[a];
            const Eigen::Index col = Eigen::Index(2 * j + beta);
            const double inv2h = 0.5 / h;
            for (size_t i = 0; i < N; ++i) {
                const Eigen::Vector3d d((Gp[3 * i] - Gm[3 * i]) * inv2h, (Gp[3 * i + 1] - Gm[3 * i + 1]) * inv2h,
                                        (Gp[3 * i + 2] - Gm[3 * i + 2]) * inv2h);
                const double s = std::sqrt(S_[i] * S_[j]);
                M(Eigen::Index(2 * i), col) = s * u_[i].dot(d);
                M(Eigen::Index(2 * i + 1), col) = s * v_[i].dot(d);
            }
        }
    }
    double m_max = 0.0, asym = 0.0;
    for (Eigen::Index c = 0; c < Eigen::Index(n2); ++c)
        for (Eigen::Index r = 0; r <= c; ++r) {
            m_max = std::max(m_max, std::abs(M(r, c)));
            asym = std::max(asym, std::abs(M(r, c) - M(c, r)));
            const double s = 0.5 * (M(r, c) + M(c, r));
            M(r, c) = s;
            M(c, r) = s;
        }
    report_.hessian_asymmetry = (m_max > 0.0) ? asym / m_max : 0.0;
    if (report_.hessian_asymmetry > kAsymmetry)
        refuse("the second derivatives of the energy are not symmetric (max |M - M^T| / max |M| = " +
               fmt(report_.hessian_asymmetry) +
               "): the gradient supplied is not that of one energy function, or it is not smooth at the seed");
    for (size_t i = 0; i < N; ++i) {
        const Eigen::Vector3d g(G0[3 * i], G0[3 * i + 1], G0[3 * i + 2]);
        const double curvature = -g.dot(n_[i]);
        M(Eigen::Index(2 * i), Eigen::Index(2 * i)) += curvature;
        M(Eigen::Index(2 * i + 1), Eigen::Index(2 * i + 1)) += curvature;
    }

    // M = U diag(mu) U^T; R = M^{1/2}, Rp = pseudo-inverse of R.
    Eigen::MatrixXd R, Rp;
    {
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(M);
        if (es.info() != Eigen::Success) refuse("the eigendecomposition of the spin-wave Hessian did not converge");
        M.resize(0, 0);
        const Eigen::VectorXd& mu = es.eigenvalues();
        const double mu_max = mu.cwiseAbs().maxCoeff();
        if (!(mu_max > 0.0)) refuse("the spin-wave Hessian vanishes: every mode has zero energy");
        report_.hessian_min_rel = mu(0) / mu_max;
        if (mu(0) < -kNegativeHessian * mu_max)
            refuse("the seed is not a local energy minimum: the spin-wave Hessian has the eigenvalue " + fmt(mu(0)) +
                   " (largest " + fmt(mu_max) +
                   "), so some deviation lowers the energy and the seed has no ground state to sample. Relax it "
                   "to a minimum first");
        Eigen::VectorXd sq(n2), isq(n2);
        size_t n_zero = 0;
        for (Eigen::Index k = 0; k < Eigen::Index(n2); ++k) {
            if (mu(k) > kZeroHessian * mu_max) {
                sq(k) = std::sqrt(mu(k));
                isq(k) = 1.0 / sq(k);
            } else {
                sq(k) = 0.0;
                isq(k) = 0.0;
                ++n_zero;
            }
        }
        report_.n_hessian_zero = n_zero;
        const Eigen::MatrixXd& U = es.eigenvectors();
        R = U * sq.asDiagonal() * U.transpose();
        Rp = U * isq.asDiagonal() * U.transpose();
    }

    // A = R J R (antisymmetric) and B = A^T A, whose eigenvalues are eps^2.
    Eigen::MatrixXd B;
    {
        Eigen::MatrixXd RJ(n2, n2);
        for (size_t i = 0; i < N; ++i) {
            RJ.col(Eigen::Index(2 * i)) = -R.col(Eigen::Index(2 * i + 1));
            RJ.col(Eigen::Index(2 * i + 1)) = R.col(Eigen::Index(2 * i));
        }
        Eigen::MatrixXd A = RJ * R;
        RJ.resize(0, 0);
        R.resize(0, 0);
        B.noalias() = A.transpose() * A;
    }
    B = 0.5 * (B + B.transpose()).eval();

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_b(B);
    if (es_b.info() != Eigen::Success) refuse("the eigendecomposition of the mode problem did not converge");
    B.resize(0, 0);
    const Eigen::VectorXd& lambda = es_b.eigenvalues();
    eps_.resize(n2);
    for (size_t k = 0; k < n2; ++k) eps_[k] = std::sqrt(std::max(0.0, lambda(Eigen::Index(k))));
    const double eps_max = eps_.back();
    if (!(eps_max > 0.0)) refuse("every normal mode has zero energy");
    report_.eps_max = eps_max;

    const double eps_zero = kZeroMode * eps_max;
    size_t n_zero_q = 0;
    while (n_zero_q < n2 && eps_[n_zero_q] <= eps_zero) ++n_zero_q;
    report_.n_zero_modes = (n_zero_q + 1) / 2;
    if (n_zero_q > 0 && !(opt.cutoff > 0.0))
        refuse(std::to_string(report_.n_zero_modes) +
               " mode(s) have zero energy (Goldstone modes of a continuous symmetry of the seed, or a marginal "
               "seed; largest of them " + fmt(eps_[n_zero_q - 1]) + ", highest mode " + fmt(eps_max) +
               "): their zero-point state is not normalisable. Set wigner_cutoff > 0 to leave every mode with "
               "energy at or below it at the seed");

    const double threshold = std::max(opt.cutoff, eps_zero);
    size_t n_cut = 0;
    while (n_cut < n2 && eps_[n_cut] <= threshold) ++n_cut;
    // Never split a (numerically) degenerate group, and cut whole modes.
    while (n_cut > 0 && n_cut < n2 && eps_[n_cut] <= eps_[n_cut - 1] * (1.0 + 1e-8) + 1e-12 * eps_max) ++n_cut;
    if (n_cut % 2 == 1) ++n_cut;
    if (n_cut >= n2)
        refuse("every mode has energy at or below wigner_cutoff = " + fmt(opt.cutoff) + " (highest mode " +
               fmt(eps_max) + ")");
    n_cut_q_ = n_cut;
    report_.n_modes_cut = n_cut / 2;
    report_.eps_cut_max = (n_cut > 0) ? eps_[n_cut - 1] : 0.0;
    report_.eps_min = eps_[n_cut];

    // L = Rp V_kept diag(sqrt(g(eps))): <xi xi^T> = L L^T.
    const Eigen::Index n_keep = Eigen::Index(n2 - n_cut);
    Eigen::VectorXd w(n_keep);
    double zpe2 = 0.0;
    for (Eigen::Index k = 0; k < n_keep; ++k) {
        const double g = thermal_weight(eps_[n_cut + size_t(k)], opt.temperature);
        w(k) = std::sqrt(g);
        zpe2 += g;
    }
    report_.zero_point_energy = 0.5 * zpe2;
    L_.noalias() = Rp * (es_b.eigenvectors().rightCols(n_keep) * w.asDiagonal());

    // Size of the deviations, and the mean alignment after rescaling.
    double sum_rel = 0.0, max_rel = 0.0;
    for (size_t i = 0; i < N; ++i) {
        const double var = S_[i] * (L_.row(Eigen::Index(2 * i)).squaredNorm() +
                                    L_.row(Eigen::Index(2 * i + 1)).squaredNorm());
        sum_rel += var / (S_[i] * S_[i]);
        max_rel = std::max(max_rel, std::sqrt(var) / S_[i]);
    }
    report_.rms_deviation_over_S = std::sqrt(sum_rel / double(N));
    report_.max_deviation_over_S = max_rel;
    double align = 0.0;
    const int n_probe = 16;
    for (int s = 0; s < n_probe; ++s) {
        const std::vector<Eigen::Vector3d> spins = sample(wigner_stream_seed(0x414C49474E4D454Eull, uint64_t(s)));
        for (size_t i = 0; i < N; ++i) align += spins[i].dot(n_[i]) / len_[i];
    }
    report_.mean_alignment = align / double(n_probe * N);
    report_.build_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
}

Eigen::VectorXd WignerSampler::draw_quadratures(uint64_t stream_seed) const {
    NormalStream normal(stream_seed);
    Eigen::VectorXd z(L_.cols());
    for (Eigen::Index k = 0; k < z.size(); ++k) z(k) = normal();
    return L_ * z;
}

std::vector<Eigen::Vector3d> WignerSampler::deviations(const Eigen::VectorXd& xi) const {
    if (size_t(xi.size()) != 2 * N_) throw std::invalid_argument("WignerSampler::deviations: wrong size");
    std::vector<Eigen::Vector3d> d(N_);
    for (size_t i = 0; i < N_; ++i)
        d[i] = std::sqrt(S_[i]) * (xi(Eigen::Index(2 * i)) * u_[i] + xi(Eigen::Index(2 * i + 1)) * v_[i]);
    return d;
}

std::vector<Eigen::Vector3d> WignerSampler::spins_from_quadratures(const Eigen::VectorXd& xi) const {
    std::vector<Eigen::Vector3d> s = deviations(xi);
    for (size_t i = 0; i < N_; ++i) {
        Eigen::Vector3d v = S_[i] * n_[i] + s[i];
        const double r = v.norm();
        s[i] = (r > 0.0) ? Eigen::Vector3d(v * (len_[i] / r)) : Eigen::Vector3d(len_[i] * n_[i]);
    }
    return s;
}

std::vector<Eigen::Vector3d> WignerSampler::sample(uint64_t stream_seed) const {
    return spins_from_quadratures(draw_quadratures(stream_seed));
}

Eigen::Matrix3d WignerSampler::deviation_covariance(size_t i, size_t j) const {
    Eigen::Matrix<double, 3, 2> Fi, Fj;
    Fi.col(0) = u_[i];
    Fi.col(1) = v_[i];
    Fj.col(0) = u_[j];
    Fj.col(1) = v_[j];
    const Eigen::Matrix2d C = L_.middleRows(Eigen::Index(2 * i), 2) * L_.middleRows(Eigen::Index(2 * j), 2).transpose();
    return std::sqrt(S_[i] * S_[j]) * (Fi * C * Fj.transpose());
}

}  // namespace classical_spin::dynamics
