// validate_wigner_dynamics.cpp — dynamics checks of the truncated-Wigner start
// (docs/WIGNER_START.md). Not a ctest: about half an hour on 16 cores.
//
// Model: square-lattice Heisenberg antiferromagnet E = J Σ_<ij> S_i·S_j, J = 1,
// Néel seed, Goldstone modes (k = 0, (π, π)) cut. Spin length sqrt(S(S+1))
// with wigner_spin_S = S unless stated.
//
// A. No drive: the ensemble's mean energy stays constant to 1e-6 relative
//    over 1000 time units (L = 16, 16 samples; color_split4 and dopri5 with
//    tolerance 1e-10; spherical_midpoint dt = 0.005 reported).
//
// B. Pair creation by a drive: the bonds along x are modulated,
//    J_x(t) = J (1 + δ sin Ωt), δ = 0.05, Ω = 5 J S (inside the two-magnon
//    band [0, 8 J S]). Quantum second-order perturbation theory for the
//    linear spin waves of the same L × L lattice gives the energy absorbed,
//        E(t) = Σ_k ω_k |c_k(t)|²,  |c_k|² = 4 P_k² δ² |∫_0^t sin(Ωτ) e^{2iω_k τ} dτ|²,
//        ω_k = 4JS sqrt(1 - γ_k²),  P_k = (JS/2)(cos k_x - cos k_y)/sqrt(1 - γ_k²),
//    γ_k = (cos k_x + cos k_y)/2 (Bogoliubov amplitude of creating the pair
//    k, -k), and the golden-rule rate per site
//        Γ = 2π δ² ∫ d²k/(2π)² ω_k P_k² δ(2ω_k - Ω).
//    The Wigner ensemble (L = 32, 320 samples, spherical_midpoint) must absorb
//    energy at the perturbative rate to 10 % (slope of E(t) over
//    t J S in [3, 9]); the same run from the bare Néel state absorbs nothing.
//    Cases: S = 5/2 and S = 10 with |S| = sqrt(S(S+1)) (required), and S = 5/2
//    with |S| = S (reported: its rescaled moment is shorter by about ½).
//
// Usage: validate_wigner_dynamics [output_file]   (default validate_wigner_dynamics.txt)
// Exit status 0 when every required check passes.
#include "physics_test_util.h"
#include "classical_spin/dynamics/spin_integrators.h"
#include "classical_spin/lattice/lattice_wigner.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdarg>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace dyn = classical_spin::dynamics;
using State = std::vector<double>;

namespace {

FILE* g_out = nullptr;
int g_fail = 0;

void say(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
void say(const char* fmt, ...) {
    va_list a;
    va_start(a, fmt);
    std::vfprintf(stdout, fmt, a);
    va_end(a);
    va_start(a, fmt);
    if (g_out) std::vfprintf(g_out, fmt, a);
    va_end(a);
    std::fflush(stdout);
}

void verdict(bool ok, bool required, const std::string& what) {
    say("[%s] %s\n", ok ? " OK " : (required ? "FAIL" : "info"), what.c_str());
    if (!ok && required) ++g_fail;
}

UnitCell square_cell(double J, bool y_bonds) {
    UnitCell uc = phys_test::simple_cubic_cell(1);
    const Eigen::Matrix3d Jm = J * Eigen::Matrix3d::Identity();
    uc.set_bilinear_interaction(Jm, 0, 0, Eigen::Vector3i(1, 0, 0));
    if (y_bonds) uc.set_bilinear_interaction(Jm, 0, 0, Eigen::Vector3i(0, 1, 0));
    return uc;
}

void set_neel(Lattice& lat, double length) {
    for (size_t i = 0; i < lat.lattice_size; ++i) {
        const long x = std::lround(lat.site_positions[i](0)), y = std::lround(lat.site_positions[i](1));
        lat.spins[i] = Eigen::Vector3d(0, 0, ((x + y) % 2 == 0) ? length : -length);
    }
}

State to_state(const std::vector<Eigen::Vector3d>& s) {
    State x(3 * s.size());
    for (size_t i = 0; i < s.size(); ++i)
        for (int a = 0; a < 3; ++a) x[3 * i + a] = s[i](a);
    return x;
}

double slope(const std::vector<double>& t, const std::vector<double>& y, double t0, double t1) {
    double n = 0, st = 0, sy = 0, stt = 0, sty = 0;
    for (size_t k = 0; k < t.size(); ++k) {
        if (t[k] < t0 - 1e-12 || t[k] > t1 + 1e-12) continue;
        n += 1;
        st += t[k];
        sy += y[k];
        stt += t[k] * t[k];
        sty += t[k] * y[k];
    }
    return (n * sty - st * sy) / (n * stt - st * st);
}

// --------------------------------------------------------------------- A
void part_a() {
    say("\n== A. Energy conservation without drive (L = 16, S = 5/2, |S| = sqrt(S(S+1))) ==\n");
    const double S = 2.5, Lc = std::sqrt(S * (S + 1));
    Lattice lat(square_cell(1.0, true), 16, 16, 1, Lc);
    set_neel(lat, Lc);
    dyn::WignerOptions o;
    o.cutoff = 1e-3 * S;
    o.spin_S = S;
    const dyn::WignerSampler w = dyn::make_wigner_sampler(lat, o);
    say("sampler: %zu modes, %zu cut, zero-point energy per site %.6f, built in %.1f s\n", w.report().n_modes,
        w.report().n_modes_cut, w.report().zero_point_energy / double(lat.lattice_size), w.report().build_seconds);
    const int n_traj = 16;
    const double t_end = 1000.0, t_obs = 10.0;
    const size_t n_obs = size_t(t_end / t_obs) + 1;
    struct Run {
        const char* method;
        double dt;
        bool required;
    };
    for (const Run& run : {Run{"color_split4", 0.02, true}, Run{"dopri5", 0.01, true},
                           Run{"spherical_midpoint", 0.005, false}}) {
        std::vector<std::vector<double>> E(n_traj, std::vector<double>(n_obs, 0.0));
        double max_single = 0.0;
#pragma omp parallel for schedule(dynamic) reduction(max : max_single)
        for (int s = 0; s < n_traj; ++s) {
            State x = to_state(w.sample(dyn::wigner_stream_seed(101, uint64_t(s))));
            if (std::string(run.method) == "dopri5") {
                const Lattice::TimeGrid grid = Lattice::TimeGrid::covering(0.0, t_end, t_obs);
                const Lattice::DynamicsSettings set{"dopri5", run.dt, 1e-10, 1e-10, 0.0};
                lat.integrate_on_grid(x, grid, lat.make_drive(), set, [&](const double* xs, size_t k, double) {
                    if (k < n_obs) E[s][k] = lat.total_energy_flat(xs);
                });
            } else {
                const long every = std::lround(t_obs / run.dt);
                long step = 0;
                lat.integrate_geometric(x, 0.0, t_end, run.dt, [&](const State& xs, double) {
                    if (step % every == 0 && size_t(step / every) < n_obs) E[s][size_t(step / every)] = lat.total_energy_flat(xs.data());
                    ++step;
                }, run.method);
            }
            for (size_t k = 0; k < n_obs; ++k)
                max_single = std::max(max_single, std::abs(E[s][k] - E[s][0]) / std::abs(E[s][0]));
        }
        double e0 = 0.0, max_dev = 0.0;
        for (int s = 0; s < n_traj; ++s) e0 += E[s][0] / n_traj;
        for (size_t k = 0; k < n_obs; ++k) {
            double ek = 0.0;
            for (int s = 0; s < n_traj; ++s) ek += E[s][k] / n_traj;
            max_dev = std::max(max_dev, std::abs(ek - e0) / std::abs(e0));
        }
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "%s (dt %g): max_t |<E(t)> - <E(0)>| / |<E(0)>| = %.2e over t = 0..1000 "
                      "(single trajectory max %.2e)",
                      run.method, run.dt, max_dev, max_single);
        verdict(max_dev < 1e-6, run.required, buf);
    }
}

// --------------------------------------------------------------------- B
/// Spins under H0 + δ sin(Ωt) H_x (H_x: the bonds along x) for SpinIntegrator.
struct ModulatedSquare {
    const Lattice& full;
    const Lattice& xbonds;
    double delta, Omega;
    mutable double s = 0.0;

    size_t n_sites() const { return full.lattice_size; }
    double spin_length() const { return double(full.spin_length); }
    void set_time(double t) const { s = delta * std::sin(Omega * t); }
    void field_site(const double* x, double, size_t i, double* B) const {
        double H0[3], Hx[3];
        full.get_local_field_flat(x, i, H0);
        xbonds.get_local_field_flat(x, i, Hx);
        for (int a = 0; a < 3; ++a) B[a] = -(H0[a] + s * Hx[a]);
    }
    void field_all(const double* x, double t, double* B) const {
        set_time(t);
        for (size_t i = 0; i < full.lattice_size; ++i) field_site(x, t, i, B + 3 * i);
    }
    size_t n_colors() const { return 0; }
    const size_t* color_sites(size_t, size_t& count) const {
        count = 0;
        return nullptr;
    }
    bool energy_linear_in_each_spin() const { return true; }
};

struct LSWT {
    double S, J, delta, Omega;
    double omega(double kx, double ky) const {
        const double g = 0.5 * (std::cos(kx) + std::cos(ky));
        return 4.0 * J * S * std::sqrt(std::max(0.0, 1.0 - g * g));
    }
    double P(double kx, double ky) const {
        const double g = 0.5 * (std::cos(kx) + std::cos(ky));
        const double r = std::sqrt(std::max(0.0, 1.0 - g * g));
        return (r > 1e-12) ? 0.5 * J * S * (std::cos(kx) - std::cos(ky)) / r : 0.0;
    }
    /// Second-order energy absorbed per site at time t on the L x L lattice.
    double energy(size_t L, double t) const {
        using C = std::complex<double>;
        const C I(0.0, 1.0);
        auto F = [&](double a) { return (std::abs(a) * t < 1e-8) ? C(t, 0.0) : (std::exp(I * a * t) - 1.0) / (I * a); };
        double E = 0.0;
        for (size_t m1 = 0; m1 < L; ++m1)
            for (size_t m2 = 0; m2 < L; ++m2) {
                const double kx = 2 * M_PI * double(m1) / double(L), ky = 2 * M_PI * double(m2) / double(L);
                const double w = omega(kx, ky), p = P(kx, ky);
                if (w <= 0.0 || p == 0.0) continue;
                const double nu = 2.0 * w;
                const C amp = (F(nu + Omega) - F(nu - Omega)) / (2.0 * I);
                E += w * 4.0 * p * p * delta * delta * std::norm(amp);
            }
        return E / double(L * L);
    }
    /// Golden-rule rate per site, delta function as a Gaussian of width eta on an M x M grid.
    double golden_rule(size_t M, double eta) const {
        double sum = 0.0;
        for (size_t m1 = 0; m1 < M; ++m1)
            for (size_t m2 = 0; m2 < M; ++m2) {
                const double kx = 2 * M_PI * (double(m1) + 0.5) / double(M), ky = 2 * M_PI * (double(m2) + 0.5) / double(M);
                const double w = omega(kx, ky), p = P(kx, ky), x = 2.0 * w - Omega;
                sum += w * p * p * std::exp(-0.5 * x * x / (eta * eta)) / (std::sqrt(2 * M_PI) * eta);
            }
        return 2 * M_PI * delta * delta * sum / double(M * M);
    }
};

void part_b_case(double S, bool casimir, bool required, std::ofstream& curves) {
    const double J = 1.0, delta = 0.05, Omega = 5.0 * J * S;
    const size_t Lsz = 32;
    const double length = casimir ? std::sqrt(S * (S + 1)) : S;
    char head[200];
    std::snprintf(head, sizeof head, "S = %g, |S| = %s", S, casimir ? "sqrt(S(S+1)), wigner_spin_S = S" : "S");
    say("\n== B. Pair creation by x-bond modulation: %s (L = %zu, delta = %g, Omega = %g = 5JS) ==\n", head, Lsz,
        delta, Omega);
    Lattice full(square_cell(J, true), Lsz, Lsz, 1, length);
    Lattice xb(square_cell(J, false), Lsz, Lsz, 1, length);
    set_neel(full, length);
    dyn::WignerOptions o;
    o.cutoff = 1e-3 * J * S;
    if (casimir) o.spin_S = S;
    const dyn::WignerSampler w = dyn::make_wigner_sampler(full, o);
    const double N = double(full.lattice_size);
    say("sampler: %zu modes, %zu cut, zero-point energy per site %.5f, rms deviation / S %.3f, mean alignment %.4f, "
        "built in %.1f s\n",
        w.report().n_modes, w.report().n_modes_cut, w.report().zero_point_energy / N, w.report().rms_deviation_over_S,
        w.report().mean_alignment, w.report().build_seconds);

    const double tJS_max = 12.0, dt = 0.0125 / (J * S), t_obs = 0.25 / (J * S);
    const double t_end = tJS_max / (J * S);
    const long every = std::lround(t_obs / dt);
    const size_t n_obs = size_t(std::lround(t_end / t_obs)) + 1;
    std::vector<double> tt(n_obs);
    for (size_t k = 0; k < n_obs; ++k) tt[k] = double(k) * t_obs;

    auto run = [&](const State& x0, std::vector<double>& dE) {
        ModulatedSquare model{full, xb, delta, Omega};
        dyn::SpinIntegrator<ModulatedSquare> integ(model, dyn::Method::SphericalMidpoint);
        State x = x0;
        const double E0 = full.total_energy_flat(x.data());
        dE.assign(n_obs, 0.0);
        const long n_steps = long(n_obs - 1) * every;
        for (long st = 0; st <= n_steps; ++st) {
            if (st % every == 0) dE[size_t(st / every)] = (full.total_energy_flat(x.data()) - E0) / N;
            if (st < n_steps) integ.step(x.data(), double(st) * dt, dt);
        }
    };

    // Bare Néel state: stationary under any J_x(t); absorbs nothing.
    std::vector<double> bare;
    run(full.spins_to_state(full.spins), bare);
    double bare_max = 0.0;
    for (double v : bare) bare_max = std::max(bare_max, std::abs(v));

    const int n_samples = 320;
    std::vector<std::vector<double>> dE(n_samples);
#pragma omp parallel for schedule(dynamic)
    for (int s = 0; s < n_samples; ++s) run(to_state(w.sample(dyn::wigner_stream_seed(202, uint64_t(s)))), dE[s]);

    std::vector<double> mean(n_obs, 0.0), err(n_obs, 0.0), slopes;
    for (size_t k = 0; k < n_obs; ++k) {
        double m = 0, m2 = 0;
        for (int s = 0; s < n_samples; ++s) {
            m += dE[s][k];
            m2 += dE[s][k] * dE[s][k];
        }
        m /= n_samples;
        mean[k] = m;
        err[k] = std::sqrt(std::max(0.0, m2 / n_samples - m * m) / (n_samples - 1));
    }
    const double w0 = 3.0 / (J * S), w1 = 9.0 / (J * S);
    for (int s = 0; s < n_samples; ++s) slopes.push_back(slope(tt, dE[s], w0, w1));
    const phys_test::MeanErr sl = phys_test::batch_means(slopes, 16);

    const LSWT th{S, J, delta, Omega};
    std::vector<double> pt(n_obs);
    for (size_t k = 0; k < n_obs; ++k) pt[k] = th.energy(Lsz, tt[k]);
    const double slope_pt = slope(tt, pt, w0, w1);
    const double gr1 = th.golden_rule(1024, 0.04 * J * S), gr2 = th.golden_rule(1024, 0.02 * J * S);

    curves << "# " << head << ": t, mean dE/N (Wigner ensemble), its standard error, second-order theory dE/N "
           << "(L = " << Lsz << "), bare Neel dE/N\n";
    for (size_t k = 0; k < n_obs; ++k)
        curves << tt[k] << ' ' << mean[k] << ' ' << err[k] << ' ' << pt[k] << ' ' << bare[k] << '\n';
    curves << "\n\n";

    say("absorbed energy per site at t J S = 3, 6, 9, 12: Wigner %.5f %.5f %.5f %.5f (+- %.5f); theory %.5f %.5f %.5f "
        "%.5f\n",
        mean[12], mean[24], mean[36], mean[48], err[48], pt[12], pt[24], pt[36], pt[48]);
    say("rate on t J S in [3, 9]: Wigner %.6f +- %.6f, second order (L = %zu) %.6f, golden rule %.6f (eta = 0.04 JS) "
        "%.6f (eta = 0.02 JS)\n",
        sl.mean, sl.err, Lsz, slope_pt, gr1, gr2);
    char buf[300];
    std::snprintf(buf, sizeof buf, "%s: Wigner rate / perturbative rate = %.3f +- %.3f (10 %% required)", head,
                  sl.mean / slope_pt, sl.err / slope_pt);
    verdict(std::abs(sl.mean / slope_pt - 1.0) <= 0.10, required, buf);
    std::snprintf(buf, sizeof buf, "%s: Wigner rate / golden rule = %.3f", head, sl.mean / gr2);
    verdict(std::abs(sl.mean / gr2 - 1.0) <= 0.10, false, buf);
    std::snprintf(buf, sizeof buf, "%s: bare Neel start absorbs nothing (max |dE|/N = %.1e)", head, bare_max);
    verdict(bare_max < 1e-10, required, buf);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string path = (argc > 1) ? argv[1] : "validate_wigner_dynamics.txt";
    g_out = std::fopen(path.c_str(), "w");
#ifdef _OPENMP
    say("validate_wigner_dynamics: %d OpenMP threads\n", omp_get_max_threads());
#endif
    std::ofstream curves(path + ".curves");
    curves << std::setprecision(10);
    part_a();
    part_b_case(2.5, true, true, curves);
    part_b_case(10.0, true, true, curves);
    part_b_case(2.5, false, false, curves);
    say("\nvalidate_wigner_dynamics: %s\n", g_fail ? "FAILED" : "all required checks passed");
    if (g_out) std::fclose(g_out);
    return g_fail ? 1 : 0;
}
