// test_wigner_start.cpp — truncated-Wigner (zero-point) start against linear
// spin-wave theory worked out independently of the sampler.
//
//  1. Single spin in a field h: one mode at ε = h, <δx²> = <δy²> = S/2 at T = 0,
//     zero-point energy h/2, and (h/2) coth(h/2T) at temperature T.
//  2. Single-ion easy axis E = D Sz² (D < 0): ε = 2|D|S.
//  3. Néel state of the square-lattice XXZ antiferromagnet (L = 8, Δ = 1.3,
//     S = 1/2 and 5/2): every mode energy equals JSz sqrt(Δ² - γ_k²), the
//     zero-point energy Σ_k ε_k / 2, and every equal-time transverse
//     correlation <δS_0^a δS_r^a> the closed-form spin-wave value
//        xx: (S / 2N) Σ_k cos(k·r) sqrt((Δ - γ_k)/(Δ + γ_k)),
//        yy: (-1)^(r_x + r_y) (S / 2N) Σ_k cos(k·r) sqrt((Δ + γ_k)/(Δ - γ_k)),
//     γ_k = (cos k_x + cos k_y)/2 (exact covariance of the sampler, 1e-8);
//     the sampled ensemble reproduces them to 1 % of the on-site value
//     (acceptance test 1).
//  4. Heisenberg point Δ = 1: two Goldstone modes (k = 0 and (π, π)); refused
//     without a cutoff, cut with one, and the remaining correlations equal the
//     spin-wave sums without those two k points.
//  5. Refusals: a seed that is not stationary, and a stationary seed that is
//     not a minimum (ferromagnet with antiferromagnetic coupling).
//  6. Samples: every spin rescaled to the run's length, the same stream gives
//     the same sample, and for large S (200) the mean sampled energy above the seed
//     approaches the harmonic zero-point energy.
//  7. spin_solver keys: a written configuration (run_info.txt lists every key)
//     reads back as valid, with and without the Wigner start; a wigner_* key
//     away from its default is refused with initial_state = seed.
#include "physics_test_util.h"
#include "classical_spin/core/spin_config.h"
#include "classical_spin/lattice/lattice_wigner.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

using namespace phys_test;
namespace dyn = classical_spin::dynamics;

namespace {

template <class F>
bool refuses(F&& f, const std::string& needle) {
    try {
        f();
    } catch (const dyn::WignerRefused& e) {
        const bool ok = std::string(e.what()).find(needle) != std::string::npos;
        if (!ok) std::printf("      (refused, but without '%s': %s)\n", needle.c_str(), e.what());
        return ok;
    } catch (const std::exception& e) {
        std::printf("      (threw a different exception: %s)\n", e.what());
        return false;
    }
    return false;
}

// ------------------------------------------------------------ single spin
void test_single_spin() {
    std::printf("\n== Single spin in a field and with single-ion anisotropy ==\n");
    const double h = 0.7, S = 1.5;
    {
        UnitCell uc = simple_cubic_cell(1);
        uc.set_field(Eigen::Vector3d(0, 0, h), 0);
        Lattice lat(uc, 1, 1, 1, S);
        lat.spins[0] = Eigen::Vector3d(0, 0, S);
        dyn::WignerSampler w = dyn::make_wigner_sampler(lat, {});
        check(w.report().n_modes == 1 && w.report().n_modes_cut == 0, "one mode, none cut");
        check_close(w.mode_energies()[0], h, 1e-10, "mode energy = h");
        check_close(w.mode_energies()[1], h, 1e-10, "...for both quadratures");
        check_close(w.report().zero_point_energy, 0.5 * h, 1e-10, "zero-point energy h/2");
        const Eigen::Matrix3d C = w.deviation_covariance(0, 0);
        check_close(C(0, 0), 0.5 * S, 1e-10, "<dSx^2> = S/2");
        check_close(C(1, 1), 0.5 * S, 1e-10, "<dSy^2> = S/2");
        check_close(C(0, 1), 0.0, 1e-10, "<dSx dSy> = 0");
        check_close(C(2, 2), 0.0, 1e-12, "no longitudinal deviation");
        const double T = 0.4;
        dyn::WignerOptions o;
        o.temperature = T;
        dyn::WignerSampler wt = dyn::make_wigner_sampler(lat, o);
        const double g = 0.5 * h / std::tanh(h / (2 * T));
        check_close(wt.report().zero_point_energy, g, 1e-10, "thermal: (h/2) coth(h/2T)");
        check_close(wt.deviation_covariance(0, 0)(0, 0), S * g / h, 1e-10, "thermal: <dSx^2> = S (n_B + 1/2)");
    }
    {
        // Field and seed along a generic direction: the frame must not matter.
        const Eigen::Vector3d n = Eigen::Vector3d(0.3, -0.5, 0.8).normalized();
        UnitCell uc = simple_cubic_cell(1);
        uc.set_field(h * n, 0);
        Lattice lat(uc, 1, 1, 1, S);
        lat.spins[0] = S * n;
        dyn::WignerSampler w = dyn::make_wigner_sampler(lat, {});
        const Eigen::Matrix3d C = w.deviation_covariance(0, 0);
        const Eigen::Matrix3d P = 0.5 * S * (Eigen::Matrix3d::Identity() - n * n.transpose());
        check_close((C - P).cwiseAbs().maxCoeff(), 0.0, 1e-10, "tilted field: <dS dS^T> = (S/2)(1 - n n^T)");
    }
    {
        const double D = -0.35;
        UnitCell uc = simple_cubic_cell(1);
        uc.set_onsite_interaction(Eigen::Vector3d(0, 0, D).asDiagonal().toDenseMatrix(), 0);
        Lattice lat(uc, 1, 1, 1, S);
        lat.spins[0] = Eigen::Vector3d(0, 0, -S);
        dyn::WignerSampler w = dyn::make_wigner_sampler(lat, {});
        check_close(w.mode_energies()[0], 2 * std::abs(D) * S, 1e-9, "easy axis: mode energy 2|D|S");
    }
}

// ----------------------------------------------------- square antiferromagnet
struct Square {
    size_t L;
    double J, Delta, S;
    Lattice lat;
    std::vector<int> x, y;
    std::vector<size_t> at;  // at[(x mod L) * L + (y mod L)] = site

    static UnitCell cell(double J, double Delta) {
        UnitCell uc = simple_cubic_cell(1);
        const Eigen::Matrix3d Jm = Eigen::Vector3d(J, J, J * Delta).asDiagonal().toDenseMatrix();
        uc.set_bilinear_interaction(Jm, 0, 0, Eigen::Vector3i(1, 0, 0));
        uc.set_bilinear_interaction(Jm, 0, 0, Eigen::Vector3i(0, 1, 0));
        return uc;
    }

    Square(size_t L_, double J_, double Delta_, double S_)
        : L(L_), J(J_), Delta(Delta_), S(S_), lat(cell(J_, Delta_), L_, L_, 1, S_) {
        const size_t N = lat.lattice_size;
        x.resize(N);
        y.resize(N);
        at.assign(L * L, 0);
        for (size_t i = 0; i < N; ++i) {
            x[i] = int(std::lround(lat.site_positions[i](0)));
            y[i] = int(std::lround(lat.site_positions[i](1)));
            at[size_t(((x[i] % int(L)) + int(L)) % int(L)) * L + size_t(((y[i] % int(L)) + int(L)) % int(L))] = i;
            const double s = ((x[i] + y[i]) % 2 == 0) ? 1.0 : -1.0;
            lat.spins[i] = Eigen::Vector3d(0, 0, s * S);
        }
    }
    size_t neighbour(size_t i, int dx, int dy) const {
        const int xx = ((x[i] + dx) % int(L) + int(L)) % int(L), yy = ((y[i] + dy) % int(L) + int(L)) % int(L);
        return at[size_t(xx) * L + size_t(yy)];
    }
    double gamma(int m1, int m2) const {
        return 0.5 * (std::cos(2 * M_PI * m1 / double(L)) + std::cos(2 * M_PI * m2 / double(L)));
    }
    bool goldstone(double g) const { return std::abs(std::abs(g) - 1.0) < 1e-12 && std::abs(Delta - 1.0) < 1e-14; }
    // Spin-wave correlations <dS_0^a dS_r^a> (a = 0: x, 1: y) for the separation r = (rx, ry).
    double corr(int a, int rx, int ry, bool cut) const {
        double sum = 0.0;
        for (size_t m1 = 0; m1 < L; ++m1)
            for (size_t m2 = 0; m2 < L; ++m2) {
                const double g = gamma(int(m1), int(m2));
                if (cut && goldstone(g)) continue;
                const double ph = std::cos(2 * M_PI * (double(m1) * rx + double(m2) * ry) / double(L));
                sum += ph * (a == 0 ? std::sqrt((Delta - g) / (Delta + g)) : std::sqrt((Delta + g) / (Delta - g)));
            }
        const double sign = (a == 1 && ((rx + ry) % 2 + 2) % 2 == 1) ? -1.0 : 1.0;
        return sign * S * sum / (2.0 * double(L * L));
    }
    std::vector<double> mode_energies(bool cut) const {
        std::vector<double> e;
        for (size_t m1 = 0; m1 < L; ++m1)
            for (size_t m2 = 0; m2 < L; ++m2) {
                const double g = gamma(int(m1), int(m2));
                if (cut && goldstone(g)) continue;
                const double w = 4.0 * J * S * std::sqrt(std::max(0.0, Delta * Delta - g * g));
                e.push_back(w);
                e.push_back(w);
            }
        std::sort(e.begin(), e.end());
        return e;
    }
};

void compare_exact(const Square& sq, const dyn::WignerSampler& w, bool cut, const std::string& tag) {
    const std::vector<double> e_exact = sq.mode_energies(cut);
    const std::vector<double>& e = w.mode_energies();
    const size_t off = w.n_cut_quadratures();
    double de = 0.0, zpe = 0.0;
    bool sizes = (e.size() - off == e_exact.size());
    for (size_t k = 0; sizes && k < e_exact.size(); ++k) {
        de = std::max(de, std::abs(e[off + k] - e_exact[k]));
        zpe += 0.25 * e_exact[k];  // each mode is listed twice (once per quadrature): sum of eps_k / 2 over modes
    }
    const double scale = 4.0 * sq.J * sq.S * sq.Delta;
    check(sizes && de < 1e-8 * scale,
          tag + ": every mode energy = JSz sqrt(Delta^2 - gamma_k^2) (max dev " + std::to_string(de / scale) + ")");
    check_close(w.report().zero_point_energy, zpe, 1e-8 * zpe, tag + ": zero-point energy = sum_k eps_k / 2");
    double dc = 0.0, c0 = sq.corr(0, 0, 0, cut), transverse_rest = 0.0;
    for (size_t j = 0; j < sq.lat.lattice_size; ++j) {
        const int rx = sq.x[j] - sq.x[0], ry = sq.y[j] - sq.y[0];
        const Eigen::Matrix3d C = w.deviation_covariance(0, j);
        dc = std::max(dc, std::abs(C(0, 0) - sq.corr(0, rx, ry, cut)));
        dc = std::max(dc, std::abs(C(1, 1) - sq.corr(1, rx, ry, cut)));
        transverse_rest = std::max({transverse_rest, std::abs(C(0, 1)), std::abs(C(1, 0)), std::abs(C(2, 2)),
                                    std::abs(C(0, 2)), std::abs(C(2, 0))});
    }
    check(dc < 1e-8 * c0, tag + ": every <dS_0^a dS_r^a> equals the spin-wave sum (max rel dev " +
                              std::to_string(dc / c0) + ")");
    check(transverse_rest < 1e-8 * c0, tag + ": no xy or longitudinal correlation");
}

void test_square_xxz() {
    std::printf("\n== Square-lattice XXZ Neel state: exact spin-wave covariance and 1%% sampling ==\n");
    for (double S : {0.5, 2.5}) {
        Square sq(8, 1.0, 1.3, S);
        const std::string tag = "XXZ Delta=1.3 S=" + std::to_string(S).substr(0, 3);
        dyn::WignerSampler w = dyn::make_wigner_sampler(sq.lat, {});
        check(w.report().n_modes_cut == 0 && w.report().n_zero_modes == 0, tag + ": gapped, no mode cut");
        compare_exact(sq, w, false, tag);

        // Acceptance test 1: the sampled ensemble (Gaussian deviations, before rescaling).
        const size_t n_samples = 40000, N = sq.lat.lattice_size;
        std::vector<double> onsite, nn_x, nn_y;  // per-sample site averages
        for (size_t s = 0; s < n_samples; ++s) {
            const std::vector<Eigen::Vector3d> d = w.deviations(w.draw_quadratures(dyn::wigner_stream_seed(7, s)));
            double a = 0.0, b = 0.0, c = 0.0;
            for (size_t i = 0; i < N; ++i) {
                a += 0.5 * (d[i](0) * d[i](0) + d[i](1) * d[i](1));
                b += d[i](0) * d[sq.neighbour(i, 1, 0)](0);
                c += d[i](1) * d[sq.neighbour(i, 1, 0)](1);
            }
            onsite.push_back(a / double(N));
            nn_x.push_back(b / double(N));
            nn_y.push_back(c / double(N));
        }
        const MeanErr m0 = batch_means(onsite), m1 = batch_means(nn_x), m2 = batch_means(nn_y);
        const double e0 = 0.5 * (sq.corr(0, 0, 0, false) + sq.corr(1, 0, 0, false));
        const double e1 = sq.corr(0, 1, 0, false), e2 = sq.corr(1, 1, 0, false);
        check_stat(m0.mean, m0.err, e0, tag + ": sampled on-site <dS_perp^2>/2", 5.0);
        check(std::abs(m0.mean - e0) < 0.01 * std::abs(e0), tag + ": ...within 1 %");
        check_stat(m1.mean, m1.err, e1, tag + ": sampled nearest-neighbour <dSx dSx>", 5.0);
        check(std::abs(m1.mean - e1) < 0.01 * std::abs(e0), tag + ": ...within 1 % of the on-site value");
        check_stat(m2.mean, m2.err, e2, tag + ": sampled nearest-neighbour <dSy dSy>", 5.0);
        check(std::abs(m2.mean - e2) < 0.01 * std::abs(e0), tag + ": ...within 1 % of the on-site value");
    }
}

void test_square_heisenberg() {
    std::printf("\n== Square-lattice Heisenberg Neel state: Goldstone modes ==\n");
    Square sq(8, 1.0, 1.0, 2.5);
    check(refuses([&] { dyn::make_wigner_sampler(sq.lat, {}); }, "zero energy"),
          "no cutoff: refused, naming the zero-energy (Goldstone) modes");
    dyn::WignerOptions o;
    o.cutoff = 1e-3;
    dyn::WignerSampler w = dyn::make_wigner_sampler(sq.lat, o);
    check(w.report().n_modes_cut == 2 && w.report().n_zero_modes == 2,
          "cutoff 1e-3: the two Goldstone modes (k = 0, (pi, pi)) are cut (" +
              std::to_string(w.report().n_modes_cut) + ")");
    compare_exact(sq, w, true, "Heisenberg S=2.5, Goldstone cut");
}

void test_refusals() {
    std::printf("\n== Refusals ==\n");
    {
        Square sq(4, 1.0, 1.3, 1.0);
        sq.lat.spins[0] = Eigen::Vector3d(0.6, 0, 0.8);  // tilted: a torque
        check(refuses([&] { dyn::make_wigner_sampler(sq.lat, {}); }, "not stationary"),
              "tilted spin: not stationary, refused");
    }
    {
        Square sq(4, 1.0, 1.3, 1.0);
        for (size_t i = 0; i < sq.lat.lattice_size; ++i) sq.lat.spins[i] = Eigen::Vector3d(0, 0, 1.0);
        check(refuses([&] { dyn::make_wigner_sampler(sq.lat, {}); }, "not a local energy minimum"),
              "ferromagnet with antiferromagnetic coupling: stationary but a maximum, refused");
    }
    {
        Square sq(4, 1.0, 1.3, 1.0);
        dyn::WignerOptions o;
        o.cutoff = 100.0;
        check(refuses([&] { dyn::make_wigner_sampler(sq.lat, o); }, "every mode"), "cutoff above every mode: refused");
    }
}

void test_samples() {
    std::printf("\n== Samples ==\n");
    {
        // Classical length sqrt(S(S+1)), expansion at S.
        const double S = 2.5, Lc = std::sqrt(S * (S + 1));
        Square sq(6, 1.0, 1.3, Lc);
        dyn::WignerOptions o;
        o.spin_S = S;
        dyn::WignerSampler w = dyn::make_wigner_sampler(sq.lat, o);
        const auto s1 = w.sample(dyn::wigner_stream_seed(3, 11));
        const auto s2 = w.sample(dyn::wigner_stream_seed(3, 11));
        const auto s3 = w.sample(dyn::wigner_stream_seed(3, 12));
        double dl = 0.0, d12 = 0.0, d13 = 0.0;
        for (size_t i = 0; i < s1.size(); ++i) {
            dl = std::max(dl, std::abs(s1[i].norm() - Lc));
            d12 = std::max(d12, (s1[i] - s2[i]).norm());
            d13 = std::max(d13, (s1[i] - s3[i]).norm());
        }
        check(dl < 1e-12, "every sampled spin has the run's length sqrt(S(S+1))");
        check(d12 == 0.0 && d13 > 1e-3, "the same stream gives the same sample, another stream another");
        check(w.expansion_length(0) == S, "expansion length wigner_spin_S");
        // Mean moment along the seed ~ S - <a+a> (spin-wave theory: S - 0.10 at Delta = 1.3 here).
        std::printf("      mean alignment <S.n>/|S| = %.4f (S/sqrt(S(S+1)) = %.4f)\n", w.report().mean_alignment,
                    S / Lc);
        check(std::abs(w.report().mean_alignment * Lc - S) < 0.25,
              "with |S| = sqrt(S(S+1)) the mean moment along the seed is S - O(<a+a>)");
    }
    {
        // Large S: the sampled energy above the seed approaches the harmonic zero-point energy.
        Square sq(6, 1.0, 1.3, 200.0);
        dyn::WignerSampler w = dyn::make_wigner_sampler(sq.lat, {});
        const double E_seed = sq.lat.total_energy();
        std::vector<double> dE;
        Lattice lat = sq.lat;
        for (size_t s = 0; s < 2000; ++s) {
            dyn::set_lattice_spins(lat, w.sample(dyn::wigner_stream_seed(5, s)));
            dE.push_back(lat.total_energy() - E_seed);
        }
        const MeanErr m = batch_means(dE);
        const double zpe = w.report().zero_point_energy;
        std::printf("      S = 200: <E - E_seed> = %.4f +- %.4f, harmonic zero-point energy %.4f\n", m.mean, m.err, zpe);
        check(std::abs(m.mean - zpe) < 0.05 * zpe + 5 * m.err, "S = 200: <E_sample - E_seed> = zero-point energy (5 %)");
    }
}

// ------------------------------------------------------------ spin_solver keys
void test_config_keys() {
    std::printf("\n== spin_solver keys ==\n");
    auto errors = [](const std::string& text) {
        std::string all;
        for (const std::string& e : SpinConfig::from_string(text, "t", false).validation_errors()) all += e + "\n";
        return all;
    };
    // run_info.txt is SpinConfig::write: it lists every key, the wigner_* ones at their defaults included.
    auto read_back = [&](const std::string& text) {
        std::ostringstream os;
        SpinConfig::from_string(text, "t", false).write(os);
        return errors(os.str());
    };
    auto valid = [](const std::string& errs, const std::string& what) {
        if (!errs.empty()) std::printf("      (%s: %s)\n", what.c_str(), errs.c_str());
        return errs.empty();
    };
    const std::string md = "system = honeycomb_kitaev\nsimulation_mode = molecular_dynamics\n";
    const std::string wig =
        md + "initial_spin_config = seed.txt\ninitial_state = wigner\nwigner_T = 0.1\nwigner_cutoff = 0.001\n";
    check(valid(errors(md), "seed start") && valid(read_back(md), "seed start, read back"),
          "default start (initial_state = seed): the written configuration reads back as valid");
    check(valid(errors(wig), "wigner start") && valid(read_back(wig), "wigner start, read back"),
          "initial_state = wigner: the written configuration reads back as valid");
    check(valid(errors(md + "wigner_T = 0\nwigner_torque_tol = 0.0001\n"), "defaults"),
          "wigner_* keys at their defaults are accepted with initial_state = seed");
    for (const char* kv : {"wigner_T = 0.1", "wigner_seed = 3", "wigner_cutoff = 0.01", "wigner_spin_S = 2.5",
                           "wigner_torque_tol = 0.001"}) {
        const std::string key = std::string(kv).substr(0, std::string(kv).find(' '));
        check(errors(md + kv + "\n").find(key + " is read only with initial_state = wigner") != std::string::npos,
              std::string(kv) + " with initial_state = seed: refused");
    }
    check(errors(md + "initial_state = thermal\n").find("initial_state must be seed") != std::string::npos,
          "an unknown initial_state is refused");
}

}  // namespace

int main() {
    test_single_spin();
    test_square_xxz();
    test_square_heisenberg();
    test_refusals();
    test_samples();
    test_config_keys();
    return finish("test_wigner_start");
}
