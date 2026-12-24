// test_library_api.cpp — the library as a program outside this repository uses
// it: a classical limit filled in by hand, make_unit_cell, Lattice sweeps and
// replica exchange by swapping spins, through the two headers below.
//
// Model: spins of length s = 1/2 on the pyrochlore lattice, 3 x 3 x 3 primitive
// cells written as ONE unit cell of 108 sites,
//   E = sum_<ij> S_i^T J_ab S_j + sum_i b_i . S_i,
// with a general (not symmetric) matrix J_ab for each pair a < b of the four
// sublattices and a vector b_i for each site.
//
// References (energies and fields from this file's own list of the 324 bonds):
//   - the energy, summed term by term;
//   - overrelaxation keeps the energy, and two lattices that swap their spins
//     swap their energies;
//   - in the field g_i = dE/dS_i of its neighbours a spin follows
//     exp(-g_i . S_i / T) on its sphere, so that in equilibrium
//       <S_i . g_i + s |g_i| L(s |g_i| / T)> = 0,   L(x) = coth x - 1/x;
//   - the random numbers, from the definition of the generator.
//
// No standard header is included on purpose: outside programs get std::array,
// std::setprecision, std::unique_ptr, ... from these two.
#include "classical_spin/core/spin_model_file.h"
#include "classical_spin/lattice/lattice.h"

namespace sm = classical_spin::spin_model;

namespace {

constexpr int kCells = 3;                                    // primitive cells along each lattice vector
constexpr size_t kSites = 4 * kCells * kCells * kCells;
constexpr double kSpin = 0.5;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::cout << (ok ? "[ OK ] " : "[FAIL] ") << what << "\n";
    if (!ok) ++failures;
}

struct Bond {
    size_t i, j;
    Eigen::Matrix3d J;   // S_i^T J S_j
};

struct Couplings {
    std::vector<Bond> bonds;
    std::vector<Eigen::Vector3d> b;
};

Eigen::Vector3d random_vector(double width) {
    Eigen::Vector3d v;
    for (int k = 0; k < 3; ++k) v[k] = random_double_lehman(-width, width);
    return v;
}

// Site (R, a) lies at R + e_a / 2 (e_0 = 0, e_1..e_3 the lattice vectors). The
// four sites of a cell form an up tetrahedron; the down tetrahedron with the
// corners R + e_a - e_b / 2 joins (R, a) to (R + e_a - e_b, b).
Couplings pyrochlore() {
    const auto site = [](int x, int y, int z, int a) {
        const auto wrap = [](int c) { return (c + kCells) % kCells; };
        return size_t(4 * (wrap(x) + kCells * (wrap(y) + kCells * wrap(z))) + a);
    };
    Couplings c;
    for (int a = 0; a < 4; ++a)
        for (int b = a + 1; b < 4; ++b) {
            Eigen::Matrix3d J;
            for (int k = 0; k < 3; ++k) J.col(k) = random_vector(1.0);
            for (int x = 0; x < kCells; ++x)
                for (int y = 0; y < kCells; ++y)
                    for (int z = 0; z < kCells; ++z) {
                        const size_t i = site(x, y, z, a);
                        c.bonds.push_back({i, site(x, y, z, b), J});
                        c.bonds.push_back({i, site(x + (a == 1) - (b == 1), y + (a == 2) - (b == 2),
                                                   z + (a == 3) - (b == 3), b), J});
                    }
        }
    for (size_t i = 0; i < kSites; ++i) c.b.push_back(random_vector(0.5));
    return c;
}

UnitCell unit_cell(const Couplings& c) {
    sm::Model m;
    m.N = kSites;
    m.twoS.assign(kSites, 1);
    sm::ClassicalModel cm;
    cm.lengths.assign(kSites, kSpin);
    cm.engine_spin_length = kSpin;
    cm.linear = c.b;
    cm.onsite.assign(kSites, Eigen::Matrix3d::Zero());
    for (const Bond& k : c.bonds) {   // stored once per pair, smaller site first
        if (k.i < k.j) cm.bilinear[{k.i, k.j}] = k.J;
        else cm.bilinear[{k.j, k.i}] = k.J.transpose();
    }
    return sm::make_unit_cell(m, cm);
}

double energy(const Couplings& c, const Lattice::SpinConfig& S) {
    double E = 0.0;
    for (const Bond& k : c.bonds) E += S[k.i].dot(k.J * S[k.j]);
    for (size_t i = 0; i < kSites; ++i) E += c.b[i].dot(S[i]);
    return E;
}

// Mean over the sites of S_i . g_i + s |g_i| L(s |g_i| / T).
double field_deviation(const Couplings& c, const Lattice::SpinConfig& S, double T) {
    std::vector<Eigen::Vector3d> g = c.b;
    for (const Bond& k : c.bonds) {
        g[k.i] += k.J * S[k.j];
        g[k.j] += k.J.transpose() * S[k.i];
    }
    double sum = 0.0;
    for (size_t i = 0; i < kSites; ++i) {
        const double x = kSpin * g[i].norm() / T;
        sum += g[i].dot(S[i]) + T * (x / std::tanh(x) - 1.0);
    }
    return sum / double(kSites);
}

void check_energy(const Couplings& c, const Lattice& lat, const std::string& of) {
    const double E = lat.total_energy(lat.spins), direct = energy(c, lat.spins);
    std::ostringstream text;
    text << std::setprecision(15) << "energy of " << of << ": " << E << ", summed over the bonds " << direct;
    check(std::abs(E - direct) <= 1e-12 * std::abs(direct), text.str());
}

void test_random_numbers(const UnitCell& uc) {
    // 128-bit Lehmer generator (core/simple_linear_alg.h), seed 1, evaluated with exact integers.
    const std::array<double, 3> reference = {0.8383425103292048, 0.8071977512720085, 0.5581507208114234};
    seed_lehman_stream(1);
    bool same = true;
    std::ostringstream text;
    text << std::setprecision(17) << "first random numbers of seed 1:";
    for (double r : reference) {
        const double u = random_double_lehman(0.0, 1.0);
        same = same && u == r;
        text << " " << u;
    }
    check(same, text.str());

    const auto run = [&uc](unsigned long long seed) {
        seed_lehman_stream(seed);
        Lattice lat(uc, 1, 1, 1, kSpin);
        for (int n = 0; n < 5; ++n) {
            lat.heat_bath(0.5);
            lat.overrelaxation(0.5);
        }
        return lat.spins;
    };
    const auto first = run(3);
    check(run(3) == first, "a seed gives the same run again, bit by bit");
    check(run(4) != first, "another seed gives another run");
}

void test_moves(const Couplings& c, const UnitCell& uc) {
    seed_lehman_stream(5);
    const auto a = std::make_unique<Lattice>(uc, 1, 1, 1, kSpin);
    const auto b = std::make_unique<Lattice>(uc, 1, 1, 1, kSpin);
    check(a->lattice_size == kSites, "one cell of 108 sites");
    check_energy(c, *a, "a random start");
    for (size_t i = 0; i < kSites; ++i) b->spins[i] = kSpin * random_vector(1.0).normalized();
    check_energy(c, *b, "spins set from outside");

    const auto moved = [](const Lattice::SpinConfig& S, const Lattice::SpinConfig& before) {
        double least = 1.0;
        for (size_t i = 0; i < kSites; ++i) least = std::min(least, (S[i] - before[i]).norm());
        return least > 1e-4;
    };
    const auto close = [](double E, double expected) { return std::abs(E - expected) <= 1e-12 * std::abs(expected); };
    const auto start_a = a->spins, start_b = b->spins;
    const double Ea = a->total_energy(a->spins), Eb = b->total_energy(b->spins);
    a->overrelaxation();
    check(moved(a->spins, start_a) && close(a->total_energy(a->spins), Ea),
          "overrelaxation moves every spin and keeps the energy");

    a->spins = start_a;
    std::swap(a->spins, b->spins);
    check(a->total_energy(a->spins) == Eb && b->total_energy(b->spins) == Ea,
          "two lattices that swap their spins swap their energies");
    a->overrelaxation();
    check(moved(a->spins, start_b) && close(a->total_energy(a->spins), Eb) && b->spins == start_a,
          "a sweep after the swap moves the lattice's own new spins only");

    check(a->heat_bath(0.5) == 1.0, "the heat bath accepts every move");
    a->overrelaxation();
    double off = 0.0;
    for (const auto& S : a->spins) off = std::max(off, std::abs(S.norm() - kSpin));
    check(off <= 1e-14, "both moves keep the length of the spins");
}

// Replica exchange of three temperatures: one heat-bath and one overrelaxation
// sweep each, then an exchange of one neighbouring pair.
void test_replica_exchange(const Couplings& c, const UnitCell& uc) {
    constexpr int kWarmUp = 1000, kBatches = 32, kPerBatch = 500;
    const std::array<double, 3> T = {0.4, 0.5, 0.6};
    seed_lehman_stream(6);
    std::array<std::unique_ptr<Lattice>, 3> lat;
    for (auto& l : lat) l = std::make_unique<Lattice>(uc, 1, 1, 1, kSpin);
    std::array<std::array<double, kBatches>, 3> batch{};   // batch means of field_deviation
    int swaps = 0;
    for (int n = -kWarmUp; n < kBatches * kPerBatch; ++n) {
        std::array<double, 3> E;
        for (size_t t = 0; t < 3; ++t) {
            lat[t]->heat_bath(T[t]);
            lat[t]->overrelaxation(T[t]);
            E[t] = lat[t]->total_energy(lat[t]->spins);
            if (n >= 0) batch[t][n / kPerBatch] += field_deviation(c, lat[t]->spins, T[t]) / kPerBatch;
        }
        const size_t t = n & 1;
        if (random_double_lehman(0.0, 1.0) < std::exp((1.0 / T[t] - 1.0 / T[t + 1]) * (E[t] - E[t + 1]))) {
            std::swap(lat[t]->spins, lat[t + 1]->spins);
            ++swaps;
        }
    }
    check(swaps > 0 && swaps < kWarmUp + kBatches * kPerBatch, "some exchanges are accepted, some refused");
    for (size_t t = 0; t < 3; ++t) {
        double mean = 0.0, var = 0.0;
        for (double x : batch[t]) mean += x / kBatches;
        for (double x : batch[t]) var += (x - mean) * (x - mean) / (kBatches - 1);
        const double err = std::sqrt(var / kBatches);
        std::ostringstream text;
        text << std::setprecision(3) << "T = " << T[t] << ": spins in the field of their neighbours, deviation "
             << mean << " +- " << err << " (exact 0)";
        check(std::abs(mean) <= 5.0 * err, text.str());
        check_energy(c, *lat[t], "the last configuration");
    }
}

}  // namespace

int main() {
    seed_lehman_stream(2);
    const Couplings c = pyrochlore();
    const UnitCell uc = unit_cell(c);
    test_random_numbers(uc);
    test_moves(c, uc);
    test_replica_exchange(c, uc);
    if (failures > 0) {
        std::cout << "\ntest_library_api: " << failures << " check(s) FAILED\n";
        return 1;
    }
    std::cout << "\ntest_library_api: all checks passed\n";
    return 0;
}
