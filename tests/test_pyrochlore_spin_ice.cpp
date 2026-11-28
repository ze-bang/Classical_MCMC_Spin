// test_pyrochlore_spin_ice.cpp — the classical nearest-neighbour spin-ice
// limit of both pyrochlore builders.
//
// With only the local zz exchange, H = Jzz sum_<ij> S^z_i S^z_j (S^z along the
// local <111> axis, |S| = 1). On a tetrahedron of corner-sharing bonds,
// H_tet = (Jzz/2) [ (sum_i S^z_i)^2 - sum_i (S^z_i)^2 ] >= -2 Jzz, with equality
// exactly for the "two-in, two-out" (ice) states S^z_i = +-1, sum_i S^z_i = 0.
// Every site sits in one up and one down tetrahedron, so the ice manifold has
//   E / N_tet = -2 Jzz,   E / N_site = -Jzz,
// it is macroscopically degenerate (any closed directed loop of spins can be
// reversed at zero energy cost), and a single spin flip out of it costs 4 Jzz.
//
// The tetrahedra are built here from the site positions alone (pure geometry:
// the down tetrahedron through site s of cell R has its centre at R + 2 r_s),
// never from the builder's bond list, so a wrongly wired bond shows up as a
// loop move that changes the energy. Before the fix the (2,3) inter-tetrahedron
// bond joined third neighbours and the L = 3 checks failed (annealing then
// reached E/N = -4/3 Jzz, below the ice bound). On an L = 2 lattice the old
// offset (0,1,-1) and the correct (0,-1,1) differ by a lattice period and give
// the same Hamiltonian, so L = 2 alone cannot see the bug.
#include "physics_test_util.h"

#include "classical_spin/core/spin_config.h"
#include "classical_spin/core/unitcell_builders.h"

#include <array>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using namespace phys_test;

namespace {

struct Tetrahedra {
    // tets[t] = the four sites of tetrahedron t (up tetrahedra first)
    std::vector<std::array<size_t, 4>> tets;
    // of_site[i] = {up tetrahedron, down tetrahedron} of site i
    std::vector<std::array<size_t, 2>> of_site;
    size_t n_up = 0;
};

Tetrahedra geometric_tetrahedra(const UnitCell& uc, const Lattice& lat, int L) {
    Eigen::Matrix3d A;
    for (int d = 0; d < 3; ++d) A.col(d) = uc.lattice_vectors[d];
    const Eigen::Matrix3d Ainv = A.inverse();
    const size_t n_sub = uc.N_atoms;

    auto to_cell = [&](const Eigen::Vector3d& x) {
        const Eigen::Vector3d f = Ainv * x;
        std::array<int, 3> c{};
        for (int d = 0; d < 3; ++d) {
            const double r = std::round(f[d]);
            if (std::abs(f[d] - r) > 1e-9) throw std::runtime_error("not a lattice vector");
            c[d] = ((int(r) % L) + L) % L;
        }
        return c;
    };

    // (cell, sublattice) -> site index, recovered from the site positions.
    std::map<std::tuple<int, int, int, size_t>, size_t> index;
    std::vector<std::array<int, 3>> cell_of(lat.lattice_size);
    std::vector<size_t> sub_of(lat.lattice_size);
    for (size_t i = 0; i < lat.lattice_size; ++i) {
        const size_t s = i % n_sub;
        const auto c = to_cell(lat.site_positions[i] - uc.lattice_pos[s]);
        index[{c[0], c[1], c[2], s}] = i;
        cell_of[i] = c;
        sub_of[i] = s;
    }
    auto site = [&](std::array<int, 3> c, const std::array<int, 3>& n, size_t s) {
        for (int d = 0; d < 3; ++d) c[d] = ((c[d] + n[d]) % L + L) % L;
        return index.at({c[0], c[1], c[2], s});
    };
    // Down tetrahedron through (R, s): centre R + 2 r_s, corners R + 2 r_s - r_t,
    // i.e. cell R + n_st with n_st . a = 2 (r_s - r_t).
    auto n_down = [&](size_t s, size_t t) {
        const Eigen::Vector3d f = Ainv * (2.0 * (uc.lattice_pos[s] - uc.lattice_pos[t]));
        std::array<int, 3> n{};
        for (int d = 0; d < 3; ++d) {
            n[d] = int(std::lround(f[d]));
            if (std::abs(f[d] - n[d]) > 1e-9) throw std::runtime_error("down tetrahedron off the lattice");
        }
        return n;
    };

    Tetrahedra T;
    std::vector<std::array<size_t, 4>> downs;
    for (size_t i = 0; i < lat.lattice_size; ++i) {
        if (sub_of[i] != 0) continue;
        const auto c = cell_of[i];
        std::array<size_t, 4> up{}, down{};
        for (size_t t = 0; t < n_sub; ++t) {
            up[t] = site(c, {0, 0, 0}, t);
            down[t] = site(c, n_down(0, t), t);
        }
        T.tets.push_back(up);
        downs.push_back(down);
    }
    T.n_up = T.tets.size();
    T.tets.insert(T.tets.end(), downs.begin(), downs.end());
    T.of_site.assign(lat.lattice_size, {size_t(-1), size_t(-1)});
    for (size_t t = 0; t < T.tets.size(); ++t)
        for (size_t i : T.tets[t]) {
            size_t& slot = T.of_site[i][t < T.n_up ? 0 : 1];
            if (slot != size_t(-1)) throw std::runtime_error("site in two tetrahedra of the same kind");
            slot = t;
        }
    return T;
}

// sigma_i = +1 when the local-z spin points out of its up tetrahedron.
std::vector<int> ising(const Lattice& lat) {
    std::vector<int> s(lat.lattice_size);
    for (size_t i = 0; i < lat.lattice_size; ++i) s[i] = lat.spins[i](2) > 0 ? 1 : -1;
    return s;
}

void set_ising(Lattice& lat, const std::vector<int>& sigma) {
    for (size_t i = 0; i < lat.lattice_size; ++i) {
        lat.spins[i].setZero();
        lat.spins[i](2) = sigma[i];
    }
}

// Ice rule on every geometric tetrahedron (sum sigma = 0 on up and down).
bool obeys_ice_rule(const Tetrahedra& T, const std::vector<int>& sigma) {
    for (const auto& tet : T.tets) {
        int q = 0;
        for (size_t i : tet) q += sigma[i];
        if (q != 0) return false;
    }
    return true;
}

// Reverse a closed directed loop of spins. A spin is an arrow from one of its
// tetrahedra to the other (sigma = +1: up -> down). In an ice state each
// tetrahedron has two arrows in and two out; walk along outgoing arrows until a
// tetrahedron repeats, then flip the closed part. The ice rule is preserved.
void loop_move(const Tetrahedra& T, std::vector<int>& sigma, std::mt19937_64& rng) {
    auto head = [&](size_t i) { return sigma[i] > 0 ? T.of_site[i][1] : T.of_site[i][0]; };
    std::uniform_int_distribution<size_t> pick_site(0, sigma.size() - 1);
    std::uniform_int_distribution<int> coin(0, 1);
    std::vector<size_t> path;
    std::map<size_t, size_t> first_visit;  // tetrahedron -> position in path
    size_t i = pick_site(rng);
    first_visit[sigma[i] > 0 ? T.of_site[i][0] : T.of_site[i][1]] = 0;
    while (true) {
        path.push_back(i);
        const size_t t = head(i);
        auto it = first_visit.find(t);
        if (it != first_visit.end()) {
            for (size_t k = it->second; k < path.size(); ++k) sigma[path[k]] = -sigma[path[k]];
            return;
        }
        first_visit[t] = path.size();
        std::vector<size_t> out;
        for (size_t j : T.tets[t])
            if (j != i && head(j) != t) out.push_back(j);
        if (out.size() != 2) throw std::runtime_error("loop_move: not an ice state");
        i = out[size_t(coin(rng))];
    }
}

void check_ice_limit(const std::string& name, const UnitCell& uc, int L) {
    std::printf("\n== %s, L = %d ==\n", name.c_str(), L);
    Lattice lat(uc, L, L, L, 1.0f);
    const Tetrahedra T = geometric_tetrahedra(uc, lat, L);
    const size_t N = lat.lattice_size;
    check(T.tets.size() == N / 2 && T.n_up == N / 4, "N/4 up + N/4 down tetrahedra from the geometry");
    bool corner_sharing = true;
    for (size_t i = 0; i < N; ++i)
        corner_sharing = corner_sharing && T.of_site[i][0] < T.n_up && T.of_site[i][1] >= T.n_up &&
                         T.of_site[i][1] < T.tets.size();
    check(corner_sharing, "every site in exactly one up and one down tetrahedron");

    const double E_ice = -2.0 * double(T.tets.size());  // -2 Jzz per tetrahedron, Jzz = |S| = 1

    // Reference ice state: (+, +, -, -) on the four sublattices.
    std::vector<int> sigma(N);
    for (size_t i = 0; i < N; ++i) sigma[i] = (i % 4 < 2) ? 1 : -1;
    set_ising(lat, sigma);
    check(obeys_ice_rule(T, sigma), "reference state is two-in two-out on every tetrahedron");
    check_close(lat.total_energy() / double(T.tets.size()), -2.0, 1e-12,
                "ice energy per tetrahedron = -2 Jzz");
    check_close(lat.energy_density(), -1.0, 1e-12, "ice energy per site = -Jzz");

    // Degeneracy: loop moves visit many distinct ice states, all at E_ice.
    std::mt19937_64 rng(20261128);
    std::set<std::vector<int>> visited{sigma};
    double max_dev = 0.0;
    bool ice = true;
    for (int m = 0; m < 400; ++m) {
        loop_move(T, sigma, rng);
        ice = ice && obeys_ice_rule(T, sigma);
        set_ising(lat, sigma);
        max_dev = std::max(max_dev, std::abs(lat.total_energy() - E_ice));
        visited.insert(sigma);
    }
    check(ice, "loop moves stay in the ice manifold");
    check(visited.size() >= 200, "loop moves reach >= 200 distinct ice states (got " +
                                     std::to_string(visited.size()) + ")");
    check_close(max_dev, 0.0, 1e-9, "every visited ice state has E = -2 Jzz N_tet (max |E - E_ice|)");

    // Gap: one spin flip out of the ice manifold costs 4 Jzz, wherever it is.
    double max_gap_dev = 0.0;
    for (size_t i = 0; i < N; ++i) {
        sigma[i] = -sigma[i];
        set_ising(lat, sigma);
        max_gap_dev = std::max(max_gap_dev, std::abs(lat.total_energy() - E_ice - 4.0));
        sigma[i] = -sigma[i];
    }
    check_close(max_gap_dev, 0.0, 1e-9, "single spin flip from an ice state costs 4 Jzz on every site");
}

// Simulated annealing of the vector-spin model reaches the ice manifold.
void check_annealed_ground_state(const std::string& name, const UnitCell& uc, int L) {
    std::printf("\n== %s, simulated annealing, L = %d ==\n", name.c_str(), L);
    double best = 1e300;
    bool best_is_ice = false;
    for (int attempt = 0; attempt < 4 && best > -1.0 + 1e-6; ++attempt) {
        Lattice lat(uc, L, L, L, 1.0f);
        const Tetrahedra T = geometric_tetrahedra(uc, lat, L);
        lat.simulated_annealing(3.0, 1e-3, 2000, 0, false, false, 0.9, "", false, true, 200);
        const double e = lat.energy_density();
        bool aligned = true;
        for (size_t i = 0; i < lat.lattice_size; ++i) aligned = aligned && std::abs(lat.spins[i](2)) > 0.999;
        if (e < best) { best = e; best_is_ice = aligned && obeys_ice_rule(T, ising(lat)); }
    }
    check(best >= -1.0 - 1e-9, "annealed energy per site is not below the ice bound -Jzz");
    check_close(best, -1.0, 1e-6, "annealed energy per site reaches -Jzz");
    check(best_is_ice, "annealed state is two-in two-out on every geometric tetrahedron");
}

}  // namespace

int main() {
    SpinConfig cfg;
    cfg.set_param("Jxx", 0.0);
    cfg.set_param("Jyy", 0.0);
    cfg.set_param("Jzz", 1.0);
    const UnitCell py = build_pyrochlore(cfg);

    SpinConfig nk;
    nk.set_param("Jzz", 1.0);
    nk.set_param("Jpm", 0.0);
    nk.set_param("Jpmpm", 0.0);
    const UnitCell pk = build_pyrochlore_non_kramer(nk);

    for (int L : {2, 3}) {
        check_ice_limit("pyrochlore", py, L);
        check_ice_limit("pyrochlore_non_kramer", pk, L);
    }
    check_annealed_ground_state("pyrochlore", py, 3);
    check_annealed_ground_state("pyrochlore_non_kramer", pk, 3);
    return finish("test_pyrochlore_spin_ice");
}
