#pragma once
/**
 * lattice_wigner.h — truncated-Wigner start (dynamics/wigner_start.h) for the
 * SU(2) Lattice: the seed is the lattice's current spin configuration and the
 * energy gradient is Lattice::get_local_field_flat (exchange with twists
 * folded in, trilinear, single-ion and Zeeman terms).
 */

#include "classical_spin/dynamics/wigner_start.h"
#include "classical_spin/lattice/lattice.h"

#include <string>
#include <vector>

namespace classical_spin::dynamics {

/// Sampler about the lattice's current spins. Throws WignerRefused (spin_dim != 3, or see WignerSampler).
inline WignerSampler make_wigner_sampler(const Lattice& lat, const WignerOptions& opt) {
    if (lat.spin_dim != 3)
        throw WignerRefused("Wigner start refused: it needs SU(2) spins (spin_dim = 3); this lattice has spin_dim = " +
                            std::to_string(lat.spin_dim));
    const size_t N = lat.lattice_size;
    std::vector<Eigen::Vector3d> seed(N);
    for (size_t i = 0; i < N; ++i) seed[i] = lat.spins[i].head<3>();
    const WignerSampler::GradientFn grad = [&lat, N](const double* x, double* G) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (N >= 512)
#endif
        for (long i = 0; i < long(N); ++i) lat.get_local_field_flat(x, size_t(i), G + 3 * size_t(i));
    };
    return WignerSampler(seed, grad, opt);
}

/// Copy a sample into the lattice's spins.
inline void set_lattice_spins(Lattice& lat, const std::vector<Eigen::Vector3d>& spins) {
    if (spins.size() != lat.lattice_size || lat.spin_dim != 3)
        throw std::invalid_argument("set_lattice_spins: size or spin_dim mismatch");
    for (size_t i = 0; i < lat.lattice_size; ++i) lat.spins[i] = spins[i];
}

}  // namespace classical_spin::dynamics
