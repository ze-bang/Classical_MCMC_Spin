// Simple test program to verify HDF5 PT writer functionality.
// This is a standalone test that doesn't require a full MPI run. It writes
// into `CMAKE_CURRENT_BINARY_DIR` (via CTest's working directory), so CTest
// cleans it up on rebuild.

#include <iostream>
#include <vector>
#include <cstdio>
#include "classical_spin/core/simple_linear_alg.h"

#ifdef HDF5_ENABLED
#include "classical_spin/io/hdf5_io.h"

void test_hdf5_pt_writer() {
    std::cout << "Testing HDF5 Parallel Tempering Writer..." << std::endl;
    
    // Simulation parameters
    double temperature = 0.5;
    size_t lattice_size = 100;
    size_t spin_dim = 3;
    size_t n_sublattices = 2;
    size_t n_samples = 50;
    size_t n_anneal = 1000;
    size_t n_measure = 2000;
    size_t probe_rate = 10;
    size_t swap_rate = 20;
    size_t overrelaxation_rate = 5;
    double acceptance_rate = 0.65;
    double swap_acceptance_rate = 0.48;
    
    // Generate synthetic data
    std::vector<double> energies(n_samples);
    std::vector<SpinVector> magnetizations(n_samples);
    std::vector<std::vector<SpinVector>> sublattice_mags(n_samples);
    
    for (size_t i = 0; i < n_samples; ++i) {
        // Random-ish energy
        energies[i] = -1.5 + 0.1 * std::sin(i * 0.1);
        
        // Random-ish magnetization
        SpinVector mag(spin_dim);
        for (size_t d = 0; d < spin_dim; ++d) {
            mag(d) = 0.3 * std::cos(i * 0.2 + d);
        }
        magnetizations[i] = mag;
        
        // Sublattice magnetizations
        std::vector<SpinVector> sub_mags(n_sublattices);
        for (size_t alpha = 0; alpha < n_sublattices; ++alpha) {
            SpinVector sub_mag(spin_dim);
            for (size_t d = 0; d < spin_dim; ++d) {
                sub_mag(d) = 0.2 * std::sin(i * 0.15 + alpha + d);
            }
            sub_mags[alpha] = sub_mag;
        }
        sublattice_mags[i] = sub_mags;
    }
    
    // Create HDF5 writer
    const char* out_path = "test_pt_output.h5";
    std::remove(out_path);
    std::cout << "  Creating HDF5 file: " << out_path << std::endl;
    HDF5PTWriter writer(out_path, temperature, lattice_size, spin_dim,
                       n_sublattices, n_samples, n_anneal, n_measure, probe_rate,
                       swap_rate, overrelaxation_rate, acceptance_rate,
                       swap_acceptance_rate);
    
    // Write time series
    std::cout << "  Writing time series data..." << std::endl;
    writer.write_timeseries(energies, magnetizations, sublattice_mags);
    
    // Prepare observables data
    std::vector<double> magnetization_means(spin_dim, 0.10);
    std::vector<double> magnetization_errors(spin_dim, 0.01);
    std::vector<std::vector<double>> sublattice_mag_means(n_sublattices);
    std::vector<std::vector<double>> sublattice_mag_errors(n_sublattices);
    std::vector<std::vector<double>> energy_cross_means(n_sublattices);
    std::vector<std::vector<double>> energy_cross_errors(n_sublattices);
    
    for (size_t alpha = 0; alpha < n_sublattices; ++alpha) {
        sublattice_mag_means[alpha] = std::vector<double>(spin_dim, 0.15);
        sublattice_mag_errors[alpha] = std::vector<double>(spin_dim, 0.02);
        energy_cross_means[alpha] = std::vector<double>(spin_dim, 0.05);
        energy_cross_errors[alpha] = std::vector<double>(spin_dim, 0.01);
    }
    
    // Write observables
    std::cout << "  Writing observables data..." << std::endl;
    writer.write_observables(-1.48, 0.03, 1.25, 0.15,
                            magnetization_means, magnetization_errors,
                            sublattice_mag_means, sublattice_mag_errors,
                            energy_cross_means, energy_cross_errors);
    
    writer.close();
    std::cout << "  ✓ HDF5 file created successfully!" << std::endl;
    std::cout << std::endl;
    std::cout << "To inspect the file, run:" << std::endl;
    std::cout << "  h5dump -H test_pt_output.h5" << std::endl;
    std::cout << "  h5ls -r test_pt_output.h5" << std::endl;
}

#endif

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "HDF5 Parallel Tempering Writer Test" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << std::endl;
    
#ifdef HDF5_ENABLED
    std::cout << "HDF5 support: ENABLED" << std::endl;
    std::cout << std::endl;
    
    try {
        test_hdf5_pt_writer();
        std::cout << std::endl;
        std::cout << "========================================" << std::endl;
        std::cout << "All tests passed!" << std::endl;
        std::cout << "========================================" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
#else
    std::cout << "HDF5 support: DISABLED" << std::endl;
    std::cout << "Please compile with -DHDF5_ENABLED to run tests" << std::endl;
    return 1;
#endif
}
