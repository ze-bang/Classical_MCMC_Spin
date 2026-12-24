#ifndef GPU_COMMON_HELPERS_CUH
#define GPU_COMMON_HELPERS_CUH

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include <thrust/copy.h>

// ======================= CUDA error checking =======================
// Host-side helper that turns a silent CUDA failure (bad launch config,
// illegal memory access, out-of-memory, ...) into a loud C++ exception
// instead of producing wrong numbers. Use GPU_CHECK(expr) around CUDA
// runtime calls and GPU_CHECK_KERNEL() after a kernel launch.
#ifndef __CUDACC_RTC__
inline void gpu_check_impl(cudaError_t err, const char* what,
                           const char* file, int line) {
    if (err != cudaSuccess) {
        std::string msg = std::string("CUDA error: ") + cudaGetErrorString(err) +
                          " (" + what + ") at " + file + ":" + std::to_string(line);
        throw std::runtime_error(msg);
    }
}
#define GPU_CHECK(expr) ::gpu_check_impl((expr), #expr, __FILE__, __LINE__)
// Synchronize and check both launch and execution errors of the last kernel.
#define GPU_CHECK_KERNEL()                                                     \
    do {                                                                       \
        ::gpu_check_impl(cudaGetLastError(), "kernel launch", __FILE__, __LINE__); \
        ::gpu_check_impl(cudaDeviceSynchronize(), "kernel execution",          \
                         __FILE__, __LINE__);                                  \
    } while (0)
#endif

// ======================= Spin upload =======================
// Copies the host spins into a lattice handle's device state (Lattice and MixedLattice handles alike).
template <class Handle>
inline void upload_spin_state(Handle* handle, const std::vector<double>& flat_spins) {
    if (!handle) return;
    handle->state.resize(flat_spins.size());
    thrust::copy(flat_spins.begin(), flat_spins.end(), handle->state.begin());
    handle->has_state = true;
}

// ======================= Double atomicAdd for older architectures =======================

// atomicAdd for double is only natively supported on compute capability 6.0+
// This provides a fallback implementation for older GPUs
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 600
__device__ inline double atomicAdd_double(double* address, double val) {
    unsigned long long int* address_as_ull = (unsigned long long int*)address;
    unsigned long long int old = *address_as_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_ull, assumed,
                        __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
    return __longlong_as_double(old);
}
#define ATOMIC_ADD_DOUBLE(addr, val) atomicAdd_double(addr, val)
#else
#define ATOMIC_ADD_DOUBLE(addr, val) atomicAdd(addr, val)
#endif

// ======================= Device Helper Functions (inline for cross-TU use) =======================

/**
 * Matrix-vector multiplication: result = matrix * vector
 */
__device__ __forceinline__
void multiply_matrix_vector_device(double* result, const double* matrix, const double* vector, size_t n) {
    if (n == 3) {
        result[0] = matrix[0] * vector[0] + matrix[1] * vector[1] + matrix[2] * vector[2];
        result[1] = matrix[3] * vector[0] + matrix[4] * vector[1] + matrix[5] * vector[2];
        result[2] = matrix[6] * vector[0] + matrix[7] * vector[1] + matrix[8] * vector[2];
    } else if (n == 8) {
        #pragma unroll
        for (size_t i = 0; i < 8; ++i) {
            double temp = 0.0;
            #pragma unroll
            for (size_t j = 0; j < 8; ++j) {
                temp += matrix[i * 8 + j] * vector[j];
            }
            result[i] = temp;
        }
    } else {
        #pragma unroll 4
        for (size_t i = 0; i < n; ++i) {
            result[i] = 0.0;
            #pragma unroll 4
            for (size_t j = 0; j < n; ++j) {
                result[i] += matrix[i * n + j] * vector[j];
            }
        }
    }
}

/**
 * Compute trilinear field contribution: result = T · spin1 · spin2 for each component
 */
__device__ __forceinline__
void contract_trilinear_field_device(double* result, const double* tensor, 
                                      const double* spin1, const double* spin2, size_t n) {
    if (n == 3) {
        result[0] = result[1] = result[2] = 0.0;
        
        for (size_t j = 0; j < 3; ++j) {
            for (size_t k = 0; k < 3; ++k) {
                double spin_product = spin1[j] * spin2[k];
                result[0] += tensor[0 * 9 + j * 3 + k] * spin_product;
                result[1] += tensor[1 * 9 + j * 3 + k] * spin_product;
                result[2] += tensor[2 * 9 + j * 3 + k] * spin_product;
            }
        }
    } else if (n == 8) {
        #pragma unroll
        for (size_t i = 0; i < 8; ++i) {
            result[i] = 0.0;
        }
        
        #pragma unroll
        for (size_t j = 0; j < 8; ++j) {
            #pragma unroll
            for (size_t k = 0; k < 8; ++k) {
                double spin_product = spin1[j] * spin2[k];
                #pragma unroll
                for (size_t i = 0; i < 8; ++i) {
                    result[i] += tensor[i * 64 + j * 8 + k] * spin_product;
                }
            }
        }
    } else {
        #pragma unroll 4
        for (size_t i = 0; i < n; ++i) {
            result[i] = 0.0;
        }
        
        #pragma unroll 2
        for (size_t j = 0; j < n; ++j) {
            #pragma unroll 2
            for (size_t k = 0; k < n; ++k) {
                double spin_product = spin1[j] * spin2[k];
                #pragma unroll 4
                for (size_t i = 0; i < n; ++i) {
                    result[i] += tensor[i * n * n + j * n + k] * spin_product;
                }
            }
        }
    }
}

/**
 * Cross product for SU(2) spins (3 components)
 */
__device__ __forceinline__
void cross_product_SU2_device(double* result, const double* a, const double* b) {
    result[0] = a[1] * b[2] - a[2] * b[1];
    result[1] = a[2] * b[0] - a[0] * b[2];
    result[2] = a[0] * b[1] - a[1] * b[0];
}

/**
 * Cross product for SU(3) spins (8 components using Gell-Mann structure constants)
 */
__device__ __forceinline__
void cross_product_SU3_device(double* result, const double* a, const double* b) {
    constexpr double sqrt3_2 = 0.86602540378443864676372317075294; // sqrt(3)/2
    
    // Component 0 (λ_1): f_{123}, f_{147}, f_{156}
    result[0] = a[1]*b[2] - a[2]*b[1] + 0.5*(a[3]*b[6] - a[6]*b[3]) - 0.5*(a[4]*b[5] - a[5]*b[4]);
    
    // Component 1 (λ_2): f_{213}, f_{246}, f_{257}
    result[1] = a[2]*b[0] - a[0]*b[2] + 0.5*(a[3]*b[5] - a[5]*b[3]) + 0.5*(a[4]*b[6] - a[6]*b[4]);
    
    // Component 2 (λ_3): f_{312}, f_{345}, f_{367}
    result[2] = a[0]*b[1] - a[1]*b[0] + 0.5*(a[3]*b[4] - a[4]*b[3]) - 0.5*(a[5]*b[6] - a[6]*b[5]);
    
    // Component 3 (λ_4): f_{147}, f_{246}, f_{345}, f_{458}
    result[3] = 0.5*(a[6]*b[0] - a[0]*b[6]) + 0.5*(a[5]*b[1] - a[1]*b[5]) + 
                0.5*(a[4]*b[2] - a[2]*b[4]) + sqrt3_2*(a[4]*b[7] - a[7]*b[4]);
    
    // Component 4 (λ_5): f_{156}, f_{257}, f_{345}, f_{458}
    result[4] = -0.5*(a[5]*b[0] - a[0]*b[5]) + 0.5*(a[6]*b[1] - a[1]*b[6]) + 
                0.5*(a[2]*b[3] - a[3]*b[2]) + sqrt3_2*(a[7]*b[3] - a[3]*b[7]);
    
    // Component 5 (λ_6): f_{156}, f_{246}, f_{367}, f_{678}
    result[5] = -0.5*(a[0]*b[4] - a[4]*b[0]) + 0.5*(a[1]*b[3] - a[3]*b[1]) - 
                0.5*(a[6]*b[2] - a[2]*b[6]) + sqrt3_2*(a[6]*b[7] - a[7]*b[6]);
    
    // Component 6 (λ_7): f_{147}, f_{257}, f_{367}, f_{678}
    result[6] = 0.5*(a[0]*b[3] - a[3]*b[0]) + 0.5*(a[1]*b[4] - a[4]*b[1]) - 
                0.5*(a[2]*b[5] - a[5]*b[2]) + sqrt3_2*(a[7]*b[5] - a[5]*b[7]);
    
    // Component 7 (λ_8): f_{458}, f_{678}
    result[7] = sqrt3_2*(a[3]*b[4] - a[4]*b[3]) + sqrt3_2*(a[5]*b[6] - a[6]*b[5]);
}

// ======================= Shared Device Functions for Local Field Computation =======================

/**
 * Initialize local field with negative external field: H = -B
 */
__device__ __forceinline__
void init_local_field_device(double* local_field, const double* external_field, size_t spin_dim) {
    for (size_t i = 0; i < spin_dim; ++i) {
        local_field[i] = -external_field[i];
    }
}

/**
 * Add onsite contribution to local field: H += scale * J_onsite * S
 * For quadratic onsite energy E = S^T A S, the derivative gives scale=2
 */
__device__ __forceinline__
void add_onsite_contribution_device(double* local_field, const double* onsite_matrix, 
                                     const double* spin, double* temp, size_t spin_dim,
                                     double scale = 2.0) {
    multiply_matrix_vector_device(temp, onsite_matrix, spin, spin_dim);
    for (size_t i = 0; i < spin_dim; ++i) {
        local_field[i] += scale * temp[i];
    }
}

/**
 * Add bilinear contribution to local field: H += J * S_partner
 */
__device__ __forceinline__
void add_bilinear_contribution_device(double* local_field, const double* bilinear_matrix,
                                       const double* partner_spin, double* temp, size_t spin_dim) {
    multiply_matrix_vector_device(temp, bilinear_matrix, partner_spin, spin_dim);
    for (size_t i = 0; i < spin_dim; ++i) {
        local_field[i] += temp[i];
    }
}

/**
 * Add drive field contribution to local field
 */
__device__ __forceinline__
void add_drive_field_device(double* local_field,
                            const double* field_drive_1, const double* field_drive_2,
                            size_t atom, double amplitude, double width, double frequency,
                            double t_pulse_1, double t_pulse_2, double curr_time,
                            size_t spin_dim) {
    // NOTE: this must match Lattice::drive_field_at_time_flat (CPU) exactly.
    //   factor_i = amplitude * exp(-(dt_i / (2*width))^2) * cos(frequency * dt_i)
    // with dt_i = curr_time - t_pulse_i, evaluated independently per pulse.
    if (amplitude != 0.0) {
        const double t1_diff = curr_time - t_pulse_1;
        const double t2_diff = curr_time - t_pulse_2;
        const double inv_2w = 1.0 / (2.0 * width);
        const double a1 = t1_diff * inv_2w;
        const double a2 = t2_diff * inv_2w;
        const double factor1 = amplitude * exp(-a1 * a1) * cos(frequency * t1_diff);
        const double factor2 = amplitude * exp(-a2 * a2) * cos(frequency * t2_diff);

        for (size_t i = 0; i < spin_dim; ++i) {
            local_field[i] -= factor1 * field_drive_1[atom * spin_dim + i]
                            + factor2 * field_drive_2[atom * spin_dim + i];
        }
    }
}

/**
 * Compute Landau-Lifshitz derivative: dsdt = H_eff × spin (SU(2)), and the
 * Lie-Poisson equation dn_a/dt = 2 f_abc H_b n_c for SU(3) Gell-Mann vectors
 * n = <lambda> ([lambda_a, lambda_b] = 2i f_abc lambda_c; see
 * core/su3_coherent_state.h). The host refuses the GPU path for the legacy
 * bracket convention (MixedLattice::check_gpu_supported).
 */
__device__ __forceinline__
void compute_ll_derivative_device(double* dsdt, const double* spin, 
                                   const double* local_field, size_t spin_dim) {
    if (spin_dim == 3) {
        cross_product_SU2_device(dsdt, local_field, spin);
    } else if (spin_dim == 8) {
        cross_product_SU3_device(dsdt, local_field, spin);
        for (int a = 0; a < 8; ++a) dsdt[a] *= 2.0;   // kGellMannBracket
    } else {
        // Generic case - zero for now
        for (size_t i = 0; i < spin_dim; ++i) {
            dsdt[i] = 0.0;
        }
    }
}

// ======================= Common GPU Kernels =======================

/**
 * Update array: out = a1*in1 + a2*in2
 */
__global__
void update_arrays_kernel(
    double* out,
    const double* in1, double a1,
    const double* in2, double a2,
    size_t size
);

/**
 * Update array: out = a1*in1 + a2*in2 + a3*in3
 */
__global__
void update_arrays_three_kernel(
    double* out,
    const double* in1, double a1,
    const double* in2, double a2,
    const double* in3, double a3,
    size_t size
);

/**
 * Fused RK4 final update: state = state + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)
 * Reduces 4 kernel launches to 1
 */
__global__
void rk4_final_update_kernel(
    double* state,
    const double* k1, const double* k2,
    const double* k3, const double* k4,
    double dt_over_6,
    size_t size
);

/**
 * Up to 13 stage vectors and coefficients of one Runge-Kutta combination
 * (Butcher-tableau row), passed to rk_lincomb_kernel by value.
 */
struct RKCombination {
    static constexpr int kMaxTerms = 13;
    const double* k[kMaxTerms];
    double coef[kMaxTerms];
    int m;
};

/**
 * Generic stage update of the tableau steppers (gpu/ode/integrator.cuh):
 * out[i] = base_scale * base[i] + dt * Σ_j comb.coef[j] * comb.k[j][i]
 * (base may be null, then only the sum). Grid-stride loop with a size_t
 * index; `out` may alias `base` (each element is read before it is written).
 */
__global__
void rk_lincomb_kernel(
    double* out,
    const double* base, double base_scale,
    RKCombination comb,
    double dt,
    size_t size
);

/**
 * Normalize spins to specified length
 */
__global__
void normalize_spins_kernel(
    double* d_spins,
    double spin_length,
    size_t lattice_size,
    size_t spin_dim
);

/**
 * Compute magnetization (local and staggered) per component
 */
__global__
void compute_magnetization_kernel(
    const double* d_spins,
    double* d_mag_local,
    double* d_mag_staggered,
    size_t lattice_size,
    size_t spin_dim,
    size_t N_atoms
);

#endif // GPU_COMMON_HELPERS_CUH
