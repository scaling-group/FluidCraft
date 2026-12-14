// Plain structures shared by the kernels and the host orchestration of the 2D step.
// No CUDA language features: included by .cu and .cc files alike.

#pragma once

#include <cstdint>
#include <type_traits>
#include <cuda_runtime_api.h>

#ifdef __CUDACC__
#define FLUIDCRAFT_HD __host__ __device__
#else
#define FLUIDCRAFT_HD
#endif

// Programmatic dependent launch (sm_90): wait for the previous kernel's results, then let
// the next kernel launch while this one runs. Both are no-ops for a kernel launched
// without the attribute (Options::pdl = 0).
// The instructions exist from compute capability 9.0 on; for an older target both calls are left out (such a
// GPU runs every launch in plain stream order).
#ifdef __CUDACC__
namespace fluidcraft::step2d {
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}
}  // namespace fluidcraft::step2d

#define FLUIDCRAFT_PDL()                          \
  do {                                        \
    ::fluidcraft::step2d::pdl_wait();           \
    ::fluidcraft::step2d::pdl_trigger();        \
  } while (0)
#endif

namespace fluidcraft::step2d {

// Side kinds (fluidcraft.ref.boundary.KINDS; KIND in fluidcraft.cuda.step2d).
constexpr int kWallKind = 1, kSlipKind = 2, kInflowKind = 3, kOutflowKind = 4;

// Extent of one level of one environment: n0 x n1 cells, row-major (n1 fastest).
struct Lv {
  int n0, n1;
};

FLUIDCRAFT_HD inline int64_t cells_of(const Lv& l) { return static_cast<int64_t>(l.n0) * l.n1; }

// Domain boundaries (fluidcraft.ref.boundary): per direction ghost cells g, interior cells n,
// periodicity, and per side the kind, the outflow speed and the side velocity of each
// component as a 1D array along the other direction (nullptr: zero).
struct BcDev {
  int g[2], n[2], periodic[2], kind[2][2];
  double speed[2][2];
  const double* v[2][2][2];  // [direction][side][component]
};

// The boundary data of a batch with per-environment data (Config::env_nu, env_bc), for the ENV instances of the
// kernels: with env = 1, environment e reads the line v[d][s][comp] + e vstride[d] and the outflow speed
// speed_env[4 e + 2 d + s] (side_velocity, outflow_speed); with env = 0 every environment reads the fields of
// BcDev. The kernels without batched data take BcDev itself.
struct BcDevEnv : BcDev {
  int env;
  int64_t vstride[2];
  const double* speed_env;
};

template <bool ENV>
using BcOf = std::conditional_t<ENV, BcDevEnv, BcDev>;

// Immersion and force data on the faces and cells (shared by all environments).
struct Geom {
  const double* mu0[2];          // BDIM zeroth moment on the d-faces (bdim.Immersion.mu0)
  const double* mu1n[2][2];      // mu1 n_e on the d-faces
  const double* body[2];         // body velocity on the d-faces
  const unsigned char* band[2];  // 1 where mixing is not the identity (mu0 != 1 or mu1n != 0)
  const double* w[2];            // Poisson weights mu0 x face weights (boundary.poisson_weights)
  const double* live;            // 1 on live cells (not poisson.dead_cells)
  const unsigned char* dead;     // 1 on dead cells
  const unsigned char* cls;      // bit 0: dead; bit 1: the four face weights of the cell are exactly 1
  const double* sigma;           // target divergence on the cells (nullptr: zero)
  const double* fw[2];           // own faces of the force (0/1), component j
  const double* oc;              // own cells (0/1)
  const double* pd[2];           // D(mu e_j) on the cells, the pressure part of the force
  int body_env;                  // 1: body[d] holds one field per environment (E, n_0, n_1), Config::env_body
};

constexpr int kSumsDev = 8;  // momentum-exchange sums per step and environment (step.h kSums)

// Scalars of one CG solve, one per environment (fluidcraft.ref.poisson.solve_weighted).
struct CgState {
  double rz, pap, alpha, beta, rr, bb, target, rzo;
  int k, active, pad0, pad1;
};

}  // namespace fluidcraft::step2d
