// Host-side entry points of the fluidcraft kernels.
//
// Plain C++: included by the CUDA sources that implement them and by the XLA
// FFI handlers (compiled by the host compiler) that call them.
//
// Conventions shared by every entry point:
//
// * A field component is one array of shape (E_k, n_0, ..., n_{N-1}),
//   row-major, the last index fastest. Several components (velocity, the
//   mu1 n tensor) are passed as separate arrays (structure of arrays).
// * E_k is the number of environments of that array: either the batch size E
//   of the call, or 1, which broadcasts the array to every environment
//   (stride 0). Outputs always have E environments.
// * N (ndim) is 2 or 3; 2D and 3D share one templated code path.
// * The grid is uniform and periodic with spacing h.
// * Every entry point only enqueues work on `stream` and returns the launch
//   status; it never synchronises, so XLA may capture it in a CUDA graph.
// * `mover` selects the data movement scheme where a kernel has several:
//   0 automatic, 1 scalar (one thread per cell), 2 pack (16-byte vectors along
//   the last index), 3 rows (kernel A: packs with R cells along index 0 per
//   thread; 18, 20, 24 force R = 2, 4, 8), 4 tile (kernel B: shared-memory
//   tiles, one thread per cell of a colour), 5 pipe (kernel A: rows, kernel B:
//   pack, each with the next tile's loads in flight through cp.async; kernel
//   A's 52, 54, 58 force R = 2, 4, 8). A kernel returns cudaErrorInvalidValue
//   for a mover it does not implement or cannot run on the given arrays. All
//   movers of a kernel give bitwise identical results.

#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace fluidcraft::kernels {

enum class DType : int { F32 = 0, F64 = 1 };

constexpr int kMaxDim = 3;

// One call: N spatial sizes, the batch size E, and per-array environment counts.
struct Shape {
  int ndim;
  int64_t n[kMaxDim];
  int64_t envs;
};

// ---- kernel C: BDIM mixing (fluidcraft.ref.bdim.mix) ---------------------------
//
// Forward and tangent (the map is linear in f and b):
//   u_d = mu0_d f_d + (1 - mu0_d) b_d + sum_e mu1n_{de} (g_d[i+e] - g_d[i-e]) / (2h),
//   g_d = f_d - b_d.
// in  = f[N], b[N], mu0[N], mu1n[N*N] (row d, column e); out = u[N].
cudaError_t bdim_mix_forward(DType t, const Shape& s, const void* const* in,
                             const int64_t* in_envs, void* const* out, double h, int mover,
                             cudaStream_t stream);

// Adjoint: given the cotangent w of u,
//   ct_g_d = sum_e (q_de[i-e] - q_de[i+e]) / (2h),  q_de = w_d mu1n_{de},
//   ct_f_d = mu0_d w_d + ct_g_d,  ct_b_d = (1 - mu0_d) w_d - ct_g_d.
// in  = w[N], mu0[N], mu1n[N*N]; out = ct_f[N], ct_b[N].
cudaError_t bdim_mix_adjoint(DType t, const Shape& s, const void* const* in,
                             const int64_t* in_envs, void* const* out, double h, int mover,
                             cudaStream_t stream);

// ---- kernel A: fused advection-diffusion predictor -------------------------
//
// f = u + dt (-N(u) + nu L u) with N = fluidcraft.ref.ops.convection_central and
// L = fluidcraft.ref.ops.laplacian.
// forward: in = u[N]; out = f[N].
// tangent: in = u[N], v[N]; out = df[N] = v + dt (-N'(u) v + nu L v).
// adjoint: in = u[N], w[N]; out = ubar[N] = w + dt (-N'(u)^T w + nu L w).
cudaError_t advect_forward(DType t, const Shape& s, const void* const* in,
                           const int64_t* in_envs, void* const* out, double h,
                           double nu, double dt, int mover, cudaStream_t stream);
cudaError_t advect_tangent(DType t, const Shape& s, const void* const* in,
                           const int64_t* in_envs, void* const* out, double h,
                           double nu, double dt, int mover, cudaStream_t stream);
cudaError_t advect_adjoint(DType t, const Shape& s, const void* const* in,
                           const int64_t* in_envs, void* const* out, double h,
                           double nu, double dt, int mover, cudaStream_t stream);

// ---- kernel B: red-black Gauss-Seidel smoother for D(mu G phi) = g ---------
//
// `sweeps` sweeps, each a half-sweep on one colour and then on the other, all
// inside one kernel (temporal blocking); `red_first` picks the colour order.
// The operator, its diagonal and the dead-cell rule are those of
// fluidcraft.ref.multigrid (red cells have an even index sum).
// forward: in = x[1], g[1], mu[N]; out = x_new[1].
// adjoint: in = w[1], mu[N]; out = xbar[1], gbar[1] (the transposed half-sweeps
//          in reverse order).
// mover: 0 auto, 2 pack (register super-slots), 4 tile (shared-memory tiles),
// 5 pipe (pack with asynchronous prefetch of the next tile); 32, 33, 34 the
// pack mover and 40, 41, 42 the pipe mover with tile variant 0, 1, 2 (tuning).
cudaError_t rbgs_forward(DType t, const Shape& s, const void* const* in,
                         const int64_t* in_envs, void* const* out, double h,
                         int sweeps, bool red_first, int mover, cudaStream_t stream);
cudaError_t rbgs_adjoint(DType t, const Shape& s, const void* const* in,
                         const int64_t* in_envs, void* const* out, double h,
                         int sweeps, bool red_first, int mover, cudaStream_t stream);

}  // namespace fluidcraft::kernels
