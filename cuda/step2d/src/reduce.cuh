// Fixed-order reductions and the CG scalars of the 2D step.
//
// Determinism: every sum has a tree fixed by the launch
// shape, which depends only on the grid: a warp shuffle tree inside each warp, the warps
// in index order, the blocks' partial sums folded by one block in a fixed order. No
// atomics. The same build gives the same bits on every node.

#pragma once

#include <cuda_runtime.h>

#include "types.h"

namespace fluidcraft::step2d {

// Sum over the `nt` threads of a block (nt a multiple of 32, at most 1024); the result is
// valid in thread 0. `sh` holds 32 doubles.
__device__ __forceinline__ double block_sum(double v, double* sh, int tid, int nt) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  if ((tid & 31) == 0) sh[tid >> 5] = v;
  __syncthreads();
  double t = 0.0;
  if (tid < 32) {
    t = tid < (nt >> 5) ? sh[tid] : 0.0;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffffu, t, o);
  }
  __syncthreads();
  return t;
}

// out[e * K + k] = sum over b < nb of part[(e * K + k) * nb + b]; grid (K, E), 256 threads.
__global__ void finish_sums(int nb, const double* __restrict__ part, double* __restrict__ out) {
  ::fluidcraft::step2d::pdl_wait();
  __shared__ double sh[32];
  const int k = blockIdx.x, e = blockIdx.y, K = gridDim.x;
  const double* p = part + (static_cast<int64_t>(e) * K + k) * nb;
  double s = 0.0;
  for (int b = threadIdx.x; b < nb; b += blockDim.x) s += p[b];
  const double t = block_sum(s, sh, threadIdx.x, blockDim.x);
  if (threadIdx.x == 0) out[static_cast<int64_t>(e) * K + k] = t;
  __syncthreads();
  ::fluidcraft::step2d::pdl_trigger();
}

// ---------------------------------------------------------------- CG scalars, one thread per env

// After cg_init: sums = (b.b, r.r) per env.
__global__ void cg_start(int envs, double tol, int maxiter, const double* __restrict__ sums,
                         CgState* st, unsigned long long handle, int* any_out) {
  ::fluidcraft::step2d::pdl_wait();
  int any = 0;
  for (int e = threadIdx.x; e < envs; e += blockDim.x) {
    CgState s{};
    s.bb = sums[2 * e];
    s.rr = sums[2 * e + 1];
    const double bnorm = sqrt(s.bb);
    s.target = tol * (bnorm > 0.0 ? bnorm : 1.0);
    s.k = 0;
    s.active = (0 < maxiter) && (sqrt(s.rr) > s.target);
    st[e] = s;
    any |= s.active;
  }
  any = __syncthreads_or(any);
  if (threadIdx.x == 0) {
    if (handle) cudaGraphSetConditional(handle, any ? 1u : 0u);
    if (any_out) *any_out = any;
  }
  __syncthreads();
  ::fluidcraft::step2d::pdl_trigger();
}

// After the first preconditioner application: sums = (r.z) per env.
__global__ void cg_first_rz(int envs, const double* __restrict__ sums, CgState* st) {
  ::fluidcraft::step2d::pdl_wait();
  for (int e = threadIdx.x; e < envs; e += blockDim.x) st[e].rz = sums[e];
  __syncthreads();
  ::fluidcraft::step2d::pdl_trigger();
}

// After ap = K p: sums = (p.ap) per env.
__global__ void cg_alpha(int envs, const double* __restrict__ sums, CgState* st) {
  ::fluidcraft::step2d::pdl_wait();
  for (int e = threadIdx.x; e < envs; e += blockDim.x) {
    st[e].pap = sums[e];
    st[e].alpha = st[e].active ? st[e].rz / st[e].pap : 0.0;
  }
  __syncthreads();
  ::fluidcraft::step2d::pdl_trigger();
}

// After z = M r: sums = (r.z, r.r[, r.z_old]) per env, `npairs` of them.
__global__ void cg_beta(int envs, int npairs, int flexible, int maxiter,
                        const double* __restrict__ sums, CgState* st, unsigned long long handle,
                        int* any_out) {
  ::fluidcraft::step2d::pdl_wait();
  int any = 0;
  for (int e = threadIdx.x; e < envs; e += blockDim.x) {
    CgState s = st[e];
    const double rz_new = sums[npairs * e], rr = sums[npairs * e + 1];
    if (s.active) {
      s.beta = flexible ? (rz_new - sums[npairs * e + 2]) / s.rz : rz_new / s.rz;
      s.rz = rz_new;
      s.rr = rr;
      s.k += 1;
      s.active = (s.k < maxiter) && (sqrt(s.rr) > s.target);
    } else {
      s.beta = 0.0;
    }
    st[e] = s;
    any |= s.active;
  }
  any = __syncthreads_or(any);
  if (threadIdx.x == 0) {
    if (handle) cudaGraphSetConditional(handle, any ? 1u : 0u);
    if (any_out) *any_out = any;
  }
  __syncthreads();
  ::fluidcraft::step2d::pdl_trigger();
}

}  // namespace fluidcraft::step2d
