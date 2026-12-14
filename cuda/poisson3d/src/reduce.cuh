// Shared device helpers of the 3D Poisson solver: index wrapping, fixed-order reductions,
// the CG scalars.
//
// Determinism: every sum has a tree fixed by the launch
// shape, which depends only on the grid: a warp shuffle tree inside each warp, the warps in
// index order, the per-block partial sums folded in index order by one block. No atomics.

#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace fluidcraft::poisson3d {

// Scalars of one CG solve (fluidcraft.ref.poisson.solve_weighted).
struct CgState {
  double rz, pap, alpha, beta, rr, bb, target, rzo;
  int k, active, maxiter, flexible;
  int xzero;  // 1: the solve started from x = 0 (cg_start); 0 for any other start
  // M-CG; zero from every start, read only by cg_check's guard,
  // cg_save, cg_finish and cg_restore: the smallest r.r of the iterations 1 .. k (best_k = 0: none yet), the
  // iterations since it last fell, why the loop stopped without converging (1: stagnation, 2: maxiter), and the
  // flags of the copy of x to "xbest" in this iteration (save) and of its copy back at the end (restore).
  double best_rr;
  int best_k, since, stop, save, restore;
};

__device__ __forceinline__ int wrap(int i, int n) {
  i %= n;
  return i < 0 ? i + n : i;
}

// Sum over all threads of the block (blockDim a multiple of 32, at most 1024); the result is
// valid in thread 0. `sh` holds 32 doubles.
__device__ __forceinline__ double block_sum(double v, double* sh) {
  const int tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  const int nt = blockDim.x * blockDim.y * blockDim.z;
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

// Sum of part[0 .. nb) by one block of 256 threads in a fixed order; valid in thread 0.
__device__ __forceinline__ double fold(const double* __restrict__ part, int nb, double* sh) {
  double s = 0.0;
  for (int b = threadIdx.x; b < nb; b += blockDim.x) s += part[b];
  return block_sum(s, sh);
}

// ---------------------------------------------------------------- CG scalars (one block, 256 threads)

// After init: part[0 .. nb) hold the partial sums of rhs.rhs.
__global__ void cg_start(const double* __restrict__ part, int nb, double tol, int maxiter, int flexible,
                         CgState* st, unsigned long long handle, int* any) {
  __shared__ double sh[32];
  const double bb = fold(part, nb, sh);
  if (threadIdx.x == 0) {
    CgState s{};
    s.bb = bb;
    s.rr = bb;
    const double bnorm = sqrt(bb);
    s.target = tol * (bnorm > 0.0 ? bnorm : 1.0);
    s.k = 0;
    s.maxiter = maxiter;
    s.flexible = flexible;
    s.xzero = 1;
    s.active = (0 < maxiter) && (sqrt(s.rr) > s.target);
    *st = s;
    if (handle) cudaGraphSetConditional(handle, s.active ? 1u : 0u);
    if (any) *any = s.active;
  }
}

// Config::compatible: the start from the partial sums of b.b (nbb) and of the projected r.r (nbr), with the
// x = 0 flag of the caller's start (xzero: 1 from cg_start's paths, 0 from a caller's x).
__global__ void cg_start2(const double* __restrict__ pbb, int nbb, const double* __restrict__ prr, int nbr,
                          double tol, int maxiter, int flexible, int xzero, CgState* st, unsigned long long handle,
                          int* any) {
  __shared__ double sh[32];
  const double bb = fold(pbb, nbb, sh);
  const double rr = fold(prr, nbr, sh);
  if (threadIdx.x == 0) {
    CgState s{};
    s.bb = bb;
    s.rr = rr;
    const double bnorm = sqrt(bb);
    s.target = tol * (bnorm > 0.0 ? bnorm : 1.0);
    s.k = 0;
    s.maxiter = maxiter;
    s.flexible = flexible;
    s.xzero = xzero;
    s.active = (0 < maxiter) && (sqrt(s.rr) > s.target);
    *st = s;
    if (handle) cudaGraphSetConditional(handle, s.active ? 1u : 0u);
    if (any) *any = s.active;
  }
}

// After z = M r: part holds [r.z | r.z_old] partials, nb each.
__global__ void cg_beta(const double* __restrict__ part, int nb, CgState* st) {
  __shared__ double sh[32];
  const double rz = fold(part, nb, sh);
  const double rzo = st->flexible ? fold(part + nb, nb, sh) : 0.0;
  if (threadIdx.x == 0) {
    CgState s = *st;
    if (s.k == 0) {
      s.beta = 0.0;
    } else {
      s.beta = s.flexible ? (rz - rzo) / s.rz : rz / s.rz;
    }
    s.rz = rz;
    s.rzo = rzo;
    *st = s;
  }
}

// After p and K p: part holds p.Kp partials.
__global__ void cg_alpha(const double* __restrict__ part, int nb, CgState* st) {
  __shared__ double sh[32];
  const double pap = fold(part, nb, sh);
  if (threadIdx.x == 0) {
    st->pap = pap;
    st->alpha = st->rz / pap;
  }
}

// After x += alpha p, r -= alpha K p: part holds r.r partials.
// stag > 0 (M-CG, the float64 cycle): the guard. The loop also stops when the
// smallest r.r has not fallen for `stag` iterations (stop = 1); x is saved to "xbest" (cg_save) when it is the best so
// far, not converged, and within `accept` times the target. stag = 0: as before.
__global__ void cg_check(const double* __restrict__ part, int nb, CgState* st, unsigned long long handle,
                         int* any, int stag = 0, double accept = 0.0) {
  __shared__ double sh[32];
  const double rr = fold(part, nb, sh);
  if (threadIdx.x == 0) {
    CgState s = *st;
    s.rr = rr;
    s.k += 1;
    s.active = (s.k < s.maxiter) && (sqrt(s.rr) > s.target);
    if (stag > 0) {
      s.save = 0;
      if (sqrt(s.rr) > s.target) {  // not converged
        if (s.best_k == 0 || s.rr < s.best_rr) {
          s.best_rr = s.rr;
          s.best_k = s.k;
          s.since = 0;
          s.save = (s.active && sqrt(s.rr) <= accept * s.target) ? 1 : 0;
        } else {
          s.since += 1;
          if (s.active && s.since >= stag) {
            s.active = 0;
            s.stop = 1;
          }
        }
        if (!s.active && s.stop == 0) s.stop = 2;
      }
    }
    *st = s;
    if (handle) cudaGraphSetConditional(handle, s.active ? 1u : 0u);
    if (any) *any = s.active;
  }
}

// ---------------------------------------------------------------- M-CG

constexpr int kCgLog = 256;          // entries of the stagnation log of a solver
constexpr int kCgCopyBlocks = 1024;  // blocks of cg_save and cg_restore (grid-stride; most launches return at once)

// x -> xb when cg_check marked this iteration's iterate as the best so far (within accept times the target).
__global__ void cg_save(const CgState* __restrict__ st, const double* __restrict__ x, double* __restrict__ xb,
                        int64_t n) {
  if (!st->save) return;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    xb[i] = x[i];
}

// After the loop: a solve that stopped without converging (stop = 1 stagnation, 2 maxiter) gets a log entry (solve
// number, stop, best |r| / |b|, the best iteration, the iterations done, accepted); accepted when the best |r| is within
// `accept` times the target. Then x is to be replaced by the best iterate when that is an earlier one (restore), and
// r.r reports the best. cnt[0] counts every solve, cnt[1] the entries (kept below kCgLog; the count goes on).
__global__ void cg_finish(CgState* st, double accept, double* log, unsigned long long* cnt) {
  if (threadIdx.x == 0) {
    CgState s = *st;
    const unsigned long long seq = cnt[0];
    cnt[0] = seq + 1;
    s.restore = 0;
    if (s.stop) {
      const double bn = sqrt(s.bb) > 0.0 ? sqrt(s.bb) : 1.0;
      const int ok = (s.best_k > 0 && sqrt(s.best_rr) <= accept * s.target) ? 1 : 0;
      s.restore = (ok && s.best_k != s.k) ? 1 : 0;
      if (ok) s.rr = s.best_rr;
      const unsigned long long e = cnt[1];
      cnt[1] = e + 1;
      if (e < static_cast<unsigned long long>(kCgLog)) {
        double* q = log + 6 * e;
        q[0] = static_cast<double>(seq);
        q[1] = static_cast<double>(s.stop);
        q[2] = sqrt(s.best_rr) / bn;
        q[3] = static_cast<double>(s.best_k);
        q[4] = static_cast<double>(s.k);
        q[5] = static_cast<double>(ok);
      }
    }
    *st = s;
  }
}

// x <- xb when cg_finish chose the earlier best iterate.
__global__ void cg_restore(const CgState* __restrict__ st, const double* __restrict__ xb, double* __restrict__ x,
                           int64_t n) {
  if (!st->restore) return;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    x[i] = xb[i];
}

}  // namespace fluidcraft::poisson3d
