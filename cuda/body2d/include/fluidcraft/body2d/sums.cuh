// Fixed-order sums over a body window: the mass matrix, the momentum of
// u_def, and the generic stages of every window sum.
//
// fluidcraft.ref.free_body.momentum_free and the mass matrix of fluidcraft.ref.free_body:
// M_jk = <e_j, (1 - mu0) e_k>, P_j = <e_j, (1 - mu0) u_def>, each a sum over
// the d-faces per direction, vol * ((0 + S_0) + S_1). The modes are the
// translations and the rotation about x_c (masked by own for a rigid body
// with walls), so per direction only five sums are not identically zero:
//   T0 = m_d (w m_d), T1 = m_2 (w m_2), T2 = m_d (w m_2), T3 = m_d (w u), T4 = m_2 (w u)
// with w = 1 - mu0; the others are products with an exact zero, summed as +0.
//
// Every window sum follows the tree of ops.fixed_sum over the flattened window
// (padded to 2^L) in three stages, all with fixed operand pairs:
//   1. P1 = 2^L / 8 threads, each folding the 8 elements p, p + P1, ... (fold_class);
//   2. one block of 512 threads per sum, each folding P1 / 512 partials in registers,
//      then the block in shared memory (fold_kernel);
//   3. one thread per environment assembles the result (mass_solve_kernel and the
//      Schur solve of schur.cu).

#pragma once

#include <cstdint>

#include "fluidcraft/body2d/body.h"
#include "fluidcraft/body2d/common.cuh"
#include "fluidcraft/body2d/fold.cuh"
#include "fluidcraft/body2d/point.cuh"

namespace fluidcraft {
namespace body2d {
namespace {

constexpr int kPartJ = 8;           // stage 1: terms per thread
constexpr int kPartThreads = 256;
constexpr int kFoldThreads = 512;   // stage 2: threads per sum

__host__ __device__ __forceinline__ int64_t part1_of(int64_t cells) { return partials_of(cells, kPartJ); }

// Lever-arm tables of a window (written by prep): the 1-face levers x - x_c for window
// columns kx = -1 .. w0, then the 0-face levers y - y_c for rows ky = -1 .. w1.
__host__ __device__ __forceinline__ int lev_size(int w0, int w1) { return (w0 + 2) + (w1 + 2); }
__device__ __forceinline__ double lev_x(const double* lev, int kx) { return lev[kx + 1]; }
__device__ __forceinline__ double lev_y(const double* lev, int w0, int ky) { return lev[w0 + 2 + ky + 1]; }

// rigid mode k on the d-face of window cell (kx, ky), unmasked
__device__ __forceinline__ double mode_at(const double* lev, int w0, int k, int d, int kx, int ky) {
  if (k < 2) return k == d ? 1.0 : 0.0;
  return d == 0 ? -lev_y(lev, w0, ky) : lev_x(lev, kx);
}

struct LevArgs {
  Grid2 g;
  int win0, win1;
  int nearest;      // nearest periodic image (deforming body)
  const int* start; // per env 4
  const double* xc; // per env 2
  double* lev;      // per env lev_size
};

// The lever tables, by the block of environment env (after the window start is known).
__device__ __forceinline__ void fill_levers(const LevArgs& a, int env) {
  const int w0 = a.win0, w1 = a.win1;
  const int sx = a.start[4 * env], sy = a.start[4 * env + 1];
  const double p0 = a.nearest ? period_of(a.g, 0) : 0.0, p1 = a.nearest ? period_of(a.g, 1) : 0.0;
  const double ip0 = p0 > 0.0 ? 1.0 / p0 : 0.0, ip1 = p1 > 0.0 ? 1.0 / p1 : 0.0;
  double* lev = a.lev + static_cast<int64_t>(env) * lev_size(w0, w1);
  for (int i = threadIdx.x; i < lev_size(w0, w1); i += blockDim.x) {
    if (i < w0 + 2) {
      const int ix = stored_index(sx, i - 1, a.g.n[0]);
      lev[i] = lever(stored_coord(ix, a.g.ghost[0], 0.5, a.g.h), a.xc[2 * env], p0, ip0);
    } else {
      const int iy = stored_index(sy, i - (w0 + 2) - 1, a.g.n[1]);
      lev[i] = lever(stored_coord(iy, a.g.ghost[1], 0.5, a.g.h), a.xc[2 * env + 1], p1, ip1);
    }
  }
}

struct MassArgs {
  const double* mu0w[2];   // window mu0 (before pinning), per env W
  const uint32_t* pin[2];  // pinned faces (window bits) or null
  const double* udef[2];   // window u_def or null (no momentum sums)
  const uint8_t* own;      // window own bits or null (all own)
  const double* lev;
  int win0, win1, NW;
  int64_t P;
  double* part;            // [env][d * K + k][P]
};

template <int K>
__global__ void __launch_bounds__(kPartThreads) mass_part_kernel(MassArgs a) {
  griddep_begin();
  const int64_t p = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  const int d = blockIdx.y, env = blockIdx.z;
  if (p >= a.P) return;
  const int64_t W = static_cast<int64_t>(a.win0) * a.win1;
  const double* mu0w = a.mu0w[d] + env * W;
  const double* ud = a.udef[d] ? a.udef[d] + env * W : nullptr;
  const uint32_t* pin = a.pin[d] ? a.pin[d] + static_cast<int64_t>(env) * a.win0 * a.NW : nullptr;
  const uint8_t* own = a.own ? a.own + env * W : nullptr;
  const double* lev = a.lev + static_cast<int64_t>(env) * lev_size(a.win0, a.win1);
  double out[K];
  fold_class<kPartJ, K>(
      [&](int j, double (&t)[K]) {
        const int64_t f = p + j * a.P;
        if (f >= W) {
#pragma unroll
          for (int k = 0; k < K; ++k) t[k] = 0.0;
          return;
        }
        const int kx = static_cast<int>(f / a.win1);
        const int ky = static_cast<int>(f - static_cast<int64_t>(kx) * a.win1);
        double mu0 = mu0w[f];
        if (pin && bit_of(pin, a.NW, kx, ky)) mu0 = 0.0;
        const double w = 1.0 - mu0;
        const double o = own ? static_cast<double>((own[f] >> d) & 1) : 1.0;
        const double md = o * 1.0;
        const double m2 = o * mode_at(lev, a.win0, 2, d, kx, ky);
        t[0] = md * (w * md);
        t[1] = m2 * (w * m2);
        t[2] = md * (w * m2);
        if constexpr (K == 5) {
          const double u = ud[f];
          t[3] = md * (w * u);
          t[4] = m2 * (w * u);
        }
      },
      out);
  double* part = a.part + (static_cast<int64_t>(env) * 2 + d) * K * a.P;
#pragma unroll
  for (int k = 0; k < K; ++k) part[k * a.P + p] = out[k];
}

struct FoldArgs {
  const double* part;  // [env][nsums][P]
  int64_t P;
  int nsums;
  double* sums;        // [env][nsums]
};

// Fold of x[512 j] over j = j0, j0 + S, ..., j0 + (N - 1) S in the fold tree's order: the
// first level pairs j with j + (N / 2) S, so the result is the fold of the even members
// plus the fold of the odd ones. A compile-time recursion: scalar registers only.
template <int N, int S>
__device__ __forceinline__ double fold_rec(const double* x, int j0) {
  if constexpr (N == 1) {
    return x[static_cast<int64_t>(j0) * kFoldThreads];
  } else {
    return fold_rec<N / 2, 2 * S>(x, j0) + fold_rec<N / 2, 2 * S>(x, j0 + S);
  }
}

// Stage 2: block (s, env) folds the P partials of sum s; J = P / 512 (1 when P <= 512).
template <int J>
__global__ void __launch_bounds__(kFoldThreads) fold_kernel(FoldArgs a) {
  griddep_begin();
  __shared__ double sh[kFoldThreads];
  const int s = blockIdx.x, env = blockIdx.y, t = threadIdx.x;
  const double* x = a.part + (static_cast<int64_t>(env) * a.nsums + s) * a.P;
  double v;
  if (a.P >= kFoldThreads) {
    v = fold_rec<J, 1>(x + t, 0);
  } else {
    v = t < a.P ? x[t] : 0.0;
  }
  sh[t] = v;
  __syncthreads();
#pragma unroll
  for (int half = kFoldThreads / 2; half >= 1; half >>= 1) {
    if (t < half) sh[t] = sh[t] + sh[t + half];
    __syncthreads();
  }
  if (t == 0) a.sums[static_cast<int64_t>(env) * a.nsums + s] = sh[0];
}

inline cudaError_t launch_fold(const FoldArgs& a, int envs, cudaStream_t stream) {
  const dim3 grid(a.nsums, envs);
  const int64_t J = a.P >= kFoldThreads ? a.P / kFoldThreads : 1;
  switch (J) {
    case 1: return launch(fold_kernel<1>, grid, kFoldThreads, 0, stream, a);
    case 2: return launch(fold_kernel<2>, grid, kFoldThreads, 0, stream, a);
    case 4: return launch(fold_kernel<4>, grid, kFoldThreads, 0, stream, a);
    case 8: return launch(fold_kernel<8>, grid, kFoldThreads, 0, stream, a);
    case 16: return launch(fold_kernel<16>, grid, kFoldThreads, 0, stream, a);
    case 32: return launch(fold_kernel<32>, grid, kFoldThreads, 0, stream, a);
    case 64: return launch(fold_kernel<64>, grid, kFoldThreads, 0, stream, a);
    case 128: return launch(fold_kernel<128>, grid, kFoldThreads, 0, stream, a);
    default: return cudaErrorInvalidValue;
  }
}

struct MassSolveArgs {
  const double* sums;  // [env][2 * K]
  int nsum;            // per direction: 5 (with u_def) or 3
  double vol;
  int solve;           // c = M^{-1} P
  int envs;
  double* coef;        // per env 15: c (3), M (9), P (3)
};

// The mass matrix (and P and c) from the window sums sm of one environment into out[15].
__device__ __forceinline__ void assemble_mass(const double* sm, int K, double vol, int solve, double* out) {
  auto S = [&](int d, int k) { return sm[d * K + k]; };
  double M[3][3];
  M[0][0] = vol * ((0.0 + S(0, 0)) + 0.0);
  M[1][1] = vol * ((0.0 + 0.0) + S(1, 0));
  M[2][2] = vol * ((0.0 + S(0, 1)) + S(1, 1));
  M[0][2] = M[2][0] = vol * ((0.0 + S(0, 2)) + 0.0);
  M[1][2] = M[2][1] = vol * ((0.0 + 0.0) + S(1, 2));
  M[0][1] = M[1][0] = vol * ((0.0 + 0.0) + 0.0);
  for (int j = 0; j < 3; ++j)
    for (int k = 0; k < 3; ++k) out[3 + 3 * j + k] = M[j][k];
  if (K == 5) {
    double P[3];
    P[0] = vol * ((0.0 + S(0, 3)) + 0.0);
    P[1] = vol * ((0.0 + 0.0) + S(1, 3));
    P[2] = vol * ((0.0 + S(0, 4)) + S(1, 4));
    out[12] = P[0];
    out[13] = P[1];
    out[14] = P[2];
    double c[3] = {0.0, 0.0, 0.0};
    if (solve) solve_small<3>(M, P, c);
    out[0] = c[0];
    out[1] = c[1];
    out[2] = c[2];
  }
}

__global__ void mass_solve_kernel(MassSolveArgs a) {
  griddep_begin();
  const int env = blockIdx.x * blockDim.x + threadIdx.x;
  if (env >= a.envs) return;
  assemble_mass(a.sums + static_cast<int64_t>(env) * 2 * a.nsum, a.nsum, a.vol, a.solve, a.coef + 15 * env);
}

// The stages of the mass matrix (and momentum) sums; with assemble = false the last stage is
// left to the caller's next kernel (assemble_mass).
inline cudaError_t mass_sums(const MassArgs& m, int K, int solve, double vol, int envs, double* sums,
                             double* coef, cudaStream_t stream, bool assemble = true) {
  const dim3 grid(static_cast<unsigned>((m.P + kPartThreads - 1) / kPartThreads), 2, envs);
  cudaError_t err = K == 5 ? launch(mass_part_kernel<5>, grid, kPartThreads, 0, stream, m)
                           : launch(mass_part_kernel<3>, grid, kPartThreads, 0, stream, m);
  if (err != cudaSuccess) return err;
  FoldArgs f{m.part, m.P, 2 * K, sums};
  err = launch_fold(f, envs, stream);
  if (err != cudaSuccess || !assemble) return err;
  MassSolveArgs s{sums, K, vol, solve, envs, coef};
  return launch(mass_solve_kernel, (envs + 63) / 64, 64, 0, stream, s);
}

}  // namespace
}  // namespace body2d
}  // namespace fluidcraft
