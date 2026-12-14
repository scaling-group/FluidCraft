// Optimized kernels of the 2D step: declarations and kernels shared with step.cu.
// The host-side orchestration that needs the step's state is in fused_host.cuh.
//
// Multigrid (one V-cycle = 2 kernels per explicit level plus the tail):
//   * pre:  a block loads its tile and a halo into shared memory, runs the 2S half-sweeps
//           from x = 0 on chip (temporal blocking), forms the residual on the tile and one
//           ring, restricts it to the coarse tile and writes x and the coarse right-hand side;
//   * post: a block forms x + live P e on its tile and halo, runs the 2S half-sweeps and
//           writes the corrected x;
//   * tail: the levels from `tail_level` down as one precomputed matrix (gemv).
// A half-sweep corrupts r rings at the region's edge (r = 1 on the finest level, 2 on the
// Galerkin levels), so the halo is 2 r S + 1 before the restriction and 2 r S after the
// prolongation. Within a colour the Galerkin stencil couples cells of the same colour,
// so a coarse half-sweep computes every new value before it writes any (Jacobi within
// the colour, as the reference).
// On the finest level the kernels also carry the CG: pre forms g = r - alpha ap and does
// x += alpha p; post does r -= alpha ap, writes z and the partial sums of r.z and r.r.

#pragma once

#include <cuda_runtime.h>

#include <string>

#include "baseline.cuh"
#include "types.h"
#include "point.cuh"
#include "reduce.cuh"

namespace fluidcraft::step2d::fused {

template <class I> void allocate_plan(I& im);
template <class I> void prepare(I& im);
template <typename T, class I> void vcycle_cg(I& im, cudaStream_t st, double* x, int cg_update, const double* x_in = nullptr, double* x_warm = nullptr);
template <class I> void cg_iteration(I& im, cudaStream_t st, int which, double* x, unsigned long long handle);

// step_sums[e][4 which + k] = sums[e][k], k < 4.
__global__ void copy_stage_sums(int envs, int which, const double* __restrict__ sums,
                                double* __restrict__ step_sums) {
  FLUIDCRAFT_PDL();
  for (int e = threadIdx.x; e < envs; e += blockDim.x)
    for (int k = 0; k < 4; ++k) step_sums[e * kSumsDev + 4 * which + k] = sums[e * 4 + k];
}

constexpr int NT = 256;     // threads per multigrid tile block
constexpr int NPART = 3;    // partial sums of the finest post kernel: r.z, r.r, r.z_old

// One direction of a tile decomposition: tile size, halo, and whether the tile covers
// the whole (periodic-wrapped) extent, in which case the region wraps onto itself.
struct Axis {
  int n;      // level extent
  int t;      // tile size (n when full)
  int h;      // halo (0 when full)
  int r;      // region size t + 2h
  int full;
};

struct Region {
  Axis ax[2];
  int coarsen[2], periodic[2];
  Lv fine, coarse;
};

constexpr int kPlanLevels = 16;

struct LevelPlan {
  Region pre, post;
  dim3 grid;              // tiles x tiles x environments (pre and post share the tiles)
  size_t smem_pre = 0, smem_post = 0;
  int nslot_pre = 0, nslot_post = 0;   // on-chip coefficient slots (Galerkin levels)
  int cwin[2] = {0, 0};                // coarse window staged by the post kernel
};

// Launch shapes of the fused multigrid and CG kernels, set up once per solver.
struct Plan {
  int ok = 0;             // the grid fits the fused kernels (else the baseline multigrid runs)
  int prepared = 0;       // 1 / diag of the Galerkin levels computed from the uploaded hierarchy
  std::string error;
  int explicit_levels = 0;  // levels 0 .. explicit_levels - 1 run the tile kernels
  LevelPlan lv[kPlanLevels];
  dim3 grid_kz;
  int n_pap = 0, n_post = 0;
  // the cluster kernel (Options::cluster): levels [ck0, explicit_levels) and the tail
  int ck0 = 0, csize = 0, cnlev = 0;
  size_t csmem = 0;
  int cslot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int coff[8][8] = {};        // per level: xa, xb, g, id, res, us, cf, e (elements of T)
  int cslotoff[8] = {};       // per level: slot (elements of int)
  int ctg = 0, cty = 0;
  std::string cerror;
  double* part_pap = nullptr;
  double* part_post = nullptr;
};

// The region cell (a, b) of the block whose tile starts at (t0, t1) sits at the global
// cell (wrap(t0 - h0 + a), wrap(t1 - h1 + b)).
__device__ __forceinline__ int region_global(const Axis& x, int tile_start, int a) {
  return x.full ? a : wrapi(tile_start - x.h + a, x.n);
}

// Neighbour at offset o of region index a: inside the region or -1.
__device__ __forceinline__ int region_step(const Axis& x, int a, int o) {
  const int b = a + o;
  if (x.full) return b < 0 ? b + x.r : (b >= x.r ? b - x.r : b);
  return (b < 0 || b >= x.r) ? -1 : b;
}

// Block-wide sum of `n` partial sums in a fixed order; every thread gets the result.
__device__ __forceinline__ double reduce_partials(const double* __restrict__ p, int n, double* sh) {
  double s = 0.0;
  for (int b = threadIdx.x; b < n; b += blockDim.x) s += p[b];
  const double t = block_sum(s, sh, threadIdx.x, blockDim.x);
  if (threadIdx.x == 0) sh[32] = t;
  __syncthreads();
  const double out = sh[32];
  __syncthreads();
  return out;
}

// 1 / diag on the live cells of a Galerkin level, 0 elsewhere (the update is then x + 0).
template <typename T>
__global__ void inverse_diagonal(int64_t n, const T* __restrict__ diag, const T* __restrict__ live,
                                 T* __restrict__ idiag) {
  FLUIDCRAFT_PDL();
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    idiag[i] = live[i] != T(0) ? T(1) / diag[i] : T(0);
}

// ---------------------------------------------------------------- CG kernels

// ap = K z + beta ap, p = z + beta p (the direction update folded into the operator:
// K(z + beta p) = K z + beta K p), partial sums of p.ap. Each thread handles RK cells
// along index 0, so a block of 32 x 8 threads covers 32 x (8 RK) cells.
constexpr int RK = 4;

__global__ void __launch_bounds__(256) cg_kz(Lv l, Geom g, double inv_hh, double c, const CgState* st,
                                             const double* __restrict__ z, double* __restrict__ p,
                                             double* __restrict__ ap, double* __restrict__ part) {
  FLUIDCRAFT_PDL();
  __shared__ double sh[33];
  const int i1 = blockIdx.x * 32 + threadIdx.x;
  const int i0b = (blockIdx.y * 8 + threadIdx.y) * RK;
  const int env = blockIdx.z;
  const int64_t off = static_cast<int64_t>(env) * cells_of(l);
  const double beta = st[env].beta;
  const double* ze = z + off;
  double s = 0.0;
  if (i1 < l.n1 && i0b < l.n0) {
    const int a1 = wrapi(i1 + 1, l.n1), b1 = wrapi(i1 - 1, l.n1);
    // the column i0b - 1 .. i0b + RK of z, read once
    double zc[RK + 2];
#pragma unroll
    for (int q = 0; q < RK + 2; ++q) zc[q] = __ldg(ze + at(l, wrapi(i0b - 1 + q, l.n0), i1));
#pragma unroll
    for (int q = 0; q < RK; ++q) {
      const int i0 = i0b + q;
      if (i0 >= l.n0) break;
      const int64_t idx = at(l, i0, i1);
      const unsigned char cl = __ldg(g.cls + idx);
      // interior fluid cells: all four weights are exactly 1 (x 1 is exact: the same bits)
      double w0 = 1.0, w0p = 1.0, w1 = 1.0, w1p = 1.0;
      if (!(cl & 2)) {
        w0 = __ldg(g.w[0] + idx);
        w0p = __ldg(g.w[0] + at(l, wrapi(i0 + 1, l.n0), i1));
        w1 = __ldg(g.w[1] + idx);
        w1p = __ldg(g.w[1] + at(l, i0, a1));
      }
      const double kz = kop_face_fast<double>(zc[q + 1], zc[q], zc[q + 2], __ldg(ze + at(l, i0, b1)),
                                              __ldg(ze + at(l, i0, a1)), w0, w0p, w1, w1p, (cl & 1) != 0, inv_hh, c);
      const double apn = beta == 0.0 ? kz : fma(beta, ap[off + idx], kz);
      const double pn = beta == 0.0 ? zc[q + 1] : fma(beta, p[off + idx], zc[q + 1]);
      ap[off + idx] = apn;
      p[off + idx] = pn;
      s = fma(pn, apn, s);
    }
  }
  const int tid = threadIdx.y * 32 + threadIdx.x;
  const double t = block_sum(s, sh, tid, 256);
  if (tid == 0) part[static_cast<int64_t>(env) * gridDim.x * gridDim.y + blockIdx.y * gridDim.x + blockIdx.x] = t;
}

// The loop condition of a kernel that runs one block per environment: every block ORs its
// environments' `active` into acc[0]; the last block to finish (acc[1] counts them) sets the
// graph conditional(s) and `any_out` and clears acc for the next launch. Thread 0 only.
__device__ __forceinline__ void finish_any(int any, int* acc, unsigned long long handle, int* any_out,
                                           unsigned long long handle_clear) {
  if (gridDim.x == 1) {   // one block: no other block to wait for
    if (handle) cudaGraphSetConditional(handle, any ? 1u : 0u);
    if (handle_clear) cudaGraphSetConditional(handle_clear, 0u);
    if (any_out) *any_out = any;
    return;
  }
  if (any) atomicOr(acc, 1);
  __threadfence();
  if (atomicAdd(acc + 1, 1) == static_cast<int>(gridDim.x) - 1) {
    __threadfence();
    const int all = atomicOr(acc, 0);
    if (handle) cudaGraphSetConditional(handle, all ? 1u : 0u);
    if (handle_clear) cudaGraphSetConditional(handle_clear, 0u);
    if (any_out) *any_out = all;
    acc[0] = 0;
    acc[1] = 0;
    __threadfence();
  }
}

// After the preconditioner: reduce the finest post kernel's partials (r.z, r.r, r.z_old),
// update the CG scalars and the loop condition. `first`: the application before the
// loop (rz only; beta = 0 so that p = z). One block per environment (grid `envs`, or fewer
// blocks striding over them); `acc`: two zeroed ints shared by the launches of one stream.
__global__ void cg_cond(int envs, int nb, int flexible, int maxiter, int first,
                        const double* __restrict__ part, CgState* st, unsigned long long handle,
                        int* any_out, unsigned long long handle_clear, int* acc) {
  ::fluidcraft::step2d::pdl_wait();
  __shared__ double sh[33];
  int any = 0;
  for (int e = blockIdx.x; e < envs; e += gridDim.x) {
    double v[NPART];
    for (int k = 0; k < NPART; ++k) {
      double s = 0.0;
      const double* pp = part + (static_cast<int64_t>(e) * NPART + k) * nb;
      for (int b = threadIdx.x; b < nb; b += blockDim.x) s += pp[b];
      const double t = block_sum(s, sh, threadIdx.x, blockDim.x);
      if (threadIdx.x == 0) sh[32] = t;
      __syncthreads();
      v[k] = sh[32];
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      CgState s = st[e];
      if (first) {
        s.rz = v[0];
        s.beta = 0.0;
      } else if (s.active) {
        s.beta = flexible ? (v[0] - v[2]) / s.rz : v[0] / s.rz;
        s.rz = v[0];
        s.rr = v[1];
        s.k += 1;
        s.active = (s.k < maxiter) && (sqrt(s.rr) > s.target);
      } else {
        s.beta = 0.0;
      }
      st[e] = s;
      any |= s.active;
    }
  }
  if (threadIdx.x == 0) finish_any(any, acc, handle, any_out, handle_clear);
  __syncthreads();
  ::fluidcraft::step2d::pdl_trigger();
}

// ---------------------------------------------------------------- fused stage kernels

constexpr int FS = 8;   // momentum-exchange sum slots per environment (kSums layout)

__device__ __forceinline__ void write_slots(const double (&s)[2], int slot, double* fpart, double* sh) {
  const int tid = threadIdx.y * blockDim.x + threadIdx.x, nt = blockDim.x * blockDim.y;
  const int nb = gridDim.x * gridDim.y, blk = blockIdx.y * gridDim.x + blockIdx.x;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const double t = block_sum(s[k], sh, tid, nt);
    if (tid == 0) fpart[(static_cast<int64_t>(blockIdx.z) * FS + slot + k) * nb + blk] = t;
  }
}

// The mixing of a band face: f on the four neighbours is recomputed. Out of line (rare), with
// small by-value arguments only (a struct passed by reference would be copied to the stack of
// every thread). The band and its neighbours are interior unknown faces (Flow2D checks it),
// so their right-hand side is the plain stencil.
__device__ __noinline__ double mix_band(RawField U, RawField V, MomentumCoeffs mk, double dt, double two_h, Lv l,
                                        int c, int i0, int i1, double f, const double* __restrict__ body,
                                        double mu0, double m10, double m11) {
  auto fn = [&](int j0, int j1) {
    return U(c, j0, j1) + dt * rhs_plain(V, c, j0, j1, l.n0, l.n1, mk);
  };
  const int p0 = wrapi(i0 + 1, l.n0), q0 = wrapi(i0 - 1, l.n0);
  const int p1 = wrapi(i1 + 1, l.n1), q1 = wrapi(i1 - 1, l.n1);
  const double gp[2] = {fn(p0, i1) - body[at(l, p0, i1)], fn(i0, p1) - body[at(l, i0, p1)]};
  const double gm[2] = {fn(q0, i1) - body[at(l, q0, i1)], fn(i0, q1) - body[at(l, i0, q1)]};
  const double mu1n[2] = {m10, m11};
  return bdim_mix_point<double, 2>(f, body[at(l, i0, i1)], mu0, mu1n, gp, gm, two_h);
}

// Predictor, mixing and the mixing part of the momentum exchange, one thread per cell.
//   stage 1: f = u + dt R(u),  m = mix(f),                        slots 0, 1 += fw (m - f)
//   stage 2: f = u + dt R(v),  m = (v + mix(f)) / 2,  w = ((u + v) + dt R(v)) / 2,
//                                                                 slots 4, 5 += fw (m - w)
// (boundary.make_bounded_immersed_step with corrector "once"). On band faces the mixing
// reads f on the four neighbours, which are recomputed there.
template <int STAGE, bool ENV>
__global__ void __launch_bounds__(256) stage_mix(Lv l, BcOf<ENV> bc, Geom g, int bounded, MomentumCoeffs mk,
                                                 const double* __restrict__ nu_env,
                                                 double dt, double two_h, const double* __restrict__ u0,
                                                 const double* __restrict__ u1, const double* __restrict__ v0,
                                                 const double* __restrict__ v1, double* __restrict__ m0,
                                                 double* __restrict__ m1, double* __restrict__ fpart) {
  FLUIDCRAFT_PDL();
  __shared__ double sh[33];
  const int i1 = blockIdx.x * 32 + threadIdx.x, i0 = blockIdx.y * 8 + threadIdx.y;
  const int64_t off = static_cast<int64_t>(blockIdx.z) * cells_of(l);
  const RawField U{{u0 + off, u1 + off}, l.n1};
  const RawField V = STAGE == 1 ? U : RawField{{v0 + off, v1 + off}, l.n1};
  // ENV: a batch with per-environment data (the viscosity of environment blockIdx.z, its boundary data)
  const MomentumCoeffs k = ENV ? coeffs_of_env(mk, nu_env, blockIdx.z) : mk;
  double s[2] = {0.0, 0.0};
  if (i0 < l.n0 && i1 < l.n1) {
    const int64_t idx = at(l, i0, i1);
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const double r = rhs_filled<ENV>(bc, bounded, V, c, i0, i1, l.n0, l.n1, k);
      const double uc = U(c, i0, i1);
      const double f = uc + dt * r;
      double mixed = f;
      if (g.band[c][idx])
        mixed = mix_band(U, V, k, dt, two_h, l, c, i0, i1, f, g.body[c] + (g.body_env ? off : 0), g.mu0[c][idx],
                         g.mu1n[c][0][idx], g.mu1n[c][1][idx]);
      double out, ref;
      if (STAGE == 1) {
        out = mixed;
        ref = f;
      } else {
        const double vc = V(c, i0, i1);
        out = 0.5 * (vc + mixed);
        ref = 0.5 * ((uc + vc) + dt * r);
      }
      (c ? m1 : m0)[off + idx] = out;
      if (fpart) s[c] = g.fw[c][idx] * (out - ref);
    }
  }
  if (fpart) write_slots(s, STAGE == 1 ? 0 : 4, fpart, sh);
}

// boundary.make_outflow's correct() with the constant fluxes precomputed: one block per
// environment folds the outflow strips; the other sides' terms (sign h) S come from `cst`
// (index 2 d + s), in the reference's order.
__global__ void outflow_strip(Lv l, BcDev bc, int env_bc, double h, const double* __restrict__ cst_all, int pad,
                              double* m0, double* m1) {
  FLUIDCRAFT_PDL();
  extern __shared__ double sh[];
  const int64_t off = static_cast<int64_t>(blockIdx.x) * cells_of(l);
  const double* cst = cst_all + (env_bc ? 4 * static_cast<int64_t>(blockIdx.x) : 0);   // Config::env_bc
  double* m[2] = {m0 + off, m1 + off};
  double excess = 0.0, count = 0.0;
  for (int d = 0; d < 2; ++d) {
    if (bc.periodic[d]) continue;
    for (int s = 0; s < 2; ++s) {
      double term;
      if (bc.kind[d][s] == kOutflowKind) {
        const double sum = baseline::strip_fold(bc, d, s, m[d], l, sh, pad);
        term = ((s ? 1.0 : -1.0) * h) * sum;
        const int e = 1 - d;
        count = count + (bc.periodic[e] ? (e == 0 ? l.n0 : l.n1) : bc.n[e]);
      } else {
        term = cst[2 * d + s];
      }
      excess = excess + term;
    }
  }
  if (count == 0.0) return;
  const double total_area = h * count;
  for (int d = 0; d < 2; ++d) {
    if (bc.periodic[d]) continue;
    for (int s = 0; s < 2; ++s) {
      if (bc.kind[d][s] != kOutflowKind) continue;
      const double shift = ((s ? 1.0 : -1.0) * excess) / total_area;
      const int e = 1 - d;
      const int ne = e == 0 ? l.n0 : l.n1;
      const int k = s ? bc.g[d] + bc.n[d] : bc.g[d];
      for (int j = threadIdx.x; j < ne; j += blockDim.x) {
        if (!(bc.periodic[e] || (j >= bc.g[e] && j < bc.g[e] + bc.n[e]))) continue;
        const int64_t i = d == 0 ? at(l, k, j) : at(l, j, k);
        m[d][i] = m[d][i] - shift;
      }
    }
  }
}

// r = -(D m - sigma, zero on dead cells of the bounded step) - K x, with partial sums of
// b.b and r.r: the divergence of the projection's right-hand side folded into the CG start.
__global__ void __launch_bounds__(256) cg_init_div(Lv l, Geom g, int bounded, double h, double inv_hh,
                                                   double c, const double* __restrict__ m0,
                                                   const double* __restrict__ m1, const double* __restrict__ x,
                                                   double* __restrict__ r, double* __restrict__ part) {
  FLUIDCRAFT_PDL();
  __shared__ double sh[33];
  const int i1 = blockIdx.x * 32 + threadIdx.x, i0 = blockIdx.y * 8 + threadIdx.y;
  const int64_t off = static_cast<int64_t>(blockIdx.z) * cells_of(l);
  double bb = 0.0, rr = 0.0;
  if (i0 < l.n0 && i1 < l.n1) {
    const int64_t idx = at(l, i0, i1);
    const int a0 = wrapi(i0 + 1, l.n0), b0 = wrapi(i0 - 1, l.n0);
    const int a1 = wrapi(i1 + 1, l.n1), b1 = wrapi(i1 - 1, l.n1);
    double rhs = 0.0;
    if (!bounded || g.live[idx] != 0.0) {
      const double* ma = m0 + off;
      const double* mb = m1 + off;
      rhs = ((ma[at(l, a0, i1)] - ma[idx]) + (mb[at(l, i0, a1)] - mb[idx])) / h;
      if (g.sigma) rhs = rhs - g.sigma[idx];
    }
    const double b = -rhs;
    const double* xe = x + off;
    const double kx = kop_face_fast<double>(xe[idx], xe[at(l, b0, i1)], xe[at(l, a0, i1)], xe[at(l, i0, b1)],
                                            xe[at(l, i0, a1)], g.w[0][idx], g.w[0][at(l, a0, i1)], g.w[1][idx],
                                            g.w[1][at(l, i0, a1)], g.dead[idx] != 0, inv_hh, c);
    const double v = b - kx;
    r[off + idx] = v;
    bb = b * b;
    rr = v * v;
  }
  const int tid = threadIdx.y * 32 + threadIdx.x;
  const int nb = gridDim.x * gridDim.y, blk = blockIdx.y * gridDim.x + blockIdx.x;
  const double t0 = block_sum(bb, sh, tid, 256);
  const double t1 = block_sum(rr, sh, tid, 256);
  if (tid == 0) {
    part[(static_cast<int64_t>(blockIdx.z) * 2 + 0) * nb + blk] = t0;
    part[(static_cast<int64_t>(blockIdx.z) * 2 + 1) * nb + blk] = t1;
  }
}

// cg_start with the final reduction of cg_init_div's partial sums folded in.
// One block per environment, as cg_cond.
__global__ void cg_start_reduce(int envs, int nb, double tol, int maxiter, const double* __restrict__ part,
                                CgState* st, unsigned long long handle, int* any_out, int* acc) {
  ::fluidcraft::step2d::pdl_wait();
  __shared__ double sh[33];
  int any = 0;
  for (int e = blockIdx.x; e < envs; e += gridDim.x) {
    double v[2];
    for (int k = 0; k < 2; ++k) {
      double s = 0.0;
      const double* p = part + (static_cast<int64_t>(e) * 2 + k) * nb;
      for (int b = threadIdx.x; b < nb; b += blockDim.x) s += p[b];
      const double t = block_sum(s, sh, threadIdx.x, blockDim.x);
      if (threadIdx.x == 0) sh[32] = t;
      __syncthreads();
      v[k] = sh[32];
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      CgState s{};
      s.bb = v[0];
      s.rr = v[1];
      const double bnorm = sqrt(s.bb);
      s.target = tol * (bnorm > 0.0 ? bnorm : 1.0);
      s.k = 0;
      s.active = (0 < maxiter) && (sqrt(s.rr) > s.target);
      st[e] = s;
      any |= s.active;
    }
  }
  if (threadIdx.x == 0) finish_any(any, acc, handle, any_out, 0ULL);
  __syncthreads();
  ::fluidcraft::step2d::pdl_trigger();
}

// The projected field m - w G phi, evaluated anywhere.
struct Projected {
  const double* m[2];
  const double* const* w;
  const double* phi;
  Lv l;
  double h;
  __device__ __forceinline__ double operator()(int comp, int i0, int i1) const {
    const int64_t i = at(l, i0, i1);
    const int64_t j = comp == 0 ? at(l, wrapi(i0 - 1, l.n0), i1) : at(l, i0, wrapi(i1 - 1, l.n1));
    return m[comp][i] - w[comp][i] * ((phi[i] - phi[j]) / h);
  }
};

// Stage 1 after the solve: v = fill(m - w G phi1) (filled, so that stage 2 reads it raw: the
// ghost values of v reach nothing but the momentum stencils, which read fill(v) in the
// reference), phi2 = phi1 / 2 (the warm start of stage 2), slots 2, 3 += (oc phi1) D(w e_j).
// Stage 2 after the solve: u = fill(m - w G phi2), phi = 2 phi2, slots 6, 7.
template <int STAGE, bool ENV>
__global__ void __launch_bounds__(256) stage_project(Lv l, BcOf<ENV> bc, Geom g, int bounded, double h,
                                                     const double* __restrict__ m0, const double* __restrict__ m1,
                                                     const double* __restrict__ phi_in, double* __restrict__ out0,
                                                     double* __restrict__ out1, double* __restrict__ phi_out,
                                                     double* __restrict__ fpart) {
  FLUIDCRAFT_PDL();
  __shared__ double sh[33];
  const int i1 = blockIdx.x * 32 + threadIdx.x, i0 = blockIdx.y * 8 + threadIdx.y;
  const int64_t off = static_cast<int64_t>(blockIdx.z) * cells_of(l);
  const Projected P{{m0 + off, m1 + off}, g.w, phi_in + off, l, h};
  double s[2] = {0.0, 0.0};
  if (i0 < l.n0 && i1 < l.n1) {
    const int64_t idx = at(l, i0, i1);
    double val[2];
#pragma unroll
    for (int c = 0; c < 2; ++c)
      val[c] = (bounded && fill_touches(bc, c, i0, i1)) ? fill_value<ENV>(bc, c, i0, i1, P) : P(c, i0, i1);
    out0[off + idx] = val[0];
    out1[off + idx] = val[1];
    const double ph = phi_in[off + idx];
    phi_out[off + idx] = (STAGE == 1 ? 0.5 : 2.0) * ph;
    if (fpart) {
      const double op = g.oc[idx] * ph;
      s[0] = op * g.pd[0][idx];
      s[1] = op * g.pd[1][idx];
    }
  }
  if (fpart) write_slots(s, STAGE == 1 ? 2 : 6, fpart, sh);
}

// The end of a step: the momentum-exchange sums reduced from the stage kernels' partials,
// the CG iterations, all into the history at *counter.
__global__ void record_reduce(int envs, int nb, int forces, const double* __restrict__ fpart, const CgState* cg1,
                              const CgState* cg2, double* __restrict__ hist, int* __restrict__ hiter,
                              int* counter, int cap) {
  FLUIDCRAFT_PDL();
  // one warp per (environment, slot): lanes strided over the blocks, then the shuffle tree
  const int n = *counter;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  for (int w = warp; w < envs * FS; w += warps) {
    const int e = w / FS, k = w - e * FS;
    double v = 0.0;
    if (forces) {
      const double* p = fpart + (static_cast<int64_t>(e) * FS + k) * nb;
      for (int b = lane; b < nb; b += 32) v += p[b];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    }
    if (lane == 0 && n < cap) hist[(static_cast<int64_t>(n) * envs + e) * FS + k] = v;
  }
  for (int e = threadIdx.x; e < envs; e += blockDim.x) {
    if (n < cap) {
      hiter[(static_cast<int64_t>(n) * envs + e) * 2 + 0] = cg1[e].k;
      hiter[(static_cast<int64_t>(n) * envs + e) * 2 + 1] = cg2[e].k;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && n < cap) *counter = n + 1;
}

}  // namespace fluidcraft::step2d::fused
