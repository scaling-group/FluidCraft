// Baseline kernels of the 2D step: one thread per cell, one kernel per operation of
// the reference, in its operation order where that matters. They are the correctness
// anchor of the optimized kernels (fused.cuh) and the "no tricks" row of the
// measurements. Included once, by step.cu.

#pragma once

#include "point.cuh"
#include "reduce.cuh"

namespace fluidcraft::step2d::baseline {

constexpr int BX = 32, BY = 8;

inline dim3 grid_of(const Lv& l, int envs) {
  return dim3((l.n1 + BX - 1) / BX, (l.n0 + BY - 1) / BY, envs);
}

// ---------------------------------------------------------------- stage kernels

// body[e, i] = amp[e] mode[i]: the body velocity of every environment (Config::env_body), one face component.
__global__ void scale_mode(int64_t cells, const double* __restrict__ amp, const double* __restrict__ mode,
                           double* __restrict__ body) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < cells) body[static_cast<int64_t>(blockIdx.y) * cells + i] = amp[blockIdx.y] * mode[i];
}

// f = u + dt R(v); with w != nullptr also w = 0.5 ((u + v) + dt R(v)) (the unmixed Heun
// average of the second stage, stepper.corrector_input). ENV: a batch with per-environment data (Config::env_nu,
// env_bc): the viscosity of environment blockIdx.z from nu_env (when given) and its boundary data; without it the
// kernel is the one without batched data.
template <bool ENV>
__global__ void predict(Lv l, BcOf<ENV> bc, int bounded, MomentumCoeffs mk, const double* __restrict__ nu_env, double dt,
                        const double* __restrict__ u0, const double* __restrict__ u1,
                        const double* __restrict__ v0, const double* __restrict__ v1,
                        double* __restrict__ f0, double* __restrict__ f1, double* __restrict__ w0,
                        double* __restrict__ w1) {
  FLUIDCRAFT_PDL();
  const int i1 = blockIdx.x * BX + threadIdx.x, i0 = blockIdx.y * BY + threadIdx.y;
  if (i0 >= l.n0 || i1 >= l.n1) return;
  const int64_t off = static_cast<int64_t>(blockIdx.z) * cells_of(l), idx = at(l, i0, i1);
  const RawField v{{v0 + off, v1 + off}, l.n1};
  const double* u[2] = {u0 + off, u1 + off};
  double* f[2] = {f0 + off, f1 + off};
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    double r;
    if constexpr (ENV) {
      const MomentumCoeffs k = coeffs_of_env(mk, nu_env, blockIdx.z);
      r = rhs_at<true>(bc, bounded, v, c, i0, i1, l.n0, l.n1, k);
    } else {
      r = rhs_at(bc, bounded, v, c, i0, i1, l.n0, l.n1, mk);
    }
    const double uc = u[c][idx];
    f[c][idx] = uc + dt * r;
    if (w0) {
      double* w = c ? w1 + off : w0 + off;
      w[idx] = 0.5 * ((uc + v.c[c][idx]) + dt * r);
    }
  }
}

// m = mix(f) (bdim.mix; the identity off the band), and with a != nullptr m = 0.5 (a + m).
__global__ void mix(Lv l, Geom g, double two_h, const double* __restrict__ f0,
                    const double* __restrict__ f1, const double* __restrict__ a0,
                    const double* __restrict__ a1, double* __restrict__ m0, double* __restrict__ m1) {
  FLUIDCRAFT_PDL();
  const int i1 = blockIdx.x * BX + threadIdx.x, i0 = blockIdx.y * BY + threadIdx.y;
  if (i0 >= l.n0 || i1 >= l.n1) return;
  const int64_t off = static_cast<int64_t>(blockIdx.z) * cells_of(l), idx = at(l, i0, i1);
  const double* f[2] = {f0 + off, f1 + off};
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const double fc = f[c][idx];
    double out = fc;
    if (g.band[c][idx]) {
      const double* b = g.body[c] + (g.body_env ? off : 0);
      const int64_t p0 = at(l, wrapi(i0 + 1, l.n0), i1), m0i = at(l, wrapi(i0 - 1, l.n0), i1);
      const int64_t p1 = at(l, i0, wrapi(i1 + 1, l.n1)), m1i = at(l, i0, wrapi(i1 - 1, l.n1));
      const double gp[2] = {f[c][p0] - b[p0], f[c][p1] - b[p1]};
      const double gm[2] = {f[c][m0i] - b[m0i], f[c][m1i] - b[m1i]};
      const double mu1n[2] = {g.mu1n[c][0][idx], g.mu1n[c][1][idx]};
      out = bdim_mix_point<double, 2>(fc, b[idx], g.mu0[c][idx], mu1n, gp, gm, two_h);
    }
    if (a0) out = 0.5 * ((c ? a1 : a0)[off + idx] + out);
    (c ? m1 : m0)[off + idx] = out;
  }
}

// Fixed pairwise fold of one boundary strip (ops.fixed_sum of the masked field) by one block.
__device__ double strip_fold(const BcDev& bc, int d, int s, const double* m, const Lv& l,
                             double* sh, int pad) {
  const int e = 1 - d;
  const int ne = e == 0 ? l.n0 : l.n1;
  const int k = s ? bc.g[d] + bc.n[d] : bc.g[d];
  for (int j = threadIdx.x; j < pad; j += blockDim.x) {
    double v = 0.0;
    if (j < ne && (bc.periodic[e] || (j >= bc.g[e] && j < bc.g[e] + bc.n[e])))
      v = d == 0 ? m[at(l, k, j)] : m[at(l, j, k)];
    sh[j] = v;
  }
  __syncthreads();
  for (int half = pad >> 1; half > 0; half >>= 1) {
    for (int j = threadIdx.x; j < half; j += blockDim.x) sh[j] = sh[j] + sh[j + half];
    __syncthreads();
  }
  const double out = sh[0];
  __syncthreads();
  return out;
}

// boundary.make_outflow's correct(): shift the outflow faces so that the net flux vanishes.
// One block per environment; dynamic shared memory of `pad` doubles.
__global__ void outflow_correct(Lv l, BcDev bc, double h, int pad, double* m0, double* m1) {
  FLUIDCRAFT_PDL();
  extern __shared__ double sh[];
  const int64_t off = static_cast<int64_t>(blockIdx.x) * cells_of(l);
  double* m[2] = {m0 + off, m1 + off};
  double excess = 0.0;
  double count = 0.0;
  for (int d = 0; d < 2; ++d) {
    if (bc.periodic[d]) continue;
    for (int s = 0; s < 2; ++s) {
      const double sum = strip_fold(bc, d, s, m[d], l, sh, pad);
      const double sign = s ? 1.0 : -1.0;
      excess = excess + (sign * h) * sum;
      if (bc.kind[d][s] == kOutflowKind) {
        const int e = 1 - d;
        count = count + (bc.periodic[e] ? (e == 0 ? l.n0 : l.n1) : bc.n[e]);
      }
    }
  }
  if (count == 0.0) return;
  const double total_area = h * count;
  for (int d = 0; d < 2; ++d) {
    if (bc.periodic[d]) continue;
    for (int s = 0; s < 2; ++s) {
      if (bc.kind[d][s] != kOutflowKind) continue;
      const double sign = s ? 1.0 : -1.0;
      const double shift = (sign * excess) / total_area;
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

// rhs = D m - sigma, zero on dead cells of the bounded step.
__global__ void divergence(Lv l, Geom g, int bounded, double h, const double* __restrict__ m0,
                           const double* __restrict__ m1, double* __restrict__ rhs) {
  FLUIDCRAFT_PDL();
  const int i1 = blockIdx.x * BX + threadIdx.x, i0 = blockIdx.y * BY + threadIdx.y;
  if (i0 >= l.n0 || i1 >= l.n1) return;
  const int64_t off = static_cast<int64_t>(blockIdx.z) * cells_of(l), idx = at(l, i0, i1);
  double out = 0.0;
  if (!bounded || g.live[idx] != 0.0) {
    const double* a = m0 + off;
    const double* b = m1 + off;
    out = ((a[at(l, wrapi(i0 + 1, l.n0), i1)] - a[idx]) + (b[at(l, i0, wrapi(i1 + 1, l.n1))] - b[idx])) / h;
    if (g.sigma) out = out - g.sigma[idx];
  }
  rhs[off + idx] = out;
}

// u = m - w G phi (the weighted projection).
__global__ void project(Lv l, Geom g, double h, const double* __restrict__ m0,
                        const double* __restrict__ m1, const double* __restrict__ phi,
                        double* __restrict__ u0, double* __restrict__ u1) {
  FLUIDCRAFT_PDL();
  const int i1 = blockIdx.x * BX + threadIdx.x, i0 = blockIdx.y * BY + threadIdx.y;
  if (i0 >= l.n0 || i1 >= l.n1) return;
  const int64_t off = static_cast<int64_t>(blockIdx.z) * cells_of(l), idx = at(l, i0, i1);
  const double* p = phi + off;
  const double pc = p[idx];
  const double g0 = (pc - p[at(l, wrapi(i0 - 1, l.n0), i1)]) / h;
  const double g1 = (pc - p[at(l, i0, wrapi(i1 - 1, l.n1))]) / h;
  u0[off + idx] = m0[off + idx] - g.w[0][idx] * g0;
  u1[off + idx] = m1[off + idx] - g.w[1][idx] * g1;
}

// fill(u) in place: only the locations fill may change are written; they read only
// locations it leaves alone (see fill_group).
template <bool ENV>
__global__ void fill(Lv l, BcOf<ENV> bc, double* u0, double* u1) {
  FLUIDCRAFT_PDL();
  const int i1 = blockIdx.x * BX + threadIdx.x, i0 = blockIdx.y * BY + threadIdx.y;
  if (i0 >= l.n0 || i1 >= l.n1) return;
  const int64_t off = static_cast<int64_t>(blockIdx.z) * cells_of(l), idx = at(l, i0, i1);
  const RawField raw{{u0 + off, u1 + off}, l.n1};
  double val[2];
  bool touch[2];
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    touch[c] = fill_touches(bc, c, i0, i1);
    if (touch[c]) val[c] = fill_value<ENV>(bc, c, i0, i1, raw);
  }
  if (touch[0]) u0[off + idx] = val[0];
  if (touch[1]) u1[off + idx] = val[1];
}

// Momentum-exchange sums of one stage: sum fw_j (m_j - f_j) and sum (oc phi) pd_j.
__global__ void force_sums(Lv l, Geom g, const double* __restrict__ m0, const double* __restrict__ m1,
                           const double* __restrict__ f0, const double* __restrict__ f1,
                           const double* __restrict__ phi, double* __restrict__ part) {
  FLUIDCRAFT_PDL();
  __shared__ double sh[32];
  const int i1 = blockIdx.x * BX + threadIdx.x, i0 = blockIdx.y * BY + threadIdx.y;
  const int64_t off = static_cast<int64_t>(blockIdx.z) * cells_of(l);
  double s[4] = {0.0, 0.0, 0.0, 0.0};
  if (i0 < l.n0 && i1 < l.n1) {
    const int64_t idx = at(l, i0, i1);
    s[0] = g.fw[0][idx] * (m0[off + idx] - f0[off + idx]);
    s[1] = g.fw[1][idx] * (m1[off + idx] - f1[off + idx]);
    const double op = g.oc[idx] * phi[off + idx];
    s[2] = op * g.pd[0][idx];
    s[3] = op * g.pd[1][idx];
  }
  const int nb = gridDim.x * gridDim.y;
  const int b = blockIdx.y * gridDim.x + blockIdx.x;
  const int tid = threadIdx.y * BX + threadIdx.x;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const double t = block_sum(s[k], sh, tid, BX * BY);
    if (tid == 0) part[(static_cast<int64_t>(blockIdx.z) * 4 + k) * nb + b] = t;
  }
}

// ---------------------------------------------------------------- CG kernels (float64)

__device__ __forceinline__ double kop_at(const Lv& l, const Geom& g, double h, double c,
                                         const double* x, int i0, int i1, int64_t idx) {
  const int a0 = wrapi(i0 + 1, l.n0), b0 = wrapi(i0 - 1, l.n0);
  const int a1 = wrapi(i1 + 1, l.n1), b1 = wrapi(i1 - 1, l.n1);
  return kop_face<double>(x[idx], x[at(l, b0, i1)], x[at(l, a0, i1)], x[at(l, i0, b1)],
                          x[at(l, i0, a1)], g.w[0][idx], g.w[0][at(l, a0, i1)], g.w[1][idx],
                          g.w[1][at(l, i0, a1)], g.dead[idx] != 0, h, c);
}

// r = (-rhs) - K x; partial sums of b.b and r.r.
__global__ void cg_init(Lv l, Geom g, double h, double c, const double* __restrict__ rhs,
                        const double* __restrict__ x, double* __restrict__ r, double* __restrict__ part) {
  FLUIDCRAFT_PDL();
  __shared__ double sh[32];
  const int i1 = blockIdx.x * BX + threadIdx.x, i0 = blockIdx.y * BY + threadIdx.y;
  const int64_t off = static_cast<int64_t>(blockIdx.z) * cells_of(l);
  double bb = 0.0, rr = 0.0;
  if (i0 < l.n0 && i1 < l.n1) {
    const int64_t idx = at(l, i0, i1);
    const double b = -rhs[off + idx];
    const double v = b - kop_at(l, g, h, c, x + off, i0, i1, idx);
    r[off + idx] = v;
    bb = b * b;
    rr = v * v;
  }
  const int nb = gridDim.x * gridDim.y, b = blockIdx.y * gridDim.x + blockIdx.x;
  const int tid = threadIdx.y * BX + threadIdx.x;
  const double t0 = block_sum(bb, sh, tid, BX * BY);
  const double t1 = block_sum(rr, sh, tid, BX * BY);
  if (tid == 0) {
    part[(static_cast<int64_t>(blockIdx.z) * 2 + 0) * nb + b] = t0;
    part[(static_cast<int64_t>(blockIdx.z) * 2 + 1) * nb + b] = t1;
  }
}

// ap = K p; partial sums of p.ap.
__global__ void cg_kp(Lv l, Geom g, double h, double c, const double* __restrict__ p,
                      double* __restrict__ ap, double* __restrict__ part) {
  FLUIDCRAFT_PDL();
  __shared__ double sh[32];
  const int i1 = blockIdx.x * BX + threadIdx.x, i0 = blockIdx.y * BY + threadIdx.y;
  const int64_t off = static_cast<int64_t>(blockIdx.z) * cells_of(l);
  double s = 0.0;
  if (i0 < l.n0 && i1 < l.n1) {
    const int64_t idx = at(l, i0, i1);
    const double v = kop_at(l, g, h, c, p + off, i0, i1, idx);
    ap[off + idx] = v;
    s = p[off + idx] * v;
  }
  const int nb = gridDim.x * gridDim.y, b = blockIdx.y * gridDim.x + blockIdx.x;
  const int tid = threadIdx.y * BX + threadIdx.x;
  const double t = block_sum(s, sh, tid, BX * BY);
  if (tid == 0) part[static_cast<int64_t>(blockIdx.z) * nb + b] = t;
}

// x += alpha p, r -= alpha ap.
__global__ void cg_update(Lv l, const CgState* st, const double* __restrict__ p,
                          const double* __restrict__ ap, double* __restrict__ x, double* __restrict__ r) {
  FLUIDCRAFT_PDL();
  const int i1 = blockIdx.x * BX + threadIdx.x, i0 = blockIdx.y * BY + threadIdx.y;
  if (i0 >= l.n0 || i1 >= l.n1) return;
  const int64_t off = static_cast<int64_t>(blockIdx.z) * cells_of(l), idx = off + at(l, i0, i1);
  const double alpha = st[blockIdx.z].alpha;
  x[idx] = x[idx] + alpha * p[idx];
  r[idx] = r[idx] - alpha * ap[idx];
}

// p = zn + beta p, and z = zn when z != nullptr (the old preconditioned residual of the
// flexible coefficient).
__global__ void cg_direction(Lv l, const CgState* st, const double* __restrict__ zn,
                             double* __restrict__ p, double* __restrict__ z, int first) {
  FLUIDCRAFT_PDL();
  const int i1 = blockIdx.x * BX + threadIdx.x, i0 = blockIdx.y * BY + threadIdx.y;
  if (i0 >= l.n0 || i1 >= l.n1) return;
  const int64_t idx = static_cast<int64_t>(blockIdx.z) * cells_of(l) + at(l, i0, i1);
  const double v = zn[idx];
  p[idx] = first ? v : v + st[blockIdx.z].beta * p[idx];
  if (z) z[idx] = v;
}

// b = s a.
__global__ void scale(int64_t n, double s, const double* __restrict__ a, double* __restrict__ b) {
  FLUIDCRAFT_PDL();
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    b[i] = s * a[i];
}

// One row of y = M g by one warp: 16-byte loads when the row is aligned, lanes strided over
// the columns, then the shuffle tree (a fixed order for a given size); the result is valid
// in lane 0. kLdg: g through the read-only path (it must not change during the kernel).
template <typename T, bool kLdg>
__device__ __forceinline__ T gemv_row(int size, const T* mr, const T* ge, int lane) {
  constexpr int V = 16 / sizeof(T);
  T s0 = T(0), s1 = T(0);
  int j0 = 0;
  if (size % V == 0) {
    const int nv = size / V;
    for (int v = lane; v < nv; v += 32) {
      T mv[V], gv[V];
      if (sizeof(T) == 4) {
        const float4 a = __ldg(reinterpret_cast<const float4*>(mr) + v);
        const float4 b = kLdg ? __ldg(reinterpret_cast<const float4*>(ge) + v) : reinterpret_cast<const float4*>(ge)[v];
        mv[0] = a.x; mv[1 % V] = a.y; mv[2 % V] = a.z; mv[3 % V] = a.w;
        gv[0] = b.x; gv[1 % V] = b.y; gv[2 % V] = b.z; gv[3 % V] = b.w;
      } else {
        const double2 a = __ldg(reinterpret_cast<const double2*>(mr) + v);
        const double2 b = kLdg ? __ldg(reinterpret_cast<const double2*>(ge) + v) : reinterpret_cast<const double2*>(ge)[v];
        mv[0] = a.x; mv[1 % V] = a.y;
        gv[0] = b.x; gv[1 % V] = b.y;
      }
#pragma unroll
      for (int q = 0; q < V; q += 2) {
        s0 = fma(mv[q], gv[q], s0);
        s1 = fma(mv[q + 1], gv[q + 1], s1);
      }
    }
    j0 = size;
  }
  for (int j = j0 + lane; j < size; j += 32) s0 = fma(mr[j], ge[j], s0);
  T s = s0 + s1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s = s + __shfl_down_sync(0xffffffffu, s, o);
  return s;
}

// y = M g for every environment: one warp per row (gemv_row).
template <typename T>
__global__ void gemv(int size, const T* __restrict__ m, const T* __restrict__ g, T* __restrict__ y) {
  FLUIDCRAFT_PDL();
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row >= size) return;
  const T* ge = g + static_cast<int64_t>(blockIdx.y) * size;
  const T* mr = m + static_cast<int64_t>(row) * size;
  const T s = gemv_row<T, true>(size, mr, ge, lane);
  if (lane == 0) y[static_cast<int64_t>(blockIdx.y) * size + row] = s;
}

// Copy the per-step sums and the iteration counts into the history at *counter.
__global__ void record(int envs, int forces, const double* __restrict__ sums, const CgState* cg1,
                       const CgState* cg2, double* __restrict__ hist, int* __restrict__ hiter,
                       int* counter, int cap) {
  FLUIDCRAFT_PDL();
  const int n = *counter;
  if (n >= cap) return;
  for (int e = threadIdx.x; e < envs; e += blockDim.x) {
    for (int k = 0; k < kSumsDev; ++k)
      hist[(static_cast<int64_t>(n) * envs + e) * kSumsDev + k] = forces ? sums[e * kSumsDev + k] : 0.0;
    hiter[(static_cast<int64_t>(n) * envs + e) * 2 + 0] = cg1[e].k;
    hiter[(static_cast<int64_t>(n) * envs + e) * 2 + 1] = cg2[e].k;
  }
  __syncthreads();
  if (threadIdx.x == 0) *counter = n + 1;
}

// Partial sums of up to three dot products of float64 vectors.
__global__ void dots(Lv l, int npairs, const double* a0, const double* b0, const double* a1,
                     const double* b1, const double* a2, const double* b2, double* __restrict__ part) {
  FLUIDCRAFT_PDL();
  __shared__ double sh[32];
  const int i1 = blockIdx.x * BX + threadIdx.x, i0 = blockIdx.y * BY + threadIdx.y;
  const int64_t off = static_cast<int64_t>(blockIdx.z) * cells_of(l);
  const double* a[3] = {a0, a1, a2};
  const double* b[3] = {b0, b1, b2};
  const int nb = gridDim.x * gridDim.y, blk = blockIdx.y * gridDim.x + blockIdx.x;
  const int tid = threadIdx.y * BX + threadIdx.x;
  const bool in = i0 < l.n0 && i1 < l.n1;
  const int64_t idx = in ? off + at(l, i0, i1) : 0;
  for (int k = 0; k < npairs; ++k) {
    const double s = in ? a[k][idx] * b[k][idx] : 0.0;
    const double t = block_sum(s, sh, tid, BX * BY);
    if (tid == 0) part[(static_cast<int64_t>(blockIdx.z) * npairs + k) * nb + blk] = t;
  }
}

// ---------------------------------------------------------------- multigrid kernels (T)

template <typename T>
__global__ void cast(int64_t n, const double* __restrict__ a, T* __restrict__ b) {
  FLUIDCRAFT_PDL();
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    b[i] = static_cast<T>(a[i]);
}

template <typename T>
__global__ void uncast(int64_t n, const T* __restrict__ a, double* __restrict__ b) {
  FLUIDCRAFT_PDL();
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    b[i] = static_cast<double>(a[i]);
}

template <typename T>
__global__ void zero(int64_t n, T* __restrict__ a) {
  FLUIDCRAFT_PDL();
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    a[i] = T(0);
}

// Finest level operator in T: the face weights mu, the dead cells and c.
template <typename T>
struct Fine {
  const T* w0;
  const T* w1;
  const unsigned char* dead;
  const T* diag;
  const T* live;
  T h, c;
};

template <typename T>
__device__ __forceinline__ T fine_k(const Lv& l, const Fine<T>& f, const T* x, int i0, int i1,
                                    int64_t idx) {
  const int a0 = wrapi(i0 + 1, l.n0), b0 = wrapi(i0 - 1, l.n0);
  const int a1 = wrapi(i1 + 1, l.n1), b1 = wrapi(i1 - 1, l.n1);
  return kop_face<T>(x[idx], x[at(l, b0, i1)], x[at(l, a0, i1)], x[at(l, i0, b1)], x[at(l, i0, a1)],
                     f.w0[idx], f.w0[at(l, a0, i1)], f.w1[idx], f.w1[at(l, i0, a1)], f.dead[idx] != 0,
                     f.h, f.c);
}

// Coarse Galerkin level: 25 coefficients per cell (offset-major), diagonal and live mask;
// optionally the uniform stencil and the flags of the cells whose 25 coefficients equal it
// bitwise (those cells read the 25 shared values instead of their own: the same values).
template <typename T>
struct Coarse {
  const T* coef;
  const T* diag;
  const T* live;
  const unsigned char* uni = nullptr;
  const T* ust = nullptr;
};

template <typename T>
__device__ __forceinline__ T coarse_k(const Lv& l, const Coarse<T>& q, const T* x, int i0, int i1,
                                      int64_t idx, bool u) {
  const T* cf = u ? q.ust : q.coef + idx;
  const int64_t cs = u ? 1 : cells_of(l);
  T out = T(0);
#pragma unroll
  for (int o0 = -2; o0 <= 2; ++o0) {
    const int j0 = wrapi(i0 + o0, l.n0);
#pragma unroll
    for (int o1 = -2; o1 <= 2; ++o1) {
      const int k = (o0 + 2) * 5 + (o1 + 2);
      const T term = __ldg(cf + k * cs) * __ldg(x + at(l, j0, wrapi(i1 + o1, l.n1)));
      out = k == 0 ? term : out + term;
    }
  }
  return out;
}

// One half-sweep of colour `colour` (0 red: even index sum), out of place: y = x on the
// other colour, x + (g - K x) / diag on this one (Jacobi within the colour, as the
// reference updates all cells of a colour from the same x).
template <typename T>
__global__ void halfsweep_fine(Lv l, Fine<T> f, int colour, const T* __restrict__ x,
                               const T* __restrict__ g, T* __restrict__ y) {
  FLUIDCRAFT_PDL();
  const int i1 = blockIdx.x * BX + threadIdx.x, i0 = blockIdx.y * BY + threadIdx.y;
  if (i0 >= l.n0 || i1 >= l.n1) return;
  const int64_t off = static_cast<int64_t>(blockIdx.z) * cells_of(l), idx = at(l, i0, i1);
  T v = x[off + idx];
  if (((i0 + i1) & 1) == colour) v = v + (g[off + idx] - fine_k(l, f, x + off, i0, i1, idx)) / f.diag[idx];
  y[off + idx] = v;
}

template <typename T>
__global__ void first_halfsweep_coarse(Lv l, Coarse<T> q, const T* __restrict__ g,
                                       T* __restrict__ x, T* __restrict__ y) {
  FLUIDCRAFT_PDL();
  const int i1 = blockIdx.x * BX + threadIdx.x, i0 = blockIdx.y * BY + threadIdx.y;
  if (i0 >= l.n0 || i1 >= l.n1) return;
  const int64_t off = static_cast<int64_t>(blockIdx.z) * cells_of(l), idx = at(l, i0, i1);
  T v = T(0);
  if (((i0 + i1) & 1) == 0) {
    const bool u = q.uni != nullptr && __ldg(q.uni + idx) != 0;
    if (u || __ldg(q.live + idx) != T(0)) {
      const T d = u ? __ldg(q.ust + 12) : __ldg(q.diag + idx);
      v = v + (__ldg(g + off + idx) - T(0)) / d;
    }
  }
  y[off + idx] = v;
}

template <typename T>
__global__ void halfsweep_coarse(Lv l, Coarse<T> q, int colour, const T* __restrict__ x,
                                 const T* __restrict__ g, T* __restrict__ y) {
  FLUIDCRAFT_PDL();
  const int i1 = blockIdx.x * BX + threadIdx.x, i0 = blockIdx.y * BY + threadIdx.y;
  if (i0 >= l.n0 || i1 >= l.n1) return;
  const int64_t off = static_cast<int64_t>(blockIdx.z) * cells_of(l), idx = at(l, i0, i1);
  T v = __ldg(x + off + idx);
  if (((i0 + i1) & 1) == colour) {
    const bool u = q.uni != nullptr && __ldg(q.uni + idx) != 0;
    if (u || __ldg(q.live + idx) != T(0)) {
      const T d = u ? __ldg(q.ust + 12) : __ldg(q.diag + idx);
      v = v + (__ldg(g + off + idx) - coarse_k(l, q, x + off, i0, i1, idx, u)) / d;
    }
  }
  y[off + idx] = v;
}

template <typename T>
__global__ void residual_fine(Lv l, Fine<T> f, const T* __restrict__ x, const T* __restrict__ g,
                              T* __restrict__ y) {
  FLUIDCRAFT_PDL();
  const int i1 = blockIdx.x * BX + threadIdx.x, i0 = blockIdx.y * BY + threadIdx.y;
  if (i0 >= l.n0 || i1 >= l.n1) return;
  const int64_t off = static_cast<int64_t>(blockIdx.z) * cells_of(l), idx = at(l, i0, i1);
  y[off + idx] = f.live[idx] * (g[off + idx] - fine_k(l, f, x + off, i0, i1, idx));
}

template <typename T>
__global__ void residual_coarse(Lv l, Coarse<T> q, const T* __restrict__ x, const T* __restrict__ g,
                                T* __restrict__ y) {
  FLUIDCRAFT_PDL();
  const int i1 = blockIdx.x * BX + threadIdx.x, i0 = blockIdx.y * BY + threadIdx.y;
  if (i0 >= l.n0 || i1 >= l.n1) return;
  const int64_t off = static_cast<int64_t>(blockIdx.z) * cells_of(l), idx = at(l, i0, i1);
  const bool u = q.uni != nullptr && __ldg(q.uni + idx) != 0;
  const T lv = u ? T(1) : __ldg(q.live + idx);
  y[off + idx] = lv * (__ldg(g + off + idx) - coarse_k(l, q, x + off, i0, i1, idx, u));
}

// Transfers: per direction, coarsened or not and periodic or bounded.
struct Transfer {
  Lv fine, coarse;
  int coarsen[2], periodic[2];
};

// Transposed linear interpolation along one direction, at coarse index I, for the
// fine values read by `f(j)` (multigrid.restrict = P^T / 2^k): fine 2I and 2I + 1 with
// 3/4, 2I - 1 and 2I + 2 with 1/4; at the ends of a bounded direction the copied end
// value takes the outer quarter.
template <typename T, class F>
__device__ __forceinline__ T restrict_axis(int I, int nc, int periodic, const F& f) {
  const int nf = 2 * nc;
  const int lo = 2 * I - 1, hi = 2 * I + 2;
  const T flo = periodic ? f(wrapi(lo, nf)) : (I == 0 ? f(0) : f(lo));
  const T fhi = periodic ? f(wrapi(hi, nf)) : (I == nc - 1 ? f(nf - 1) : f(hi));
  return ((T(0.75) * f(2 * I + 1) + T(0.75) * f(2 * I)) + T(0.25) * flo) + T(0.25) * fhi;
}

// multigrid.restrict at coarse cell (I, J) of one environment's fine values r.
template <typename T>
__device__ __forceinline__ T restrict_value(const Transfer& t, const T* r, int I, int J) {
  const Lv fl = t.fine;
  // axis 1 first (the transpose runs the directions in reverse), then axis 0
  auto row = [&](int i0) -> T {
    if (!t.coarsen[1]) return r[at(fl, i0, J)];
    return restrict_axis<T>(J, t.coarse.n1, t.periodic[1], [&](int j) { return r[at(fl, i0, j)]; });
  };
  T v = t.coarsen[0] ? restrict_axis<T>(I, t.coarse.n0, t.periodic[0], row) : row(I);
  const int k = t.coarsen[0] + t.coarsen[1];
  return v / T(1 << k);
}

template <typename T>
__global__ void restrict_k(Transfer t, const T* __restrict__ y, T* __restrict__ gc) {
  FLUIDCRAFT_PDL();
  const int J = blockIdx.x * BX + threadIdx.x, I = blockIdx.y * BY + threadIdx.y;
  if (I >= t.coarse.n0 || J >= t.coarse.n1) return;
  const T* r = y + static_cast<int64_t>(blockIdx.z) * cells_of(t.fine);
  gc[static_cast<int64_t>(blockIdx.z) * cells_of(t.coarse) + at(t.coarse, I, J)] = restrict_value<T>(t, r, I, J);
}

template <typename T>
__global__ void restrict_first_coarse(Transfer t, Coarse<T> qc, const T* __restrict__ y,
                                      T* __restrict__ gc, T* __restrict__ yc) {
  FLUIDCRAFT_PDL();
  const int J = blockIdx.x * BX + threadIdx.x, I = blockIdx.y * BY + threadIdx.y;
  if (I >= t.coarse.n0 || J >= t.coarse.n1) return;
  const T* r = y + static_cast<int64_t>(blockIdx.z) * cells_of(t.fine);
  const int64_t off_c = static_cast<int64_t>(blockIdx.z) * cells_of(t.coarse);
  const int64_t idx = at(t.coarse, I, J);
  const T gv = restrict_value<T>(t, r, I, J);
  gc[off_c + idx] = gv;
  T v = T(0);
  if (((I + J) & 1) == 0) {
    const bool u = qc.uni != nullptr && __ldg(qc.uni + idx) != 0;
    if (u || __ldg(qc.live + idx) != T(0)) {
      const T d = u ? __ldg(qc.ust + 12) : __ldg(qc.diag + idx);
      v = v + (gv - T(0)) / d;
    }
  }
  yc[off_c + idx] = v;
}

// Linear interpolation along one direction at fine index i from coarse values `e(J)`.
template <typename T, class E>
__device__ __forceinline__ T prolong_axis(int i, int nc, int periodic, const E& e) {
  const int I = i >> 1;
  int other = (i & 1) ? I + 1 : I - 1;
  if (periodic) other = wrapi(other, nc);
  else other = other < 0 ? 0 : (other >= nc ? nc - 1 : other);
  return T(0.75) * e(I) + T(0.25) * e(other);
}

// multigrid.prolong at fine cell (i0, i1) of one environment's coarse values ec.
template <typename T>
__device__ __forceinline__ T prolong_value(const Transfer& t, const T* ec, int i0, int i1) {
  const Lv cl = t.coarse;
  // axis 0 first, then axis 1 (multigrid.prolong)
  auto col = [&](int J) -> T {
    if (!t.coarsen[0]) return ec[at(cl, i0, J)];
    return prolong_axis<T>(i0, cl.n0, t.periodic[0], [&](int I) { return ec[at(cl, I, J)]; });
  };
  return t.coarsen[1] ? prolong_axis<T>(i1, cl.n1, t.periodic[1], col) : col(i1);
}

// x += live P e.
template <typename T>
__global__ void prolong_add(Transfer t, const T* __restrict__ live, const T* __restrict__ e,
                            T* __restrict__ x) {
  FLUIDCRAFT_PDL();
  const int i1 = blockIdx.x * BX + threadIdx.x, i0 = blockIdx.y * BY + threadIdx.y;
  if (i0 >= t.fine.n0 || i1 >= t.fine.n1) return;
  const T* ec = e + static_cast<int64_t>(blockIdx.z) * cells_of(t.coarse);
  const T p = prolong_value<T>(t, ec, i0, i1);
  const int64_t idx = static_cast<int64_t>(blockIdx.z) * cells_of(t.fine) + at(t.fine, i0, i1);
  x[idx] = x[idx] + live[at(t.fine, i0, i1)] * p;
}

// Pairwise fold of `pad` values (a power of two, at least 32) held by one warp, `pad / 32`
// per lane at lane + 32 t: the order of ops.fixed_sum.
template <typename T, int MAXV>
__device__ __forceinline__ T warp_fold(T (&v)[MAXV], int per_lane) {
  for (int half = per_lane >> 1; half > 0; half >>= 1)
    for (int t = 0; t < half; ++t) v[t] = v[t] + v[t + half];
  T s = v[0];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s = s + __shfl_down_sync(0xffffffffu, s, o);
  return s;
}

// The deflated dense coarsest solve (multigrid.dense_solve): x = Q G Q g, Q = I - n n^T.
// One block of 32 x 8 threads per environment; `pad` = max(32, next power of two of size).
template <typename T>
__global__ void dense_solve(int size, int pad, const T* __restrict__ inv, const T* __restrict__ null,
                            const T* __restrict__ g, T* __restrict__ x) {
  FLUIDCRAFT_PDL();
  constexpr int MAXV = 64;  // values per lane: size <= 2048
  extern __shared__ unsigned char raw[];
  T* v = reinterpret_cast<T*>(raw);   // pad values
  const T* ge = g + static_cast<int64_t>(blockIdx.x) * size;
  T* xe = x + static_cast<int64_t>(blockIdx.x) * size;
  const int lane = threadIdx.x, warp = threadIdx.y, warps = blockDim.y;
  const int per = pad / 32;
  __shared__ T scal;
  for (int j = warp * 32 + lane; j < pad; j += warps * 32) v[j] = j < size ? ge[j] : T(0);
  __syncthreads();
  if (warp == 0) {
    T a[MAXV];
    for (int t = 0; t < per; ++t) {
      const int j = lane + 32 * t;
      a[t] = j < size ? null[j] * v[j] : T(0);
    }
    const T s = warp_fold<T, MAXV>(a, per);
    if (lane == 0) scal = s;
  }
  __syncthreads();
  const T s = scal;
  for (int j = warp * 32 + lane; j < size; j += warps * 32) v[j] = v[j] - null[j] * s;
  __syncthreads();
  T* e = v + pad;  // size values
  for (int i = warp; i < size; i += warps) {
    T a[MAXV];
    for (int t = 0; t < per; ++t) {
      const int j = lane + 32 * t;
      a[t] = j < size ? inv[static_cast<int64_t>(i) * size + j] * v[j] : T(0);
    }
    const T r = warp_fold<T, MAXV>(a, per);
    if (lane == 0) e[i] = r;
  }
  __syncthreads();
  if (warp == 0) {
    T a[MAXV];
    for (int t = 0; t < per; ++t) {
      const int j = lane + 32 * t;
      a[t] = j < size ? null[j] * e[j] : T(0);
    }
    const T s2 = warp_fold<T, MAXV>(a, per);
    if (lane == 0) scal = s2;
  }
  __syncthreads();
  const T s2 = scal;
  for (int j = warp * 32 + lane; j < size; j += warps * 32) xe[j] = e[j] - null[j] * s2;
}

}  // namespace fluidcraft::step2d::baseline
