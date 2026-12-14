// Moving-body whole-step kernels and orchestration:
// self-propelled swimmer (B5 eel, B16 fish) and free rigid circle (B14 cylinder) on the GPU.
//
// Combines the moving-body geometry and Schur kernels of fluidcraft_body2d (cuda/body2d) with the
// whole-step fluid and multigrid Poisson kernels of fluidcraft::step2d (cuda/step2d), keeping all
// fluid and body state resident in device memory across steps.

#pragma once

#include "fluidcraft/body2d/body.h"
#include "fluidcraft/body2d/common.cuh"
#include "step.h"
#include "tile.cuh"

namespace fluidcraft::step2d::moving {

struct MovingBufs {
  double* xc1 = nullptr;          // [E, 2]
  double* alpha1 = nullptr;       // [E]
  double* t1 = nullptr;           // [E]
  double* q_n = nullptr;          // [E, 3]
  double* mass_n = nullptr;       // [E, 15] (stride 15 to match w.coef + 3)
  double* c0 = nullptr;           // [E, 3]
  double* c1 = nullptr;           // [E, 3]
  double* frame0 = nullptr;       // [E, 3]
  double* frame = nullptr;        // [E, 3]
  double* q_base = nullptr;       // [E, 3]
  double* v_star = nullptr;       // [E, 3]
  double* q_half = nullptr;       // [E, 3]
  double* zq = nullptr;           // [E, 3]
  double* imp1 = nullptr;         // [E, 3]
  double* d_imp1 = nullptr;       // [E, 9]
  double* dv1 = nullptr;          // [E, 3]
  double* q1 = nullptr;           // [E, 3]
  double* imp1_new = nullptr;     // [E, 3]
  double* imp2 = nullptr;         // [E, 3]
  double* d_imp2 = nullptr;       // [E, 9]
  double* dv2 = nullptr;          // [E, 3]
  double* v2 = nullptr;           // [E, 3]
  double* imp2_new = nullptr;     // [E, 3]
  double* compat_ratio = nullptr; // [E, 2]
  double* net_source = nullptr;   // [E, 2]
  int* step_k = nullptr;          // [1]
  size_t bytes = 0;
};

inline MovingBufs layout_moving_bufs(int envs, void* base) {
  char* p = static_cast<char*>(base);
  size_t off = 0;
  auto take_d = [&](size_t n) -> double* {
    off = (off + 255) & ~static_cast<size_t>(255);
    double* out = p ? reinterpret_cast<double*>(p + off) : nullptr;
    off += n * sizeof(double);
    return out;
  };
  auto take_i = [&](size_t n) -> int* {
    off = (off + 255) & ~static_cast<size_t>(255);
    int* out = p ? reinterpret_cast<int*>(p + off) : nullptr;
    off += n * sizeof(int);
    return out;
  };
  const size_t E = static_cast<size_t>(envs);
  MovingBufs b{};
  b.xc1 = take_d(E * 2);
  b.alpha1 = take_d(E);
  b.t1 = take_d(E);
  b.q_n = take_d(E * 3);
  b.mass_n = take_d(E * 15);
  b.c0 = take_d(E * 3);
  b.c1 = take_d(E * 3);
  b.frame0 = take_d(E * 3);
  b.frame = take_d(E * 3);
  b.q_base = take_d(E * 3);
  b.v_star = take_d(E * 3);
  b.q_half = take_d(E * 3);
  b.zq = take_d(E * 3);
  b.imp1 = take_d(E * 3);
  b.d_imp1 = take_d(E * 9);
  b.dv1 = take_d(E * 3);
  b.q1 = take_d(E * 3);
  b.imp1_new = take_d(E * 3);
  b.imp2 = take_d(E * 3);
  b.d_imp2 = take_d(E * 9);
  b.dv2 = take_d(E * 3);
  b.v2 = take_d(E * 3);
  b.imp2_new = take_d(E * 3);
  b.compat_ratio = take_d(E * 2);
  b.net_source = take_d(E * 2);
  b.step_k = take_i(4);
  b.bytes = (off + 255) & ~static_cast<size_t>(255);
  return b;
}

// ---------------------------------------------------------------- stage transition kernels

__global__ void pre_stage1_kernel(int envs, int predict, const double* __restrict__ q,
                                  const double* __restrict__ q_prev, MovingBufs mb) {
  ::fluidcraft::step2d::pdl_wait();
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e < envs) {
    for (int k = 0; k < 3; ++k) {
      const double qk = q[3 * e + k];
      mb.q_n[3 * e + k] = qk;
      mb.zq[3 * e + k] = 0.0;
      mb.q_base[3 * e + k] = 0.0;
      mb.q_half[3 * e + k] = 0.0;
      mb.v_star[3 * e + k] = predict ? (2.0 * qk - q_prev[3 * e + k]) : qk;
    }
  }
  __syncthreads();
  ::fluidcraft::step2d::pdl_trigger();
}

__global__ void save_stage1_shape_kernel(int envs, int deforming, const double* __restrict__ coef,
                                         MovingBufs mb) {
  ::fluidcraft::step2d::pdl_wait();
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e < envs) {
    const double* cf = coef + 15 * e;
    for (int k = 0; k < 3; ++k) mb.c0[3 * e + k] = deforming ? cf[k] : 0.0;
    for (int j = 0; j < 9; ++j) mb.mass_n[15 * e + j] = cf[3 + j];
  }
  __syncthreads();
  ::fluidcraft::step2d::pdl_trigger();
}

__global__ void pre_stage2_kernel(int envs, int deforming, double dt, const double* __restrict__ xc,
                                  const double* __restrict__ alpha, const double* __restrict__ t,
                                  MovingBufs mb) {
  ::fluidcraft::step2d::pdl_wait();
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e < envs) {
    for (int k = 0; k < 3; ++k) {
      const double qn = mb.q_n[3 * e + k];
      const double q1 = mb.q1[3 * e + k];
      const double c0 = deforming ? mb.c0[3 * e + k] : 0.0;
      mb.frame0[3 * e + k] = qn - c0;
      mb.q_base[3 * e + k] = 0.5 * q1;
      mb.v_star[3 * e + k] = 2.0 * q1 - qn;
      mb.q_half[3 * e + k] = 0.5 * mb.imp1_new[3 * e + k];
    }
    mb.xc1[2 * e + 0] = xc[2 * e + 0] + dt * mb.frame0[3 * e + 0];
    mb.xc1[2 * e + 1] = xc[2 * e + 1] + dt * mb.frame0[3 * e + 1];
    if (alpha && mb.alpha1) mb.alpha1[e] = alpha[e] + dt * mb.frame0[3 * e + 2];
    if (t && mb.t1) mb.t1[e] = t[e] + dt;
  }
  __syncthreads();
  ::fluidcraft::step2d::pdl_trigger();
}

__global__ void post_step_kernel(int envs, int deforming, double dt, const double* __restrict__ coef,
                                 double* __restrict__ xc, double* __restrict__ q,
                                 double* __restrict__ q_prev, double* __restrict__ alpha,
                                 double* __restrict__ t, MovingBufs mb, const CgState* cg_mov,
                                 double* __restrict__ hist, int* __restrict__ hiter,
                                 double* __restrict__ mhist, int* __restrict__ miter,
                                 int* counter, int cap) {
  ::fluidcraft::step2d::pdl_wait();
  const int n = *counter;
  for (int e = threadIdx.x; e < envs; e += blockDim.x) {
    const double* cf = coef + 15 * e;
    double q2[3], fr[3];
    for (int k = 0; k < 3; ++k) {
      const double c1 = deforming ? cf[k] : 0.0;
      mb.c1[3 * e + k] = c1;
      q2[k] = mb.q_base[3 * e + k] + 0.5 * mb.v2[3 * e + k];
      fr[k] = 0.5 * (mb.frame0[3 * e + k] + q2[k] - c1);
      mb.frame[3 * e + k] = fr[k];
      q_prev[3 * e + k] = mb.q_n[3 * e + k];
      q[3 * e + k] = q2[k];
    }
    const double xc_next0 = xc[2 * e + 0] + dt * fr[0];
    const double xc_next1 = xc[2 * e + 1] + dt * fr[1];
    xc[2 * e + 0] = xc_next0;
    xc[2 * e + 1] = xc_next1;
    double a_next = 0.0, t_next = 0.0;
    if (alpha) {
      a_next = alpha[e] + dt * fr[2];
      alpha[e] = a_next;
    }
    if (t) {
      t_next = mb.t1[e];
      t[e] = t_next;
    }
    if (n < cap) {
      double* h = hist + (static_cast<int64_t>(n) * envs + e) * kSums;
      h[0] = xc_next0;
      h[1] = xc_next1;
      h[2] = q2[0];
      h[3] = q2[1];
      h[4] = q2[2];
      h[5] = a_next;
      h[6] = t_next;
      h[7] = fr[0];
      hiter[(static_cast<int64_t>(n) * envs + e) * 2 + 0] = cg_mov[e].k;
      hiter[(static_cast<int64_t>(n) * envs + e) * 2 + 1] = cg_mov[4 * envs + e].k;
      if (mhist) {
        double* mh = mhist + (static_cast<int64_t>(n) * envs + e) * kMovingSums;
        mh[0] = xc_next0;
        mh[1] = xc_next1;
        mh[2] = q2[0];
        mh[3] = q2[1];
        mh[4] = q2[2];
        mh[5] = a_next;
        mh[6] = t_next;
        mh[7] = fr[0];
        mh[8] = fr[1];
        mh[9] = fr[2];
        for (int k = 0; k < 3; ++k) {
          mh[10 + k] = mb.c0[3 * e + k];
          mh[13 + k] = mb.c1[3 * e + k];
          mh[16 + k] = mb.imp1_new[3 * e + k];
          mh[19 + k] = mb.imp2_new[3 * e + k];
        }
        mh[22] = mb.net_source[2 * e + 0];
        mh[23] = mb.net_source[2 * e + 1];
      }
      if (miter) {
        int* mi = miter + (static_cast<int64_t>(n) * envs + e) * kMovingIters;
        for (int c = 0; c < kMovingIters; ++c) mi[c] = cg_mov[c * envs + e].k;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    if (n < cap) *counter = n + 1;
    mb.step_k[0] += 1;
  }
  __syncthreads();
  ::fluidcraft::step2d::pdl_trigger();
}

// ---------------------------------------------------------------- warm-start helpers

// Pressure warm start for stage 1: if warm_pressure and step_k >= 2, 2 * p1_prev - p1_prev2, else phi.
__global__ void warm_pressure_stage1_kernel(int64_t n, int warm_p, const int* __restrict__ step_k,
                                            const double* __restrict__ phi,
                                            const double* __restrict__ p1_prev,
                                            const double* __restrict__ p1_prev2,
                                            double* __restrict__ phi1) {
  FLUIDCRAFT_PDL();
  const bool extrap = warm_p && (*step_k >= 2);
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    phi1[i] = extrap ? (2.0 * p1_prev[i] - p1_prev2[i]) : phi[i];
  }
}

// Pressure warm start for stage 2, and shift of (p1_prev, p1_prev2) from stage 1's phi1:
// if warm_pressure and step_k >= 1, 0.5 * phi1 + 0.5 * (phi - p1_prev), else 0.5 * phi1.
__global__ void warm_pressure_stage2_kernel(int64_t n, int warm_p, const int* __restrict__ step_k,
                                            const double* __restrict__ phi,
                                            const double* __restrict__ phi1,
                                            double* __restrict__ p1_prev,
                                            double* __restrict__ p1_prev2,
                                            double* __restrict__ phi2) {
  FLUIDCRAFT_PDL();
  const bool extrap = warm_p && (*step_k >= 1);
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const double p1 = phi1[i];
    const double p1_old = warm_p ? p1_prev[i] : 0.0;
    phi2[i] = extrap ? (0.5 * p1 + 0.5 * (phi[i] - p1_old)) : (0.5 * p1);
    if (warm_p) {
      p1_prev2[i] = p1_old;
      p1_prev[i] = p1;
    }
  }
}

// Stage 2 warm start for influence functions: 0.5 * (inf1 + (inf2_prev - inf1_prev)).
__global__ void warm_inf_stage2_kernel(int64_t n, const double* __restrict__ inf1,
                                       const double* __restrict__ inf1_prev,
                                       const double* __restrict__ inf2_prev,
                                       double* __restrict__ inf2) {
  FLUIDCRAFT_PDL();
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    inf2[i] = 0.5 * (inf1[i] + (inf2_prev[i] - inf1_prev[i]));
  }
}

// Save stage 1 and stage 2 influence potentials per unit coef into inf1_prev and inf2_prev.
__global__ void save_inf_warm_kernel(int64_t n, const double* __restrict__ inf1,
                                     const double* __restrict__ inf2,
                                     double* __restrict__ inf1_prev,
                                     double* __restrict__ inf2_prev) {
  FLUIDCRAFT_PDL();
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    inf1_prev[i] = inf1[i];
    inf2_prev[i] = 2.0 * inf2[i];
  }
}

// x += z for a V-cycle correction, and optionally clear CgState.k = 0.
__global__ void add_vec_kernel(int64_t n, const double* __restrict__ z, double* __restrict__ x,
                               CgState* cs, int envs) {
  FLUIDCRAFT_PDL();
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    x[i] = x[i] + z[i];
  }
  if (cs && blockIdx.x == 0 && threadIdx.x < envs) {
    cs[threadIdx.x].k = 0;
  }
}

__global__ void clear_cg_k_kernel(CgState* cs, int envs) {
  ::fluidcraft::step2d::pdl_wait();
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e < envs) cs[e].k = 0;
  __syncthreads();
  ::fluidcraft::step2d::pdl_trigger();
}

// Scale inf2_j = 0.5 * inf1_j on the padded body window [s0 - 1, s0 + win0] x [s1 - 1, s1 + win1]
// so impulse_schur reads 0.5 * inf1_j without copying all 3 full-grid fields.
__global__ void scale_window_inf3_kernel(Lv l, const int* __restrict__ w_start, int win0, int win1,
                                         const double* __restrict__ inf1_0,
                                         const double* __restrict__ inf1_1,
                                         const double* __restrict__ inf1_2,
                                         double* __restrict__ inf2_0,
                                         double* __restrict__ inf2_1,
                                         double* __restrict__ inf2_2,
                                         CgState* cs0, CgState* cs1, CgState* cs2, int envs) {
  FLUIDCRAFT_PDL();
  const int pw0 = win0 + 2, pw1 = win1 + 2;
  const int64_t W = static_cast<int64_t>(pw0) * pw1;
  const int64_t f = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  const int env = blockIdx.y;
  if (blockIdx.x == 0 && env == 0 && static_cast<int>(threadIdx.x) < envs) {
    if (cs0) cs0[threadIdx.x].k = 0;
    if (cs1) cs1[threadIdx.x].k = 0;
    if (cs2) cs2[threadIdx.x].k = 0;
  }
  if (f >= W) return;
  const int kx = static_cast<int>(f / pw1), ky = static_cast<int>(f - static_cast<int64_t>(kx) * pw1);
  const int* st = w_start + 4 * env;
  const int ix = fluidcraft::body2d::stored_index(st[0] - 1, kx, l.n0);
  const int iy = fluidcraft::body2d::stored_index(st[1] - 1, ky, l.n1);
  const int64_t at_c = static_cast<int64_t>(env) * cells_of(l) + at(l, ix, iy);
  inf2_0[at_c] = 0.5 * __ldg(inf1_0 + at_c);
  inf2_1[at_c] = 0.5 * __ldg(inf1_1 + at_c);
  inf2_2[at_c] = 0.5 * __ldg(inf1_2 + at_c);
}

// Residual r = live * (-rhs - K * (scale_x * x_in)) for standalone V-cycle influence updates.
// Outside the padded body window (when !has_walls), rhs == 0, w == 1, live == 1, dead == 0.
__global__ void __launch_bounds__(256) inf_residual_kernel(
    Lv l, Geom g, int has_walls, int periodic0, int periodic1, const int* __restrict__ w_start,
    int win0, int win1, double h, double c, double scale_x, const double* __restrict__ rhs,
    const double* __restrict__ x_in, double* __restrict__ r, CgState* cs, int envs) {
  FLUIDCRAFT_PDL();
  const int i1 = blockIdx.x * baseline::BX + threadIdx.x, i0 = blockIdx.y * baseline::BY + threadIdx.y;
  if (cs && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) {
    const int tid = threadIdx.y * baseline::BX + threadIdx.x;
    if (tid < envs) cs[tid].k = 0;
  }
  if (i0 >= l.n0 || i1 >= l.n1) return;
  const int env = blockIdx.z;
  const int64_t off = static_cast<int64_t>(env) * cells_of(l), idx = at(l, i0, i1);
  const int* st = w_start + 4 * env;
  const bool in_win_pad = has_walls ||
                          (fluidcraft::body2d::window_index(i0, st[0] - 1, win0 + 2, l.n0, periodic0) >= 0 &&
                           fluidcraft::body2d::window_index(i1, st[1] - 1, win1 + 2, l.n1, periodic1) >= 0);
  const double* xe = x_in + off;
  const int a0 = wrapi(i0 + 1, l.n0), b0 = wrapi(i0 - 1, l.n0);
  const int a1 = wrapi(i1 + 1, l.n1), b1 = wrapi(i1 - 1, l.n1);
  const double xc = scale_x * __ldg(xe + idx);
  const double xm0 = scale_x * __ldg(xe + at(l, b0, i1));
  const double xp0 = scale_x * __ldg(xe + at(l, a0, i1));
  const double xm1 = scale_x * __ldg(xe + at(l, i0, b1));
  const double xp1 = scale_x * __ldg(xe + at(l, i0, a1));
  if (!in_win_pad) {
    const double kx = (((xc - xm0) + (xc - xp0)) + ((xc - xm1) + (xc - xp1))) / (h * h);
    r[off + idx] = -0.0 - kx;
    return;
  }
  const double lv = __ldg(g.live + idx);
  if (lv == 0.0) {
    r[off + idx] = 0.0;
    return;
  }
  const bool in_win = fluidcraft::body2d::window_index(i0, st[0], win0, l.n0, periodic0) >= 0 &&
                      fluidcraft::body2d::window_index(i1, st[1], win1, l.n1, periodic1) >= 0;
  const double b = in_win ? -__ldg(rhs + off + idx) : -0.0;
  const double w0_lo = __ldg(g.w[0] + idx), w0_hi = __ldg(g.w[0] + at(l, a0, i1));
  const double w1_lo = __ldg(g.w[1] + idx), w1_hi = __ldg(g.w[1] + at(l, i0, a1));
  const double d0 = w0_lo * (xc - xm0) + w0_hi * (xc - xp0);
  const double d1 = w1_lo * (xc - xm1) + w1_hi * (xc - xp1);
  const double kx = __ldg(g.dead + idx) ? (c * xc) : ((d0 + d1) / (h * h));
  r[off + idx] = lv * (b - kx);
}

// CG initialization for an influence solve (rhs non-zero only on body window).
__global__ void __launch_bounds__(256) cg_init_inf_kernel(
    Lv l, Geom g, int has_walls, int periodic0, int periodic1, const int* __restrict__ w_start,
    int win0, int win1, double h, double c, const double* __restrict__ rhs,
    const double* __restrict__ x, double* __restrict__ r, double* __restrict__ part) {
  FLUIDCRAFT_PDL();
  __shared__ double sh[33];
  const int i1 = blockIdx.x * baseline::BX + threadIdx.x, i0 = blockIdx.y * baseline::BY + threadIdx.y;
  const int env = blockIdx.z;
  const int64_t off = static_cast<int64_t>(env) * cells_of(l);
  double bb = 0.0, rr = 0.0;
  if (i0 < l.n0 && i1 < l.n1) {
    const int64_t idx = at(l, i0, i1);
    const int* st = w_start + 4 * env;
    const bool in_win_pad = has_walls ||
                            (fluidcraft::body2d::window_index(i0, st[0] - 1, win0 + 2, l.n0, periodic0) >= 0 &&
                             fluidcraft::body2d::window_index(i1, st[1] - 1, win1 + 2, l.n1, periodic1) >= 0);
    const double* xe = x + off;
    const int a0 = wrapi(i0 + 1, l.n0), b0 = wrapi(i0 - 1, l.n0);
    const int a1 = wrapi(i1 + 1, l.n1), b1 = wrapi(i1 - 1, l.n1);
    const double xc = __ldg(xe + idx);
    const double xm0 = __ldg(xe + at(l, b0, i1));
    const double xp0 = __ldg(xe + at(l, a0, i1));
    const double xm1 = __ldg(xe + at(l, i0, b1));
    const double xp1 = __ldg(xe + at(l, i0, a1));
    if (!in_win_pad) {
      const double kx = (((xc - xm0) + (xc - xp0)) + ((xc - xm1) + (xc - xp1))) / (h * h);
      const double v = -0.0 - kx;
      r[off + idx] = v;
      rr = v * v;
    } else {
      const double lv = __ldg(g.live + idx);
      const bool in_win = fluidcraft::body2d::window_index(i0, st[0], win0, l.n0, periodic0) >= 0 &&
                          fluidcraft::body2d::window_index(i1, st[1], win1, l.n1, periodic1) >= 0;
      const double b = (lv != 0.0 && in_win) ? -__ldg(rhs + off + idx) : -0.0;
      const double w0_lo = __ldg(g.w[0] + idx), w0_hi = __ldg(g.w[0] + at(l, a0, i1));
      const double w1_lo = __ldg(g.w[1] + idx), w1_hi = __ldg(g.w[1] + at(l, i0, a1));
      const double d0 = w0_lo * (xc - xm0) + w0_hi * (xc - xp0);
      const double d1 = w1_lo * (xc - xm1) + w1_hi * (xc - xp1);
      const double kx = __ldg(g.dead + idx) ? (c * xc) : ((d0 + d1) / (h * h));
      const double v = lv * (b - kx);
      r[off + idx] = v;
      bb = b * b;
      rr = v * v;
    }
  }
  const int tid = threadIdx.y * baseline::BX + threadIdx.x;
  const int nb = gridDim.x * gridDim.y, blk = blockIdx.y * gridDim.x + blockIdx.x;
  const double t0 = block_sum(bb, sh, tid, 256);
  const double t1 = block_sum(rr, sh, tid, 256);
  if (tid == 0) {
    part[(static_cast<int64_t>(env) * 2 + 0) * nb + blk] = t0;
    part[(static_cast<int64_t>(env) * 2 + 1) * nb + blk] = t1;
  }
}

// ---------------------------------------------------------------- compatibility source (deforming body)

// rhs0 = live ? D(m) - sigma : 0; partial sums of rhs0 and (live ? fluid_c : 0).
__global__ void divergence_compat_kernel(Lv l, Geom g, int has_walls, int periodic0, int periodic1,
                                         const int* __restrict__ w_start, int win0, int win1,
                                         const double* __restrict__ fluid_c, double h,
                                         const double* __restrict__ m0, const double* __restrict__ m1,
                                         double* __restrict__ rhs, double* __restrict__ part,
                                         int stage_idx, int warm_p, const int* __restrict__ step_k,
                                         const double* __restrict__ phi,
                                         const double* __restrict__ phi1,
                                         double* __restrict__ p1_prev,
                                         double* __restrict__ p1_prev2,
                                         double* __restrict__ phi_stage) {
  FLUIDCRAFT_PDL();
  __shared__ double sh[32];
  const int i1 = blockIdx.x * baseline::BX + threadIdx.x, i0 = blockIdx.y * baseline::BY + threadIdx.y;
  const int env = blockIdx.z;
  const int64_t off = static_cast<int64_t>(env) * cells_of(l);
  double r_val = 0.0, f_val = 0.0;
  if (i0 < l.n0 && i1 < l.n1) {
    const int64_t idx = at(l, i0, i1);
    const int* st = w_start + 4 * env;
    const bool in_win = has_walls ||
                        (fluidcraft::body2d::window_index(i0, st[0], win0, l.n0, periodic0) >= 0 &&
                         fluidcraft::body2d::window_index(i1, st[1], win1, l.n1, periodic1) >= 0);
    if (!in_win) {
      const double* a = m0 + off;
      const double* b = m1 + off;
      const double d0 = __ldg(a + at(l, wrapi(i0 + 1, l.n0), i1)) - __ldg(a + idx);
      const double d1 = __ldg(b + at(l, i0, wrapi(i1 + 1, l.n1))) - __ldg(b + idx);
      r_val = ((0.0 + d0) + d1) * (1.0 / h);
      f_val = 1.0;
    } else if (__ldg(g.live + idx) != 0.0) {
      const double* a = m0 + off;
      const double* b = m1 + off;
      const double d0 = __ldg(a + at(l, wrapi(i0 + 1, l.n0), i1)) - __ldg(a + idx);
      const double d1 = __ldg(b + at(l, i0, wrapi(i1 + 1, l.n1))) - __ldg(b + idx);
      r_val = ((0.0 + d0) + d1) * (1.0 / h);
      if (g.sigma) r_val = r_val - __ldg(g.sigma + idx);
      f_val = fluid_c ? __ldg(fluid_c + off + idx) : 1.0;
    }
    rhs[off + idx] = r_val;
    if (phi_stage) {
      const int64_t at_c = off + idx;
      if (stage_idx == 0) {
        const bool extrap = warm_p && (*step_k >= 2);
        phi_stage[at_c] = extrap ? (2.0 * p1_prev[at_c] - p1_prev2[at_c]) : phi[at_c];
      } else {
        const bool extrap = warm_p && (*step_k >= 1);
        const double p1 = phi1[at_c];
        const double p1_old = warm_p ? p1_prev[at_c] : 0.0;
        phi_stage[at_c] = extrap ? (0.5 * p1 + 0.5 * (phi[at_c] - p1_old)) : (0.5 * p1);
        if (warm_p) {
          p1_prev2[at_c] = p1_old;
          p1_prev[at_c] = p1;
        }
      }
    }
  }
  const int nb = gridDim.x * gridDim.y, blk = blockIdx.y * gridDim.x + blockIdx.x;
  const int tid = threadIdx.y * baseline::BX + threadIdx.x;
  const double t0 = block_sum(r_val, sh, tid, baseline::BX * baseline::BY);
  const double t1 = block_sum(f_val, sh, tid, baseline::BX * baseline::BY);
  if (tid == 0) {
    part[(static_cast<int64_t>(env) * 2 + 0) * nb + blk] = t0;
    part[(static_cast<int64_t>(env) * 2 + 1) * nb + blk] = t1;
  }
}

// Window-only compatibility reduction on a periodic grid without walls (where sum_all div(m) == 0
// and outside the body window live == 1, sigma == 0, fluid_c == 1).
__global__ void __launch_bounds__(256) window_compat_kernel(
    Lv l, Geom g, const int* __restrict__ w_start, int win0, int win1,
    const double* __restrict__ fluid_c, double h, const double* __restrict__ m0,
    const double* __restrict__ m1, double* __restrict__ part) {
  FLUIDCRAFT_PDL();
  __shared__ double sh[32];
  const int64_t W = static_cast<int64_t>(win0) * win1;
  const int64_t f = blockIdx.x * 256LL + threadIdx.x;
  const int env = blockIdx.y;
  const int64_t off = static_cast<int64_t>(env) * cells_of(l);
  double r_val = 0.0, f_val = 0.0;
  if (f < W) {
    const int wx = static_cast<int>(f / win1), wy = static_cast<int>(f - static_cast<int64_t>(wx) * win1);
    const int* st = w_start + 4 * env;
    const int i0 = wrapi(st[0] + wx, l.n0), i1 = wrapi(st[1] + wy, l.n1);
    const int64_t idx = at(l, i0, i1);
    const double* a = m0 + off;
    const double* b = m1 + off;
    const double d0 = __ldg(a + at(l, wrapi(i0 + 1, l.n0), i1)) - __ldg(a + idx);
    const double d1 = __ldg(b + at(l, i0, wrapi(i1 + 1, l.n1))) - __ldg(b + idx);
    const double div_m = ((0.0 + d0) + d1) * (1.0 / h);
    double r_cell = 0.0, f_cell = 0.0;
    if (__ldg(g.live + idx) != 0.0) {
      r_cell = div_m - (g.sigma ? __ldg(g.sigma + idx) : 0.0);
      f_cell = fluid_c ? __ldg(fluid_c + off + idx) : 1.0;
    }
    r_val = r_cell - div_m;
    f_val = f_cell - 1.0;
  }
  const int nb = gridDim.x, blk = blockIdx.x;
  const int tid = threadIdx.x;
  const double t0 = block_sum(r_val, sh, tid, 256);
  const double t1 = block_sum(f_val, sh, tid, 256);
  if (tid == 0) {
    part[(static_cast<int64_t>(env) * 2 + 0) * nb + blk] = t0;
    part[(static_cast<int64_t>(env) * 2 + 1) * nb + blk] = t1;
  }
}

__global__ void compat_reduce_kernel(int envs, int nb, int which, double vol, double f_base,
                                     const double* __restrict__ part, MovingBufs mb) {
  ::fluidcraft::step2d::pdl_wait();
  __shared__ double sh[33];
  for (int e = 0; e < envs; ++e) {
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
      const double f_tot = f_base + v[1];
      mb.compat_ratio[2 * e + which] = f_tot != 0.0 ? (v[0] / f_tot) : 0.0;
      mb.net_source[2 * e + which] = v[0] * vol;
    }
  }
  __syncthreads();
  ::fluidcraft::step2d::pdl_trigger();
}

__global__ void compat_apply_kernel(Lv l, Geom g, const double* __restrict__ fluid_c, int which,
                                    MovingBufs mb, double* __restrict__ rhs) {
  FLUIDCRAFT_PDL();
  const int i1 = blockIdx.x * baseline::BX + threadIdx.x, i0 = blockIdx.y * baseline::BY + threadIdx.y;
  if (i0 >= l.n0 || i1 >= l.n1) return;
  const int env = blockIdx.z;
  const int64_t off = static_cast<int64_t>(env) * cells_of(l), idx = at(l, i0, i1);
  if (g.live[idx] != 0.0) {
    const double fl = fluid_c ? fluid_c[off + idx] : 1.0;
    rhs[off + idx] = rhs[off + idx] - mb.compat_ratio[2 * env + which] * fl;
  }
}

// Fused compat_apply + cg_init for pressure solve of a deforming body when c.opt.fused is active.
// When rhs == nullptr, computes div(m) directly from (m0, m1) on the fly without touching rhs.
__global__ void __launch_bounds__(256) cg_init_compat_kernel(
    Lv l, Geom g, int has_walls, int periodic0, int periodic1, const int* __restrict__ w_start,
    int win0, int win1, const double* __restrict__ fluid_c, int which, MovingBufs mb, double h,
    double c, const double* __restrict__ m0, const double* __restrict__ m1,
    const double* __restrict__ rhs, const double* __restrict__ x, double* __restrict__ r,
    double* __restrict__ part) {
  FLUIDCRAFT_PDL();
  __shared__ double sh[33];
  const int i1 = blockIdx.x * baseline::BX + threadIdx.x, i0 = blockIdx.y * baseline::BY + threadIdx.y;
  const int env = blockIdx.z;
  const int64_t off = static_cast<int64_t>(env) * cells_of(l);
  const double ratio = *static_cast<const volatile double*>(&mb.compat_ratio[2 * env + which]);
  double bb = 0.0, rr = 0.0;
  if (i0 < l.n0 && i1 < l.n1) {
    const int64_t idx = at(l, i0, i1);
    const int* st = w_start + 4 * env;
    const bool in_win_pad = has_walls ||
                            (fluidcraft::body2d::window_index(i0, st[0] - 1, win0 + 2, l.n0, periodic0) >= 0 &&
                             fluidcraft::body2d::window_index(i1, st[1] - 1, win1 + 2, l.n1, periodic1) >= 0);
    const double* xe = x + off;
    const int a0 = wrapi(i0 + 1, l.n0), b0 = wrapi(i0 - 1, l.n0);
    const int a1 = wrapi(i1 + 1, l.n1), b1 = wrapi(i1 - 1, l.n1);
    const double xc = __ldg(xe + idx);
    const double xm0 = __ldg(xe + at(l, b0, i1));
    const double xp0 = __ldg(xe + at(l, a0, i1));
    const double xm1 = __ldg(xe + at(l, i0, b1));
    const double xp1 = __ldg(xe + at(l, i0, a1));
    if (!in_win_pad) {
      double r_c;
      if (rhs) {
        r_c = __ldg(rhs + off + idx);
      } else {
        const double* ma = m0 + off;
        const double* mb_v = m1 + off;
        const double d0_m = __ldg(ma + at(l, a0, i1)) - __ldg(ma + idx);
        const double d1_m = __ldg(mb_v + at(l, i0, a1)) - __ldg(mb_v + idx);
        r_c = ((0.0 + d0_m) + d1_m) * (1.0 / h);
      }
      const double rhs_v = r_c - ratio;
      const double b = -rhs_v;
      const double kx = (((xc - xm0) + (xc - xp0)) + ((xc - xm1) + (xc - xp1))) / (h * h);
      const double v = b - kx;
      r[off + idx] = v;
      bb = b * b;
      rr = v * v;
    } else {
      const double lv = __ldg(g.live + idx);
      double rhs_v = 0.0;
      if (lv != 0.0) {
        const bool in_win = fluidcraft::body2d::window_index(i0, st[0], win0, l.n0, periodic0) >= 0 &&
                            fluidcraft::body2d::window_index(i1, st[1], win1, l.n1, periodic1) >= 0;
        const double fl = (in_win && fluid_c) ? __ldg(fluid_c + off + idx) : 1.0;
        double r_c;
        if (rhs) {
          r_c = __ldg(rhs + off + idx);
        } else {
          const double* ma = m0 + off;
          const double* mb_v = m1 + off;
          const double d0_m = __ldg(ma + at(l, a0, i1)) - __ldg(ma + idx);
          const double d1_m = __ldg(mb_v + at(l, i0, a1)) - __ldg(mb_v + idx);
          r_c = ((0.0 + d0_m) + d1_m) * (1.0 / h);
          if (in_win && g.sigma) r_c = r_c - __ldg(g.sigma + idx);
        }
        rhs_v = r_c - ratio * fl;
      }
      const double b = -rhs_v;
      const double w0_lo = __ldg(g.w[0] + idx), w0_hi = __ldg(g.w[0] + at(l, a0, i1));
      const double w1_lo = __ldg(g.w[1] + idx), w1_hi = __ldg(g.w[1] + at(l, i0, a1));
      const double d0 = w0_lo * (xc - xm0) + w0_hi * (xc - xp0);
      const double d1 = w1_lo * (xc - xm1) + w1_hi * (xc - xp1);
      const double kx = __ldg(g.dead + idx) ? (c * xc) : ((d0 + d1) / (h * h));
      const double v = lv * (b - kx);
      r[off + idx] = v;
      bb = b * b;
      rr = v * v;
    }
  }
  const int tid = threadIdx.y * baseline::BX + threadIdx.x;
  const int nb = gridDim.x * gridDim.y, blk = blockIdx.y * gridDim.x + blockIdx.x;
  const double t0 = block_sum(bb, sh, tid, 256);
  const double t1 = block_sum(rr, sh, tid, 256);
  if (tid == 0) {
    part[(static_cast<int64_t>(env) * 2 + 0) * nb + blk] = t0;
    part[(static_cast<int64_t>(env) * 2 + 1) * nb + blk] = t1;
  }
}

// ---------------------------------------------------------------- fused stage_mix & project_schur

// Predictor + mixing for a moving body: writes m0, m1 on the whole grid, writes fref
// (f in stage 1, w = 0.5 * (u + v + dt R(v)) in stage 2) on the body window where impulse_schur reads it,
// and optionally writes phi_stage (pressure warm start).
template <int STAGE>
__global__ void __launch_bounds__(256) stage_mix_moving(Lv l, BcDev bc, Geom g, int bounded,
                                                        int has_walls, MomentumCoeffs mk, double dt,
                                                        double two_h, const int* __restrict__ w_start,
                                                        int win0, int win1,
                                                        const double* __restrict__ u0,
                                                        const double* __restrict__ u1,
                                                        const double* __restrict__ v0,
                                                        const double* __restrict__ v1,
                                                        double* __restrict__ m0,
                                                        double* __restrict__ m1,
                                                        double* __restrict__ fref0,
                                                        double* __restrict__ fref1,
                                                        int warm_p, const int* __restrict__ step_k,
                                                        const double* __restrict__ phi,
                                                        const double* __restrict__ phi1,
                                                        double* __restrict__ p1_prev,
                                                        double* __restrict__ p1_prev2,
                                                        double* __restrict__ phi_stage) {
  FLUIDCRAFT_PDL();
  const int i1 = blockIdx.x * 32 + threadIdx.x, i0 = blockIdx.y * 8 + threadIdx.y;
  if (i0 >= l.n0 || i1 >= l.n1) return;
  const int env = blockIdx.z;
  const int64_t off = static_cast<int64_t>(env) * cells_of(l);
  const RawField U{{u0 + off, u1 + off}, l.n1};
  const RawField V = STAGE == 1 ? U : RawField{{v0 + off, v1 + off}, l.n1};
  const int64_t idx = at(l, i0, i1);
  const int* st = w_start + 4 * env;
  const int wx = fluidcraft::body2d::window_index(i0, st[0], win0, l.n0, bc.periodic[0]);
  const int wy = fluidcraft::body2d::window_index(i1, st[1], win1, l.n1, bc.periodic[1]);
  const bool in_win = wx >= 0 && wy >= 0;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const double r = rhs_filled(bc, bounded, V, c, i0, i1, l.n0, l.n1, mk);
    const double uc = U(c, i0, i1);
    const double f = uc + dt * r;
    double mixed = f;
    if ((in_win || has_walls) && __ldg(g.band[c] + idx))
      mixed = fused::mix_band(U, V, mk, dt, two_h, l, c, i0, i1, f, g.body[c], __ldg(g.mu0[c] + idx),
                             __ldg(g.mu1n[c][0] + idx), __ldg(g.mu1n[c][1] + idx));
    double m = mixed;
    double fr = f;
    if (STAGE == 2) {
      const double vc = V(c, i0, i1);
      m = 0.5 * (vc + mixed);
      fr = 0.5 * ((uc + vc) + dt * r);
    }
    (c == 0 ? m0 : m1)[off + idx] = m;
    if (in_win) (c == 0 ? fref0 : fref1)[off + idx] = fr;
  }
  if (phi_stage) {
    const int64_t at_c = off + idx;
    if (STAGE == 1) {
      const bool extrap = warm_p && (*step_k >= 2);
      phi_stage[at_c] = extrap ? (2.0 * p1_prev[at_c] - p1_prev2[at_c]) : phi[at_c];
    } else {
      const bool extrap = warm_p && (*step_k >= 1);
      const double p1 = phi1[at_c];
      const double p1_old = warm_p ? p1_prev[at_c] : 0.0;
      phi_stage[at_c] = extrap ? (0.5 * p1 + 0.5 * (phi[at_c] - p1_old)) : (0.5 * p1);
      if (warm_p) {
        p1_prev2[at_c] = p1_old;
        p1_prev[at_c] = p1;
      }
    }
  }
}

// Fused projection + Schur field update:
//   u_d = (m_d - w_d G_d phi0) + sum_k dv_k (ws_{k,d} - mu0_d G_d phi_k),
//   phi_out = scale_phi * (phi0 + sum_k dv_k phi_k),
//   and when save_phi1 != nullptr (Stage 1), save_phi1 = phi0 + sum_k dv_k phi_k.
__global__ void __launch_bounds__(256) project_schur_kernel(
    Lv l, Geom g, int has_walls, int periodic0, int periodic1, double inv_h,
    const int* __restrict__ w_start, int win0, int win1, const double* __restrict__ m0,
    const double* __restrict__ m1, const double* __restrict__ phi0, const double* __restrict__ pk0,
    const double* __restrict__ pk1, const double* __restrict__ pk2, double pk_scale,
    const double* __restrict__ ws00, const double* __restrict__ ws01,
    const double* __restrict__ ws10, const double* __restrict__ ws11,
    const double* __restrict__ ws20, const double* __restrict__ ws21,
    const double* __restrict__ dv_all, double scale_phi, double* __restrict__ u0,
    double* __restrict__ u1, double* __restrict__ phi_out, double* __restrict__ save_phi1) {
  FLUIDCRAFT_PDL();
  const int i1 = blockIdx.x * 32 + threadIdx.x, i0 = blockIdx.y * 8 + threadIdx.y;
  if (i0 >= l.n0 || i1 >= l.n1) return;
  const int env = blockIdx.z;
  const int64_t cells = cells_of(l);
  const int64_t off = static_cast<int64_t>(env) * cells;
  const int64_t idx = at(l, i0, i1);
  const int64_t at_c = off + idx;
  const int64_t nb0 = off + at(l, wrapi(i0 - 1, l.n0), i1);
  const int64_t nb1 = off + at(l, i0, wrapi(i1 - 1, l.n1));
  const int* st = w_start + 4 * env;
  const bool inside = fluidcraft::body2d::window_index(i0, st[0], win0, l.n0, periodic0) >= 0 &&
                      fluidcraft::body2d::window_index(i1, st[1], win1, l.n1, periodic1) >= 0;
  const bool in_geom = inside || has_walls;
  const double* dv = dv_all + 3 * env;
  const double p0 = __ldg(phi0 + at_c);
  const double p_k[3] = {pk_scale * __ldg(pk0 + at_c), pk_scale * __ldg(pk1 + at_c), pk_scale * __ldg(pk2 + at_c)};
  const double p_nb0[3] = {pk_scale * __ldg(pk0 + nb0), pk_scale * __ldg(pk1 + nb0), pk_scale * __ldg(pk2 + nb0)};
  const double p_nb1[3] = {pk_scale * __ldg(pk0 + nb1), pk_scale * __ldg(pk1 + nb1), pk_scale * __ldg(pk2 + nb1)};
  const double ws0[3] = {inside ? __ldg(ws00 + at_c) : 0.0, inside ? __ldg(ws10 + at_c) : 0.0, inside ? __ldg(ws20 + at_c) : 0.0};
  const double ws1[3] = {inside ? __ldg(ws01 + at_c) : 0.0, inside ? __ldg(ws11 + at_c) : 0.0, inside ? __ldg(ws21 + at_c) : 0.0};

  const double g0 = (p0 - __ldg(phi0 + nb0)) * inv_h;
  const double g1 = (p0 - __ldg(phi0 + nb1)) * inv_h;
  const double w0_c = in_geom ? __ldg(g.w[0] + idx) : 1.0;
  const double w1_c = in_geom ? __ldg(g.w[1] + idx) : 1.0;
  double v0 = __ldg(m0 + at_c) - w0_c * g0;
  double v1 = __ldg(m1 + at_c) - w1_c * g1;
  const double mu0_0 = in_geom ? __ldg(g.mu0[0] + idx) : 1.0;
  const double mu0_1 = in_geom ? __ldg(g.mu0[1] + idx) : 1.0;
  double acc0 = 0.0, acc1 = 0.0;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const double gk0 = (p_k[k] - p_nb0[k]) * inv_h;
    const double gk1 = (p_k[k] - p_nb1[k]) * inv_h;
    acc0 = acc0 + dv[k] * (ws0[k] - mu0_0 * gk0);
    acc1 = acc1 + dv[k] * (ws1[k] - mu0_1 * gk1);
  }
  u0[at_c] = v0 + acc0;
  u1[at_c] = v1 + acc1;
  const double p_new = p0 + (((0.0 + dv[0] * p_k[0]) + dv[1] * p_k[1]) + dv[2] * p_k[2]);
  if (save_phi1) save_phi1[at_c] = 0.5 * p_new;
  phi_out[at_c] = scale_phi * p_new;
}

// ---------------------------------------------------------------- dynamic multigrid hierarchy update

// Update level 0's live, dead, cls, mg_w0, mg_w1, mg_diag0, mg_live0, _idiag0 on the current
// and previous body windows (padded by 1 cell on each side so cells whose upper face enters/leaves
// the window are also refreshed).
template <typename T>
__global__ void update_fine_window_kernel(Lv l, int periodic0, int periodic1, const int* __restrict__ w_start,
                                          const int* __restrict__ w_valid, int win0, int win1, double h,
                                          double cdead, const double* __restrict__ w0,
                                          const double* __restrict__ w1, double* __restrict__ live,
                                          unsigned char* __restrict__ dead, unsigned char* __restrict__ cls,
                                          T* __restrict__ mg_w0, T* __restrict__ mg_w1,
                                          T* __restrict__ mg_diag0, T* __restrict__ mg_live0,
                                          T* __restrict__ idiag0) {
  FLUIDCRAFT_PDL();
  const int pw0 = win0 + 2, pw1 = win1 + 2;
  const int64_t W = static_cast<int64_t>(pw0) * pw1;
  const int64_t f = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (f >= W) return;
  const int kx = static_cast<int>(f / pw1), ky = static_cast<int>(f - static_cast<int64_t>(kx) * pw1);
  const int s0 = w_start[0] - 1, s1 = w_start[1] - 1;
  const int sp0 = w_start[2] - 1, sp1 = w_start[3] - 1;
  const double inv_hh = 1.0 / (h * h);

  auto update_cell = [&](int ix, int iy) {
    const int ixp = wrapi(ix + 1, l.n0), iyp = wrapi(iy + 1, l.n1);
    const int64_t idx = at(l, ix, iy);
    const double w0_lo = __ldg(w0 + idx), w0_hi = __ldg(w0 + at(l, ixp, iy));
    const double w1_lo = __ldg(w1 + idx), w1_hi = __ldg(w1 + at(l, ix, iyp));
    const bool is_dead = (w0_lo == 0.0 && w0_hi == 0.0) && (w1_lo == 0.0 && w1_hi == 0.0);
    const bool is_uni = (w0_lo == 1.0 && w0_hi == 1.0) && (w1_lo == 1.0 && w1_hi == 1.0);
    live[idx] = is_dead ? 0.0 : 1.0;
    dead[idx] = is_dead ? 1 : 0;
    cls[idx] = static_cast<unsigned char>((is_dead ? 1 : 0) | (is_uni ? 2 : 0));
    mg_w0[idx] = static_cast<T>(w0_lo);
    mg_w1[idx] = static_cast<T>(w1_lo);
    const double d0 = is_dead ? cdead : ((w0_lo + w0_hi) + (w1_lo + w1_hi)) * inv_hh;
    const T td = static_cast<T>(d0);
    const T tl = is_dead ? T(0) : T(1);
    mg_diag0[idx] = td;
    mg_live0[idx] = tl;
    if (idiag0) idiag0[idx] = is_dead ? T(0) : T(1) / td;
  };

  const int ix = fluidcraft::body2d::stored_index(s0, kx, l.n0);
  const int iy = fluidcraft::body2d::stored_index(s1, ky, l.n1);
  update_cell(ix, iy);

  if (w_valid[0]) {
    const int jx = fluidcraft::body2d::stored_index(sp0, kx, l.n0);
    const int jy = fluidcraft::body2d::stored_index(sp1, ky, l.n1);
    const bool inside = fluidcraft::body2d::window_index(jx, s0, pw0, l.n0, periodic0) >= 0 &&
                        fluidcraft::body2d::window_index(jy, s1, pw1, l.n1, periodic1) >= 0;
    if (!inside) update_cell(jx, jy);
  }
}

template <typename T>
__global__ void update_fine_full_kernel(Lv l, double h, double cdead, const double* __restrict__ w0,
                                        const double* __restrict__ w1, double* __restrict__ live,
                                        unsigned char* __restrict__ dead, unsigned char* __restrict__ cls,
                                        T* __restrict__ mg_w0, T* __restrict__ mg_w1,
                                        T* __restrict__ mg_diag0, T* __restrict__ mg_live0,
                                        T* __restrict__ idiag0) {
  FLUIDCRAFT_PDL();
  const int64_t cells = cells_of(l);
  const double inv_hh = 1.0 / (h * h);
  for (int64_t idx = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; idx < cells;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int ix = static_cast<int>(idx / l.n1), iy = static_cast<int>(idx - static_cast<int64_t>(ix) * l.n1);
    const int ixp = wrapi(ix + 1, l.n0), iyp = wrapi(iy + 1, l.n1);
    const double w0_lo = __ldg(w0 + idx), w0_hi = __ldg(w0 + at(l, ixp, iy));
    const double w1_lo = __ldg(w1 + idx), w1_hi = __ldg(w1 + at(l, ix, iyp));
    const bool is_dead = (w0_lo == 0.0 && w0_hi == 0.0) && (w1_lo == 0.0 && w1_hi == 0.0);
    const bool is_uni = (w0_lo == 1.0 && w0_hi == 1.0) && (w1_lo == 1.0 && w1_hi == 1.0);
    live[idx] = is_dead ? 0.0 : 1.0;
    dead[idx] = is_dead ? 1 : 0;
    cls[idx] = static_cast<unsigned char>((is_dead ? 1 : 0) | (is_uni ? 2 : 0));
    mg_w0[idx] = static_cast<T>(w0_lo);
    mg_w1[idx] = static_cast<T>(w1_lo);
    const double d0 = is_dead ? cdead : ((w0_lo + w0_hi) + (w1_lo + w1_hi)) * inv_hh;
    const T td = static_cast<T>(d0);
    const T tl = is_dead ? T(0) : T(1);
    mg_diag0[idx] = td;
    mg_live0[idx] = tl;
    if (idiag0) idiag0[idx] = is_dead ? T(0) : T(1) / td;
  }
}

// Interpolation weights w[t][I] = P[2I + t, I] for t in {-1, 0, 1, 2} (multigrid._interp_weights).
__device__ __forceinline__ double interp_w(int t, int I, int nc, int periodic) {
  double v = (t == 0 || t == 1) ? 0.75 : 0.25;
  if (!periodic) {
    if (I == 0) {
      if (t == 0) v += 0.25;
      else if (t == -1) v = 0.0;
    }
    if (I == nc - 1) {
      if (t == 1) v += 0.25;
      else if (t == 2) v = 0.0;
    }
  }
  return v;
}

__device__ __forceinline__ double interp_w_nb(int tp, int I, int big, int nc, int periodic) {
  int I2 = I + big;
  if (periodic) {
    I2 %= nc;
    if (I2 < 0) I2 += nc;
    return interp_w(tp, I2, nc, 1);
  }
  if (I2 < 0 || I2 >= nc) return 0.0;
  return interp_w(tp, I2, nc, 0);
}

__device__ __forceinline__ int fdiv2(int a) {
  return a >= 0 ? (a >> 1) : -(((-a) + 1) >> 1);
}

struct GalerkinWin {
  int coarsen[kMaxLevels][2];
  int full_dir[kMaxLevels][2];
};

__device__ __forceinline__ void coarse_window_starts(const int* w_start, int level,
                                                     const GalerkinWin& gw, int& cs0, int& cs1,
                                                     int& cp0, int& cp1) {
  int s0 = w_start ? w_start[0] : 0;
  int s1 = w_start ? w_start[1] : 0;
  int p0 = w_start ? w_start[2] : 0;
  int p1 = w_start ? w_start[3] : 0;
  for (int l = 0; l < level; ++l) {
    if (gw.full_dir[l][0]) {
      s0 = 0;
      p0 = 0;
    } else if (gw.coarsen[l][0]) {
      s0 = fdiv2(s0) - 3;
      p0 = fdiv2(p0) - 3;
    }
    if (gw.full_dir[l][1]) {
      s1 = 0;
      p1 = 0;
    } else if (gw.coarsen[l][1]) {
      s1 = fdiv2(s1) - 3;
      p1 = fdiv2(p1) - 3;
    }
  }
  cs0 = s0;
  cs1 = s1;
  cp0 = p0;
  cp1 = p1;
}

// Fine 3x3 face stencil at fine cell (i0, j1) for offset (s0, s1) in {-1, 0, 1}^2 (multigrid.face_stencil).
__device__ __forceinline__ double fine_stencil_at(const Lv& fl, const double* w0, const double* w1,
                                                  double inv_hh, int s0, int s1, int i0, int j1) {
  if (s0 != 0 && s1 != 0) return 0.0;
  const int64_t idx = at(fl, i0, j1);
  if (s0 == -1) return -__ldg(w0 + idx) * inv_hh;
  if (s0 == 1) return -__ldg(w0 + at(fl, wrapi(i0 + 1, fl.n0), j1)) * inv_hh;
  if (s1 == -1) return -__ldg(w1 + idx) * inv_hh;
  if (s1 == 1) return -__ldg(w1 + at(fl, i0, wrapi(j1 + 1, fl.n1))) * inv_hh;
  const double c0 = __ldg(w0 + idx) + __ldg(w0 + at(fl, wrapi(i0 + 1, fl.n0), j1));
  const double c1 = __ldg(w1 + idx) + __ldg(w1 + at(fl, i0, wrapi(j1 + 1, fl.n1)));
  return (c0 + c1) * inv_hh;
}

// Pass 0 of Galerkin coarsening from level (level - 1) to `level`: coarsens along axis 0 into `gmid`.
template <bool FROM_FINE>
__global__ void galerkin_pass0_kernel(Lv fl, Lv cl, int level, int c0, int c1, int p0, int cw0,
                                      int rw1, GalerkinWin gw, const int* __restrict__ w_start,
                                      double h, const double* __restrict__ w0,
                                      const double* __restrict__ w1,
                                      const double* __restrict__ gcoef_in,
                                      double* __restrict__ gmid) {
  FLUIDCRAFT_PDL();
  const int64_t total = static_cast<int64_t>(cw0) * rw1;
  const int64_t tid = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (tid >= total) return;
  const int u0 = static_cast<int>(tid / rw1);
  const int u1 = static_cast<int>(tid - static_cast<int64_t>(u0) * rw1);
  int cs0 = 0, cs1 = 0, cp0 = 0, cp1 = 0;
  coarse_window_starts(w_start, level, gw, cs0, cs1, cp0, cp1);
  const int rs1 = gw.full_dir[level - 1][1] ? 0 : (c1 ? (2 * cs1 - 2) : cs1);
  const int I = fluidcraft::body2d::stored_index(cs0, u0, cl.n0);
  const int j1 = fluidcraft::body2d::stored_index(rs1, u1, fl.n1);
  const int64_t mid_stride = static_cast<int64_t>(cw0) * rw1;
  const int64_t mid_idx = static_cast<int64_t>(u0) * rw1 + u1;
  const int64_t fine_cells = cells_of(fl);
  const double inv_hh = 1.0 / (h * h);
  constexpr int R_IN = FROM_FINE ? 1 : 2;
  constexpr int N_S1 = 2 * R_IN + 1;

  for (int s1 = -R_IN; s1 <= R_IN; ++s1) {
    double out[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    bool has[5] = {false, false, false, false, false};
    if (c0) {
      for (int t = -1; t <= 2; ++t) {
        const int i0 = wrapi(2 * I + t, fl.n0);
        const double wt = interp_w(t, I, cl.n0, p0);
        for (int s0 = -R_IN; s0 <= R_IN; ++s0) {
          const double val = FROM_FINE
                                 ? fine_stencil_at(fl, w0, w1, inv_hh, s0, s1, i0, j1)
                                 : __ldg(gcoef_in + ((s0 + 2) * 5 + (s1 + 2)) * fine_cells + at(fl, i0, j1));
          for (int big0 = -2; big0 <= 2; ++big0) {
            const int tp = t + s0 - 2 * big0;
            if (tp < -1 || tp > 2) continue;
            const double fac = wt * interp_w_nb(tp, I, big0, cl.n0, p0);
            if (fac == 0.0) continue;
            const double term = fac * val;
            const int k0 = big0 + 2;
            out[k0] = has[k0] ? out[k0] + term : term;
            has[k0] = true;
          }
        }
      }
    } else {
      for (int k0 = 0; k0 < 5; ++k0) {
        const int s0 = k0 - 2;
        if (s0 >= -R_IN && s0 <= R_IN) {
          out[k0] = FROM_FINE
                        ? fine_stencil_at(fl, w0, w1, inv_hh, s0, s1, I, j1)
                        : __ldg(gcoef_in + ((s0 + 2) * 5 + (s1 + 2)) * fine_cells + at(fl, I, j1));
        }
      }
    }
    for (int k0 = 0; k0 < 5; ++k0) {
      gmid[(k0 * N_S1 + (s1 + R_IN)) * mid_stride + mid_idx] = out[k0];
    }
  }
}

// Pass 1 of Galerkin coarsening from `gmid` to `level`: coarsens along axis 1, divides by 2^(c0+c1),
// writes gcoef_out and the working-precision multigrid arrays, and restores uncovered cells of the
// previous coarse window to `ust`.
template <typename T, bool FROM_FINE>
__global__ void galerkin_pass1_kernel(Lv fl, Lv cl, int level, int c0, int c1, int p0, int p1,
                                      int cw0, int cw1, int rw1, GalerkinWin gw,
                                      const int* __restrict__ w_start,
                                      const int* __restrict__ w_valid,
                                      const double* __restrict__ gmid,
                                      const double* __restrict__ ust_f64,
                                      double* __restrict__ gcoef_out, T* __restrict__ mg_coef,
                                      T* __restrict__ mg_diag, T* __restrict__ mg_live,
                                      T* __restrict__ idiag, unsigned char* __restrict__ mg_uni,
                                      const T* __restrict__ mg_ust) {
  FLUIDCRAFT_PDL();
  const int64_t total = static_cast<int64_t>(cw0) * cw1;
  const int64_t tid = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (tid >= total) return;
  const int u0 = static_cast<int>(tid / cw1);
  const int u1 = static_cast<int>(tid - static_cast<int64_t>(u0) * cw1);
  int cs0 = 0, cs1 = 0, cp0 = 0, cp1 = 0;
  coarse_window_starts(w_start, level, gw, cs0, cs1, cp0, cp1);
  const int I = fluidcraft::body2d::stored_index(cs0, u0, cl.n0);
  const int J = fluidcraft::body2d::stored_index(cs1, u1, cl.n1);
  const int64_t mid_stride = static_cast<int64_t>(cw0) * rw1;
  const bool full1 = gw.full_dir[level - 1][1] != 0;
  const int64_t n_cells = cells_of(cl);
  const int64_t idx = at(cl, I, J);
  const double inv_scale = 1.0 / static_cast<double>(1 << (c0 + c1));
  constexpr int R_IN = FROM_FINE ? 1 : 2;
  constexpr int N_S1 = 2 * R_IN + 1;

  bool all_uni = (mg_ust != nullptr);
  double diag_f64 = 0.0;
  for (int k0 = 0; k0 < 5; ++k0) {
    double out[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    bool has[5] = {false, false, false, false, false};
    if (c1) {
      for (int t = -1; t <= 2; ++t) {
        const int u1_mid = full1 ? wrapi(2 * J + t, fl.n1) : (2 * u1 + t + 2);
        const double wt = interp_w(t, J, cl.n1, p1);
        const int64_t mid_idx = static_cast<int64_t>(u0) * rw1 + u1_mid;
        for (int s1 = -R_IN; s1 <= R_IN; ++s1) {
          const double val = __ldg(gmid + (k0 * N_S1 + (s1 + R_IN)) * mid_stride + mid_idx);
          for (int big1 = -2; big1 <= 2; ++big1) {
            const int tp = t + s1 - 2 * big1;
            if (tp < -1 || tp > 2) continue;
            const double fac = wt * interp_w_nb(tp, J, big1, cl.n1, p1);
            if (fac == 0.0) continue;
            const double term = fac * val;
            const int k1 = big1 + 2;
            out[k1] = has[k1] ? out[k1] + term : term;
            has[k1] = true;
          }
        }
      }
    } else {
      const int u1_mid = full1 ? J : u1;
      const int64_t mid_idx = static_cast<int64_t>(u0) * rw1 + u1_mid;
      for (int k1 = 0; k1 < 5; ++k1) {
        const int s1 = k1 - 2;
        if (s1 >= -R_IN && s1 <= R_IN) {
          out[k1] = __ldg(gmid + (k0 * N_S1 + (s1 + R_IN)) * mid_stride + mid_idx);
        }
      }
    }
    for (int k1 = 0; k1 < 5; ++k1) {
      const int kk = k0 * 5 + k1;
      const double v = out[k1] * inv_scale;
      const T tv = static_cast<T>(v);
      if (gcoef_out) gcoef_out[kk * n_cells + idx] = v;
      mg_coef[kk * n_cells + idx] = tv;
      if (kk == 12) diag_f64 = v;
      if (all_uni && tv != mg_ust[kk]) all_uni = false;
    }
  }
  const bool live_b = diag_f64 > 0.0;
  const T td = static_cast<T>(live_b ? diag_f64 : 1.0);
  const T tl = live_b ? T(1) : T(0);
  mg_diag[idx] = td;
  mg_live[idx] = tl;
  if (idiag) idiag[idx] = live_b ? T(1) / td : T(0);
  if (mg_uni) mg_uni[idx] = all_uni ? 1 : 0;

  // Restore uncovered cells of the previous coarse window to the uniform stencil.
  const bool windowed = !(gw.full_dir[level - 1][0] && gw.full_dir[level - 1][1]);
  if (windowed && w_valid && w_valid[0] && ust_f64 && (cs0 != cp0 || cs1 != cp1)) {
    const int Ip = fluidcraft::body2d::stored_index(cp0, u0, cl.n0);
    const int Jp = fluidcraft::body2d::stored_index(cp1, u1, cl.n1);
    const bool in0 = gw.full_dir[level - 1][0] ||
                     fluidcraft::body2d::window_index(Ip, cs0, cw0, cl.n0, p0) >= 0;
    const bool in1 = gw.full_dir[level - 1][1] ||
                     fluidcraft::body2d::window_index(Jp, cs1, cw1, cl.n1, p1) >= 0;
    if (!(in0 && in1)) {
      const int64_t idx_p = at(cl, Ip, Jp);
      for (int kk = 0; kk < 25; ++kk) {
        const double uv = ust_f64[kk];
        if (gcoef_out) gcoef_out[kk * n_cells + idx_p] = uv;
        mg_coef[kk * n_cells + idx_p] = static_cast<T>(uv);
      }
      const double ud = ust_f64[12];
      const bool ulive = ud > 0.0;
      const T utd = static_cast<T>(ulive ? ud : 1.0);
      mg_diag[idx_p] = utd;
      mg_live[idx_p] = ulive ? T(1) : T(0);
      if (idiag) idiag[idx_p] = ulive ? T(1) / utd : T(0);
      if (mg_uni) mg_uni[idx_p] = 1;
    }
  }
}

template <typename T>
__global__ void init_uniform_stencil_kernel(int64_t n_cells, int has_walls, const double* __restrict__ gcoef,
                                            double* __restrict__ ust_f64, T* __restrict__ mg_ust,
                                            unsigned char* __restrict__ mg_uni) {
  FLUIDCRAFT_PDL();
  const int64_t tid = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (tid < 25) {
    const double v = gcoef[tid * n_cells];
    if (ust_f64) ust_f64[tid] = v;
    if (mg_ust) mg_ust[tid] = static_cast<T>(v);
  }
  if (mg_uni) {
    const unsigned char flag = has_walls ? 0 : 1;
    for (int64_t i = tid; i < n_cells; i += static_cast<int64_t>(gridDim.x) * blockDim.x)
      mg_uni[i] = flag;
  }
}

// Coarsest-level dense matrix and deflated generalized inverse (multigrid.dense_matrix,
// multigrid.deflated_inverse): one block of 256 threads.
template <typename T>
__global__ void __launch_bounds__(256) deflated_inverse_kernel(Lv cl, const double* __restrict__ gcoef,
                                                               double* __restrict__ work,
                                                               T* __restrict__ mg_inv,
                                                               T* __restrict__ mg_null) {
  FLUIDCRAFT_PDL();
  __shared__ double sh[256];
  const int S = static_cast<int>(cells_of(cl));
  const int S2 = S * S;
  double* A = work;
  double* M = A + S2;
  double* G = M + S2;
  double* d0 = G + S2;
  double* lvec = d0 + S;
  double* null_v = lvec + S;
  const int tid = threadIdx.x;

  // 1. Build dense_matrix(gcoef): mt[j, i] = K[i, j], A = 0.5 * (mt + mt^T).
  for (int ij = tid; ij < S2; ij += blockDim.x) {
    const int i = ij / S, j = ij - i * S;
    const int i0 = i / cl.n1, i1 = i - i0 * cl.n1;
    const int j0 = j / cl.n1, j1 = j - j0 * cl.n1;
    double mt_ji = 0.0, mt_ij = 0.0;
    for (int o0 = -2; o0 <= 2; ++o0) {
      const bool m0_ji = (wrapi(i0 + o0, cl.n0) == j0);
      const bool m0_ij = (wrapi(j0 + o0, cl.n0) == i0);
      for (int o1 = -2; o1 <= 2; ++o1) {
        const int kk = (o0 + 2) * 5 + (o1 + 2);
        if (m0_ji && wrapi(i1 + o1, cl.n1) == j1) mt_ji += gcoef[kk * S + i];
        if (m0_ij && wrapi(j1 + o1, cl.n1) == i1) mt_ij += gcoef[kk * S + j];
      }
    }
    A[ij] = 0.5 * (mt_ji + mt_ij);
    M[ij] = (i == j) ? 1.0 : 0.0;
    G[ij] = 0.0;
  }
  __syncthreads();

  // 2. Null vector (constant on live cells) and diagonal shift.
  double lsum = 0.0;
  for (int i = tid; i < S; i += blockDim.x) {
    const double lv = gcoef[12 * S + i] > 0.0 ? 1.0 : 0.0;
    null_v[i] = lv;
    lsum += lv * lv;
  }
  sh[tid] = lsum;
  __syncthreads();
  for (int half = 128; half >= 1; half >>= 1) {
    if (tid < half) sh[tid] += sh[tid + half];
    __syncthreads();
  }
  const double norm = sqrt(sh[0]);
  const double inv_norm = norm > 0.0 ? (1.0 / norm) : 1.0;
  double dmax = 0.0;
  for (int i = tid; i < S; i += blockDim.x) {
    null_v[i] *= inv_norm;
    dmax = fmax(dmax, A[i * S + i]);
  }
  __syncthreads();
  sh[tid] = dmax;
  __syncthreads();
  for (int half = 128; half >= 1; half >>= 1) {
    if (tid < half) sh[tid] = fmax(sh[tid], sh[tid + half]);
    __syncthreads();
  }
  const double shift = sh[0];
  for (int ij = tid; ij < S2; ij += blockDim.x) {
    const int i = ij / S, j = ij - i * S;
    A[ij] += shift * (null_v[i] * null_v[j]);
  }
  __syncthreads();
  for (int i = tid; i < S; i += blockDim.x) d0[i] = A[i * S + i];
  __syncthreads();

  // 3. Elimination without pivoting (multigrid.generalized_inverse, rtol = 1e-10).
  for (int k = 0; k < S; ++k) {
    const double p = A[k * S + k];
    const bool ok = p > 1e-10 * d0[k];
    const double safe = ok ? p : 1.0;
    const double p_use = ok ? p : 0.0;
    const double inv_safe = ok ? (1.0 / safe) : 0.0;
    for (int i = tid; i < S; i += blockDim.x) {
      lvec[i] = ok ? (A[i * S + k] / safe) : 0.0;
    }
    __syncthreads();
    for (int ij = tid; ij < S2; ij += blockDim.x) {
      const int i = ij / S, j = ij - i * S;
      A[ij] -= p_use * (lvec[i] * lvec[j]);
      G[ij] += inv_safe * (M[k * S + i] * M[k * S + j]);
    }
    __syncthreads();
    for (int ij = tid; ij < S2; ij += blockDim.x) {
      const int i = ij / S, j = ij - i * S;
      if (i != k) M[ij] -= lvec[i] * M[k * S + j];
    }
    __syncthreads();
  }

  for (int ij = tid; ij < S2; ij += blockDim.x) mg_inv[ij] = static_cast<T>(G[ij]);
  for (int i = tid; i < S; i += blockDim.x) mg_null[i] = static_cast<T>(null_v[i]);
}

// ---------------------------------------------------------------- following window

// The seams of a following window (fluidcraft.ref.fringe.Fringe) in device terms.
struct FringeDev {
  int on[2];
  double ahead[2], half[2], per[2];
  double rate;
  int reset;
};

// fluidcraft.ref.fringe.make_mask applied to the velocity at the start of a step: component d on its faces is
// multiplied by exp(-rate sum_e cos^2(pi xi_e / 2)), xi_e = |x_e - (xc_e + ahead_e)|_periodic / half_e, over
// the directions with a seam and xi_e < 1 (reset: by zero where some xi_e < 1). xc is the centre of each
// environment at the start of the step. The operations follow the reference's order.
__global__ void __launch_bounds__(256) fringe_kernel(Lv l, double h, FringeDev F, const double* __restrict__ xc,
                                                     double* __restrict__ u0, double* __restrict__ u1) {
  FLUIDCRAFT_PDL();
  const int i1 = blockIdx.x * 32 + threadIdx.x, i0 = blockIdx.y * 8 + threadIdx.y;
  if (i0 >= l.n0 || i1 >= l.n1) return;
  const int env = blockIdx.z;
  const int64_t i = static_cast<int64_t>(env) * cells_of(l) + at(l, i0, i1);
  const int idx[2] = {i0, i1};
  const double half_pi = 0.5 * 3.141592653589793238462643383279502884;
  double* const u[2] = {u0, u1};
  for (int d = 0; d < 2; ++d) {
    double total = 0.0;
    bool inside = false;
    for (int e = 0; e < 2; ++e) {
      if (!F.on[e]) continue;
      const double off = e == d ? 0.0 : 0.5;
      double r = (idx[e] + off) * h - (xc[2 * env + e] + F.ahead[e]);
      r = r - F.per[e] * rint(r / F.per[e]);
      const double xi = fabs(r) / F.half[e];
      if (xi < 1.0) {
        const double c = cos(half_pi * xi);
        total = total + c * c;
        inside = true;
      }
    }
    if (!inside) continue;
    const double m = F.reset ? 0.0 : exp(-F.rate * total);
    u[d][i] = u[d][i] * m;
  }
}

}  // namespace fluidcraft::step2d::moving
