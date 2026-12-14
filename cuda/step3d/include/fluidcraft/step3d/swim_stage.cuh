// Stage kernels of swimmers on the 3D core (S2 and S3 of C6c): the Poisson weights of the
// window, the mixing on the window, the projection's right-hand side made compatible on the periodic grid and the CG
// start, the influence functions' right-hand sides, the Schur sums, the Schur update of the projection, the
// following window, the work of each body (power), in the core's axis order (axis d is the
// reference direction d, sums over directions in the order x, y, z). The including file includes the core's
// flow.cuh inside a namespace of its own and names it kern3, poisson3d's operator.cuh as kop.

#pragma once

#include "fluidcraft/step3d/swim.cuh"  // the including file defines kern3 (flow.cuh) and kop (poisson3d's operator.cuh)

namespace fluidcraft::step3d::swim {

using kern3::Geo;
using kern3::In3;
using kern3::Nb;
using kern3::Out3;
using kern3::Weights;
using kern3::comp_of;
using kern3::neighbours;
using kern3::rhs_any;
using kern3::wrapi;
using kern3::BX;
using kern3::BY;
using kern3::BT;

// Mode j masked to the faces its body owns (outside the window: none). One body: the mode itself.
__device__ __forceinline__ double mode_own(const Modes& M, const Win& W, const Imm& I, int j, int d, int i0, int i1,
                                           int i2) {
  const double v = mode_val(M, j, d, i0, i1, i2);
  if (M.nb == 1) return v;
  const int loc = win_loc(W, i0, i1, i2);
  if (loc < 0 || static_cast<int>(I.own[d * W.cells + loc]) != j / M.mb) return 0.0;
  return v;
}

// The body velocity sum_k q_k e_k + (u_def - sum_k c_k e_k) over the owner's modes (m = 0: u_def).
struct BodyVel {
  int m;
  double q[kMaxAll];
  double c[kMaxAll];
};

__device__ __forceinline__ double body_at(const Win& W, const Imm& I, const Modes& M, const BodyVel& B, int d, int i0,
                                          int i1, int i2) {
  const int loc = win_loc(W, i0, i1, i2);
  const double ud = loc < 0 ? 0.0 : I.udef[d * W.cells + loc];
  if (B.m == 0) return ud;
  double bq = 0.0, cc = 0.0;
  if (loc >= 0) {
    const int o = M.nb == 1 ? 0 : static_cast<int>(I.own[d * W.cells + loc]);
    for (int k = o * M.mb; k < (o + 1) * M.mb; ++k) {
      const double e = mode_val(M, k, d, i0, i1, i2);
      bq = bq + B.q[k] * e;
      cc = cc + B.c[k] * e;
    }
  } else if (M.nb == 1) {
    for (int k = 0; k < B.m; ++k) {
      const double e = mode_val(M, k, d, i0, i1, i2);
      bq = bq + B.q[k] * e;
      cc = cc + B.c[k] * e;
    }
  }
  return bq + (ud - cc);
}

// The momentum-free deformation velocity of body b on the d-face of a cell (u_def - sum_k c_k e_k over b's modes),
// zero on faces b does not own or outside the window (the power).
__device__ __forceinline__ double udef_free_at(const Win& W, const Imm& I, const Modes& M, const BodyVel& B, int d,
                                               int i0, int i1, int i2, int b) {
  const int loc = win_loc(W, i0, i1, i2);
  if (loc < 0) return 0.0;
  if (M.nb > 1 && static_cast<int>(I.own[d * W.cells + loc]) != b) return 0.0;
  double cc = 0.0;
  for (int k = b * M.mb; k < (b + 1) * M.mb; ++k) cc = cc + B.c[k] * mode_val(M, k, d, i0, i1, i2);
  return I.udef[d * W.cells + loc] - cc;
}

// coef * mix(0, body = e_k) on the d-face of a cell.
__device__ __forceinline__ double wk_at(const Win& W, const Imm& I, const Modes& M, int k, double coef, double two_h,
                                        int d, int i0, int i1, int i2) {
  const int loc = win_loc(W, i0, i1, i2);
  if (loc < 0) return 0.0;
  const double mu0 = I.mu0[d * W.cells + loc];
  double m1[3];
  for (int e = 0; e < 3; ++e) m1[e] = I.mu1n[(static_cast<int64_t>(d) * 3 + e) * W.cells + loc];
  if (mu0 == 1.0 && m1[0] == 0.0 && m1[1] == 0.0 && m1[2] == 0.0) return 0.0;
  const double ec = mode_own(M, W, I, k, d, i0, i1, i2);
  double t[3] = {0.0, 0.0, 0.0};
  for (int e = 0; e < 3; ++e) {
    if (m1[e] != 0.0) {
      const double gp = -mode_own(M, W, I, k, d, wrapi(i0 + (e == 0), M.n[0]), wrapi(i1 + (e == 1), M.n[1]),
                                  wrapi(i2 + (e == 2), M.n[2]));
      const double gm = -mode_own(M, W, I, k, d, wrapi(i0 - (e == 0), M.n[0]), wrapi(i1 - (e == 1), M.n[1]),
                                  wrapi(i2 - (e == 2), M.n[2]));
      t[e] = m1[e] * (gp - gm);
    }
  }
  const double ddn = ((t[0] + t[1]) + t[2]) / two_h;
  return coef * ((mu0 * 0.0 + (1.0 - mu0) * ec) + ddn);
}

// ---------------------------------------------------------------- Poisson weights of the window

// Weights w_d = mu0 on the window's faces (mu0 = null: 1, the previous window cleared); periodic grid, no face weights.
__global__ void __launch_bounds__(256) weights_window(const Win* Wd, const double* __restrict__ mu0, double* w0,
                                                      double* w1, double* w2) {
  const Win& W = *Wd;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= W.cells) return;
  int k0, k1, k2;
  win_cell(W, c, k0, k1, k2);
  const int64_t gi = (static_cast<int64_t>(wrapn(W.s[0] + k0, W.n[0])) * W.n[1] + wrapn(W.s[1] + k1, W.n[1])) * W.n[2] +
                     wrapn(W.s[2] + k2, W.n[2]);
  w0[gi] = mu0 ? mu0[c] : 1.0;
  w1[gi] = mu0 ? mu0[W.cells + c] : 1.0;
  w2[gi] = mu0 ? mu0[2 * W.cells + c] : 1.0;
}

// ---------------------------------------------------------------- mixing on the window

// bdim.mix on the window's faces (stage.cuh mix_window): stage 1 mixes f (the candidate), stage 2 recomputes the
// unaveraged candidate f_in = u + dt R(u1) and averages, mixed = (u1 + mix(f_in)) / 2; faces where the mixing is the
// identity keep F. Mixed values to mw ([3][cells]); per mode j and direction d the impulse sums of mixed - reference;
// with power, rows 3 m + 3 b + d: the owner's free u_def times (mixed - reference), the deformation part of body b's
// mixing work.
template <int Stage>
__global__ void __launch_bounds__(256) mix_window(const Geo g, const Win* Wd, const Imm I, const Modes* Md,
                                                  const BodyVel* Bd, const In3 F, const In3 adv, const In3 base,
                                                  double dt, double* __restrict__ mw, double* __restrict__ part,
                                                  int nblk, int power = 0) {
  const Win& W = *Wd;
  const Modes& M = *Md;
  const BodyVel& B = *Bd;
  __shared__ double sh[32];
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int mb = M.mb;
  double acc[kMaxModes][3];
  int ob[3] = {0, 0, 0};
  double au[3] = {0.0, 0.0, 0.0};
  for (int j = 0; j < kMaxModes; ++j)
    for (int d = 0; d < 3; ++d) acc[j][d] = 0.0;
  if (c < W.cells) {
    int k0, k1, k2;
    win_cell(W, c, k0, k1, k2);
    const int i0 = wrapi(W.s[0] + k0, g.n0), i1 = wrapi(W.s[1] + k1, g.n1), i2 = wrapi(W.s[2] + k2, g.n2);
    const int64_t gi = (static_cast<int64_t>(i0) * g.n1 + i1) * g.n2 + i2;
    for (int d = 0; d < 3; ++d) {
      const double mu0 = I.mu0[d * W.cells + c];
      double m1[3];
      for (int e = 0; e < 3; ++e) m1[e] = I.mu1n[(static_cast<int64_t>(d) * 3 + e) * W.cells + c];
      const bool any1 = m1[0] != 0.0 || m1[1] != 0.0 || m1[2] != 0.0;
      const double keep = comp_of(F, d)[gi];
      if (mu0 == 1.0 && !any1) {
        mw[d * W.cells + c] = keep;
        continue;
      }
      auto fval = [&](int a0, int a1, int a2) {
        if (Stage == 1) return comp_of(F, d)[(static_cast<int64_t>(a0) * g.n1 + a1) * g.n2 + a2];
        const Nb o = neighbours(g, a0, a1, a2);
        return fma(dt, rhs_any(d, g, adv, o), comp_of(base, d)[o.c]);
      };
      double fc, ref;
      if (Stage == 1) {
        fc = keep;
        ref = keep;
      } else {
        const Nb o = neighbours(g, i0, i1, i2);
        const double r1 = rhs_any(d, g, adv, o);
        const double un = comp_of(base, d)[o.c], u1 = comp_of(adv, d)[o.c];
        fc = fma(dt, r1, un);
        ref = 0.5 * fma(dt, r1, un + u1);
      }
      const double bc = body_at(W, I, M, B, d, i0, i1, i2);
      double t[3] = {0.0, 0.0, 0.0};
      for (int e = 0; e < 3; ++e) {
        if (m1[e] != 0.0) {
          const int p0 = e == 0 ? wrapi(i0 + 1, g.n0) : i0, q0 = e == 0 ? wrapi(i0 - 1, g.n0) : i0;
          const int p1 = e == 1 ? wrapi(i1 + 1, g.n1) : i1, q1 = e == 1 ? wrapi(i1 - 1, g.n1) : i1;
          const int p2 = e == 2 ? wrapi(i2 + 1, g.n2) : i2, q2 = e == 2 ? wrapi(i2 - 1, g.n2) : i2;
          const double gp = fval(p0, p1, p2) - body_at(W, I, M, B, d, p0, p1, p2);
          const double gm = fval(q0, q1, q2) - body_at(W, I, M, B, d, q0, q1, q2);
          t[e] = m1[e] * (gp - gm);
        }
      }
      const double ddn = ((t[0] + t[1]) + t[2]) / g.two_h;
      double v = (mu0 * fc + (1.0 - mu0) * bc) + ddn;
      if (Stage == 2) v = 0.5 * (comp_of(adv, d)[gi] + v);
      mw[d * W.cells + c] = v;
      const double diff = v - ref;
      const int o = M.nb == 1 ? 0 : static_cast<int>(I.own[d * W.cells + c]);
      ob[d] = o;
      for (int j = 0; j < mb; ++j) acc[j][d] = mode_val(M, o * mb + j, d, i0, i1, i2) * diff;
      if (power) au[d] = udef_free_at(W, I, M, B, d, i0, i1, i2, o) * diff;
    }
  }
  for (int j = 0; j < M.m; ++j)
    for (int d = 0; d < 3; ++d) {
      const int b = j / mb;
      const double tsum = kern3::block_sum(ob[d] == b ? acc[j - b * mb][d] : 0.0, sh);
      if (threadIdx.x == 0) part[(j * 3 + d) * nblk + blockIdx.x] = tsum;
    }
  if (power)
    for (int b = 0; b < M.nb; ++b)
      for (int d = 0; d < 3; ++d) {
        const double tsum = kern3::block_sum(ob[d] == b ? au[d] : 0.0, sh);
        if (threadIdx.x == 0) part[(3 * M.m + b * 3 + d) * nblk + blockIdx.x] = tsum;
      }
}

__global__ void __launch_bounds__(256) copy_window(const Win* Wd, const double* __restrict__ mw, const Out3 F) {
  const Win& W = *Wd;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= W.cells) return;
  int k0, k1, k2;
  win_cell(W, c, k0, k1, k2);
  const int64_t gi = (static_cast<int64_t>(wrapn(W.s[0] + k0, W.n[0])) * W.n[1] + wrapn(W.s[1] + k1, W.n[1])) * W.n[2] +
                     wrapn(W.s[2] + k2, W.n[2]);
  F.c0[gi] = mw[c];
  F.c1[gi] = mw[W.cells + c];
  F.c2[gi] = mw[2 * W.cells + c];
}

// ---------------------------------------------------------------- the projection's right-hand side

// rhs0 = D f - sigma on the live cells (0 on dead cells), the divergence summed x, y, z; partial sums of rhs0.
__global__ void __launch_bounds__(BT) div_rhs(const Geo g, const Win* Wd, const In3 f, const double* __restrict__ sigma,
                                              const unsigned char* __restrict__ dead, double* __restrict__ rhs,
                                              double* __restrict__ part) {
  const Win& W = *Wd;
  __shared__ double sh[32];
  const int i2 = blockIdx.x * BX + threadIdx.x, i1 = blockIdx.y * BY + threadIdx.y;
  const int a0 = blockIdx.z * g.lz;
  double acc = 0.0;
  for (int i0 = a0; i0 < a0 + g.lz; ++i0) {
    const Nb o = neighbours(g, i0, i1, i2);
    double v = 0.0;
    if (!dead[o.c]) {
      const double d0 = f.c0[o.zp] - f.c0[o.c];  // axis 0 (x)
      const double d1 = f.c1[o.yp] - f.c1[o.c];
      const double d2 = f.c2[o.xp] - f.c2[o.c];  // axis 2 (z)
      const int loc = win_loc(W, i0, i1, i2);
      v = ((d0 + d1) + d2) / g.h - (loc < 0 ? 0.0 : sigma[loc]);
    }
    rhs[o.c] = v;
    acc += v;
  }
  const int b = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  const double t = kern3::block_sum(acc, sh);
  if (threadIdx.x == 0 && threadIdx.y == 0) part[b] = t;
}

__device__ __forceinline__ double apply_k(const Geo& g, const Weights& w, const Nb& o, int a0, int tile,
                                          const double* __restrict__ xs, double scale, double& xc) {
  xc = scale * xs[o.c];
  const double zm = scale * xs[o.zm], zp = scale * xs[o.zp];
  const double ym = scale * xs[o.ym], yp = scale * xs[o.yp];
  const double xm = scale * xs[o.xm], xp = scale * xs[o.xp];
  if (w.uflag[a0 * g.ntiles + tile]) return kop::apply_unit(g.diagu, g.ih2, xc, zm, zp, ym, yp, xm, xp);
  const kop::Faces<double> fw{w.w0[o.c], w.w0[o.zp], w.w1[o.c], w.w1[o.yp], w.w2[o.c], w.w2[o.xp]};
  const bool dead = w.dead[o.c] != 0;
  return kop::apply_weighted(fw, dead, g.diagu, g.ih2, xc, zm, zp, ym, yp, xm, xp);
}

// The compatible right-hand side rhs0 - spread fluid on the live cells (fluid = mu0 at the centre inside the window, 1
// outside), the CG start xd = scale xs, r = b - K xd with b = -rhs, partial sums of b.b and r.r.
__global__ void __launch_bounds__(BT) cg_init_m(const Geo g, const Win* Wd, const double* __restrict__ rhs0,
                                                const double* spreadd, const double* __restrict__ fluidc,
                                                const double* __restrict__ xs, double scale, double* __restrict__ xd,
                                                double* __restrict__ r, const Weights w, double* __restrict__ part_bb,
                                                double* __restrict__ part_rr) {
  const Win& W = *Wd;
  const double spread = *spreadd;
  __shared__ double sh[32];
  const int i2 = blockIdx.x * BX + threadIdx.x, i1 = blockIdx.y * BY + threadIdx.y;
  const int a0 = blockIdx.z * g.lz;
  const int tile = ((blockIdx.y * BY) / 32) * g.ntx + (blockIdx.x * BX) / 32;
  double abb = 0.0, arr = 0.0;
  for (int i0 = a0; i0 < a0 + g.lz; ++i0) {
    const Nb o = neighbours(g, i0, i1, i2);
    double rhs = 0.0;
    if (!w.dead[o.c]) {
      const int loc = win_loc(W, i0, i1, i2);
      const double fl = loc < 0 ? 1.0 : fluidc[loc];
      rhs = rhs0[o.c] - spread * fl;
    }
    double xc;
    const double kx = apply_k(g, w, o, i0, tile, xs, scale, xc);
    const double rv = -rhs - kx;
    xd[o.c] = xc;
    r[o.c] = rv;
    abb = fma(rhs, rhs, abb);
    arr = fma(rv, rv, arr);
  }
  const int b = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  const double tb = kern3::block_sum(abb, sh);
  const double tr = kern3::block_sum(arr, sh);
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    part_bb[b] = tb;
    part_rr[b] = tr;
  }
}

// Sum over the live window cells of mu0 at the centre (the cells outside the window count 1 each).
__global__ void __launch_bounds__(256) fluid_sum(const Win* Wd, const double* __restrict__ fluidc,
                                                 const unsigned char* __restrict__ dead, double* __restrict__ part) {
  const Win& W = *Wd;
  __shared__ double sh[32];
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  double v = 0.0;
  if (c < W.cells) {
    int k0, k1, k2;
    win_cell(W, c, k0, k1, k2);
    const int64_t gi = (static_cast<int64_t>(wrapn(W.s[0] + k0, W.n[0])) * W.n[1] + wrapn(W.s[1] + k1, W.n[1])) *
                           W.n[2] +
                       wrapn(W.s[2] + k2, W.n[2]);
    v = dead[gi] ? 0.0 : fluidc[c];
  }
  const double t = kern3::block_sum(v, sh);
  if (threadIdx.x == 0) part[blockIdx.x] = t;
}

// ---------------------------------------------------------------- influence functions (S3)

// rhs_k = D w_k on the live cells of the window, the divergence summed x, y, z.
__device__ __forceinline__ double inf_rhs_at(const Geo& g, const Win& W, const Imm& I, const Modes& M, int k,
                                             double coef, int i0, int i1, int i2) {
  if (win_loc(W, i0, i1, i2) < 0) return 0.0;
  const int p0 = wrapi(i0 + 1, g.n0), p1 = wrapi(i1 + 1, g.n1), p2 = wrapi(i2 + 1, g.n2);
  const double d0 = wk_at(W, I, M, k, coef, g.two_h, 0, p0, i1, i2) - wk_at(W, I, M, k, coef, g.two_h, 0, i0, i1, i2);
  const double d1 = wk_at(W, I, M, k, coef, g.two_h, 1, i0, p1, i2) - wk_at(W, I, M, k, coef, g.two_h, 1, i0, i1, i2);
  const double d2 = wk_at(W, I, M, k, coef, g.two_h, 2, i0, i1, p2) - wk_at(W, I, M, k, coef, g.two_h, 2, i0, i1, i2);
  return ((d0 + d1) + d2) / g.h;
}

// The CG start of influence function k (stage.cuh inf_init): xscale = 0 from zero, else r = b - K (xscale p).
__global__ void __launch_bounds__(BT) inf_init(const Geo g, const Win* Wd, const Imm I, const Modes* Md, int k,
                                               double coef, double xscale, double* __restrict__ p,
                                               double* __restrict__ r, const Weights w, double* __restrict__ part_bb,
                                               double* __restrict__ part_rr) {
  const Win& W = *Wd;
  const Modes& M = *Md;
  __shared__ double sh[32];
  const int i2 = blockIdx.x * BX + threadIdx.x, i1 = blockIdx.y * BY + threadIdx.y;
  const int a0 = blockIdx.z * g.lz;
  const int tile = ((blockIdx.y * BY) / 32) * g.ntx + (blockIdx.x * BX) / 32;
  double abb = 0.0, arr = 0.0;
  for (int i0 = a0; i0 < a0 + g.lz; ++i0) {
    const Nb o = neighbours(g, i0, i1, i2);
    const double rhs = w.dead[o.c] ? 0.0 : inf_rhs_at(g, W, I, M, k, coef, i0, i1, i2);
    double rv;
    if (xscale == 0.0) {
      rv = -rhs;
      p[o.c] = 0.0;
    } else {
      double xc;
      const double kx = apply_k(g, w, o, i0, tile, p, xscale, xc);
      rv = -rhs - kx;
    }
    r[o.c] = rv;
    abb = fma(rhs, rhs, abb);
    arr = fma(rv, rv, arr);
  }
  const int b = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  const double tb = kern3::block_sum(abb, sh);
  const double tr = kern3::block_sum(arr, sh);
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    part_bb[b] = tb;
    part_rr[b] = tr;
  }
}

template <typename T>
__global__ void add_cycle(int64_t n, double xscale, const T* __restrict__ z, double* __restrict__ p) {
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    p[i] = xscale * p[i] + static_cast<double>(z[i]);
}

struct Phis {
  const double* x;
  const double* p[kMaxAll];
};

struct Dv {
  int m;
  double v[kMaxAll];
};

// The Schur sums (stage.cuh schur_sums, several bodies): part[j] = sum x div_j and part[m + j m + k] = sum p_k div_j
// over the cells body b(j) owns, part[m + m m + ((b mb + j) mb + k) 3 + d] = sum e_j,d w_k,d over the faces of body b.
// With power, from base = m + m m + 3 nb mb mb: <(1 - mu0) u_def, G x> per body (nb rows), <(1 - mu0) u_def, G p_k>
// (nb m), u_def w_k (3 nb mb): the pressure work of the deformation, localized to the band as the rigid modes' impulse
// <D(mu0 e), x> = <(1 - mu0) e, G x> is for a divergence-free e.
__global__ void __launch_bounds__(256) schur_sums(const Geo g, const Win* Wd, const Imm I, const Modes* Md,
                                                  double coef, const Phis P, double* __restrict__ part, int nblk,
                                                  const BodyVel* Bd = nullptr, int power = 0) {
  const Win& W = *Wd;
  const Modes& M = *Md;
  __shared__ double sh[32];
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = M.m, nbd = M.nb, mb = M.mb;
  double wu[3] = {0.0, 0.0, 0.0}, gx[3] = {0.0, 0.0, 0.0}, ufw[kMaxModes][3];
  int64_t gnb[3] = {0, 0, 0}, gcell = 0;
  for (int j = 0; j < kMaxModes; ++j)
    for (int d = 0; d < 3; ++d) ufw[j][d] = 0.0;
  double div[kMaxModes], pv[kMaxAll], ej[kMaxModes][3], wk[kMaxModes][3];
  int oc = 0, of[3] = {0, 0, 0};
  double xv = 0.0;
  for (int j = 0; j < kMaxAll; ++j) pv[j] = 0.0;
  for (int j = 0; j < kMaxModes; ++j) {
    div[j] = 0.0;
    for (int d = 0; d < 3; ++d) {
      ej[j][d] = 0.0;
      wk[j][d] = 0.0;
    }
  }
  if (c < W.cells) {
    int k0, k1, k2;
    win_cell(W, c, k0, k1, k2);
    const int i0 = wrapi(W.s[0] + k0, g.n0), i1 = wrapi(W.s[1] + k1, g.n1), i2 = wrapi(W.s[2] + k2, g.n2);
    const int p0 = wrapi(i0 + 1, g.n0), p1 = wrapi(i1 + 1, g.n1), p2 = wrapi(i2 + 1, g.n2);
    const int64_t gi = (static_cast<int64_t>(i0) * g.n1 + i1) * g.n2 + i2;
    const int l0 = win_loc(W, p0, i1, i2), l1 = win_loc(W, i0, p1, i2), l2 = win_loc(W, i0, i1, p2);
    const double a0 = I.mu0[c], a1 = I.mu0[W.cells + c], a2 = I.mu0[2 * W.cells + c];
    const double b0 = l0 < 0 ? 1.0 : I.mu0[l0];
    const double b1 = l1 < 0 ? 1.0 : I.mu0[W.cells + l1];
    const double b2 = l2 < 0 ? 1.0 : I.mu0[2 * W.cells + l2];
    const bool flat = (a0 == b0) && (a1 == b1) && (a2 == b2) && (a0 == a1) && (a1 == a2) && (a0 == 0.0 || a0 == 1.0);
    xv = P.x[gi];
    if (nbd > 1) {
      oc = static_cast<int>(I.own[3 * W.cells + c]);
      for (int d = 0; d < 3; ++d) of[d] = static_cast<int>(I.own[d * W.cells + c]);
    }
    for (int k = 0; k < m; ++k) pv[k] = P.p[k][gi];
    for (int j = 0; j < mb; ++j) {
      if (!flat) {
        const int jj = oc * mb + j;
        const double d0 = b0 * mode_val(M, jj, 0, p0, i1, i2) - a0 * mode_val(M, jj, 0, i0, i1, i2);
        const double d1 = b1 * mode_val(M, jj, 1, i0, p1, i2) - a1 * mode_val(M, jj, 1, i0, i1, i2);
        const double d2 = b2 * mode_val(M, jj, 2, i0, i1, p2) - a2 * mode_val(M, jj, 2, i0, i1, i2);
        div[j] = ((d0 + d1) + d2) / g.h;
      }
      for (int d = 0; d < 3; ++d) wk[j][d] = wk_at(W, I, M, of[d] * mb + j, coef, g.two_h, d, i0, i1, i2);
    }
    for (int d = 0; d < 3; ++d) {
      bool any = false;
      for (int j = 0; j < mb; ++j) any = any || wk[j][d] != 0.0;
      if (any)
        for (int j = 0; j < mb; ++j) ej[j][d] = mode_val(M, of[d] * mb + j, d, i0, i1, i2);
    }
    if (power) {
      const BodyVel& B = *Bd;
      const double mu[3] = {a0, a1, a2};
      gcell = gi;
      const int q0 = wrapi(i0 - 1, g.n0), q1 = wrapi(i1 - 1, g.n1), q2 = wrapi(i2 - 1, g.n2);
      gnb[0] = (static_cast<int64_t>(q0) * g.n1 + i1) * g.n2 + i2;  // the lower neighbour across the d-face
      gnb[1] = (static_cast<int64_t>(i0) * g.n1 + q1) * g.n2 + i2;
      gnb[2] = (static_cast<int64_t>(i0) * g.n1 + i1) * g.n2 + q2;
      for (int d = 0; d < 3; ++d) {
        const double uf = udef_free_at(W, I, M, B, d, i0, i1, i2, of[d]);
        wu[d] = (1.0 - mu[d]) * uf;
        gx[d] = (xv - P.x[gnb[d]]) / g.h;
        for (int j = 0; j < mb; ++j) ufw[j][d] = uf * wk[j][d];
      }
    }
  }
  for (int j = 0; j < m; ++j) {
    const int b = j / mb, jl = j - b * mb;
    const double t = kern3::block_sum(oc == b ? xv * div[jl] : 0.0, sh);
    if (threadIdx.x == 0) part[static_cast<int64_t>(j) * nblk + blockIdx.x] = t;
  }
  for (int j = 0; j < m; ++j) {
    const int b = j / mb, jl = j - b * mb;
    for (int k = 0; k < m; ++k) {
      const double t = kern3::block_sum(oc == b ? pv[k] * div[jl] : 0.0, sh);
      if (threadIdx.x == 0) part[static_cast<int64_t>(m + j * m + k) * nblk + blockIdx.x] = t;
    }
  }
  for (int b = 0; b < nbd; ++b)
    for (int j = 0; j < mb; ++j)
      for (int k = 0; k < mb; ++k)
        for (int d = 0; d < 3; ++d) {
          const double t = kern3::block_sum(of[d] == b ? ej[j][d] * wk[k][d] : 0.0, sh);
          if (threadIdx.x == 0)
            part[static_cast<int64_t>(m + m * m + ((b * mb + j) * mb + k) * 3 + d) * nblk + blockIdx.x] = t;
        }
  if (!power) return;
  const int64_t base = m + m * m + 3 * nbd * mb * mb;
  for (int b = 0; b < nbd; ++b) {
    double v = 0.0;
    for (int d = 0; d < 3; ++d) v = v + (of[d] == b ? wu[d] * gx[d] : 0.0);
    const double t = kern3::block_sum(v, sh);
    if (threadIdx.x == 0) part[(base + b) * nblk + blockIdx.x] = t;
  }
  for (int b = 0; b < nbd; ++b)
    for (int k = 0; k < m; ++k) {
      double v = 0.0;
      if (c < W.cells)
        for (int d = 0; d < 3; ++d)
          if (of[d] == b && wu[d] != 0.0) v = v + wu[d] * ((P.p[k][gcell] - P.p[k][gnb[d]]) / g.h);
      const double t = kern3::block_sum(v, sh);
      if (threadIdx.x == 0) part[(base + nbd + b * m + k) * nblk + blockIdx.x] = t;
    }
  for (int b = 0; b < nbd; ++b)
    for (int k = 0; k < mb; ++k)
      for (int d = 0; d < 3; ++d) {
        const double t = kern3::block_sum(of[d] == b ? ufw[k][d] : 0.0, sh);
        if (threadIdx.x == 0) part[(base + nbd + nbd * m + (b * mb + k) * 3 + d) * nblk + blockIdx.x] = t;
      }
}

// After the core's projection: u_d += sum_k dv_k (w_k,d - mu_d G p_k,d), the Schur part of stage.cuh project_schur
// with the same additions in the same order on the projected value.
__global__ void __launch_bounds__(BT) project_add(const Geo g, const Win* Wd, const Imm I, const Modes* Md, double coef,
                                                  const Phis P, const Dv* dvd, const Out3 u, const Weights w) {
  const Win& W = *Wd;
  const Modes& M = *Md;
  const Dv& dv = *dvd;
  const int i2 = blockIdx.x * BX + threadIdx.x, i1 = blockIdx.y * BY + threadIdx.y;
  const int a0 = blockIdx.z * g.lz;
  const int tile = ((blockIdx.y * BY) / 32) * g.ntx + (blockIdx.x * BX) / 32;
  for (int i0 = a0; i0 < a0 + g.lz; ++i0) {
    const Nb o = neighbours(g, i0, i1, i2);
    const bool uni = w.uflag[i0 * g.ntiles + tile] != 0;
    const int nbr[3] = {o.zm, o.ym, o.xm};
    const double mu[3] = {uni ? 1.0 : w.w0[o.c], uni ? 1.0 : w.w1[o.c], uni ? 1.0 : w.w2[o.c]};
    double acc[3] = {0.0, 0.0, 0.0};
    const bool inwin = win_loc(W, i0, i1, i2) >= 0;
    for (int k = 0; k < dv.m; ++k) {
      const double pc = P.p[k][o.c];
      for (int d = 0; d < 3; ++d) {
        const double gk = (pc - P.p[k][nbr[d]]) / g.h;
        const double wv = inwin ? wk_at(W, I, M, k, coef, g.two_h, d, i0, i1, i2) : 0.0;
        acc[d] = acc[d] + dv.v[k] * (wv - mu[d] * gk);
      }
    }
    u.c0[o.c] = u.c0[o.c] + acc[0];
    u.c1[o.c] = u.c1[o.c] + acc[1];
    u.c2[o.c] = u.c2[o.c] + acc[2];
  }
}

// x += sum_k dv_k p_k
__global__ void axpy_modes(int64_t n, const Dv* dvd, const Phis P, double* __restrict__ x) {
  const Dv& dv = *dvd;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    double acc = 0.0;
    for (int k = 0; k < dv.m; ++k) acc = acc + dv.v[k] * P.p[k][i];
    x[i] = x[i] + acc;
  }
}

// ---------------------------------------------------------------- the following window

struct FringeDev {
  int on[3];
  double xs[3], half[3], per[3];
  double rate;
  int reset;
};

// fluidcraft.ref.fringe.make_mask about xc + F.xs (xc from device memory: the group's centre).
__global__ void __launch_bounds__(BT) fringe_kernel(const Geo g, const FringeDev Fp, const Out3 u, const double* xc) {
  FringeDev F = Fp;
  for (int e = 0; e < 3; ++e) F.xs[e] = xc[e] + Fp.xs[e];
  const int i2 = blockIdx.x * BX + threadIdx.x, i1 = blockIdx.y * BY + threadIdx.y;
  const int a0 = blockIdx.z * g.lz;
  const double half_pi = 0.5 * kPi;
  for (int i0 = a0; i0 < a0 + g.lz; ++i0) {
    const int64_t i = (static_cast<int64_t>(i0) * g.n1 + i1) * g.n2 + i2;
    const int idx[3] = {i0, i1, i2};
    for (int d = 0; d < 3; ++d) {
      double total = 0.0;
      bool inside = false;
      for (int e = 0; e < 3; ++e) {
        if (!F.on[e]) continue;
        const double off = d == e ? 0.0 : 0.5;
        double r = (idx[e] + off) * g.h - F.xs[e];
        r = r - F.per[e] * rint(r / F.per[e]);
        const double xi = fabs(r) / F.half[e];
        if (xi < 1.0) {
          const double cc = cos(half_pi * xi);
          total = total + cc * cc;
          inside = true;
        }
      }
      if (!inside) continue;
      const double m = F.reset ? 0.0 : exp(-F.rate * total);
      double* p = comp_of(u, d);
      p[i] = p[i] * m;
    }
  }
}

}  // namespace fluidcraft::step3d::swim
