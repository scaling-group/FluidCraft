// Field kernels of the 3D core: predictor, BDIM band mixing, divergence with the CG start, projection, time step,
// diagnostics.
//
// Every field is float64, all directions periodic, stored (n0, n1, n2) row-major with axis 2
// fastest; velocity component d lives on the lower d-faces (fluidcraft.ref.grid). The arithmetic
// follows fluidcraft.ref: stepper.make_immersed_step (Heun, WaterLily's second stage "once"),
// ops.convection_central and ops.laplacian, bdim.mix, ops.divergence, ops.gradient. The
// file is compiled with --fmad=false: products and sums round separately unless fma() is
// written.
//
// Layout of the field kernels: a block of 32 x 8 threads covers a 32 x 8 tile of the plane
// (axes 2, 1) and marches along axis 0 over `lz` planes, one cell per thread and plane;
// neighbours are read through the read-only cache.
//
// Reductions (determinism): each thread accumulates its planes
// in order, the block folds its threads with a fixed warp-shuffle tree, and one block folds
// the per-block partials in index order. No atomics.

#pragma once

#include <cstdint>
#include <cuda_runtime.h>

#include "fluidcraft/poisson3d/operator.cuh"  // K x at one cell (poisson3d's operator arithmetic)

namespace fluidcraft::step3d {

constexpr int BX = 32, BY = 8, BT = BX * BY;

struct Geo {
  int n0, n1, n2, lz;
  int ntx, ntiles;               // poisson3d's 32 x 32 plane tiles (layout of "uflag")
  double h, nu, two_h;
  double quarter_inv_h, inv_hh;  // momentum: 1/(4h), 1/h^2
  double ih2, diagu;             // Poisson operator as poisson3d's Geom<double>: 1/h^2, 6/h^2
  int scheme;                    // convection: 0 central (ops.convection_central), 1 quick, 2 quick_limited, 3 weno3
};

constexpr int kCentral = 0, kQuick = 1, kQuickLimited = 2, kWeno3 = 3;

struct TimeState {
  double t, dt;
  int step, nhist;      // nhist: steps since the state was set (the warm-start history is valid from 1)
  double dt_prev;       // dt of the previous step
  double w1, w2a, w2b;  // extrapolated warm start (warm = 1): x0 = w1 x2 (stage 1), w2a x1 + w2b x1p (stage 2)
};

struct In3 {
  const double* c0;
  const double* c1;
  const double* c2;
};

struct Out3 {
  double* c0;
  double* c1;
  double* c2;
};

// Weights of the projection (poisson3d's float64 face weights = mu0 on an all-periodic grid). w0 is
// null when every weight is 1.
struct Weights {
  const double* w0;
  const double* w1;
  const double* w2;
  const unsigned char* dead;   // 1 on dead cells (fluidcraft.ref.poisson.dead_cells)
  const unsigned char* uflag;  // [n0][ntiles]: 1 when every weight near the 32 x 32 tile at the plane is 1
};

// The faces where the mixing is not the identity (mu0 != 1 or some mu1 n_e != 0).
struct Band {
  int count;
  const int* idx;               // cell index of the face
  const unsigned char* comp;    // component
  const double* mu0;
  const double* mu1n;           // [count][3]: mu1 n_e
  const double* b;              // body velocity at the face (null: at rest)
  In3 body;                     // whole body-velocity fields, for the neighbours (null: at rest)
};

struct Hist {
  double* t;
  double* dt;
  double* res;  // [cap][6]: iterations, r.r, b.b of the two solves
  int cap;
};

__device__ __forceinline__ int wrapi(int i, int n) { return i < 0 ? i + n : (i >= n ? i - n : i); }

// max that keeps a NaN (a NaN in the field must not vanish from the time step)
__device__ __forceinline__ double maxnan(double a, double b) { return (a > b || a != a) ? a : b; }

// Sum over all threads of the block (blockDim a multiple of 32, at most 1024), valid in thread 0:
// warp shuffle tree, then the warps in index order (as poisson3d's block_sum). `sh` holds 32 doubles.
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

__device__ __forceinline__ double block_max(double v, double* sh) {
  const int tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  const int nt = blockDim.x * blockDim.y * blockDim.z;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = maxnan(v, __shfl_down_sync(0xffffffffu, v, o));
  if ((tid & 31) == 0) sh[tid >> 5] = v;
  __syncthreads();
  double t = 0.0;
  if (tid < 32) {
    t = tid < (nt >> 5) ? sh[tid] : 0.0;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) t = maxnan(t, __shfl_down_sync(0xffffffffu, t, o));
  }
  __syncthreads();
  return t;
}

// Offsets of the neighbours the momentum stencil reads around cell (z, y, x).
struct Nb {
  int z, y, x;       // the cell itself (the upwind-biased schemes read two cells away from it)
  int c, zm, zp, ym, yp, xm, xp;
  int zp_ym, zp_xm;  // (z+1, y-1, x), (z+1, y, x-1): u0 in R_1, R_2
  int zm_yp, yp_xm;  // (z-1, y+1, x), (z, y+1, x-1): u1 in R_0, R_2
  int zm_xp, ym_xp;  // (z-1, y, x+1), (z, y-1, x+1): u2 in R_0, R_1
};

__device__ __forceinline__ Nb neighbours(const Geo& g, int z, int y, int x) {
  const int n12 = g.n1 * g.n2;
  const int zm = wrapi(z - 1, g.n0), zp = wrapi(z + 1, g.n0);
  const int ym = wrapi(y - 1, g.n1), yp = wrapi(y + 1, g.n1);
  const int xm = wrapi(x - 1, g.n2), xp = wrapi(x + 1, g.n2);
  const int pz = z * n12, pzm = zm * n12, pzp = zp * n12;
  const int ry = y * g.n2, rym = ym * g.n2, ryp = yp * g.n2;
  Nb o;
  o.z = z;
  o.y = y;
  o.x = x;
  o.c = pz + ry + x;
  o.zm = pzm + ry + x;
  o.zp = pzp + ry + x;
  o.ym = pz + rym + x;
  o.yp = pz + ryp + x;
  o.xm = pz + ry + xm;
  o.xp = pz + ry + xp;
  o.zp_ym = pzp + rym + x;
  o.zp_xm = pzp + ry + xm;
  o.zm_yp = pzm + ryp + x;
  o.yp_xm = pz + ryp + xm;
  o.zm_xp = pzm + ry + xp;
  o.ym_xp = pz + rym + xp;
  return o;
}

// ---------------------------------------------------------------- momentum right-hand side

// R_m(a) = -N_m(a) + nu (L a)_m (stepper.make_rhs with ops.convection_central; Geo::scheme selects
// the upwind-biased schemes of ops.CONVECTION instead, rhs_upwind below), in kernel A's
// arrangement (cuda/include/fluidcraft/advect.cuh, advect_forward_point): every flux is a product
// of two averages, kept as sums without the halves; 1/(4h) and 1/h^2 are applied once. The
// terms are summed over e = 0, 1, 2 in order. Agrees with the reference to rounding.

// e == m: the flux c^2 at the cell centres i and i - e_m
__device__ __forceinline__ double conv_own(double c, double up, double dn) {
  const double s0 = c + up;
  const double sm = dn + c;
  return fma(s0, s0, -(sm * sm));
}

// e != m: advecting u_e and advected u_m on the lower and upper e-faces of the control volume
__device__ __forceinline__ double conv_cross(double c, double up_e, double dn_e, double o, double o_m, double o_p,
                                             double o_pm) {
  const double a0 = o + o_m;
  const double b0 = c + dn_e;
  const double a1 = o_p + o_pm;
  const double b1 = up_e + c;
  return fma(a1, b1, -(a0 * b0));
}

__device__ __forceinline__ double rhs_finish(const Geo& g, double acc, double c, double up0, double dn0, double up1,
                                             double dn1, double up2, double dn2) {
  const double conv = acc * g.quarter_inv_h;
  const double two_c = 2.0 * c;
  double lap = (up0 + dn0) - two_c;
  lap = lap + ((up1 + dn1) - two_c);
  lap = lap + ((up2 + dn2) - two_c);
  return fma(g.nu, lap * g.inv_hh, -conv);
}

// ---- the upwind-biased schemes (fluidcraft.ref.ops.make_convection_upwind)

__device__ __forceinline__ double median3(double a, double b, double c) {
  return fmax(fmin(a, b), fmin(fmax(a, b), c));
}

// ops._face_weno3 with eps = h^2: QUICK's two two-point candidates with WENO-Z weights, in the order of
// operations of the reference.
__device__ __noinline__ double face_weno3(double up, double c, double dn, double eps) {
  const double q0 = 1.5 * c - 0.5 * up;
  const double q1 = 0.5 * (c + dn);
  const double b0 = (c - up) * (c - up);
  const double b1 = (dn - c) * (dn - c);
  const double tau = fabs(b0 - b1);
  const double a0 = 0.25 * (1.0 + tau / (b0 + eps));
  const double a1 = 0.75 * (1.0 + tau / (b1 + eps));
  return (a0 * q0 + a1 * q1) / (a0 + a1);
}

// ops._face_quick / ops._face_quick_limited / ops._face_weno3: the advected value at a flux point from its upwind
// neighbour c, its downwind neighbour dn and the next value upwind, up (eps: weno3's, h^2).
__device__ __forceinline__ double face_value(int scheme, double up, double c, double dn, double eps) {
  const double q = 0.125 * ((6.0 * c + 3.0 * dn) - up);
  if (scheme == kQuick) return q;
  if (scheme == kWeno3) return face_weno3(up, c, dn, eps);
  return median3(q, c, median3(10.0 * c - 9.0 * up, c, dn));
}

__device__ __forceinline__ const double* comp_ptr(const In3& a, int m) { return m == 0 ? a.c0 : (m == 1 ? a.c1 : a.c2); }

// p at the cell (z, y, x) + s e_e + t e_f (periodic)
__device__ __forceinline__ double shifted(const Geo& g, const double* p, int z, int y, int x, int e, int s,
                                          int f = 0, int t = 0) {
  int i[3] = {z, y, x};
  const int n[3] = {g.n0, g.n1, g.n2};
  i[e] = wrapi(i[e] + s, n[e]);
  if (t != 0) i[f] = wrapi(i[f] + t, n[f]);
  return __ldg(p + ((i[0] * g.n1 + i[1]) * g.n2 + i[2]));
}

// R_m(a) = -N_m(a) + nu (L a)_m with N of ops.make_convection_upwind(face_value): the fluxes sit where
// those of the central scheme sit and are advected by the same averages; the advected value at a
// flux point is face_value on the side the advecting velocity comes from. For the direction e the
// lower flux point lies between a_m[i - e_e] and a_m[i], the upper one between a_m[i] and
// a_m[i + e_e] (for e == m these are the cell centres i - e_m and i). The terms are summed over
// e = 0, 1, 2 in order. Out of line: the stencil is 13 points per component, and the central
// scheme's code must stay as it is.
__device__ __noinline__ double rhs_upwind(int m, const Geo& g, const In3& a, int z, int y, int x) {
  const double* p = comp_ptr(a, m);
  const double c = __ldg(p + ((z * g.n1 + y) * g.n2 + x));
  const double two_c = 2.0 * c;
  const double eps = g.h * g.h;
  double acc = 0.0, lap = 0.0;
#pragma unroll
  for (int e = 0; e < 3; ++e) {
    const double up1 = shifted(g, p, z, y, x, e, 1), dn1 = shifted(g, p, z, y, x, e, -1);
    const double up2 = shifted(g, p, z, y, x, e, 2), dn2 = shifted(g, p, z, y, x, e, -2);
    double a_lo, a_hi;
    if (e == m) {
      a_hi = 0.5 * (c + up1);
      a_lo = 0.5 * (dn1 + c);
    } else {
      const double* q = comp_ptr(a, e);
      a_lo = 0.5 * (shifted(g, q, z, y, x, e, 0) + shifted(g, q, z, y, x, m, -1));
      a_hi = 0.5 * (shifted(g, q, z, y, x, e, 1) + shifted(g, q, z, y, x, e, 1, m, -1));
    }
    const double b_hi = a_hi >= 0.0 ? face_value(g.scheme, dn1, c, up1, eps) : face_value(g.scheme, up2, up1, c, eps);
    const double b_lo = a_lo >= 0.0 ? face_value(g.scheme, dn2, dn1, c, eps) : face_value(g.scheme, up1, c, dn1, eps);
    const double term = (a_hi * b_hi - a_lo * b_lo) / g.h;
    acc = e == 0 ? term : acc + term;
    const double l = (up1 + dn1) - two_c;
    lap = e == 0 ? l : lap + l;
  }
  return fma(g.nu, lap * g.inv_hh, -acc);
}

template <int M>
__device__ __forceinline__ double rhs_comp(const Geo& g, const In3& a, const Nb& o) {
  if (g.scheme != kCentral) return rhs_upwind(M, g, a, o.z, o.y, o.x);
  if (M == 0) {
    const double* p = a.c0;
    const double c = __ldg(p + o.c);
    const double zp = __ldg(p + o.zp), zm = __ldg(p + o.zm);
    const double yp = __ldg(p + o.yp), ym = __ldg(p + o.ym);
    const double xp = __ldg(p + o.xp), xm = __ldg(p + o.xm);
    double acc = conv_own(c, zp, zm);
    acc = acc + conv_cross(c, yp, ym, __ldg(a.c1 + o.c), __ldg(a.c1 + o.zm), __ldg(a.c1 + o.yp), __ldg(a.c1 + o.zm_yp));
    acc = acc + conv_cross(c, xp, xm, __ldg(a.c2 + o.c), __ldg(a.c2 + o.zm), __ldg(a.c2 + o.xp), __ldg(a.c2 + o.zm_xp));
    return rhs_finish(g, acc, c, zp, zm, yp, ym, xp, xm);
  } else if (M == 1) {
    const double* p = a.c1;
    const double c = __ldg(p + o.c);
    const double zp = __ldg(p + o.zp), zm = __ldg(p + o.zm);
    const double yp = __ldg(p + o.yp), ym = __ldg(p + o.ym);
    const double xp = __ldg(p + o.xp), xm = __ldg(p + o.xm);
    double acc = conv_cross(c, zp, zm, __ldg(a.c0 + o.c), __ldg(a.c0 + o.ym), __ldg(a.c0 + o.zp), __ldg(a.c0 + o.zp_ym));
    acc = acc + conv_own(c, yp, ym);
    acc = acc + conv_cross(c, xp, xm, __ldg(a.c2 + o.c), __ldg(a.c2 + o.ym), __ldg(a.c2 + o.xp), __ldg(a.c2 + o.ym_xp));
    return rhs_finish(g, acc, c, zp, zm, yp, ym, xp, xm);
  } else {
    const double* p = a.c2;
    const double c = __ldg(p + o.c);
    const double zp = __ldg(p + o.zp), zm = __ldg(p + o.zm);
    const double yp = __ldg(p + o.yp), ym = __ldg(p + o.ym);
    const double xp = __ldg(p + o.xp), xm = __ldg(p + o.xm);
    double acc = conv_cross(c, zp, zm, __ldg(a.c0 + o.c), __ldg(a.c0 + o.xm), __ldg(a.c0 + o.zp), __ldg(a.c0 + o.zp_xm));
    acc = acc + conv_cross(c, yp, ym, __ldg(a.c1 + o.c), __ldg(a.c1 + o.xm), __ldg(a.c1 + o.yp), __ldg(a.c1 + o.yp_xm));
    acc = acc + conv_own(c, xp, xm);
    return rhs_finish(g, acc, c, zp, zm, yp, ym, xp, xm);
  }
}

__device__ __forceinline__ double rhs_any(int m, const Geo& g, const In3& a, const Nb& o) {
  if (m == 0) return rhs_comp<0>(g, a, o);
  if (m == 1) return rhs_comp<1>(g, a, o);
  return rhs_comp<2>(g, a, o);
}

__device__ __forceinline__ const double* comp_of(const In3& a, int m) { return m == 0 ? a.c0 : (m == 1 ? a.c1 : a.c2); }
__device__ __forceinline__ double* comp_of(const Out3& a, int m) { return m == 0 ? a.c0 : (m == 1 ? a.c1 : a.c2); }

// ---------------------------------------------------------------- body force (C4)

// The acceleration a of a body force on the faces (fluidcraft.ref.stepper / boundary: force=(a0, a1), added to R
// of the stage): a component's face field when its pointer is set, else the constant c[m]
// (modes constant and given field; the Boussinesq mode writes the field).
struct Accel {
  double c[3];
  const double* f[3];
};

__device__ __forceinline__ double accel_at(const Accel& A, int m, int i) {
  const double* p = A.f[m];
  return p ? __ldg(p + i) : A.c[m];
}

// ---------------------------------------------------------------- predictor

// Force: R + a in place of R (the instances without it are unchanged).
// Stage 1: out = base + dt R(adv) with adv = base = u (f1 = u + dt R(u)).
// Stage 2: out = (adv + (base + dt R(adv))) / 2 with adv = u1, base = u: corrector_input("once")
// for faces where the mixing is the identity; the band kernel rewrites the band faces.
template <int Stage, bool Force = false>
__global__ void __launch_bounds__(BT) predict(const Geo g, const In3 adv, const In3 base, const Out3 out,
                                              const TimeState* __restrict__ ts, const Accel A = Accel{}) {
  const int x = blockIdx.x * BX + threadIdx.x, y = blockIdx.y * BY + threadIdx.y;
  const int z0 = blockIdx.z * g.lz;
  const double dt = ts->dt;
  for (int z = z0; z < z0 + g.lz; ++z) {
    const Nb o = neighbours(g, z, y, x);
    double r0 = rhs_comp<0>(g, adv, o);
    double r1 = rhs_comp<1>(g, adv, o);
    double r2 = rhs_comp<2>(g, adv, o);
    if (Force) {
      r0 = r0 + accel_at(A, 0, o.c);
      r1 = r1 + accel_at(A, 1, o.c);
      r2 = r2 + accel_at(A, 2, o.c);
    }
    const double f0 = fma(dt, r0, __ldg(base.c0 + o.c));
    const double f1 = fma(dt, r1, __ldg(base.c1 + o.c));
    const double f2 = fma(dt, r2, __ldg(base.c2 + o.c));
    if (Stage == 1) {
      out.c0[o.c] = f0;
      out.c1[o.c] = f1;
      out.c2[o.c] = f2;
    } else {
      out.c0[o.c] = 0.5 * (__ldg(adv.c0 + o.c) + f0);
      out.c1[o.c] = 0.5 * (__ldg(adv.c1 + o.c) + f1);
      out.c2[o.c] = 0.5 * (__ldg(adv.c2 + o.c) + f2);
    }
  }
}

// ---------------------------------------------------------------- BDIM mixing on the band

// bdim.mix on the band faces: u* = mu0 f + (1 - mu0) b + sum_e mu1 n_e (g[i + e_e] - g[i - e_e]) / (2h)
// with g = f - b, f the unmixed predicted value (recomputed here from u and u1 with the
// predictor's arithmetic, so it has the predictor's bits). Stage 2 writes (u1 + u*) / 2. Reads
// u and u1 only, so the band faces do not depend on each other's results.
template <int Stage, bool Force = false>
__global__ void __launch_bounds__(256) band_mix(const Geo g, const Band bd, const In3 adv, const In3 base,
                                                const Out3 out, const TimeState* __restrict__ ts,
                                                const Accel A = Accel{}) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= bd.count) return;
  const int i = bd.idx[k];
  const int m = bd.comp[k];
  const double mu0 = bd.mu0[k];
  const double m1[3] = {bd.mu1n[3 * k], bd.mu1n[3 * k + 1], bd.mu1n[3 * k + 2]};
  const int n12 = g.n1 * g.n2;
  const int z = i / n12, y = (i - z * n12) / g.n2, x = i - z * n12 - y * g.n2;
  const double dt = ts->dt;
  const double* bc = comp_of(base, m);
  const double* bfield = comp_of(bd.body, m);
  auto fval = [&](int zz, int yy, int xx) {
    const Nb o = neighbours(g, zz, yy, xx);
    double rr = rhs_any(m, g, adv, o);
    if (Force) rr = rr + accel_at(A, m, o.c);
    return fma(dt, rr, __ldg(bc + o.c));
  };
  auto bval = [&](int zz, int yy, int xx) {
    return bfield ? __ldg(bfield + (zz * g.n1 + yy) * g.n2 + xx) : 0.0;
  };
  const bool any1 = m1[0] != 0.0 || m1[1] != 0.0 || m1[2] != 0.0;
  double f = 0.0, ddn = 0.0;
  if (mu0 != 0.0 || any1) {
    f = fval(z, y, x);
    if (any1) {
      double t[3];
#pragma unroll
      for (int e = 0; e < 3; ++e) {
        t[e] = 0.0;
        if (m1[e] != 0.0) {
          const int zp = e == 0 ? wrapi(z + 1, g.n0) : z, zm = e == 0 ? wrapi(z - 1, g.n0) : z;
          const int yp = e == 1 ? wrapi(y + 1, g.n1) : y, ym = e == 1 ? wrapi(y - 1, g.n1) : y;
          const int xp = e == 2 ? wrapi(x + 1, g.n2) : x, xm = e == 2 ? wrapi(x - 1, g.n2) : x;
          const double gp = fval(zp, yp, xp) - bval(zp, yp, xp);
          const double gm = fval(zm, ym, xm) - bval(zm, ym, xm);
          t[e] = m1[e] * (gp - gm);
        }
      }
      ddn = ((t[0] + t[1]) + t[2]) / g.two_h;
    }
  }
  const double bi = bd.b ? bd.b[k] : 0.0;
  double v = (mu0 * f + (1.0 - mu0) * bi) + ddn;
  if (Stage == 2) v = 0.5 * (__ldg(comp_of(adv, m) + i) + v);
  comp_of(out, m)[i] = v;
}

// ---------------------------------------------------------------- divergence and CG start

// rhs = D f (ops.divergence), x0 = scale xs, r = b - K x0 with b = -rhs and K = -D(w G .) + c dead
// (poisson3d's operator arithmetic, cuda/poisson3d/include/fluidcraft/poisson3d/operator.cuh: unit-weight tiles take the unit formula),
// xd = x0; partial sums
// of b.b and r.r per block (fixed order) for poisson3d's record_start.
// The warm start x0 at offset j: Warm = 0, scale xs (the reference: 2 phi2, phi1 / 2); Warm = 1,
// a xs + b xs2 with (a, b) of the step from the device (warm_coef; xs2 null: b = 0).
template <int Warm>
struct X0 {
  const double* xs;
  const double* xs2;
  double a, b;
  __device__ __forceinline__ double operator()(int j) const {
    if (Warm == 0 || !xs2) return a * __ldg(xs + j);
    return fma(b, __ldg(xs2 + j), a * __ldg(xs + j));
  }
};

template <int Warm>
__device__ __forceinline__ X0<Warm> warm_start(const double* xs, const double* xs2, double scale, int stage,
                                               const TimeState* ts) {
  X0<Warm> x0{xs, xs2, scale, 0.0};
  if (Warm) {
    x0.a = stage == 0 ? ts->w1 : ts->w2a;
    x0.b = stage == 0 ? 0.0 : ts->w2b;
  }
  return x0;
}

// Mask (bounded grids): the right-hand side is zero on dead cells (the ghost layers
// and the solid), as fluidcraft.ref.boundary's projection (div on the live cells only). Sigma (a deforming body):
// the right-hand side is D f - sigma before the mask (fluidcraft.ref.boundary: D(mixed) - imm.sigma); the
// instances without it read no sigma and are the code they were.
template <int Warm, bool Mask = false, bool Sigma = false>
__global__ void __launch_bounds__(BT) cg_init(const Geo g, const In3 f, const double* __restrict__ xs,
                                              const double* __restrict__ xs2, double scale, int stage,
                                              const TimeState* __restrict__ ts, double* __restrict__ xd,
                                              double* __restrict__ r, const Weights w,
                                              double* __restrict__ part_bb, double* __restrict__ part_rr,
                                              const double* __restrict__ sigma = nullptr) {
  __shared__ double sh[32];
  const int x = blockIdx.x * BX + threadIdx.x, y = blockIdx.y * BY + threadIdx.y;
  const int z0 = blockIdx.z * g.lz;
  const int tile = ((blockIdx.y * BY) / 32) * g.ntx + (blockIdx.x * BX) / 32;
  const X0<Warm> x0 = warm_start<Warm>(xs, xs2, scale, stage, ts);
  double abb = 0.0, arr = 0.0;
  for (int z = z0; z < z0 + g.lz; ++z) {
    const Nb o = neighbours(g, z, y, x);
    const double fc0 = __ldg(f.c0 + o.c), fc1 = __ldg(f.c1 + o.c), fc2 = __ldg(f.c2 + o.c);
    double rhs = (((__ldg(f.c0 + o.zp) - fc0) + (__ldg(f.c1 + o.yp) - fc1)) + (__ldg(f.c2 + o.xp) - fc2)) / g.h;
    if (Sigma) rhs = rhs - __ldg(sigma + o.c);
    if (Mask && __ldg(w.dead + o.c)) rhs = 0.0;
    const double xc = x0(o.c);
    const double zm = x0(o.zm), zp = x0(o.zp);
    const double ym = x0(o.ym), yp = x0(o.yp);
    const double xm = x0(o.xm), xp = x0(o.xp);
    double kx;
    if (!w.w0 || w.uflag[z * g.ntiles + tile]) {
      kx = poisson3d::op::apply_unit(g.diagu, g.ih2, xc, zm, zp, ym, yp, xm, xp);
    } else {
      const poisson3d::op::Faces<double> fw{__ldg(w.w0 + o.c), __ldg(w.w0 + o.zp), __ldg(w.w1 + o.c),
                                      __ldg(w.w1 + o.yp), __ldg(w.w2 + o.c),  __ldg(w.w2 + o.xp)};
      const bool dead = __ldg(w.dead + o.c) != 0;
      kx = poisson3d::op::apply_weighted(fw, dead, g.diagu, g.ih2, xc, zm, zp, ym, yp, xm, xp);
    }
    const double rv = -rhs - kx;
    xd[o.c] = xc;
    r[o.c] = rv;
    abb = fma(rhs, rhs, abb);
    arr = fma(rv, rv, arr);
  }
  const int b = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  const double tb = block_sum(abb, sh);
  const double tr = block_sum(arr, sh);
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    part_bb[b] = tb;
    part_rr[b] = tr;
  }
}

// ---------------------------------------------------------------- coupler interface (K-IB2)

// out = D f with cg_init's arithmetic; Mask: zero on dead cells (bounded grids, as cg_init<., true>).
template <bool Mask>
__global__ void __launch_bounds__(BT) divergence_k(const Geo g, const In3 f, const Weights w, double* __restrict__ out) {
  const int x = blockIdx.x * BX + threadIdx.x, y = blockIdx.y * BY + threadIdx.y;
  const int z0 = blockIdx.z * g.lz;
  for (int z = z0; z < z0 + g.lz; ++z) {
    const Nb o = neighbours(g, z, y, x);
    const double fc0 = __ldg(f.c0 + o.c), fc1 = __ldg(f.c1 + o.c), fc2 = __ldg(f.c2 + o.c);
    double d = (((__ldg(f.c0 + o.zp) - fc0) + (__ldg(f.c1 + o.yp) - fc1)) + (__ldg(f.c2 + o.xp) - fc2)) / g.h;
    if (Mask && __ldg(w.dead + o.c)) d = 0.0;
    out[o.c] = d;
  }
}

// u_d = w_d (x - x[i - e_d]) / h with project's arithmetic (the weight 1 on a unit tile or without weights).
__global__ void __launch_bounds__(BT) gradient_k(const Geo g, const double* __restrict__ xv, const Out3 u,
                                                 const Weights w) {
  const int x = blockIdx.x * BX + threadIdx.x, y = blockIdx.y * BY + threadIdx.y;
  const int z0 = blockIdx.z * g.lz;
  const int tile = ((blockIdx.y * BY) / 32) * g.ntx + (blockIdx.x * BX) / 32;
  for (int z = z0; z < z0 + g.lz; ++z) {
    const Nb o = neighbours(g, z, y, x);
    const bool uni = !w.w0 || w.uflag[z * g.ntiles + tile];
    const double xc = __ldg(xv + o.c);
    const double g0 = (xc - __ldg(xv + o.zm)) / g.h;
    const double g1 = (xc - __ldg(xv + o.ym)) / g.h;
    const double g2 = (xc - __ldg(xv + o.xm)) / g.h;
    u.c0[o.c] = uni ? g0 : __ldg(w.w0 + o.c) * g0;
    u.c1[o.c] = uni ? g1 : __ldg(w.w1 + o.c) * g1;
    u.c2[o.c] = uni ? g2 : __ldg(w.w2 + o.c) * g2;
  }
}

// ---------------------------------------------------------------- fused predictor and CG start

// predict<Stage> followed by cg_init with unit weights, in one pass (no body: the mixing is the
// identity, so the divergence can be taken from the predicted values on chip). Blocks of
// 32 x 9 threads: warps 0..7 own the 32 x 8 tile as in the other field kernels; warp 8 computes
// the halo the divergence reads, component 1 on row y0 + 8 and component 2 on column x0 + 32.
// Components 1 and 2 of a plane go to shared memory (three buffers: the buffer written at plane j
// was last read at plane j - 2, before the barrier of plane j - 1, so one barrier per plane is
// enough); component 0 of the own column stays in registers, and plane j - 1 is finished at plane
// j. Every value comes from the same device functions in the same order as predict and cg_init,
// and the warp-8 partial sums are exact zeros, so the results are theirs bit for bit.
constexpr int BYF = BY + 1, BTF = BX * BYF;

template <int Stage>
__device__ __forceinline__ double predicted(int m, const Geo& g, const In3& adv, const In3& base, const Nb& o,
                                            double dt) {
  double f = fma(dt, rhs_any(m, g, adv, o), __ldg(comp_of(base, m) + o.c));
  if (Stage == 2) f = 0.5 * (__ldg(comp_of(adv, m) + o.c) + f);
  return f;
}

template <int Stage, int Warm>
__global__ void __launch_bounds__(BTF) predict_cg(const Geo g, const In3 adv, const In3 base, const Out3 out,
                                                  const TimeState* __restrict__ ts, const double* __restrict__ xs,
                                                  const double* __restrict__ xs2, double scale,
                                                  double* __restrict__ xd, double* __restrict__ r,
                                                  double* __restrict__ part_bb, double* __restrict__ part_rr) {
  __shared__ double s1[3][BY + 1][BX];
  __shared__ double s2[3][BY][BX + 1];
  __shared__ double sh[32];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const bool owner = ty < BY;
  const int x0b = blockIdx.x * BX, y0b = blockIdx.y * BY;
  const int x = x0b + tx, y = y0b + (owner ? ty : 0);
  const int z0 = blockIdx.z * g.lz;
  const int yh = wrapi(y0b + BY, g.n1), xh = wrapi(x0b + BX, g.n2);
  const double dt = ts->dt;
  const X0<Warm> x0 = warm_start<Warm>(xs, xs2, scale, Stage - 1, ts);
  double p0 = 0.0, p1 = 0.0, p2 = 0.0;  // own f at the previous plane
  double abb = 0.0, arr = 0.0;
  for (int j = z0; j <= z0 + g.lz; ++j) {
    const int jw = wrapi(j, g.n0);
    const int buf = (j - z0) % 3;
    const bool inside = j < z0 + g.lz;
    double f0 = 0.0, f1 = 0.0, f2 = 0.0;
    if (owner) {
      const Nb o = neighbours(g, jw, y, x);
      f0 = predicted<Stage>(0, g, adv, base, o, dt);
      if (inside) {
        f1 = predicted<Stage>(1, g, adv, base, o, dt);
        f2 = predicted<Stage>(2, g, adv, base, o, dt);
        out.c0[o.c] = f0;
        out.c1[o.c] = f1;
        out.c2[o.c] = f2;
        s1[buf][ty][tx] = f1;
        s2[buf][ty][tx] = f2;
      }
    } else if (inside) {
      s1[buf][BY][tx] = predicted<Stage>(1, g, adv, base, neighbours(g, jw, yh, x), dt);
      if (tx < BY) s2[buf][tx][BX] = predicted<Stage>(2, g, adv, base, neighbours(g, jw, y0b + tx, xh), dt);
    }
    __syncthreads();
    if (owner && j > z0) {
      const int pb = (j - 1 - z0) % 3;
      const Nb o = neighbours(g, wrapi(j - 1, g.n0), y, x);
      const double rhs = (((f0 - p0) + (s1[pb][ty + 1][tx] - p1)) + (s2[pb][ty][tx + 1] - p2)) / g.h;
      const double xc = x0(o.c);
      const double zm = x0(o.zm), zp = x0(o.zp);
      const double ym = x0(o.ym), yp = x0(o.yp);
      const double xm = x0(o.xm), xp = x0(o.xp);
      const double kx = poisson3d::op::apply_unit(g.diagu, g.ih2, xc, zm, zp, ym, yp, xm, xp);
      const double rv = -rhs - kx;
      xd[o.c] = xc;
      r[o.c] = rv;
      abb = fma(rhs, rhs, abb);
      arr = fma(rv, rv, arr);
    }
    p0 = f0;
    p1 = f1;
    p2 = f2;
  }
  const int b = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  const double tb = block_sum(abb, sh);
  const double tr = block_sum(arr, sh);
  if (tx == 0 && ty == 0) {
    part_bb[b] = tb;
    part_rr[b] = tr;
  }
}

// ---------------------------------------------------------------- projection

// u_d = f_d - w_d (x - x[i - e_d]) / h (stepper.project_weighted with sigma = 0). With
// `Outflow`, also the per-block maximum over cells of the outflow sum
// sum_d max(u_d[i + e_d], 0) - min(u_d[i], 0) of the new field (b21.outflow_max), for the
// adaptive step of the next step; the upper faces are recomputed with the same arithmetic.
template <bool Outflow>
__global__ void __launch_bounds__(BT) project(const Geo g, const In3 f, const double* __restrict__ xv, const Out3 u,
                                              const Weights w, double* __restrict__ part_max,
                                              const double* __restrict__ cp_src = nullptr,
                                              double* __restrict__ cp_dst = nullptr) {
  __shared__ double sh[32];
  const int x = blockIdx.x * BX + threadIdx.x, y = blockIdx.y * BY + threadIdx.y;
  const int z0 = blockIdx.z * g.lz;
  const int tile = ((blockIdx.y * BY) / 32) * g.ntx + (blockIdx.x * BX) / 32;
  double fm = 0.0;
  for (int z = z0; z < z0 + g.lz; ++z) {
    const Nb o = neighbours(g, z, y, x);
    const bool uni = !w.w0 || w.uflag[z * g.ntiles + tile];
    const double xc = __ldg(xv + o.c);
    const double g0 = (xc - __ldg(xv + o.zm)) / g.h;
    const double g1 = (xc - __ldg(xv + o.ym)) / g.h;
    const double g2 = (xc - __ldg(xv + o.xm)) / g.h;
    const double u0 = __ldg(f.c0 + o.c) - (uni ? g0 : __ldg(w.w0 + o.c) * g0);
    const double u1 = __ldg(f.c1 + o.c) - (uni ? g1 : __ldg(w.w1 + o.c) * g1);
    const double u2 = __ldg(f.c2 + o.c) - (uni ? g2 : __ldg(w.w2 + o.c) * g2);
    u.c0[o.c] = u0;
    u.c1[o.c] = u1;
    u.c2[o.c] = u2;
    if (cp_dst) cp_dst[o.c] = __ldg(cp_src + o.c);
    if (Outflow) {
      const double q0 = (__ldg(xv + o.zp) - xc) / g.h;
      const double q1 = (__ldg(xv + o.yp) - xc) / g.h;
      const double q2 = (__ldg(xv + o.xp) - xc) / g.h;
      const double p0 = __ldg(f.c0 + o.zp) - (uni ? q0 : __ldg(w.w0 + o.zp) * q0);
      const double p1 = __ldg(f.c1 + o.yp) - (uni ? q1 : __ldg(w.w1 + o.yp) * q1);
      const double p2 = __ldg(f.c2 + o.xp) - (uni ? q2 : __ldg(w.w2 + o.xp) * q2);
      const double t0 = fmax(p0, 0.0) - fmin(u0, 0.0);
      const double t1 = fmax(p1, 0.0) - fmin(u1, 0.0);
      const double t2 = fmax(p2, 0.0) - fmin(u2, 0.0);
      fm = maxnan(fm, (t0 + t1) + t2);
    }
  }
  if (Outflow) {
    const double t = block_max(fm, sh);
    if (threadIdx.x == 0 && threadIdx.y == 0) part_max[(blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x] = t;
  }
}

// The outflow maximum of a given field (after the state is set from the host).
__global__ void __launch_bounds__(BT) outflow(const Geo g, const In3 u, double* __restrict__ part_max) {
  __shared__ double sh[32];
  const int x = blockIdx.x * BX + threadIdx.x, y = blockIdx.y * BY + threadIdx.y;
  const int z0 = blockIdx.z * g.lz;
  double fm = 0.0;
  for (int z = z0; z < z0 + g.lz; ++z) {
    const Nb o = neighbours(g, z, y, x);
    const double t0 = fmax(__ldg(u.c0 + o.zp), 0.0) - fmin(__ldg(u.c0 + o.c), 0.0);
    const double t1 = fmax(__ldg(u.c1 + o.yp), 0.0) - fmin(__ldg(u.c1 + o.c), 0.0);
    const double t2 = fmax(__ldg(u.c2 + o.xp), 0.0) - fmin(__ldg(u.c2 + o.c), 0.0);
    fm = maxnan(fm, (t0 + t1) + t2);
  }
  const double t = block_max(fm, sh);
  if (threadIdx.x == 0 && threadIdx.y == 0) part_max[(blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x] = t;
}

// ---------------------------------------------------------------- time step

// WaterLily's rule (b21.time_step "adaptive"): dt = coef / (F / h + 5 nu / h^2), F the largest
// outflow sum. One block of 256 threads; the maximum does not depend on the order.
__global__ void dt_adaptive(const double* __restrict__ part_max, int nparts, double coef, double h, double nu,
                            TimeState* ts) {
  __shared__ double sh[32];
  double m = 0.0;
  for (int b = threadIdx.x; b < nparts; b += blockDim.x) m = maxnan(m, part_max[b]);
  m = block_max(m, sh);
  if (threadIdx.x == 0) ts->dt = coef / (m / h + 5.0 * nu / (h * h));
}

// t += dt, the step's record, step += 1.
__global__ void step_end(TimeState* ts, const double* __restrict__ res, Hist hs) {
  if (threadIdx.x == 0) {
    TimeState s = *ts;
    s.t = s.t + s.dt;
    s.dt_prev = s.dt;
    s.nhist += 1;
    const int j = s.step % hs.cap;
    hs.t[j] = s.t;
    hs.dt[j] = s.dt;
#pragma unroll
    for (int q = 0; q < 6; ++q) hs.res[6 * j + q] = res[q];
    s.step += 1;
    *ts = s;
  }
}

// Coefficients of the extrapolated warm start (warm = 1) of this step, from rho = dt / dt_prev.
// Stage 1: phi1(n) ~ dt_n Q(t_n) and 2 phi2(n - 1) ~ dt_{n-1} Q(t_n), so x0 = 2 rho x2. Stage 2:
// phi2(n) ~ dt_n Q(t_{n+1}) / 2 with Q(t_{n+1}) ~ (1 + rho) Q(t_n) - rho Q(t_{n-1}), so
// x0 = (1 + rho) / 2 x1 - rho^2 / 2 x1p. Without history: the reference's 2 and 1/2.
__global__ void warm_coef(TimeState* ts) {
  if (threadIdx.x == 0) {
    TimeState s = *ts;
    if (s.nhist >= 1 && s.dt_prev > 0.0) {
      const double rho = s.dt / s.dt_prev;
      s.w1 = 2.0 * rho;
      s.w2a = 0.5 * (1.0 + rho);
      s.w2b = -0.5 * (rho * rho);
    } else {
      s.w1 = 2.0;
      s.w2a = 0.5;
      s.w2b = 0.0;
    }
    *ts = s;
  }
}

// ---------------------------------------------------------------- diagnostics

// Per block: sum u_c^2 (c = 0, 1, 2), sum w_c^2 with w the MAC curl on the edges
// (b21.enstrophy: w_c = d_a u_b - d_b u_a, (a, b, c) cyclic, backward differences), max |u_d|,
// max |D u|. part[q * nparts + block], q = 0..7.
__global__ void __launch_bounds__(BT) diag_parts(const Geo g, const In3 u, double* __restrict__ part, int nparts) {
  __shared__ double sh[32];
  const int x = blockIdx.x * BX + threadIdx.x, y = blockIdx.y * BY + threadIdx.y;
  const int z0 = blockIdx.z * g.lz;
  double s[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  double umax = 0.0, dmax = 0.0;
  for (int z = z0; z < z0 + g.lz; ++z) {
    const Nb o = neighbours(g, z, y, x);
    const double a0 = __ldg(u.c0 + o.c), a1 = __ldg(u.c1 + o.c), a2 = __ldg(u.c2 + o.c);
    s[0] = fma(a0, a0, s[0]);
    s[1] = fma(a1, a1, s[1]);
    s[2] = fma(a2, a2, s[2]);
    const double w0 = (a2 - __ldg(u.c2 + o.ym)) / g.h - (a1 - __ldg(u.c1 + o.xm)) / g.h;
    const double w1 = (a0 - __ldg(u.c0 + o.xm)) / g.h - (a2 - __ldg(u.c2 + o.zm)) / g.h;
    const double w2 = (a1 - __ldg(u.c1 + o.zm)) / g.h - (a0 - __ldg(u.c0 + o.ym)) / g.h;
    s[3] = fma(w0, w0, s[3]);
    s[4] = fma(w1, w1, s[4]);
    s[5] = fma(w2, w2, s[5]);
    umax = maxnan(umax, maxnan(fabs(a0), maxnan(fabs(a1), fabs(a2))));
    const double dv = (((__ldg(u.c0 + o.zp) - a0) + (__ldg(u.c1 + o.yp) - a1)) + (__ldg(u.c2 + o.xp) - a2)) / g.h;
    dmax = maxnan(dmax, fabs(dv));
  }
  const int b = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
#pragma unroll
  for (int q = 0; q < 6; ++q) {
    const double t = block_sum(s[q], sh);
    if (threadIdx.x == 0 && threadIdx.y == 0) part[q * nparts + b] = t;
  }
  const double tu = block_max(umax, sh);
  if (threadIdx.x == 0 && threadIdx.y == 0) part[6 * nparts + b] = tu;
  const double td = block_max(dmax, sh);
  if (threadIdx.x == 0 && threadIdx.y == 0) part[7 * nparts + b] = td;
}

// out = [E_k, enstrophy, max |u_d|, max |D u|, sum u_0^2, sum u_1^2, sum u_2^2, sum |w|^2].
__global__ void diag_fold(const double* __restrict__ part, int nparts, double cells, double* out) {
  __shared__ double sh[32];
  double tot[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    double v = 0.0;
    if (q < 6) {
      for (int b = threadIdx.x; b < nparts; b += blockDim.x) v += part[q * nparts + b];
      tot[q] = block_sum(v, sh);
    } else {
      for (int b = threadIdx.x; b < nparts; b += blockDim.x) v = maxnan(v, part[q * nparts + b]);
      tot[q] = block_max(v, sh);
    }
  }
  if (threadIdx.x == 0) {
    out[0] = 0.5 * ((tot[0] + tot[1]) + tot[2]) / cells;
    out[1] = 0.5 * ((tot[3] + tot[4]) + tot[5]) / cells;
    out[2] = tot[6];
    out[3] = tot[7];
    out[4] = tot[0];
    out[5] = tot[1];
    out[6] = tot[2];
    out[7] = (tot[3] + tot[4]) + tot[5];
  }
}

}  // namespace fluidcraft::step3d
