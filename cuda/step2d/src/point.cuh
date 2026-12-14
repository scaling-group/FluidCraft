// Per-point arithmetic of the 2D step (Arithmetic in device functions,
// data movement in the kernels). 2D, cell-centred MAC grid of fluidcraft.ref.grid.
//
// Every function states the reference expression it evaluates. The files are compiled
// with --fmad=false: products and sums round separately unless fma() is written.

#pragma once

#include "types.h"
#include "fluidcraft/advect.cuh"
#include "fluidcraft/bdim_mix.cuh"

namespace fluidcraft::step2d {

__device__ __forceinline__ int wrapi(int i, int n) { return i < 0 ? i + n : (i >= n ? i - n : i); }

__device__ __forceinline__ int64_t at(const Lv& l, int i0, int i1) {
  return static_cast<int64_t>(i0) * l.n1 + i1;
}

// ---------------------------------------------------------------- boundary fill

// Batched environments: the helpers below take ENV = true in the kernels of a batch with per-environment data
// (Config::env_nu, env_bc); every such kernel runs environment blockIdx.z, so with b.env the environment's offset is
// applied where a side line or an outflow speed is read. ENV = false is the code without batched data.
template <bool ENV = false>
__device__ __forceinline__ double side_velocity(const BcOf<ENV>& b, int d, int s, int comp, int other) {
  const double* p = b.v[d][s][comp];
  if constexpr (ENV) {
    if (!p) return 0.0;
    if (b.env) p += static_cast<int64_t>(blockIdx.z) * b.vstride[d];
    return p[other];
  } else {
    return p ? p[other] : 0.0;
  }
}

template <bool ENV = false>
__device__ __forceinline__ double outflow_speed(const BcOf<ENV>& b, int d, int s) {
  if constexpr (ENV) return b.env ? b.speed_env[4 * static_cast<int64_t>(blockIdx.z) + 2 * d + s] : b.speed[d][s];
  return b.speed[d][s];
}

// The ghost-fill operations of one bounded direction d (boundary.make_fill), applied at
// (comp, i0, i1) to the field `src`. Within one direction the operations touch disjoint
// locations and read only locations no operation of that direction writes, so the group
// is a pure map of its input; the directions are applied in order 0, 1.
template <bool ENV = false, class Src>
__device__ __forceinline__ double fill_group(const BcOf<ENV>& b, int d, int comp, int i0, int i1,
                                             const Src& src) {
  if (b.periodic[d]) return src(comp, i0, i1);
  const int k = d == 0 ? i0 : i1;
  const int other = d == 0 ? i1 : i0;
  const int g = b.g[d], n = b.n[d];
  if (comp == d) {                       // normal component: exterior zero, boundary face set
    if (k < g || k > g + n) return 0.0;
    if (k == g || k == g + n) {
      const int s = k == g ? 0 : 1;
      const int kind = b.kind[d][s];
      if (kind == kWallKind || kind == kInflowKind) return side_velocity<ENV>(b, d, s, comp, other);
      if (kind == kSlipKind) return 0.0;
    }
    return src(comp, i0, i1);
  }
  if (k < g - 1 || k > g + n) return 0.0;  // tangential: deeper layers zero
  if (k == g - 1 || k == g + n) {          // first ghost layer from the inner value
    const int s = k == g - 1 ? 0 : 1;
    const int kin = s == 0 ? k + 1 : k - 1;
    const double inner = d == 0 ? src(comp, kin, i1) : src(comp, i0, kin);
    const int kind = b.kind[d][s];
    if (kind == kWallKind || kind == kInflowKind)
      return 2.0 * side_velocity<ENV>(b, d, s, comp, other) - inner;
    return inner;                          // slip, outflow: zero normal gradient
  }
  return src(comp, i0, i1);
}

// Raw reads of a two-component face field of one environment.
struct RawField {
  const double* c[2];
  int n1;
  __device__ __forceinline__ double operator()(int comp, int i0, int i1) const {
    return c[comp][static_cast<int64_t>(i0) * n1 + i1];
  }
};

template <bool ENV, class F>
struct Group0 {
  const BcOf<ENV>* b;
  F raw;
  __device__ __forceinline__ double operator()(int comp, int i0, int i1) const {
    return fill_group<ENV>(*b, 0, comp, i0, i1, raw);
  }
};

// fill(u)[comp][i0, i1] of boundary.make_fill, exactly, for any location; `raw` reads u.
template <bool ENV = false, class F>
__device__ __forceinline__ double fill_value(const BcOf<ENV>& b, int comp, int i0, int i1, const F& raw) {
  return fill_group<ENV>(b, 1, comp, i0, i1, Group0<ENV, F>{&b, raw});
}

// Whether fill may change (comp, i0, i1): outside the interior of some bounded direction.
__device__ __forceinline__ bool fill_touches(const BcDev& b, int comp, int i0, int i1) {
  for (int d = 0; d < 2; ++d) {
    if (b.periodic[d]) continue;
    const int k = d == 0 ? i0 : i1;
    const int g = b.g[d], n = b.n[d];
    if (comp == d ? (k <= g || k >= g + n) : (k < g || k >= g + n)) return true;
  }
  return false;
}

// Whether every location within `r` cells of (i0, i1) is interior in every bounded direction
// (fill leaves all of them alone, so reading u raw is reading fill(u)).
__device__ __forceinline__ bool deep_interior(const BcDev& b, int i0, int i1, int r) {
  for (int d = 0; d < 2; ++d) {
    if (b.periodic[d]) continue;
    const int k = d == 0 ? i0 : i1;
    if (k - r <= b.g[d] || k + r >= b.g[d] + b.n[d] - 1) return false;
  }
  return true;
}

// Faces the momentum equation advances (boundary.unknown_faces = grid.face_mask).
__device__ __forceinline__ bool unknown_face(const BcDev& b, int comp, int i0, int i1) {
  for (int d = 0; d < 2; ++d) {
    if (b.periodic[d]) continue;
    const int k = d == 0 ? i0 : i1;
    const int g = b.g[d], n = b.n[d];
    if (comp == d ? !(k > g && k < g + n) : !(k >= g && k < g + n)) return false;
  }
  return true;
}

// Side s of direction comp if (comp, i0, i1) is a boundary face of an outflow side, else -1.
__device__ __forceinline__ int outflow_side(const BcDev& b, int comp, int i0, int i1) {
  const int d = comp;
  if (b.periodic[d]) return -1;
  const int k = d == 0 ? i0 : i1;
  int s = -1;
  if (k == b.g[d] && b.kind[d][0] == kOutflowKind) s = 0;
  if (k == b.g[d] + b.n[d] && b.kind[d][1] == kOutflowKind) s = 1;
  if (s < 0) return -1;
  const int e = 1 - d;
  if (!b.periodic[e]) {
    const int ke = e == 0 ? i0 : i1;
    if (ke < b.g[e] || ke >= b.g[e] + b.n[e]) return -1;
  }
  return s;
}

// ---------------------------------------------------------------- momentum right-hand side

struct MomentumCoeffs {
  double quarter_inv_h, inv_hh, nu, h;
  int scheme;   // convection: 0 central (ops.convection_central), 1 quick, 2 quick_limited (periodic grids only)
};

// `nu_env`: the viscosity per environment (Config::env_nu), or nullptr: k.nu for every environment.
__device__ __forceinline__ MomentumCoeffs coeffs_of_env(const MomentumCoeffs& k, const double* nu_env, int e) {
  MomentumCoeffs out = k;
  if (nu_env) out.nu = nu_env[e];
  return out;
}

constexpr int kCentral = 0, kQuick = 1, kQuickLimited = 2;

// Kernel A's stencil pattern of component m at face (i0, i1), read through `v`
// (periodic indices, as jnp.roll).
template <class V>
__device__ __forceinline__ Pattern<double, 2> load_pattern(const V& v, int m, int i0, int i1,
                                                          int n0, int n1) {
  Pattern<double, 2> p;
  p.c = v(m, i0, i1);
  p.up[0] = v(m, wrapi(i0 + 1, n0), i1);
  p.dn[0] = v(m, wrapi(i0 - 1, n0), i1);
  p.up[1] = v(m, i0, wrapi(i1 + 1, n1));
  p.dn[1] = v(m, i0, wrapi(i1 - 1, n1));
  const int e = 1 - m;
  const int am0 = wrapi(i0 - (m == 0), n0), am1 = wrapi(i1 - (m == 1), n1);   // i - e_m
  const int ap0 = wrapi(i0 + (e == 0), n0), ap1 = wrapi(i1 + (e == 1), n1);   // i + e_e
  const int apm0 = wrapi(i0 + (e == 0) - (m == 0), n0), apm1 = wrapi(i1 + (e == 1) - (m == 1), n1);
  p.o[e] = v(e, i0, i1);
  p.o_m[e] = v(e, am0, am1);
  p.o_p[e] = v(e, ap0, ap1);
  p.o_pm[e] = v(e, apm0, apm1);
  p.o[m] = p.o_m[m] = p.o_p[m] = p.o_pm[m] = 0.0;
  return p;
}

// -N(u)_m + nu (L u)_m (stepper.make_rhs with ops.convection_central), in kernel A's
// arrangement (advect_forward_point): the sums of the averaged velocities are kept
// without the halves, 1/(4h) and 1/h^2 are applied once. Agrees with the reference to
// rounding.
__device__ __forceinline__ double momentum_rhs(const Pattern<double, 2>& u, int m,
                                               const MomentumCoeffs& k) {
  double acc = 0.0;
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    double term;
    if (e == m) {
      const double s0 = u.c + u.up[m];
      const double sm = u.dn[m] + u.c;
      term = fma(s0, s0, -(sm * sm));
    } else {
      const double a0 = u.o[e] + u.o_m[e];
      const double b0 = u.c + u.dn[e];
      const double a1 = u.o_p[e] + u.o_pm[e];
      const double b1 = u.up[e] + u.c;
      term = fma(a1, b1, -(a0 * b0));
    }
    acc = e == 0 ? term : acc + term;
  }
  const double conv = acc * k.quarter_inv_h;
  const double lap = laplacian_sum<double, 2>(u) * k.inv_hh;
  return fma(k.nu, lap, -conv);
}

// ---- the upwind-biased schemes (fluidcraft.ref.ops.make_convection_upwind), periodic grids

__device__ __forceinline__ double median3(double a, double b, double c) {
  return fmax(fmin(a, b), fmin(fmax(a, b), c));
}

// ops._face_quick / ops._face_quick_limited: the advected value at a flux point from its upwind
// neighbour c, its downwind neighbour dn and the next value upwind, up.
__device__ __forceinline__ double face_value(int scheme, double up, double c, double dn) {
  const double q = 0.125 * ((6.0 * c + 3.0 * dn) - up);
  if (scheme == kQuick) return q;
  return median3(q, c, median3(10.0 * c - 9.0 * up, c, dn));
}

// -N(u)_m + nu (L u)_m with N of ops.make_convection_upwind(face_value) at face (m, i0, i1), read
// through `v` with periodic indices: the fluxes sit where those of the central scheme sit and are
// advected by the same averages; the advected value at a flux point is face_value on the side the
// advecting velocity comes from. For the direction e the lower flux point lies between
// u_m[i - e_e] and u_m[i], the upper one between u_m[i] and u_m[i + e_e]. Out of line: nine
// points per component, and the central scheme's code must stay as it is.
template <class V>
__device__ __noinline__ double momentum_rhs_upwind(const V& v, int m, int i0, int i1, int n0, int n1,
                                                   const MomentumCoeffs& k) {
  const double c = v(m, i0, i1);
  const double two_c = 2.0 * c;
  const int m0 = m == 0, m1 = m == 1;
  double acc = 0.0, lap = 0.0;
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int e0 = e == 0, e1 = e == 1;
    const double up1 = v(m, wrapi(i0 + e0, n0), wrapi(i1 + e1, n1));
    const double dn1 = v(m, wrapi(i0 - e0, n0), wrapi(i1 - e1, n1));
    const double up2 = v(m, wrapi(i0 + 2 * e0, n0), wrapi(i1 + 2 * e1, n1));
    const double dn2 = v(m, wrapi(i0 - 2 * e0, n0), wrapi(i1 - 2 * e1, n1));
    double a_lo, a_hi;
    if (e == m) {
      a_hi = 0.5 * (c + up1);
      a_lo = 0.5 * (dn1 + c);
    } else {
      a_lo = 0.5 * (v(e, i0, i1) + v(e, wrapi(i0 - m0, n0), wrapi(i1 - m1, n1)));
      a_hi = 0.5 * (v(e, wrapi(i0 + e0, n0), wrapi(i1 + e1, n1)) +
                    v(e, wrapi(i0 + e0 - m0, n0), wrapi(i1 + e1 - m1, n1)));
    }
    const double b_hi = a_hi >= 0.0 ? face_value(k.scheme, dn1, c, up1) : face_value(k.scheme, up2, up1, c);
    const double b_lo = a_lo >= 0.0 ? face_value(k.scheme, dn2, dn1, c) : face_value(k.scheme, up1, c, dn1);
    const double term = (a_hi * b_hi - a_lo * b_lo) / k.h;
    acc = e == 0 ? term : acc + term;
    const double l = (up1 + dn1) - two_c;
    lap = e == 0 ? l : lap + l;
  }
  return fma(k.nu, lap * k.inv_hh, -acc);
}

// The right-hand side of an unknown face whose stencil reads the field as it is: the central
// scheme's pattern, or the upwind-biased scheme of MomentumCoeffs::scheme.
template <class V>
__device__ __forceinline__ double rhs_plain(const V& v, int m, int i0, int i1, int n0, int n1,
                                            const MomentumCoeffs& k) {
  if (k.scheme != kCentral) return momentum_rhs_upwind(v, m, i0, i1, n0, n1, k);
  return momentum_rhs(load_pattern(v, m, i0, i1, n0, n1), m, k);
}

// R(u) at face (comp, i0, i1) of the bounded step (boundary._momentum_parts with no
// closure): the fluid right-hand side of fill(u) on the unknown faces, the convective
// rate -U_c (u - u_inner) / h on outflow faces, zero elsewhere. With bounded = 0 every
// face is unknown and u is read as is (stepper.make_immersed_step).
template <bool ENV, class F>
struct FilledField {
  const BcOf<ENV>* b;
  F raw;
  __device__ __forceinline__ double operator()(int comp, int i0, int i1) const {
    return fill_value<ENV>(*b, comp, i0, i1, raw);
  }
};

// R(u) near the domain boundary: the stencil reads fill(u). Out of line, so that the code of
// the common interior path stays small.
template <bool ENV, class F>
__device__ __noinline__ double rhs_boundary(const BcOf<ENV>& b, const F& u, int comp, int i0, int i1, int n0, int n1,
                                            const MomentumCoeffs& k) {
  if (unknown_face(b, comp, i0, i1)) {
    const FilledField<ENV, F> v{&b, u};
    return momentum_rhs(load_pattern(v, comp, i0, i1, n0, n1), comp, k);
  }
  const int s = outflow_side(b, comp, i0, i1);
  if (s >= 0) {
    const int d = comp;
    const int k0 = d == 0 ? (s ? i0 - 1 : i0 + 1) : i0;
    const int k1 = d == 1 ? (s ? i1 - 1 : i1 + 1) : i1;
    const double inner = u(comp, k0, k1);
    return (-outflow_speed<ENV>(b, d, s)) * (u(comp, i0, i1) - inner) / k.h;
  }
  return 0.0;
}

// R(u) for a field that already holds fill(u) everywhere (the state, and the stage-1 velocity
// after its projection kernel): raw reads are the reads of fill(u), so only the masks remain.
template <bool ENV = false, class F>
__device__ __forceinline__ double rhs_filled(const BcOf<ENV>& b, int bounded, const F& u, int comp, int i0, int i1,
                                             int n0, int n1, const MomentumCoeffs& k) {
  if (!bounded || unknown_face(b, comp, i0, i1)) return rhs_plain(u, comp, i0, i1, n0, n1, k);
  const int s = outflow_side(b, comp, i0, i1);
  if (s < 0) return 0.0;
  const int d = comp;
  const int k0 = d == 0 ? (s ? i0 - 1 : i0 + 1) : i0;
  const int k1 = d == 1 ? (s ? i1 - 1 : i1 + 1) : i1;
  return (-outflow_speed<ENV>(b, d, s)) * (u(comp, i0, i1) - u(comp, k0, k1)) / k.h;
}

template <bool ENV = false, class F>
__device__ __forceinline__ double rhs_at(const BcOf<ENV>& b, int bounded, const F& u, int comp, int i0,
                                         int i1, int n0, int n1, const MomentumCoeffs& k) {
  // away from the domain boundary the face is unknown and its stencil reads interior values only
  if (!bounded || deep_interior(b, i0, i1, 2)) return rhs_plain(u, comp, i0, i1, n0, n1, k);
  return rhs_boundary<ENV>(b, u, comp, i0, i1, n0, n1, k);
}

// ---------------------------------------------------------------- weighted Poisson operator

// (K x)[i] for K = -D(w G .) + c dead (poisson.weighted_operator negated, multigrid level 0):
//   flux_d = w_d (x - x[i - e_d]) / h, D flux = sum_d (flux_d[i + e_d] - flux_d[i]) / h.
template <typename T>
__device__ __forceinline__ T kop_face(T xc, T xm0, T xp0, T xm1, T xp1, T w0, T w0p, T w1, T w1p,
                                      bool dead, T h, T c) {
  const T g0 = (xc - xm0) / h, g0p = (xp0 - xc) / h;
  const T g1 = (xc - xm1) / h, g1p = (xp1 - xc) / h;
  const T div = ((w0p * g0p - w0 * g0) + (w1p * g1p - w1 * g1)) / h;
  return -(div - c * (dead ? xc : T(0)));
}

// The same operator arranged for few instructions (no division; 1/h^2 applied once).
template <typename T>
__device__ __forceinline__ T kop_face_fast(T xc, T xm0, T xp0, T xm1, T xp1, T w0, T w0p, T w1,
                                           T w1p, bool dead, T inv_hh, T c) {
  T s = w0 * (xc - xm0) - w0p * (xp0 - xc);
  s = s + (w1 * (xc - xm1) - w1p * (xp1 - xc));
  return dead ? fma(s, inv_hh, c * xc) : s * inv_hh;
}

}  // namespace fluidcraft::step2d
