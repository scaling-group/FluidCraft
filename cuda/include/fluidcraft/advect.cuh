// Kernel A, the fused advection-diffusion predictor: the per-point arithmetic.
//
//   f = u + dt (-N(u) + nu L u)
//
// N is fluidcraft.ref.ops.convection_central (conservative, second-order central)
// and L is fluidcraft.ref.ops.laplacian, both on the periodic MAC grid where u_m
// lives on the lower m-faces. The forward, tangent and adjoint functions below
// are the whole numerical content of kernel A; src/advect.cu only moves data.
//
// The terms are those of the reference (and, for the tangent, of the JVP rules
// JAX applies to it), arranged for few instructions: kernel A was
// compute-bound (P0 runs: 24 IEEE divisions per thread in
// the float32 forward, 35% of the bandwidth ceiling).
// * Every flux is a product of two averages (a + b) / 2. The sums are kept
//   without the halves and the common 1/4 joins 1/h in one multiplication
//   after the flux differences are summed; the Laplacian is multiplied by 1/h^2.
// * Products and the final update use explicit FMA (the file is compiled with
//   --fmad=false, so nothing else is contracted).
// The results agree with the reference to rounding.

#pragma once

namespace fluidcraft {

// One vector field around face i of component m. The own component m is read
// at i and i +- e_k; every other component e at i, i - e_m, i + e_e and
// i + e_e - e_m (the entries with e == m are unused).
template <typename T, int N>
struct Pattern {
  T c, up[N], dn[N];
  T o[N], o_m[N], o_p[N], o_pm[N];
};

template <typename T>
struct AdvectCoeffs {
  T quarter_inv_h, inv_hh, nu, dt;  // 1/(4h) and 1/h^2, rounded once from double
};

// Sum over k of (x[i + e_k] + x[i - e_k] - 2 x[i]), before the scaling by 1/h^2.
template <typename T, int N>
__device__ __forceinline__ T laplacian_sum(const Pattern<T, N>& p) {
  const T two_c = T(2) * p.c;
  T lap = (p.up[0] + p.dn[0]) - two_c;
#pragma unroll
  for (int k = 1; k < N; ++k) lap = lap + ((p.up[k] + p.dn[k]) - two_c);
  return lap;
}

// f_m at face i.
template <typename T, int N>
__device__ __forceinline__ T advect_forward_point(const Pattern<T, N>& u, int m,
                                                  const AdvectCoeffs<T>& k) {
  T acc = T(0);
#pragma unroll
  for (int e = 0; e < N; ++e) {
    T term;
    if (e == m) {
      const T s0 = u.c + u.up[m];   // 2c at the cell centre i
      const T sm = u.dn[m] + u.c;   // 2c at the cell centre i - e_m
      term = fma(s0, s0, -(sm * sm));
    } else {
      const T a0 = u.o[e] + u.o_m[e];     // 2 x advecting u_e on the lower e-face
      const T b0 = u.c + u.dn[e];         // 2 x advected u_m on the lower e-face
      const T a1 = u.o_p[e] + u.o_pm[e];  // the same on the upper e-face
      const T b1 = u.up[e] + u.c;
      term = fma(a1, b1, -(a0 * b0));
    }
    acc = e == 0 ? term : acc + term;
  }
  const T conv = acc * k.quarter_inv_h;
  const T lap = laplacian_sum<T, N>(u) * k.inv_hh;
  return fma(k.dt, fma(k.nu, lap, -conv), u.c);
}

// df_m = v_m + dt (-N'(u) v + nu L v)_m at face i.
template <typename T, int N>
__device__ __forceinline__ T advect_tangent_point(const Pattern<T, N>& u, const Pattern<T, N>& v,
                                                  int m, const AdvectCoeffs<T>& k) {
  T acc = T(0);
#pragma unroll
  for (int e = 0; e < N; ++e) {
    T term;
    if (e == m) {
      const T s0 = u.c + u.up[m];
      const T sm = u.dn[m] + u.c;
      const T ds0 = v.c + v.up[m];
      const T dsm = v.dn[m] + v.c;
      term = T(2) * fma(s0, ds0, -(sm * dsm));  // d(c^2) = 2 c dc
    } else {
      const T a0 = u.o[e] + u.o_m[e];
      const T b0 = u.c + u.dn[e];
      const T a1 = u.o_p[e] + u.o_pm[e];
      const T b1 = u.up[e] + u.c;
      const T da0 = v.o[e] + v.o_m[e];
      const T db0 = v.c + v.dn[e];
      const T da1 = v.o_p[e] + v.o_pm[e];
      const T db1 = v.up[e] + v.c;
      term = fma(da1, b1, a1 * db1) - fma(da0, b0, a0 * db0);  // d(ab) = da b + a db
    }
    acc = e == 0 ? term : acc + term;
  }
  const T dconv = acc * k.quarter_inv_h;
  const T lap = laplacian_sum<T, N>(v) * k.inv_hh;
  return fma(k.dt, fma(k.nu, lap, -dconv), v.c);
}

// ubar_m = w_m + dt (-N'(u)^T w + nu L w)_m at face i: the transposed stencil,
// gathering the flux cotangents of every flux that face i contributes to.
template <typename T, int N>
__device__ __forceinline__ T advect_adjoint_point(const Pattern<T, N>& u, const Pattern<T, N>& w,
                                                  int m, const AdvectCoeffs<T>& k) {
  // Flux c^2 at the cell centres i and i - e_m: cotangent 2c x (w difference).
  const T s0 = u.c + u.up[m];
  const T sm = u.dn[m] + u.c;
  const T g0 = w.c - w.up[m];
  const T gm = w.dn[m] - w.c;
  T acc = T(2) * fma(s0, g0, sm * gm);
#pragma unroll
  for (int e = 0; e < N; ++e) {
    if (e == m) continue;
    // u_e summed along m on the lower and upper e-faces of the control volume:
    // the advecting velocity of the (m, e) flux and the advected one of the (e, m) flux.
    const T a0 = u.o[e] + u.o_m[e];
    const T a1 = u.o_p[e] + u.o_pm[e];
    // Cotangent differences of the (m, e) flux (from w_m) and the (e, m) flux (from w_e)
    // on the lower and upper e-faces.
    const T g0e = (w.dn[e] - w.c) + (w.o_m[e] - w.o[e]);
    const T g1e = (w.c - w.up[e]) + (w.o_pm[e] - w.o_p[e]);
    acc = acc + fma(a0, g0e, a1 * g1e);
  }
  const T nt = acc * k.quarter_inv_h;
  const T lap = laplacian_sum<T, N>(w) * k.inv_hh;
  return fma(k.dt, fma(k.nu, lap, -nt), w.c);
}

}  // namespace fluidcraft
