// Kernel C, BDIM mixing: the per-point arithmetic.
//
// These device functions are the whole numerical content of the kernel. The
// kernels in src/bdim_mix.cu only move data to and from them, so a new data
// movement scheme must reproduce their results bit for bit.
//
// The operation order follows fluidcraft.ref.bdim.mix:
//   ddn = (sum_e mu1n_e * (g[i+e] - g[i-e])) / (2h)
//   u   = mu0 * f + (1 - mu0) * b + ddn
// The kernels are compiled with --fmad=false, so nothing is contracted to FMA.

#pragma once

namespace fluidcraft {

// u for one component at one face. gp[e] = g[i + e_e], gm[e] = g[i - e_e], g = f - b.
template <typename T, int N>
__device__ __forceinline__ T bdim_mix_point(T f, T b, T mu0, const T (&mu1n)[N],
                                            const T (&gp)[N], const T (&gm)[N], T two_h) {
  T acc = mu1n[0] * (gp[0] - gm[0]);
#pragma unroll
  for (int e = 1; e < N; ++e) acc = acc + mu1n[e] * (gp[e] - gm[e]);
  return mu0 * f + (T(1) - mu0) * b + acc / two_h;
}

// Cotangents of f and b for one component at one face, from the cotangent w of u.
// qm[e] = (w mu1n_e)[i - e_e], qp[e] = (w mu1n_e)[i + e_e]: the transposed
// central difference, still a gather.
template <typename T, int N>
__device__ __forceinline__ void bdim_mix_adjoint_point(T w, T mu0, const T (&qm)[N],
                                                       const T (&qp)[N], T two_h,
                                                       T& ct_f, T& ct_b) {
  T acc = qm[0] - qp[0];
#pragma unroll
  for (int e = 1; e < N; ++e) acc = acc + (qm[e] - qp[e]);
  const T ct_g = acc / two_h;
  ct_f = mu0 * w + ct_g;
  ct_b = (T(1) - mu0) * w - ct_g;
}

}  // namespace fluidcraft
