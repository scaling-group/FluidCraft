// Kernel B, red-black Gauss-Seidel for D(mu G phi) = g: the per-point arithmetic.
//
// The operator, its diagonal, the dead-cell rule and the colouring are those of
// fluidcraft.ref.multigrid (_level and the smoother of make_vcycle):
//   dead[i]  = mu_d[i] == 0 and mu_d[i + e_d] == 0 for every d
//   diag[i]  = -(sum_d (mu_d[i] + mu_d[i + e_d])) / h^2, or -c on dead cells, c = 2N / h^2
//   (A x)[i] = sum_d (mu_d[i + e_d] (x[i + e_d] - x[i]) - mu_d[i] (x[i] - x[i - e_d])) / h^2
//              - c dead[i] x[i]
//   half-sweep of colour C: x <- x + (g - A x) / diag on the cells of colour C,
//   red cells having an even index sum.
//
// The reference divides by h twice per flux and by diag in every update. Here
// the fluxes are summed and multiplied once by 1/h^2, and 1/diag is computed
// once per cell and call, so an update has no division; the results agree with
// the reference to rounding. src/smoother.cu only moves data; the file is
// compiled with --fmad=false.

#pragma once

namespace fluidcraft::kernels {

template <typename T>
struct RbgsCoeffs {
  T inv_hh;  // 1/h^2
  T c;       // dead-cell coefficient 2N / h^2
};

// mu[d] = mu_d[i], mup[d] = mu_d[i + e_d].
template <typename T, int N>
__device__ __forceinline__ bool rbgs_dead(const T (&mu)[N], const T (&mup)[N]) {
  bool dead = true;
#pragma unroll
  for (int d = 0; d < N; ++d) dead = dead && mu[d] == T(0) && mup[d] == T(0);
  return dead;
}

// 1 / diag[i]; `dead` is rbgs_dead(mu, mup), which a mover may compute once per cell.
template <typename T, int N>
__device__ __forceinline__ T rbgs_inverse_diagonal(const T (&mu)[N], const T (&mup)[N], bool dead,
                                                   const RbgsCoeffs<T>& k) {
  T s = mu[0] + mup[0];
#pragma unroll
  for (int d = 1; d < N; ++d) s = s + (mu[d] + mup[d]);
  const T diag = dead ? -k.c : (-s) * k.inv_hh;
  return T(1) / diag;
}

template <typename T, int N>
__device__ __forceinline__ T rbgs_inverse_diagonal(const T (&mu)[N], const T (&mup)[N],
                                                   const RbgsCoeffs<T>& k) {
  return rbgs_inverse_diagonal<T, N>(mu, mup, rbgs_dead<T, N>(mu, mup), k);
}

// (A x)[i] from x[i], x[i +- e_d] and the weights; `dead` as above.
template <typename T, int N>
__device__ __forceinline__ T rbgs_apply(T x, const T (&xp)[N], const T (&xm)[N], const T (&mu)[N],
                                        const T (&mup)[N], bool dead, const RbgsCoeffs<T>& k) {
  T flux = mup[0] * (xp[0] - x) - mu[0] * (x - xm[0]);
#pragma unroll
  for (int d = 1; d < N; ++d) flux = flux + (mup[d] * (xp[d] - x) - mu[d] * (x - xm[d]));
  return flux * k.inv_hh - (dead ? k.c * x : T(0));
}

template <typename T, int N>
__device__ __forceinline__ T rbgs_apply(T x, const T (&xp)[N], const T (&xm)[N], const T (&mu)[N],
                                        const T (&mup)[N], const RbgsCoeffs<T>& k) {
  return rbgs_apply<T, N>(x, xp, xm, mu, mup, rbgs_dead<T, N>(mu, mup), k);
}

// One forward update of a cell of the active colour.
template <typename T>
__device__ __forceinline__ T rbgs_update(T x, T g, T ax, T inv_diag) {
  return x + (g - ax) * inv_diag;
}

// Adjoint of one half-sweep at a cell of the other colour: (A t)[i], where the
// half-sweep's t = lambda / diag lives on the active colour, i.e. on the
// neighbours of i (tp[d] = t[i + e_d], tm[d] = t[i - e_d]); t[i] = 0.
template <typename T, int N>
__device__ __forceinline__ T rbgs_apply_to_neighbours(const T (&tp)[N], const T (&tm)[N],
                                                      const T (&mu)[N], const T (&mup)[N],
                                                      const RbgsCoeffs<T>& k) {
  T s = mup[0] * tp[0] + mu[0] * tm[0];
#pragma unroll
  for (int d = 1; d < N; ++d) s = s + (mup[d] * tp[d] + mu[d] * tm[d]);
  return s * k.inv_hh;
}

}  // namespace fluidcraft::kernels
