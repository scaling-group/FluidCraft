// The arithmetic of the fine-level operator of the 3D Poisson solver at one cell.
//
//   K x = -D(w G x) + c dead:   (K x)_i = diag_i x_i - (1/h^2) sum over the six faces of w_f x_nb(f)
//
// with diag_i = 6/h^2 on dead cells and (sum of the six face weights) / h^2 elsewhere; a cell whose
// six weights are all 1 takes the unit form 6/h^2 x_i - (1/h^2) (sum of the six neighbours). The
// order of the operations: the face pairs along axis 0, then 1, then 2, the weighted sum as one
// product and five explicit FMAs. Every fine-level kernel of cuda/poisson3d (fine.cuh: the diagonal of
// load_cell and phase_cell, the Gauss-Seidel values, the residuals, K p of the CG kernels) and the
// callers outside it that apply the operator once (the CG start of the 3D step and of the
// moving-body step) take the arithmetic from here.
//
// Arithmetic only: the callers load the values. The file is plain
// device code without loads or launches, compiled with --fmad=false like its callers.

#pragma once

namespace fluidcraft::poisson3d::op {

// Weights of a cell's six faces: a on the lower face along an axis (stored at the cell), b on the
// upper face (stored at the upper neighbour).
template <typename T>
struct Faces {
  T a0, b0, a1, b1, a2, b2;
};

// ((zm + zp) + (ym + yp)) + (xm + xp).
template <typename T>
__device__ __forceinline__ T unit_sum(T zm, T zp, T ym, T yp, T xm, T xp) {
  return ((zm + zp) + (ym + yp)) + (xm + xp);
}

// a0 zm + b0 zp + a1 ym + b1 yp + a2 xm + b2 xp: one product, then FMAs in that order.
template <typename T>
__device__ __forceinline__ T weighted_sum(const Faces<T>& w, T zm, T zp, T ym, T yp, T xm, T xp) {
  T s = w.a0 * zm;
  s = fma(w.b0, zp, s);
  s = fma(w.a1, ym, s);
  s = fma(w.b1, yp, s);
  s = fma(w.a2, xm, s);
  s = fma(w.b2, xp, s);
  return s;
}

// The diagonal: diagu (6/h^2) on a dead cell, the sum of the weights times ih2 (1/h^2) elsewhere.
template <typename T>
__device__ __forceinline__ T diagonal(const Faces<T>& w, bool dead, T diagu, T ih2) {
  return dead ? diagu : (((w.a0 + w.b0) + (w.a1 + w.b1)) + (w.a2 + w.b2)) * ih2;
}

// The diagonal with an extra term h^2 s joining the weights (the bounded patch's coupling, the zeroth-order
// term of the shift mode): diagu on a dead cell, (sum of the weights + extra) times ih2 elsewhere.
template <typename T>
__device__ __forceinline__ T diagonal_plus(const Faces<T>& w, bool dead, T extra, T diagu, T ih2) {
  return dead ? diagu : ((((w.a0 + w.b0) + (w.a1 + w.b1)) + (w.a2 + w.b2)) + extra) * ih2;
}

// (K x)_i of a cell whose six weights are 1.
template <typename T>
__device__ __forceinline__ T apply_unit(T diagu, T ih2, T xc, T zm, T zp, T ym, T yp, T xm, T xp) {
  return diagu * xc - ih2 * unit_sum(zm, zp, ym, yp, xm, xp);
}

// (K x)_i of a cell with its diagonal given.
template <typename T>
__device__ __forceinline__ T apply_with(T diag, T ih2, T xc, const Faces<T>& w, T zm, T zp, T ym, T yp, T xm,
                                        T xp) {
  return diag * xc - ih2 * weighted_sum(w, zm, zp, ym, yp, xm, xp);
}

// (K x)_i of any cell.
template <typename T>
__device__ __forceinline__ T apply_weighted(const Faces<T>& w, bool dead, T diagu, T ih2, T xc, T zm, T zp, T ym,
                                            T yp, T xm, T xp) {
  const T diag = diagonal(w, dead, diagu, ih2);
  return apply_with(diag, ih2, xc, w, zm, zp, ym, yp, xm, xp);
}

// The residual g - (K x)_i: unit weights, and with the diagonal given.
template <typename T>
__device__ __forceinline__ T residual_unit(T diagu, T ih2, T g, T xc, T zm, T zp, T ym, T yp, T xm, T xp) {
  return g - apply_unit(diagu, ih2, xc, zm, zp, ym, yp, xm, xp);
}
template <typename T>
__device__ __forceinline__ T residual_with(T diag, T ih2, T g, T xc, const Faces<T>& w, T zm, T zp, T ym, T yp, T xm,
                                           T xp) {
  return g - apply_with(diag, ih2, xc, w, zm, zp, ym, yp, xm, xp);
}

// The Gauss-Seidel value of a cell, x_i = (g + ih2 sum) / diag: unit weights (times invu = h^2 / 6), and with
// the diagonal given.
template <typename T>
__device__ __forceinline__ T relax_unit(T ih2, T invu, T g, T zm, T zp, T ym, T yp, T xm, T xp) {
  return fma(ih2, unit_sum(zm, zp, ym, yp, xm, xp), g) * invu;
}
template <typename T>
__device__ __forceinline__ T relax_with(T diag, T ih2, T g, const Faces<T>& w, T zm, T zp, T ym, T yp, T xm, T xp) {
  return fma(ih2, weighted_sum(w, zm, zp, ym, yp, xm, xp), g) / diag;
}

// Config::recip (the shift mode's V-cycle):
// the stored reciprocal of a diagonal, and the Gauss-Seidel values multiplied by it instead of divided by the
// diagonal. An arithmetic-form change, accepted by tolerance against relax_with and g / diag; with recip = 0 the
// callers keep the division.
template <typename T>
__device__ __forceinline__ T reciprocal(T diag) {
  return T(1) / diag;
}
template <typename T>
__device__ __forceinline__ T relax_with_recip(T rdiag, T ih2, T g, const Faces<T>& w, T zm, T zp, T ym, T yp, T xm,
                                              T xp) {
  return fma(ih2, weighted_sum(w, zm, zp, ym, yp, xm, xp), g) * rdiag;
}
// The first half-sweep from zero: g * rdiag (the division's form is g / diag).
template <typename T>
__device__ __forceinline__ T relax_first_recip(T rdiag, T g) {
  return g * rdiag;
}

}  // namespace fluidcraft::poisson3d::op
