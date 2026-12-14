// Generic fine-level kernels of the 3D Poisson solver: the fallback for GPUs on which the streaming kernels of
// fine.cuh do not fit.
//
// pre, post and dir keep several planes of a 32 x 32 tile with its halo in shared memory and need 74 to 190 KB per
// block (fine.cuh: pre_smem_bytes, post_smem_bytes, dir_smem_bytes); the A40 and the GeForce RTX 30 to 50 series
// allow 99 KB. These kernels do the same work with one thread per cell, global memory only and one launch per
// half-sweep:
//
//   pre    hs<FIRST> (red cells from zero, black cells 0), hs (black), hs (red), hs (black), residual, restrict
//   post   dot (r.z_old), prolong (z = x_mg + P e), hs (black), hs (red), hs (black), hs (red), dot (r.z)
//   dir    dir_p (p = z + beta p_old), dir_pkp (the partial sums of p.Kp)
//
// The arithmetic of a cell is the streaming kernels': operator.cuh through load_cell and phase_cell, the same
// unit-weight test (the flag of the cell's own tile and plane), the same order of the sweeps, the same restriction
// (weights 1/4, 3/4, 3/4, 1/4 per axis, x first, then y, then axis 0, times 1/8) and prolongation (axis 0, then y,
// then x). The V-cycle therefore equals the streaming one to rounding: the streaming kernels compute the halo
// cells of a tile with that tile's flag, these with the flag of the tile that owns the cell. The partial sums go
// to the same number of entries (nb), summed in another order.

#pragma once

#include "fine.cuh"

namespace fluidcraft::poisson3d::fine::fallback {

constexpr int kThreads = 256;

// A cell, its in-plane and axis-0 neighbours (periodic indexing, as everywhere on the fine level) and the
// unit-weight flag of its tile at its plane.
struct At {
  int64_t i, zm, zp, ym, yp, xm, xp;
  int flag, colour;  // colour 0: red ((z + y + x) even)
};

template <typename T>
__device__ __forceinline__ At at(const Geom<T>& f, int64_t i) {
  At a;
  a.i = i;
  const int x = static_cast<int>(i % f.n2);
  const int64_t q = i / f.n2;
  const int y = static_cast<int>(q % f.n1), z = static_cast<int>(q / f.n1);
  const int64_t n12 = static_cast<int64_t>(f.n1) * f.n2;
  const int64_t pl = z * n12, row = static_cast<int64_t>(y) * f.n2;
  a.zm = wrap1(z - 1, f.n0) * n12 + row + x;
  a.zp = wrap1(z + 1, f.n0) * n12 + row + x;
  a.ym = pl + static_cast<int64_t>(wrap1(y - 1, f.n1)) * f.n2 + x;
  a.yp = pl + static_cast<int64_t>(wrap1(y + 1, f.n1)) * f.n2 + x;
  a.xm = pl + row + wrap1(x - 1, f.n2);
  a.xp = pl + row + wrap1(x + 1, f.n2);
  a.flag = f.uflag[static_cast<int64_t>(z) * f.ntiles + (y / TT) * f.ntx + x / TT];
  a.colour = (z + y + x) & 1;
  return a;
}

// The cell of load_cell (its six weights and diagonal), or the phase constants (B = 1, flag 2).
template <typename T, int B>
__device__ __forceinline__ Cell<T> cell_at(const Geom<T>& f, const At& a) {
  if (B && a.flag == 2) return phase_cell(f);
  return load_cell<T, B>(f, a.i, a.zp, a.yp, a.xp);
}

// One half-sweep of red-black Gauss-Seidel on x with right-hand side g (the CG residual, float64).
// FIRST = 1: the first half-sweep of pre from x = 0 (red cells g / diag, black cells 0); colour is not used.
// R = 1 (Config::recip): multiply by the stored reciprocal of the diagonal.
template <typename T, int B, int R, int FIRST>
__global__ void __launch_bounds__(kThreads) hs(const Geom<T> f, const double* __restrict__ g, T* x, int colour) {
  const int64_t n = static_cast<int64_t>(f.n0) * f.n1 * f.n2;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const At a = at(f, i);
    if (FIRST) {
      if (a.colour != 0) {
        x[i] = T(0);
        continue;
      }
    } else if (a.colour != colour) {
      continue;
    }
    const T gv = static_cast<T>(g[i]);
    T v;
    if (FIRST) {
      if (a.flag == 1) {
        v = gv * f.invu;
      } else if (R) {
        v = op::relax_first_recip(f.rdiag[i], gv);
      } else {
        v = gv / cell_at<T, B>(f, a).diag;
      }
    } else {
      const T zm = x[a.zm], zp = x[a.zp], ym = x[a.ym], yp = x[a.yp], xm = x[a.xm], xp = x[a.xp];
      if (a.flag == 1) {
        v = op::relax_unit(f.ih2, f.invu, gv, zm, zp, ym, yp, xm, xp);
      } else {
        const Cell<T> c = cell_at<T, B>(f, a);
        v = R ? op::relax_with_recip(f.rdiag[i], f.ih2, gv, faces(c), zm, zp, ym, yp, xm, xp)
              : op::relax_with(c.diag, f.ih2, gv, faces(c), zm, zp, ym, yp, xm, xp);
      }
    }
    x[i] = v;
  }
}

// res = g - K x (0 on dead cells), the residual of pre.
template <typename T, int B>
__global__ void __launch_bounds__(kThreads) residual(const Geom<T> f, const double* __restrict__ g,
                                                     const T* __restrict__ x, T* __restrict__ res) {
  const int64_t n = static_cast<int64_t>(f.n0) * f.n1 * f.n2;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const At a = at(f, i);
    const T gv = static_cast<T>(g[i]), xv = x[i];
    const T zm = x[a.zm], zp = x[a.zp], ym = x[a.ym], yp = x[a.yp], xm = x[a.xm], xp = x[a.xp];
    T r;
    if (a.flag == 1) {
      r = op::residual_unit(f.diagu, f.ih2, gv, xv, zm, zp, ym, yp, xm, xp);
    } else {
      const Cell<T> c = cell_at<T, B>(f, a);
      r = c.dead ? T(0) : op::residual_with(c.diag, f.ih2, gv, xv, faces(c), zm, zp, ym, yp, xm, xp);
    }
    res[i] = r;
  }
}

// gc = R res: the full-weighting restriction of pre, per coarse cell (I, Y, X) over the fine cells 2I - 1 .. 2I + 2
// of each axis.
template <typename T>
__global__ void __launch_bounds__(kThreads) restrict_fine(const Geom<T> f, const T* __restrict__ res,
                                                          T* __restrict__ gc) {
  const int cn0 = f.n0 / 2, cn1 = f.n1 / 2, cn2 = f.n2 / 2;
  const int64_t n = static_cast<int64_t>(cn0) * cn1 * cn2;
  const T W[4] = {T(0.25), T(0.75), T(0.75), T(0.25)};
  for (int64_t ic = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; ic < n;
       ic += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int X = static_cast<int>(ic % cn2);
    const int64_t q = ic / cn2;
    const int Y = static_cast<int>(q % cn1), I = static_cast<int>(q / cn1);
    int xs[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) xs[t] = wrap1(2 * X - 1 + t, f.n2);
    T acc = T(0);
#pragma unroll
    for (int tz = 0; tz < 4; ++tz) {
      const int64_t pl = static_cast<int64_t>(wrap1(2 * I - 1 + tz, f.n0)) * f.n1;
      T r2 = T(0);
#pragma unroll
      for (int ty = 0; ty < 4; ++ty) {
        const T* rr = res + (pl + wrap1(2 * Y - 1 + ty, f.n1)) * f.n2;
        T rsum = W[0] * rr[xs[0]];
        rsum = fma(W[1], rr[xs[1]], rsum);
        rsum = fma(W[2], rr[xs[2]], rsum);
        rsum = fma(W[3], rr[xs[3]], rsum);
        r2 = ty == 0 ? W[0] * rsum : fma(W[ty], rsum, r2);
      }
      // the streaming kernel's accumulation along axis 0: W0 r2(2I - 1), then W1, W1 (= W2), W3
      acc = tz == 0 ? W[0] * r2 : fma(tz == 3 ? W[3] : W[1], r2, acc);
    }
    gc[ic] = acc * T(0.125);
  }
}

// x = x_mg + P e on live cells (x_mg on dead cells of a plane without the unit flag), the prolongation of post.
template <typename T>
__global__ void __launch_bounds__(kThreads) prolong(const Geom<T> f, const T* __restrict__ xmg,
                                                    const T* __restrict__ ec, T* __restrict__ x) {
  const int cn0 = f.n0 / 2, cn1 = f.n1 / 2, cn2 = f.n2 / 2;
  const int64_t n = static_cast<int64_t>(f.n0) * f.n1 * f.n2;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const At a = at(f, i);
    const int xx = static_cast<int>(i % f.n2);
    const int64_t q = i / f.n2;
    const int y = static_cast<int>(q % f.n1), z = static_cast<int>(q / f.n1);
    const int I = z >> 1, I2 = (z & 1) ? I + 1 : I - 1;
    const int Y = y >> 1, Y2 = (y & 1) ? Y + 1 : Y - 1;
    const int Xc = xx >> 1, X2 = (xx & 1) ? Xc + 1 : Xc - 1;
    const int64_t c1 = static_cast<int64_t>(wrap1(I, cn0)) * cn1, c2 = static_cast<int64_t>(wrap1(I2, cn0)) * cn1;
    auto zb = [&](int yy, int xc) {
      const int64_t o = static_cast<int64_t>(wrap1(yy, cn1)) * cn2 + wrap1(xc, cn2);
      return fma(T(0.75), ec[c1 * cn2 + o], T(0.25) * ec[c2 * cn2 + o]);
    };
    const T y_a = fma(T(0.75), zb(Y, Xc), T(0.25) * zb(Y2, Xc));
    const T y_b = fma(T(0.75), zb(Y, X2), T(0.25) * zb(Y2, X2));
    const T pe = fma(T(0.75), y_a, T(0.25) * y_b);
    const T m = xmg[i];
    T v = m + pe;
    if (a.flag == 0 && f.dead[i]) v = m;
    x[i] = v;
  }
}

// part[block] = sum of r z over the block's cells (grid-stride, gridDim.x = nb blocks of kThreads).
template <typename ZT>
__global__ void __launch_bounds__(kThreads) dot(int64_t n, const double* __restrict__ r, const ZT* __restrict__ z,
                                                double* __restrict__ part) {
  __shared__ double sh[32];
  double acc = 0.0;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    acc += r[i] * static_cast<double>(z[i]);
  const double t = block_sum(acc, sh);
  if (threadIdx.x == 0) part[blockIdx.x] = t;
}

// p = z (first iteration) or z + beta p_old, into the buffer dir writes (pa and pb alternate with k).
template <typename ZT>
__global__ void __launch_bounds__(kThreads) dir_p(int64_t n, const CgState* __restrict__ st,
                                                  const ZT* __restrict__ z, double* pa, double* pb) {
  const int k = st->k;
  const double beta = st->beta;
  const double* pold = (k & 1) ? pb : pa;
  double* pnew = (k & 1) ? pa : pb;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const double zd = static_cast<double>(z[i]);
    pnew[i] = k == 0 ? zd : fma(beta, pold[i], zd);
  }
}

// part[block] = sum of p K p (float64; B = 1: Config::shift, the zeroth-order term on the diagonal).
template <int B>
__global__ void __launch_bounds__(kThreads) dir_pkp(const Geom<double> f, const CgState* __restrict__ st,
                                                    const double* __restrict__ pa, const double* __restrict__ pb,
                                                    double* __restrict__ part) {
  __shared__ double sh[32];
  const double* p = (st->k & 1) ? pa : pb;
  const int64_t n = static_cast<int64_t>(f.n0) * f.n1 * f.n2;
  double acc = 0.0;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const At a = at(f, i);
    const double pv = p[i];
    const double zm = p[a.zm], zp = p[a.zp], ym = p[a.ym], yp = p[a.yp], xm = p[a.xm], xp = p[a.xp];
    double kp;
    if (a.flag == 1) {
      kp = op::apply_unit(f.diagu, f.ih2, pv, zm, zp, ym, yp, xm, xp);
    } else {
      const Cell<double> c = cell_at<double, B>(f, a);
      kp = op::apply_with(c.diag, f.ih2, pv, faces(c), zm, zp, ym, yp, xm, xp);
    }
    acc = fma(pv, kp, acc);
  }
  const double t = block_sum(acc, sh);
  if (threadIdx.x == 0) part[blockIdx.x] = t;
}

}  // namespace fluidcraft::poisson3d::fine::fallback
