// Coarse-level kernels of the 3D Poisson solver (levels k >= 1 of the V-cycle).
//
// A coarse level holds the Galerkin operator of fluidcraft.ref.multigrid.galerkin: 125
// coefficients per cell (offsets -2..2 per direction, itertools.product order, axis 0
// slowest). Only a window of cells stores them (with the diagonal and the live mask); every
// other cell holds the uniform stencil of the unit-weight operator (uniform_levels), with
// diagonal = its centre and live = 1. The window is periodic: cell i lies in it when
// (i - start) mod n < width in every direction.
//
// Each half-sweep reads the old iterate and writes a new one (125-point stencils couple
// cells of the same colour, so an in-place update would race); a thread owns a pair of
// cells along axis 2 and updates the one of the sweep's colour, copying the other.
//
// Sums run in a fixed order (offsets in product order; restriction axis 2 innermost; dense
// products row by row), so every launch gives the same bits.

#pragma once

#include <cuda_pipeline.h>

#include "reduce.cuh"

namespace fluidcraft::poisson3d::coarse {

constexpr int kCentre = 62;  // offset (0, 0, 0) in product order

template <typename T, bool WD = false>
struct Lev {
  int n0, n1, n2;
  int ws0, ws1, ws2, ww0, ww1, ww2;
  int64_t wcells;
  const T* coef;  // [125][wcells]
  const T* diag;  // [wcells]
  const T* live;  // [wcells]
  T uni[125];
  // Config::ctiled: when not null, the stored cells are the
  // blocks of 2 x 4 x 8 cells whose entry here is a slot s >= 0 (cell (a, b, c) of the block at s * 64 +
  // (a * 4 + b) * 8 + c, wcells = slots * 64); a block with entry -1 holds the uniform stencil `uni` with
  // diagonal = its centre and live = 1. Null: the box window above (every kernel as before).
  const int* tslot;
  // Config::wdev: the instances with WD = true (every kernel below that takes a
  // level) read the window start from wsd[0..2] (device memory) instead of ws0..ws2; WD = false is every kernel
  // as before (wsd is not read).
  const int* wsd;
  // Config::recip, shift mode: when not null, the half-sweeps multiply by the stored
  // reciprocal of the diagonal ([wcells], the layout of diag; urd = 1 / uni[kCentre] for the cells outside)
  // instead of dividing by the diagonal. Null: every kernel as before.
  const T* rdiag;
  T urd;
};

// The window start of a level: ws0..ws2, or (the WD instances, Config::wdev) wsd[0..2] in device memory.
template <typename T, bool WD = false>
__device__ __forceinline__ void win_start(const Lev<T, WD>& L, int& s0, int& s1, int& s2) {
  if constexpr (WD) {
    s0 = L.wsd[0];
    s1 = L.wsd[1];
    s2 = L.wsd[2];
  } else {
    s0 = L.ws0;
    s1 = L.ws1;
    s2 = L.ws2;
  }
}

constexpr int kBlockCells = 64;  // Config::ctiled: cells of a storage block (2 x 4 x 8)
__host__ __device__ inline bool blocked(int n0, int n1, int n2) { return n0 % 2 == 0 && n1 % 4 == 0 && n2 % 8 == 0; }

template <typename T, bool WD = false>
__device__ __forceinline__ bool locate(const Lev<T, WD>& L, int i0, int i1, int i2, int64_t& loc) {
  if (L.tslot) {
    const int t = ((i0 >> 1) * (L.n1 >> 2) + (i1 >> 2)) * (L.n2 >> 3) + (i2 >> 3);
    const int s = __ldg(L.tslot + t);
    if (s < 0) return false;
    loc = static_cast<int64_t>(s) * kBlockCells + ((i0 & 1) * 4 + (i1 & 3)) * 8 + (i2 & 7);
    return true;
  }
  int s0, s1, s2;
  win_start(L, s0, s1, s2);
  int l0 = i0 - s0;
  if (l0 < 0) l0 += L.n0;
  int l1 = i1 - s1;
  if (l1 < 0) l1 += L.n1;
  int l2 = i2 - s2;
  if (l2 < 0) l2 += L.n2;
  if (l0 >= L.ww0 || l1 >= L.ww1 || l2 >= L.ww2) return false;
  loc = (static_cast<int64_t>(l0) * L.ww1 + l1) * L.ww2 + l2;
  return true;
}

// (S x)[i] = sum_o coef_o[i] x[i + o], periodic.
template <typename T, bool WD = false>
__device__ __forceinline__ T stencil(const Lev<T, WD>& L, const T* __restrict__ x, int i0, int i1, int i2, bool win,
                                     int64_t loc) {
  int64_t zo[5];
  int yo[5], xo[5];
#pragma unroll
  for (int o = 0; o < 5; ++o) {
    zo[o] = static_cast<int64_t>(wrap(i0 + o - 2, L.n0)) * L.n1;
    yo[o] = wrap(i1 + o - 2, L.n1);
    xo[o] = wrap(i2 + o - 2, L.n2);
  }
  T acc = T(0);
  if (win) {
    const T* c = L.coef + loc;
#pragma unroll
    for (int a = 0; a < 5; ++a)
#pragma unroll
      for (int b = 0; b < 5; ++b) {
        const T* xr = x + (zo[a] + yo[b]) * L.n2;
#pragma unroll
        for (int d = 0; d < 5; ++d) acc = fma(__ldg(c + ((a * 5 + b) * 5 + d) * L.wcells), __ldg(xr + xo[d]), acc);
      }
  } else {
#pragma unroll
    for (int a = 0; a < 5; ++a)
#pragma unroll
      for (int b = 0; b < 5; ++b) {
        const T* xr = x + (zo[a] + yo[b]) * L.n2;
#pragma unroll
        for (int d = 0; d < 5; ++d) acc = fma(L.uni[(a * 5 + b) * 5 + d], __ldg(xr + xo[d]), acc);
      }
  }
  return acc;
}

template <typename T, bool WD = false>
__device__ __forceinline__ void cell_of(const Lev<T, WD>& L, int64_t i, int& i0, int& i1, int& i2) {
  i2 = static_cast<int>(i % L.n2);
  const int64_t q = i / L.n2;
  i1 = static_cast<int>(q % L.n1);
  i0 = static_cast<int>(q / L.n1);
}

// Config::recip: rd[j] = T(1) / diag[j] over the stored cells of a level.
template <typename T>
__global__ void recip(int64_t n, const T* __restrict__ diag, T* __restrict__ rd) {
  for (int64_t j = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; j < n;
       j += static_cast<int64_t>(gridDim.x) * blockDim.x)
    rd[j] = T(1) / diag[j];
}

// First half-sweep from zero: red cells get live g / diag, black cells 0.
template <typename T, bool WD = false>
__global__ void hs_first(const __grid_constant__ Lev<T, WD> L, const T* __restrict__ g, T* __restrict__ x) {
  const int64_t cells = static_cast<int64_t>(L.n0) * L.n1 * L.n2;
  const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (i >= cells) return;
  int i0, i1, i2;
  cell_of(L, i, i0, i1, i2);
  if ((i0 + i1 + i2) & 1) {
    x[i] = T(0);
    return;
  }
  int64_t loc = 0;
  const bool w = locate(L, i0, i1, i2, loc);
  const T lv = w ? L.live[loc] : T(1);
  const T num = lv * g[i];
  x[i] = L.rdiag ? num * (w ? L.rdiag[loc] : L.urd) : num / (w ? L.diag[loc] : L.uni[kCentre]);
}

// One half-sweep of `colour` (0 red, 1 black): xout = xin + live (g - S xin) / diag on the
// colour, xout = xin elsewhere. One thread per pair of cells along axis 2 (n2 even).
template <typename T, bool WD = false>
__global__ void hs(const __grid_constant__ Lev<T, WD> L, int colour, const T* __restrict__ xin, const T* __restrict__ g,
                   T* __restrict__ xout) {
  const int h2 = L.n2 / 2;
  const int64_t pairs = static_cast<int64_t>(L.n0) * L.n1 * h2;
  const int64_t t = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (t >= pairs) return;
  const int ip = static_cast<int>(t % h2);
  const int64_t q = t / h2;
  const int i1 = static_cast<int>(q % L.n1), i0 = static_cast<int>(q / L.n1);
  const int e = (i0 + i1 + colour) & 1;
  const int i2 = 2 * ip + e;
  const int64_t base = (static_cast<int64_t>(i0) * L.n1 + i1) * L.n2;
  const int64_t i = base + i2, io = base + 2 * ip + 1 - e;
  int64_t loc = 0;
  const bool w = locate(L, i0, i1, i2, loc);
  const T lv = w ? L.live[loc] : T(1);
  const T sx = stencil(L, xin, i0, i1, i2, w, loc);
  const T num = lv * (g[i] - sx);
  xout[i] = xin[i] + (L.rdiag ? num * (w ? L.rdiag[loc] : L.urd) : num / (w ? L.diag[loc] : L.uni[kCentre]));
  xout[io] = xin[io];
}

// res = live (g - S x)
template <typename T, bool WD = false>
__global__ void residual(const __grid_constant__ Lev<T, WD> L, const T* __restrict__ x, const T* __restrict__ g,
                         T* __restrict__ res) {
  const int64_t cells = static_cast<int64_t>(L.n0) * L.n1 * L.n2;
  const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (i >= cells) return;
  int i0, i1, i2;
  cell_of(L, i, i0, i1, i2);
  int64_t loc = 0;
  const bool w = locate(L, i0, i1, i2, loc);
  const T lv = w ? L.live[loc] : T(1);
  res[i] = lv * (g[i] - stencil(L, x, i0, i1, i2, w, loc));
}

struct Transfer {
  int n0, n1, n2;  // fine level
  int c0, c1, c2;  // coarse level
  int f0, f1, f2;  // halved directions
  int bnd = 0;     // B = 2 kernels only: bit d set when direction d is bounded (Config::periodic)
};

// Whether direction d is bounded in a kernel instance: never (B = 0), always (B = 1), by the bit of tr.bnd (B = 2).
template <int B>
__device__ __forceinline__ bool bounded_axis(const Transfer& tr, int d) {
  if (B == 0) return false;
  if (B == 1) return true;
  return (tr.bnd >> d) & 1;
}

// Bounded direction (Config::bounded, B = 1 kernels; fluidcraft.ref.multigrid._interp_axis with periodic = False):
// the first and the last fine cell copy their coarse cell, nothing wraps. Weight of fine 2 I - 1 + a in coarse I.
template <typename T>
__device__ __forceinline__ T bounded_weight(int a, int I, int nc) {
  if (a == 0) return I == 0 ? T(0) : T(0.25);
  if (a == 1) return I == 0 ? T(1) : T(0.75);
  if (a == 2) return I == nc - 1 ? T(1) : T(0.75);
  return I == nc - 1 ? T(0) : T(0.25);
}
__device__ __forceinline__ int clamp_index(int i, int n) { return i < 0 ? 0 : (i >= n ? n - 1 : i); }

// gc = P^T res / 2^k (linear interpolation weights 1/4, 3/4, 3/4, 1/4 per halved direction)
template <typename T, int B = 0>
__global__ void restrict_res(Transfer tr, T scale, const T* __restrict__ res, T* __restrict__ gc) {
  const int64_t cells = static_cast<int64_t>(tr.c0) * tr.c1 * tr.c2;
  const int64_t q = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (q >= cells) return;
  const int I2 = static_cast<int>(q % tr.c2);
  const int I1 = static_cast<int>((q / tr.c2) % tr.c1);
  const int I0 = static_cast<int>(q / (static_cast<int64_t>(tr.c1) * tr.c2));
  if (B) {  // bounded patch (B = 1) or bounded directions (B = 2): the same nested sums, boundary weights, no wrap
    const int m0 = tr.f0 ? 4 : 1, m1 = tr.f1 ? 4 : 1, m2 = tr.f2 ? 4 : 1;
    const bool b0 = bounded_axis<B>(tr, 0), b1 = bounded_axis<B>(tr, 1), b2 = bounded_axis<B>(tr, 2);
    const T Wp[4] = {T(0.25), T(0.75), T(0.75), T(0.25)};
    T acc = T(0);
    for (int a = 0; a < m0; ++a) {
      const int z = tr.f0 ? (b0 ? clamp_index(2 * I0 - 1 + a, tr.n0) : wrap(2 * I0 - 1 + a, tr.n0)) : I0;
      const T wz = tr.f0 ? (b0 ? bounded_weight<T>(a, I0, tr.c0) : Wp[a]) : T(1);
      T sy = T(0);
      for (int b = 0; b < m1; ++b) {
        const int y = tr.f1 ? (b1 ? clamp_index(2 * I1 - 1 + b, tr.n1) : wrap(2 * I1 - 1 + b, tr.n1)) : I1;
        const T wy = tr.f1 ? (b1 ? bounded_weight<T>(b, I1, tr.c1) : Wp[b]) : T(1);
        const T* row = res + (static_cast<int64_t>(z) * tr.n1 + y) * tr.n2;
        T sx = T(0);
        for (int c = 0; c < m2; ++c) {
          const int x = tr.f2 ? (b2 ? clamp_index(2 * I2 - 1 + c, tr.n2) : wrap(2 * I2 - 1 + c, tr.n2)) : I2;
          const T wx = tr.f2 ? (b2 ? bounded_weight<T>(c, I2, tr.c2) : Wp[c]) : T(1);
          sx = c == 0 ? wx * row[x] : fma(wx, row[x], sx);
        }
        sy = b == 0 ? wy * sx : fma(wy, sx, sy);
      }
      acc = a == 0 ? wz * sy : fma(wz, sy, acc);
    }
    gc[q] = acc * scale;
    return;
  }
  const T W[4] = {T(0.25), T(0.75), T(0.75), T(0.25)};
  if (tr.f0 && tr.f1 && tr.f2) {  // every direction halved: the same sums, unrolled
    int zs[4], ys[4], xs[4];
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      zs[a] = wrap(2 * I0 - 1 + a, tr.n0);
      ys[a] = wrap(2 * I1 - 1 + a, tr.n1);
      xs[a] = wrap(2 * I2 - 1 + a, tr.n2);
    }
    T acc = T(0);
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      T sy = T(0);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const T* row = res + (static_cast<int64_t>(zs[a]) * tr.n1 + ys[b]) * tr.n2;
        T sx = W[0] * __ldg(row + xs[0]);
#pragma unroll
        for (int c = 1; c < 4; ++c) sx = fma(W[c], __ldg(row + xs[c]), sx);
        sy = b == 0 ? W[b] * sx : fma(W[b], sx, sy);
      }
      acc = a == 0 ? W[a] * sy : fma(W[a], sy, acc);
    }
    gc[q] = acc * scale;
    return;
  }
  const int m0 = tr.f0 ? 4 : 1, m1 = tr.f1 ? 4 : 1, m2 = tr.f2 ? 4 : 1;
  T acc = T(0);
  for (int a = 0; a < m0; ++a) {
    const int z = tr.f0 ? wrap(2 * I0 - 1 + a, tr.n0) : I0;
    const T wz = tr.f0 ? W[a] : T(1);
    T sy = T(0);
    for (int b = 0; b < m1; ++b) {
      const int y = tr.f1 ? wrap(2 * I1 - 1 + b, tr.n1) : I1;
      const T wy = tr.f1 ? W[b] : T(1);
      const T* row = res + (static_cast<int64_t>(z) * tr.n1 + y) * tr.n2;
      T sx = T(0);
      for (int c = 0; c < m2; ++c) {
        const int x = tr.f2 ? wrap(2 * I2 - 1 + c, tr.n2) : I2;
        const T wx = tr.f2 ? W[c] : T(1);
        sx = c == 0 ? wx * row[x] : fma(wx, row[x], sx);
      }
      sy = b == 0 ? wy * sx : fma(wy, sx, sy);
    }
    acc = a == 0 ? wz * sy : fma(wz, sy, acc);
  }
  gc[q] = acc * scale;
}

// x += live P e on the fine level L (axis 0 interpolated first, then 1, then 2)
// B = 1 (bounded patch): the neighbour index is clamped, so the first and the last fine cell copy their coarse cell.
template <typename T, int B = 0, bool WD = false>
__global__ void prolong_add(const __grid_constant__ Lev<T, WD> L, Transfer tr, const T* __restrict__ e, T* __restrict__ x) {
  const int64_t cells = static_cast<int64_t>(tr.n0) * tr.n1 * tr.n2;
  const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (i >= cells) return;
  int i0, i1, i2;
  cell_of(L, i, i0, i1, i2);
  int a0, b0, a1, b1, a2, b2;
  T wa0, wb0, wa1, wb1, wa2, wb2;
  auto axis = [](int ii, int f, int nc, bool bd, int& a, int& b, T& wa, T& wb) {
    if (f) {
      const int I = ii >> 1;
      a = I;
      b = bd ? clamp_index((ii & 1) ? I + 1 : I - 1, nc) : wrap((ii & 1) ? I + 1 : I - 1, nc);
      wa = T(0.75);
      wb = T(0.25);
    } else {
      a = b = ii;
      wa = T(1);
      wb = T(0);
    }
  };
  axis(i0, tr.f0, tr.c0, bounded_axis<B>(tr, 0), a0, b0, wa0, wb0);
  axis(i1, tr.f1, tr.c1, bounded_axis<B>(tr, 1), a1, b1, wa1, wb1);
  axis(i2, tr.f2, tr.c2, bounded_axis<B>(tr, 2), a2, b2, wa2, wb2);
  auto E = [&](int z, int y, int xx) { return __ldg(e + (static_cast<int64_t>(z) * tr.c1 + y) * tr.c2 + xx); };
  T zv[2][2];
  const int ys[2] = {a1, b1}, xs[2] = {a2, b2};
#pragma unroll
  for (int p = 0; p < 2; ++p)
#pragma unroll
    for (int r = 0; r < 2; ++r) zv[p][r] = fma(wa0, E(a0, ys[p], xs[r]), wb0 * E(b0, ys[p], xs[r]));
  const T y0 = fma(wa1, zv[0][0], wb1 * zv[1][0]);
  const T y1 = fma(wa1, zv[0][1], wb1 * zv[1][1]);
  const T pe = fma(wa2, y0, wb2 * y1);
  int64_t loc = 0;
  const bool w = locate(L, i0, i1, i2, loc);
  const T lv = w ? L.live[loc] : T(1);
  x[i] = x[i] + lv * pe;
}

// ---------------------------------------------------------------- tiled half-sweep and residual
//
// A block covers a tile of 4 x 8 x 32 cells (axes 0, 1, 2); the tile and a halo of 2 are
// read once into shared memory and the 125-point stencil reads its neighbours there. Same
// arithmetic, in the same order, as the untiled kernels (so the same bits). Used when the
// level divides into tiles.

constexpr int kTZ = 4, kTY = 8, kTX = 32;
constexpr int kRZ = kTZ + 4, kRY = kTY + 4, kRX = kTX + 4;
constexpr int kTileThreads = 256;
constexpr int kTileCells = kTZ * kTY * kTX;  // 1024

__host__ __device__ inline bool tiled(int n0, int n1, int n2) {
  return n0 % kTZ == 0 && n1 % kTY == 0 && n2 % kTX == 0;
}

template <typename T, bool WD = false>
__device__ __forceinline__ void tile_origin(const Lev<T, WD>& L, int& z0, int& y0, int& x0) {
  const int nbx = L.n2 / kTX, nby = L.n1 / kTY;
  const int b = blockIdx.x;
  x0 = (b % nbx) * kTX;
  y0 = ((b / nbx) % nby) * kTY;
  z0 = (b / (nbx * nby)) * kTZ;
}

template <typename T, bool WD = false>
__device__ __forceinline__ void load_region(const Lev<T, WD>& L, const T* __restrict__ x, T* xs, int z0, int y0, int x0) {
  for (int c = threadIdx.x; c < kRZ * kRY * kRX; c += kTileThreads) {
    const int rz = c / (kRY * kRX);
    const int rem = c - rz * (kRY * kRX);
    const int ry = rem / kRX, rx = rem - ry * kRX;
    const int z = z0 - 2 + rz, y = y0 - 2 + ry, xx = x0 - 2 + rx;
    const int zw = z < 0 ? z + L.n0 : (z >= L.n0 ? z - L.n0 : z);
    const int yw = y < 0 ? y + L.n1 : (y >= L.n1 ? y - L.n1 : y);
    const int xw = xx < 0 ? xx + L.n2 : (xx >= L.n2 ? xx - L.n2 : xx);
    xs[c] = __ldg(x + (static_cast<int64_t>(zw) * L.n1 + yw) * L.n2 + xw);
  }
}

// S x at tile cell (tz, ty, tx) from the region in shared memory
template <typename T, bool WD = false>
__device__ __forceinline__ T stencil_tile(const Lev<T, WD>& L, const T* xs, int tz, int ty, int tx, bool win,
                                          int64_t loc) {
  const T* p = xs + (tz * kRY + ty) * kRX + tx;
  T acc = T(0);
  if (win) {
    const T* c = L.coef + loc;
#pragma unroll
    for (int a = 0; a < 5; ++a)
#pragma unroll
      for (int b = 0; b < 5; ++b)
#pragma unroll
        for (int d = 0; d < 5; ++d)
          acc = fma(__ldg(c + ((a * 5 + b) * 5 + d) * L.wcells), p[(a * kRY + b) * kRX + d], acc);
  } else {
#pragma unroll
    for (int a = 0; a < 5; ++a)
#pragma unroll
      for (int b = 0; b < 5; ++b)
#pragma unroll
        for (int d = 0; d < 5; ++d) acc = fma(L.uni[(a * 5 + b) * 5 + d], p[(a * kRY + b) * kRX + d], acc);
  }
  return acc;
}

template <typename T, bool WD = false>
__global__ void __launch_bounds__(kTileThreads) hs_tile(const __grid_constant__ Lev<T, WD> L, int colour,
                                                        const T* __restrict__ xin, const T* __restrict__ g,
                                                        T* __restrict__ xout) {
  __shared__ T xs[kRZ * kRY * kRX];
  int z0, y0, x0;
  tile_origin(L, z0, y0, x0);
  load_region(L, xin, xs, z0, y0, x0);
  __syncthreads();
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    const int p = threadIdx.x + q * kTileThreads;  // 512 pairs: 4 x 8 x 16
    const int tz = p >> 7, ty = (p >> 4) & 7, px = p & 15;
    const int i0 = z0 + tz, i1 = y0 + ty;
    const int e = (i0 + i1 + colour) & 1;
    const int tx = 2 * px + e, to = 2 * px + 1 - e;
    const int i2 = x0 + tx;
    int64_t loc = 0;
    const bool w = locate(L, i0, i1, i2, loc);
    const T lv = w ? L.live[loc] : T(1);
    const T sx = stencil_tile(L, xs, tz, ty, tx, w, loc);
    const int64_t base = (static_cast<int64_t>(i0) * L.n1 + i1) * L.n2 + x0;
    const T xo = xs[((tz + 2) * kRY + ty + 2) * kRX + tx + 2];
    const T num = lv * (g[base + tx] - sx);
    xout[base + tx] = xo + (L.rdiag ? num * (w ? L.rdiag[loc] : L.urd) : num / (w ? L.diag[loc] : L.uni[kCentre]));
    xout[base + to] = xs[((tz + 2) * kRY + ty + 2) * kRX + to + 2];
  }
}

template <typename T, bool WD = false>
__global__ void __launch_bounds__(kTileThreads) residual_tile(const __grid_constant__ Lev<T, WD> L,
                                                              const T* __restrict__ x, const T* __restrict__ g,
                                                              T* __restrict__ res) {
  __shared__ T xs[kRZ * kRY * kRX];
  int z0, y0, x0;
  tile_origin(L, z0, y0, x0);
  load_region(L, x, xs, z0, y0, x0);
  __syncthreads();
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c = threadIdx.x + q * kTileThreads;  // 1024 cells: 4 x 8 x 32
    const int tz = c >> 8, ty = (c >> 5) & 7, tx = c & 31;
    const int i0 = z0 + tz, i1 = y0 + ty, i2 = x0 + tx;
    int64_t loc = 0;
    const bool w = locate(L, i0, i1, i2, loc);
    const T lv = w ? L.live[loc] : T(1);
    const int64_t i = (static_cast<int64_t>(i0) * L.n1 + i1) * L.n2 + i2;
    res[i] = lv * (g[i] - stencil_tile(L, xs, tz, ty, tx, w, loc));
  }
}

// Block sum in T (fixed tree), valid in thread 0; `sh` holds 32 values.
template <typename T>
__device__ __forceinline__ T block_sum_t(T v, T* sh) {
  const int tid = threadIdx.x, nt = blockDim.x;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  if ((tid & 31) == 0) sh[tid >> 5] = v;
  __syncthreads();
  T t = T(0);
  if (tid < 32) {
    t = tid < (nt >> 5) ? sh[tid] : T(0);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffffu, t, o);
  }
  __syncthreads();
  return t;
}

// Coarsest level: x = Q G Q g with Q = I - n n^T (fluidcraft.ref.multigrid.dense_solve). One block.
template <typename T>
__global__ void dense(int n, const T* __restrict__ inv, const T* __restrict__ nul, const T* __restrict__ g,
                      T* __restrict__ x) {
  extern __shared__ __align__(16) unsigned char raw[];
  T* v = reinterpret_cast<T*>(raw);
  __shared__ T sh[32];
  __shared__ T bc;
  T s = T(0);
  for (int i = threadIdx.x; i < n; i += blockDim.x) s = fma(nul[i], g[i], s);
  s = block_sum_t(s, sh);
  if (threadIdx.x == 0) bc = s;
  __syncthreads();
  const T a = bc;
  for (int i = threadIdx.x; i < n; i += blockDim.x) v[i] = g[i] - nul[i] * a;
  __syncthreads();
  T t = T(0);
  T ei[8];  // rows handled by this thread (n <= 8 * blockDim)
  int cnt = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x, ++cnt) {
    const T* row = inv + static_cast<int64_t>(i) * n;
    T e = T(0);
    for (int j = 0; j < n; ++j) e = fma(row[j], v[j], e);
    ei[cnt] = e;
    t = fma(nul[i], e, t);
  }
  t = block_sum_t(t, sh);
  if (threadIdx.x == 0) bc = t;
  __syncthreads();
  const T b = bc;
  cnt = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x, ++cnt) x[i] = ei[cnt] - nul[i] * b;
}

// Tail: x = M g (the V-cycle of the levels from the tail level down, as a dense matrix).
// One warp per row, a fixed shuffle tree.
template <typename T>
__global__ void tail_gemv(int n, const T* __restrict__ M, const T* __restrict__ g, T* __restrict__ x) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (warp >= n) return;
  const T* row = M + static_cast<int64_t>(warp) * n;
  T s = T(0);
  for (int j = lane; j < n; j += 32) s = fma(row[j], __ldg(g + j), s);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
  if (lane == 0) x[warp] = s;
}


// ---------------------------------------------------------------- factorized uniform kernels (Opt::coarse)
//
// On a coarse level of the unit-weight operator the uniform Galerkin stencil is a sum of
// three tensor products, S = A (x) M (x) M + M (x) A (x) M + M (x) M (x) A over axes 0, 1, 2,
// with 1D factors A and M (5 points each; on level 1 M has 3) obtained by 1D Galerkin
// products of the fine 1D operator and the identity (checked against uniform_levels to 7e-15
// on levels 1 to 4; the host checks every level it uses against the uploaded stencil). Then
//   S x = A_0 t1 + M_0 t2,  t1 = M_1 u,  t2 = A_1 u + M_1 v,  u = M_2 x,  v = A_2 x,
// 35 multiply-adds per cell instead of 125 (and far fewer shared-memory reads). The sums run
// in a fixed order (offsets increasing; A's terms before M's), so the result is
// deterministic, but its rounding differs from the 125-term sum of hs and residual: this is
// an arithmetic change, checked against the reference by tolerance.
//
// A block covers a tile of kFY x kFX cells (axes 1, 2) and marches along axis 0 over lzc
// output planes: the input plane p (with a halo of 2) is staged in shared memory, the x and y
// passes run on it, and t1, t2 of the thread's two cells go into register queues of 5 planes;
// output plane p - 2 is then complete. A block with an output cell inside the window takes the
// per-cell path of hs and residual instead (the same arithmetic as those kernels).

constexpr int kFY = 16, kFX = 32;  // tile of the factorized kernels (axes 1, 2)
constexpr int kFRY = kFY + 4;      // rows with the halo of 2
constexpr int kFRX = kFX + 8;      // columns x0 - 4 .. x0 + kFX + 4 (16-byte aligned copies)
constexpr int kFThreads = 256;     // 32 x 8: thread (tx, ty) owns rows 2 ty, 2 ty + 1 of column tx
constexpr int kFSlots = 4;         // input planes p - 2 .. p and the one being copied

template <typename T>
struct Fac {
  T a[5];  // A, offsets -2..2
  T m[5];  // M, offsets -2..2
};

__host__ __device__ inline bool fac_tiled(int n0, int n1, int n2, int lzc) {
  return n1 % kFY == 0 && n2 % kFX == 0 && lzc > 0 && n0 % lzc == 0;
}

// periodic intervals [b, b + bl) and [w, w + wl) on a ring of n cells intersect
__device__ __forceinline__ bool ring_overlap(int b, int bl, int w, int wl, int n) {
  if (wl <= 0) return false;
  if (wl >= n || bl >= n) return true;
  int d1 = b - w;
  d1 %= n;
  if (d1 < 0) d1 += n;
  int d2 = w - b;
  d2 %= n;
  if (d2 < 0) d2 += n;
  return d1 < wl || d2 < bl;
}

// The per-cell path of a window block (out of line, so that its unrolled 125-term sums do not set
// the register count of the streaming path): the arithmetic of hs and residual.
template <typename T, int MODE, bool WD = false>
__device__ __noinline__ void fac_window(const Lev<T, WD>& L, int z0, int lzc, int y0, int x0, int colour,
                                        const T* __restrict__ xin, const T* __restrict__ g, T* __restrict__ out) {
  const int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
  const int64_t n12 = static_cast<int64_t>(L.n1) * L.n2;
  for (int o = z0; o < z0 + lzc; ++o) {
#pragma unroll 1
    for (int a = 0; a < 2; ++a) {
      const int i0 = o, i1 = y0 + 2 * ty + a, i2 = x0 + tx;
      const int64_t i = i0 * n12 + static_cast<int64_t>(i1) * L.n2 + i2;
      int64_t loc = 0;
      const bool w = locate(L, i0, i1, i2, loc);
      const T lv = w ? L.live[loc] : T(1);
      if (MODE == 0) {
        if (((i0 + i1 + i2) & 1) == colour) {
          const T sx = stencil(L, xin, i0, i1, i2, w, loc);
          const T num = lv * (g[i] - sx);
          out[i] = xin[i] + (L.rdiag ? num * (w ? L.rdiag[loc] : L.urd) : num / (w ? L.diag[loc] : L.uni[kCentre]));
        } else {
          out[i] = xin[i];
        }
      } else {
        out[i] = lv * (g[i] - stencil(L, xin, i0, i1, i2, w, loc));
      }
    }
  }
}

template <typename T>
__host__ __device__ constexpr size_t fac_smem_bytes() {
  return sizeof(T) * (kFSlots * kFRY * kFRX + 2 * kFRY * kFX);
}

// MODE 0: half-sweep of `colour` (xout = xin + live (g - S xin) / diag on the colour, xin
// elsewhere); MODE 1: residual (out = live (g - S x)). Grid: ((n1 / kFY) (n2 / kFX), n0 / lzc).
template <typename T, int MODE, bool WD = false>
__global__ void __launch_bounds__(kFThreads) fac_tile(const __grid_constant__ Lev<T, WD> L, const __grid_constant__ Fac<T> F,
                                                      int lzc, int colour, const T* __restrict__ xin,
                                                      const T* __restrict__ g, T* __restrict__ out) {
  extern __shared__ __align__(16) unsigned char fsm[];
  T* xp = reinterpret_cast<T*>(fsm);         // [kFSlots][kFRY][kFRX]
  T* us = xp + kFSlots * kFRY * kFRX;        // [kFRY][kFX]
  T* vs = us + kFRY * kFX;                   // [kFRY][kFX]
  const int ntx = L.n2 / kFX;
  const int y0 = (blockIdx.x / ntx) * kFY, x0 = (blockIdx.x % ntx) * kFX;
  const int z0 = blockIdx.y * lzc;
  const int tid = threadIdx.x, tx = tid & 31, ty = tid >> 5;
  const int64_t n12 = static_cast<int64_t>(L.n1) * L.n2;
  int s0, s1, s2;
  win_start(L, s0, s1, s2);
  const bool win = ring_overlap(z0, lzc, s0, L.ww0, L.n0) && ring_overlap(y0, kFY, s1, L.ww1, L.n1) &&
                   ring_overlap(x0, kFX, s2, L.ww2, L.n2);
  if (win) {  // per-cell path, the arithmetic of hs and residual
    fac_window<T, MODE>(L, z0, lzc, y0, x0, colour, xin, g, out);
    return;
  }
  // input plane p: rows y0 - 2 .. y0 + kFY + 2, columns x0 - 4 .. x0 + kFX + 4, 16-byte pieces
  constexpr int PER = 16 / sizeof(T);              // elements per piece
  constexpr int PIECES = kFRY * (kFRX / PER);      // pieces of a plane
  auto copy_plane = [&](int p) {
    T* dst = xp + ((p % kFSlots + kFSlots) % kFSlots) * kFRY * kFRX;
    const int64_t pl = static_cast<int64_t>(wrap(p, L.n0)) * n12;
    for (int c = tid; c < PIECES; c += kFThreads) {
      const int r = c / (kFRX / PER), q = c - r * (kFRX / PER);
      const int yy = wrap(y0 - 2 + r, L.n1), xx = wrap(x0 - 4 + q * PER, L.n2);
      __pipeline_memcpy_async(dst + r * kFRX + q * PER, xin + pl + static_cast<int64_t>(yy) * L.n2 + xx, 16);
    }
    __pipeline_commit();
  };
  const T dg = L.uni[kCentre];
  T t1[5][2], t2[5][2];
#pragma unroll
  for (int k = 0; k < 5; ++k) t1[k][0] = t1[k][1] = t2[k][0] = t2[k][1] = T(0);
  int64_t own[2];
#pragma unroll
  for (int a = 0; a < 2; ++a) own[a] = static_cast<int64_t>(y0 + 2 * ty + a) * L.n2 + x0 + tx;
  T gn[2] = {T(0), T(0)};  // g of the next output plane, loaded one step ahead
  copy_plane(z0 - 2);
  for (int p = z0 - 2; p < z0 + lzc + 2; ++p) {
    const int o = p - 2;  // output plane of this step
    __pipeline_wait_prior(0);
    __syncthreads();      // plane p visible; the previous step's readers are done
    if (p + 1 < z0 + lzc + 2) copy_plane(p + 1);
    T gc[2] = {gn[0], gn[1]};
    if (o + 1 >= z0 && o + 1 < z0 + lzc) {
      const int64_t pl = static_cast<int64_t>(wrap(o + 1, L.n0)) * n12;
      gn[0] = __ldg(g + pl + own[0]);
      gn[1] = __ldg(g + pl + own[1]);
    }
    // x pass on plane p: u = M_2 x, v = A_2 x for all rows, columns x0 .. x0 + kFX
    const T* X = xp + (p % kFSlots + kFSlots) % kFSlots * kFRY * kFRX;
    for (int r = ty; r < kFRY; r += 8) {
      const T* xr = X + r * kFRX + tx + 2;  // column x0 + tx - 2
      const T x_2 = xr[0], x_1 = xr[1], x0c = xr[2], x1 = xr[3], x2 = xr[4];
      T u = F.m[0] * x_2;
      u = fma(F.m[1], x_1, u);
      u = fma(F.m[2], x0c, u);
      u = fma(F.m[3], x1, u);
      u = fma(F.m[4], x2, u);
      T v = F.a[0] * x_2;
      v = fma(F.a[1], x_1, v);
      v = fma(F.a[2], x0c, v);
      v = fma(F.a[3], x1, v);
      v = fma(F.a[4], x2, v);
      us[r * kFX + tx] = u;
      vs[r * kFX + tx] = v;
    }
    __syncthreads();
    // y pass for the thread's cells: t1 = M_1 u, t2 = A_1 u + M_1 v
#pragma unroll
    for (int k = 0; k < 4; ++k) {
#pragma unroll
      for (int a = 0; a < 2; ++a) {
        t1[k][a] = t1[k + 1][a];
        t2[k][a] = t2[k + 1][a];
      }
    }
    {
      T uu[6], vv[6];
#pragma unroll
      for (int k = 0; k < 6; ++k) {
        uu[k] = us[(2 * ty + k) * kFX + tx];  // rows 2 ty - 2 .. 2 ty + 3 (region rows 2 ty .. 2 ty + 5)
        vv[k] = vs[(2 * ty + k) * kFX + tx];
      }
#pragma unroll
      for (int a = 0; a < 2; ++a) {
        T s1 = F.m[0] * uu[a];
        T s2 = F.a[0] * uu[a];
#pragma unroll
        for (int d = 1; d < 5; ++d) {
          s1 = fma(F.m[d], uu[a + d], s1);
          s2 = fma(F.a[d], uu[a + d], s2);
        }
#pragma unroll
        for (int d = 0; d < 5; ++d) s2 = fma(F.m[d], vv[a + d], s2);
        t1[4][a] = s1;
        t2[4][a] = s2;
      }
    }
    // z pass and the update of output plane o = p - 2
    if (o >= z0) {
      const int64_t pl = static_cast<int64_t>(wrap(o, L.n0)) * n12;
      const T* XO = xp + (o % kFSlots + kFSlots) % kFSlots * kFRY * kFRX;
#pragma unroll
      for (int a = 0; a < 2; ++a) {
        const int i1 = y0 + 2 * ty + a, i2 = x0 + tx;
        T sx = F.a[0] * t1[0][a];
#pragma unroll
        for (int d = 1; d < 5; ++d) sx = fma(F.a[d], t1[d][a], sx);
#pragma unroll
        for (int d = 0; d < 5; ++d) sx = fma(F.m[d], t2[d][a], sx);
        const T xv = XO[(2 + 2 * ty + a) * kFRX + 4 + tx];
        const T lv = T(1);
        T res;
        if (MODE == 0) {
          res = (((o + i1 + i2) & 1) == colour) ? xv + lv * (gc[a] - sx) / dg : xv;
        } else {
          res = lv * (gc[a] - sx);
        }
        out[pl + own[a]] = res;
      }
    }
  }
}

}  // namespace fluidcraft::poisson3d::coarse
