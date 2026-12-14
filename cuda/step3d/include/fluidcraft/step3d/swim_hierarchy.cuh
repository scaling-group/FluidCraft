// The swimmers' coarse levels on the body window (gal_first_d, gal_pass, the coarse windows' starts), in the core's
// axis order. A coarse
// level stores its Galerkin coefficients on a window about the body and the uniform stencil elsewhere; the window
// starts move with the body on the device (poisson3d Config::wdev). The passes run over the core's axes 0, 1, 2, which
// are the reference's x, y, z, and the face stencil sums its directions in the
// order of rigid.cuh's (the whole-grid path of Swim).

#pragma once

#include <cstdint>
#include <cuda_runtime.h>

#include "fluidcraft/step3d/swim.cuh"
#include "fluidcraft/poisson3d/poisson.h"

namespace fluidcraft::step3d::swim {

constexpr int kWSt = 125;  // radius-2 stencil, offsets in itertools.product order (axis 0 slowest)

// A coarse level as the next one reads it: its stored window of coefficients and the uniform stencil elsewhere.
struct LevWin {
  int n[3];
  int s[3];  // window start, wrapped (set on the device for the level read)
  int w[3];  // window widths (n: the whole direction)
  int cells;
  const double* coef;  // [125][cells]
  double uni[kWSt];
};

__device__ __forceinline__ int lev_loc(const LevWin& L, int i0, int i1, int i2) {
  const int i[3] = {i0, i1, i2};
  int l[3];
#pragma unroll
  for (int d = 0; d < 3; ++d) {
    l[d] = i[d] - L.s[d];
    if (l[d] < 0) l[d] += L.n[d];
    if (l[d] >= L.w[d]) return -1;
  }
  return (l[0] * L.w[1] + l[1]) * L.w[2] + l[2];
}

// The fine level 0: the face weights.
struct FaceSrc {
  int n[3];
  double hh;  // h * h
  const double* w[3];
};

// One direction-by-direction Galerkin pass (hier.cuh's Pass).
struct WPass {
  int axis;
  int ni[3];     // offset counts of the input (3 or 5 per axis)
  int no[3];     // of the output: no[axis] = 5
  int gi[3];     // cells of the input region
  int go[3];     // of the output: go[axis] = the coarse window's width
  int whole;     // 1: the pass axis is periodic over gi[axis]
  double scale;  // 1, or 1 / 2^(halved directions) on the last pass
};

// Where the first pass's input region lies on the fine level.
struct Region {
  int nf[3];  // cells of the fine level
  int g0[3];  // global index of the region's first cell along the axes other than the pass axis
  int cs;     // start of the coarse window along the pass axis (0 when whole)
};

// The fixed part of the coarse windows: level shapes, halved directions, window widths, each level's first pass.
struct CoarseConst {
  int levels;
  int lshape[poisson3d::kMaxLevels][3];
  int coarsen[poisson3d::kMaxLevels][3];
  int wwidth[poisson3d::kMaxLevels][3];
  int first_axis[poisson3d::kMaxLevels];
  int first_whole[poisson3d::kMaxLevels];
};

// The moving part, written on the device from the body window each stage.
struct CoarseDyn {
  int cs[poisson3d::kMaxLevels][3];      // window starts, not wrapped
  int lstart[poisson3d::kMaxLevels][3];  // and wrapped
  Region rg[poisson3d::kMaxLevels];      // the first pass's input region of each level
};

__device__ __forceinline__ int floor_half2(int a) { return a >= 0 ? a / 2 : -((1 - a) / 2); }

// core.cuh geom_begin's coarse windows: each level's start from the one above (the body window's unwrapped start
// for level 0), the first pass's region, and poisson3d's device window starts (levels 1 .. L - 2, entry 3 k + d).
__global__ void coarse_windows(const Win* __restrict__ W, const CoarseConst c, CoarseDyn* d, int* wstart) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  int fs[3] = {W->u[0], W->u[1], W->u[2]};
  for (int k = 1; k < c.levels; ++k) {
    int cs[3];
    for (int e = 0; e < 3; ++e) {
      if (c.wwidth[k][e] == c.lshape[k][e]) cs[e] = 0;
      else cs[e] = c.coarsen[k - 1][e] ? floor_half2(fs[e]) - 3 : fs[e];
      fs[e] = cs[e];
      d->cs[k][e] = cs[e];
      d->lstart[k][e] = wrapn(cs[e], c.lshape[k][e]);
      if (k < c.levels - 1) wstart[3 * k + e] = d->lstart[k][e];
    }
    Region rg;
    for (int e = 0; e < 3; ++e) {
      const bool f = c.coarsen[k - 1][e] != 0;
      const bool whole = c.wwidth[k][e] == c.lshape[k][e];
      rg.nf[e] = c.lshape[k - 1][e];
      rg.g0[e] = f ? (whole ? 0 : 2 * cs[e] - 4) : cs[e];
    }
    rg.cs = c.first_whole[k] ? 0 : cs[c.first_axis[k]];
    d->rg[k] = rg;
  }
}

__device__ __forceinline__ double hinterp_w(int t) { return (t == 0 || t == 1) ? 0.75 : 0.25; }

__device__ __forceinline__ void wpass_decode(const WPass& P, int64_t e, int* o, int* j) {
  const int64_t gout = static_cast<int64_t>(P.go[0]) * P.go[1] * P.go[2];
  int64_t cell = e % gout;
  int off = static_cast<int>(e / gout);
  j[2] = static_cast<int>(cell % P.go[2]);
  cell /= P.go[2];
  j[1] = static_cast<int>(cell % P.go[1]);
  j[0] = static_cast<int>(cell / P.go[1]);
  o[2] = off % P.no[2];
  off /= P.no[2];
  o[1] = off % P.no[1];
  o[0] = off / P.no[1];
}

// face_stencil at fine cell i, offset s in -1..1 (the direction order of rigid.cuh's face_entry).
__device__ __forceinline__ double hface_entry(const FaceSrc& F, const int* i, const int* s) {
  const int nz = (s[0] != 0) + (s[1] != 0) + (s[2] != 0);
  if (nz > 1) return 0.0;
  auto at = [&](int d, int up) {
    int j[3] = {i[0], i[1], i[2]};
    if (up) j[d] = j[d] + 1 == F.n[d] ? 0 : j[d] + 1;
    return F.w[d][(static_cast<int64_t>(j[0]) * F.n[1] + j[1]) * F.n[2] + j[2]];
  };
  if (nz == 1) {
    for (int d = 0; d < 3; ++d) {
      if (s[d] == -1) return -at(d, 0) / F.hh;
      if (s[d] == 1) return -at(d, 1) / F.hh;
    }
  }
  return (((0.0 + (at(0, 0) + at(0, 1))) + (at(1, 0) + at(1, 1))) + (at(2, 0) + at(2, 1))) / F.hh;
}

template <bool FromFaces>
__device__ __forceinline__ void wgal_first_at(const WPass& P, const Region& R, const FaceSrc& F, const LevWin& L,
                                              double* __restrict__ out) {
  const int64_t total = static_cast<int64_t>(P.no[0]) * P.no[1] * P.no[2] * P.go[0] * P.go[1] * P.go[2];
  const int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (e >= total) return;
  int o[3], j[3];
  wpass_decode(P, e, o, j);
  const int ax = P.axis;
  const int rin = (P.ni[ax] - 1) / 2;
  const int big = o[ax] - 2;
  int i[3], oi[3];
#pragma unroll
  for (int d = 0; d < 3; ++d) {
    i[d] = d == ax ? 0 : wrapn(R.g0[d] + j[d], R.nf[d]);
    oi[d] = o[d];
  }
  double acc = 0.0;
  bool first = true;
  for (int t = -1; t <= 2; ++t) {
    i[ax] = wrapn(2 * (R.cs + j[ax]) + t, R.nf[ax]);
    for (int s = -rin; s <= rin; ++s) {
      const int tp = t + s - 2 * big;
      if (tp < -1 || tp > 2) continue;
      const double fac = hinterp_w(t) * hinterp_w(tp);
      oi[ax] = s + rin;
      double v;
      if (FromFaces) {
        const int so[3] = {oi[0] - 1, oi[1] - 1, oi[2] - 1};
        v = hface_entry(F, i, so);
      } else {
        const int loc = lev_loc(L, i[0], i[1], i[2]);
        const int oo = (oi[0] * 5 + oi[1]) * 5 + oi[2];
        v = loc < 0 ? L.uni[oo] : L.coef[static_cast<int64_t>(oo) * L.cells + loc];
      }
      const double term = fac * v;
      acc = first ? term : acc + term;
      first = false;
    }
  }
  out[e] = acc * P.scale;
}

template <typename S>
__device__ __forceinline__ void hcopy_words(S* dst, const S* src) {
  static_assert(sizeof(S) % 8 == 0 && alignof(S) >= 8, "hcopy_words: 8-byte words");
  const unsigned long long* a = reinterpret_cast<const unsigned long long*>(src);
  unsigned long long* b = reinterpret_cast<unsigned long long*>(dst);
  for (int i = threadIdx.x; i < static_cast<int>(sizeof(S) / 8); i += blockDim.x) b[i] = a[i];
}

// The first pass with the moving parts from the device: the region (Rd) and, above level 1, the window start of
// the level it reads (ls: 3 wrapped starts).
template <bool FromFaces>
__global__ void __launch_bounds__(256) wgal_first(const WPass P, const Region* Rd, const FaceSrc F,
                                                  const __grid_constant__ LevWin Lp, const int* ls,
                                                  double* __restrict__ out) {
  __shared__ LevWin L;
  hcopy_words(&L, &Lp);
  __syncthreads();
  if (threadIdx.x == 0 && !FromFaces) {
    L.s[0] = ls[0];
    L.s[1] = ls[1];
    L.s[2] = ls[2];
  }
  __syncthreads();
  const Region R = *Rd;
  wgal_first_at<FromFaces>(P, R, F, L, out);
}

__global__ void __launch_bounds__(256) wgal_pass(const WPass P, const double* __restrict__ in,
                                                 double* __restrict__ out) {
  const int64_t total = static_cast<int64_t>(P.no[0]) * P.no[1] * P.no[2] * P.go[0] * P.go[1] * P.go[2];
  const int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (e >= total) return;
  int o[3], j[3];
  wpass_decode(P, e, o, j);
  const int ax = P.axis;
  const int rin = (P.ni[ax] - 1) / 2;
  const int big = o[ax] - 2;
  const int64_t gin = static_cast<int64_t>(P.gi[0]) * P.gi[1] * P.gi[2];
  int f[3] = {j[0], j[1], j[2]}, oi[3] = {o[0], o[1], o[2]};
  double acc = 0.0;
  bool first = true;
  for (int t = -1; t <= 2; ++t) {
    f[ax] = P.whole ? wrapn(2 * j[ax] + t, P.gi[ax]) : 2 * j[ax] + 4 + t;
    const int64_t cell = (static_cast<int64_t>(f[0]) * P.gi[1] + f[1]) * P.gi[2] + f[2];
    for (int s = -rin; s <= rin; ++s) {
      const int tp = t + s - 2 * big;
      if (tp < -1 || tp > 2) continue;
      const double fac = hinterp_w(t) * hinterp_w(tp);
      oi[ax] = s + rin;
      const int64_t off = (static_cast<int64_t>(oi[0]) * P.ni[1] + oi[1]) * P.ni[2] + oi[2];
      const double term = fac * in[off * gin + cell];
      acc = first ? term : acc + term;
      first = false;
    }
  }
  out[e] = acc * P.scale;
}

}  // namespace fluidcraft::step3d::swim
