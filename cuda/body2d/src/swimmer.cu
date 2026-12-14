// Self-propelled swimmer on its window: geometry, BDIM weights,
// weak-link pinning, momentum-free deformation and sigma.
//
// Reference: fluidcraft.ref.swimmer2d.make_measure (window of fixed size around x_c,
// exact distance to the outline polygon, the section velocity u_def) and the
// shape() of fluidcraft.ref.free_body._make_deforming_step (kern0, weak-link
// pinning, rigid modes with nearest-image lever arms, momentum_free, sigma).
// The window path of fluidcraft.perf.deforming is the same computation; its sums
// run over the window, as here.
//
// Kernels of one shape() call, in stream order:
//   prep   one block per env: outline edges and midline segments with the
//          values nearest_segment precomputes, chunk boxes for culling, the
//          outline's orientation, the extent, the window start;
//   geo    one warp per 8 x 4 tile of window points of one point set (the two
//          face sets and the centres): crossing parity from per-row crossing
//          lists, nearest outline edge and nearest midline segment by
//          block-sparse search over chunk boxes (a lane's point is the query,
//          chunks of 8 segments are the keys; an exact lower bound skips a
//          chunk, as block-sparse attention skips key blocks), then the
//          signed distance, normal, kern0, kern1 and u_def, all written once;
//   pin    one block per env: the weak-link breadth-first search on bit masks
//          (32 cells per word), the pinned faces and the live cells;
//   sum    fixed-order partial sums of the mass matrix and the momentum of u_def
//          (the tree of ops.fixed_sum over the flattened window);
//   final  one block per env: the fold of the partials, the 3 x 3 solve for c;
//   write  one thread per window cell: mu0, mu1 n, u_def - c . e, b, sigma,
//          fluid_c into the full-grid buffers, and the far values on the cells
//          of the previous window that the new one does not cover.
// No atomics: every output is written by one thread, every sum has a fixed tree.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "fluidcraft/body2d/body.h"
#include "fluidcraft/body2d/common.cuh"
#include "fluidcraft/body2d/fold.cuh"
#include "fluidcraft/body2d/kinematics.cuh"
#include "fluidcraft/body2d/point.cuh"
#include "fluidcraft/body2d/sums.cuh"

namespace fluidcraft {
namespace body2d {
namespace {

constexpr int kRowMax = 64;       // crossings kept per window row (more: brute-force fallback)
constexpr int kGeoWarps = 8;      // warps per geo block, stacked along index 0
constexpr int kGeoThreads = 32 * kGeoWarps;
constexpr int kTileX = 4;         // points per warp along index 0
constexpr int kTileY = 8;         // points per warp along index 1 (the block's rows)

struct Carver {
  char* base;
  size_t off = 0;
  template <typename T>
  T* take(size_t count) {
    off = (off + 255) & ~static_cast<size_t>(255);
    T* p = base ? reinterpret_cast<T*>(base + off) : nullptr;
    off += count * sizeof(T);
    return p;
  }
};

__device__ __forceinline__ double point_box_d2(const double* box, double px, double py) {
  const double gx = fmax(0.0, fmax(box[0] - px, px - box[1]));
  const double gy = fmax(0.0, fmax(box[2] - py, py - box[3]));
  return gx * gx + gy * gy;
}

// ---------------------------------------------------------------- placement copy

__global__ void place_copy_kernel(const double* __restrict__ src, double* __restrict__ dst,
                                  int64_t n) {
  griddep_begin();
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    dst[i] = src[i];
}

// ---------------------------------------------------------------- prep

struct PrepArgs {
  SwimmerWork w;
  Grid2 g;
  int N, M, CP, CM, win0, win1;
  double margin, inv_h;
  const double* xc;
  int nbx, nby;       // geo blocks per direction
  double near2;       // squared distance of the scheduling classes
  int boxoff;         // offset (doubles) of the outline chunk boxes in shared memory
};

// Shared memory of prep_body (doubles): the area fold or the block classes, then the outline
// chunk boxes and the outline's box.
inline int prep_box_offset(int M, int nb) {
  return std::max(std::max(static_cast<int>(pow2_ceil(M)), 64), (nb + 64 + 1) / 2);
}

// prep of environment blockIdx.x by the whole block (1024 threads); sh holds
// boxoff + 4 * CP + 4 doubles.
__device__ __forceinline__ void prep_body(const PrepArgs& a, double* sh) {
  const int env = blockIdx.x;
  const int N = a.N, M = a.M;
  const double* ox = a.w.ox + static_cast<int64_t>(env) * M;
  const double* oy = a.w.oy + static_cast<int64_t>(env) * M;
  const double* mx = a.w.mx + static_cast<int64_t>(env) * N;
  const double* my = a.w.my + static_cast<int64_t>(env) * N;
  const int64_t pe = static_cast<int64_t>(env) * M, se = static_cast<int64_t>(env) * (N - 1);
  if (threadIdx.x == 0) {
    // window start: floor(x_c / h + ghost - window / 2) (x_c * (1 / h) under jit), clipped where bounded
    int* st = a.w.start + 4 * env;
    int* ok = a.w.valid + 2 * env;
    const int win[2] = {a.win0, a.win1};
    int s[2];
    for (int k = 0; k < 2; ++k) {
      const double v = floor((a.xc[2 * env + k] * a.inv_h + static_cast<double>(a.g.ghost[k])) -
                             0.5 * static_cast<double>(win[k]));
      int i0 = static_cast<int>(v);
      if (!a.g.periodic[k]) i0 = min(max(i0, 0), a.g.n[k] - win[k]);
      s[k] = i0;
    }
    st[2] = st[0];
    st[3] = st[1];
    ok[0] = ok[1];
    st[0] = s[0];
    st[1] = s[1];
    ok[1] = 1;
  }
  __syncthreads();
  {
    LevArgs la{a.g, a.win0, a.win1, 1, a.w.start, a.xc, a.w.lev};
    fill_levers(la, env);
  }

  // outline edges a = v_i, b = v_{i+1} (jnp.roll(poly, -1, axis=1))
  for (int i = threadIdx.x; i < M; i += blockDim.x) {
    const int j = i + 1 == M ? 0 : i + 1;
    const double ax = ox[i], ay = oy[i], bx = ox[j], by = oy[j];
    const double ex = bx - ax, ey = by - ay;
    const double ee = ex * ex + ey * ey;
    a.w.pax[pe + i] = ax;
    a.w.pay[pe + i] = ay;
    a.w.pex[pe + i] = ex;
    a.w.pey[pe + i] = ey;
    a.w.pinv[pe + i] = inv_or_zero_pos(ee);
    a.w.pby[pe + i] = by;
    a.w.pinvy[pe + i] = inv_or_zero_nz(ey);
  }
  // midline segments a = r_i, b = r_{i+1}
  for (int i = threadIdx.x; i < N - 1; i += blockDim.x) {
    const double ex = mx[i + 1] - mx[i], ey = my[i + 1] - my[i];
    a.w.sex[se + i] = ex;
    a.w.sey[se + i] = ey;
    a.w.sinv[se + i] = inv_or_zero_pos(ex * ex + ey * ey);
  }
  // chunk boxes over the vertices of each chunk's segments, widened by the margin (kept in
  // shared memory for the block classes below)
  double* sbx = sh + a.boxoff;
  for (int c = threadIdx.x; c < a.CP; c += blockDim.x) {
    double x0 = INFINITY, x1 = -INFINITY, y0 = INFINITY, y1 = -INFINITY;
    const int e0 = c * kChunk, e1 = min(e0 + kChunk, M);
    for (int e = e0; e <= e1; ++e) {
      const int v = e == M ? 0 : e;
      x0 = fmin(x0, ox[v]);
      x1 = fmax(x1, ox[v]);
      y0 = fmin(y0, oy[v]);
      y1 = fmax(y1, oy[v]);
    }
    const double b0 = x0 - a.margin, b1 = x1 + a.margin, b2 = y0 - a.margin, b3 = y1 + a.margin;
    double* b = a.w.pbox + (static_cast<int64_t>(env) * a.CP + c) * 4;
    b[0] = b0;
    b[1] = b1;
    b[2] = b2;
    b[3] = b3;
    sbx[c] = b0;  // structure of arrays: consecutive lanes read consecutive words
    sbx[a.CP + c] = b1;
    sbx[2 * a.CP + c] = b2;
    sbx[3 * a.CP + c] = b3;
  }
  for (int c = threadIdx.x; c < a.CM; c += blockDim.x) {
    double x0 = INFINITY, x1 = -INFINITY, y0 = INFINITY, y1 = -INFINITY;
    const int e0 = c * kChunk, e1 = min(e0 + kChunk, N - 1);
    for (int v = e0; v <= e1; ++v) {
      x0 = fmin(x0, mx[v]);
      x1 = fmax(x1, mx[v]);
      y0 = fmin(y0, my[v]);
      y1 = fmax(y1, my[v]);
    }
    double* b = a.w.sbox + (static_cast<int64_t>(env) * a.CM + c) * 4;
    b[0] = x0 - a.margin;
    b[1] = x1 + a.margin;
    b[2] = y0 - a.margin;
    b[3] = y1 + a.margin;
  }
  // signed area of the outline: 0.5 * fixed_sum(x * yn - xn * y) (polygon_moments)
  const int npad = static_cast<int>(pow2_ceil(M));
  for (int i = threadIdx.x; i < npad; i += blockDim.x) {
    double v = 0.0;
    if (i < M) {
      const int j = i + 1 == M ? 0 : i + 1;
      v = ox[i] * oy[j] - ox[j] * oy[i];
    }
    sh[i] = v;
  }
  __syncthreads();
  fold_block<1>(sh, npad, npad);
  const double area = 0.5 * sh[0];
  __syncthreads();
  // extent: max |v - x_c| (jnp.hypot)
  const double xc0 = a.xc[2 * env], xc1 = a.xc[2 * env + 1];
  double ext = 0.0;
  for (int i = threadIdx.x; i < M; i += blockDim.x) ext = fmax(ext, hypot_jax(ox[i] - xc0, oy[i] - xc1));
  ext = warp_max(ext);
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = ext;
  __syncthreads();
  if (threadIdx.x == 0) {
    double e = 0.0;
    for (int k = 0; k < static_cast<int>(blockDim.x >> 5); ++k) e = fmax(e, sh[k]);
    const double sgn = area > 0.0 ? 1.0 : (area < 0.0 ? -1.0 : 0.0);
    a.w.scal[4 * env + 0] = -sgn;
    a.w.scal[4 * env + 1] = e;
  }
  // Order of the geo blocks, longest processing time first (as FlashAttention-3 schedules its
  // causal tiles): the blocks near the outline's box (they search, and their u_def needs the
  // foot iterations) start in the first wave, the far ones (geo skips them) fill in. Class 0
  // within eps + 2h of the outline's box, class 1 the rest; stable in each.
  __syncthreads();  // sh is reused below; the chunk boxes are complete
  double* sob = sbx + 4 * a.CP;  // the outline's box (shared)
  if (threadIdx.x < 32) {
    // the outline's box: union of the chunk boxes (geo skips the blocks far from it)
    double x0 = INFINITY, x1 = -INFINITY, y0 = INFINITY, y1 = -INFINITY;
    for (int c = threadIdx.x; c < a.CP; c += 32) {
      x0 = fmin(x0, sbx[c]);
      x1 = fmax(x1, sbx[a.CP + c]);
      y0 = fmin(y0, sbx[2 * a.CP + c]);
      y1 = fmax(y1, sbx[3 * a.CP + c]);
    }
    x0 = warp_min(x0);
    x1 = warp_max(x1);
    y0 = warp_min(y0);
    y1 = warp_max(y1);
    if (threadIdx.x == 0) {
      double* ob = a.w.obox + 4 * env;
      ob[0] = sob[0] = x0;
      ob[1] = sob[1] = x1;
      ob[2] = sob[2] = y0;
      ob[3] = sob[3] = y1;
    }
  }
  {
    const int NB = a.nbx * a.nby;
    int* order = a.w.order + static_cast<int64_t>(env) * NB;
    int* cls = reinterpret_cast<int*>(sh);   // NB classes, then 2 class counts
    int* wc = cls + NB;
    const int sx = a.w.start[4 * env], sy = a.w.start[4 * env + 1];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const double h = a.g.h;
    __syncthreads();  // sob
    // class of each block: one box-to-box gap per block (the classes over every chunk box,
    // one warp per block, cost prep 27 us per stage at h = 0.005)
    for (int b = threadIdx.x; b < NB; b += blockDim.x) {
      const int bx = b % a.nbx, by = b / a.nbx;
      const double x0 = (static_cast<double>(sx + 32 * bx - a.g.ghost[0]) + 0.0) * h;
      const double x1 = (static_cast<double>(sx + 32 * bx + 31 - a.g.ghost[0]) + 0.5) * h;
      const double y0 = (static_cast<double>(sy + 8 * by - a.g.ghost[1]) + 0.0) * h;
      const double y1 = (static_cast<double>(sy + 8 * by + 7 - a.g.ghost[1]) + 0.5) * h;
      const double gx = fmax(0.0, fmax(sob[0] - x1, x0 - sob[1]));
      const double gy = fmax(0.0, fmax(sob[2] - y1, y0 - sob[3]));
      cls[b] = gx * gx + gy * gy <= a.near2 ? 0 : 1;
    }
    __syncthreads();
    // stable partition by class: warp v counts, then places, the blocks of class v
    if (warp < 2) {
      int count = 0;
      for (int b0 = 0; b0 < NB; b0 += 32) {
        const int b = b0 + lane;
        count += __popc(__ballot_sync(kFull, b < NB && cls[b] == warp));
      }
      if (lane == 0) wc[warp] = count;
    }
    __syncthreads();
    if (warp < 2) {
      int pos = warp == 1 ? wc[0] : 0;
      for (int b0 = 0; b0 < NB; b0 += 32) {
        const int b = b0 + lane;
        const bool flag = b < NB && cls[b] == warp;
        const unsigned m = __ballot_sync(kFull, flag);
        if (flag) order[pos + __popc(m & ((1u << lane) - 1u))] = b;
        pos += __popc(m);
      }
    }
  }
}

__global__ void __launch_bounds__(1024) prep_kernel(PrepArgs a) {
  griddep_begin();
  extern __shared__ double sh[];
  prep_body(a, sh);
}

// The type-10 kinematics and prep in one block per environment: the placed arrays are
// written to the workspace and read back by the same block after a barrier.
__global__ void __launch_bounds__(1024) lateral_prep_kernel(KinArgs k, PrepArgs a) {
  griddep_begin();
  extern __shared__ double sh[];
  swimmer_place(k, sh);
  __syncthreads();
  prep_body(a, sh);
}

// ---------------------------------------------------------------- geo

struct SegView {
  const double* ax;
  const double* ay;
  const double* ex;
  const double* ey;
  const double* inv;
  const double* box;  // shared memory, 4 per chunk
  int n;
  int nchunks;
};

__device__ __forceinline__ void eval_chunk(const SegView& S, int c, double px, double py, bool need,
                                           double& best, int& bestk) {
  const int e0 = c * kChunk, e1 = min(e0 + kChunk, S.n);
#pragma unroll 4
  for (int e = e0; e < e1; ++e) {
    const double d2 = segment_d2(px, py, __ldg(S.ax + e), __ldg(S.ay + e), __ldg(S.ex + e),
                                 __ldg(S.ey + e), __ldg(S.inv + e));
    if (need && (d2 < best || (d2 == best && e < bestk))) {
      best = d2;
      bestk = e;
    }
  }
}

// Lower bounds of the warp's tile box against every chunk (into lbT) and the chunk of the
// smallest one; returns that bound. Lanes without `need` do not widen the box.
__device__ __forceinline__ double tile_bounds(const SegView& S, double px, double py, bool need,
                                              double* lbT, int& cmin) {
  double x0 = need ? px : INFINITY, x1 = need ? px : -INFINITY;
  double y0 = need ? py : INFINITY, y1 = need ? py : -INFINITY;
  x0 = warp_min(x0);
  x1 = warp_max(x1);
  y0 = warp_min(y0);
  y1 = warp_max(y1);
  const int lane = threadIdx.x & 31;
  double lmin = INFINITY;
  int c_at = INT_MAX;
  for (int c = lane; c < S.nchunks; c += 32) {
    const double* b = S.box + 4 * c;
    const double gx = fmax(0.0, fmax(b[0] - x1, x0 - b[1]));
    const double gy = fmax(0.0, fmax(b[2] - y1, y0 - b[3]));
    const double lb = gx * gx + gy * gy;
    lbT[c] = lb;
    if (lb < lmin) {
      lmin = lb;
      c_at = c;
    }
  }
  warp_argmin(lmin, c_at);
  __syncwarp();
  cmin = c_at;
  return lmin;
}

// Lexicographic minimum of (d2, k) over all segments for every lane with `need`
// (nearest_segment: ties go to the lowest index). A chunk is skipped only when its
// widened box is farther than the lane's best so far, which no edge inside can beat.
__device__ __forceinline__ void warp_search(const SegView& S, double px, double py, bool need,
                                            const double* lbT, int cmin, double& best,
                                            int& bestk) {
  best = INFINITY;
  bestk = INT_MAX;
  eval_chunk(S, cmin, px, py, need, best, bestk);
  const double T = warp_max(need ? best : -INFINITY);
  const int lane = threadIdx.x & 31;
  for (int base = 0; base < S.nchunks; base += 32) {
    const int c = base + lane;
    const bool cand = c < S.nchunks && c != cmin && lbT[c] <= T;
    unsigned m = __ballot_sync(kFull, cand);
    while (m) {
      const int cc = base + __ffs(m) - 1;
      m &= m - 1;
      const bool want = need && point_box_d2(S.box + 4 * cc, px, py) <= best;
      if (__any_sync(kFull, want)) eval_chunk(S, cc, px, py, need, best, bestk);
    }
  }
}

struct GeoArgs {
  SwimmerWork w;
  Grid2 g;
  int N, M, CP, CM, win0, win1;
  double eps, inv_eps, margin;
  double certify2;  // band mode: tiles farther than this (squared) are outside the band
  double ucut;      // band mode: u_def is needed where dist < ucut
  double weak_link;
  int full;
};

template <int MinBlocks>
__global__ void __launch_bounds__(kGeoThreads, MinBlocks) geo_kernel(GeoArgs a) {
  griddep_begin();
  extern __shared__ double sh[];
  // block rank r, three point sets per rank, in the order prep wrote (nearest blocks first)
  const int env = blockIdx.y;
  const int set = blockIdx.x % 3;
  const int nbx = (a.win0 + kTileX * kGeoWarps - 1) / (kTileX * kGeoWarps);
  const int nby = (a.win1 + kTileY - 1) / kTileY;
  const int bb = a.w.order[static_cast<int64_t>(env) * nbx * nby + blockIdx.x / 3];
  const int bx = bb % nbx, by = bb / nbx;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int N = a.N, M = a.M, CP = a.CP, CM = a.CM;
  const int64_t W = static_cast<int64_t>(a.win0) * a.win1;
  double* pbox = sh;
  double* sbox = pbox + 4 * CP;
  double* rowx = sbox + 4 * CM;
  double* lbw = rowx + kTileY * kRowMax;
  const int lbstride = max(CP, CM);
  double* lbT = lbw + warp * lbstride;
  int* rown = reinterpret_cast<int*>(lbw + kGeoWarps * lbstride);

  const int64_t pe = static_cast<int64_t>(env) * M, me = static_cast<int64_t>(env) * N;
  const int64_t se = static_cast<int64_t>(env) * (N - 1);
  const double h = a.g.h;
  const double offx = set == 1 || set == 2 ? 0.5 : 0.0;
  const double offy = set == 0 || set == 2 ? 0.5 : 0.0;
  const int sx = a.w.start[4 * env], sy = a.w.start[4 * env + 1];
  // band mode: a block whose points are all farther than the band from the outline's box is
  // outside (its rows cross the outline an even number of times or not at all) and far from
  // every chunk, so it skips the boxes, the crossing lists and the bounds
  bool skip = false;
  if (!a.full) {
    const int kx0 = bx * (kTileX * kGeoWarps), kx1 = min(kx0 + kTileX * kGeoWarps, a.win0) - 1;
    const int ky0 = by * kTileY, ky1 = min(ky0 + kTileY, a.win1) - 1;
    const double x0 = (static_cast<double>(sx + kx0 - a.g.ghost[0]) + offx) * h;
    const double x1 = (static_cast<double>(sx + kx1 - a.g.ghost[0]) + offx) * h;
    const double y0 = (static_cast<double>(sy + ky0 - a.g.ghost[1]) + offy) * h;
    const double y1 = (static_cast<double>(sy + ky1 - a.g.ghost[1]) + offy) * h;
    const double* ob = a.w.obox + 4 * env;
    const double gx = fmax(0.0, fmax(ob[0] - x1, x0 - ob[1]));
    const double gy = fmax(0.0, fmax(ob[2] - y1, y0 - ob[3]));
    skip = gx * gx + gy * gy > a.certify2;
  }
  if (!skip) {
    for (int i = threadIdx.x; i < 4 * CP; i += blockDim.x)
      pbox[i] = a.w.pbox[static_cast<int64_t>(env) * 4 * CP + i];
    for (int i = threadIdx.x; i < 4 * CM; i += blockDim.x)
      sbox[i] = a.w.sbox[static_cast<int64_t>(env) * 4 * CM + i];
    __syncthreads();
  }
  const double* pax = a.w.pax + pe;
  const double* pay = a.w.pay + pe;
  const double* pex = a.w.pex + pe;
  const double* pby = a.w.pby + pe;
  const double* pinvy = a.w.pinvy + pe;

  // crossing lists of the block's rows (index 1 fixed): the ray from p towards +x
  // crosses edge e at x_int(e, p_y), which does not depend on p_x
  if (!skip && warp < kTileY) {
    const int ky = by * kTileY + warp;
    int count = 0;
    if (ky < a.win1) {
      const double py = (static_cast<double>(sy + ky - a.g.ghost[1]) + offy) * h;
      for (int base = 0; base < CP; base += 32) {
        const int c = base + lane;
        bool ov = false;
        if (c < CP) ov = !(pbox[4 * c + 2] > py || pbox[4 * c + 3] <= py);
        unsigned m = __ballot_sync(kFull, ov);
        // four overlapping chunks per round: lane l tests edge l % 8 of the (l / 8)-th of them,
        // so the loads of up to 32 edges are in flight at once
        while (m) {
          int cc = -1;
          unsigned mm = m;
          for (int q = 0; q <= (lane >> 3); ++q) {
            cc = mm ? base + __ffs(mm) - 1 : -1;
            mm &= mm ? mm - 1 : 0u;
          }
          for (int q = 0; q < 4 && m; ++q) m &= m - 1;
          const int e = cc * kChunk + (lane & 7);
          bool hit = false;
          double xint = 0.0;
          if (cc >= 0 && e < min((cc + 1) * kChunk, M)) {
            const double ay = __ldg(pay + e), by = __ldg(pby + e);
            if ((ay > py) != (by > py)) {
              hit = true;
              xint = crossing_x(py, __ldg(pax + e), ay, __ldg(pex + e), __ldg(pinvy + e));
            }
          }
          const unsigned hm = __ballot_sync(kFull, hit);
          const int pos = count + __popc(hm & ((1u << lane) - 1u));
          if (hit && pos < kRowMax) rowx[warp * kRowMax + pos] = xint;
          count += __popc(hm);
        }
      }
    }
    if (lane == 0) rown[warp] = count;
  }
  if (!skip) __syncthreads();

  const int kx = bx * (kTileX * kGeoWarps) + warp * kTileX + (lane >> 3);
  const int ky = by * kTileY + (lane & 7);
  const bool valid = kx < a.win0 && ky < a.win1;
  if (!__any_sync(kFull, valid)) return;
  const double px = (static_cast<double>(sx + kx - a.g.ghost[0]) + offx) * h;
  const double py = (static_cast<double>(sy + ky - a.g.ghost[1]) + offy) * h;

  // sign from the parity of the crossings
  int cnt = 0;
  if (!skip) {
    const int r = lane & 7;
    const int nr = rown[r];
    if (nr <= kRowMax) {
      for (int i = 0; i < nr; ++i) cnt += px < rowx[r * kRowMax + i] ? 1 : 0;
    } else {
      for (int e = 0; e < M; ++e) {
        const double ay = __ldg(pay + e), by = __ldg(pby + e);
        if ((ay > py) != (by > py))
          cnt += px < crossing_x(py, __ldg(pax + e), ay, __ldg(pex + e), __ldg(pinvy + e)) ? 1 : 0;
      }
    }
  }
  const double sign = (cnt & 1) ? -1.0 : 1.0;

  SegView P{pax, pay, pex, a.w.pey + pe, a.w.pinv + pe, pbox, M, CP};
  int cmin = 0;
  const double lbmin = skip ? INFINITY : tile_bounds(P, px, py, valid, lbT, cmin);
  const bool far = !a.full && lbmin > a.certify2;

  double dist, nx = 0.0, ny = 0.0, mu0, mu1x = 0.0, mu1y = 0.0;
  bool needU;
  if (far) {
    dist = sign * kFar;
    mu0 = sign < 0.0 ? 0.0 : 1.0;
    needU = valid && sign < 0.0;
  } else {
    double d2;
    int k;
    warp_search(P, px, py, valid, lbT, cmin, d2, k);
    if (valid) {
      polygon_point(px, py, __ldg(pax + k), __ldg(pay + k), __ldg(pex + k),
                    __ldg(a.w.pey + pe + k), d2, sign, a.w.scal[4 * env], dist, nx, ny);
      const double x = dist * a.inv_eps;  // dist / eps under jit
      mu0 = kern0(x);
      const double m1 = a.eps * kern1(x);
      mu1x = m1 * nx;
      mu1y = m1 * ny;
    } else {
      dist = kFar;
      mu0 = 1.0;
    }
    needU = valid && (a.full || dist < a.ucut);
  }

  const int64_t f = static_cast<int64_t>(env) * W + static_cast<int64_t>(kx) * a.win1 + ky;
  // bit planes of the pin kernel: the warp's 4 x 8 tile is byte by % 4 of the words of its
  // four rows (ballot bit 8 r + c is row r, cell c), one byte store per row and plane
  const int NW = (a.win1 + 31) >> 5;
  const int64_t NT = static_cast<int64_t>(a.win0) * NW;
  auto put_plane = [&](int plane, unsigned m) {
    const int row = bx * (kTileX * kGeoWarps) + warp * kTileX + lane;
    if (lane < kTileX && row < a.win0) {
      uint8_t* p = reinterpret_cast<uint8_t*>(a.w.bits + (static_cast<int64_t>(env) * 5 + plane) * NT +
                                              static_cast<int64_t>(row) * NW + (by >> 2));
      p[by & 3] = static_cast<uint8_t>(m >> (8 * lane));
    }
  };
  if (set == 2) {
    put_plane(4, __ballot_sync(kFull, valid && mu0 >= 0.5));
    if (valid) {
      a.w.dist[2][f] = dist;
      a.w.fluidc[f] = mu0;  // kern0(dist_c / eps)
    }
    return;
  }

  // u_def: the section velocity through the foot on the midline (section_velocity)
  double u = 0.0;
  if (__any_sync(kFull, needU)) {
    SegView S{a.w.mx + me, a.w.my + me, a.w.sex + se, a.w.sey + se, a.w.sinv + se, sbox, N - 1, CM};
    int smin = 0;
    tile_bounds(S, px, py, needU, lbT, smin);
    double sd2;
    int k;
    warp_search(S, px, py, needU, lbT, smin, sd2, k);
    if (needU) {
      const double* mx = a.w.mx + me;
      const double* my = a.w.my + me;
      const double* th = a.w.mth + me;
      const int nseg = N - 1;
      const double t0 = midline_foot(px, py, mx[k], my[k], mx[k + 1], my[k + 1], th[k], th[k + 1]);
      int k2 = k + (t0 < 0.0 ? -1 : (t0 > 1.0 ? 1 : 0));
      k2 = k2 < 0 ? 0 : (k2 > nseg - 1 ? nseg - 1 : k2);
      const double t = clip(
          midline_foot(px, py, mx[k2], my[k2], mx[k2 + 1], my[k2 + 1], th[k2], th[k2 + 1]), 0.0, 1.0);
      const double* vx = a.w.mvx + me;
      const double* vy = a.w.mvy + me;
      const double* wr = a.w.mrate + me;
      u = section_value(px, py, t, mx[k2], my[k2], mx[k2 + 1], my[k2 + 1], vx[k2], vy[k2],
                        vx[k2 + 1], vy[k2 + 1], wr[k2], wr[k2 + 1], set);
    }
  }
  put_plane(2 * set, __ballot_sync(kFull, valid && mu0 >= a.weak_link));
  put_plane(2 * set + 1, __ballot_sync(kFull, valid && mu0 == 0.0));
  if (!valid) return;
  a.w.dist[set][f] = dist;
  a.w.nrm[set][0][f] = nx;
  a.w.nrm[set][1][f] = ny;
  a.w.mu0raw[set][f] = mu0;
  a.w.mu1n[set][0][f] = mu1x;
  a.w.mu1n[set][1][f] = mu1y;
  a.w.udef[set][f] = u;
}

// ---------------------------------------------------------------- pin

struct PinArgs {
  SwimmerWork w;
  int win0, win1, NW, sweeps, pinning;
};

__device__ __forceinline__ uint32_t row_word(const uint32_t* X, int NW, int win0, int kx, int wd) {
  return (kx >= 0 && kx < win0) ? X[kx * NW + wd] : 0u;
}
// value of cell ky - 1 at bit ky
__device__ __forceinline__ uint32_t shift_down(const uint32_t* X, int NW, int kx, int wd) {
  const uint32_t lo = wd > 0 ? (X[kx * NW + wd - 1] >> 31) : 0u;
  return (X[kx * NW + wd] << 1) | lo;
}
// value of cell ky + 1 at bit ky
__device__ __forceinline__ uint32_t shift_up(const uint32_t* X, int NW, int kx, int wd) {
  const uint32_t hi = wd + 1 < NW ? (X[kx * NW + wd + 1] << 31) : 0u;
  return (X[kx * NW + wd] >> 1) | hi;
}

__global__ void __launch_bounds__(1024) pin_kernel(PinArgs a) {
  griddep_begin();
  extern __shared__ uint32_t sm[];
  const int env = blockIdx.x;
  const int NW = a.NW, win0 = a.win0, win1 = a.win1;
  const int NT = win0 * NW;
  uint32_t* S0 = sm;
  uint32_t* S1 = S0 + NT;
  uint32_t* Z0 = S1 + NT;
  uint32_t* Z1 = Z0 + NT;
  uint32_t* LIVE = Z1 + NT;
  uint32_t* R = LIVE + NT;
  uint32_t* R2 = R + NT;
  // the bit planes of the geometry kernel (coalesced words; the bits past win1 of a row's last
  // word are not written there and are masked here)
  const uint32_t lastmask = (win1 & 31) ? ((1u << (win1 & 31)) - 1u) : kFull;
  const uint32_t* bp = a.w.bits + static_cast<int64_t>(env) * 5 * NT;
#pragma unroll 3
  for (int item = threadIdx.x; item < NT; item += blockDim.x) {
    const int wd = item % NW;
    const uint32_t valid = wd == NW - 1 ? lastmask : kFull;
    const uint32_t s0 = __ldg(bp + item), z0 = __ldg(bp + NT + item);
    const uint32_t s1 = __ldg(bp + 2 * NT + item), z1 = __ldg(bp + 3 * NT + item);
    const uint32_t seed = __ldg(bp + 4 * NT + item);
    S0[item] = s0 & valid;
    Z0[item] = z0 & valid;
    S1[item] = s1 & valid;
    Z1[item] = z1 & valid;
    R[item] = seed & valid;  // the seed for now
  }
  __syncthreads();
  // dead cells: every face zero (fluidcraft.ref.poisson.dead_cells); live & seed starts the search
  for (int item = threadIdx.x; item < NT; item += blockDim.x) {
    const int kx = item / NW, wd = item - kx * NW;
    const uint32_t valid = wd == NW - 1 ? lastmask : kFull;
    const uint32_t dead = Z0[item] & row_word(Z0, NW, win0, kx + 1, wd) & Z1[item] &
                          shift_up(Z1, NW, kx, wd);
    const uint32_t live = ~dead & valid;
    LIVE[item] = live;
    R2[item] = live & R[item];
  }
  __syncthreads();
  uint32_t* cur = R2;
  uint32_t* nxt = R;
  if (a.pinning) {
    for (int s = 0; s < a.sweeps; ++s) {
      for (int item = threadIdx.x; item < NT; item += blockDim.x) {
        const int kx = item / NW, wd = item - kx * NW;
        uint32_t out = cur[item];
        out |= S0[item] & row_word(cur, NW, win0, kx - 1, wd);
        out |= row_word(S0, NW, win0, kx + 1, wd) & row_word(cur, NW, win0, kx + 1, wd);
        out |= S1[item] & shift_down(cur, NW, kx, wd);
        out |= shift_up(S1, NW, kx, wd) & shift_up(cur, NW, kx, wd);
        nxt[item] = out & LIVE[item];
      }
      __syncthreads();
      uint32_t* t = cur;
      cur = nxt;
      nxt = t;
    }
    // weak = live & ~reached, kept in nxt
    for (int item = threadIdx.x; item < NT; item += blockDim.x) nxt[item] = LIVE[item] & ~cur[item];
    __syncthreads();
  }
  uint32_t* pin0 = a.w.pin[0] + static_cast<int64_t>(env) * NT;
  uint32_t* pin1 = a.w.pin[1] + static_cast<int64_t>(env) * NT;
  uint32_t* live2 = a.w.live + static_cast<int64_t>(env) * NT;
  // pinned faces: weak | roll(weak, 1, axis=d); mu0 = 0 there
  for (int item = threadIdx.x; item < NT; item += blockDim.x) {
    const int kx = item / NW, wd = item - kx * NW;
    uint32_t p0 = 0, p1 = 0;
    if (a.pinning) {
      p0 = nxt[item] | row_word(nxt, NW, win0, kx - 1, wd);
      p1 = nxt[item] | shift_down(nxt, NW, kx, wd);
    }
    pin0[item] = p0;
    pin1[item] = p1;
    S0[item] = Z0[item] | p0;  // zero faces after pinning
    S1[item] = Z1[item] | p1;
  }
  __syncthreads();
  // live cells of the stage, from the pinned weights
  for (int item = threadIdx.x; item < NT; item += blockDim.x) {
    const int kx = item / NW, wd = item - kx * NW;
    const uint32_t valid = wd == NW - 1 ? lastmask : kFull;
    const uint32_t dead = S0[item] & row_word(S0, NW, win0, kx + 1, wd) & S1[item] &
                          shift_up(S1, NW, kx, wd);
    live2[item] = ~dead & valid;
  }
}

// ---------------------------------------------------------------- write

struct WriteArgs {
  SwimmerWork w;
  Immersion2 out;
  Grid2 g;
  int win0, win1, NW;
  double eps, h, inv_h, vol;
  int pinning, sigma;
  const double* xc;
  const double* q;
};

// Far values at stored cell (ix, iy) of environment base: no body there (mu0 = 1).
__device__ __forceinline__ void write_far(const Immersion2& o, int64_t base, int ix, int iy, int n0, int n1) {
  const int64_t cell = static_cast<int64_t>(ix) * n1 + iy;
  const int64_t at = base + cell;
  for (int d = 0; d < 2; ++d) {
    if (o.mu0[d]) o.mu0[d][at] = 1.0;
    if (o.mu1n[d][0]) o.mu1n[d][0][at] = 0.0;
    if (o.mu1n[d][1]) o.mu1n[d][1][at] = 0.0;
    if (o.body[d]) o.body[d][at] = 0.0;
    if (o.udef[d]) o.udef[d][at] = 0.0;
    write_face_derived(o, d, at, cell, 1.0, 0.0, 0.0);
  }
  if (o.sigma) o.sigma[at] = 0.0;
  if (o.fluid_c) o.fluid_c[at] = 1.0;
  if (o.live || o.dead) {
    const int ixp = ix + 1 == n0 ? 0 : ix + 1, iyp = iy + 1 == n1 ? 0 : iy + 1;
    write_cell_derived(o, at, face_weight_at(o, 0, cell),
                       face_weight_at(o, 0, static_cast<int64_t>(ixp) * n1 + iy), face_weight_at(o, 1, cell),
                       face_weight_at(o, 1, static_cast<int64_t>(ix) * n1 + iyp));
  }
}

__global__ void __launch_bounds__(256) write_kernel(WriteArgs a) {
  griddep_begin();
  const int env = blockIdx.y;
  const int64_t W = static_cast<int64_t>(a.win0) * a.win1;
  const int64_t f = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  // the last stage of the momentum sums: every block assembles M and P and solves for c
  // (the same operands in the same order, so every block gets the same bits); block 0 keeps them
  __shared__ double cs[15];
  if (threadIdx.x == 0) {
    assemble_mass(a.w.sums + static_cast<int64_t>(env) * 10, 5, a.vol, 1, cs);
    if (blockIdx.x == 0)
      for (int k = 0; k < 15; ++k) a.w.coef[15 * env + k] = cs[k];
  }
  __syncthreads();
  if (f >= W) return;
  const int kx = static_cast<int>(f / a.win1), ky = static_cast<int>(f - static_cast<int64_t>(kx) * a.win1);
  const int* st = a.w.start + 4 * env;
  const int n0 = a.g.n[0], n1 = a.g.n[1];
  const int64_t cells = static_cast<int64_t>(n0) * n1;
  const int64_t base = static_cast<int64_t>(env) * cells;
  const int ix = stored_index(st[0], kx, n0), iy = stored_index(st[1], ky, n1);
  const int64_t cell = static_cast<int64_t>(ix) * n1 + iy;
  const int64_t at = base + cell;
  const int64_t fw = static_cast<int64_t>(env) * W + f;
  const double* c = cs;
  const double* lev = a.w.lev + static_cast<int64_t>(env) * lev_size(a.win0, a.win1);
  const uint32_t* pins[2] = {a.w.pin[0] + static_cast<int64_t>(env) * a.win0 * a.NW,
                             a.w.pin[1] + static_cast<int64_t>(env) * a.win0 * a.NW};
  // mu0 after pinning at window face (jx, jy) of direction d; 1 outside the window
  auto mu0_at = [&](int d, int jx, int jy) {
    if (jx >= a.win0 || jy >= a.win1) return 1.0;
    if (a.pinning && bit_of(pins[d], a.NW, jx, jy)) return 0.0;
    return a.w.mu0raw[d][static_cast<int64_t>(env) * W + static_cast<int64_t>(jx) * a.win1 + jy];
  };
  double wf[2];
  for (int d = 0; d < 2; ++d) {
    const double mu0 = mu0_at(d, kx, ky);
    double m1x = a.w.mu1n[d][0][fw], m1y = a.w.mu1n[d][1][fw];
    if (a.pinning && mu0 == 0.0) {
      m1x = 0.0;
      m1y = 0.0;
    }
    const double m[3] = {mode_at(lev, a.win0, 0, d, kx, ky), mode_at(lev, a.win0, 1, d, kx, ky),
                         mode_at(lev, a.win0, 2, d, kx, ky)};
    const double free = a.w.udef[d][fw] - (((0.0 + c[0] * m[0]) + c[1] * m[1]) + c[2] * m[2]);
    if (a.out.mu0[d]) a.out.mu0[d][at] = mu0;
    if (a.out.mu1n[d][0]) a.out.mu1n[d][0][at] = m1x;
    if (a.out.mu1n[d][1]) a.out.mu1n[d][1][at] = m1y;
    if (a.out.udef[d]) a.out.udef[d][at] = free;
    if (a.q && a.out.body[d]) {
      const double* q = a.q + 3 * env;
      a.out.body[d][at] = (((0.0 + q[0] * m[0]) + q[1] * m[1]) + q[2] * m[2]) + free;
    }
    write_face_derived(a.out, d, at, cell, mu0, m1x, m1y);
    wf[d] = a.out.face_weight[d] ? mu0 * a.out.face_weight[d][cell] : mu0;
  }
  if (a.out.live || a.out.dead) {
    const int ixp = ix + 1 == n0 ? 0 : ix + 1, iyp = iy + 1 == n1 ? 0 : iy + 1;
    const int64_t cx = static_cast<int64_t>(ixp) * n1 + iy, cy = static_cast<int64_t>(ix) * n1 + iyp;
    const double m0n = mu0_at(0, kx + 1, ky), m1n = mu0_at(1, kx, ky + 1);
    const double w0n = a.out.face_weight[0] ? m0n * a.out.face_weight[0][cx] : m0n;
    const double w1n = a.out.face_weight[1] ? m1n * a.out.face_weight[1][cy] : m1n;
    write_cell_derived(a.out, at, wf[0], w0n, wf[1], w1n);
  }
  const double fc = a.w.fluidc[fw];
  if (a.out.fluid_c) a.out.fluid_c[at] = fc;
  if (a.out.sigma) {
    double sg = 0.0;
    if (a.sigma) {
      const double u0 = a.w.udef[0][fw], u1 = a.w.udef[1][fw];
      const double u0n = kx + 1 < a.win0 ? a.w.udef[0][fw + a.win1] : 0.0;
      const double u1n = ky + 1 < a.win1 ? a.w.udef[1][fw + 1] : 0.0;
      const double div = ((0.0 + (u0n - u0)) + (u1n - u1)) * a.inv_h;  // / h under jit
      sg = (1.0 - fc) * div;
    }
    a.out.sigma[at] = sg;
  }
  // the previous window's cells that the new window does not cover get the far values
  if (a.w.valid[2 * env]) {
    const int jx = stored_index(st[2], kx, n0), jy = stored_index(st[3], ky, n1);
    const bool inside = window_index(jx, st[0], a.win0, n0, a.g.periodic[0]) >= 0 &&
                        window_index(jy, st[1], a.win1, n1, a.g.periodic[1]) >= 0;
    if (!inside) write_far(a.out, base, jx, jy, n0, n1);
  }
}

struct BodyArgs {
  SwimmerWork w;
  double* body[2];
  Grid2 g;
  int win0, win1;
  double h;
  const double* xc;
  const double* q;
};

__global__ void __launch_bounds__(256) body_kernel(BodyArgs a) {
  griddep_begin();
  const int env = blockIdx.y;
  const int64_t W = static_cast<int64_t>(a.win0) * a.win1;
  const int64_t f = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (f >= W) return;
  const int kx = static_cast<int>(f / a.win1), ky = static_cast<int>(f - static_cast<int64_t>(kx) * a.win1);
  const int* st = a.w.start + 4 * env;
  const int n0 = a.g.n[0], n1 = a.g.n[1];
  const int64_t base = static_cast<int64_t>(env) * n0 * n1;
  const int ix = stored_index(st[0], kx, n0), iy = stored_index(st[1], ky, n1);
  const int64_t at = base + static_cast<int64_t>(ix) * n1 + iy;
  const int64_t fw = static_cast<int64_t>(env) * W + f;
  const double* c = a.w.coef + 15 * env;
  const double* q = a.q + 3 * env;
  const double* lev = a.w.lev + static_cast<int64_t>(env) * lev_size(a.win0, a.win1);
  for (int d = 0; d < 2; ++d) {
    const double m[3] = {mode_at(lev, a.win0, 0, d, kx, ky), mode_at(lev, a.win0, 1, d, kx, ky),
                         mode_at(lev, a.win0, 2, d, kx, ky)};
    const double free = a.w.udef[d][fw] - (((0.0 + c[0] * m[0]) + c[1] * m[1]) + c[2] * m[2]);
    a.body[d][at] = (((0.0 + q[0] * m[0]) + q[1] * m[1]) + q[2] * m[2]) + free;
  }
  if (a.w.valid[2 * env]) {
    const int jx = stored_index(st[2], kx, n0), jy = stored_index(st[3], ky, n1);
    const bool inside = window_index(jx, st[0], a.win0, n0, a.g.periodic[0]) >= 0 &&
                        window_index(jy, st[1], a.win1, n1, a.g.periodic[1]) >= 0;
    if (!inside) {
      const int64_t o = base + static_cast<int64_t>(jx) * n1 + jy;
      a.body[0][o] = 0.0;
      a.body[1][o] = 0.0;
    }
  }
}

__global__ void fill_far_kernel(Immersion2 o, int n0, int n1, int64_t total) {
  griddep_begin();
  const int64_t cells = static_cast<int64_t>(n0) * n1;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < total;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t env = i / cells, cell = i - env * cells;
    const int ix = static_cast<int>(cell / n1), iy = static_cast<int>(cell - static_cast<int64_t>(ix) * n1);
    write_far(o, env * cells, ix, iy, n0, n1);
  }
}

__global__ void reset_kernel(int* valid, int envs) {
  griddep_begin();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 2 * envs) valid[i] = 0;
}

size_t geo_smem(int CP, int CM) {
  return (4 * static_cast<size_t>(CP) + 4 * static_cast<size_t>(CM) + kTileY * kRowMax +
          kGeoWarps * static_cast<size_t>(std::max(CP, CM))) * sizeof(double) +
         kTileY * sizeof(int) + 64;
}

}  // namespace

SwimmerWork swimmer_layout(const SwimmerDesc& d, void* base) {
  Carver c{static_cast<char*>(base)};
  SwimmerWork w{};
  const size_t E = d.envs, N = d.npoints, M = d.nvert;
  const size_t CP = chunks_of(d.nvert), CM = chunks_of(d.npoints - 1);
  const size_t W = static_cast<size_t>(d.win[0]) * d.win[1];
  const size_t NT = static_cast<size_t>(d.win[0]) * words_of(d.win[1]);
  const size_t P = part1_of(static_cast<int64_t>(W));
  w.mx = c.take<double>(E * N);
  w.my = c.take<double>(E * N);
  w.mth = c.take<double>(E * N);
  w.mvx = c.take<double>(E * N);
  w.mvy = c.take<double>(E * N);
  w.mrate = c.take<double>(E * N);
  w.ox = c.take<double>(E * M);
  w.oy = c.take<double>(E * M);
  w.pax = c.take<double>(E * M);
  w.pay = c.take<double>(E * M);
  w.pex = c.take<double>(E * M);
  w.pey = c.take<double>(E * M);
  w.pinv = c.take<double>(E * M);
  w.pby = c.take<double>(E * M);
  w.pinvy = c.take<double>(E * M);
  w.pbox = c.take<double>(E * 4 * CP);
  w.obox = c.take<double>(E * 4);
  w.sex = c.take<double>(E * (N - 1));
  w.sey = c.take<double>(E * (N - 1));
  w.sinv = c.take<double>(E * (N - 1));
  w.sbox = c.take<double>(E * 4 * CM);
  w.scal = c.take<double>(E * 4);
  w.start = c.take<int>(E * 4);
  w.valid = c.take<int>(E * 2);
  for (int k = 0; k < 2; ++k) {
    w.mu0raw[k] = c.take<double>(E * W);
    w.mu1n[k][0] = c.take<double>(E * W);
    w.mu1n[k][1] = c.take<double>(E * W);
    w.udef[k] = c.take<double>(E * W);
    w.nrm[k][0] = c.take<double>(E * W);
    w.nrm[k][1] = c.take<double>(E * W);
  }
  for (int k = 0; k < 3; ++k) w.dist[k] = c.take<double>(E * W);
  w.fluidc = c.take<double>(E * W);
  w.bits = c.take<uint32_t>(E * 5 * NT);
  w.pin[0] = c.take<uint32_t>(E * NT);
  w.pin[1] = c.take<uint32_t>(E * NT);
  w.live = c.take<uint32_t>(E * NT);
  w.lev = c.take<double>(E * lev_size(d.win[0], d.win[1]));
  {
    const size_t nb = static_cast<size_t>((d.win[0] + kTileX * kGeoWarps - 1) / (kTileX * kGeoWarps)) *
                      ((d.win[1] + kTileY - 1) / kTileY);
    w.order = c.take<int>(E * nb);
  }
  w.part = c.take<double>(E * 10 * P);
  w.sums = c.take<double>(E * 10);
  w.coef = c.take<double>(E * 15);
  w.bytes = (c.off + 255) & ~static_cast<size_t>(255);
  return w;
}

cudaError_t swimmer_reset(const SwimmerDesc& d, SwimmerWork& w, cudaStream_t stream) {
  launch(reset_kernel, (2 * d.envs + 127) / 128, 128, 0, stream, w.valid, d.envs);
  return cudaGetLastError();
}

cudaError_t swimmer_place_given(const SwimmerDesc& d, const double* const mid[6],
                                const double* const outline[2], SwimmerWork& w,
                                cudaStream_t stream) {
  double* dst[8] = {w.mx, w.my, w.mth, w.mvx, w.mvy, w.mrate, w.ox, w.oy};
  for (int k = 0; k < 8; ++k) {
    const int64_t n = static_cast<int64_t>(d.envs) * (k < 6 ? d.npoints : d.nvert);
    const double* src = k < 6 ? mid[k] : outline[k - 6];
    launch(place_copy_kernel, static_cast<unsigned>(std::min<int64_t>((n + 255) / 256, 1024)), 256, 0, stream, src, dst[k], n);
  }
  return cudaGetLastError();
}

cudaError_t fill_far(const Grid2& g, int envs, const Immersion2& out, cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(envs) * g.n[0] * g.n[1];
  launch(fill_far_kernel, static_cast<unsigned>(std::min<int64_t>((total + 255) / 256, 8192)), 256, 0, stream, out, g.n[0], g.n[1], total);
  return cudaGetLastError();
}

namespace {

// shape() after the placement; with kin the placement is fused into the prep kernel
cudaError_t shape_impl(const Grid2& g, const SwimmerDesc& d, const double* xc, const double* q,
                       SwimmerWork& w, const Immersion2& out, const KinArgs* kin, cudaStream_t stream) {
  const int N = d.npoints, M = d.nvert;
  const int CP = chunks_of(M), CM = chunks_of(N - 1);
  const int NW = words_of(d.win[1]);
  if (N < 3 || M < 3 || d.win[0] < 4 || d.win[1] < 4) return cudaErrorInvalidValue;
  const double margin = 1e-6 * g.h;
  // opt in to large dynamic shared memory once per device, at most what the device allows
  const size_t lim200 = opt_in_smem(reinterpret_cast<const void*>(prep_kernel), 200 * 1024);
  const size_t lim220 = opt_in_smem(reinterpret_cast<const void*>(lateral_prep_kernel), 220 * 1024);
  opt_in_smem(reinterpret_cast<const void*>(geo_kernel<3>), 200 * 1024);
  opt_in_smem(reinterpret_cast<const void*>(pin_kernel), 220 * 1024);
  // prep
  {
    const int nbx = (d.win[0] + kTileX * kGeoWarps - 1) / (kTileX * kGeoWarps);
    const int nby = (d.win[1] + kTileY - 1) / kTileY;
    const double near = d.eps + 2.0 * g.h;
    const int boxoff = prep_box_offset(M, nbx * nby);
    PrepArgs a{w, g, N, M, CP, CM, d.win[0], d.win[1], margin, 1.0 / g.h, xc, nbx, nby,
               near * near, boxoff};
    size_t smem = (static_cast<size_t>(boxoff) + 4 * static_cast<size_t>(CP) + 4) * sizeof(double);
    if (kin) {
      smem = std::max<size_t>(smem, static_cast<size_t>(kin_smem_doubles(N, M)) * sizeof(double));
      if (smem > lim220) return cudaErrorInvalidValue;
      launch(lateral_prep_kernel, d.envs, 1024, smem, stream, *kin, a);
    } else {
      if (smem > lim200) return cudaErrorInvalidValue;
      launch(prep_kernel, d.envs, 1024, smem, stream, a);
    }
  }
  // geo
  {
    GeoArgs a{};
    a.w = w;
    a.g = g;
    a.N = N;
    a.M = M;
    a.CP = CP;
    a.CM = CM;
    a.win0 = d.win[0];
    a.win1 = d.win[1];
    a.eps = d.eps;
    a.inv_eps = 1.0 / d.eps;
    a.margin = margin;
    const double cert = d.eps + g.h + 4.0 * margin;
    a.certify2 = cert * cert;
    a.ucut = d.eps + g.h + margin;
    a.weak_link = d.weak_link;
    a.full = d.full;
    const size_t smem = geo_smem(CP, CM);
    if (smem > lim200) return cudaErrorInvalidValue;
    const int nb = ((d.win[0] + kTileX * kGeoWarps - 1) / (kTileX * kGeoWarps)) *
                   ((d.win[1] + kTileY - 1) / kTileY);
    dim3 grid(3 * nb, d.envs);
    launch(geo_kernel<3>, grid, kGeoThreads, smem, stream, a);
  }
  // pin
  {
    PinArgs a{w, d.win[0], d.win[1], NW, d.link_sweeps, d.weak_link > 0.0 ? 1 : 0};
    const size_t smem = 7 * static_cast<size_t>(d.win[0]) * NW * sizeof(uint32_t);
    if (smem > lim220) return cudaErrorInvalidValue;
    launch(pin_kernel, d.envs, 1024, smem, stream, a);
  }
  // momentum sums (three fixed-order stages) and the 3 x 3 solve for c
  const int64_t Wc = static_cast<int64_t>(d.win[0]) * d.win[1];
  {
    MassArgs m{};
    m.mu0w[0] = w.mu0raw[0];
    m.mu0w[1] = w.mu0raw[1];
    m.pin[0] = d.weak_link > 0.0 ? w.pin[0] : nullptr;
    m.pin[1] = d.weak_link > 0.0 ? w.pin[1] : nullptr;
    m.udef[0] = w.udef[0];
    m.udef[1] = w.udef[1];
    m.own = nullptr;
    m.lev = w.lev;
    m.win0 = d.win[0];
    m.win1 = d.win[1];
    m.NW = NW;
    m.P = part1_of(Wc);
    m.part = w.part;
    if (cudaError_t e = mass_sums(m, 5, 1, g.h * g.h, d.envs, w.sums, w.coef, stream, false);
        e != cudaSuccess)
      return e;
  }
  // write
  {
    WriteArgs a{};
    a.w = w;
    a.out = out;
    a.g = g;
    a.win0 = d.win[0];
    a.win1 = d.win[1];
    a.NW = NW;
    a.eps = d.eps;
    a.h = g.h;
    a.inv_h = 1.0 / g.h;
    a.vol = g.h * g.h;
    a.pinning = d.weak_link > 0.0 ? 1 : 0;
    a.sigma = d.sigma;
    a.xc = xc;
    a.q = q;
    dim3 grid(static_cast<unsigned>((Wc + 255) / 256), d.envs);
    launch(write_kernel, grid, 256, 0, stream, a);
  }
  return cudaGetLastError();
}

}  // namespace

cudaError_t swimmer_shape(const Grid2& g, const SwimmerDesc& d, const double* xc, const double* q,
                          SwimmerWork& w, const Immersion2& out, cudaStream_t stream) {
  return shape_impl(g, d, xc, q, w, out, nullptr, stream);
}

cudaError_t swimmer_shape_lateral(const Grid2& g, const SwimmerDesc& d, const LateralGait& gait,
                                 const double* s, const double* width, const double* xc,
                                 const double* alpha, const double* t, const double* q,
                                 SwimmerWork& w, const Immersion2& out, cudaStream_t stream) {
  KinArgs k{d, 0, gait, CurvatureGait{}, s, width, xc, alpha, t, w};
  return shape_impl(g, d, xc, q, w, out, &k, stream);
}

cudaError_t swimmer_shape_curvature(const Grid2& g, const SwimmerDesc& d, const CurvatureGait& gait,
                                    const double* s, const double* width, const double* xc,
                                    const double* alpha, const double* t, const double* q,
                                    SwimmerWork& w, const Immersion2& out, cudaStream_t stream) {
  KinArgs k{d, 1, LateralGait{}, gait, s, width, xc, alpha, t, w};
  return shape_impl(g, d, xc, q, w, out, &k, stream);
}

cudaError_t swimmer_body_velocity(const Grid2& g, const SwimmerDesc& d, const double* xc,
                                  const double* q, SwimmerWork& w, double* const body[2],
                                  cudaStream_t stream) {
  BodyArgs a{};
  a.w = w;
  a.body[0] = body[0];
  a.body[1] = body[1];
  a.g = g;
  a.win0 = d.win[0];
  a.win1 = d.win[1];
  a.h = g.h;
  a.xc = xc;
  a.q = q;
  const int64_t Wc = static_cast<int64_t>(d.win[0]) * d.win[1];
  dim3 grid(static_cast<unsigned>((Wc + 255) / 256), d.envs);
  launch(body_kernel, grid, 256, 0, stream, a);
  return cudaGetLastError();
}

BodyWindow swimmer_window(const SwimmerDesc& d, const SwimmerWork& w, const double* xc,
                          double* part) {
  BodyWindow b{};
  b.envs = d.envs;
  b.win[0] = d.win[0];
  b.win[1] = d.win[1];
  b.start = w.start;
  b.valid = w.valid;
  b.xc = xc;
  b.lev = w.lev;
  b.nearest_image = 1;
  b.own = nullptr;
  b.live = w.live;
  b.part = part;
  return b;
}

}  // namespace body2d
}  // namespace fluidcraft
