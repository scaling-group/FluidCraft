// Fine-level kernels of the 3D Poisson solver: 2.5D streaming along axis 0.
//
// Every kernel covers a 32 x 32 tile of the plane (axes 1, 2) and marches along axis 0 over
// a chunk of `lz` planes, keeping a few planes of the tile and its halo in shared memory
// (in-plane neighbours) and the thread's own column in registers (axis-0 neighbours).
//
//   pre   the whole pre-smoothing of the V-cycle in one pass: two red-black Gauss-Seidel
//         sweeps from zero (four half-sweeps, time-skewed by one plane each), the residual
//         and the restriction to level 1. Halo 5.
//   post  the prolongation of the level-1 correction, two sweeps (black, red, black, red),
//         z (the preconditioned residual) and the partial sums r.z, r.z_old. Halo 4.
//   dir   p = z + beta p_old and the partial sums of p.Kp (float64). Halo 1.
//   upd   x += alpha p, r -= alpha K p and the partial sums of r.r (float64). Halo 1.
//
// Thread layout of pre and post: one thread per horizontal pair of cells of the tile plus
// halo (an even and an odd cell along axis 2), so that each half-sweep updates exactly one
// cell per thread. Shared memory keeps the even and the odd cells of a plane in separate
// arrays, so neighbouring lanes read neighbouring words.
//
// Synchronization: the half-sweeps of one step work on different planes, and each reads
// and writes only its own plane (the colour it updates and the other colour it reads), so
// one __syncthreads per step separates the steps. Halo cells are computed redundantly and
// identically by neighbouring blocks; each block writes only its own cells.
//
// Weights: a plane of a tile whose weights (with the halo) are all exactly 1 takes the
// unit-weight arithmetic and reads no weight (uflag, prepared once per geometry).

#pragma once

#include <cuda_pipeline.h>

#include <type_traits>

#include "reduce.cuh"
#include "fluidcraft/poisson3d/operator.cuh"  // the operator's arithmetic at one cell (op::)

namespace fluidcraft::poisson3d::fine {

constexpr int TT = 32;  // in-plane tile (axes 1 and 2)

__device__ __forceinline__ int wrap1(int i, int n) { return i < 0 ? i + n : (i >= n ? i - n : i); }

template <typename T>
struct Geom {
  int n0, n1, n2, lz, ntx, ntiles;
  T ih2;    // 1 / h^2
  T diagu;  // 6 / h^2: the unit-weight diagonal and c of the dead cells
  T invu;   // h^2 / 6
  const T* w0;
  const T* w1;
  const T* w2;
  const unsigned char* dead;   // 1 on dead cells (fluidcraft.ref.poisson.dead_cells)
  const unsigned char* uflag;  // [n0][ntiles]: 1 when every weight of the tile region at this plane is 1
  const T* cdiag = nullptr;    // Config::bounded only: h^2 times the extra diagonal of a cell (B = 1 kernels read it)
  T pw = T(0);                 // Config::cphase: the weight and the extra diagonal of the phase (phase_cell)
  T pcd = T(0);
  // Config::recip (the R = 1 instances of pre and post, shift mode): the stored reciprocal of each cell's
  // diagonal (prep_rdiag), by which they multiply instead of dividing by the diagonal.
  const T* rdiag = nullptr;
};

template <typename T>
struct Cell {
  T a0, b0, a1, b1, a2, b2, diag;
  int dead;
};

// The six weights of a cell as operator.cuh takes them.
template <typename T>
__device__ __forceinline__ op::Faces<T> faces(const Cell<T>& c) {
  return op::Faces<T>{c.a0, c.b0, c.a1, c.b1, c.a2, c.b2};
}

// The six face weights of cell i (lower faces at i, upper faces at its upper neighbours).
// B = 1 (Config::bounded, a bounded patch): the cell's extra diagonal joins the sum of its weights.
template <typename T, int B = 0>
__device__ __forceinline__ Cell<T> load_cell(const Geom<T>& g, int64_t i, int64_t iz, int64_t iy, int64_t ix) {
  Cell<T> c;
  c.a0 = __ldg(g.w0 + i);
  c.b0 = __ldg(g.w0 + iz);
  c.a1 = __ldg(g.w1 + i);
  c.b1 = __ldg(g.w1 + iy);
  c.a2 = __ldg(g.w2 + i);
  c.b2 = __ldg(g.w2 + ix);
  c.dead = __ldg(g.dead + i);
  if (B) {
    c.diag = c.dead ? g.diagu : op::diagonal_plus(faces(c), false, __ldg(g.cdiag + i), g.diagu, g.ih2);
    return c;
  }
  c.diag = op::diagonal(faces(c), c.dead != 0, g.diagu, g.ih2);
  return c;
}

// Config::cphase (B = 1 kernels, a tile plane with uflag == 2): every cell of the region has the weights pw on
// all six faces, the extra diagonal pcd and is live (prep_phase checked it), so its cell is these constants,
// with the diagonal by the expression of load_cell<T, 1>: the same numbers without the loads.
template <typename T>
__device__ __forceinline__ Cell<T> phase_cell(const Geom<T>& g) {
  Cell<T> c;
  c.a0 = c.b0 = c.a1 = c.b1 = c.a2 = c.b2 = g.pw;
  c.dead = 0;
  c.diag = op::diagonal_plus(faces(c), false, g.pcd, g.diagu, g.ih2);
  return c;
}

// Config::recip: rd[i] = T(1) / the diagonal of load_cell<T, 1> (the cycle precision; dead cells 1 / diagu).
template <typename T>
__global__ void prep_rdiag(const Geom<T> f, T* __restrict__ rd) {
  const int64_t n = static_cast<int64_t>(f.n0) * f.n1 * f.n2;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int x = static_cast<int>(i % f.n2);
    const int64_t q = i / f.n2;
    const int y = static_cast<int>(q % f.n1), z = static_cast<int>(q / f.n1);
    const int64_t iz = (static_cast<int64_t>(wrap1(z + 1, f.n0)) * f.n1 + y) * f.n2 + x;
    const int64_t iy = (static_cast<int64_t>(z) * f.n1 + wrap1(y + 1, f.n1)) * f.n2 + x;
    const int64_t ix = (static_cast<int64_t>(z) * f.n1 + y) * f.n2 + wrap1(x + 1, f.n2);
    rd[i] = op::reciprocal(load_cell<T, 1>(f, i, iz, iy, ix).diag);
  }
}

// ============================================================================ common pieces

constexpr int kMaxSteps = 160;  // planes of one chunk with its halo (lz <= 128)
constexpr int kPD = 3;          // prefetch distance (planes) of the pre and post kernels

// The unit-weight flags of the planes [zs, zs + count) of this tile, into shared memory.
__device__ __forceinline__ void load_flags(const unsigned char* uflag, int n0, int ntiles, int tile, int zs, int count,
                                           unsigned char* fl) {
  for (int t = threadIdx.x; t < count; t += blockDim.x) fl[t] = uflag[wrap1(zs + t, n0) * ntiles + tile];
}

// ============================================================================ pre-smoothing

constexpr int kPreH = 5;
constexpr int kPreR = TT + 2 * kPreH;      // 42
constexpr int kPreNP = kPreR / 2;          // 21 pairs per row
constexpr int kPrePairs = kPreR * kPreNP;  // 882
constexpr int kPreThreads = 896;
constexpr int kResN = TT + 2;              // residual plane [4, 38)^2 of the region

template <typename T, typename G>
struct PreArgs {
  Geom<T> f;
  const G* g;  // right-hand side of the cycle (float64 CG residual, or float32)
  T* xmg;      // smoothed iterate on the fine level
  T* gc;       // restricted residual: the right-hand side of level 1
  int skip;    // timing experiments only (0 in the solver): bit 0 g loads, 1 half-sweeps 2-4, 2 residual,
               // 3 restriction, 4 half-sweep 1
};

// shared memory: the x ring and the residual planes, then the cp.async staging of g (kPD planes)
template <typename T>
__host__ __device__ constexpr size_t pre_x_bytes() {
  return sizeof(T) * (5 * 2 * kPreR * kPreNP + 2 * kResN * kResN);
}
template <typename T>
__host__ __device__ constexpr size_t pre_smem_bytes() {
  return pre_x_bytes<T>() + sizeof(double) * kPD * 2 * kPreThreads;
}

// R = 1 (Config::recip, with B = 1): multiply by the stored reciprocal f.rdiag instead of dividing by the diagonal.
template <typename T, typename G, int B = 0, int R = 0>
__global__ void __launch_bounds__(kPreThreads, 1) pre(const __grid_constant__ PreArgs<T, G> a) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  T* xs = reinterpret_cast<T*>(smem_raw);  // [5 slots][2 parities][R][NP]
  T* rs = xs + 5 * 2 * kPreR * kPreNP;     // [2][34][34]
  G* gst = reinterpret_cast<G*>(smem_raw + pre_x_bytes<T>());  // [kPD][2][threads]: g staged by cp.async
  __shared__ unsigned char fl[kMaxSteps];
  const Geom<T>& f = a.f;
  const int tid = threadIdx.x;
  const int tile = blockIdx.x;
  const int y0 = (tile / f.ntx) * TT, x0 = (tile % f.ntx) * TT;
  const int z0 = blockIdx.y * f.lz;
  const int zs = z0 - 5, ze = z0 + f.lz + 5;  // steps
  load_flags(f.uflag, f.n0, f.ntiles, tile, zs, ze - zs, fl);
  const bool act = tid < kPrePairs;
  const int ry = act ? tid / kPreNP : 0;
  const int px = act ? tid - ry * kPreNP : 0;
  const int yg = y0 - kPreH + ry, xg = x0 - kPreH + 2 * px;
  const int n12 = f.n1 * f.n2;
  const int row = wrap1(yg, f.n1) * f.n2, rowp = wrap1(yg + 1, f.n1) * f.n2;
  const int xw0 = wrap1(xg, f.n2), xw1 = wrap1(xg + 1, f.n2), xw2 = wrap1(xg + 2, f.n2);
  const int par = (yg + xg) & 1;  // parity of the even cell at plane 0
  int ar0 = 0, ar1 = 0;           // bit k: the cell lies in [k, R - k)^2
  for (int k = 0; k <= 5; ++k) {
    const bool yin = ry >= k && ry < kPreR - k;
    if (act && yin && 2 * px >= k && 2 * px < kPreR - k) ar0 |= 1 << k;
    if (act && yin && 2 * px + 1 >= k && 2 * px + 1 < kPreR - k) ar1 |= 1 << k;
  }
  auto X = [&](int slot, int c, int r_, int col) -> T& { return xs[((slot * 2 + c) * kPreR + r_) * kPreNP + col]; };
  // weights of one cell (non-unit planes only)
  auto cellw = [&](int zw, int jw1, int c) {
    const int xw = c ? xw1 : xw0, xwp = c ? xw2 : xw1;
    const int pl = zw * n12;
    return load_cell<T, B>(f, pl + row + xw, jw1 * n12 + row + xw, pl + rowp + xw, pl + row + xwp);
  };
  // Config::recip: the stored reciprocal of the diagonal of the same cell
  auto rdw = [&](int zw, int c) { return __ldg(f.rdiag + zw * n12 + row + (c ? xw1 : xw0)); };

  T xr0[6], xr1[6], gr0[5], gr1[5];
#pragma unroll
  for (int k = 0; k < 6; ++k) xr0[k] = xr1[k] = T(0);
#pragma unroll
  for (int k = 0; k < 5; ++k) gr0[k] = gr1[k] = T(0);
  // g of plane j is staged in slot j mod kPD; each thread copies and reads only its own cells
  auto stage = [&](int j) {
    if (act && j < ze && !(a.skip & 1)) {
      const int pl = wrap1(j, f.n0) * n12 + row;
      G* d = gst + ((j % kPD + kPD) % kPD) * 2 * kPreThreads;
      __pipeline_memcpy_async(d + tid, a.g + pl + xw0, sizeof(G));
      __pipeline_memcpy_async(d + kPreThreads + tid, a.g + pl + xw1, sizeof(G));
    }
    __pipeline_commit();
  };
#pragma unroll
  for (int k = 0; k < kPD; ++k) stage(zs + k);
  T cur = T(0), prv = T(0);  // restriction accumulators along axis 0 (threads < 256)
  const T W[4] = {T(0.25), T(0.75), T(0.75), T(0.25)};
  const int cn1 = f.n1 / 2, cn2 = f.n2 / 2;
  int sl0 = ((zs % 5) + 5) % 5;
  __syncthreads();

  // step s; `full` steps (all stages active) skip the start-up checks
  auto body = [&](int s, auto full_) {
    constexpr bool full = decltype(full_)::value;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      xr0[k] = xr0[k + 1];
      xr1[k] = xr1[k + 1];
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      gr0[k] = gr0[k + 1];
      gr1[k] = gr1[k + 1];
    }
    __pipeline_wait_prior(kPD - 1);  // this thread's copies of plane s are done
    {
      const G* d = gst + ((s % kPD + kPD) % kPD) * 2 * kPreThreads;
      gr0[4] = static_cast<T>(d[tid]);
      gr1[4] = static_cast<T>(d[kPreThreads + tid]);
    }
    stage(s + kPD);
    int sk[5];
    sk[0] = sl0;
#pragma unroll
    for (int k = 1; k < 5; ++k) sk[k] = sl0 - k < 0 ? sl0 - k + 5 : sl0 - k;

    // half-sweep 1 at plane s: red cells from zero
    if (act && !(a.skip & 16)) {
      const int j = s;
      const int e = (j + par) & 1;  // the red cell of the pair
      const T gv = e ? gr1[4] : gr0[4];
      T v;
      if (fl[j - zs] == 1) {
        v = gv * f.invu;
      } else if (R) {
        v = op::relax_first_recip(rdw(wrap1(j, f.n0), e), gv);
      } else {
        const Cell<T> c = (B && fl[j - zs] == 2) ? phase_cell(f) : cellw(wrap1(j, f.n0), wrap1(j + 1, f.n0), e);
        v = gv / c.diag;
      }
      xr0[5] = e ? T(0) : v;
      xr1[5] = e ? v : T(0);
      X(sk[0], 0, ry, px) = xr0[5];
      X(sk[0], 1, ry, px) = xr1[5];
    }
    // half-sweeps 2 (black, plane s - 1), 3 (red, s - 2), 4 (black, s - 3)
#pragma unroll
    for (int k = 1; k <= 3; ++k) {
      const int j = s - k;
      const int col = k & 1;
      const int e = ((j + par) & 1) ^ col;
      const int ar = e ? ar1 : ar0;
      if (act && (full || s >= zs + 2 * k) && ((ar >> k) & 1) && !(a.skip & 2)) {
        const int slot = sk[k];
        const T ym = X(slot, e, ry - 1, px), yp = X(slot, e, ry + 1, px);
        const T partner = e ? xr0[5 - k] : xr1[5 - k];
        const T far = e ? X(slot, 0, ry, px + 1) : X(slot, 1, ry, px - 1);
        const T xm = e ? partner : far, xp = e ? far : partner;
        const T zm = e ? xr1[4 - k] : xr0[4 - k], zp = e ? xr1[6 - k] : xr0[6 - k];
        const T gv = e ? gr1[4 - k] : gr0[4 - k];
        T v;
        if (fl[j - zs] == 1) {
          v = op::relax_unit(f.ih2, f.invu, gv, zm, zp, ym, yp, xm, xp);
        } else {
          const Cell<T> c = (B && fl[j - zs] == 2) ? phase_cell(f) : cellw(wrap1(j, f.n0), wrap1(j + 1, f.n0), e);
          v = R ? op::relax_with_recip(rdw(wrap1(j, f.n0), e), f.ih2, gv, faces(c), zm, zp, ym, yp, xm, xp)
                : op::relax_with(c.diag, f.ih2, gv, faces(c), zm, zp, ym, yp, xm, xp);
        }
        if (e) xr1[5 - k] = v;
        else xr0[5 - k] = v;
        X(slot, e, ry, px) = v;
      }
    }
    // residual at plane s - 4, both cells; the iterate there is final
    const int rb = s & 1;
    T* R = rs + rb * kResN * kResN;
    if (act && (full || s >= zs + 8) && !(a.skip & 4)) {
      const int j = s - 4, zw = wrap1(j, f.n0);
      const bool uni = fl[j - zs] == 1;
      const bool phase = B && fl[j - zs] == 2;
      const int slot = sk[4];
      const bool out = j >= z0 && j < z0 + f.lz;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int ar = c ? ar1 : ar0;
        if ((ar >> 4) & 1) {
          const T ym = X(slot, c, ry - 1, px), yp = X(slot, c, ry + 1, px);
          const T xm = c ? xr0[1] : X(slot, 1, ry, px - 1);
          const T xp = c ? X(slot, 0, ry, px + 1) : xr1[1];
          const T zm = c ? xr1[0] : xr0[0], zp = c ? xr1[2] : xr0[2];
          const T xv = c ? xr1[1] : xr0[1];
          const T gv = c ? gr1[0] : gr0[0];
          T res;
          if (uni) {
            res = op::residual_unit(f.diagu, f.ih2, gv, xv, zm, zp, ym, yp, xm, xp);
          } else {
            const Cell<T> ce = phase ? phase_cell(f) : cellw(zw, wrap1(j + 1, f.n0), c);
            res = ce.dead ? T(0) : op::residual_with(ce.diag, f.ih2, gv, xv, faces(ce), zm, zp, ym, yp, xm, xp);
          }
          R[(ry - 4) * kResN + 2 * px + c - 4] = res;
          if (out && ((ar >> 5) & 1)) a.xmg[zw * n12 + row + (c ? xw1 : xw0)] = xv;
        }
      }
    }
    __syncthreads();
    // restriction of the residual plane s - 4: in-plane now, along axis 0 by accumulation
    if (tid < 256 && (full || s >= zs + 8) && !(a.skip & 8)) {
      const int j = s - 4;
      const int cy = tid >> 4, cx = tid & 15;
      T r2 = T(0);
#pragma unroll
      for (int ty = 0; ty < 4; ++ty) {
        const T* rr = R + (2 * cy + ty) * kResN + 2 * cx;
        T rsum = W[0] * rr[0];
        rsum = fma(W[1], rr[1], rsum);
        rsum = fma(W[2], rr[2], rsum);
        rsum = fma(W[3], rr[3], rsum);
        r2 = ty == 0 ? W[0] * rsum : fma(W[ty], rsum, r2);
      }
      if (j & 1) {  // j = 2I - 1: t = 1 of coarse plane I - 1, t = -1 of coarse plane I
        prv = fma(W[1], r2, cur);
        cur = W[0] * r2;
      } else {      // j = 2I: t = 0 of plane I, t = 2 of plane I - 1 (complete)
        cur = fma(W[1], r2, cur);
        prv = fma(W[3], r2, prv);
        const int ic = (j >> 1) - 1;
        if (ic >= z0 / 2 && ic < z0 / 2 + f.lz / 2) a.gc[(ic * cn1 + y0 / 2 + cy) * cn2 + x0 / 2 + cx] = prv * T(0.125);
      }
    }
    sl0 = sl0 == 4 ? 0 : sl0 + 1;
  };
  int s0 = zs;
  for (; s0 < zs + 8 && s0 < ze; ++s0) body(s0, std::false_type{});
#pragma unroll 1
  for (; s0 < ze; ++s0) body(s0, std::true_type{});
}

// ============================================================================ post-smoothing

constexpr int kPostH = 4;
constexpr int kPostR = TT + 2 * kPostH;      // 40
constexpr int kPostNP = kPostR / 2;          // 20
constexpr int kPostPairs = kPostR * kPostNP;  // 800
constexpr int kPostThreads = 800;
constexpr int kZN = TT / 2 + 6;              // 22: coarse cells feeding the region's prolongation

template <typename T, typename ZT>
struct PostArgs {
  Geom<T> f;
  const double* r;  // CG residual (the cycle's right-hand side)
  const T* xmg;     // pre-smoothed iterate
  const T* ec;      // level-1 correction
  ZT* z;            // output; the old values are read first (r.z_old)
  double* part;     // [2][nb]: r.z, r.z_old
  int nb;
  int skip;  // timing experiments only (0 in the solver): bit 0 coarse loads, 1 output, 2 prolongation stage,
             // 3 half-sweeps, 4 r and x_mg loads
  const CgState* st = nullptr;  // post2 with first = 1: z_old is not read in the first iteration
  int first = 0;
};

// Shared memory of post: the x ring and the two axis-0 interpolated coarse planes, then
// kPostPD slots of the cp.async staging (per thread: r for g, r and z_old at the output
// plane, x_mg; per zb owner: the two coarse values).
constexpr int kPostPD = 2;

template <typename T>
__host__ __device__ constexpr size_t post_x_bytes() {
  return sizeof(T) * (5 * 2 * kPostR * kPostNP + 2 * kZN * kZN);
}
template <typename T, typename ZT>
__host__ __device__ constexpr size_t post_slot_bytes() {
  return sizeof(double) * 4 * kPostThreads + sizeof(T) * 2 * kPostThreads + sizeof(ZT) * 2 * kPostThreads +
         sizeof(T) * 2 * kZN * kZN;
}
template <typename T, typename ZT = T, int PD = kPostPD>
__host__ __device__ constexpr size_t post_smem_bytes() {
  return post_x_bytes<T>() + PD * post_slot_bytes<T, ZT>();
}

// R = 1 (Config::recip, with B = 1): multiply by the stored reciprocal f.rdiag instead of dividing by the diagonal.
template <typename T, typename ZT, int kPD = kPostPD, int B = 0, int R = 0>
__global__ void __launch_bounds__(kPostThreads, 1) post(const __grid_constant__ PostArgs<T, ZT> a) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  T* xs = reinterpret_cast<T*>(smem_raw);  // [5][2][R][NP]
  T* zb = xs + 5 * 2 * kPostR * kPostNP;   // [2][22][22] axis-0 interpolated coarse planes
  unsigned char* stg = smem_raw + post_x_bytes<T>();
  __shared__ double sh[32];
  __shared__ unsigned char fl[kMaxSteps];
  const Geom<T>& f = a.f;
  const int cn0 = f.n0 / 2, cn1 = f.n1 / 2, cn2 = f.n2 / 2;
  const int tid = threadIdx.x;
  const int tile = blockIdx.x;
  const int y0 = (tile / f.ntx) * TT, x0 = (tile % f.ntx) * TT;
  const int z0 = blockIdx.y * f.lz;
  const int zs = z0 - 5, ze = z0 + f.lz + 3;
  load_flags(f.uflag, f.n0, f.ntiles, tile, zs, ze - zs + 1, fl);
  const bool act = tid < kPostPairs;
  const int ry = act ? tid / kPostNP : 0;
  const int px = act ? tid - ry * kPostNP : 0;
  const int yg = y0 - kPostH + ry, xg = x0 - kPostH + 2 * px;
  const int n12 = f.n1 * f.n2;
  const int row = wrap1(yg, f.n1) * f.n2, rowp = wrap1(yg + 1, f.n1) * f.n2;
  const int xw0 = wrap1(xg, f.n2), xw1 = wrap1(xg + 1, f.n2), xw2 = wrap1(xg + 2, f.n2);
  const int par = (yg + xg) & 1;
  int ar0 = 0, ar1 = 0;
  for (int k = 0; k <= 4; ++k) {
    const bool yin = ry >= k && ry < kPostR - k;
    if (act && yin && 2 * px >= k && 2 * px < kPostR - k) ar0 |= 1 << k;
    if (act && yin && 2 * px + 1 >= k && 2 * px + 1 < kPostR - k) ar1 |= 1 << k;
  }
  auto X = [&](int slot, int c, int r_, int col) -> T& { return xs[((slot * 2 + c) * kPostR + r_) * kPostNP + col]; };
  auto cellw = [&](int zw, int jw1, int c) {
    const int xw = c ? xw1 : xw0, xwp = c ? xw2 : xw1;
    const int pl = zw * n12;
    return load_cell<T, B>(f, pl + row + xw, jw1 * n12 + row + xw, pl + rowp + xw, pl + row + xwp);
  };
  // Config::recip: the stored reciprocal of the diagonal of the same cell
  auto rdw = [&](int zw, int c) { return __ldg(f.rdiag + zw * n12 + row + (c ? xw1 : xw0)); };
  // prolongation: coarse cells of the in-plane interpolation, local to zb
  const int cy0 = y0 / 2 - 3, cx0 = x0 / 2 - 3;
  const int iy = (yg >> 1) - cy0, iy2 = ((yg & 1) ? (yg >> 1) + 1 : (yg >> 1) - 1) - cy0;
  int jx[2], jx2[2];
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int xc = xg + c;
    jx[c] = (xc >> 1) - cx0;
    jx2[c] = ((xc & 1) ? (xc >> 1) + 1 : (xc >> 1) - 1) - cx0;
  }
  // the axis-0 interpolation of the coarse correction: thread tid < 484 owns one cell of zb
  const bool zown = tid < kZN * kZN;
  const int zzy = zown ? tid / kZN : 0, zzx = zown ? tid - zzy * kZN : 0;
  const int zoff = wrap1(cy0 + zzy, cn1) * cn2 + wrap1(cx0 + zzx, cn2);
  auto zplanes = [&](int jz, int& i1, int& i2) {
    const int I = jz >> 1, I2 = (jz & 1) ? I + 1 : I - 1;
    i1 = wrap1(I, cn0) * cn1 * cn2 + zoff;
    i2 = wrap1(I2, cn0) * cn1 * cn2 + zoff;
  };
  // staging slot of step j: [r for g | r at the output | x_mg | z_old | coarse pair]
  auto slot_of = [&](int j) { return stg + ((j % kPD + kPD) % kPD) * post_slot_bytes<T, ZT>(); };
  auto s_rg = [](unsigned char* p) { return reinterpret_cast<double*>(p); };
  auto s_ro = [](unsigned char* p) { return reinterpret_cast<double*>(p) + 2 * kPostThreads; };
  auto s_xm = [](unsigned char* p) { return reinterpret_cast<T*>(reinterpret_cast<double*>(p) + 4 * kPostThreads); };
  auto s_zo = [&](unsigned char* p) { return reinterpret_cast<ZT*>(s_xm(p) + 2 * kPostThreads); };
  auto s_ez = [&](unsigned char* p) { return reinterpret_cast<T*>(s_zo(p) + 2 * kPostThreads); };
  // copies for step j: r at plane j, x_mg at j + 1, r and z_old at the output plane j - 3,
  // the coarse pair of plane j + 2; each thread copies and later reads only its own entries
  auto stage = [&](int j) {
    unsigned char* p = slot_of(j);
    if (act && j < ze) {
      if (!(a.skip & 16)) {
        const int pr = wrap1(j, f.n0) * n12 + row, pm = wrap1(j + 1, f.n0) * n12 + row;
        __pipeline_memcpy_async(s_rg(p) + tid, a.r + pr + xw0, sizeof(double));
        __pipeline_memcpy_async(s_rg(p) + kPostThreads + tid, a.r + pr + xw1, sizeof(double));
        __pipeline_memcpy_async(s_xm(p) + tid, a.xmg + pm + xw0, sizeof(T));
        __pipeline_memcpy_async(s_xm(p) + kPostThreads + tid, a.xmg + pm + xw1, sizeof(T));
      }
      const int jo = j - 3;
      if (jo >= z0 && jo < z0 + f.lz && !(a.skip & 2)) {
        const int pl = wrap1(jo, f.n0) * n12 + row;
        if ((ar0 >> 4) & 1) {
          __pipeline_memcpy_async(s_ro(p) + tid, a.r + pl + xw0, sizeof(double));
          __pipeline_memcpy_async(s_zo(p) + tid, a.z + pl + xw0, sizeof(ZT));
        }
        if ((ar1 >> 4) & 1) {
          __pipeline_memcpy_async(s_ro(p) + kPostThreads + tid, a.r + pl + xw1, sizeof(double));
          __pipeline_memcpy_async(s_zo(p) + kPostThreads + tid, a.z + pl + xw1, sizeof(ZT));
        }
      }
    }
    if (zown && j < ze && !(a.skip & 1)) {
      int i1, i2;
      zplanes(j + 2, i1, i2);
      __pipeline_memcpy_async(s_ez(p) + 2 * tid, a.ec + i1, sizeof(T));
      __pipeline_memcpy_async(s_ez(p) + 2 * tid + 1, a.ec + i2, sizeof(T));
    }
    __pipeline_commit();
  };

  T xr0[6], xr1[6], gr0[4], gr1[4];
#pragma unroll
  for (int k = 0; k < 6; ++k) xr0[k] = xr1[k] = T(0);
#pragma unroll
  for (int k = 0; k < 4; ++k) gr0[k] = gr1[k] = T(0);
  double acc_rz = 0.0, acc_rzo = 0.0;
  if (zown) {  // the coarse plane for the first step, read directly
    int i1, i2;
    zplanes(zs + 1, i1, i2);
    zb[(((zs - 1) & 1) * kZN + zzy) * kZN + zzx] = fma(T(0.75), __ldg(a.ec + i1), T(0.25) * __ldg(a.ec + i2));
  }
#pragma unroll
  for (int k = 0; k < kPD; ++k) stage(zs + k);
  int sl0 = (((zs + 1) % 5) + 5) % 5;  // slot of plane s + 1
  __syncthreads();

  auto body = [&](int s, auto full_) {
    constexpr bool full = decltype(full_)::value;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      xr0[k] = xr0[k + 1];
      xr1[k] = xr1[k + 1];
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      gr0[k] = gr0[k + 1];
      gr1[k] = gr1[k + 1];
    }
    __pipeline_wait_prior(kPD - 1);  // this thread's copies for step s are done
    T m0, m1;
    double rc0, rc1;
    ZT zc0, zc1;
    {
      unsigned char* p = slot_of(s);
      gr0[3] = static_cast<T>(s_rg(p)[tid]);
      gr1[3] = static_cast<T>(s_rg(p)[kPostThreads + tid]);
      m0 = s_xm(p)[tid];
      m1 = s_xm(p)[kPostThreads + tid];
      rc0 = s_ro(p)[tid];
      rc1 = s_ro(p)[kPostThreads + tid];
      zc0 = s_zo(p)[tid];
      zc1 = s_zo(p)[kPostThreads + tid];
      // the axis-0 interpolation of plane s + 2, for step s + 1
      if (zown)
        zb[((s & 1) * kZN + zzy) * kZN + zzx] = fma(T(0.75), s_ez(p)[2 * tid], T(0.25) * s_ez(p)[2 * tid + 1]);
    }
    stage(s + kPD);
    int sk[5];  // slots of planes s + 1, s, s - 1, s - 2, s - 3
    sk[0] = sl0;
#pragma unroll
    for (int k = 1; k < 5; ++k) sk[k] = sl0 - k < 0 ? sl0 - k + 5 : sl0 - k;

    // x = x_mg + live P e at plane s + 1
    if (act && !(a.skip & 4)) {
      const int j = s + 1;
      const bool uni = fl[j - zs];
      const T* Z = zb + ((s - 1) & 1) * kZN * kZN;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const T y_a = fma(T(0.75), Z[iy * kZN + jx[c]], T(0.25) * Z[iy2 * kZN + jx[c]]);
        const T y_b = fma(T(0.75), Z[iy * kZN + jx2[c]], T(0.25) * Z[iy2 * kZN + jx2[c]]);
        const T pe = fma(T(0.75), y_a, T(0.25) * y_b);
        const T m = c ? m1 : m0;
        T v = m + pe;
        if (!uni && __ldg(f.dead + wrap1(j, f.n0) * n12 + row + (c ? xw1 : xw0))) v = m;
        if (c) xr1[5] = v;
        else xr0[5] = v;
        X(sk[0], c, ry, px) = v;
      }
    }
    // half-sweeps: black at s, red at s - 1, black at s - 2, red at s - 3
#pragma unroll
    for (int k = 0; k <= 3; ++k) {
      const int j = s - k;
      const int col = (k & 1) ? 0 : 1;
      const int e = ((j + par) & 1) ^ col;
      const int ar = e ? ar1 : ar0;
      if (act && (full || s >= z0 - 3 + 2 * k) && ((ar >> (k + 1)) & 1) && !(a.skip & 8)) {
        const int slot = sk[k + 1];
        const T ym = X(slot, e, ry - 1, px), yp = X(slot, e, ry + 1, px);
        const T partner = e ? xr0[4 - k] : xr1[4 - k];
        const T far = e ? X(slot, 0, ry, px + 1) : X(slot, 1, ry, px - 1);
        const T xm = e ? partner : far, xp = e ? far : partner;
        const T zm = e ? xr1[3 - k] : xr0[3 - k], zp = e ? xr1[5 - k] : xr0[5 - k];
        const T gv = e ? gr1[3 - k] : gr0[3 - k];
        T v;
        if (fl[j - zs] == 1) {
          v = op::relax_unit(f.ih2, f.invu, gv, zm, zp, ym, yp, xm, xp);
        } else {
          const Cell<T> c = (B && fl[j - zs] == 2) ? phase_cell(f) : cellw(wrap1(j, f.n0), wrap1(j + 1, f.n0), e);
          v = R ? op::relax_with_recip(rdw(wrap1(j, f.n0), e), f.ih2, gv, faces(c), zm, zp, ym, yp, xm, xp)
                : op::relax_with(c.diag, f.ih2, gv, faces(c), zm, zp, ym, yp, xm, xp);
        }
        if (e) xr1[4 - k] = v;
        else xr0[4 - k] = v;
        X(slot, e, ry, px) = v;
      }
    }
    // output at plane s - 3: z = x, partial sums r.z and r.z_old
    {
      const int j = s - 3;
      if (act && (full || (j >= z0 && j < z0 + f.lz)) && !(a.skip & 2)) {
        const int pl = wrap1(j, f.n0) * n12 + row;
        if ((ar0 >> 4) & 1) {
          const ZT zn = static_cast<ZT>(xr0[1]);
          acc_rz += rc0 * static_cast<double>(zn);
          acc_rzo += rc0 * static_cast<double>(zc0);
          a.z[pl + xw0] = zn;
        }
        if ((ar1 >> 4) & 1) {
          const ZT zn = static_cast<ZT>(xr1[1]);
          acc_rz += rc1 * static_cast<double>(zn);
          acc_rzo += rc1 * static_cast<double>(zc1);
          a.z[pl + xw1] = zn;
        }
      }
    }
    sl0 = sl0 == 4 ? 0 : sl0 + 1;
    __syncthreads();
  };
  int s0 = zs;
  for (; s0 < zs + 8 && s0 < ze; ++s0) body(s0, std::false_type{});
#pragma unroll 1
  for (; s0 < ze; ++s0) body(s0, std::true_type{});
  const int b = blockIdx.y * gridDim.x + blockIdx.x;
  const double t0 = block_sum(acc_rz, sh);
  if (tid == 0) a.part[b] = t0;
  const double t1 = block_sum(acc_rzo, sh);
  if (tid == 0) a.part[a.nb + b] = t1;
}

// ============================================================================ CG vector kernels (float64)

constexpr int kCgR = TT + 2;  // 34: tile with halo 1
constexpr int kCgThreads = 512;
constexpr int kCgRegion = kCgR * kCgR;                            // 1156
constexpr int kCgPer = (kCgRegion + kCgThreads - 1) / kCgThreads;  // 3 region cells per thread

// K p at an inner cell from the ring (in-plane neighbours of plane j, axis-0 neighbours).
// B = 1 (Config::shift): the cell's zeroth-order term joins the diagonal (load_cell<double, 1>
// reads f.cdiag, h^2 s in float64), so this is (s - D(w G .)) p; `dg` returns the diagonal.
template <int B = 0>
__device__ __forceinline__ double kop(const Geom<double>& f, int uni, const double* pj, const double* pm,
                                      const double* pp, int ry, int rx, int i, int iz, int iy, int ixx,
                                      double* dg = nullptr) {
  const double p = pj[ry * kCgR + rx];
  const double zm = pm[ry * kCgR + rx], zp = pp[ry * kCgR + rx];
  const double ym = pj[(ry - 1) * kCgR + rx], yp = pj[(ry + 1) * kCgR + rx];
  const double xm = pj[ry * kCgR + rx - 1], xp = pj[ry * kCgR + rx + 1];
  if (uni == 1) {
    if (dg) *dg = f.diagu;
    return op::apply_unit(f.diagu, f.ih2, p, zm, zp, ym, yp, xm, xp);
  }
  // uflag 2 (Config::cphase, B = 1 only): the phase constants instead of the loads, the same numbers
  const Cell<double> c = (B && uni == 2) ? phase_cell(f) : load_cell<double, B>(f, i, iz, iy, ixx);
  if (dg) *dg = c.diag;
  return op::apply_with(c.diag, f.ih2, p, faces(c), zm, zp, ym, yp, xm, xp);
}

// In-plane offsets of this thread's region cells (halo 1 around the tile), -1 when unused.
__device__ __forceinline__ void region_offsets(const Geom<double>& f, int y0, int x0, int (&off)[kCgPer],
                                               int (&loc)[kCgPer]) {
#pragma unroll
  for (int k = 0; k < kCgPer; ++k) {
    const int c = threadIdx.x + k * kCgThreads;
    if (c < kCgRegion) {
      const int ry = c / kCgR, rx = c - ry * kCgR;
      off[k] = wrap1(y0 - 1 + ry, f.n1) * f.n2 + wrap1(x0 - 1 + rx, f.n2);
      loc[k] = c;
    } else {
      off[k] = -1;
      loc[k] = 0;
    }
  }
}

template <typename ZT>
struct DirArgs {
  Geom<double> f;
  const ZT* z;
  double* pa;  // p buffers: the old one is pa when k is even
  double* pb;
  const CgState* st;
  double* part;  // [nb]: p.Kp
};

// Shared memory of dir: the ring of p planes, then kDirPD slots of the cp.async staging of
// z and the old p (per thread, its own region cells).
constexpr int kDirPD = 2;

template <typename ZT>
__host__ __device__ constexpr size_t dir_slot_bytes() {
  return (sizeof(double) + sizeof(ZT)) * kCgPer * kCgThreads;
}
template <typename ZT>
__host__ __device__ constexpr size_t dir_smem_bytes() {
  return sizeof(double) * 4 * kCgRegion + kDirPD * dir_slot_bytes<ZT>();
}

template <typename ZT, int B = 0>
__global__ void __launch_bounds__(kCgThreads, 2) dir(const __grid_constant__ DirArgs<ZT> a) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  double* ps = reinterpret_cast<double*>(smem_raw);  // [4][kCgRegion]
  unsigned char* stg = smem_raw + sizeof(double) * 4 * kCgRegion;
  __shared__ double sh[32];
  __shared__ unsigned char fl[kMaxSteps];
  const Geom<double>& f = a.f;
  const int tid = threadIdx.x;
  const int tile = blockIdx.x;
  const int y0 = (tile / f.ntx) * TT, x0 = (tile % f.ntx) * TT;
  const int z0 = blockIdx.y * f.lz;
  const int n12 = f.n1 * f.n2;
  load_flags(f.uflag, f.n0, f.ntiles, tile, z0, f.lz, fl);
  const int k = a.st->k;
  const double beta = a.st->beta;
  const bool first = k == 0;
  const double* pold = (k & 1) ? a.pb : a.pa;
  double* pnew = (k & 1) ? a.pa : a.pb;
  int off[kCgPer], loc[kCgPer];
  region_offsets(f, y0, x0, off, loc);
  const int se = z0 + f.lz + 1;
  auto slot_p = [&](int s) {
    return reinterpret_cast<double*>(stg + ((s % kDirPD + kDirPD) % kDirPD) * dir_slot_bytes<ZT>());
  };
  auto slot_z = [&](int s) { return reinterpret_cast<ZT*>(slot_p(s) + kCgPer * kCgThreads); };
  auto stage = [&](int s) {
    if (s < se) {
      const int pl = wrap1(s, f.n0) * n12;
      double* sp = slot_p(s);
      ZT* sz = slot_z(s);
#pragma unroll
      for (int q = 0; q < kCgPer; ++q)
        if (off[q] >= 0) {
          __pipeline_memcpy_async(sz + q * kCgThreads + tid, a.z + pl + off[q], sizeof(ZT));
          if (!first) __pipeline_memcpy_async(sp + q * kCgThreads + tid, pold + pl + off[q], sizeof(double));
        }
    }
    __pipeline_commit();
  };
#pragma unroll
  for (int q = 0; q < kDirPD; ++q) stage(z0 - 1 + q);
  __syncthreads();
  double acc = 0.0;
  for (int s = z0 - 1; s < se; ++s) {
    double* P = ps + (s & 3) * kCgRegion;
    __pipeline_wait_prior(kDirPD - 1);
    {
      const double* sp = slot_p(s);
      const ZT* sz = slot_z(s);
#pragma unroll
      for (int q = 0; q < kCgPer; ++q)
        if (off[q] >= 0) {
          const double zd = static_cast<double>(sz[q * kCgThreads + tid]);
          P[loc[q]] = first ? zd : fma(beta, sp[q * kCgThreads + tid], zd);
        }
    }
    stage(s + kDirPD);
    __syncthreads();
    const int j = s - 1;
    if (j >= z0 && j < z0 + f.lz) {
      const int jw = wrap1(j, f.n0), jw1 = wrap1(j + 1, f.n0);
      const int uni = fl[j - z0];
      const double* pj = ps + (j & 3) * kCgRegion;
      const double* pm = ps + ((j - 1) & 3) * kCgRegion;
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int c = tid + q * kCgThreads;
        const int iy = c >> 5, ixx = c & 31;
        const int yw = y0 + iy, xw = x0 + ixx;
        const int i = jw * n12 + yw * f.n2 + xw;
        const double kp = kop<B>(f, uni, pj, pm, P, iy + 1, ixx + 1, i, jw1 * n12 + yw * f.n2 + xw,
                                 jw * n12 + wrap1(yw + 1, f.n1) * f.n2 + xw, jw * n12 + yw * f.n2 + wrap1(xw + 1, f.n2));
        const double p = pj[(iy + 1) * kCgR + ixx + 1];
        acc = fma(p, kp, acc);
        pnew[i] = p;
      }
    }
  }
  const double t = block_sum(acc, sh);
  if (tid == 0) a.part[blockIdx.y * gridDim.x + blockIdx.x] = t;
}

struct UpdArgs {
  Geom<double> f;
  const double* pa;  // the current p is pb when k is even
  const double* pb;
  double* x;
  double* r;
  const CgState* st;
  double* part;  // [nb]: r.r
  int first = 0;  // Opt::first: in the first iteration of a solve from x = 0, x is not read (it is 0)
};

// B = 1 (Config::shift): K p carries the zeroth-order term and the partial sums are those of
// r.r / diag (fluidcraft.ref.helmholtz.make_solver measures the residual in the norm scaled by the
// diagonal).
template <int B = 0>
__global__ void __launch_bounds__(kCgThreads, 2) upd(const __grid_constant__ UpdArgs a) {
  __shared__ double ps[4][kCgRegion];
  __shared__ double sh[32];
  __shared__ unsigned char fl[kMaxSteps];
  const Geom<double>& f = a.f;
  const int tid = threadIdx.x;
  const int tile = blockIdx.x;
  const int y0 = (tile / f.ntx) * TT, x0 = (tile % f.ntx) * TT;
  const int z0 = blockIdx.y * f.lz;
  const int n12 = f.n1 * f.n2;
  load_flags(f.uflag, f.n0, f.ntiles, tile, z0, f.lz, fl);
  const int k = a.st->k;
  const double alpha = a.st->alpha;
  const double* pc = (k & 1) ? a.pa : a.pb;
  const bool xz = a.first && k == 0 && a.st->xzero;  // x = 0: fma(alpha, p, 0) without the read
  int off[kCgPer], loc[kCgPer];
  region_offsets(f, y0, x0, off, loc);
  int ioff[2];  // in-plane offsets of this thread's inner cells
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    const int c = tid + q * kCgThreads;
    ioff[q] = (y0 + (c >> 5)) * f.n2 + x0 + (c & 31);
  }
  double pv[kCgPer], xv[2], rv[2];
  auto load_p = [&](int s) {
    const int pl = wrap1(s, f.n0) * n12;
#pragma unroll
    for (int q = 0; q < kCgPer; ++q)
      if (off[q] >= 0) pv[q] = __ldg(pc + pl + off[q]);
  };
  auto load_xr = [&](int j) {
    if (j >= z0 && j < z0 + f.lz) {
      const int pl = wrap1(j, f.n0) * n12;
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        xv[q] = xz ? 0.0 : a.x[pl + ioff[q]];
        rv[q] = a.r[pl + ioff[q]];
      }
    }
  };
  load_p(z0 - 1);
  load_xr(z0);
  double acc = 0.0;
  for (int s = z0 - 1; s < z0 + f.lz + 1; ++s) {
    double* P = ps[s & 3];
#pragma unroll
    for (int q = 0; q < kCgPer; ++q)
      if (off[q] >= 0) P[loc[q]] = pv[q];
    if (s + 1 < z0 + f.lz + 1) load_p(s + 1);
    const double xc0 = xv[0], xc1 = xv[1], rc0 = rv[0], rc1 = rv[1];
    load_xr(s);
    __syncthreads();
    const int j = s - 1;
    if (j >= z0 && j < z0 + f.lz) {
      const int jw = wrap1(j, f.n0), jw1 = wrap1(j + 1, f.n0);
      const int uni = fl[j - z0];
      const double* pj = ps[j & 3];
      const double* pm = ps[(j - 1) & 3];
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int c = tid + q * kCgThreads;
        const int iy = c >> 5, ixx = c & 31;
        const int yw = y0 + iy, xw = x0 + ixx;
        const int i = jw * n12 + ioff[q];
        double dg = 1.0;
        const double kp = kop<B>(f, uni, pj, pm, P, iy + 1, ixx + 1, i, jw1 * n12 + ioff[q],
                                 jw * n12 + wrap1(yw + 1, f.n1) * f.n2 + xw, jw * n12 + yw * f.n2 + wrap1(xw + 1, f.n2),
                                 B ? &dg : nullptr);
        const double p = pj[(iy + 1) * kCgR + ixx + 1];
        a.x[i] = fma(alpha, p, q ? xc1 : xc0);
        const double rn = (q ? rc1 : rc0) - alpha * kp;
        a.r[i] = rn;
        if (B) acc = acc + (rn * rn) / dg;
        else acc = fma(rn, rn, acc);
      }
    }
  }
  const double t = block_sum(acc, sh);
  if (tid == 0) a.part[blockIdx.y * gridDim.x + blockIdx.x] = t;
}

// ============================================================================ pointwise kernels

constexpr int kInitCells = 8192;  // cells per block of the init sum

// x = 0, r = -rhs, z = 0; partial sums of rhs.rhs.
template <typename ZT>
__global__ void __launch_bounds__(256) init(int64_t cells, const double* __restrict__ rhs, double* x, double* r,
                                            ZT* z, double* part) {
  __shared__ double sh[32];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kInitCells;
  double acc = 0.0;
  for (int t = threadIdx.x; t < kInitCells; t += 256) {
    const int64_t i = base + t;
    if (i < cells) {
      const double v = rhs[i];
      x[i] = 0.0;
      r[i] = -v;
      z[i] = ZT(0);
      acc = fma(v, v, acc);
    }
  }
  const double s = block_sum(acc, sh);
  if (threadIdx.x == 0) part[blockIdx.x] = s;
}

// Opt::first: r = -rhs and the partial sums of rhs.rhs only (x and z are not written: the first
// update does not read x, and z_old is not used in the first iteration).
__global__ void __launch_bounds__(256) init_r(int64_t cells, const double* __restrict__ rhs, double* r, double* part) {
  __shared__ double sh[32];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kInitCells;
  double acc = 0.0;
  for (int t = threadIdx.x; t < kInitCells; t += 256) {
    const int64_t i = base + t;
    if (i < cells) {
      const double v = rhs[i];
      r[i] = -v;
      acc = fma(v, v, acc);
    }
  }
  const double s = block_sum(acc, sh);
  if (threadIdx.x == 0) part[blockIdx.x] = s;
}

// ---------------------------------------------------------------- live-constant projection (Config::compatible)
// fluidcraft.ref.poisson.solve_weighted(compatible=True): the constant on the live cells is projected out of the
// residual and of the preconditioned residual, v -= (sum over live v) / (live count) on the live cells.

// Partial sums over the live cells of v (v = nullptr: of 1, the live count), kInitCells cells per block.
__global__ void __launch_bounds__(256) live_sum(int64_t cells, const double* __restrict__ v,
                                                const unsigned char* __restrict__ dead, double* part) {
  __shared__ double sh[32];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kInitCells;
  double acc = 0.0;
  for (int t = threadIdx.x; t < kInitCells; t += 256) {
    const int64_t i = base + t;
    if (i < cells && !__ldg(dead + i)) acc += v ? v[i] : 1.0;
  }
  const double s = block_sum(acc, sh);
  if (threadIdx.x == 0) part[blockIdx.x] = s;
}

// One block: out = the fixed-order fold of part[0 .. nb).
__global__ void live_fold(const double* __restrict__ part, int nb, double* out) {
  __shared__ double sh[32];
  const double t = fold(part, nb, sh);
  if (threadIdx.x == 0) *out = t;
}

// v -= m on the live cells, m = fold(pc) / count (every block folds the same partials in the same order, so
// every block has the same m); partial sums over all cells of v.w with the projected v (w = nullptr: v.v).
__global__ void __launch_bounds__(256) live_shift(int64_t cells, double* v, const unsigned char* __restrict__ dead,
                                                  const double* __restrict__ pc, int nbc,
                                                  const double* __restrict__ count, const double* w, double* part) {
  __shared__ double sh[32];
  __shared__ double ms;
  const double tot = fold(pc, nbc, sh);
  if (threadIdx.x == 0) {
    const double n = *count;
    ms = n > 0.0 ? tot / n : 0.0;
  }
  __syncthreads();
  const double m = ms;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kInitCells;
  double acc = 0.0;
  for (int t = threadIdx.x; t < kInitCells; t += 256) {
    const int64_t i = base + t;
    if (i < cells) {
      double vi = v[i];
      if (!__ldg(dead + i)) {
        vi -= m;
        v[i] = vi;
      }
      acc = fma(vi, w ? w[i] : vi, acc);
    }
  }
  const double s = block_sum(acc, sh);
  if (threadIdx.x == 0) part[blockIdx.x] = s;
}

// Config::shift: the start of a solve of (s - D(w G .)) x = rhs from the x0 in x
// (fluidcraft.ref.helmholtz.make_solver): r = rhs - A x0 on live cells and 0 on dead ones, z = 0, and
// the partial sums of rhs.rhs / diag and r.r / diag. Neighbours are read from global memory
// (the operator's arithmetic is load_cell<double, 1> and op::weighted_sum, as in the CG kernels).
__global__ void __launch_bounds__(256) init_shift(const Geom<double> f, const double* __restrict__ rhs,
                                                  const double* __restrict__ x, double* r, void* z, int zbytes,
                                                  double* part_bb, double* part_rr) {
  __shared__ double sh[32];
  const int64_t cells = static_cast<int64_t>(f.n0) * f.n1 * f.n2;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kInitCells;
  double abb = 0.0, arr = 0.0;
  for (int t = threadIdx.x; t < kInitCells; t += 256) {
    const int64_t i = base + t;
    if (i < cells) {
      const int xx = static_cast<int>(i % f.n2);
      const int yy = static_cast<int>((i / f.n2) % f.n1);
      const int zz = static_cast<int>(i / (static_cast<int64_t>(f.n1) * f.n2));
      const int64_t n12 = static_cast<int64_t>(f.n1) * f.n2;
      const int64_t izp = wrap1(zz + 1, f.n0) * n12 + yy * f.n2 + xx, izm = wrap1(zz - 1, f.n0) * n12 + yy * f.n2 + xx;
      const int64_t iyp = zz * n12 + wrap1(yy + 1, f.n1) * f.n2 + xx, iym = zz * n12 + wrap1(yy - 1, f.n1) * f.n2 + xx;
      const int64_t ixp = zz * n12 + yy * f.n2 + wrap1(xx + 1, f.n2), ixm = zz * n12 + yy * f.n2 + wrap1(xx - 1, f.n2);
      const Cell<double> c = load_cell<double, 1>(f, i, izp, iyp, ixp);
      double rv = 0.0, bv = 0.0;
      if (!c.dead) {
        bv = rhs[i];
        const double ax = op::apply_with(c.diag, f.ih2, x[i], faces(c), x[izm], x[izp], x[iym], x[iyp], x[ixm], x[ixp]);
        rv = bv - ax;
        abb = abb + (bv * bv) / c.diag;
        arr = arr + (rv * rv) / c.diag;
      }
      r[i] = rv;
      if (zbytes == 4) static_cast<float*>(z)[i] = 0.0f;
      else static_cast<double*>(z)[i] = 0.0;
    }
  }
  const double sb = block_sum(abb, sh);
  if (threadIdx.x == 0) part_bb[blockIdx.x] = sb;
  const double sr = block_sum(arr, sh);
  if (threadIdx.x == 0) part_rr[blockIdx.x] = sr;
}

// K-IB2: y = K x with init_shift's arithmetic (load_cell<double, B> and apply_with;
// B = 1 with Config::shift), y = 0 on dead cells.
template <int B>
__global__ void __launch_bounds__(256) apply_k(const Geom<double> f, const double* __restrict__ x,
                                               double* __restrict__ y) {
  const int64_t cells = static_cast<int64_t>(f.n0) * f.n1 * f.n2;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kInitCells;
  for (int t = threadIdx.x; t < kInitCells; t += 256) {
    const int64_t i = base + t;
    if (i < cells) {
      const int xx = static_cast<int>(i % f.n2);
      const int yy = static_cast<int>((i / f.n2) % f.n1);
      const int zz = static_cast<int>(i / (static_cast<int64_t>(f.n1) * f.n2));
      const int64_t n12 = static_cast<int64_t>(f.n1) * f.n2;
      const int64_t izp = wrap1(zz + 1, f.n0) * n12 + yy * f.n2 + xx, izm = wrap1(zz - 1, f.n0) * n12 + yy * f.n2 + xx;
      const int64_t iyp = zz * n12 + wrap1(yy + 1, f.n1) * f.n2 + xx, iym = zz * n12 + wrap1(yy - 1, f.n1) * f.n2 + xx;
      const int64_t ixp = zz * n12 + yy * f.n2 + wrap1(xx + 1, f.n2), ixm = zz * n12 + yy * f.n2 + wrap1(xx - 1, f.n2);
      const Cell<double> c = load_cell<double, B>(f, i, izp, iyp, ixp);
      y[i] = c.dead ? 0.0
                    : op::apply_with(c.diag, f.ih2, x[i], faces(c), x[izm], x[izp], x[iym], x[iyp], x[ixm], x[ixp]);
    }
  }
}

// K-IB2: the float32 cycle's z widened into the caller's float64 array.
__global__ void __launch_bounds__(256) widen_k(int64_t n, const float* __restrict__ a, double* __restrict__ b) {
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    b[i] = static_cast<double>(a[i]);
}

// dead cells (every face weight zero) and the weights in the cycle precision
template <typename T>
__global__ void prep_cells(int n0, int n1, int n2, const double* w0, const double* w1, const double* w2,
                           unsigned char* dead, T* v0, T* v1, T* v2) {
  const int64_t cells = static_cast<int64_t>(n0) * n1 * n2;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < cells;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int x = static_cast<int>(i % n2);
    const int y = static_cast<int>((i / n2) % n1);
    const int z = static_cast<int>(i / (static_cast<int64_t>(n1) * n2));
    const int64_t iz = (static_cast<int64_t>(wrap1(z + 1, n0)) * n1 + y) * n2 + x;
    const int64_t iy = (static_cast<int64_t>(z) * n1 + wrap1(y + 1, n1)) * n2 + x;
    const int64_t ix = (static_cast<int64_t>(z) * n1 + y) * n2 + wrap1(x + 1, n2);
    dead[i] = (w0[i] == 0.0 && w0[iz] == 0.0 && w1[i] == 0.0 && w1[iy] == 0.0 && w2[i] == 0.0 &&
               w2[ix] == 0.0)
                  ? 1
                  : 0;
    v0[i] = static_cast<T>(w0[i]);
    v1[i] = static_cast<T>(w1[i]);
    v2[i] = static_cast<T>(w2[i]);
  }
}

// uflag[z][tile] = 1 when every weight read near the tile at plane z equals 1: the region
// [y0 - 6, y0 + 38) x [x0 - 6, x0 + 38), the faces of axes 1, 2 at z and of axis 0 at z, z + 1.
__global__ void prep_flags(int n0, int n1, int n2, int ntx, const double* w0, const double* w1, const double* w2,
                           unsigned char* uflag) {
  const int tile = blockIdx.x, z = blockIdx.y;
  const int y0 = (tile / ntx) * 32, x0 = (tile % ntx) * 32;
  const int zp = wrap1(z + 1, n0);
  int ok = 1;
  for (int c = threadIdx.x; c < 44 * 44; c += blockDim.x) {
    const int y = wrap(y0 - 6 + c / 44, n1), x = wrap(x0 - 6 + c % 44, n2);
    const int64_t i = (static_cast<int64_t>(z) * n1 + y) * n2 + x;
    const int64_t i1 = (static_cast<int64_t>(zp) * n1 + y) * n2 + x;
    if (!(w0[i] == 1.0 && w0[i1] == 1.0 && w1[i] == 1.0 && w2[i] == 1.0)) ok = 0;
  }
  ok = __syncthreads_and(ok);
  if (threadIdx.x == 0) uflag[static_cast<int64_t>(z) * gridDim.x + tile] = ok ? 1 : 0;
}

// Config::cphase: uflag[z][tile] = 2 when, over the region of prep_flags, every weight read equals pw, every
// cell's extra diagonal (float64) equals pcd and no cell is dead; the flag of the B = 1 kernels' phase_cell.
// The float32 copies are casts of these float64 numbers, so the equality holds for them too.
__global__ void prep_phase(int n0, int n1, int n2, int ntx, const double* w0, const double* w1, const double* w2,
                           const double* cd, const unsigned char* dead, double pw, double pcd, unsigned char* uflag) {
  const int tile = blockIdx.x, z = blockIdx.y;
  const int y0 = (tile / ntx) * 32, x0 = (tile % ntx) * 32;
  const int zp = wrap1(z + 1, n0);
  int ok = 1;
  for (int c = threadIdx.x; c < 44 * 44; c += blockDim.x) {
    const int y = wrap(y0 - 6 + c / 44, n1), x = wrap(x0 - 6 + c % 44, n2);
    const int64_t i = (static_cast<int64_t>(z) * n1 + y) * n2 + x;
    const int64_t i1 = (static_cast<int64_t>(zp) * n1 + y) * n2 + x;
    if (!(w0[i] == pw && w0[i1] == pw && w1[i] == pw && w2[i] == pw && cd[i] == pcd && dead[i] == 0)) ok = 0;
  }
  ok = __syncthreads_and(ok);
  if (threadIdx.x == 0) uflag[static_cast<int64_t>(z) * gridDim.x + tile] = ok ? 2 : 0;
}


// ============================================================================ strip kernels (Opt::pre, Opt::post)
//
// pre2 and post2 compute exactly what pre and post compute, with the same per-cell
// expressions in the same order (so the same bits), and move the data
// differently:
//
// * a thread owns 2 rows x 4 columns of the tile region (8 cells): in-plane neighbours
//   inside the block come from registers, so a half-sweep takes 2 pair loads (the rows above
//   and below), 2 single loads (the columns left and right) and 2 pair stores for 4 cell
//   updates, against 3 loads and 1 store per update in pre and post;
// * UNR = 6: the march along axis 0 is unrolled by kU = 6, the length of the register queue of
//   the thread's columns and the number of slots of the shared ring of the iterate, so every
//   queue and ring index is a compile-time constant (no register rotation, no slot
//   arithmetic), and so is the parity of every cell. UNR = 2: unrolled by 2 (the parity), the
//   register queue is indexed relative to the step and shifted by moves at its end, the ring
//   slots are computed at run time: about a third of the code (the 6-step loop does not fit
//   the instruction cache);
// * the region starts on an even row and column, so cell (a, b) of a thread has colour
//   (z + a + b) mod 2 and the red cells of a row are the two even or the two odd ones.
//
// Shared layout of one plane of the region: parity arrays E (even columns) and O (odd), each
// with NYT + 2 row pairs (one pad pair above and below) of stride S2, rows a = 0, 1 of a pair
// at offsets 0 and S1. The cells of thread (m, t) sit at (m + 1) S2 + a S1 + 2 t + {0, 1}:
// E holds columns b = 0, 2, O columns b = 1, 3. S2 = 2 NXT (mod 32) puts the pair loads of a
// warp on 32 distinct banks. Cells outside the region are read only into results that are
// never used (the valid part of each stage shrinks by one cell per stage, as in pre and post).

namespace strip {

constexpr int kU = 6;
constexpr int kFO = 5;  // flags of the planes from zs - kFO (stages start on planes below zs)

__host__ __device__ constexpr int row_pair_stride(int nxt, int s1) {
  int s = 2 * s1;
  while ((s - 2 * nxt) % 32 != 0) ++s;
  return s;
}

template <int RX_, int RY_>
struct Lay {
  static constexpr int RX = RX_, RY = RY_;
  static constexpr int NXT = RX / 4, NYT = RY / 2, NT = NXT * NYT;
  static constexpr int THREADS = (NT + 31) / 32 * 32;
  static constexpr int S1 = RX / 2;
  static constexpr int S2 = row_pair_stride(NXT, S1);
  static constexpr int PAR = (NYT + 2) * S2;
  static constexpr int PLANE = 2 * PAR;
  static_assert(RX % 4 == 0 && RY % 2 == 0, "the region splits into blocks of 2 x 4 cells");
};

template <typename T>
struct V2;
template <>
struct V2<float> {
  using t = float2;
};
template <>
struct V2<double> {
  using t = double2;
};

template <typename T>
__device__ __forceinline__ typename V2<T>::t ld2(const T* p) {
  return *reinterpret_cast<const typename V2<T>::t*>(p);
}
template <typename T>
__device__ __forceinline__ void st2(T* p, T x, T y) {
  typename V2<T>::t v;
  v.x = x;
  v.y = y;
  *reinterpret_cast<typename V2<T>::t*>(p) = v;
}

// The per-cell expressions of pre and post (fine.cuh above), unchanged.
template <typename T>
__device__ __forceinline__ T hs_unit(const Geom<T>& f, T g, T zm, T zp, T ym, T yp, T xm, T xp) {
  return op::relax_unit(f.ih2, f.invu, g, zm, zp, ym, yp, xm, xp);
}
template <typename T>
__device__ __forceinline__ T hs_w(const Geom<T>& f, const Cell<T>& c, T g, T zm, T zp, T ym, T yp, T xm, T xp) {
  return op::relax_with(c.diag, f.ih2, g, faces(c), zm, zp, ym, yp, xm, xp);
}
template <typename T>
__device__ __forceinline__ T res_unit(const Geom<T>& f, T g, T xv, T zm, T zp, T ym, T yp, T xm, T xp) {
  return op::residual_unit(f.diagu, f.ih2, g, xv, zm, zp, ym, yp, xm, xp);
}
template <typename T>
__device__ __forceinline__ T res_w(const Geom<T>& f, const Cell<T>& c, T g, T xv, T zm, T zp, T ym, T yp, T xm,
                                   T xp) {
  return c.dead ? T(0) : op::residual_with(c.diag, f.ih2, g, xv, faces(c), zm, zp, ym, yp, xm, xp);
}

// Global offsets of a thread's cells: rows a = 0, 1 (and the rows below them, for the face
// weights of axis 1), columns b = 0..3 (and b = 4, for the face weights of axis 2).
struct Cols {
  int row[2], rowp[2], xw[5];
  __device__ __forceinline__ void init(int yg, int xg, int n1, int n2) {
#pragma unroll
    for (int a = 0; a < 2; ++a) {
      row[a] = wrap1(yg + a, n1) * n2;
      rowp[a] = wrap1(yg + a + 1, n1) * n2;
    }
#pragma unroll
    for (int b = 0; b < 5; ++b) xw[b] = wrap1(xg + b, n2);
  }
};

template <typename T>
__device__ __forceinline__ Cell<T> cell_at(const Geom<T>& f, const Cols& c, int pl, int pl1, int a, int b) {
  return load_cell(f, pl + c.row[a] + c.xw[b], pl1 + c.row[a] + c.xw[b], pl + c.rowp[a] + c.xw[b],
                   pl + c.row[a] + c.xw[b + 1]);
}

// The unit-weight flags of the planes [zs, zs + count) of a TX x TY tile: every 32 x 32 tile
// of uflag that it touches must be flagged (uflag's region, halo 6, covers the strip regions).
template <int TX, int TY>
__device__ __forceinline__ void load_flags_tile(const unsigned char* uflag, int n0, int ntiles32, int ntx32, int y0,
                                                int x0, int zs, int count, unsigned char* fl, int nthreads) {
  constexpr int NY = (TY + 31) / 32, NX = (TX + 31) / 32;
  const int ty = y0 / 32, tx = x0 / 32;
  for (int t = threadIdx.x; t < count; t += nthreads) {
    const unsigned char* u = uflag + static_cast<int64_t>(wrap1(zs + t, n0)) * ntiles32;
    unsigned char ok = 1;
#pragma unroll
    for (int i = 0; i < NY; ++i)
#pragma unroll
      for (int j = 0; j < NX; ++j) ok &= u[(ty + i) * ntx32 + tx + j];
    fl[t] = ok;
  }
}

// The queue of UNR = 2: entry d holds plane s - d (pre2) or s + 1 - d (post2); after a step every
// entry moves one place down.
template <typename T>
__device__ __forceinline__ void shift_queue(T (&X)[kU][2][4], T (&G)[kU][2][4]) {
#pragma unroll
  for (int d = kU - 1; d > 0; --d)
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        X[d][a][b] = X[d - 1][a][b];
        G[d][a][b] = G[d - 1][a][b];
      }
}

// ---------------------------------------------------------------------------- pre2

template <int TX_, int TY_>
struct PreCfg {
  static constexpr int TX = TX_, TY = TY_, H = 6;
  using L = Lay<TX + 2 * H, TY + 2 * H>;
  static constexpr int PD = 3;                    // prefetch distance (planes); divides kU
  static constexpr int RN = TX + 2, RM = TY + 2;  // residual plane of the restriction (halo 1)
  static constexpr int NC = (TX / 2) * (TY / 2);  // coarse cells of a tile plane
  static constexpr int CPT = (NC + L::THREADS - 1) / L::THREADS;
  static_assert(kU % PD == 0, "the staging slots must repeat with the unroll");
};

template <typename T, typename G, int TX, int TY>
__host__ __device__ constexpr size_t pre2_x_bytes() {
  using C = PreCfg<TX, TY>;
  return (sizeof(T) * (kU * C::L::PLANE + 2 * C::RM * C::RN) + 15) / 16 * 16;
}
template <typename T, typename G, int TX, int TY>
__host__ __device__ constexpr size_t pre2_smem_bytes() {
  using C = PreCfg<TX, TY>;
  return pre2_x_bytes<T, G, TX, TY>() + sizeof(G) * 2 * C::PD * 4 * C::L::THREADS;
}

// Grid: (tiles of TX x TY, n0 / lz). Arguments as pre; skip bits (SKIPS only) as pre.
template <typename T, typename G, int TX, int TY, bool SKIPS, int UNR = 6>
__global__ void __launch_bounds__(PreCfg<TX, TY>::L::THREADS, 1) pre2(const __grid_constant__ PreArgs<T, G> args) {
  static_assert(UNR == 6 || UNR == 2, "unroll by 6 or 2");
  using C = PreCfg<TX, TY>;
  using L = typename C::L;
  using G2 = typename V2<G>::t;
  constexpr int H = C::H, NXT = L::NXT, THREADS = L::THREADS, S1 = L::S1, S2 = L::S2, PAR = L::PAR;
  constexpr int PLANE = L::PLANE, RN = C::RN, RM = C::RM, PD = C::PD, CPT = C::CPT, NC = C::NC;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  T* xs = reinterpret_cast<T*>(smem_raw);  // [kU][E, O][...]: the ring of the iterate
  T* rs = xs + kU * PLANE;                 // [2][RM][RN]: residual planes
  G2* stg = reinterpret_cast<G2*>(smem_raw + pre2_x_bytes<T, G, TX, TY>());  // [PD][4][THREADS]
  __shared__ unsigned char fl[kMaxSteps];
  const Geom<T>& f = args.f;
  const int skip = SKIPS ? args.skip : 0;
  const int tid = threadIdx.x;
  const int ntx = f.n2 / TX;
  const int y0 = (blockIdx.x / ntx) * TY, x0 = (blockIdx.x % ntx) * TX;
  const int z0 = blockIdx.y * f.lz;
  const int zs = z0 - 5, ze = z0 + f.lz + 5;  // steps; zs is odd (z0 even)
  load_flags_tile<TX, TY>(f.uflag, f.n0, f.ntiles, f.ntx, y0, x0, zs - kFO, ze - zs + 2 * kFO + 2, fl, THREADS);
  const bool act = tid < L::NT;
  const int m = act ? tid / NXT : 0, tq = act ? tid - m * NXT : 0;
  const int n12 = f.n1 * f.n2;
  Cols cc;
  cc.init(y0 - H + 2 * m, x0 - H + 4 * tq, f.n1, f.n2);
  const int tb = (m + 1) * S2 + 2 * tq;
  // residual plane (local rows and columns [H - 1, H + T + 1)) and own cells ([H, H + T))
  int resm = 0;
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int lr = 2 * m + a, lc = 4 * tq + b;
      if (act && lr >= H - 1 && lr < H + TY + 1 && lc >= H - 1 && lc < H + TX + 1) resm |= 1 << (a * 4 + b);
    }
  int ownm = 0;  // bit a * 2 + h: the pair (a, columns 2h, 2h + 1) lies in the tile
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int lr = 2 * m + a, lc = 4 * tq + 2 * hh;
      if (act && lr >= H && lr < H + TY && lc >= H && lc < H + TX) ownm |= 1 << (a * 2 + hh);
    }
  const int rbase = (2 * m - (H - 1)) * RN + 4 * tq - (H - 1);  // residual plane index of cell (0, 0)

  auto stage = [&](int j, int slot) {
    if (act && j < ze && !(skip & 1)) {
      const int pl = wrap1(j, f.n0) * n12;
      G2* d = stg + slot * 4 * THREADS + tid;
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh)
          __pipeline_memcpy_async(d + (a * 2 + hh) * THREADS, args.g + pl + cc.row[a] + cc.xw[2 * hh], sizeof(G2));
    }
    __pipeline_commit();
  };

  T X[kU][2][4];   // the thread's cells, plane p in slot (p - zs) mod kU
  T Gq[kU][2][4];  // right-hand side, same slots
#pragma unroll
  for (int u = 0; u < kU; ++u)
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int b = 0; b < 4; ++b) X[u][a][b] = Gq[u][a][b] = T(0);
  T cur[CPT], prv[CPT];
#pragma unroll
  for (int i = 0; i < CPT; ++i) cur[i] = prv[i] = T(0);
  const T W[4] = {T(0.25), T(0.75), T(0.75), T(0.25)};
  const int cn1 = f.n1 / 2, cn2 = f.n2 / 2;
#pragma unroll
  for (int k = 0; k < PD; ++k) stage(zs + k, k);
  __syncthreads();

  // half-sweep of stage K (plane s - K, colour K mod 2) in step U
  auto hsweep = [&](auto Uc, auto Kc, auto Wc, int s) {
    constexpr int U = decltype(Uc)::value, K = decltype(Kc)::value;
    constexpr bool UNIT = decltype(Wc)::value;  // every plane of the group has unit weights
    constexpr int PJ = (1 + U + K) & 1;  // parity of plane s - K (zs odd)
    constexpr int COL = K & 1;
    // queue slots of planes s - K, s - K - 1, s - K + 1 (UNR 2: relative to the step, K - 1 unused for K = 0)
    constexpr int QJ = UNR == 6 ? (U - K + 2 * kU) % kU : K;
    constexpr int QM = UNR == 6 ? (U - K - 1 + 2 * kU) % kU : K + 1;
    constexpr int QP = UNR == 6 ? (U - K + 1 + 2 * kU) % kU : (K > 0 ? K - 1 : 0);
    constexpr int BP0 = (COL + PJ) & 1, BP1 = BP0 ^ 1;  // parity of the updated cells in rows 0 and 1
    const int j = s - K;
    const bool uni = UNIT || fl[j - zs + kFO];
    T* P = xs + (UNR == 6 ? QJ : (s - zs - K + 2 * kU) % kU) * PLANE;
    T v[2][2];
    if constexpr (K == 0) {
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int b = (a ? BP1 : BP0) + 2 * hh;
          const T g = Gq[QJ][a][b];
          if (uni) {
            v[a][hh] = g * f.invu;
          } else {
            const int jw = wrap1(j, f.n0);
            const Cell<T> c = cell_at(f, cc, jw * n12, wrap1(j + 1, f.n0) * n12, a, b);
            v[a][hh] = g / c.diag;
          }
        }
    } else {
      const auto up = ld2(P + BP0 * PAR + tb - S2 + S1);  // row 2m - 1, updated columns of row 0
      const auto dn = ld2(P + BP1 * PAR + tb + S2);       // row 2m + 2, updated columns of row 1
      // the row whose updated cells include b = 0 needs its left neighbour, the other one b = 3's right
      const T lft = P[1 * PAR + tb + (BP0 == 0 ? 0 : S1) - 1];
      const T rgt = P[0 * PAR + tb + (BP0 == 1 ? 0 : S1) + 2];
      const int jw = wrap1(j, f.n0), jw1 = wrap1(j + 1, f.n0);
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int b = (a ? BP1 : BP0) + 2 * hh;
          const T zm = X[QM][a][b], zp = X[QP][a][b];
          const T ym = a == 0 ? (hh ? up.y : up.x) : X[QJ][0][b];
          const T yp = a == 0 ? X[QJ][1][b] : (hh ? dn.y : dn.x);
          const T xm = b == 0 ? lft : X[QJ][a][b == 0 ? 0 : b - 1];
          const T xp = b == 3 ? rgt : X[QJ][a][b == 3 ? 3 : b + 1];
          const T g = Gq[QJ][a][b];
          if (uni) {
            v[a][hh] = hs_unit(f, g, zm, zp, ym, yp, xm, xp);
          } else {
            const Cell<T> c = cell_at(f, cc, jw * n12, jw1 * n12, a, b);
            v[a][hh] = hs_w(f, c, g, zm, zp, ym, yp, xm, xp);
          }
        }
    }
#pragma unroll
    for (int a = 0; a < 2; ++a) {
      const int bp = a ? BP1 : BP0;
      X[QJ][a][bp] = v[a][0];
      X[QJ][a][bp + 2] = v[a][1];
      st2(P + bp * PAR + tb + a * S1, v[a][0], v[a][1]);
    }
  };

  auto step = [&](auto Uc, auto Wc, int s) {
    constexpr int U = decltype(Uc)::value;
    constexpr bool UNIT = decltype(Wc)::value;
    constexpr int PS = (1 + U) & 1;  // parity of plane s
    constexpr int Q0 = UNR == 6 ? U : 0;  // queue slot of plane s
    const int sslot = UNR == 6 ? U % PD : (s - zs) % PD;
    // right-hand side of plane s (this thread's copies)
    __pipeline_wait_prior(PD - 1);
    {
      const G2* sp = stg + sslot * 4 * THREADS + tid;
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const G2 g = sp[(a * 2 + hh) * THREADS];
          Gq[Q0][a][2 * hh] = static_cast<T>(g.x);
          Gq[Q0][a][2 * hh + 1] = static_cast<T>(g.y);
        }
    }
    stage(s + PD, sslot);
    if (act) {
      if (!(skip & 16)) hsweep(Uc, std::integral_constant<int, 0>{}, Wc, s);
      if (!(skip & 2)) {
        hsweep(Uc, std::integral_constant<int, 1>{}, Wc, s);
        hsweep(Uc, std::integral_constant<int, 2>{}, Wc, s);
        hsweep(Uc, std::integral_constant<int, 3>{}, Wc, s);
      }
    }
    // residual at plane s - 4 (final iterate), both colours; x_mg there
    T* R = rs + PS * RM * RN;
    if (act && !(skip & 4)) {
      constexpr int QJ = UNR == 6 ? (U - 4 + 2 * kU) % kU : 4;
      constexpr int QM = UNR == 6 ? (U - 5 + 2 * kU) % kU : 5;
      constexpr int QP = UNR == 6 ? (U - 3 + 2 * kU) % kU : 3;
      const int j = s - 4, jw = wrap1(j, f.n0);
      const bool uni = UNIT || fl[j - zs + kFO];
      const T* P = xs + (UNR == 6 ? QJ : (s - zs - 4 + 2 * kU) % kU) * PLANE;
      const auto ue = ld2(P + tb - S2 + S1), uo = ld2(P + PAR + tb - S2 + S1);  // row 2m - 1
      const auto de = ld2(P + tb + S2), dd = ld2(P + PAR + tb + S2);            // row 2m + 2
      T lft[2], rgt[2];
#pragma unroll
      for (int a = 0; a < 2; ++a) {
        lft[a] = P[PAR + tb + a * S1 - 1];
        rgt[a] = P[tb + a * S1 + 2];
      }
      const int jw1 = wrap1(j + 1, f.n0);
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const T zm = X[QM][a][b], zp = X[QP][a][b];
          const T upv = (b & 1) ? ((b >> 1) ? uo.y : uo.x) : ((b >> 1) ? ue.y : ue.x);
          const T dnv = (b & 1) ? ((b >> 1) ? dd.y : dd.x) : ((b >> 1) ? de.y : de.x);
          const T ym = a == 0 ? upv : X[QJ][0][b];
          const T yp = a == 0 ? X[QJ][1][b] : dnv;
          const T xm = b == 0 ? lft[a] : X[QJ][a][b == 0 ? 0 : b - 1];
          const T xp = b == 3 ? rgt[a] : X[QJ][a][b == 3 ? 3 : b + 1];
          const T xv = X[QJ][a][b], g = Gq[QJ][a][b];
          T res;
          if (uni) {
            res = res_unit(f, g, xv, zm, zp, ym, yp, xm, xp);
          } else {
            const Cell<T> c = cell_at(f, cc, jw * n12, jw1 * n12, a, b);
            res = res_w(f, c, g, xv, zm, zp, ym, yp, xm, xp);
          }
          if ((resm >> (a * 4 + b)) & 1) R[rbase + a * RN + b] = res;
        }
      if (j >= z0 && j < z0 + f.lz) {
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh)
            if ((ownm >> (a * 2 + hh)) & 1)
              st2(args.xmg + jw * n12 + cc.row[a] + cc.xw[2 * hh], X[QJ][a][2 * hh], X[QJ][a][2 * hh + 1]);
      }
    }
    __syncthreads();
    // restriction of the residual plane s - 4: in-plane now, along axis 0 by accumulation (as pre)
    if (!(skip & 8)) {
      const int j = s - 4;
#pragma unroll
      for (int i = 0; i < CPT; ++i) {
        const int c = tid + i * THREADS;
        if (c < NC) {
          const int cy = c / (TX / 2), cx = c - cy * (TX / 2);
          T r2 = T(0);
#pragma unroll
          for (int ty = 0; ty < 4; ++ty) {
            const T* rr = R + (2 * cy + ty) * RN + 2 * cx;
            T rsum = W[0] * rr[0];
            rsum = fma(W[1], rr[1], rsum);
            rsum = fma(W[2], rr[2], rsum);
            rsum = fma(W[3], rr[3], rsum);
            r2 = ty == 0 ? W[0] * rsum : fma(W[ty], rsum, r2);
          }
          if (PS) {  // j = 2I - 1
            prv[i] = fma(W[1], r2, cur[i]);
            cur[i] = W[0] * r2;
          } else {   // j = 2I
            cur[i] = fma(W[1], r2, cur[i]);
            prv[i] = fma(W[3], r2, prv[i]);
            const int ic = (j >> 1) - 1;
            if (ic >= z0 / 2 && ic < z0 / 2 + f.lz / 2)
              args.gc[(static_cast<int64_t>(ic) * cn1 + y0 / 2 + cy) * cn2 + x0 / 2 + cx] = prv[i] * T(0.125);
          }
        }
      }
    }
    if constexpr (UNR == 2) shift_queue(X, Gq);
  };

#pragma unroll 1
  for (int s = zs; s < ze; s += UNR) {
    // (a group-level unit/weighted split was tried: two instantiations of the group put the
    // register queues on the stack)
    step(std::integral_constant<int, 0>{}, std::false_type{}, s);
    if (s + 1 < ze) step(std::integral_constant<int, 1>{}, std::false_type{}, s + 1);
    if constexpr (UNR == 6) {
      if (s + 2 < ze) step(std::integral_constant<int, 2>{}, std::false_type{}, s + 2);
      if (s + 3 < ze) step(std::integral_constant<int, 3>{}, std::false_type{}, s + 3);
      if (s + 4 < ze) step(std::integral_constant<int, 4>{}, std::false_type{}, s + 4);
      if (s + 5 < ze) step(std::integral_constant<int, 5>{}, std::false_type{}, s + 5);
    }
  }
}

// ---------------------------------------------------------------------------- post2

template <int TX_, int TY_>
struct PostCfg {
  static constexpr int TX = TX_, TY = TY_, H = 4;
  using L = Lay<TX + 2 * H, TY + 2 * H>;
  static constexpr int PD = 2;                         // prefetch distance; divides kU
  static constexpr int ZNY = TY / 2 + 6, ZNX = TX / 2 + 6;  // coarse cells feeding the region
  static constexpr int ZN = ZNY * ZNX;
  static constexpr int ZPT = (ZN + L::THREADS - 1) / L::THREADS;  // zb cells per thread
  static_assert(kU % PD == 0, "the staging slots must repeat with the unroll");
  static_assert(H % 4 == 0, "a thread's cells are all own or all halo");
};

// staging slot of post2 (16-byte units): r at plane j (4 per thread, 2 float64 each), x_mg at
// plane j + 1 (per thread 2 rows x 4 cells), r and z_old at the output plane j - 3 (own
// threads), the coarse pairs of plane j + 2 (2 values per zb cell)
template <typename T, typename ZT, int TX, int TY>
struct PostSlot {
  using C = PostCfg<TX, TY>;
  static constexpr int NT = C::L::THREADS;
  static constexpr size_t RG = 0;                                   // double2 [4][NT]
  static constexpr size_t XM = RG + 16 * 4 * NT;                    // T [2 rows][4][NT] as 4-vectors
  static constexpr size_t RO = XM + sizeof(T) * 8 * NT;             // double2 [4][NT]
  static constexpr size_t ZO = RO + 16 * 4 * NT;                    // ZT [2][4][NT]
  static constexpr size_t EC = ZO + sizeof(ZT) * 8 * NT;            // T [ZN][2]
  static constexpr size_t BYTES = (EC + sizeof(T) * 2 * C::ZN + 15) / 16 * 16;
};

template <typename T, typename ZT, int TX, int TY>
__host__ __device__ constexpr size_t post2_x_bytes() {
  using C = PostCfg<TX, TY>;
  return (sizeof(T) * (kU * C::L::PLANE + 2 * C::ZN) + 15) / 16 * 16;
}
template <typename T, typename ZT, int TX, int TY>
__host__ __device__ constexpr size_t post2_smem_bytes() {
  return post2_x_bytes<T, ZT, TX, TY>() + PostCfg<TX, TY>::PD * PostSlot<T, ZT, TX, TY>::BYTES;
}

// four consecutive T (16 bytes for float, 32 for double) copied as 16-byte pieces
template <typename T>
__device__ __forceinline__ void copy4(T* dst, const T* src) {
  if constexpr (sizeof(T) == 4) {
    __pipeline_memcpy_async(dst, src, 16);
  } else {
    __pipeline_memcpy_async(dst, src, 16);
    __pipeline_memcpy_async(dst + 2, src + 2, 16);
  }
}

template <typename T, typename ZT, int TX, int TY, bool SKIPS, int UNR = 6>
__global__ void __launch_bounds__(PostCfg<TX, TY>::L::THREADS, 1)
    post2(const __grid_constant__ PostArgs<T, ZT> args) {
  static_assert(UNR == 6 || UNR == 2, "unroll by 6 or 2");
  using C = PostCfg<TX, TY>;
  using L = typename C::L;
  using SL = PostSlot<T, ZT, TX, TY>;
  constexpr int H = C::H, NXT = L::NXT, THREADS = L::THREADS, S1 = L::S1, S2 = L::S2, PAR = L::PAR;
  constexpr int PLANE = L::PLANE, PD = C::PD, ZNX = C::ZNX, ZN = C::ZN, ZPT = C::ZPT;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  T* xs = reinterpret_cast<T*>(smem_raw);  // [kU][E, O][...]
  T* zb = xs + kU * PLANE;                 // [2][ZNY][ZNX]: axis-0 interpolated coarse planes
  unsigned char* stg = smem_raw + post2_x_bytes<T, ZT, TX, TY>();
  __shared__ double sh[32];
  __shared__ unsigned char fl[kMaxSteps];
  const Geom<T>& f = args.f;
  const int skip = SKIPS ? args.skip : 0;
  const int cn0 = f.n0 / 2, cn1 = f.n1 / 2, cn2 = f.n2 / 2;
  const int tid = threadIdx.x;
  const int ntx = f.n2 / TX;
  const int y0 = (blockIdx.x / ntx) * TY, x0 = (blockIdx.x % ntx) * TX;
  const int z0 = blockIdx.y * f.lz;
  const int zs = z0 - 5, ze = z0 + f.lz + 3;  // zs odd
  load_flags_tile<TX, TY>(f.uflag, f.n0, f.ntiles, f.ntx, y0, x0, zs - kFO, ze - zs + 2 * kFO + 2, fl, THREADS);
  const bool zold = !(args.first && args.st && args.st->k == 0);  // r.z_old is unused in the first iteration
  const bool act = tid < L::NT;
  const int m = act ? tid / NXT : 0, tq = act ? tid - m * NXT : 0;
  const int n12 = f.n1 * f.n2;
  Cols cc;
  cc.init(y0 - H + 2 * m, x0 - H + 4 * tq, f.n1, f.n2);
  const int tb = (m + 1) * S2 + 2 * tq;
  const bool own = act && m >= H / 2 && m < H / 2 + TY / 2 && tq >= H / 4 && tq < H / 4 + TX / 4;
  // prolongation: rows m, m + 1, m + 2 and columns 2 tq .. 2 tq + 3 of the zb planes
  const int zrow = m * ZNX + 2 * tq;
  // zb cells of this thread
  const int cy0 = y0 / 2 - 3, cx0 = x0 / 2 - 3;
  int zoff[ZPT];
#pragma unroll
  for (int i = 0; i < ZPT; ++i) {
    const int c = tid + i * THREADS;
    const int zy = c / ZNX, zx = c - zy * ZNX;
    zoff[i] = c < ZN ? wrap1(cy0 + zy, cn1) * cn2 + wrap1(cx0 + zx, cn2) : -1;
  }
  auto zplanes = [&](int jz, int off, int& i1, int& i2) {
    const int I = jz >> 1, I2 = (jz & 1) ? I + 1 : I - 1;
    i1 = wrap1(I, cn0) * cn1 * cn2 + off;
    i2 = wrap1(I2, cn0) * cn1 * cn2 + off;
  };
  auto slot_of = [&](int k) { return stg + k * SL::BYTES; };
  auto stage = [&](int j, int k) {
    unsigned char* p = slot_of(k);
    if (act && j < ze) {
      if (!(skip & 16)) {
        const int pr = wrap1(j, f.n0) * n12, pm = wrap1(j + 1, f.n0) * n12;
        double2* rg = reinterpret_cast<double2*>(p + SL::RG) + tid;
        T* xm = reinterpret_cast<T*>(p + SL::XM) + 4 * tid;
#pragma unroll
        for (int a = 0; a < 2; ++a) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh)
            __pipeline_memcpy_async(rg + (a * 2 + hh) * THREADS, args.r + pr + cc.row[a] + cc.xw[2 * hh], 16);
          copy4(xm + a * 4 * THREADS, args.xmg + pm + cc.row[a] + cc.xw[0]);
        }
      }
      const int jo = j - 3;
      if (own && jo >= z0 && jo < z0 + f.lz && !(skip & 2)) {
        const int pl = wrap1(jo, f.n0) * n12;
        double2* ro = reinterpret_cast<double2*>(p + SL::RO) + tid;
        ZT* zo = reinterpret_cast<ZT*>(p + SL::ZO) + 4 * tid;
#pragma unroll
        for (int a = 0; a < 2; ++a) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh)
            __pipeline_memcpy_async(ro + (a * 2 + hh) * THREADS, args.r + pl + cc.row[a] + cc.xw[2 * hh], 16);
          if (zold) copy4(zo + a * 4 * THREADS, args.z + pl + cc.row[a] + cc.xw[0]);
        }
      }
    }
    if (j < ze && !(skip & 1)) {
      T* ec = reinterpret_cast<T*>(p + SL::EC);
#pragma unroll
      for (int i = 0; i < ZPT; ++i)
        if (zoff[i] >= 0) {
          int i1, i2;
          zplanes(j + 2, zoff[i], i1, i2);
          const int c = tid + i * THREADS;
          __pipeline_memcpy_async(ec + 2 * c, args.ec + i1, sizeof(T));
          __pipeline_memcpy_async(ec + 2 * c + 1, args.ec + i2, sizeof(T));
        }
    }
    __pipeline_commit();
  };

  T X[kU][2][4];
  T Gq[kU][2][4];
#pragma unroll
  for (int u = 0; u < kU; ++u)
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int b = 0; b < 4; ++b) X[u][a][b] = Gq[u][a][b] = T(0);
  double acc_rz = 0.0, acc_rzo = 0.0;
  // the coarse plane for the first step, read directly
#pragma unroll
  for (int i = 0; i < ZPT; ++i)
    if (zoff[i] >= 0) {
      int i1, i2;
      zplanes(zs + 1, zoff[i], i1, i2);
      zb[((zs - 1) & 1) * ZN + tid + i * THREADS] = fma(T(0.75), __ldg(args.ec + i1), T(0.25) * __ldg(args.ec + i2));
    }
#pragma unroll
  for (int k = 0; k < PD; ++k) stage(zs + k, k);
  __syncthreads();

  // half-sweep K (0 black at s, 1 red at s - 1, 2 black at s - 2, 3 red at s - 3)
  auto hsweep = [&](auto Uc, auto Kc, auto Wc, int s) {
    constexpr int U = decltype(Uc)::value, K = decltype(Kc)::value;
    constexpr bool UNIT = decltype(Wc)::value;  // every plane of the group has unit weights
    constexpr int PJ = (1 + U + K) & 1;  // parity of plane s - K
    constexpr int COL = (K & 1) ? 0 : 1;
    // queue slots of planes s - K, s - K - 1, s - K + 1 (UNR 2: entry d holds plane s + 1 - d)
    constexpr int QJ = UNR == 6 ? (U - K + 2 * kU) % kU : K + 1;
    constexpr int QM = UNR == 6 ? (U - K - 1 + 2 * kU) % kU : K + 2;
    constexpr int QP = UNR == 6 ? (U - K + 1 + 2 * kU) % kU : K;
    constexpr int BP0 = (COL + PJ) & 1, BP1 = BP0 ^ 1;
    const int j = s - K;
    const bool uni = UNIT || fl[j - zs + kFO];
    T* P = xs + (UNR == 6 ? QJ : (s - zs - K + 2 * kU) % kU) * PLANE;
    const auto up = ld2(P + BP0 * PAR + tb - S2 + S1);
    const auto dn = ld2(P + BP1 * PAR + tb + S2);
    const T lft = P[1 * PAR + tb + (BP0 == 0 ? 0 : S1) - 1];
    const T rgt = P[0 * PAR + tb + (BP0 == 1 ? 0 : S1) + 2];
    const int jw = wrap1(j, f.n0), jw1 = wrap1(j + 1, f.n0);
    T v[2][2];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int b = (a ? BP1 : BP0) + 2 * hh;
        const T zm = X[QM][a][b], zp = X[QP][a][b];
        const T ym = a == 0 ? (hh ? up.y : up.x) : X[QJ][0][b];
        const T yp = a == 0 ? X[QJ][1][b] : (hh ? dn.y : dn.x);
        const T xm = b == 0 ? lft : X[QJ][a][b == 0 ? 0 : b - 1];
        const T xp = b == 3 ? rgt : X[QJ][a][b == 3 ? 3 : b + 1];
        const T g = Gq[QJ][a][b];
        if (uni) {
          v[a][hh] = hs_unit(f, g, zm, zp, ym, yp, xm, xp);
        } else {
          const Cell<T> c = cell_at(f, cc, jw * n12, jw1 * n12, a, b);
          v[a][hh] = hs_w(f, c, g, zm, zp, ym, yp, xm, xp);
        }
      }
#pragma unroll
    for (int a = 0; a < 2; ++a) {
      const int bp = a ? BP1 : BP0;
      X[QJ][a][bp] = v[a][0];
      X[QJ][a][bp + 2] = v[a][1];
      if constexpr (K < 3) st2(P + bp * PAR + tb + a * S1, v[a][0], v[a][1]);  // the last one is not read in-plane
    }
  };

  auto step = [&](auto Uc, auto Wc, int s) {
    constexpr int U = decltype(Uc)::value;
    constexpr bool UNIT = decltype(Wc)::value;
    constexpr int PS = (1 + U) & 1;  // parity of plane s
    constexpr int QG = UNR == 6 ? U : 1;  // queue slot of plane s
    const int sslot = UNR == 6 ? U % PD : (s - zs) % PD;
    __pipeline_wait_prior(PD - 1);
    T mg[2][4];
    double rc[2][4];
    ZT zc[2][4];
    {
      unsigned char* p = slot_of(sslot);
      const double2* rg = reinterpret_cast<const double2*>(p + SL::RG) + tid;
      const T* xm = reinterpret_cast<const T*>(p + SL::XM) + 4 * tid;
      const double2* ro = reinterpret_cast<const double2*>(p + SL::RO) + tid;
      const ZT* zo = reinterpret_cast<const ZT*>(p + SL::ZO) + 4 * tid;
#pragma unroll
      for (int a = 0; a < 2; ++a) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const double2 g = rg[(a * 2 + hh) * THREADS];
          Gq[QG][a][2 * hh] = static_cast<T>(g.x);
          Gq[QG][a][2 * hh + 1] = static_cast<T>(g.y);
          const double2 r = ro[(a * 2 + hh) * THREADS];
          rc[a][2 * hh] = r.x;
          rc[a][2 * hh + 1] = r.y;
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          mg[a][b] = xm[a * 4 * THREADS + b];
          zc[a][b] = zold ? zo[a * 4 * THREADS + b] : ZT(0);
        }
      }
      // the axis-0 interpolation of plane s + 2, for step s + 1
      const T* ec = reinterpret_cast<const T*>(p + SL::EC);
#pragma unroll
      for (int i = 0; i < ZPT; ++i)
        if (zoff[i] >= 0) {
          const int c = tid + i * THREADS;
          zb[PS * ZN + c] = fma(T(0.75), ec[2 * c], T(0.25) * ec[2 * c + 1]);
        }
    }
    stage(s + PD, sslot);
    // x = x_mg + live P e at plane s + 1
    if (act && !(skip & 4)) {
      constexpr int Q1 = UNR == 6 ? (U + 1) % kU : 0;
      const int j = s + 1;
      const bool uni = UNIT || fl[j - zs + kFO];
      const T* Z = zb + (PS ^ 1) * ZN + zrow;
      const auto z00 = ld2(Z), z01 = ld2(Z + 2);                      // row m: columns 2tq .. 2tq + 3
      const auto z10 = ld2(Z + ZNX), z11 = ld2(Z + ZNX + 2);          // row m + 1
      const auto z20 = ld2(Z + 2 * ZNX), z21 = ld2(Z + 2 * ZNX + 2);  // row m + 2
      const T zr[3][4] = {{z00.x, z00.y, z01.x, z01.y}, {z10.x, z10.y, z11.x, z11.y}, {z20.x, z20.y, z21.x, z21.y}};
      const int jw = wrap1(j, f.n0);
      T* P = xs + (UNR == 6 ? Q1 : (s - zs + 1) % kU) * PLANE;
#pragma unroll
      for (int a = 0; a < 2; ++a) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          // iy = row m + 1, iy2 = m (a = 0) or m + 2 (a = 1); jx, jx2 as in post, relative to 2 tq
          const int jx = 1 + (b >> 1), jx2 = (b & 1) ? jx + 1 : jx - 1;
          const int iy2 = a ? 2 : 0;
          const T y_a = fma(T(0.75), zr[1][jx], T(0.25) * zr[iy2][jx]);
          const T y_b = fma(T(0.75), zr[1][jx2], T(0.25) * zr[iy2][jx2]);
          const T pe = fma(T(0.75), y_a, T(0.25) * y_b);
          T vv = mg[a][b] + pe;
          if (!uni && __ldg(f.dead + jw * n12 + cc.row[a] + cc.xw[b])) vv = mg[a][b];
          X[Q1][a][b] = vv;
        }
        st2(P + tb + a * S1, X[Q1][a][0], X[Q1][a][2]);
        st2(P + PAR + tb + a * S1, X[Q1][a][1], X[Q1][a][3]);
      }
    }
    if (act && !(skip & 8)) {
      hsweep(Uc, std::integral_constant<int, 0>{}, Wc, s);
      hsweep(Uc, std::integral_constant<int, 1>{}, Wc, s);
      hsweep(Uc, std::integral_constant<int, 2>{}, Wc, s);
      hsweep(Uc, std::integral_constant<int, 3>{}, Wc, s);
    }
    // output at plane s - 3: z = x, the partial sums r.z and r.z_old
    {
      constexpr int QO = UNR == 6 ? (U - 3 + 2 * kU) % kU : 4;
      const int j = s - 3;
      if (own && j >= z0 && j < z0 + f.lz && !(skip & 2)) {
        const int pl = wrap1(j, f.n0) * n12;
#pragma unroll
        for (int a = 0; a < 2; ++a) {
          ZT zn[4];
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            zn[b] = static_cast<ZT>(X[QO][a][b]);
            acc_rz += rc[a][b] * static_cast<double>(zn[b]);
            acc_rzo += rc[a][b] * static_cast<double>(zc[a][b]);
          }
          if constexpr (sizeof(ZT) == 4) {
            float4 o;
            o.x = zn[0];
            o.y = zn[1];
            o.z = zn[2];
            o.w = zn[3];
            *reinterpret_cast<float4*>(args.z + pl + cc.row[a] + cc.xw[0]) = o;
          } else {
            st2(args.z + pl + cc.row[a] + cc.xw[0], zn[0], zn[1]);
            st2(args.z + pl + cc.row[a] + cc.xw[2], zn[2], zn[3]);
          }
        }
      }
    }
    __syncthreads();
    if constexpr (UNR == 2) shift_queue(X, Gq);
  };

#pragma unroll 1
  for (int s = zs; s < ze; s += UNR) {
    // (a group-level unit/weighted split was tried: two instantiations of the group put the
    // register queues on the stack)
    step(std::integral_constant<int, 0>{}, std::false_type{}, s);
    if (s + 1 < ze) step(std::integral_constant<int, 1>{}, std::false_type{}, s + 1);
    if constexpr (UNR == 6) {
      if (s + 2 < ze) step(std::integral_constant<int, 2>{}, std::false_type{}, s + 2);
      if (s + 3 < ze) step(std::integral_constant<int, 3>{}, std::false_type{}, s + 3);
      if (s + 4 < ze) step(std::integral_constant<int, 4>{}, std::false_type{}, s + 4);
      if (s + 5 < ze) step(std::integral_constant<int, 5>{}, std::false_type{}, s + 5);
    }
  }
  const int bidx = blockIdx.y * gridDim.x + blockIdx.x;
  const double t0 = block_sum(acc_rz, sh);
  if (tid == 0) args.part[bidx] = t0;
  const double t1 = block_sum(acc_rzo, sh);
  if (tid == 0) args.part[args.nb + bidx] = t1;
}

}  // namespace strip

}  // namespace fluidcraft::poisson3d::fine
