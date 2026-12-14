// Multigrid tile kernels of the fused V-cycle (fused.cuh describes the scheme).
//
// Code size first: a kernel whose SASS does not fit the instruction caches stalls every
// warp on instruction fetch (the unrolled first version was 190 to 370 KB per kernel and
// took 20 us even on a 48-cell level). So: one 25-term loop that reads its coefficients
// through a pointer and a stride (the uniform stencil in shared memory, a shared slot,
// or the global array), plain strided loops, Jacobi-within-colour half-sweeps as
// ping-pong passes over the region (no per-thread arrays), the residual in place.
// On a Galerkin level the cells that do not hold the level's uniform stencil get a slot
// in shared memory for their 25 coefficients (global reads when they do not fit).

#pragma once

#include "fused.cuh"

namespace fluidcraft::step2d::fused {

constexpr int NTF = 256;      // threads per finest-level block
constexpr int NTC = 512;      // threads per Galerkin-level block

template <typename T>
struct TileArgs2 {
  Region rg;
  int sweeps;
  const T* w0;
  const T* w1;
  T inv_hh, c;
  const T* coef;
  const T* idiag;
  const unsigned char* uni;
  const T* ust;       // the uniform stencil (25, device memory)
  int nslot;          // on-chip coefficient slots of this launch (Galerkin levels)
  const T* g;
  const T* xin;
  const T* e;
  T* xout;
  T* gout;
  T* gtop;
  const double* rr;
  const double* ap;
  const double* p;
  double* r_out;
  double* xcg;
  double* z;
  double* part;
  const double* part_pap;
  int n_pap;
  CgState* st;
  int cg_update;
  int flexible;
  int cwin[2];        // post: extent of the staged coarse window (coarse cells per direction)
  const unsigned char* tile_uni;   // finest level: 1 where every weight of the tile's footprint is 1
  baseline::Coarse<T> q1; // level 1 coarse descriptors when fusing first_halfsweep_coarse into restrict_tile
  T* y1;              // level 1 Y buffer when fusing first_halfsweep_coarse into restrict_tile
};

// 1 for a finest-level tile whose weight footprint ((r0 + 1) x (r1 + 1) cells of the region)
// holds only cells with all four face weights exactly 1 (cell class bit 1).
__global__ void tile_uniform(Region rg, const unsigned char* __restrict__ cls, unsigned char* __restrict__ out) {
  const Axis X0 = rg.ax[0], X1 = rg.ax[1];
  const Lv l = rg.fine;
  const int t0 = blockIdx.x * X0.t, t1 = blockIdx.y * X1.t;
  const int WY = X1.r + 1, WC = (X0.r + 1) * WY;
  int ok = 1;
  for (int q = threadIdx.x; q < WC; q += blockDim.x) {
    const int a = q / WY, b = q - (q / WY) * WY;
    const int i0 = wrapi(region_global(X0, t0, a < X0.r ? a : X0.r - 1) + (a < X0.r ? 0 : 1), l.n0);
    const int i1 = wrapi(region_global(X1, t1, b < X1.r ? b : X1.r - 1) + (b < X1.r ? 0 : 1), l.n1);
    ok &= (cls[at(l, i0, i1)] & 2) != 0;
  }
  ok = __syncthreads_and(ok);
  if (threadIdx.x == 0) out[blockIdx.y * gridDim.x + blockIdx.x] = static_cast<unsigned char>(ok);
}

// A strided loop over n cells whose loads are batched: for B cells of this thread at a time,
// `load(q, u)` (read-only global loads into registers indexed by u), then `store(q, u)`. Only
// the batch is unrolled, so the code stays small and B loads per thread are in flight.
template <int B, int NT, class Load, class Store>
__device__ __forceinline__ void batched(int n, Load&& load, Store&& store) {
#pragma unroll 1
  for (int j0 = threadIdx.x; j0 < n; j0 += B * NT) {
#pragma unroll
    for (int u = 0; u < B; ++u) {
      const int q = j0 + u * NT;
      if (q < n) load(q, u);
    }
#pragma unroll
    for (int u = 0; u < B; ++u) {
      const int q = j0 + u * NT;
      if (q < n) store(q, u);
    }
  }
}

// The staged coarse window of a post region: coarse indices [cb_d, cb_d + cwin_d), periodic
// wrap or clamped at the ends of a bounded direction (prolong_axis clamps the same way).
__device__ __forceinline__ int coarse_base(const Region& rg, const Axis& X, int d, int tile_start) {
  if (!rg.coarsen[d]) return X.full ? 0 : tile_start - X.h;
  if (X.full) return 0;
  const int base = tile_start - X.h;
  return (base >= 0 ? base / 2 : -((-base + 1) / 2)) - 1;
}

template <typename T>
__device__ __forceinline__ T prolong_window(const T* es, int cw1, const Region& rg, int i0, int i1, int cb0, int cb1) {
  const Lv cl = rg.coarse;
  auto ce = [&](int I, int J) -> T { return es[wrapi(I - cb0, cl.n0) * cw1 + wrapi(J - cb1, cl.n1)]; };
  auto col = [&](int J) -> T {
    if (!rg.coarsen[0]) return ce(i0, J);
    return baseline::prolong_axis<T>(i0, cl.n0, rg.periodic[0], [&](int I) { return ce(I, J); });
  };
  return rg.coarsen[1] ? baseline::prolong_axis<T>(i1, cl.n1, rg.periodic[1], col) : col(i1);
}

template <typename T, int NT>
__device__ __noinline__ void load_window(T* es, const T* ec, const Lv& cl, const Region& rg, const Axis& X0,
                                         const Axis& X1, int cb0, int cb1, int cw0, int cw1) {
  T v[4];
  batched<4, NT>(
      cw0 * cw1,
      [&](int q, int u) {
        const int a = q / cw1, b = q - (q / cw1) * cw1;
        int I = cb0 + a, J = cb1 + b;
        I = rg.periodic[0] || X0.full ? wrapi(I, cl.n0) : (I < 0 ? 0 : (I >= cl.n0 ? cl.n0 - 1 : I));
        J = rg.periodic[1] || X1.full ? wrapi(J, cl.n1) : (J < 0 ? 0 : (J >= cl.n1 ? cl.n1 - 1 : J));
        v[u] = __ldg(ec + at(cl, I, J));
      },
      [&](int q, int u) { es[q] = v[u]; });
}

// Restriction of the residual held in `gs` (region layout) to the coarse tile of this block
// (multigrid.restrict: the transposed interpolation, axis 1 first, then axis 0, over 2^k).
template <typename T>
__device__ __noinline__ void restrict_tile(const Region& rg, const Axis& X0, const Axis& X1, int R1, const T* gs,
                                           int t0, int t1, T* gc, baseline::Coarse<T> q1 = {}, T* y1 = nullptr) {
  const Lv cl = rg.coarse;
  const int ct0 = rg.coarsen[0] ? X0.t / 2 : X0.t, ct1 = rg.coarsen[1] ? X1.t / 2 : X1.t;
  const int cs0 = rg.coarsen[0] ? t0 / 2 : t0, cs1 = rg.coarsen[1] ? t1 / 2 : t1;
  const int base0 = X0.full ? 0 : t0 - X0.h, base1 = X1.full ? 0 : t1 - X1.h;
  for (int q = threadIdx.x; q < ct0 * ct1; q += blockDim.x) {
    const int I = cs0 + q / ct1, J = cs1 + (q - (q / ct1) * ct1);
    auto row = [&](int j0) -> T {
      const int a = wrapi(j0 - base0, X0.n);
      if (!rg.coarsen[1]) return gs[a * R1 + wrapi(J - base1, X1.n)];
      return baseline::restrict_axis<T>(J, cl.n1, rg.periodic[1],
                                    [&](int j1) { return gs[a * R1 + wrapi(j1 - base1, X1.n)]; });
    };
    T v = rg.coarsen[0] ? baseline::restrict_axis<T>(I, cl.n0, rg.periodic[0], row) : row(I);
    v = v / T(1 << (rg.coarsen[0] + rg.coarsen[1]));
    const int64_t idx = at(cl, I, J);
    gc[idx] = v;
    if (y1) {
      T vy = T(0);
      if (((I + J) & 1) == 0) {
        const bool u = q1.uni != nullptr && __ldg(q1.uni + idx) != 0;
        if (u || __ldg(q1.live + idx) != T(0)) {
          const T d = u ? __ldg(q1.ust + 12) : __ldg(q1.diag + idx);
          vy = vy + (v - T(0)) / d;
        }
      }
      y1[idx] = vy;
    }
  }
}

// Finest level: K x at region cell (a, b) from the shared x and face weights.
template <typename T>
__device__ __forceinline__ T fine_k(const T* xs, const T* ws0, const T* ws1, const Axis& X0, const Axis& X1, int R1,
                                    int WY, int a, int b, T inv_hh, T c, bool& dead) {
  const T x = xs[a * R1 + b];
  const T w0 = ws0[a * WY + b], w0p = ws0[(a + 1) * WY + b];
  const T w1 = ws1[a * WY + b], w1p = ws1[a * WY + b + 1];
  dead = w0 == T(0) && w0p == T(0) && w1 == T(0) && w1p == T(0);
  return kop_face_fast<T>(x, xs[region_step(X0, a, -1) * R1 + b], xs[region_step(X0, a, 1) * R1 + b],
                          xs[a * R1 + region_step(X1, b, -1)], xs[a * R1 + region_step(X1, b, 1)], w0, w0p, w1, w1p,
                          dead, inv_hh, c);
}

// The active cells of a half-sweep: row a, the first column of the colour and the count.
__device__ __forceinline__ void colour_cell(int q, int a_lo, int b_lo, int cpr, int colour, int par0, int& a,
                                            int& b) {
  a = a_lo + q / cpr;
  b = b_lo + (((colour - par0 - a - b_lo) % 2 + 2) & 1) + 2 * (q - (q / cpr) * cpr);
}

// ------------------------------------------------------------------ finest level

template <typename T, bool POST>
__global__ void __launch_bounds__(NTF, 2) mg_fine(TileArgs2<T> A) {
  FLUIDCRAFT_PDL();
  extern __shared__ unsigned char smem_raw[];
  __shared__ double shred[33];
  const Region rg = A.rg;
  const Axis X0 = rg.ax[0], X1 = rg.ax[1];
  const int R0 = X0.r, R1 = X1.r, RC = R0 * R1;
  const int WY = R1 + 1, WC = (R0 + 1) * WY;
  T* xs = reinterpret_cast<T*>(smem_raw);
  T* gs = xs + RC;
  T* ids = gs + RC;
  T* ws0 = ids + RC;
  T* ws1 = ws0 + WC;
  T* es = ws1 + WC;   // post: the coarse window
  const int env = blockIdx.z;
  const Lv l = rg.fine;
  const int64_t off = static_cast<int64_t>(env) * cells_of(l);
  const int t0 = blockIdx.x * X0.t, t1 = blockIdx.y * X1.t;
  const int tid = threadIdx.x;

  double alpha = 0.0;
  if (A.cg_update > 0) {
    const double pap = reduce_partials(A.part_pap + static_cast<int64_t>(env) * A.n_pap, A.n_pap, shred);
    const CgState s = A.st[env];
    alpha = s.active ? s.rz / pap : 0.0;
    if (!POST && blockIdx.x == 0 && blockIdx.y == 0 && tid == 0) {
      A.st[env].pap = pap;
      A.st[env].alpha = alpha;
    }
  }
  const bool uni = A.tile_uni && A.tile_uni[blockIdx.y * gridDim.x + blockIdx.x];
  const T id_uni = T(1) / (((T(1) + T(1)) + (T(1) + T(1))) * A.inv_hh);
  if (!uni) {
    T v0[4], v1[4];
    batched<4, NTF>(
        WC,
        [&](int q, int u) {
          const int a = q / WY, b = q - (q / WY) * WY;
          const int i0 = wrapi(region_global(X0, t0, a < R0 ? a : R0 - 1) + (a < R0 ? 0 : 1), l.n0);
          const int i1 = wrapi(region_global(X1, t1, b < R1 ? b : R1 - 1) + (b < R1 ? 0 : 1), l.n1);
          const int64_t idx = at(l, i0, i1);
          v0[u] = __ldg(A.w0 + idx);
          v1[u] = __ldg(A.w1 + idx);
        },
        [&](int q, int u) {
          ws0[q] = v0[u];
          ws1[q] = v1[u];
        });
  }
  int cb0 = 0, cb1 = 0;
  if (POST) {
    cb0 = coarse_base(rg, X0, 0, t0);
    cb1 = coarse_base(rg, X1, 1, t1);
    load_window<T, NTF>(es, A.e + static_cast<int64_t>(env) * cells_of(rg.coarse), rg.coarse, rg, X0, X1, cb0, cb1,
                        A.cwin[0], A.cwin[1]);
  }
  __syncthreads();
  {
    double ra[4], rb[4];
    batched<4, NTF>(
        RC,
        [&](int q, int u) {
          const int a = q / R1, b = q - (q / R1) * R1;
          const int64_t idx = off + at(l, region_global(X0, t0, a), region_global(X1, t1, b));
          if (!POST) {
            ra[u] = __ldg(A.rr + idx);
            rb[u] = (A.cg_update > 0) ? __ldg(A.ap + idx) : 0.0;
          } else {
            ra[u] = static_cast<double>(__ldg(A.g + idx));
            rb[u] = static_cast<double>(__ldg(A.xin + idx));
          }
        },
        [&](int q, int u) {
          const int a = q / R1, b = q - (q / R1) * R1;
          T gv, xv = T(0);
          if (!POST) {
            gv = static_cast<T>((A.cg_update > 0) ? ra[u] - alpha * rb[u] : ra[u]);
          } else {
            gv = static_cast<T>(ra[u]);
            xv = static_cast<T>(rb[u]);
          }
          if (uni) {
            if (POST)
              xv = xv + prolong_window<T>(es, A.cwin[1], rg, region_global(X0, t0, a), region_global(X1, t1, b), cb0, cb1);
          } else {
            const T w0 = ws0[a * WY + b], w0p = ws0[(a + 1) * WY + b];
            const T w1 = ws1[a * WY + b], w1p = ws1[a * WY + b + 1];
            const bool dead = w0 == T(0) && w0p == T(0) && w1 == T(0) && w1p == T(0);
            ids[q] = T(1) / (dead ? A.c : ((w0 + w0p) + (w1 + w1p)) * A.inv_hh);
            if (POST && !dead)
              xv = xv + prolong_window<T>(es, A.cwin[1], rg, region_global(X0, t0, a), region_global(X1, t1, b), cb0, cb1);
          }
          gs[q] = gv;
          xs[q] = xv;
        });
  }
  __syncthreads();

  // the half-sweeps: a 5-point red cell reads only black ones, so in place
  const int par0 = (X0.full ? 0 : t0 - X0.h) + (X1.full ? 0 : t1 - X1.h);
#pragma unroll 1
  for (int hs = 0; hs < 2 * A.sweeps; ++hs) {
    const int colour = POST ? 1 - (hs & 1) : (hs & 1);
    const bool first = !POST && hs == 0;
    const int a_lo = first || X0.full ? 0 : 1, a_hi = first || X0.full ? R0 : R0 - 1;
    const int b_lo = first || X1.full ? 0 : 1, b_hi = first || X1.full ? R1 : R1 - 1;
    const int cpr = (b_hi - b_lo + 1) / 2, n = (a_hi - a_lo) * cpr;
    if (uni) {
#pragma unroll 1
      for (int q = tid; q < n; q += NTF) {
        int a, b;
        colour_cell(q, a_lo, b_lo, cpr, colour, par0, a, b);
        if (b >= b_hi) continue;
        const int k = a * R1 + b;
        if (first) {
          xs[k] = gs[k] * id_uni;
        } else {
          const T x = xs[k];
          const T kx = kop_face_fast<T>(x, xs[region_step(X0, a, -1) * R1 + b], xs[region_step(X0, a, 1) * R1 + b],
                                        xs[a * R1 + region_step(X1, b, -1)], xs[a * R1 + region_step(X1, b, 1)], T(1),
                                        T(1), T(1), T(1), false, A.inv_hh, A.c);
          xs[k] = x + (gs[k] - kx) * id_uni;
        }
      }
    } else {
#pragma unroll 1
      for (int q = tid; q < n; q += NTF) {
        int a, b;
        colour_cell(q, a_lo, b_lo, cpr, colour, par0, a, b);
        if (b >= b_hi) continue;
        const int k = a * R1 + b;
        if (first) {
          xs[k] = gs[k] * ids[k];
        } else {
          bool dead;
          const T kx = fine_k<T>(xs, ws0, ws1, X0, X1, R1, WY, a, b, A.inv_hh, A.c, dead);
          xs[k] = xs[k] + (gs[k] - kx) * ids[k];
        }
      }
    }
    __syncthreads();
  }

  const int nt_ = X0.t * X1.t;
  if (POST) {
    if (A.cg_update < 0) {
      const double sx = A.cg_update == -2 ? 0.5 : 1.0;
      double x4[4];
      batched<4, NTF>(
          nt_,
          [&](int q, int u) {
            const int a = X0.h + q / X1.t, b = X1.h + (q - (q / X1.t) * X1.t);
            const int64_t idx = off + at(l, region_global(X0, t0, a), region_global(X1, t1, b));
            x4[u] = __ldg(A.p + idx);
          },
          [&](int q, int u) {
            const int a = X0.h + q / X1.t, b = X1.h + (q - (q / X1.t) * X1.t);
            const int64_t idx = off + at(l, region_global(X0, t0, a), region_global(X1, t1, b));
            const double v = (sx * x4[u]) + static_cast<double>(xs[a * R1 + b]);
            A.xcg[idx] = v;
            if (A.cg_update == -2) A.z[idx] = 2.0 * v;
          });
      return;
    }
    double s0 = 0.0, s1 = 0.0, s2 = 0.0;
    {
      double r4[4], a4[4], z4[4];
      batched<4, NTF>(
          nt_,
          [&](int q, int u) {
            const int a = X0.h + q / X1.t, b = X1.h + (q - (q / X1.t) * X1.t);
            const int64_t idx = off + at(l, region_global(X0, t0, a), region_global(X1, t1, b));
            r4[u] = __ldg(A.rr + idx);
            a4[u] = (A.cg_update > 0) ? __ldg(A.ap + idx) : 0.0;
            z4[u] = (A.cg_update > 0 && A.flexible) ? __ldg(A.z + idx) : 0.0;
          },
          [&](int q, int u) {
            const int a = X0.h + q / X1.t, b = X1.h + (q - (q / X1.t) * X1.t);
            const int64_t idx = off + at(l, region_global(X0, t0, a), region_global(X1, t1, b));
            double rv = r4[u];
            if (A.cg_update > 0) {
              rv = rv - alpha * a4[u];
              A.r_out[idx] = rv;
            }
            const double zv = static_cast<double>(xs[a * R1 + b]);
            A.z[idx] = zv;
            s0 = fma(rv, zv, s0);
            s1 = fma(rv, rv, s1);
            s2 = fma(rv, z4[u], s2);
          });
    }
    const int nb = gridDim.x * gridDim.y, blk = blockIdx.y * gridDim.x + blockIdx.x;
    const double t0s = block_sum(s0, shred, tid, NTF);
    const double t1s = block_sum(s1, shred, tid, NTF);
    const double t2s = block_sum(s2, shred, tid, NTF);
    if (tid == 0) {
      double* pp = A.part + static_cast<int64_t>(env) * NPART * nb + blk;
      pp[0] = t0s;
      pp[nb] = t1s;
      pp[2 * nb] = t2s;
    }
    return;
  }

  {
    double x4[4], p4[4];
    batched<4, NTF>(
        nt_,
        [&](int q, int u) {
          if (A.cg_update <= 0) return;
          const int a = X0.h + q / X1.t, b = X1.h + (q - (q / X1.t) * X1.t);
          const int64_t idx = off + at(l, region_global(X0, t0, a), region_global(X1, t1, b));
          x4[u] = __ldg(A.xcg + idx);
          p4[u] = __ldg(A.p + idx);
        },
        [&](int q, int u) {
          const int a = X0.h + q / X1.t, b = X1.h + (q - (q / X1.t) * X1.t);
          const int64_t idx = off + at(l, region_global(X0, t0, a), region_global(X1, t1, b));
          A.xout[idx] = xs[a * R1 + b];
          A.gtop[idx] = gs[a * R1 + b];
          if (A.cg_update > 0) A.xcg[idx] = x4[u] + alpha * p4[u];
        });
  }
  // Every thread must have stored g of its tile cells to gtop before any thread overwrites g with
  // the residual below: the two loops give cells to threads differently. Without this barrier the
  // V-cycle was not repeatable.
  __syncthreads();
  // residual on the tile and one ring, in place over g (each cell reads only its own g)
  const int rlo0 = X0.full ? 0 : X0.h - 1, rhi0 = X0.full ? R0 : X0.h + X0.t + 1;
  const int rlo1 = X1.full ? 0 : X1.h - 1, rhi1 = X1.full ? R1 : X1.h + X1.t + 1;
  const int rw = rhi1 - rlo1, nres = (rhi0 - rlo0) * rw;
  if (uni) {
#pragma unroll 1
    for (int q = tid; q < nres; q += NTF) {
      const int a = rlo0 + q / rw, b = rlo1 + (q - (q / rw) * rw);
      const int k = a * R1 + b;
      const T x = xs[k];
      const T kx = kop_face_fast<T>(x, xs[region_step(X0, a, -1) * R1 + b], xs[region_step(X0, a, 1) * R1 + b],
                                    xs[a * R1 + region_step(X1, b, -1)], xs[a * R1 + region_step(X1, b, 1)], T(1), T(1),
                                    T(1), T(1), false, A.inv_hh, A.c);
      gs[k] = gs[k] - kx;
    }
  } else {
#pragma unroll 1
    for (int q = tid; q < nres; q += NTF) {
      const int a = rlo0 + q / rw, b = rlo1 + (q - (q / rw) * rw);
      bool dead;
      const T kx = fine_k<T>(xs, ws0, ws1, X0, X1, R1, WY, a, b, A.inv_hh, A.c, dead);
      const int k = a * R1 + b;
      gs[k] = (dead ? T(0) : T(1)) * (gs[k] - kx);
    }
  }
  __syncthreads();
  const int64_t off_c = static_cast<int64_t>(env) * cells_of(rg.coarse);
  restrict_tile<T>(rg, X0, X1, R1, gs, t0, t1, A.gout + off_c, A.q1, A.y1 ? A.y1 + off_c : nullptr);
}

// ------------------------------------------------------------------ Galerkin levels

// (K x)[region cell (a, b)]: coefficient kk is cf[kk * cs] (the uniform stencil with stride 1,
// a shared slot with stride nslot, or the global array with stride ncell).
template <typename T>
__device__ __forceinline__ T coarse_k(const T* xs, int R1, const Axis& X0, const Axis& X1, int a, int b,
                                      const T* cf, int64_t cs) {
  T kx = T(0);
#pragma unroll
  for (int o0 = -2; o0 <= 2; ++o0) {
    const int aa = region_step(X0, a, o0) * R1;
#pragma unroll
    for (int o1 = -2; o1 <= 2; ++o1) {
      const int kk = (o0 + 2) * 5 + (o1 + 2);
      const T term = cf[kk * cs] * xs[aa + region_step(X1, b, o1)];
      kx = kk == 0 ? term : kx + term;
    }
  }
  return kx;
}

// Shared memory of a Galerkin tile: two x buffers, g, 1/diag, the uniform stencil, the slots'
// coefficients (25 x nslot) and the coarse window (T); the slot of each cell and the region
// cell of each slot (int).
template <typename T>
__host__ __device__ inline size_t coarse_smem(int rc, int nslot, int cwin) {
  return (4 * static_cast<size_t>(rc) + 25 + 25 * static_cast<size_t>(nslot) + cwin) * sizeof(T) +
         (static_cast<size_t>(rc) + nslot) * sizeof(int);
}

template <typename T, bool POST>
__global__ void __launch_bounds__(NTC, 1) mg_coarse(TileArgs2<T> A) {
  FLUIDCRAFT_PDL();
  extern __shared__ unsigned char smem_raw[];
  __shared__ int scan[NTC / 32 + 1];
  const Region rg = A.rg;
  const Axis X0 = rg.ax[0], X1 = rg.ax[1];
  const int R0 = X0.r, R1 = X1.r, RC = R0 * R1;
  const int nslot = A.nslot;
  const int cwn = POST ? A.cwin[0] * A.cwin[1] : 0;
  T* xa = reinterpret_cast<T*>(smem_raw);
  T* xb = xa + RC;
  T* gs = xb + RC;
  T* ids = gs + RC;
  T* us = ids + RC;          // the uniform stencil
  T* coefc = us + 25;
  T* es = coefc + 25 * nslot;
  int* slot = reinterpret_cast<int*>(es + cwn);
  int* cmap = slot + RC;
  const int env = blockIdx.z;
  const Lv l = rg.fine;
  const int64_t ncell = cells_of(l);
  const int64_t off = static_cast<int64_t>(env) * ncell;
  const int t0 = blockIdx.x * X0.t, t1 = blockIdx.y * X1.t;
  const int tid = threadIdx.x;

  if (tid < 25) us[tid] = __ldg(A.ust + tid);
  int cb0 = 0, cb1 = 0;
  if (POST) {
    cb0 = coarse_base(rg, X0, 0, t0);
    cb1 = coarse_base(rg, X1, 1, t1);
    load_window<T, NTC>(es, A.e + static_cast<int64_t>(env) * cells_of(rg.coarse), rg.coarse, rg, X0, X1, cb0, cb1,
                        A.cwin[0], A.cwin[1]);
    __syncthreads();
  }
  {
    T i4[4], g4[4], x4[4];
    unsigned char u4[4];
    batched<4, NTC>(
        RC,
        [&](int q, int u) {
          const int a = q / R1, b = q - (q / R1) * R1;
          const int64_t idx = at(l, region_global(X0, t0, a), region_global(X1, t1, b));
          i4[u] = __ldg(A.idiag + idx);
          g4[u] = __ldg(A.g + off + idx);
          x4[u] = POST ? __ldg(A.xin + off + idx) : T(0);
          u4[u] = __ldg(A.uni + idx);
        },
        [&](int q, int u) {
          T xv = x4[u];
          if (POST && i4[u] != T(0)) {
            const int a = q / R1, b = q - (q / R1) * R1;
            xv = xv + prolong_window<T>(es, A.cwin[1], rg, region_global(X0, t0, a), region_global(X1, t1, b), cb0, cb1);
          }
          ids[q] = i4[u];
          gs[q] = g4[u];
          xa[q] = xv;
          slot[q] = u4[u] ? -1 : 1;
        });
  }
  __syncthreads();
  // slots for the cells that read stored coefficients: chunked scan in region order
  const int chunk = (RC + NTC - 1) / NTC;
  const int c0 = tid * chunk, c1 = min(RC, c0 + chunk);
  int cnt = 0;
  for (int q = c0; q < c1; ++q) cnt += slot[q] > 0;
  int incl = cnt;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if ((tid & 31) >= o) incl += v;
  }
  if ((tid & 31) == 31) scan[tid >> 5] = incl;
  __syncthreads();
  if (tid < 32) {
    const int v = tid < NTC / 32 ? scan[tid] : 0;
    int w = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, w, o);
      if (tid >= o) w += u;
    }
    if (tid < NTC / 32) scan[tid] = w - v;
    if (tid == NTC / 32 - 1) scan[NTC / 32] = w;
  }
  __syncthreads();
  const int total = scan[NTC / 32];
  const bool onchip = total <= nslot;
  {
    int s = scan[tid >> 5] + incl - cnt;
    for (int q = c0; q < c1; ++q) {
      if (slot[q] > 0) {
        if (onchip) cmap[s] = q;
        slot[q] = s++;
      }
    }
  }
  __syncthreads();
  if (onchip && total > 0) {
    // slot sl's coefficients: one cell, 25 strided arrays. A thread takes a slot and issues its
    // 25 loads together (one latency per slot instead of one per coefficient).
#pragma unroll 1
    for (int sl = tid; sl < total; sl += NTC) {
      const int q = cmap[sl];
      const int a = q / R1, b = q - (q / R1) * R1;
      const T* src = A.coef + at(l, region_global(X0, t0, a), region_global(X1, t1, b));
      T v[25];
#pragma unroll
      for (int kk = 0; kk < 25; ++kk) v[kk] = __ldg(src + kk * ncell);
#pragma unroll
      for (int kk = 0; kk < 25; ++kk) coefc[kk * nslot + sl] = v[kk];
    }
  }
  __syncthreads();

  // the half-sweeps: Jacobi within the colour, as ping-pong passes over the whole region
  const int par0 = (X0.full ? 0 : t0 - X0.h) + (X1.full ? 0 : t1 - X1.h);
  const int lo0 = X0.full ? 0 : 2, hi0 = X0.full ? R0 : R0 - 2;
  const int lo1 = X1.full ? 0 : 2, hi1 = X1.full ? R1 : R1 - 2;
  T* src = xa;
  T* dst = xb;
#pragma unroll 1
  for (int hs = 0; hs < 2 * A.sweeps; ++hs) {
    const int colour = POST ? 1 - (hs & 1) : (hs & 1);
    const bool first = !POST && hs == 0;
#pragma unroll 1
    for (int q = tid; q < RC; q += NTC) {
      const int a = q / R1, b = q - (q / R1) * R1;
      T v = src[q];
      const bool mine = ((par0 + a + b) & 1) == colour && ids[q] != T(0);
      if (mine) {
        if (first) {
          v = gs[q] * ids[q];
        } else if (a >= lo0 && a < hi0 && b >= lo1 && b < hi1) {
          const int sl = slot[q];
          const int64_t idx = at(l, region_global(X0, t0, a), region_global(X1, t1, b));
          const T* cf = sl < 0 ? us : (onchip ? coefc + sl : A.coef + idx);
          const int64_t cs = sl < 0 ? 1 : (onchip ? nslot : ncell);
          v = v + (gs[q] - coarse_k<T>(src, R1, X0, X1, a, b, cf, cs)) * ids[q];
        }
      }
      dst[q] = v;
    }
    __syncthreads();
    T* t = src;
    src = dst;
    dst = t;
  }

  const int nt_ = X0.t * X1.t;
#pragma unroll 1
  for (int q = tid; q < nt_; q += NTC) {
    const int a = X0.h + q / X1.t, b = X1.h + (q - (q / X1.t) * X1.t);
    A.xout[off + at(l, region_global(X0, t0, a), region_global(X1, t1, b))] = src[a * R1 + b];
  }
  if (POST) return;

  // residual on the tile and one ring, in place over g
  const int rlo0 = X0.full ? 0 : X0.h - 1, rhi0 = X0.full ? R0 : X0.h + X0.t + 1;
  const int rlo1 = X1.full ? 0 : X1.h - 1, rhi1 = X1.full ? R1 : X1.h + X1.t + 1;
  const int rw = rhi1 - rlo1, nres = (rhi0 - rlo0) * rw;
#pragma unroll 1
  for (int q = tid; q < nres; q += NTC) {
    const int a = rlo0 + q / rw, b = rlo1 + (q - (q / rw) * rw);
    const int k = a * R1 + b;
    T r = T(0);
    if (ids[k] != T(0)) {
      const int sl = slot[k];
      const int64_t idx = at(l, region_global(X0, t0, a), region_global(X1, t1, b));
      const T* cf = sl < 0 ? us : (onchip ? coefc + sl : A.coef + idx);
      const int64_t cs = sl < 0 ? 1 : (onchip ? nslot : ncell);
      r = gs[k] - coarse_k<T>(src, R1, X0, X1, a, b, cf, cs);
    }
    gs[k] = r;
  }
  __syncthreads();
  restrict_tile<T>(rg, X0, X1, R1, gs, t0, t1, A.gout + static_cast<int64_t>(env) * cells_of(rg.coarse));
}

}  // namespace fluidcraft::step2d::fused
