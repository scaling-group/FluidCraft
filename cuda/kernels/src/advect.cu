// Kernel A, fused advection-diffusion predictor: data movement and launchers.
//
// Three movers call the same per-point functions (fluidcraft/advect.cuh) and must
// agree bit for bit:
// * scalar: one thread per face (all components), the stencil read straight
//           from global memory through the read-only cache;
// * pack:   one thread per pack of 4 float32 or 2 float64 faces along the last
//           index; every row the stencil touches is read as 16-byte packs plus
//           one value on each side;
// * rows:   one thread per pack and R consecutive cells along index 0, with the
//           shared index-0 rows cached in registers (see the rows mover below).

#include <cstdint>

#include "fluidcraft/advect.cuh"
#include "fluidcraft/kernels/grid.cuh"
#include "fluidcraft/kernels/launch.h"
#include "fluidcraft/kernels/pack.cuh"

namespace fluidcraft::kernels {
namespace {

enum class Mode { Forward, Tangent, Adjoint };

template <typename T, int N>
struct AdvectArgs {
  const T* u[N];
  const T* v[N];  // tangent (Tangent) or cotangent (Adjoint); unused in Forward
  int64_t eu[N], ev[N];
  T* out[N];
  AdvectCoeffs<T> k;
};

template <typename T, int N>
__device__ __forceinline__ Pattern<T, N> load_pattern(const T* const (&field)[N],
                                                      const int64_t (&env_off)[N],
                                                      const Extent<N>& x, const int (&i)[N],
                                                      const Cell<N>& c, int m) {
  Pattern<T, N> p;
  const T* own = field[m] + env_off[m];
  p.c = load(own + c.at);
#pragma unroll
  for (int k = 0; k < N; ++k) {
    p.up[k] = load(own + c.up[k]);
    p.dn[k] = load(own + c.down[k]);
  }
#pragma unroll
  for (int e = 0; e < N; ++e) {
    if (e == m) {
      p.o[e] = p.o_m[e] = p.o_p[e] = p.o_pm[e] = T(0);
      continue;
    }
    const T* other = field[e] + env_off[e];
    p.o[e] = load(other + c.at);
    p.o_m[e] = load(other + c.down[m]);
    p.o_p[e] = load(other + c.up[e]);
    p.o_pm[e] = load(other + offset<N>(x, i, e, 1, m, -1));
  }
  return p;
}

template <typename T, int N, Mode M>
__global__ void __launch_bounds__(kBlockX * kBlockY)
advect_kernel(const AdvectArgs<T, N> a, const Extent<N> x, const int64_t envs) {
  for_each_cell<N>(x, envs, [&](int64_t env, const int (&i)[N]) {
    const Cell<N> c = make_cell<N>(x, i);
    int64_t eu[N], ev[N];
#pragma unroll
    for (int d = 0; d < N; ++d) {
      eu[d] = env * a.eu[d];
      ev[d] = env * a.ev[d];
    }
#pragma unroll
    for (int m = 0; m < N; ++m) {
      const Pattern<T, N> u = load_pattern<T, N>(a.u, eu, x, i, c, m);
      T r;
      if constexpr (M == Mode::Forward) {
        r = advect_forward_point<T, N>(u, m, a.k);
      } else {
        const Pattern<T, N> v = load_pattern<T, N>(a.v, ev, x, i, c, m);
        if constexpr (M == Mode::Tangent) r = advect_tangent_point<T, N>(u, v, m, a.k);
        else r = advect_adjoint_point<T, N>(u, v, m, a.k);
      }
      a.out[m][env * x.cells + c.at] = r;
    }
  });
}

// ---- pack mover -------------------------------------------------------------

// Everything one pack of component m reads from one vector field.
template <typename T, int N, int V>
struct PatternRows {
  Segment<T, V> own;         // u_m on the pack's row
  Pack<T, V> up[N], dn[N];   // u_m on the rows +-e_k, k < N - 1
  Segment<T, V> o[N];        // u_e on the pack's row
  Segment<T, V> om[N];       // u_e on the row -e_m (m < N - 1)
  Segment<T, V> op[N];       // u_e on the row +e_e (e < N - 1)
  Segment<T, V> opm[N];      // u_e on the row +e_e - e_m (e, m < N - 1)

  // The stencil of the k-th face of the pack.
  __device__ __forceinline__ Pattern<T, N> at(int k, int m) const {
    constexpr int L = N - 1;
    Pattern<T, N> p;
    p.c = own.p.v[k];
#pragma unroll
    for (int j = 0; j < L; ++j) {
      p.up[j] = up[j].v[k];
      p.dn[j] = dn[j].v[k];
    }
    p.up[L] = own.at(k + 1);
    p.dn[L] = own.at(k - 1);
#pragma unroll
    for (int e = 0; e < N; ++e) {
      if (e == m) {
        p.o[e] = p.o_m[e] = p.o_p[e] = p.o_pm[e] = T(0);
        continue;
      }
      p.o[e] = o[e].p.v[k];
      p.o_m[e] = m < L ? om[e].p.v[k] : o[e].at(k - 1);
      p.o_p[e] = e < L ? op[e].p.v[k] : o[e].at(k + 1);
      p.o_pm[e] = (e < L && m < L) ? opm[e].p.v[k] : (e == L ? om[e].at(k + 1) : op[e].at(k - 1));
    }
    return p;
  }
};

template <typename T, int V, int N>
__device__ __forceinline__ Segment<T, V> segment_on_row(const T* f, const PackCell<N>& c,
                                                         int64_t row) {
  Segment<T, V> s;
  s.lo = load(f + row + (c.lo - c.at));
  s.p = load_pack(f + row);
  s.hi = load(f + row + (c.hi - c.at));
  return s;
}

template <typename T, int N, int V>
__device__ __forceinline__ PatternRows<T, N, V> load_rows(const T* const (&field)[N],
                                                          const int64_t (&env_off)[N],
                                                          const Extent<N>& x,
                                                          const PackCell<N>& c, int m) {
  constexpr int L = N - 1;
  PatternRows<T, N, V> r;
  const T* own = field[m] + env_off[m];
  r.own = segment_on_row<T, V, N>(own, c, c.at);
#pragma unroll
  for (int j = 0; j < L; ++j) {
    r.up[j] = load_pack(own + c.up[j]);
    r.dn[j] = load_pack(own + c.down[j]);
  }
#pragma unroll
  for (int e = 0; e < N; ++e) {
    if (e == m) continue;
    const T* other = field[e] + env_off[e];
    r.o[e] = segment_on_row<T, V, N>(other, c, c.at);
    if (m < L) r.om[e] = segment_on_row<T, V, N>(other, c, c.down[m]);
    if (e < L) r.op[e] = segment_on_row<T, V, N>(other, c, c.up[e]);
    if (e < L && m < L)
      r.opm[e] = segment_on_row<T, V, N>(other, c, offset<N>(x, c.i, e, 1, m, -1));
  }
  return r;
}

template <typename T, int N, Mode M>
__global__ void __launch_bounds__(kPackBlockX * kPackBlockY)
advect_pack(const AdvectArgs<T, N> a, const Extent<N> x, const int64_t envs) {
  constexpr int V = PackWidth<T>::value;
  for_each_pack<N, V>(x, envs, [&](int64_t env, const PackCell<N>& c) {
    int64_t eu[N], ev[N];
#pragma unroll
    for (int d = 0; d < N; ++d) {
      eu[d] = env * a.eu[d];
      ev[d] = env * a.ev[d];
    }
#pragma unroll
    for (int m = 0; m < N; ++m) {
      const PatternRows<T, N, V> u = load_rows<T, N, V>(a.u, eu, x, c, m);
      Pack<T, V> out;
      if constexpr (M == Mode::Forward) {
#pragma unroll
        for (int k = 0; k < V; ++k) out.v[k] = advect_forward_point<T, N>(u.at(k, m), m, a.k);
      } else {
        const PatternRows<T, N, V> v = load_rows<T, N, V>(a.v, ev, x, c, m);
#pragma unroll
        for (int k = 0; k < V; ++k) {
          if constexpr (M == Mode::Tangent)
            out.v[k] = advect_tangent_point<T, N>(u.at(k, m), v.at(k, m), m, a.k);
          else
            out.v[k] = advect_adjoint_point<T, N>(u.at(k, m), v.at(k, m), m, a.k);
        }
      }
      store_pack(a.out[m] + env * x.cells + c.at, out);
    }
  });
}

// ---- rows mover -------------------------------------------------------------
//
// One thread per pack along the last index and R consecutive cells along
// index 0. The R stencils of a thread share their rows of index 0, so a
// register cache holds rows i0 - 1 .. i0 + R of every component: the pack and,
// where a stencil reads them, the values on both sides. The cache is loaded
// before any arithmetic, so a thread keeps R times the new bytes of the pack
// mover in flight (P0: the pack mover's 32 new bytes per thread were too few
// to cover the DRAM latency) and issues R + 2 instead of 3R row loads per
// component. Rows that differ along the indices between the first and the
// last (3D) are read per cell, as in the pack mover; those outputs are kept
// until all loads are issued. Offsets inside an environment are 32-bit.

constexpr int kRowsBlockX = 16;  // packs along the last index
constexpr int kRowsBlockY = 16;  // groups of R rows (2D) or index N - 2 (3D)

// Whether row r of the cache (index-0 row i0 - 1 + r) of component a is read
// with its neighbours along the last index: every row of the thread's cells,
// the row before them only for the last component (cross flux (L, 0)) and the
// row after them only for component 0 (cross flux (0, L)).
template <int N, int R>
__host__ __device__ constexpr bool cache_needs_sides(int a, int r) {
  return (r >= 1 && r <= R) || (r == 0 && a == N - 1) || (r == R + 1 && a == 0);
}

template <typename T, int N, int V, int R>
struct RowCache {
  Segment<T, V> row[N][R + 2];
};

// Offsets inside one environment of one thread of the rows mover.
template <int N, int R>
struct RowsGeometry {
  int col, lo, hi;   // the pack's first column, the columns before and after it (periodic)
  int row[R + 2];    // index-0 row i0 - 1 + r at the thread's middle indices
  int dup[N], ddn[N];  // shifts by +1 and -1 along a middle index d (0 < d < N - 1)
};

template <int N, int V, int R>
__device__ __forceinline__ RowsGeometry<N, R> rows_geometry(const Extent<N>& x, const int (&i)[N]) {
  constexpr int L = N - 1;
  RowsGeometry<N, R> g;
  g.col = i[L];
  g.lo = i[L] == 0 ? x.n[L] - 1 : i[L] - 1;
  g.hi = i[L] + V == x.n[L] ? 0 : i[L] + V;
  int mid = 0;
#pragma unroll
  for (int d = 0; d < N; ++d) g.dup[d] = g.ddn[d] = 0;
#pragma unroll
  for (int d = 1; d < L; ++d) {
    const int s = static_cast<int>(x.stride[d]);
    mid += i[d] * s;
    g.dup[d] = (i[d] + 1 == x.n[d] ? 1 - x.n[d] : 1) * s;
    g.ddn[d] = (i[d] == 0 ? x.n[d] - 1 : -1) * s;
  }
  const int s0 = static_cast<int>(x.stride[0]);
#pragma unroll
  for (int r = 0; r < R + 2; ++r) {
    int j = i[0] - 1 + r;
    j = j < 0 ? j + x.n[0] : (j >= x.n[0] ? j - x.n[0] : j);
    g.row[r] = j * s0 + mid;
  }
  return g;
}

template <typename T, int N, int V, int R>
__device__ __forceinline__ Segment<T, V> rows_segment(const T* f, int row,
                                                      const RowsGeometry<N, R>& g, bool sides) {
  Segment<T, V> s;
  s.p = load_pack(f + row + g.col);
  s.lo = sides ? load(f + row + g.lo) : T(0);
  s.hi = sides ? load(f + row + g.hi) : T(0);
  return s;
}

template <typename T, int N, int V, int R>
__device__ __forceinline__ void load_cache(RowCache<T, N, V, R>& c, const T* const (&f)[N],
                                           const RowsGeometry<N, R>& g) {
#pragma unroll
  for (int a = 0; a < N; ++a)
#pragma unroll
    for (int r = 0; r < R + 2; ++r)
      c.row[a][r] = rows_segment<T, N, V, R>(f[a], g.row[r], g, cache_needs_sides<N, R>(a, r));
}

// The rows of component m's stencil at the thread's cell row rho: index-0
// neighbours from the cache, middle-index neighbours (3D) loaded here.
template <typename T, int N, int V, int R>
__device__ __forceinline__ PatternRows<T, N, V> rows_pattern(const RowCache<T, N, V, R>& c,
                                                             const T* const (&f)[N],
                                                             const RowsGeometry<N, R>& g,
                                                             int rho, int m) {
  constexpr int L = N - 1;
  PatternRows<T, N, V> p;
  p.own = c.row[m][rho + 1];
  p.up[0] = c.row[m][rho + 2].p;
  p.dn[0] = c.row[m][rho].p;
#pragma unroll
  for (int j = 1; j < L; ++j) {
    p.up[j] = load_pack(f[m] + g.row[rho + 1] + g.dup[j] + g.col);
    p.dn[j] = load_pack(f[m] + g.row[rho + 1] + g.ddn[j] + g.col);
  }
#pragma unroll
  for (int e = 0; e < N; ++e) {
    if (e == m) continue;
    p.o[e] = c.row[e][rho + 1];
    if (m < L) {
      if (m == 0) p.om[e] = c.row[e][rho];
      else p.om[e] = rows_segment<T, N, V, R>(f[e], g.row[rho + 1] + g.ddn[m], g, e == L);
    }
    if (e < L) {
      if (e == 0) p.op[e] = c.row[e][rho + 2];
      else p.op[e] = rows_segment<T, N, V, R>(f[e], g.row[rho + 1] + g.dup[e], g, m == L);
    }
    if (e < L && m < L) {
      int off;
      if (e == 0) off = g.row[rho + 2] + g.ddn[m];
      else if (m == 0) off = g.row[rho] + g.dup[e];
      else off = g.row[rho + 1] + g.dup[e] + g.ddn[m];
      p.opm[e] = rows_segment<T, N, V, R>(f[e], off, g, false);
    }
  }
  return p;
}

template <typename T, int N, Mode M, int R>
__global__ void __launch_bounds__(kRowsBlockX * kRowsBlockY)
advect_rows(const AdvectArgs<T, N> a, const Extent<N> x, const int64_t envs) {
  constexpr int V = PackWidth<T>::value;
  constexpr int L = N - 1;
  const int pack = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  const int groups = x.n[0] / R;
  int i[N];
  i[L] = pack * V;
  if (i[L] >= x.n[L]) return;
  int64_t slabs = envs;
  if constexpr (N == 2) {
    if (y >= groups) return;
    i[0] = y * R;
  } else {
    if (y >= x.n[N - 2]) return;
    i[N - 2] = y;
    slabs *= groups;
#pragma unroll
    for (int d = 1; d < N - 2; ++d) slabs *= x.n[d];
  }
  for (int64_t s = blockIdx.z; s < slabs; s += gridDim.z) {
    int64_t env = s;
    if constexpr (N > 2) {
#pragma unroll
      for (int d = N - 3; d >= 1; --d) {
        i[d] = static_cast<int>(env % x.n[d]);
        env /= x.n[d];
      }
      i[0] = static_cast<int>(env % groups) * R;
      env /= groups;
    }
    const RowsGeometry<N, R> g = rows_geometry<N, V, R>(x, i);
    const T* u[N];
    const T* v[N];
#pragma unroll
    for (int d = 0; d < N; ++d) {
      u[d] = a.u[d] + env * a.eu[d];
      v[d] = M == Mode::Forward ? nullptr : a.v[d] + env * a.ev[d];
    }
    RowCache<T, N, V, R> cu;
    load_cache<T, N, V, R>(cu, u, g);
    RowCache<T, N, V, R> cv;
    if constexpr (M != Mode::Forward) load_cache<T, N, V, R>(cv, v, g);
    // 2D reads nothing after the cache, so each output is stored at once; 3D
    // keeps the outputs until the per-cell loads are issued.
    constexpr int kept = N == 2 ? 1 : R * N;
    Pack<T, V> out[kept];
#pragma unroll
    for (int rho = 0; rho < R; ++rho) {
#pragma unroll
      for (int m = 0; m < N; ++m) {
        const PatternRows<T, N, V> pu = rows_pattern<T, N, V, R>(cu, u, g, rho, m);
        Pack<T, V>& o = out[N == 2 ? 0 : rho * N + m];
        if constexpr (M == Mode::Forward) {
#pragma unroll
          for (int k = 0; k < V; ++k) o.v[k] = advect_forward_point<T, N>(pu.at(k, m), m, a.k);
        } else {
          const PatternRows<T, N, V> pv = rows_pattern<T, N, V, R>(cv, v, g, rho, m);
#pragma unroll
          for (int k = 0; k < V; ++k) {
            if constexpr (M == Mode::Tangent)
              o.v[k] = advect_tangent_point<T, N>(pu.at(k, m), pv.at(k, m), m, a.k);
            else
              o.v[k] = advect_adjoint_point<T, N>(pu.at(k, m), pv.at(k, m), m, a.k);
          }
        }
        if constexpr (N == 2) store_pack(a.out[m] + env * x.cells + g.row[rho + 1] + g.col, o);
      }
    }
    if constexpr (N != 2) {
#pragma unroll
      for (int rho = 0; rho < R; ++rho)
#pragma unroll
        for (int m = 0; m < N; ++m)
          store_pack(a.out[m] + env * x.cells + g.row[rho + 1] + g.col, out[rho * N + m]);
    }
  }
}

// ---- pipelined rows mover ---------------------------------------------------
//
// ptxas schedules some cache loads of the rows mover late to save registers
// (2D float32 forward, R = 4, 123 registers: 4 of 30 loads after the first
// store), so their DRAM latency is exposed. The pipelined variant keeps the
// next cache in flight without registers: a persistent kernel whose blocks
// walk the slabs (environments; with the index-0 groups in 3D) with the grid
// stride, and every thread copies the cache rows of its next slab with
// cp.async into its own staging slots in shared memory while it computes the
// current slab, then moves them to registers. Middle-index rows (3D) are
// read per cell, as in the rows mover. Only the issuing thread reads its
// staging, so there is no barrier. Same cells, arithmetic and bits.

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_value(float* dst, const float* src) {
  const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_value(double* dst, const double* src) {
  const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

template <int N, int R>
__host__ __device__ constexpr int cache_sides() {
  int c = 0;
  for (int a = 0; a < N; ++a)
    for (int r = 0; r < R + 2; ++r) c += cache_needs_sides<N, R>(a, r) ? 1 : 0;
  return c;
}

// Staging of one thread: packs [k * THREADS + tid], side values [k * THREADS + tid].
template <typename T, int N, int R, Mode M>
struct RowsStage {
  static constexpr int THREADS = kRowsBlockX * kRowsBlockY;
  static constexpr int FIELDS = M == Mode::Forward ? 1 : 2;
  static constexpr int PACKS = FIELDS * N * (R + 2);
  static constexpr int SIDES = FIELDS * 2 * cache_sides<N, R>();
  static constexpr size_t bytes() {
    return static_cast<size_t>(PACKS) * THREADS * 16 + static_cast<size_t>(SIDES) * THREADS * sizeof(T);
  }
};

template <typename T, int N, int V, int R>
__device__ __forceinline__ void stage_cache(const T* const (&f)[N], const RowsGeometry<N, R>& g,
                                            Pack<T, V>* sp, T* ss, int& kp, int& ks, int tid,
                                            int threads) {
#pragma unroll
  for (int a = 0; a < N; ++a)
#pragma unroll
    for (int r = 0; r < R + 2; ++r) {
      cp_async16(&sp[kp++ * threads + tid], f[a] + g.row[r] + g.col);
      if (cache_needs_sides<N, R>(a, r)) {
        cp_async_value(&ss[ks++ * threads + tid], f[a] + g.row[r] + g.lo);
        cp_async_value(&ss[ks++ * threads + tid], f[a] + g.row[r] + g.hi);
      }
    }
}

template <typename T, int N, int V, int R>
__device__ __forceinline__ void take_cache(RowCache<T, N, V, R>& c, const Pack<T, V>* sp,
                                           const T* ss, int& kp, int& ks, int tid, int threads) {
#pragma unroll
  for (int a = 0; a < N; ++a)
#pragma unroll
    for (int r = 0; r < R + 2; ++r) {
      c.row[a][r].p = sp[kp++ * threads + tid];
      if (cache_needs_sides<N, R>(a, r)) {
        c.row[a][r].lo = ss[ks++ * threads + tid];
        c.row[a][r].hi = ss[ks++ * threads + tid];
      } else {
        c.row[a][r].lo = c.row[a][r].hi = T(0);
      }
    }
}

template <typename T, int N, Mode M, int R>
__global__ void __launch_bounds__(kRowsBlockX * kRowsBlockY)
advect_rows_pipe(const AdvectArgs<T, N> a, const Extent<N> x, const int64_t envs) {
  constexpr int V = PackWidth<T>::value;
  constexpr int L = N - 1;
  using St = RowsStage<T, N, R, M>;
  extern __shared__ __align__(16) unsigned char smem[];
  auto* sp = reinterpret_cast<Pack<T, V>*>(smem);
  T* ss = reinterpret_cast<T*>(smem + static_cast<size_t>(St::PACKS) * St::THREADS * 16);
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int pack = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  const int groups = x.n[0] / R;
  int i[N];
  i[L] = pack * V;
  if (i[L] >= x.n[L]) return;  // no barrier below: a thread only reads its own staging
  int64_t slabs = envs;
  if constexpr (N == 2) {
    if (y >= groups) return;
    i[0] = y * R;
  } else {
    if (y >= x.n[N - 2]) return;
    i[N - 2] = y;
    slabs *= groups;
#pragma unroll
    for (int d = 1; d < N - 2; ++d) slabs *= x.n[d];
  }
  // slab s -> environment and the thread's cell indices
  auto place = [&](int64_t s, int (&ii)[N]) {
#pragma unroll
    for (int d = 0; d < N; ++d) ii[d] = i[d];
    int64_t env = s;
    if constexpr (N > 2) {
#pragma unroll
      for (int d = N - 3; d >= 1; --d) {
        ii[d] = static_cast<int>(env % x.n[d]);
        env /= x.n[d];
      }
      ii[0] = static_cast<int>(env % groups) * R;
      env /= groups;
    }
    return env;
  };
  auto fields = [&](int64_t env, const T* (&u)[N], const T* (&v)[N]) {
#pragma unroll
    for (int d = 0; d < N; ++d) {
      u[d] = a.u[d] + env * a.eu[d];
      v[d] = M == Mode::Forward ? a.u[d] : a.v[d] + env * a.ev[d];
    }
  };
  int64_t s = blockIdx.z;
  if (s >= slabs) return;
  int ii[N];
  int64_t env = place(s, ii);
  RowsGeometry<N, R> g = rows_geometry<N, V, R>(x, ii);
  const T* u[N];
  const T* v[N];
  fields(env, u, v);
  {
    int kp = 0, ks = 0;
    stage_cache<T, N, V, R>(u, g, sp, ss, kp, ks, tid, St::THREADS);
    if constexpr (M != Mode::Forward) stage_cache<T, N, V, R>(v, g, sp, ss, kp, ks, tid, St::THREADS);
  }
  cp_async_commit();
  for (; s < slabs; s += gridDim.z) {
    cp_async_wait_all();
    RowCache<T, N, V, R> cu, cv;
    {
      int kp = 0, ks = 0;
      take_cache<T, N, V, R>(cu, sp, ss, kp, ks, tid, St::THREADS);
      if constexpr (M != Mode::Forward) take_cache<T, N, V, R>(cv, sp, ss, kp, ks, tid, St::THREADS);
    }
    // prefetch the next slab into the staging just read
    const int64_t next = s + gridDim.z;
    int ni[N];
    int64_t next_env = 0;
    RowsGeometry<N, R> ng = g;
    const T* nu[N];
    const T* nv[N];
    if (next < slabs) {
      next_env = place(next, ni);
      ng = rows_geometry<N, V, R>(x, ni);
      fields(next_env, nu, nv);
      int kp = 0, ks = 0;
      stage_cache<T, N, V, R>(nu, ng, sp, ss, kp, ks, tid, St::THREADS);
      if constexpr (M != Mode::Forward) stage_cache<T, N, V, R>(nv, ng, sp, ss, kp, ks, tid, St::THREADS);
    }
    cp_async_commit();
    constexpr int kept = N == 2 ? 1 : R * N;
    Pack<T, V> out[kept];
#pragma unroll
    for (int rho = 0; rho < R; ++rho) {
#pragma unroll
      for (int m = 0; m < N; ++m) {
        const PatternRows<T, N, V> pu = rows_pattern<T, N, V, R>(cu, u, g, rho, m);
        Pack<T, V>& o = out[N == 2 ? 0 : rho * N + m];
        if constexpr (M == Mode::Forward) {
#pragma unroll
          for (int k = 0; k < V; ++k) o.v[k] = advect_forward_point<T, N>(pu.at(k, m), m, a.k);
        } else {
          const PatternRows<T, N, V> pv = rows_pattern<T, N, V, R>(cv, v, g, rho, m);
#pragma unroll
          for (int k = 0; k < V; ++k) {
            if constexpr (M == Mode::Tangent)
              o.v[k] = advect_tangent_point<T, N>(pu.at(k, m), pv.at(k, m), m, a.k);
            else
              o.v[k] = advect_adjoint_point<T, N>(pu.at(k, m), pv.at(k, m), m, a.k);
          }
        }
        if constexpr (N == 2) store_pack(a.out[m] + env * x.cells + g.row[rho + 1] + g.col, o);
      }
    }
    if constexpr (N != 2) {
#pragma unroll
      for (int rho = 0; rho < R; ++rho)
#pragma unroll
        for (int m = 0; m < N; ++m)
          store_pack(a.out[m] + env * x.cells + g.row[rho + 1] + g.col, out[rho * N + m]);
    }
    if (next < slabs) {
      env = next_env;
      g = ng;
#pragma unroll
      for (int d = 0; d < N; ++d) {
        u[d] = nu[d];
        v[d] = nv[d];
      }
    }
  }
}

template <int N>
inline PointLaunch<N> rows_launch(const Extent<N>& x, int64_t envs, int width, int rows) {
  const int packs = x.n[N - 1] / width;
  const int groups = x.n[0] / rows;
  int64_t slabs = envs;
  int y = groups;
  if (N > 2) {
    y = x.n[N - 2];
    slabs *= groups;
    for (int d = 1; d < N - 2; ++d) slabs *= x.n[d];
  }
  PointLaunch<N> l;
  l.block = dim3(kRowsBlockX, kRowsBlockY, 1);
  l.grid = dim3(static_cast<unsigned>((packs + kRowsBlockX - 1) / kRowsBlockX),
                static_cast<unsigned>((y + kRowsBlockY - 1) / kRowsBlockY),
                static_cast<unsigned>(std::min<int64_t>(slabs, 65535)));
  return l;
}

bool aligned16(const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; }

// Rows per thread of the rows mover: the default per dtype and mode, or the
// tuning variants rows2, rows4, rows8 (mover codes 18, 20, 24). The 2D
// defaults are the fastest of R = 2, 4, 8 at E = 4096 on 256 x 192 (H200): float32 forward and adjoint 4,
// tangent 2; float64 2 everywhere.
template <typename T, int N, Mode M>
constexpr int default_rows() {
  if (N != 2 || sizeof(T) == 8) return 2;
  return M == Mode::Tangent ? 2 : 4;
}

template <typename T, int N, Mode M, int R>
cudaError_t launch_rows(const AdvectArgs<T, N>& a, const Extent<N>& x, int64_t envs,
                        cudaStream_t stream) {
  if (x.n[0] % R != 0) return cudaErrorInvalidValue;
  const PointLaunch<N> l = rows_launch<N>(x, envs, PackWidth<T>::value, R);
  advect_rows<T, N, M, R><<<l.grid, l.block, 0, stream>>>(a, x, envs);
  return cudaGetLastError();
}

// The pipelined rows mover: as many blocks along z as fill the GPU once.
template <typename T, int N, Mode M, int R>
cudaError_t launch_rows_pipe(const AdvectArgs<T, N>& a, const Extent<N>& x, int64_t envs,
                             cudaStream_t stream) {
  if (x.n[0] % R != 0) return cudaErrorInvalidValue;
  PointLaunch<N> l = rows_launch<N>(x, envs, PackWidth<T>::value, R);
  auto kernel = advect_rows_pipe<T, N, M, R>;
  constexpr size_t smem = RowsStage<T, N, R, M>::bytes();
  int device = 0, sms = 0, per_sm = 0, limit = 0;
  cudaGetDevice(&device);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  if (smem > static_cast<size_t>(limit)) return cudaErrorInvalidConfiguration;
  if (cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             static_cast<int>(smem));
      err != cudaSuccess)
    return err;
  if (cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &per_sm, kernel, kRowsBlockX * kRowsBlockY, smem);
      err != cudaSuccess)
    return err;
  if (per_sm < 1) return cudaErrorInvalidConfiguration;
  const int64_t plane = static_cast<int64_t>(l.grid.x) * l.grid.y;
  const int64_t resident = static_cast<int64_t>(sms) * per_sm;
  l.grid.z = static_cast<unsigned>(
      std::max<int64_t>(1, std::min<int64_t>(l.grid.z, (resident + plane - 1) / plane)));
  kernel<<<l.grid, l.block, smem, stream>>>(a, x, envs);
  return cudaGetLastError();
}

template <typename T, int N, Mode M>
cudaError_t launch(const Shape& s, const void* const* in, const int64_t* in_envs,
                   void* const* out, double h, double nu, double dt, int mover,
                   cudaStream_t stream) {
  const Extent<N> x = make_extent<N>(s);
  AdvectArgs<T, N> a{};
  for (int d = 0; d < N; ++d) {
    a.u[d] = static_cast<const T*>(in[d]);
    a.eu[d] = env_stride(in_envs[d], x.cells);
    if constexpr (M != Mode::Forward) {
      a.v[d] = static_cast<const T*>(in[N + d]);
      a.ev[d] = env_stride(in_envs[N + d], x.cells);
    } else {
      a.v[d] = nullptr;
      a.ev[d] = 0;
    }
    a.out[d] = static_cast<T*>(out[d]);
  }
  a.k = AdvectCoeffs<T>{static_cast<T>(0.25 / h), static_cast<T>(1.0 / (h * h)),
                        static_cast<T>(nu), static_cast<T>(dt)};
  bool ok = x.n[N - 1] % PackWidth<T>::value == 0;
  const int n_in = M == Mode::Forward ? N : 2 * N;
  for (int k = 0; k < n_in; ++k) ok = ok && aligned16(in[k]);
  for (int d = 0; d < N; ++d) ok = ok && aligned16(out[d]);
  // the rows mover also needs whole groups of rows and 32-bit offsets
  constexpr int R = default_rows<T, N, M>();
  const bool rows_ok = ok && x.n[0] % R == 0 && x.cells <= 2147483647LL;
  switch (mover) {
    case 0:  // auto: rows, else pack, else scalar
      if (rows_ok) return launch_rows<T, N, M, R>(a, x, s.envs, stream);
      break;
    case 1:  // scalar
      break;
    case 2:  // pack
      if (!ok) return cudaErrorInvalidValue;
      break;
    case 3:  // rows, default rows per thread
      if (!rows_ok) return cudaErrorInvalidValue;
      return launch_rows<T, N, M, R>(a, x, s.envs, stream);
    case 18:
    case 20:
    case 24: {  // rows with 2, 4 or 8 rows per thread (tuning variants)
      if (!ok || x.cells > 2147483647LL) return cudaErrorInvalidValue;
      if (mover == 18) return launch_rows<T, N, M, 2>(a, x, s.envs, stream);
      if (mover == 20) return launch_rows<T, N, M, 4>(a, x, s.envs, stream);
      if constexpr (M == Mode::Forward && N == 2) return launch_rows<T, N, M, 8>(a, x, s.envs, stream);
      return cudaErrorInvalidValue;
    }
    case 5:  // pipe: rows with the next slab's cache prefetched (default rows per thread)
      if (!rows_ok) return cudaErrorInvalidValue;
      return launch_rows_pipe<T, N, M, R>(a, x, s.envs, stream);
    case 52:
    case 54:
    case 58: {  // pipe with 2, 4 or 8 rows per thread (tuning variants)
      if (!ok || x.cells > 2147483647LL) return cudaErrorInvalidValue;
      if (mover == 52) return launch_rows_pipe<T, N, M, 2>(a, x, s.envs, stream);
      if (mover == 54) return launch_rows_pipe<T, N, M, 4>(a, x, s.envs, stream);
      if constexpr (M == Mode::Forward && N == 2) return launch_rows_pipe<T, N, M, 8>(a, x, s.envs, stream);
      return cudaErrorInvalidValue;
    }
    default:
      return cudaErrorInvalidValue;
  }
  if (mover == 2 || (mover == 0 && ok)) {
    const PointLaunch<N> l = pack_launch<N>(x, s.envs, PackWidth<T>::value);
    advect_pack<T, N, M><<<l.grid, l.block, 0, stream>>>(a, x, s.envs);
  } else {
    const PointLaunch<N> l = point_launch<N>(x, s.envs);
    advect_kernel<T, N, M><<<l.grid, l.block, 0, stream>>>(a, x, s.envs);
  }
  return cudaGetLastError();
}

template <Mode M>
cudaError_t dispatch(DType t, const Shape& s, const void* const* in, const int64_t* in_envs,
                     void* const* out, double h, double nu, double dt, int mover,
                     cudaStream_t stream) {
  if (t == DType::F32 && s.ndim == 2)
    return launch<float, 2, M>(s, in, in_envs, out, h, nu, dt, mover, stream);
  if (t == DType::F32 && s.ndim == 3)
    return launch<float, 3, M>(s, in, in_envs, out, h, nu, dt, mover, stream);
  if (t == DType::F64 && s.ndim == 2)
    return launch<double, 2, M>(s, in, in_envs, out, h, nu, dt, mover, stream);
  if (t == DType::F64 && s.ndim == 3)
    return launch<double, 3, M>(s, in, in_envs, out, h, nu, dt, mover, stream);
  return cudaErrorInvalidValue;
}

}  // namespace

cudaError_t advect_forward(DType t, const Shape& s, const void* const* in, const int64_t* in_envs,
                           void* const* out, double h, double nu, double dt, int mover,
                           cudaStream_t stream) {
  return dispatch<Mode::Forward>(t, s, in, in_envs, out, h, nu, dt, mover, stream);
}

cudaError_t advect_tangent(DType t, const Shape& s, const void* const* in, const int64_t* in_envs,
                           void* const* out, double h, double nu, double dt, int mover,
                           cudaStream_t stream) {
  return dispatch<Mode::Tangent>(t, s, in, in_envs, out, h, nu, dt, mover, stream);
}

cudaError_t advect_adjoint(DType t, const Shape& s, const void* const* in, const int64_t* in_envs,
                           void* const* out, double h, double nu, double dt, int mover,
                           cudaStream_t stream) {
  return dispatch<Mode::Adjoint>(t, s, in, in_envs, out, h, nu, dt, mover, stream);
}

}  // namespace fluidcraft::kernels
