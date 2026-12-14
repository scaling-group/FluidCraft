// The coarse part of the V-cycle in one thread-block cluster (sm_90): Galerkin levels
// k0 .. k0 + nlev - 1 and the tail gemv below them, for one environment per cluster.
//
// Each of the C blocks owns a slab of rows (index 0) of every level, the whole extent in
// index 1. All the level data stays in shared memory for the whole cycle; after every
// half-sweep the blocks exchange the three boundary rows of x with their neighbours through
// distributed shared memory and meet at a cluster barrier (no global memory, no kernel
// boundary). The residual is exchanged one row deep for the restriction, the coarse
// correction one row deep for the prolongation. The tail level's right-hand side is gathered
// from all blocks and each block applies its rows of the tail matrix.
// Same arithmetic as the tile kernels (Jacobi within a colour, the 25-term coefficient loop,
// multigrid.restrict and prolong), so the same values to rounding.

#pragma once

#include <cooperative_groups.h>

#include "fused.cuh"
#include "tile.cuh"

namespace fluidcraft::step2d::fused {

namespace cgr = cooperative_groups;

constexpr int CL_MAX = 6;     // Galerkin levels in the cluster
constexpr int CL_H = 3;       // halo rows (the 25-point stencil reads two, the restriction one more)
constexpr int NTK = 1024;     // threads per cluster block

template <typename T>
struct ClusterLevel {
  int n0, n1, rows;           // level extent and the rows each block owns
  int coarsen[2];             // towards the next coarser level (or the tail)
  const T* coef;
  const T* idiag;
  const unsigned char* uni;
  const T* ust;
  int nslot;                  // coefficient slots on chip
  // shared-memory offsets in elements of T (vectors) and of int (slots)
  int xa, xb, g, id, res, us, cf, e;
  int slot;
};

template <typename T>
struct ClusterArgs {
  int nlev;
  ClusterLevel<T> L[CL_MAX];
  int periodic[2];
  int sweeps;
  int csize;                  // blocks per cluster
  const T* g_in;              // right-hand side of the first cluster level (E x n0 x n1)
  T* y_out;                   // its correction
  // the tail level: extent, rows per block, matrix (n x n, row-major), smem offsets
  int tn0, tn1, trows;
  const T* tail;
  int tg, ty;                 // gathered right-hand side (all cells), own correction rows
};

// x at (row r of the slab buffer, column b): rows [0, H) and [H + rows, rows + 2H) are halo.
template <typename T>
__device__ __forceinline__ T cl_k(const T* x, int n1, int r, int b, const T* cf, int cs) {
  T kx = T(0);
#pragma unroll
  for (int o0 = -2; o0 <= 2; ++o0) {
    const T* row = x + (r + o0) * n1;
#pragma unroll
    for (int o1 = -2; o1 <= 2; ++o1) {
      const int kk = (o0 + 2) * 5 + (o1 + 2);
      const T term = cf[kk * cs] * row[wrapi(b + o1, n1)];
      kx = kk == 0 ? term : kx + term;
    }
  }
  return kx;
}

// Thread-block clusters exist from compute capability 9.0 on. For an older target the kernel's
// body is left out (plan_cluster refuses the option for such code before anything launches).
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
#define FLUIDCRAFT_HAS_CLUSTERS 1
#else
#define FLUIDCRAFT_HAS_CLUSTERS 0
#endif

#if FLUIDCRAFT_HAS_CLUSTERS
// Copy the neighbours' boundary rows into the halo of buffer `off` (each block's own rows
// start at row CL_H of its buffer).
template <typename T>
__device__ __forceinline__ void cl_halo(cgr::cluster_group& cl, T* base, int off, int rows, int n1, int depth) {
  const int rank = static_cast<int>(cl.block_rank());
  const int C = static_cast<int>(cl.num_blocks());
  T* mine = base + off;
  const T* lo = cl.map_shared_rank(base, (rank + C - 1) % C) + off;   // the slab below
  const T* hi = cl.map_shared_rank(base, (rank + 1) % C) + off;       // the slab above
  const int n = depth * n1;
  for (int q = threadIdx.x; q < 2 * n; q += blockDim.x) {
    if (q < n) {
      const int r = q / n1, b = q - r * n1;   // my halo row CL_H - depth + r <- lo's own row rows - depth + r
      mine[(CL_H - depth + r) * n1 + b] = lo[(CL_H + rows - depth + r) * n1 + b];
    } else {
      const int qq = q - n, r = qq / n1, b = qq - r * n1;   // my halo row CL_H + rows + r <- hi's row r
      mine[(CL_H + rows + r) * n1 + b] = hi[(CL_H + r) * n1 + b];
    }
  }
}
#endif

template <typename T>
__global__ void __launch_bounds__(NTK, 1) mg_cluster(ClusterArgs<T> A) {
#if !FLUIDCRAFT_HAS_CLUSTERS
  __trap();
#else
  FLUIDCRAFT_PDL();
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __shared__ int scan[NTK / 32 + 1];
  cgr::cluster_group cl = cgr::this_cluster();
  T* sm = reinterpret_cast<T*>(smem_raw);
  const int rank = static_cast<int>(cl.block_rank());
  const int env = blockIdx.z;
  const int tid = threadIdx.x;
  const int nlev = A.nlev;

  // ---- load: the first level's right-hand side, every level's 1/diag, flags and slots
  for (int k = 0; k < nlev; ++k) {
    const ClusterLevel<T>& L = A.L[k];
    const int r0 = rank * L.rows, own = L.rows * L.n1;
    const Lv lv{L.n0, L.n1};
    const int64_t base = static_cast<int64_t>(r0) * L.n1;
    int* slot = reinterpret_cast<int*>(smem_raw) + L.slot;
    for (int q = tid; q < own; q += NTK) {
      sm[L.id + q] = __ldg(L.idiag + base + q);
      slot[q] = __ldg(L.uni + base + q) ? -1 : 1;
      if (k == 0) sm[L.g + q] = __ldg(A.g_in + static_cast<int64_t>(env) * cells_of(lv) + base + q);
    }
    if (tid < 25) sm[L.us + tid] = __ldg(L.ust + tid);
  }
  __syncthreads();
  // slots, per level: chunked scan in row order, then each slot's 25 coefficients
  for (int k = 0; k < nlev; ++k) {
    const ClusterLevel<T>& L = A.L[k];
    const int own = L.rows * L.n1;
    int* slot = reinterpret_cast<int*>(smem_raw) + L.slot;
    const int chunk = (own + NTK - 1) / NTK;
    const int c0 = tid * chunk, c1 = min(own, c0 + chunk);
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
      const int v = scan[tid];
      int w = v;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, w, o);
        if (tid >= o) w += u;
      }
      scan[tid] = w - v;
      if (tid == 31) scan[32] = w;
    }
    __syncthreads();
    const int total = scan[32];
    const bool onchip = total <= L.nslot;
    int s = scan[tid >> 5] + incl - cnt;
    for (int q = c0; q < c1; ++q) {
      if (slot[q] > 0) {
        if (onchip) {
          const int64_t gi = static_cast<int64_t>(rank * L.rows) * L.n1 + q;
          const int64_t nc = static_cast<int64_t>(L.n0) * L.n1;
          T v[25];
#pragma unroll
          for (int kk = 0; kk < 25; ++kk) v[kk] = __ldg(L.coef + kk * nc + gi);
#pragma unroll
          for (int kk = 0; kk < 25; ++kk) sm[L.cf + kk * L.nslot + s] = v[kk];
          slot[q] = s;
        } else {
          slot[q] = -2 - q;   // global coefficients of own cell q
        }
        ++s;
      }
    }
    __syncthreads();
  }

  const int par_base = 0;   // the slab of rank r starts at row r rows_k: parity from the global row
  // ---- pre-smoothing, residual, restriction, level by level
  for (int k = 0; k < nlev; ++k) {
    const ClusterLevel<T>& L = A.L[k];
    const int n1 = L.n1, rows = L.rows, own = rows * n1;
    const int r0 = rank * rows;
    const int64_t nc = static_cast<int64_t>(L.n0) * n1;
    int* slot = reinterpret_cast<int*>(smem_raw) + L.slot;
    T* src = sm + L.xa;
    T* dst = sm + L.xb;
    // x = 0 everywhere (own and halo) of both buffers
    for (int q = tid; q < (rows + 2 * CL_H) * n1; q += NTK) src[q] = dst[q] = T(0);
    __syncthreads();
    for (int hs = 0; hs < 2 * A.sweeps; ++hs) {
      const int colour = hs & 1;
      for (int q = tid; q < own; q += NTK) {
        const int r = q / n1, b = q - r * n1;
        const int k2 = (CL_H + r) * n1 + b;
        T v = src[k2];
        const T idg = sm[L.id + q];
        if (((r0 + r + b + par_base) & 1) == colour && idg != T(0)) {
          if (hs == 0) {
            v = sm[L.g + q] * idg;
          } else {
            const int sl = slot[q];
            const T* cf = sl == -1 ? sm + L.us : (sl >= 0 ? sm + L.cf + sl : L.coef + static_cast<int64_t>(r0) * n1 + q);
            const int cs = sl == -1 ? 1 : (sl >= 0 ? L.nslot : static_cast<int>(nc));
            v = v + (sm[L.g + q] - cl_k<T>(src, n1, CL_H + r, b, cf, cs)) * idg;
          }
        }
        dst[k2] = v;
      }
      cl.sync();
      cl_halo<T>(cl, sm, static_cast<int>(dst - sm), rows, n1, CL_H);
      __syncthreads();
      T* t = src;
      src = dst;
      dst = t;
    }
    // the final x of the pre-smoothing lives in src: keep it in xa for the post phase
    if (src != sm + L.xa) {
      for (int q = tid; q < (rows + 2 * CL_H) * n1; q += NTK) sm[L.xa + q] = src[q];
      __syncthreads();
    }
    // residual on own rows (live cells), with one halo row from each neighbour
    T* res = sm + L.res;   // rows + 2 rows: own rows start at row 1
    for (int q = tid; q < own; q += NTK) {
      const int r = q / n1, b = q - r * n1;
      T rv = T(0);
      if (sm[L.id + q] != T(0)) {
        const int sl = slot[q];
        const T* cf = sl == -1 ? sm + L.us : (sl >= 0 ? sm + L.cf + sl : L.coef + static_cast<int64_t>(r0) * n1 + q);
        const int cs = sl == -1 ? 1 : (sl >= 0 ? L.nslot : static_cast<int>(nc));
        rv = sm[L.g + q] - cl_k<T>(sm + L.xa, n1, CL_H + r, b, cf, cs);
      }
      res[(1 + r) * n1 + b] = rv;
    }
    cl.sync();
    {
      const int C = static_cast<int>(cl.num_blocks());
      const T* lo = cl.map_shared_rank(sm, (rank + C - 1) % C) + L.res;
      const T* hi = cl.map_shared_rank(sm, (rank + 1) % C) + L.res;
      for (int q = tid; q < 2 * n1; q += NTK) {
        if (q < n1) res[q] = lo[rows * n1 + q];                       // its last own row
        else res[(rows + 1) * n1 + (q - n1)] = hi[1 * n1 + (q - n1)];  // its first own row
      }
    }
    __syncthreads();
    // restriction into the next level's g (own coarse rows)
    const bool last = k == nlev - 1;
    const int cn0 = last ? A.tn0 : A.L[k + 1].n0, cn1 = last ? A.tn1 : A.L[k + 1].n1;
    const int crows = last ? A.trows : A.L[k + 1].rows;
    T* gc = sm + (last ? A.ty : A.L[k + 1].g);   // the tail's own right-hand side goes into ty first
    const int cr0 = rank * crows;
    for (int q = tid; q < crows * cn1; q += NTK) {
      const int Ir = q / cn1, J = q - Ir * cn1;
      const int I = cr0 + Ir;
      auto row = [&](int j0) -> T {          // fine global row j0 -> res row
        const int rr = wrapi(j0 - r0 + 1, L.n0);
        if (!L.coarsen[1]) return res[rr * n1 + J];
        return baseline::restrict_axis<T>(J, cn1, A.periodic[1], [&](int j1) { return res[rr * n1 + j1]; });
      };
      T v = L.coarsen[0] ? baseline::restrict_axis<T>(I, cn0, A.periodic[0], row) : row(I);
      v = v / T(1 << (L.coarsen[0] + L.coarsen[1]));
      gc[q] = v;
    }
    __syncthreads();
  }

  // ---- the tail: gather its right-hand side, apply this block's rows of the matrix
  {
    const int C = static_cast<int>(cl.num_blocks());
    const int towns = A.trows * A.tn1, tn = A.tn0 * A.tn1;
    cl.sync();
    for (int q = tid; q < tn; q += NTK) {
      const int src_rank = q / towns, qq = q - src_rank * towns;
      sm[A.tg + q] = cl.map_shared_rank(sm, src_rank)[A.ty + qq];
    }
    cl.sync();   // every block has gathered before any overwrites its ty
    const int lane = tid & 31, warp = tid >> 5;
    for (int i = warp; i < towns; i += NTK / 32) {
      const int row = rank * towns + i;
      const T* mr = A.tail + static_cast<int64_t>(row) * tn;
      T s0 = T(0);
      for (int j = lane; j < tn; j += 32) s0 = fma(mr[j], sm[A.tg + j], s0);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) s0 = s0 + __shfl_down_sync(0xffffffffu, s0, o);
      if (lane == 0) sm[A.ty + i] = s0;
    }
    (void)C;
    __syncthreads();
  }

  // ---- post: prolongation and post-smoothing, level by level up
  for (int k = nlev - 1; k >= 0; --k) {
    const ClusterLevel<T>& L = A.L[k];
    const int n1 = L.n1, rows = L.rows, own = rows * n1;
    const int r0 = rank * rows;
    const int64_t nc = static_cast<int64_t>(L.n0) * n1;
    int* slot = reinterpret_cast<int*>(smem_raw) + L.slot;
    const bool last = k == nlev - 1;
    const int cn0 = last ? A.tn0 : A.L[k + 1].n0, cn1 = last ? A.tn1 : A.L[k + 1].n1;
    const int crows = last ? A.trows : A.L[k + 1].rows;
    const int cr0 = rank * crows;
    // the coarse correction: own rows plus one row from each neighbour, into the e window
    T* ew = sm + L.e;          // (crows + 2) x cn1
    const int coff = last ? A.ty : A.L[k + 1].xa;   // the coarse level's corrected x (own rows at CL_H)
    const int crow0 = last ? 0 : CL_H;              // first own row in that buffer
    cl.sync();
    {
      const int C = static_cast<int>(cl.num_blocks());
      const T* mine = sm + coff;
      const T* lo = cl.map_shared_rank(sm, (rank + C - 1) % C) + coff;
      const T* hi = cl.map_shared_rank(sm, (rank + 1) % C) + coff;
      for (int q = tid; q < (crows + 2) * cn1; q += NTK) {
        const int rr = q / cn1, b = q - rr * cn1;
        T v;
        if (rr == 0) v = lo[(crow0 + crows - 1) * cn1 + b];
        else if (rr == crows + 1) v = hi[crow0 * cn1 + b];
        else v = mine[(crow0 + rr - 1) * cn1 + b];
        ew[q] = v;
      }
    }
    __syncthreads();
    T* src = sm + L.xa;
    T* dst = sm + L.xb;
    for (int q = tid; q < own; q += NTK) {
      const int r = q / n1, b = q - r * n1;
      const int i0 = r0 + r;
      T pv = T(0);
      if (sm[L.id + q] != T(0)) {
        auto ce = [&](int I, int J) -> T { return ew[(wrapi(I - cr0 + 1, cn0)) * cn1 + J]; };
        auto col = [&](int J) -> T {
          if (!L.coarsen[0]) return ce(i0, J);
          return baseline::prolong_axis<T>(i0, cn0, A.periodic[0], [&](int I) { return ce(I, J); });
        };
        pv = L.coarsen[1] ? baseline::prolong_axis<T>(b, cn1, A.periodic[1], col) : col(b);
      }
      src[(CL_H + r) * n1 + b] = src[(CL_H + r) * n1 + b] + pv;
    }
    cl.sync();
    cl_halo<T>(cl, sm, L.xa, rows, n1, CL_H);
    __syncthreads();
    for (int hs = 0; hs < 2 * A.sweeps; ++hs) {
      const int colour = 1 - (hs & 1);
      for (int q = tid; q < own; q += NTK) {
        const int r = q / n1, b = q - r * n1;
        const int k2 = (CL_H + r) * n1 + b;
        T v = src[k2];
        const T idg = sm[L.id + q];
        if (((r0 + r + b + par_base) & 1) == colour && idg != T(0)) {
          const int sl = slot[q];
          const T* cf = sl == -1 ? sm + L.us : (sl >= 0 ? sm + L.cf + sl : L.coef + static_cast<int64_t>(r0) * n1 + q);
          const int cs = sl == -1 ? 1 : (sl >= 0 ? L.nslot : static_cast<int>(nc));
          v = v + (sm[L.g + q] - cl_k<T>(src, n1, CL_H + r, b, cf, cs)) * idg;
        }
        dst[k2] = v;
      }
      cl.sync();
      cl_halo<T>(cl, sm, static_cast<int>(dst - sm), rows, n1, CL_H);
      __syncthreads();
      T* t = src;
      src = dst;
      dst = t;
    }
    if (src != sm + L.xa) {
      for (int q = tid; q < (rows + 2 * CL_H) * n1; q += NTK) sm[L.xa + q] = src[q];
      __syncthreads();
    }
    if (k == 0) {
      const Lv lv{L.n0, L.n1};
      T* yo = A.y_out + static_cast<int64_t>(env) * cells_of(lv) + static_cast<int64_t>(r0) * n1;
      for (int q = tid; q < own; q += NTK) yo[q] = sm[L.xa + CL_H * n1 + q];
    }
  }
  cl.sync();   // no block may exit while another still reads its shared memory
#endif
}

}  // namespace fluidcraft::step2d::fused
