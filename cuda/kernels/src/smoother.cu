// Kernel B, red-black Gauss-Seidel smoother with temporal blocking.
//
// Two movers, which give the same bits (the per-point arithmetic is in
// fluidcraft/kernels/rbgs.cuh): the tile mover described here and the pack mover further
// below, which keeps every cell in the registers of one thread.
//
// Tile mover: one thread block per tile. The block loads the tile and a halo of
// width H into shared memory, computes 1/diag once per cell, runs every
// half-sweep there (the valid window shrinks by one cell per half-sweep), and
// writes the tile back, so S sweeps cost one read of x, g, mu and one write of
// x instead of 2S of each.
//
// Forward:  H = 2S. Each half-sweep updates the cells of one colour in place;
//           a cell of one colour reads only cells of the other colour, which
//           requires even sizes in every direction (as the multigrid does).
// Adjoint:  the transposed half-sweeps in reverse order. For the half-sweep of
//           colour c, t = lambda / diag on colour c and 0 elsewhere,
//           gbar += t and lambda <- lambda - A t; since the neighbours of a
//           colour-c cell have the other colour, lambda - A t is exactly 0 on
//           colour c and lambda - (A t) with t taken from the neighbours on the
//           other colour. H = 2S + 1, because 1/diag of a cell needs the
//           weights one cell beyond it.
// Threads: 256 per block, spread over the cells of the active colour in the
// window. The half-sweep loop is unrolled through a template, so every window
// size is a compile-time constant and the index arithmetic has no division.
// The arithmetic is in fluidcraft/kernels/rbgs.cuh.

#include <cstdint>
#include <type_traits>

#include "fluidcraft/kernels/grid.cuh"
#include "fluidcraft/kernels/launch.h"
#include "fluidcraft/kernels/pack.cuh"
#include "fluidcraft/kernels/rbgs.cuh"

namespace fluidcraft::kernels {
namespace {

constexpr int kRbgsX = 32;
constexpr int kRbgsY = 8;
constexpr int kRbgsThreads = kRbgsX * kRbgsY;

// Tile of one block: interior B(d) and region R(d) = B(d) + 2 HALO, row-major.
// float64 halves the 2D tile so that four arrays of the region stay near 64 KB.
template <typename T, int N, int HALO>
struct Tile {
  __host__ __device__ static constexpr int B(int d) {
    return N == 2 ? (d == 0 ? 32 : (sizeof(T) == 8 ? 32 : 64)) : (d == N - 1 ? 8 : 4);
  }
  __host__ __device__ static constexpr int R(int d) { return B(d) + 2 * HALO; }
  __host__ __device__ static constexpr int RS(int d) {
    int s = 1;
    for (int k = N - 1; k > d; --k) s *= R(k);
    return s;
  }
  __host__ __device__ static constexpr int cells() {
    int c = 1;
    for (int k = 0; k < N; ++k) c *= R(k);
    return c;
  }
  __host__ __device__ static constexpr int interior() {
    int c = 1;
    for (int k = 0; k < N; ++k) c *= B(k);
    return c;
  }
  // rows (all directions but the last) of the window [w, R - w)
  __host__ __device__ static constexpr int window_rows(int w) {
    int c = 1;
    for (int k = 0; k < N - 1; ++k) c *= R(k) - 2 * w;
    return c;
  }
};

template <typename T, int N>
struct RbgsArgs {
  const T* x;  // forward: initial guess; adjoint: cotangent w of the result
  const T* g;  // forward only
  const T* mu[N];
  int64_t ex, eg, emu[N];
  T* out0;  // forward: x after the sweeps; adjoint: xbar
  T* out1;  // adjoint: gbar
  RbgsCoeffs<T> k;
  int tiles[N];  // tiles per direction
  int64_t tiles_per_env;
};

__host__ __device__ inline int mod(int64_t j, int n) {
  const int64_t r = j % n;
  return static_cast<int>(r < 0 ? r + n : r);
}

template <typename T, int N, int HALO>
__device__ __forceinline__ void weights_at(const T* m, int ri, T (&mu)[N], T (&mup)[N]) {
  using Tl = Tile<T, N, HALO>;
#pragma unroll
  for (int d = 0; d < N; ++d) {
    mu[d] = m[d * Tl::cells() + ri];
    mup[d] = m[d * Tl::cells() + ri + Tl::RS(d)];
  }
}

template <typename T, int N, int HALO>
__device__ __forceinline__ void neighbours_at(const T* f, int ri, T (&fp)[N], T (&fm)[N]) {
  using Tl = Tile<T, N, HALO>;
#pragma unroll
  for (int d = 0; d < N; ++d) {
    fp[d] = f[ri + Tl::RS(d)];
    fm[d] = f[ri - Tl::RS(d)];
  }
}

// Tile origin of block `block` (row-major over the tiles of one environment).
template <typename T, int N, int HALO>
__device__ __forceinline__ void tile_origin(const RbgsArgs<T, N>& a, int (&origin)[N]) {
  using Tl = Tile<T, N, HALO>;
  int64_t tile = blockIdx.x % a.tiles_per_env;
#pragma unroll
  for (int d = N - 1; d >= 0; --d) {
    origin[d] = static_cast<int>(tile % a.tiles[d]) * Tl::B(d);
    tile /= a.tiles[d];
  }
}

// Offsets (inside one environment) of the region's periodic images along each
// direction: offs[d * kMaxRegion + r] for r < R(d). Computed once per tile, so
// the loads need no modulo (a 64-bit modulo per cell and array made the region
// loads cost more than the sweeps).
constexpr int kMaxRegion = 128;

template <typename T, int N, int HALO>
__device__ __forceinline__ void region_offsets(const Extent<N>& x, const int (&origin)[N],
                                               int* offs) {
  using Tl = Tile<T, N, HALO>;
  const int t = threadIdx.y * blockDim.x + threadIdx.x;
#pragma unroll
  for (int d = 0; d < N; ++d) {
    static_assert(Tl::R(0) <= kMaxRegion && Tl::R(N - 1) <= kMaxRegion, "region too large");
    for (int r = t; r < Tl::R(d); r += kRbgsThreads)
      offs[d * kMaxRegion + r] =
          mod(static_cast<int64_t>(origin[d]) - HALO + r, x.n[d]) * static_cast<int>(x.stride[d]);
  }
}

// Load K arrays over the region (periodic): dst[k][r] = src[k][offset of r].
// Each thread issues the loads of kLoadChunk cells (K arrays each) before it
// stores the first value, so one DRAM latency covers kLoadChunk * K loads; a
// loop that stores right after each load waits once per cell (the compiler
// does not move the loads ahead of the stores by itself).
constexpr int kLoadChunk = 4;

template <typename T, int N, int HALO, int K>
__device__ __forceinline__ void load_region(const T* const (&src)[K], T* const (&dst)[K],
                                            const int* offs) {
  using Tl = Tile<T, N, HALO>;
  constexpr int iters = (Tl::cells() + kRbgsThreads - 1) / kRbgsThreads;
  const int t = threadIdx.y * blockDim.x + threadIdx.x;
#pragma unroll
  for (int i0 = 0; i0 < iters; i0 += kLoadChunk) {
    T v[kLoadChunk][K];
#pragma unroll
    for (int c = 0; c < kLoadChunk; ++c) {
      const int r = t + (i0 + c) * kRbgsThreads;
      const int rr = (i0 + c < iters && r < Tl::cells()) ? r : 0;  // a valid cell either way
      int off = 0;
#pragma unroll
      for (int d = 0; d < N; ++d) off += offs[d * kMaxRegion + (rr / Tl::RS(d)) % Tl::R(d)];
#pragma unroll
      for (int k = 0; k < K; ++k) v[c][k] = load(src[k] + off);
    }
#pragma unroll
    for (int c = 0; c < kLoadChunk; ++c) {
      const int r = t + (i0 + c) * kRbgsThreads;
      if (i0 + c < iters && r < Tl::cells()) {
#pragma unroll
        for (int k = 0; k < K; ++k) dst[k][r] = v[c][k];
      }
    }
  }
}

// 1/diag on every region cell that has its upper faces in the region.
template <typename T, int N, int HALO>
__device__ __forceinline__ void inverse_diagonal(const T* ms, const RbgsCoeffs<T>& k, T* rd) {
  using Tl = Tile<T, N, HALO>;
  const int t = threadIdx.y * blockDim.x + threadIdx.x;
  for (int r = t; r < Tl::cells(); r += kRbgsThreads) {
    bool inside = true;
#pragma unroll
    for (int d = 0; d < N; ++d) inside = inside && (r / Tl::RS(d)) % Tl::R(d) < Tl::R(d) - 1;
    if (!inside) continue;
    T mu[N], mup[N];
    weights_at<T, N, HALO>(ms, r, mu, mup);
    rd[r] = rbgs_inverse_diagonal<T, N>(mu, mup, k);
  }
}

// Calls body(ri) for the cells of colour `color` (parity of base + index sum)
// in the window [w, R - w) of every direction. The window is a compile-time
// constant, so the flat thread index splits into row and column with
// constant divisors, and every lane has a cell: the window's rows have an even
// length, so each row holds exactly half its cells in either colour.
template <typename T, int N, int HALO, int W, typename Body>
__device__ __forceinline__ void for_each_colour_cell(int base, int color, Body&& body) {
  using Tl = Tile<T, N, HALO>;
  constexpr int L = N - 1;
  constexpr int half = (Tl::R(L) - 2 * W) / 2;
  constexpr int rows = Tl::window_rows(W);
  static_assert((Tl::R(L) - 2 * W) % 2 == 0, "window rows must have an even length");
  const int t = threadIdx.y * blockDim.x + threadIdx.x;
  for (int k = t; k < rows * half; k += kRbgsThreads) {
    const int row = k / half;
    const int j = k - row * half;
    int rest = row, ri = 0, psum = base;
#pragma unroll
    for (int d = L - 1; d >= 0; --d) {
      const int w = Tl::R(d) - 2 * W;
      const int rd = W + rest % w;
      rest /= w;
      ri += rd * Tl::RS(d);
      psum += rd;
    }
    body(ri + W + ((color - psum - W) & 1) + 2 * j);
  }
}

template <typename T, int N, int HALO, int L>
struct HalfSweep {
  // forward half-sweep l = L of colour `color` (window [L, R - L))
  __device__ __forceinline__ static void forward(T* xs, const T* gs, const T* rd, const T* ms,
                                                 const RbgsCoeffs<T>& k, int base, int color) {
    for_each_colour_cell<T, N, HALO, L>(base, color, [&](int ri) {
      T mu[N], mup[N], xp[N], xm[N];
      weights_at<T, N, HALO>(ms, ri, mu, mup);
      neighbours_at<T, N, HALO>(xs, ri, xp, xm);
      const T xc = xs[ri];
      xs[ri] = rbgs_update<T>(xc, gs[ri], rbgs_apply<T, N>(xc, xp, xm, mu, mup, k), rd[ri]);
    });
  }
  // adjoint step j = L of the half-sweep of colour `color` (windows [L + 1, R - L - 1))
  __device__ __forceinline__ static void adjoint(T* lam, T* gb, const T* rd, const T* ms,
                                                 const RbgsCoeffs<T>& k, int base, int color) {
    for_each_colour_cell<T, N, HALO, L + 1>(base, color ^ 1, [&](int ri) {
      T mu[N], mup[N], tp[N], tm[N];
      weights_at<T, N, HALO>(ms, ri, mu, mup);
      using Tl = Tile<T, N, HALO>;
#pragma unroll
      for (int d = 0; d < N; ++d) {
        tp[d] = lam[ri + Tl::RS(d)] * rd[ri + Tl::RS(d)];
        tm[d] = lam[ri - Tl::RS(d)] * rd[ri - Tl::RS(d)];
      }
      lam[ri] = lam[ri] - rbgs_apply_to_neighbours<T, N>(tp, tm, mu, mup, k);
    });
    __syncthreads();
    for_each_colour_cell<T, N, HALO, L + 1>(base, color, [&](int ri) {
      gb[ri] = gb[ri] + lam[ri] * rd[ri];
      lam[ri] = T(0);
    });
  }
};

// The 2S half-sweeps (or their adjoints), unrolled at compile time: L = 1 .. LAST.
template <typename T, int N, int HALO, int L, int LAST>
struct Sweeps {
  __device__ __forceinline__ static void forward(T* xs, const T* gs, const T* rd, const T* ms,
                                                 const RbgsCoeffs<T>& k, int base, bool red_first) {
    if constexpr (L <= LAST) {
      const int color = ((L - 1) & 1) ^ (red_first ? 0 : 1);
      HalfSweep<T, N, HALO, L>::forward(xs, gs, rd, ms, k, base, color);
      __syncthreads();
      Sweeps<T, N, HALO, L + 1, LAST>::forward(xs, gs, rd, ms, k, base, red_first);
    }
  }
  __device__ __forceinline__ static void adjoint(T* lam, T* gb, const T* rd, const T* ms,
                                                 const RbgsCoeffs<T>& k, int base, bool red_first) {
    if constexpr (L <= LAST) {
      // step L undoes the forward half-sweep LAST - L + 1
      const int color = ((LAST - L) & 1) ^ (red_first ? 0 : 1);
      HalfSweep<T, N, HALO, L>::adjoint(lam, gb, rd, ms, k, base, color);
      __syncthreads();
      Sweeps<T, N, HALO, L + 1, LAST>::adjoint(lam, gb, rd, ms, k, base, red_first);
    }
  }
};

// Write the tile interior of the region array f_s to f (cells beyond the grid
// are periodic images and are skipped).
template <typename T, int N, int HALO>
__device__ __forceinline__ void store_interior(const T* f_s, const Extent<N>& x,
                                               const int (&origin)[N], T* f) {
  using Tl = Tile<T, N, HALO>;
  const int t = threadIdx.y * blockDim.x + threadIdx.x;
  for (int q = t; q < Tl::interior(); q += kRbgsThreads) {
    int ri = 0, rest = q;
    int64_t off = 0;
    bool inside = true;
#pragma unroll
    for (int d = N - 1; d >= 0; --d) {
      const int id = rest % Tl::B(d);
      rest /= Tl::B(d);
      const int gi = origin[d] + id;
      inside = inside && gi < x.n[d];
      ri += (id + HALO) * Tl::RS(d);
      off += static_cast<int64_t>(gi) * x.stride[d];
    }
    if (inside) f[off] = f_s[ri];
  }
}

template <typename T, int N, int S>
__global__ void __launch_bounds__(kRbgsThreads)
rbgs_forward_kernel(const RbgsArgs<T, N> a, const Extent<N> x, const bool red_first) {
  constexpr int H = 2 * S;
  using Tl = Tile<T, N, H>;
  extern __shared__ __align__(16) unsigned char smem[];
  T* xs = reinterpret_cast<T*>(smem);
  T* gs = xs + Tl::cells();
  T* rd = gs + Tl::cells();
  T* ms = rd + Tl::cells();

  __shared__ int offs[N * kMaxRegion];
  const int64_t env = blockIdx.x / a.tiles_per_env;
  int origin[N];
  tile_origin<T, N, H>(a, origin);
  region_offsets<T, N, H>(x, origin, offs);
  __syncthreads();
  const T* src[2 + N];
  T* dst[2 + N];
  src[0] = a.x + env * a.ex;
  dst[0] = xs;
  src[1] = a.g + env * a.eg;
  dst[1] = gs;
#pragma unroll
  for (int d = 0; d < N; ++d) {
    src[2 + d] = a.mu[d] + env * a.emu[d];
    dst[2 + d] = ms + d * Tl::cells();
  }
  load_region<T, N, H, 2 + N>(src, dst, offs);
  __syncthreads();
  inverse_diagonal<T, N, H>(ms, a.k, rd);
  __syncthreads();

  int base = 0;  // parity of the global index sum of region cell 0
#pragma unroll
  for (int d = 0; d < N; ++d) base += origin[d] - H;
  Sweeps<T, N, H, 1, 2 * S>::forward(xs, gs, rd, ms, a.k, base, red_first);

  store_interior<T, N, H>(xs, x, origin, a.out0 + env * x.cells);
}

template <typename T, int N, int S>
__global__ void __launch_bounds__(kRbgsThreads)
rbgs_adjoint_kernel(const RbgsArgs<T, N> a, const Extent<N> x, const bool red_first) {
  constexpr int H = 2 * S + 1;
  using Tl = Tile<T, N, H>;
  extern __shared__ __align__(16) unsigned char smem[];
  T* lam = reinterpret_cast<T*>(smem);
  T* gb = lam + Tl::cells();
  T* rd = gb + Tl::cells();
  T* ms = rd + Tl::cells();

  __shared__ int offs[N * kMaxRegion];
  const int64_t env = blockIdx.x / a.tiles_per_env;
  int origin[N];
  tile_origin<T, N, H>(a, origin);
  region_offsets<T, N, H>(x, origin, offs);
  __syncthreads();
  const T* src[1 + N];
  T* dst[1 + N];
  src[0] = a.x + env * a.ex;
  dst[0] = lam;
#pragma unroll
  for (int d = 0; d < N; ++d) {
    src[1 + d] = a.mu[d] + env * a.emu[d];
    dst[1 + d] = ms + d * Tl::cells();
  }
  load_region<T, N, H, 1 + N>(src, dst, offs);
  const int t = threadIdx.y * blockDim.x + threadIdx.x;
  for (int r = t; r < Tl::cells(); r += kRbgsThreads) gb[r] = T(0);
  __syncthreads();
  inverse_diagonal<T, N, H>(ms, a.k, rd);
  __syncthreads();

  int base = 0;
#pragma unroll
  for (int d = 0; d < N; ++d) base += origin[d] - H;
  Sweeps<T, N, H, 1, 2 * S>::adjoint(lam, gb, rd, ms, a.k, base, red_first);

  store_interior<T, N, H>(lam, x, origin, a.out0 + env * x.cells);
  store_interior<T, N, H>(gb, x, origin, a.out1 + env * x.cells);
}

// ---- arguments shared by the movers -----------------------------------------

template <typename T, int N, bool ADJ>
RbgsArgs<T, N> make_args(const Extent<N>& x, const void* const* in, const int64_t* in_envs,
                         void* const* out, double h) {
  RbgsArgs<T, N> a{};
  int k = 0;
  a.x = static_cast<const T*>(in[k]);
  a.ex = env_stride(in_envs[k], x.cells);
  ++k;
  if (!ADJ) {
    a.g = static_cast<const T*>(in[k]);
    a.eg = env_stride(in_envs[k], x.cells);
    ++k;
  }
  for (int d = 0; d < N; ++d, ++k) {
    a.mu[d] = static_cast<const T*>(in[k]);
    a.emu[d] = env_stride(in_envs[k], x.cells);
  }
  a.out0 = static_cast<T*>(out[0]);
  a.out1 = ADJ ? static_cast<T*>(out[1]) : nullptr;
  a.k = RbgsCoeffs<T>{static_cast<T>(1.0 / (h * h)), static_cast<T>(2.0 * N / (h * h))};
  return a;
}

template <typename T, int N, int S, bool ADJ>
cudaError_t launch_tile(const Shape& s, const Extent<N>& x, RbgsArgs<T, N> a, bool red_first,
                        cudaStream_t stream) {
  constexpr int H = ADJ ? 2 * S + 1 : 2 * S;
  using Tl = Tile<T, N, H>;
  a.tiles_per_env = 1;
  for (int d = 0; d < N; ++d) {
    a.tiles[d] = (x.n[d] + Tl::B(d) - 1) / Tl::B(d);
    a.tiles_per_env *= a.tiles[d];
  }
  // Dynamic shared memory: the 3 + N region arrays; static: the offset table.
  // Above 48 KB in total the kernel needs the opt-in attribute; it is set on
  // every launch (for the current device), which costs no device work.
  constexpr size_t smem = static_cast<size_t>(3 + N) * Tl::cells() * sizeof(T);
  constexpr size_t static_smem = static_cast<size_t>(N) * kMaxRegion * sizeof(int);
  auto kernel = ADJ ? rbgs_adjoint_kernel<T, N, S> : rbgs_forward_kernel<T, N, S>;
  int device = 0, limit = 0;
  cudaGetDevice(&device);
  cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  if (smem + static_smem > static_cast<size_t>(limit)) return cudaErrorInvalidConfiguration;
  if (cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             static_cast<int>(smem));
      err != cudaSuccess)
    return err;
  const int64_t blocks = s.envs * a.tiles_per_env;
  if (blocks > 2147483647LL) return cudaErrorInvalidConfiguration;
  kernel<<<static_cast<unsigned>(blocks), dim3(kRbgsX, kRbgsY), smem, stream>>>(a, x, red_first);
  return cudaGetLastError();
}

// ---- pack mover -------------------------------------------------------------
//
// One thread block per tile, as the tile mover, but every thread owns a fixed
// set of cells for the whole call and keeps their data in registers, so the
// half-sweeps read almost nothing from shared memory.
//
// * A super-slot is 2^(N-1) packs of V cells along the last index (V = 4
//   float32, 2 float64): one pack on each row 2j + b, b in {0, 1}^(N-1), of a
//   2 x .. x 2 block of region rows. The region origin has an even index sum,
//   so the colour of every cell of a super-slot is a compile-time constant
//   and every register index below is one. A thread holds M super-slots
//   (usually one): x (adjoint: lambda and gbar), g, 1/diag and the face
//   weights of its cells, loaded once per call straight from global memory as
//   16-byte packs, plus the weights one row and one value beyond its packs.
// * Neighbours inside a super-slot are registers. The other neighbours cross
//   shared memory, which holds only x (adjoint: t = lambda / diag) split by
//   colour: value u of colour c of pack q of region row r sits at
//   c * SPLIT + (r Q + q) C + u (C = V / 2), so the threads of a warp, which
//   own consecutive packs, read and write contiguous words. After a half-sweep
//   a thread writes the colour it updated; before one it reads the other
//   colour of the rows next to its super-slot and one value of each next pack.
//   One barrier per half-sweep.
// * Every half-sweep updates all cells of the region but those on its border
//   rows, and the end cells of a row are updated from the wrong neighbour
//   (the next row's value): wrong values spread one cell per half-sweep, so a
//   halo of 2S cells (2S rounded up to whole packs along the last index)
//   keeps the interior exact. The adjoint needs no extra cell, since 1/diag
//   of every region cell is computed from weights loaded one row and one
//   value beyond the region. The per-point arithmetic is that of the tile
//   mover (fluidcraft/kernels/rbgs.cuh), so the two give the same bits.

template <typename T, int N, int S>
__host__ __device__ constexpr bool pack_supported() {
  // the registers of a 3D super-slot grow with the region
  return N == 2 || (sizeof(T) == 4 ? S <= 3 : S <= 2);
}

// Interior of a pack-mover tile along index d. Variant 0 is the default;
// variants 1 and 2 are tuning alternatives (2D only).
template <typename T, int N, int S, int CFG>
__host__ __device__ constexpr int pack_interior(int d) {
  if (N == 3) return d == N - 1 ? 8 : (S == 1 ? 8 : 4);
  if (sizeof(T) == 4) return CFG == 1 ? 64 : (CFG == 2 ? 32 : (d == 0 ? 32 : 64));
  return CFG == 1 ? (d == 0 ? 32 : 16) : (CFG == 2 ? (d == 0 ? 48 : 32) : 32);
}

template <typename T, int N, int S, int CFG>
struct PackTile {
  static constexpr int V = PackWidth<T>::value;  // cells per pack
  static constexpr int C = V / 2;                // cells of one colour per pack
  static constexpr int L = N - 1;                // the last index
  static constexpr int SUB = 1 << L;             // rows of a super-slot
  static constexpr int H = 2 * S;
  static constexpr int HL = (H + V - 1) / V * V;  // halo along the last index, whole packs
  __host__ __device__ static constexpr int halo(int d) { return d == L ? HL : H; }
  __host__ __device__ static constexpr int B(int d) { return pack_interior<T, N, S, CFG>(d); }
  __host__ __device__ static constexpr int R(int d) { return B(d) + 2 * halo(d); }
  // stride between region rows along row index d < L
  __host__ __device__ static constexpr int RS(int d) {
    int s = 1;
    for (int k = L - 1; k > d; --k) s *= R(k);
    return s;
  }
  __host__ __device__ static constexpr int rows() {
    int c = 1;
    for (int k = 0; k < L; ++k) c *= R(k);
    return c;
  }
  static constexpr int Q = R(L) / V;             // packs per region row
  static constexpr int QC = Q * C;               // values of one colour per region row
  static constexpr int F2 = rows() / SUB * Q;    // super-slots
  static constexpr int M = (F2 + 1023) / 1024;   // super-slots per thread
  static constexpr int THREADS = ((F2 + M - 1) / M + 31) / 32 * 32;
  static constexpr int SPLIT = rows() * QC;      // values of one colour
  static constexpr int FACES = 3 * (SUB / 2);    // face rows per row index d < L
  // b_d of sub-row sigma, its row offset in the super-slot and its parity
  __host__ __device__ static constexpr int b(int sigma, int d) { return (sigma >> (L - 1 - d)) & 1; }
  __host__ __device__ static constexpr int bit(int d) { return 1 << (L - 1 - d); }
  __host__ __device__ static constexpr int sub_offset(int sigma) {
    int o = 0;
    for (int d = 0; d < L; ++d) o += b(sigma, d) * RS(d);
    return o;
  }
  __host__ __device__ static constexpr int parity(int sigma) {
    int p = 0;
    for (int d = 0; d < L; ++d) p ^= b(sigma, d);
    return p;
  }
  // Weights along row index d: the face row b_d + up (0, 1 or 2) of sub-row
  // sigma, at the other bits of sigma.
  __host__ __device__ static constexpr int face(int d, int sigma, int up) {
    int rest = 0, k = 0;
    for (int e = 0; e < L; ++e) {
      if (e == d) continue;
      rest |= b(sigma, e) << k;
      ++k;
    }
    return (b(sigma, d) + up) * (SUB / 2) + rest;
  }
  static_assert(S >= 1 && S <= 4, "1 to 4 sweeps");
  static_assert(R(0) < kMaxRegion && R(L) < kMaxRegion, "region too large for the offset table");
  static_assert(B(L) % V == 0, "the interior must hold whole packs");
  static_assert(F2 <= 1024 * M && THREADS <= 1024, "too many super-slots");
};

template <typename T, int N, int SUB, int FACES, int V>
struct PackSlot {
  T x[SUB][V];            // forward: x; adjoint: lambda
  T g[SUB][V];            // forward: g; adjoint: gbar
  T rd[SUB][V];           // 1 / diag
  T wl[SUB][V + 1];       // weights along the last index: faces 0 .. V of each pack
  T wd[N - 1][FACES][V];  // weights along row index d: see PackTile::face
  unsigned dead;          // bit sigma V + v: cell v of sub-row sigma is dead (rbgs_dead)
};

template <class P, typename T, int N>
using PackSlotOf = PackSlot<T, N, P::SUB, P::FACES, P::V>;

struct PackPos {
  int sb;      // index of the super-slot's first row and its pack in a colour array: (r Q + q) C
  int q;       // pack along the last index
  int j[3];    // the super-slot covers region rows 2 j_d + b_d
  bool valid;
};

__device__ __forceinline__ void store_colour(float* p, const float (&v)[2]) {
  *reinterpret_cast<float2*>(p) = make_float2(v[0], v[1]);
}
__device__ __forceinline__ void store_colour(double* p, const double (&v)[1]) { *p = v[0]; }
__device__ __forceinline__ void load_colour(const float* p, float (&v)[2]) {
  const float2 q = *reinterpret_cast<const float2*>(p);
  v[0] = q.x;
  v[1] = q.y;
}
__device__ __forceinline__ void load_colour(const double* p, double (&v)[1]) { v[0] = *p; }

template <class P>
__device__ __forceinline__ PackPos pack_position(int n) {
  PackPos pos{};
  const int s = static_cast<int>(threadIdx.x) + n * P::THREADS;
  pos.valid = s < P::F2;
  const int ss = pos.valid ? s : 0;
  pos.q = ss % P::Q;
  int rest = ss / P::Q, row = 0;
#pragma unroll
  for (int d = P::L - 1; d >= 0; --d) {
    const int half = P::R(d) / 2;
    pos.j[d] = rest % half;
    rest /= half;
    row += 2 * pos.j[d] * P::RS(d);
  }
  pos.sb = (row * P::Q + pos.q) * P::C;
  return pos;
}

// A sub-row on the region border has neighbours outside the region: it is
// never updated.
template <class P>
__device__ __forceinline__ bool pack_frozen(const PackPos& pos, int sigma) {
  bool f = false;
#pragma unroll
  for (int d = 0; d < P::L; ++d)
    f = f || (P::b(sigma, d) == 0 ? pos.j[d] == 0 : pos.j[d] == P::R(d) / 2 - 1);
  return f;
}

// The environment and tile origin of tile `index` (row-major over the tiles of
// every environment), in 32-bit arithmetic (the launcher keeps the tile count
// below 2^31; a 64-bit division is a subroutine call).
template <class P, typename T, int N>
__device__ __forceinline__ unsigned pack_tile_origin(const RbgsArgs<T, N>& a, unsigned index,
                                                     int (&origin)[N]) {
  const unsigned per_env = static_cast<unsigned>(a.tiles_per_env);
  const unsigned env = index / per_env;
  unsigned tile = index - env * per_env;
#pragma unroll
  for (int d = N - 1; d >= 0; --d) {
    const unsigned t = static_cast<unsigned>(a.tiles[d]);
    const unsigned q = tile / t;
    origin[d] = static_cast<int>(tile - q * t) * P::B(d);
    tile = q;
  }
  return env;
}

// offs[d * kMaxRegion + r] for r <= R(d): the offset inside one environment of
// region index r along d (periodic), one entry beyond the region.
template <class P, int N>
__device__ __forceinline__ void pack_region_offsets(const Extent<N>& x, const int (&origin)[N],
                                                    int* offs) {
#pragma unroll
  for (int d = 0; d < N; ++d)
    for (int r = threadIdx.x; r <= P::R(d); r += P::THREADS) {
      int j = (origin[d] - P::halo(d) + r) % x.n[d];
      j = j < 0 ? j + x.n[d] : j;
      offs[d * kMaxRegion + r] = j * static_cast<int>(x.stride[d]);
    }
}

template <class P, typename T, int N, class Slot>
__device__ __forceinline__ void pack_weights(const Slot& st, int sigma, int v, T (&mu)[N],
                                             T (&mup)[N]) {
#pragma unroll
  for (int d = 0; d < P::L; ++d) {
    mu[d] = st.wd[d][P::face(d, sigma, 0)][v];
    mup[d] = st.wd[d][P::face(d, sigma, 1)][v];
  }
  mu[P::L] = st.wl[sigma][v];
  mup[P::L] = st.wl[sigma][v + 1];
}

template <typename T, int V>
__device__ __forceinline__ void copy_pack(T (&dst)[V], const Pack<T, V>& p) {
#pragma unroll
  for (int v = 0; v < V; ++v) dst[v] = p.v[v];
}

// Load a super-slot's data (every load issued before any arithmetic) and compute 1/diag.
template <class P, typename T, int N, bool ADJ, class Slot>
__device__ __forceinline__ void pack_load(Slot& st, const PackPos& pos, const RbgsArgs<T, N>& a,
                                          int64_t env, const int* offs) {
  constexpr int V = P::V, L = P::L;
  const T* xg = a.x + env * a.ex;
  const T* gg = ADJ ? a.x : a.g + env * a.eg;
  const T* mg[N];
#pragma unroll
  for (int d = 0; d < N; ++d) mg[d] = a.mu[d] + env * a.emu[d];
  const int col = offs[L * kMaxRegion + V * pos.q];
  const int col_next = offs[L * kMaxRegion + V * pos.q + V];
#pragma unroll
  for (int sigma = 0; sigma < P::SUB; ++sigma) {
    int row = 0;
#pragma unroll
    for (int d = 0; d < L; ++d) row += offs[d * kMaxRegion + 2 * pos.j[d] + P::b(sigma, d)];
    copy_pack<T, V>(st.x[sigma], load_pack(xg + row + col));
    if constexpr (!ADJ) copy_pack<T, V>(st.g[sigma], load_pack(gg + row + col));
    const Pack<T, V> w = load_pack(mg[L] + row + col);
#pragma unroll
    for (int v = 0; v < V; ++v) st.wl[sigma][v] = w.v[v];
    st.wl[sigma][V] = load(mg[L] + row + col_next);
#pragma unroll
    for (int d = 0; d < L; ++d) {
      copy_pack<T, V>(st.wd[d][P::face(d, sigma, 0)], load_pack(mg[d] + row + col));
      if (P::b(sigma, d) == 1) {  // the upper face row 2 j_d + 2
        const int shifted = row - offs[d * kMaxRegion + 2 * pos.j[d] + 1] +
                            offs[d * kMaxRegion + 2 * pos.j[d] + 2];
        copy_pack<T, V>(st.wd[d][P::face(d, sigma, 1)], load_pack(mg[d] + shifted + col));
      }
    }
  }
  st.dead = 0u;
#pragma unroll
  for (int sigma = 0; sigma < P::SUB; ++sigma) {
#pragma unroll
    for (int v = 0; v < V; ++v) {
      T mu[N], mup[N];
      pack_weights<P, T, N>(st, sigma, v, mu, mup);
      const bool dead = rbgs_dead<T, N>(mu, mup);
      st.dead |= dead ? 1u << (sigma * V + v) : 0u;
      st.rd[sigma][v] = rbgs_inverse_diagonal<T, N>(mu, mup, dead, a.k);
      if constexpr (ADJ) st.g[sigma][v] = T(0);
    }
  }
}

// Write colour c of every sub-row of a super-slot to its colour array.
template <class P, typename T, int c, class Slot>
__device__ __forceinline__ void pack_publish(const Slot& st, const PackPos& pos, T* xs) {
#pragma unroll
  for (int sigma = 0; sigma < P::SUB; ++sigma) {
    const int p = c ^ P::parity(sigma);
    T vals[P::C];
#pragma unroll
    for (int u = 0; u < P::C; ++u) vals[u] = st.x[sigma][p + 2 * u];
    store_colour(xs + c * P::SPLIT + pos.sb + P::sub_offset(sigma) * P::QC, vals);
  }
}

// Forward half-sweep of colour c over the super-slots of one thread.
template <class P, typename T, int N, int c, class Slot>
__device__ __forceinline__ void pack_forward_half(Slot (&st)[P::M], const PackPos (&pos)[P::M],
                                                  T* xs, const RbgsCoeffs<T>& k) {
  constexpr int V = P::V, C = P::C, L = P::L;
  const T* other = xs + (1 - c) * P::SPLIT;
  T* mine = xs + c * P::SPLIT;
#pragma unroll
  for (int n = 0; n < P::M; ++n) {
    if (!pos[n].valid) continue;
#pragma unroll
    for (int sigma = 0; sigma < P::SUB; ++sigma) {
      if (pack_frozen<P>(pos[n], sigma)) continue;
      const int p = c ^ P::parity(sigma);
      const int base = pos[n].sb + P::sub_offset(sigma) * P::QC;
      T beside[L][C];  // the other colour of the row next to the super-slot along d
#pragma unroll
      for (int d = 0; d < L; ++d)
        load_colour(other + base + (P::b(sigma, d) == 0 ? -1 : 1) * P::RS(d) * P::QC, beside[d]);
      const T side = p == 0 ? other[base - 1] : other[base + C];  // the next pack's neighbour
#pragma unroll
      for (int u = 0; u < C; ++u) {
        const int v = p + 2 * u;
        T mu[N], mup[N], xp[N], xm[N];
        pack_weights<P, T, N>(st[n], sigma, v, mu, mup);
#pragma unroll
        for (int d = 0; d < L; ++d) {
          if (P::b(sigma, d) == 0) {
            xp[d] = st[n].x[sigma + P::bit(d)][v];
            xm[d] = beside[d][u];
          } else {
            xm[d] = st[n].x[sigma - P::bit(d)][v];
            xp[d] = beside[d][u];
          }
        }
        xm[L] = v > 0 ? st[n].x[sigma][v > 0 ? v - 1 : 0] : side;
        xp[L] = v < V - 1 ? st[n].x[sigma][v < V - 1 ? v + 1 : 0] : side;
        const T xc = st[n].x[sigma][v];
        const bool dead = (st[n].dead >> (sigma * V + v)) & 1u;
        st[n].x[sigma][v] = rbgs_update<T>(xc, st[n].g[sigma][v],
                                           rbgs_apply<T, N>(xc, xp, xm, mu, mup, dead, k),
                                           st[n].rd[sigma][v]);
      }
      T vals[C];
#pragma unroll
      for (int u = 0; u < C; ++u) vals[u] = st[n].x[sigma][p + 2 * u];
      store_colour(mine + base, vals);
    }
  }
}

// Adjoint step of the half-sweep of colour c: t = lambda / diag, gbar += t and
// lambda = 0 on colour c, then lambda -= A t on the other colour.
template <class P, typename T, int N, int c, class Slot>
__device__ __forceinline__ void pack_adjoint_step(Slot (&st)[P::M], const PackPos (&pos)[P::M],
                                                  T* xs, const RbgsCoeffs<T>& k) {
  constexpr int V = P::V, C = P::C, L = P::L;
  T* tc = xs + c * P::SPLIT;
  T tr[P::M][P::SUB][C];
#pragma unroll
  for (int n = 0; n < P::M; ++n) {
    if (!pos[n].valid) continue;
#pragma unroll
    for (int sigma = 0; sigma < P::SUB; ++sigma) {
      const int p = c ^ P::parity(sigma);
#pragma unroll
      for (int u = 0; u < C; ++u) {
        const int v = p + 2 * u;
        const T t = st[n].x[sigma][v] * st[n].rd[sigma][v];
        st[n].g[sigma][v] = st[n].g[sigma][v] + t;
        st[n].x[sigma][v] = T(0);
        tr[n][sigma][u] = t;
      }
      store_colour(tc + pos[n].sb + P::sub_offset(sigma) * P::QC, tr[n][sigma]);
    }
  }
  __syncthreads();
#pragma unroll
  for (int n = 0; n < P::M; ++n) {
    if (!pos[n].valid) continue;
#pragma unroll
    for (int sigma = 0; sigma < P::SUB; ++sigma) {
      if (pack_frozen<P>(pos[n], sigma)) continue;
      const int p = (1 - c) ^ P::parity(sigma);  // positions of the updated colour
      const int base = pos[n].sb + P::sub_offset(sigma) * P::QC;
      T beside[L][C];
#pragma unroll
      for (int d = 0; d < L; ++d)
        load_colour(tc + base + (P::b(sigma, d) == 0 ? -1 : 1) * P::RS(d) * P::QC, beside[d]);
      const T side = p == 0 ? tc[base - 1] : tc[base + C];
#pragma unroll
      for (int u = 0; u < C; ++u) {
        const int v = p + 2 * u;
        T mu[N], mup[N], tp[N], tm[N];
        pack_weights<P, T, N>(st[n], sigma, v, mu, mup);
#pragma unroll
        for (int d = 0; d < L; ++d) {
          if (P::b(sigma, d) == 0) {
            tp[d] = tr[n][sigma + P::bit(d)][u];
            tm[d] = beside[d][u];
          } else {
            tm[d] = tr[n][sigma - P::bit(d)][u];
            tp[d] = beside[d][u];
          }
        }
        if (p == 1) {  // v = 2u + 1: colour c at 2u and 2u + 2
          tm[L] = tr[n][sigma][u];
          tp[L] = u < C - 1 ? tr[n][sigma][u < C - 1 ? u + 1 : 0] : side;
        } else {       // v = 2u: colour c at 2u - 1 and 2u + 1
          tp[L] = tr[n][sigma][u];
          tm[L] = u > 0 ? tr[n][sigma][u > 0 ? u - 1 : 0] : side;
        }
        st[n].x[sigma][v] = st[n].x[sigma][v] - rbgs_apply_to_neighbours<T, N>(tp, tm, mu, mup, k);
      }
    }
  }
}

// The 2S half-sweeps (forward) or adjoint steps, unrolled: l = L0 .. LAST - 1.
template <class P, typename T, int N, bool FLIP, int L0, int LAST>
struct PackSweeps {
  template <class Slot>
  __device__ __forceinline__ static void forward(Slot (&st)[P::M], const PackPos (&pos)[P::M],
                                                 T* xs, const RbgsCoeffs<T>& k) {
    if constexpr (L0 < LAST) {
      constexpr int c = (L0 & 1) ^ (FLIP ? 1 : 0);
      pack_forward_half<P, T, N, c>(st, pos, xs, k);
      __syncthreads();
      PackSweeps<P, T, N, FLIP, L0 + 1, LAST>::forward(st, pos, xs, k);
    }
  }
  template <class Slot>
  __device__ __forceinline__ static void adjoint(Slot (&st)[P::M], const PackPos (&pos)[P::M],
                                                 T* xs, const RbgsCoeffs<T>& k) {
    if constexpr (L0 < LAST) {
      // step l undoes forward half-sweep LAST - 1 - l
      constexpr int c = ((LAST - 1 - L0) & 1) ^ (FLIP ? 1 : 0);
      pack_adjoint_step<P, T, N, c>(st, pos, xs, k);
      PackSweeps<P, T, N, FLIP, L0 + 1, LAST>::adjoint(st, pos, xs, k);
    }
  }
};

// Write the super-slots' cells in the tile interior (periodic images and
// cells beyond the grid are skipped).
template <class P, typename T, int N, bool ADJ, class Slot>
__device__ __forceinline__ void pack_store(const Slot (&st)[P::M], const PackPos (&pos)[P::M],
                                           const int (&origin)[N], const Extent<N>& x,
                                           const RbgsArgs<T, N>& a, int64_t env) {
  constexpr int V = P::V, L = P::L;
#pragma unroll
  for (int n = 0; n < P::M; ++n) {
    if (!pos[n].valid) continue;
    const int colr = V * pos[n].q;
    const int gcol = origin[L] + colr - P::HL;
    if (colr < P::HL || colr >= P::HL + P::B(L) || gcol >= x.n[L]) continue;
#pragma unroll
    for (int sigma = 0; sigma < P::SUB; ++sigma) {
      bool inside = true;
      int64_t off = gcol;
#pragma unroll
      for (int d = 0; d < L; ++d) {
        const int i = 2 * pos[n].j[d] + P::b(sigma, d);
        const int gi = origin[d] + i - P::H;
        inside = inside && i >= P::H && i < P::H + P::B(d) && gi < x.n[d];
        off += static_cast<int64_t>(gi) * x.stride[d];
      }
      if (!inside) continue;
      Pack<T, V> out;
#pragma unroll
      for (int v = 0; v < V; ++v) out.v[v] = st[n].x[sigma][v];
      store_pack(a.out0 + env * x.cells + off, out);
      if constexpr (ADJ) {
#pragma unroll
        for (int v = 0; v < V; ++v) out.v[v] = st[n].g[sigma][v];
        store_pack(a.out1 + env * x.cells + off, out);
      }
    }
  }
}

template <typename T, int N, int S, int CFG, bool ADJ, bool FLIP>
__global__ void __launch_bounds__(PackTile<T, N, S, CFG>::THREADS)
rbgs_pack_kernel(const RbgsArgs<T, N> a, const Extent<N> x) {
  using P = PackTile<T, N, S, CFG>;
  extern __shared__ __align__(16) unsigned char smem[];
  T* xs = reinterpret_cast<T*>(smem);  // two colour arrays
  __shared__ int offs[N * kMaxRegion];
  int origin[N];
  const int64_t env = pack_tile_origin<P, T, N>(a, blockIdx.x, origin);
  pack_region_offsets<P, N>(x, origin, offs);
  __syncthreads();
  PackSlotOf<P, T, N> st[P::M];
  PackPos pos[P::M];
#pragma unroll
  for (int n = 0; n < P::M; ++n) {
    pos[n] = pack_position<P>(n);
    if (pos[n].valid) pack_load<P, T, N, ADJ>(st[n], pos[n], a, env, offs);
  }
  if constexpr (!ADJ) {
#pragma unroll
    for (int n = 0; n < P::M; ++n) {
      if (!pos[n].valid) continue;
      pack_publish<P, T, 0>(st[n], pos[n], xs);
      pack_publish<P, T, 1>(st[n], pos[n], xs);
    }
    __syncthreads();
    PackSweeps<P, T, N, FLIP, 0, 2 * S>::forward(st, pos, xs, a.k);
  } else {
    PackSweeps<P, T, N, FLIP, 0, 2 * S>::adjoint(st, pos, xs, a.k);
  }
  pack_store<P, T, N, ADJ>(st, pos, origin, x, a, env);
}

// ---- pipelined pack mover ---------------------------------------------------
//
// The pack mover's block waits for the DRAM latency of its own loads before it
// can start; only other blocks on the SM hide it. The pipelined variant is a
// persistent kernel: each block walks the tiles blockIdx.x, + gridDim.x, ...
// and every thread copies its next super-slot's packs asynchronously
// (cp.async, 16-byte and 4- or 8-byte copies that bypass the registers) into
// its own staging slots in shared memory while it sweeps the current tile.
// Only the thread that issued a copy reads it, so the staging needs no
// barrier; the per-tile offset table is double-buffered and ordered by the
// barrier that precedes the first half-sweep. One super-slot per thread
// (M = 1). Arithmetic, cells and results are those of the pack mover.

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_scalar(float* dst, const float* src) {
  const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_scalar(double* dst, const double* src) {
  const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

// Staging of one thread: packs [k * THREADS + tid], scalars [sigma * THREADS + tid].
template <class P, bool ADJ>
struct PipeStage {
  static constexpr int PACKS = P::SUB * (ADJ ? 2 : 3) + P::L * (P::SUB + P::SUB / 2);
  __host__ __device__ static constexpr size_t colour_bytes(size_t t) {
    return (2 * P::SPLIT * t + 15) / 16 * 16;
  }
  __host__ __device__ static constexpr size_t bytes(size_t t) {
    return colour_bytes(t) + static_cast<size_t>(PACKS) * P::THREADS * 16 +
           static_cast<size_t>(P::SUB) * P::THREADS * t;
  }
};

// Issue the copies of one super-slot (the loads of pack_load, in the same order).
template <class P, typename T, int N, bool ADJ>
__device__ __forceinline__ void pipe_issue(const PackPos& pos, const RbgsArgs<T, N>& a,
                                           int64_t env, const int* offs, Pack<T, P::V>* stage,
                                           T* stage_s) {
  constexpr int V = P::V, L = P::L;
  const int tid = threadIdx.x;
  const T* xg = a.x + env * a.ex;
  const T* gg = ADJ ? a.x : a.g + env * a.eg;
  const T* mg[N];
#pragma unroll
  for (int d = 0; d < N; ++d) mg[d] = a.mu[d] + env * a.emu[d];
  const int col = offs[L * kMaxRegion + V * pos.q];
  const int col_next = offs[L * kMaxRegion + V * pos.q + V];
  int k = 0;
#pragma unroll
  for (int sigma = 0; sigma < P::SUB; ++sigma) {
    int row = 0;
#pragma unroll
    for (int d = 0; d < L; ++d) row += offs[d * kMaxRegion + 2 * pos.j[d] + P::b(sigma, d)];
    cp_async16(&stage[k++ * P::THREADS + tid], xg + row + col);
    if constexpr (!ADJ) cp_async16(&stage[k++ * P::THREADS + tid], gg + row + col);
    cp_async16(&stage[k++ * P::THREADS + tid], mg[L] + row + col);
    cp_async_scalar(&stage_s[sigma * P::THREADS + tid], mg[L] + row + col_next);
#pragma unroll
    for (int d = 0; d < L; ++d) {
      cp_async16(&stage[k++ * P::THREADS + tid], mg[d] + row + col);
      if (P::b(sigma, d) == 1) {
        const int shifted = row - offs[d * kMaxRegion + 2 * pos.j[d] + 1] +
                            offs[d * kMaxRegion + 2 * pos.j[d] + 2];
        cp_async16(&stage[k++ * P::THREADS + tid], mg[d] + shifted + col);
      }
    }
  }
}

// Registers from the staging (after cp.async.wait), then 1/diag and the dead flags.
template <class P, typename T, int N, bool ADJ, class Slot>
__device__ __forceinline__ void pipe_take(Slot& st, const Pack<T, P::V>* stage, const T* stage_s,
                                          const RbgsCoeffs<T>& kc) {
  constexpr int V = P::V, L = P::L;
  const int tid = threadIdx.x;
  int k = 0;
#pragma unroll
  for (int sigma = 0; sigma < P::SUB; ++sigma) {
    copy_pack<T, V>(st.x[sigma], stage[k++ * P::THREADS + tid]);
    if constexpr (!ADJ) copy_pack<T, V>(st.g[sigma], stage[k++ * P::THREADS + tid]);
    const Pack<T, V> w = stage[k++ * P::THREADS + tid];
#pragma unroll
    for (int v = 0; v < V; ++v) st.wl[sigma][v] = w.v[v];
    st.wl[sigma][V] = stage_s[sigma * P::THREADS + tid];
#pragma unroll
    for (int d = 0; d < L; ++d) {
      copy_pack<T, V>(st.wd[d][P::face(d, sigma, 0)], stage[k++ * P::THREADS + tid]);
      if (P::b(sigma, d) == 1) copy_pack<T, V>(st.wd[d][P::face(d, sigma, 1)], stage[k++ * P::THREADS + tid]);
    }
  }
  st.dead = 0u;
#pragma unroll
  for (int sigma = 0; sigma < P::SUB; ++sigma) {
#pragma unroll
    for (int v = 0; v < V; ++v) {
      T mu[N], mup[N];
      pack_weights<P, T, N>(st, sigma, v, mu, mup);
      const bool dead = rbgs_dead<T, N>(mu, mup);
      st.dead |= dead ? 1u << (sigma * V + v) : 0u;
      st.rd[sigma][v] = rbgs_inverse_diagonal<T, N>(mu, mup, dead, kc);
      if constexpr (ADJ) st.g[sigma][v] = T(0);
    }
  }
}

template <typename T, int N, int S, int CFG, bool ADJ, bool FLIP>
__global__ void __launch_bounds__(PackTile<T, N, S, CFG>::THREADS)
rbgs_pipe_kernel(const RbgsArgs<T, N> a, const Extent<N> x, const unsigned tiles) {
  using P = PackTile<T, N, S, CFG>;
  using St = PipeStage<P, ADJ>;
  static_assert(P::M == 1, "the pipelined mover holds one super-slot per thread");
  extern __shared__ __align__(16) unsigned char smem[];
  T* xs = reinterpret_cast<T*>(smem);
  auto* stage = reinterpret_cast<Pack<T, P::V>*>(smem + St::colour_bytes(sizeof(T)));
  T* stage_s = reinterpret_cast<T*>(stage + St::PACKS * P::THREADS);
  __shared__ int offs[2][N * kMaxRegion];
  PackPos pos[1] = {pack_position<P>(0)};
  unsigned tile = blockIdx.x;
  int origin[N];
  int64_t env = pack_tile_origin<P, T, N>(a, tile, origin);
  pack_region_offsets<P, N>(x, origin, offs[0]);
  __syncthreads();
  if (pos[0].valid) pipe_issue<P, T, N, ADJ>(pos[0], a, env, offs[0], stage, stage_s);
  cp_async_commit();
  int buf = 0;
  for (; tile < tiles; tile += gridDim.x) {
    PackSlotOf<P, T, N> st[1];
    cp_async_wait_all();
    if (pos[0].valid) pipe_take<P, T, N, ADJ>(st[0], stage, stage_s, a.k);
    const unsigned next = tile + gridDim.x;
    int next_origin[N] = {};
    int64_t next_env = 0;
    if (next < tiles) {
      next_env = pack_tile_origin<P, T, N>(a, next, next_origin);
      pack_region_offsets<P, N>(x, next_origin, offs[buf ^ 1]);
    }
    if constexpr (!ADJ) {
      if (pos[0].valid) {
        pack_publish<P, T, 0>(st[0], pos[0], xs);
        pack_publish<P, T, 1>(st[0], pos[0], xs);
      }
    }
    // orders the next tile's table, and separates this tile's first writes
    // of the colour arrays from the previous tile's last reads
    __syncthreads();
    if (next < tiles && pos[0].valid)
      pipe_issue<P, T, N, ADJ>(pos[0], a, next_env, offs[buf ^ 1], stage, stage_s);
    cp_async_commit();
    if constexpr (!ADJ) PackSweeps<P, T, N, FLIP, 0, 2 * S>::forward(st, pos, xs, a.k);
    else PackSweeps<P, T, N, FLIP, 0, 2 * S>::adjoint(st, pos, xs, a.k);
    pack_store<P, T, N, ADJ>(st, pos, origin, x, a, env);
#pragma unroll
    for (int d = 0; d < N; ++d) origin[d] = next_origin[d];
    env = next_env;
    buf ^= 1;
  }
}

bool aligned16(const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; }

template <typename T, int N, int S, int CFG, bool ADJ>
cudaError_t launch_pipe(const Shape& s, const Extent<N>& x, RbgsArgs<T, N> a, bool red_first,
                        cudaStream_t stream) {
  if constexpr (!pack_supported<T, N, S>() || (N == 3 && CFG != 0) ||
                PackTile<T, N, S, CFG>::M != 1) {
    return cudaErrorInvalidValue;
  } else {
    using P = PackTile<T, N, S, CFG>;
    a.tiles_per_env = 1;
    for (int d = 0; d < N; ++d) {
      a.tiles[d] = (x.n[d] + P::B(d) - 1) / P::B(d);
      a.tiles_per_env *= a.tiles[d];
    }
    const int64_t tiles = s.envs * a.tiles_per_env;
    if (tiles > 2147483647LL) return cudaErrorInvalidConfiguration;
    auto kernel = red_first ? rbgs_pipe_kernel<T, N, S, CFG, ADJ, false>
                            : rbgs_pipe_kernel<T, N, S, CFG, ADJ, true>;
    cudaFuncAttributes attr{};
    if (cudaError_t err = cudaFuncGetAttributes(&attr, kernel); err != cudaSuccess) return err;
    if (attr.maxThreadsPerBlock < P::THREADS) return cudaErrorInvalidConfiguration;
    const size_t smem = PipeStage<P, ADJ>::bytes(sizeof(T));
    int device = 0, limit = 0, sms = 0, per_sm = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (smem + sizeof(int) * 2 * N * kMaxRegion > static_cast<size_t>(limit))
      return cudaErrorInvalidConfiguration;
    if (cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(smem));
        err != cudaSuccess)
      return err;
    if (cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, P::THREADS, smem);
        err != cudaSuccess)
      return err;
    if (per_sm < 1) return cudaErrorInvalidConfiguration;
    const int64_t blocks = std::min<int64_t>(tiles, static_cast<int64_t>(sms) * per_sm);
    kernel<<<static_cast<unsigned>(blocks), P::THREADS, smem, stream>>>(a, x, static_cast<unsigned>(tiles));
    return cudaGetLastError();
  }
}

template <typename T, int N, int S, int CFG, bool ADJ>
cudaError_t launch_pack(const Shape& s, const Extent<N>& x, RbgsArgs<T, N> a, bool red_first,
                        cudaStream_t stream) {
  if constexpr (!pack_supported<T, N, S>() || (N == 3 && CFG != 0)) {
    return cudaErrorInvalidValue;
  } else {
    using P = PackTile<T, N, S, CFG>;
    a.tiles_per_env = 1;
    for (int d = 0; d < N; ++d) {
      a.tiles[d] = (x.n[d] + P::B(d) - 1) / P::B(d);
      a.tiles_per_env *= a.tiles[d];
    }
    auto kernel = red_first ? rbgs_pack_kernel<T, N, S, CFG, ADJ, false>
                            : rbgs_pack_kernel<T, N, S, CFG, ADJ, true>;
    // A block of THREADS threads must fit in the registers of one SM.
    cudaFuncAttributes attr{};
    if (cudaError_t err = cudaFuncGetAttributes(&attr, kernel); err != cudaSuccess) return err;
    if (attr.maxThreadsPerBlock < P::THREADS) return cudaErrorInvalidConfiguration;
    constexpr size_t smem = 2 * static_cast<size_t>(P::SPLIT) * sizeof(T);
    if (cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(smem));
        err != cudaSuccess)
      return err;
    const int64_t blocks = s.envs * a.tiles_per_env;
    if (blocks > 2147483647LL) return cudaErrorInvalidConfiguration;
    kernel<<<static_cast<unsigned>(blocks), P::THREADS, smem, stream>>>(a, x);
    return cudaGetLastError();
  }
}

// The automatic choice where the pack movers can run: a mover code, 32 + v for
// pack and 40 + v for pipe with tile variant v. From P0 at E = 4096 on
// 256 x 192 and E = 192 on 1024 x 1024 (H200), keeping pack 0
// unless another variant was faster by more than 3 points of the ceiling on
// both grids (256 x 192 numbers): float32 4 sweeps forward pipe 1 (64 x 64,
// 32.9% against 27.5%); float64 3 sweeps adjoint pack 2 (48 x 32, 31.6%
// against 27.2%), 4 sweeps forward pack 2 (26.5% against 23.3%) and adjoint
// pipe 2 (30.0% against 23.9%). 3D has variant 0 only.
template <typename T, int N, int S, bool ADJ>
constexpr int auto_choice() {
  if (N != 2) return 32;
  if (sizeof(T) == 4) return S == 4 && !ADJ ? 41 : 32;
  if (S == 3) return ADJ ? 34 : 32;
  if (S == 4) return ADJ ? 42 : 34;
  return 32;
}

template <typename T, int N, int S, bool ADJ>
cudaError_t launch_auto(const Shape& s, const Extent<N>& x, const RbgsArgs<T, N>& a,
                        bool red_first, cudaStream_t stream) {
  constexpr int choice = auto_choice<T, N, S, ADJ>();
  if constexpr (choice >= 40) return launch_pipe<T, N, S, choice - 40, ADJ>(s, x, a, red_first, stream);
  else return launch_pack<T, N, S, choice - 32, ADJ>(s, x, a, red_first, stream);
}

// mover: 0 auto (auto_choice where the pack movers run, else tile), 2 pack,
// 4 tile, 5 pipe (the pipelined pack mover); 32, 33, 34 the pack mover and
// 40, 41, 42 the pipe mover with tile variant 0, 1, 2 (tuning).
template <typename T, int N, int S, bool ADJ>
cudaError_t launch(const Shape& s, const void* const* in, const int64_t* in_envs,
                   void* const* out, double h, bool red_first, int mover, cudaStream_t stream) {
  const Extent<N> x = make_extent<N>(s);
  for (int d = 0; d < N; ++d)
    if (x.n[d] % 2 != 0) return cudaErrorInvalidValue;  // red-black needs even sizes
  if (x.cells > 2147483647LL) return cudaErrorInvalidValue;  // 32-bit offsets inside one environment
  const RbgsArgs<T, N> a = make_args<T, N, ADJ>(x, in, in_envs, out, h);
  const int n_in = ADJ ? 1 + N : 2 + N, n_out = ADJ ? 2 : 1;
  bool pack_ok = x.n[N - 1] % PackWidth<T>::value == 0;
  for (int k = 0; k < n_in; ++k) pack_ok = pack_ok && aligned16(in[k]);
  for (int k = 0; k < n_out; ++k) pack_ok = pack_ok && aligned16(out[k]);
  switch (mover) {
    case 0:
      if (pack_ok && pack_supported<T, N, S>()) {
        cudaError_t err = launch_auto<T, N, S, ADJ>(s, x, a, red_first, stream);
        // a variant whose block does not fit this device falls back to pack 0, then tile
        if (err == cudaErrorInvalidConfiguration && auto_choice<T, N, S, ADJ>() != 32)
          err = launch_pack<T, N, S, 0, ADJ>(s, x, a, red_first, stream);
        if (err != cudaErrorInvalidConfiguration) return err;
      }
      return launch_tile<T, N, S, ADJ>(s, x, a, red_first, stream);
    case 4:
      return launch_tile<T, N, S, ADJ>(s, x, a, red_first, stream);
    case 2:
    case 32:
      if (!pack_ok) return cudaErrorInvalidValue;
      return launch_pack<T, N, S, 0, ADJ>(s, x, a, red_first, stream);
    case 33:
      if (!pack_ok) return cudaErrorInvalidValue;
      return launch_pack<T, N, S, 1, ADJ>(s, x, a, red_first, stream);
    case 34:
      if (!pack_ok) return cudaErrorInvalidValue;
      return launch_pack<T, N, S, 2, ADJ>(s, x, a, red_first, stream);
    case 5:
    case 40:
      if (!pack_ok) return cudaErrorInvalidValue;
      return launch_pipe<T, N, S, 0, ADJ>(s, x, a, red_first, stream);
    case 41:
      if (!pack_ok) return cudaErrorInvalidValue;
      return launch_pipe<T, N, S, 1, ADJ>(s, x, a, red_first, stream);
    case 42:
      if (!pack_ok) return cudaErrorInvalidValue;
      return launch_pipe<T, N, S, 2, ADJ>(s, x, a, red_first, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

template <bool ADJ>
cudaError_t dispatch(DType t, const Shape& s, const void* const* in, const int64_t* in_envs,
                     void* const* out, double h, int sweeps, bool red_first, int mover,
                     cudaStream_t stream) {
#define FLUIDCRAFT_RBGS_CASE(TYPE, NDIM, SWEEPS)                                                   \
  if (t == (std::is_same<TYPE, float>::value ? DType::F32 : DType::F64) && s.ndim == NDIM &&   \
      sweeps == SWEEPS)                                                                        \
    return launch<TYPE, NDIM, SWEEPS, ADJ>(s, in, in_envs, out, h, red_first, mover, stream);
#define FLUIDCRAFT_RBGS_SWEEPS(TYPE, NDIM) \
  FLUIDCRAFT_RBGS_CASE(TYPE, NDIM, 1)      \
  FLUIDCRAFT_RBGS_CASE(TYPE, NDIM, 2)      \
  FLUIDCRAFT_RBGS_CASE(TYPE, NDIM, 3)      \
  FLUIDCRAFT_RBGS_CASE(TYPE, NDIM, 4)
  FLUIDCRAFT_RBGS_SWEEPS(float, 2)
  FLUIDCRAFT_RBGS_SWEEPS(float, 3)
  FLUIDCRAFT_RBGS_SWEEPS(double, 2)
  FLUIDCRAFT_RBGS_SWEEPS(double, 3)
#undef FLUIDCRAFT_RBGS_SWEEPS
#undef FLUIDCRAFT_RBGS_CASE
  return cudaErrorInvalidValue;
}

}  // namespace

cudaError_t rbgs_forward(DType t, const Shape& s, const void* const* in, const int64_t* in_envs,
                         void* const* out, double h, int sweeps, bool red_first, int mover,
                         cudaStream_t stream) {
  return dispatch<false>(t, s, in, in_envs, out, h, sweeps, red_first, mover, stream);
}

cudaError_t rbgs_adjoint(DType t, const Shape& s, const void* const* in, const int64_t* in_envs,
                         void* const* out, double h, int sweeps, bool red_first, int mover,
                         cudaStream_t stream) {
  return dispatch<true>(t, s, in, in_envs, out, h, sweeps, red_first, mover, stream);
}

}  // namespace fluidcraft::kernels
