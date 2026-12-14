// Index helpers shared by the kernels: data movement only, no arithmetic on
// field values (The per-point update is a separate device function).

#pragma once

#include <algorithm>
#include <cstdint>

#include "fluidcraft/kernels/launch.h"

namespace fluidcraft::kernels {

// Spatial extent of one grid level: row-major, the last index is the fastest.
template <int N>
struct Extent {
  int n[N];
  int64_t stride[N];
  int64_t cells;          // cells per environment
  int64_t slabs_per_env;  // product of n[0 .. N-3]; 1 in 2D
};

template <int N>
inline Extent<N> make_extent(const Shape& s) {
  Extent<N> x{};
  int64_t stride = 1;
  for (int d = N - 1; d >= 0; --d) {
    x.n[d] = static_cast<int>(s.n[d]);
    x.stride[d] = stride;
    stride *= s.n[d];
  }
  x.cells = stride;
  x.slabs_per_env = 1;
  for (int d = 0; d < N - 2; ++d) x.slabs_per_env *= s.n[d];
  return x;
}

// Environment stride of one input array: E_k == 1 broadcasts (stride 0).
inline int64_t env_stride(int64_t envs_of_array, int64_t cells) {
  return envs_of_array == 1 ? 0 : cells;
}

// Periodic wrap of an index that is at most one period outside [0, n).
__device__ __forceinline__ int wrap(int j, int n) {
  return j < 0 ? j + n : (j >= n ? j - n : j);
}

// Offset inside one environment of cell i shifted by s1 along d1 and s2 along d2.
template <int N>
__device__ __forceinline__ int64_t offset(const Extent<N>& x, const int (&i)[N],
                                          int d1 = -1, int s1 = 0, int d2 = -1, int s2 = 0) {
  int64_t off = 0;
#pragma unroll
  for (int d = 0; d < N; ++d) {
    int j = i[d] + (d == d1 ? s1 : 0) + (d == d2 ? s2 : 0);
    off += static_cast<int64_t>(wrap(j, x.n[d])) * x.stride[d];
  }
  return off;
}

// A cell and its 2N face neighbours (periodic).
template <int N>
struct Cell {
  int64_t at;
  int64_t up[N];    // offset of i + e_d
  int64_t down[N];  // offset of i - e_d
};

template <int N>
__device__ __forceinline__ Cell<N> make_cell(const Extent<N>& x, const int (&i)[N]) {
  Cell<N> c;
  c.at = 0;
#pragma unroll
  for (int d = 0; d < N; ++d) c.at += static_cast<int64_t>(i[d]) * x.stride[d];
#pragma unroll
  for (int d = 0; d < N; ++d) {
    const int64_t s = x.stride[d];
    c.up[d] = c.at + (i[d] + 1 == x.n[d] ? -static_cast<int64_t>(x.n[d] - 1) * s : s);
    c.down[d] = c.at + (i[d] == 0 ? static_cast<int64_t>(x.n[d] - 1) * s : -s);
  }
  return c;
}

// Pointwise launch: threadIdx.x runs along the last index, threadIdx.y along
// the one before it, and blockIdx.z walks the (environment, leading indices)
// slabs, so every warp reads 32 consecutive values of each array.
constexpr int kBlockX = 32;
constexpr int kBlockY = 8;

template <int N>
struct PointLaunch {
  dim3 grid;
  dim3 block;
};

template <int N>
inline PointLaunch<N> point_launch(const Extent<N>& x, int64_t envs) {
  const int64_t slabs = envs * x.slabs_per_env;
  PointLaunch<N> l;
  l.block = dim3(kBlockX, kBlockY, 1);
  l.grid = dim3(static_cast<unsigned>((x.n[N - 1] + kBlockX - 1) / kBlockX),
                static_cast<unsigned>((x.n[N - 2] + kBlockY - 1) / kBlockY),
                static_cast<unsigned>(std::min<int64_t>(slabs, 65535)));
  return l;
}

// Calls body(env, i) for every cell this thread owns.
template <int N, typename Body>
__device__ __forceinline__ void for_each_cell(const Extent<N>& x, int64_t envs, Body&& body) {
  const int last = blockIdx.x * blockDim.x + threadIdx.x;
  const int mid = blockIdx.y * blockDim.y + threadIdx.y;
  if (last >= x.n[N - 1] || mid >= x.n[N - 2]) return;
  const int64_t slabs = envs * x.slabs_per_env;
  for (int64_t s = blockIdx.z; s < slabs; s += gridDim.z) {
    int i[N];
    i[N - 1] = last;
    i[N - 2] = mid;
    int64_t r = s;
#pragma unroll
    for (int d = N - 3; d >= 0; --d) {
      i[d] = static_cast<int>(r % x.n[d]);
      r /= x.n[d];
    }
    body(r, i);
  }
}

template <typename T>
__device__ __forceinline__ T load(const T* p) {
  return __ldg(p);
}

}  // namespace fluidcraft::kernels
