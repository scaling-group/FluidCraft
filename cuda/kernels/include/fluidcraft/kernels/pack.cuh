// Vector data movement along the last (contiguous) index: one 16-byte load or
// store moves V consecutive values (4 float32 or 2 float64). Scalar loads leave
// HBM3e at about half its bandwidth on H200 (STREAM "scalar_flat" against
// "vec16_flat", P0 report), so the movers of the memory-bound kernels read
// whole packs.

#pragma once

#include <cstdint>

#include "fluidcraft/kernels/grid.cuh"

namespace fluidcraft::kernels {

template <typename T>
struct PackWidth;
template <>
struct PackWidth<float> {
  static constexpr int value = 4;
};
template <>
struct PackWidth<double> {
  static constexpr int value = 2;
};

template <typename T, int V = PackWidth<T>::value>
struct Pack {
  T v[V];
};

__device__ __forceinline__ Pack<float, 4> load_pack(const float* p) {
  const float4 q = __ldg(reinterpret_cast<const float4*>(p));
  return {{q.x, q.y, q.z, q.w}};
}
__device__ __forceinline__ Pack<double, 2> load_pack(const double* p) {
  const double2 q = __ldg(reinterpret_cast<const double2*>(p));
  return {{q.x, q.y}};
}
__device__ __forceinline__ void store_pack(float* p, const Pack<float, 4>& x) {
  *reinterpret_cast<float4*>(p) = make_float4(x.v[0], x.v[1], x.v[2], x.v[3]);
}
__device__ __forceinline__ void store_pack(double* p, const Pack<double, 2>& x) {
  *reinterpret_cast<double2*>(p) = make_double2(x.v[0], x.v[1]);
}

// A pack and its two neighbours along the last index (periodic).
template <typename T, int V = PackWidth<T>::value>
struct Segment {
  T lo;  // value before v[0]
  Pack<T, V> p;
  T hi;  // value after v[V - 1]
  __device__ __forceinline__ T at(int k) const {  // k in [-1, V]
    return k < 0 ? lo : (k >= V ? hi : p.v[k]);
  }
};

// Pack launch: threadIdx.x runs over packs of the last index, threadIdx.y over
// the index before it, blockIdx.z over (environment, leading indices) slabs.
constexpr int kPackBlockX = 16;
constexpr int kPackBlockY = 16;

template <int N>
inline PointLaunch<N> pack_launch(const Extent<N>& x, int64_t envs, int width) {
  const int64_t slabs = envs * x.slabs_per_env;
  const int packs = x.n[N - 1] / width;
  PointLaunch<N> l;
  l.block = dim3(kPackBlockX, kPackBlockY, 1);
  l.grid = dim3(static_cast<unsigned>((packs + kPackBlockX - 1) / kPackBlockX),
                static_cast<unsigned>((x.n[N - 2] + kPackBlockY - 1) / kPackBlockY),
                static_cast<unsigned>(std::min<int64_t>(slabs, 65535)));
  return l;
}

// The cell index of the first value of a pack, its offset, and the offsets of
// the packs one step away along every index but the last.
template <int N>
struct PackCell {
  int i[N];
  int64_t at;
  int64_t up[N];    // valid for d < N - 1
  int64_t down[N];
  int64_t lo, hi;   // offsets of the values before and after the pack (periodic)
};

template <int N, int V, typename Body>
__device__ __forceinline__ void for_each_pack(const Extent<N>& x, int64_t envs, Body&& body) {
  const int pack = blockIdx.x * blockDim.x + threadIdx.x;
  const int mid = blockIdx.y * blockDim.y + threadIdx.y;
  if (pack * V >= x.n[N - 1] || mid >= x.n[N - 2]) return;
  const int64_t slabs = envs * x.slabs_per_env;
  for (int64_t s = blockIdx.z; s < slabs; s += gridDim.z) {
    PackCell<N> c;
    c.i[N - 1] = pack * V;
    c.i[N - 2] = mid;
    int64_t r = s;
#pragma unroll
    for (int d = N - 3; d >= 0; --d) {
      c.i[d] = static_cast<int>(r % x.n[d]);
      r /= x.n[d];
    }
    const Cell<N> cell = make_cell<N>(x, c.i);
    c.at = cell.at;
#pragma unroll
    for (int d = 0; d < N; ++d) {
      c.up[d] = cell.up[d];
      c.down[d] = cell.down[d];
    }
    const int last = N - 1;
    const int n = x.n[last];
    c.lo = cell.down[last];
    c.hi = c.at - c.i[last] + (c.i[last] + V == n ? 0 : c.i[last] + V);
    body(r, c);
  }
}

template <typename T, int N, int V>
__device__ __forceinline__ Segment<T, V> load_segment(const T* f, const PackCell<N>& c) {
  Segment<T, V> s;
  s.lo = load(f + c.lo);
  s.p = load_pack(f + c.at);
  s.hi = load(f + c.hi);
  return s;
}

}  // namespace fluidcraft::kernels
