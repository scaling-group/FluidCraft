// Moving-body kernels: data movement helpers shared by the sources.

#pragma once

#include <cuda_runtime.h>

#include <climits>
#include <cstdint>
#include <map>
#include <tuple>
#include <utility>

#include "fluidcraft/body2d/body.h"

namespace fluidcraft {
namespace body2d {

// ---- programmatic dependent launch (sm_90) ------------------------------------------------
//
// Every kernel of this library is launched with programmatic stream serialization, so the
// next kernel of a chain is scheduled while the current one drains, and every kernel first
// waits in griddep_wait() until the previous grid has completed and its writes are visible.
// The wait comes before any global memory access, so reads and writes keep the stream order
// exactly; only the launch latency is hidden.

__device__ __forceinline__ void griddep_begin() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Whether `fn` runs on the current device from code compiled for sm_90 or newer (its PTX version), so that its
// grid-dependency wait is compiled in. A build without sm_90 code on a GPU of compute capability 9.0 or newer (for
// example --arch 86, run there as compute_86 PTX) has the waits compiled out: its launches must not let the next
// kernel start early. Known per device and function after the first question.
inline bool pdl_compiled(const void* fn) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  thread_local std::map<std::pair<int, const void*>, bool> known;
  const auto key = std::make_pair(dev, fn);
  const auto it = known.find(key);
  if (it != known.end()) return it->second;
  cudaFuncAttributes fa{};
  const bool ok = cudaFuncGetAttributes(&fa, fn) == cudaSuccess && fa.ptxVersion >= 90;
  if (!ok) cudaGetLastError();   // a failed question must not be reported by a later check
  known[key] = ok;
  return ok;
}

template <typename... KArgs, typename... Args>
cudaError_t launch(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                   Args&&... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed =
      pdl_compiled(reinterpret_cast<const void*>(kernel)) ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
}

// The dynamic shared memory one block may opt in to on the current device, at most `want` bytes (the H200 allows
// 227 KB, the A40 and the GeForce RTX 30 to 50 series 99 KB).
inline size_t smem_optin(size_t want) {
  int dev = 0, optin = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || optin <= 0)
    return want;
  return want < static_cast<size_t>(optin) ? want : static_cast<size_t>(optin);
}

// Opts `fn` in to min(want, the current device's limit) bytes of dynamic shared memory, once per device (the
// attribute is per device), and returns that limit. Not a stream operation: safe while capturing.
inline size_t opt_in_smem(const void* fn, size_t want) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    cudaGetLastError();
    return want;
  }
  thread_local std::map<std::tuple<int, const void*, size_t>, size_t> done;
  const auto key = std::make_tuple(dev, fn, want);
  const auto it = done.find(key);
  if (it != done.end()) return it->second;
  const size_t lim = smem_optin(want);
  cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(lim));
  done[key] = lim;
  return lim;
}

constexpr unsigned kFull = 0xffffffffu;
constexpr int kChunk = 8;  // segments per culling chunk

__host__ __device__ __forceinline__ int chunks_of(int n) { return (n + kChunk - 1) / kChunk; }
__host__ __device__ __forceinline__ int words_of(int w1) { return (w1 + 31) / 32; }

// Number of partial sums of a window of W cells with J terms per thread.
__host__ __device__ __forceinline__ int64_t partials_of(int64_t cells, int J) {
  int64_t p = 1;
  while (p < cells) p <<= 1;
  return p / J > 0 ? p / J : 1;
}

// Stored index of window cell k along direction e (periodic wrap; bounded windows never wrap).
__device__ __forceinline__ int stored_index(int start, int k, int n) {
  int i = start + k;
  i %= n;
  return i < 0 ? i + n : i;
}

// Window cell of a stored index, or -1 outside the window (fluidcraft.perf.geometry._placed).
__device__ __forceinline__ int window_index(int i, int start, int w, int n, int periodic) {
  int l = i - start;
  if (periodic) {
    l %= n;
    if (l < 0) l += n;
  }
  return (l >= 0 && l < w) ? l : -1;
}

// Stored coordinate of a face or centre: ((i - g) + offset) * h (fluidcraft.ref.grid.Grid._points).
__device__ __forceinline__ double stored_coord(int i, int ghost, double offset, double h) {
  return (static_cast<double>(i - ghost) + offset) * h;
}

__device__ __forceinline__ bool bit_of(const uint32_t* bits, int nw, int kx, int ky) {
  return (bits[kx * nw + (ky >> 5)] >> (ky & 31)) & 1u;
}

__device__ __forceinline__ double warp_min(double v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmin(v, __shfl_xor_sync(kFull, v, o));
  return v;
}

__device__ __forceinline__ double warp_max(double v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmax(v, __shfl_xor_sync(kFull, v, o));
  return v;
}

// Lexicographic minimum of (v, i) over the warp.
__device__ __forceinline__ void warp_argmin(double& v, int& i) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const double v2 = __shfl_xor_sync(kFull, v, o);
    const int i2 = __shfl_xor_sync(kFull, i, o);
    if (v2 < v || (v2 == v && i2 < i)) {
      v = v2;
      i = i2;
    }
  }
}

// The step solver's buffers derived from mu0 and mu1 n (fluidcraft.cuda.step2d.Flow2D):
// band_d = mu0 != 1 or some mu1 n != 0; w_d = mu0 * face weight; dead_cells(w) and live = !dead.
__device__ __forceinline__ double face_weight_at(const Immersion2& o, int d, int64_t cell) {
  return o.face_weight[d] ? o.face_weight[d][cell] : 1.0;
}

__device__ __forceinline__ void write_face_derived(const Immersion2& o, int d, int64_t at, int64_t cell,
                                                   double mu0, double m1x, double m1y) {
  if (o.band[d]) o.band[d][at] = (mu0 != 1.0 || m1x != 0.0 || m1y != 0.0) ? 1 : 0;
  if (o.w[d]) o.w[d][at] = o.face_weight[d] ? mu0 * o.face_weight[d][cell] : mu0;
}

// w0, w0n: the cell's lower and upper 0-face weights; w1, w1n the same for the 1-faces.
__device__ __forceinline__ void write_cell_derived(const Immersion2& o, int64_t at, double w0, double w0n,
                                                   double w1, double w1n) {
  const bool dead = (w0 == 0.0 && w0n == 0.0) && (w1 == 0.0 && w1n == 0.0);
  if (o.live) o.live[at] = dead ? 0.0 : 1.0;
  if (o.dead) o.dead[at] = dead ? 1 : 0;
}

// Period of each direction for the lever arms (0 where bounded or not wrapped).
__host__ __device__ __forceinline__ double period_of(const Grid2& g, int e) {
  return g.periodic[e] ? static_cast<double>(g.n[e] - 2 * g.ghost[e]) * g.h : 0.0;
}

}  // namespace body2d
}  // namespace fluidcraft
