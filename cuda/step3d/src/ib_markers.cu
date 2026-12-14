// Markers of IB thin structures: binning, interpolation E and spreading E^T (include/fluidcraft/step3d/ib_markers.h). Compiled with
// the core's flags (--fmad=false): products and sums round separately.

#include "fluidcraft/step3d/ib_markers.h"

#include <cstdint>
#include <stdexcept>
#include <string>

#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>

namespace fluidcraft::step3d {

namespace {

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("IbMarkers: ") + what + ": " + cudaGetErrorString(e));
}

struct Dev {
  int n[3], ghost[3], periodic[3], nt[3];
  double h, inv_h, len[3];
};

// Roma, Peskin & Berger (1999), r in cells (fluidcraft.ref.markers.ib.roma).
__device__ __forceinline__ double roma(double r) {
  double a = fabs(r);
  if (a <= 0.5) return (1.0 + sqrt(fmax(1.0 - 3.0 * a * a, 0.0))) / 3.0;
  if (a <= 1.5) {
    double b = 1.0 - a;
    return (5.0 - 3.0 * a - sqrt(fmax(1.0 - 3.0 * b * b, 0.0))) / 6.0;
  }
  return 0.0;
}

__device__ __forceinline__ int wrap(int i, int n) { return i < 0 ? i + n : (i >= n ? i - n : i); }

__device__ __forceinline__ size_t at(const Dev& g, int i0, int i1, int i2) {
  return (static_cast<size_t>(i0) * g.n[1] + i1) * g.n[2] + i2;
}

// The cell of a marker (stored index), wrapped in periodic directions, and its tile key with the quantized position.
__global__ void keys_kernel(Dev g, const double* X, int m, unsigned long long* keys, int* ids) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m) return;
  int t[3];
  unsigned long long code = 0;
  for (int e = 0; e < 3; ++e) {
    double s = X[3 * i + e] * g.inv_h + g.ghost[e];
    int c = static_cast<int>(floor(s));
    double frac = s - c;
    if (g.periodic[e]) c = ((c % g.n[e]) + g.n[e]) % g.n[e];
    c = c < 0 ? 0 : (c >= g.n[e] ? g.n[e] - 1 : c);
    t[e] = c / kIbTile;
    double local = (c - t[e] * kIbTile + frac) * 128.0;           // h / 128 within the tile (< 8 * 128 = 1024)
    unsigned long long q = static_cast<unsigned long long>(fmin(fmax(local, 0.0), 1023.0));
    code = (code << 10) | q;
  }
  unsigned long long tile = (static_cast<unsigned long long>(t[0]) * g.nt[1] + t[1]) * g.nt[2] + t[2];
  keys[i] = (tile << 30) | code;
  ids[i] = i;
}

__global__ void gather_kernel(const double* X, const int* ids, const unsigned long long* keys, int m, double* Xs,
                              int* tile_of) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m) return;
  int j = ids[i];
  for (int e = 0; e < 3; ++e) Xs[3 * i + e] = X[3 * j + e];
  tile_of[i] = static_cast<int>(keys[i] >> 30);
}

__global__ void bins_kernel(const int* tile_of, int m, int* start, int* end) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m) return;
  int t = tile_of[i];
  if (i == 0 || tile_of[i - 1] != t) start[t] = i;
  if (i == m - 1 || tile_of[i + 1] != t) end[t] = i + 1;
}

// U[j] = sum over the 27 faces around rint(s) of phi phi phi u (one thread per marker, fixed order).
__global__ void interp_kernel(Dev g, const double* X, int m, const double* u0, const double* u1, const double* u2,
                              double* U) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= m) return;
  const double* uc[3] = {u0, u1, u2};
  for (int d = 0; d < 3; ++d) {
    double s[3];
    int c[3];
    for (int e = 0; e < 3; ++e) {
      s[e] = X[3 * j + e] * g.inv_h - (e == d ? 0.0 : 0.5) + g.ghost[e];
      c[e] = static_cast<int>(rint(s[e]));
    }
    double acc = 0.0;
    for (int k0 = -1; k0 <= 1; ++k0) {
      double w0 = roma(s[0] - (c[0] + k0));
      int i0 = g.periodic[0] ? wrap(c[0] + k0, g.n[0]) : c[0] + k0;
      for (int k1 = -1; k1 <= 1; ++k1) {
        double w1 = roma(s[1] - (c[1] + k1));
        int i1 = g.periodic[1] ? wrap(c[1] + k1, g.n[1]) : c[1] + k1;
        for (int k2 = -1; k2 <= 1; ++k2) {
          double w2 = roma(s[2] - (c[2] + k2));
          int i2 = g.periodic[2] ? wrap(c[2] + k2, g.n[2]) : c[2] + k2;
          acc += w0 * w1 * w2 * uc[d][at(g, i0, i1, i2)];
        }
      }
    }
    U[3 * j + d] = acc;
  }
}

// f_d at every face of one tile = sum over the markers of the 27 neighbouring tiles (images in periodic
// directions) of phi phi phi F_d, in a fixed order; one block per tile.
__global__ void spread_kernel(Dev g, const double* Xs, const int* ids, const double* F, const int* start,
                              const int* end, double* f0, double* f1, double* f2, int add) {
  int tile = blockIdx.x;
  int t2 = tile % g.nt[2], t1 = (tile / g.nt[2]) % g.nt[1], t0 = tile / (g.nt[2] * g.nt[1]);
  __shared__ int any;
  if (threadIdx.x == 0) {
    int cnt = 0;
    for (int o0 = -1; o0 <= 1; ++o0)
      for (int o1 = -1; o1 <= 1; ++o1)
        for (int o2 = -1; o2 <= 1; ++o2) {
          int a[3] = {t0 + o0, t1 + o1, t2 + o2};
          bool ok = true;
          for (int e = 0; e < 3; ++e) {
            if (a[e] < 0 || a[e] >= g.nt[e]) {
              if (g.periodic[e]) a[e] = wrap(a[e], g.nt[e]); else ok = false;
            }
          }
          if (!ok) continue;
          int tt = (a[0] * g.nt[1] + a[1]) * g.nt[2] + a[2];
          cnt += end[tt] - start[tt];
        }
    any = cnt;
  }
  __syncthreads();
  if (any == 0 && add) return;
  double* fc[3] = {f0, f1, f2};
  int lo[3] = {t0 * kIbTile, t1 * kIbTile, t2 * kIbTile};
  int ext[3];
  for (int e = 0; e < 3; ++e) ext[e] = min(kIbTile, g.n[e] - lo[e]);
  int cells = ext[0] * ext[1] * ext[2];
  for (int idx = threadIdx.x; idx < cells; idx += blockDim.x) {
    int c2 = idx % ext[2], c1 = (idx / ext[2]) % ext[1], c0 = idx / (ext[2] * ext[1]);
    int i[3] = {lo[0] + c0, lo[1] + c1, lo[2] + c2};
    size_t a0 = at(g, i[0], i[1], i[2]);
    for (int d = 0; d < 3; ++d) {
      double acc = 0.0;
      if (any) {
        double p[3];
        for (int e = 0; e < 3; ++e) p[e] = (i[e] - g.ghost[e] + (e == d ? 0.0 : 0.5)) * g.h;
        for (int o0 = -1; o0 <= 1; ++o0)
          for (int o1 = -1; o1 <= 1; ++o1)
            for (int o2 = -1; o2 <= 1; ++o2) {
              int a[3] = {t0 + o0, t1 + o1, t2 + o2};
              double shift[3] = {0.0, 0.0, 0.0};
              bool ok = true;
              for (int e = 0; e < 3; ++e) {
                if (a[e] < 0 || a[e] >= g.nt[e]) {
                  if (!g.periodic[e]) { ok = false; break; }
                  shift[e] = a[e] < 0 ? -g.len[e] : g.len[e];
                  a[e] = wrap(a[e], g.nt[e]);
                }
              }
              if (!ok) continue;
              int tt = (a[0] * g.nt[1] + a[1]) * g.nt[2] + a[2];
              for (int q = start[tt]; q < end[tt]; ++q) {
                double r0 = (p[0] - (Xs[3 * q + 0] + shift[0])) * g.inv_h;
                double r1 = (p[1] - (Xs[3 * q + 1] + shift[1])) * g.inv_h;
                double r2 = (p[2] - (Xs[3 * q + 2] + shift[2])) * g.inv_h;
                if (fabs(r0) >= 1.5 || fabs(r1) >= 1.5 || fabs(r2) >= 1.5) continue;
                acc += roma(r0) * roma(r1) * roma(r2) * F[3 * ids[q] + d];
              }
            }
      }
      if (add) fc[d][a0] += acc; else fc[d][a0] = acc;
    }
  }
}

}  // namespace

struct IbMarkers::Impl {
  Dev g{};
  int cap = 0, m = 0, ntiles = 0;
  double* X = nullptr;            // input order
  double* Xs = nullptr;           // sorted
  unsigned long long* keys = nullptr;
  unsigned long long* keys_s = nullptr;
  int* ids = nullptr;
  int* ids_s = nullptr;
  int* tile_of = nullptr;
  int* start = nullptr;
  int* end = nullptr;
  void* temp = nullptr;
  size_t temp_bytes = 0;
};

IbMarkers::IbMarkers(const IbGrid& c, int capacity) : im(new Impl) {
  if (capacity <= 0 || c.h <= 0.0) throw std::invalid_argument("IbMarkers: capacity and h must be positive");
  Dev& g = im->g;
  for (int e = 0; e < 3; ++e) {
    if (c.n[e] <= 0) throw std::invalid_argument("IbMarkers: n must be positive");
    if (c.periodic[e] && c.ghost[e] != 0) throw std::invalid_argument("IbMarkers: periodic axes have no ghosts");
    g.n[e] = c.n[e];
    g.ghost[e] = c.ghost[e];
    g.periodic[e] = c.periodic[e];
    g.nt[e] = (c.n[e] + kIbTile - 1) / kIbTile;
    g.len[e] = (c.n[e] - 2 * c.ghost[e]) * c.h;
  }
  g.h = c.h;
  g.inv_h = 1.0 / c.h;
  im->ntiles = g.nt[0] * g.nt[1] * g.nt[2];
  if (static_cast<long long>(im->ntiles) >= (1LL << 33)) throw std::invalid_argument("IbMarkers: too many tiles");
  im->cap = capacity;
  check(cudaMalloc(&im->X, sizeof(double) * 3 * capacity), "malloc");
  check(cudaMalloc(&im->Xs, sizeof(double) * 3 * capacity), "malloc");
  check(cudaMalloc(&im->keys, sizeof(unsigned long long) * capacity), "malloc");
  check(cudaMalloc(&im->keys_s, sizeof(unsigned long long) * capacity), "malloc");
  check(cudaMalloc(&im->ids, sizeof(int) * capacity), "malloc");
  check(cudaMalloc(&im->ids_s, sizeof(int) * capacity), "malloc");
  check(cudaMalloc(&im->tile_of, sizeof(int) * capacity), "malloc");
  check(cudaMalloc(&im->start, sizeof(int) * im->ntiles), "malloc");
  check(cudaMalloc(&im->end, sizeof(int) * im->ntiles), "malloc");
  check(cub::DeviceRadixSort::SortPairs(nullptr, im->temp_bytes, im->keys, im->keys_s, im->ids, im->ids_s, capacity),
        "sort size");
  check(cudaMalloc(&im->temp, im->temp_bytes), "malloc");
}

IbMarkers::~IbMarkers() {
  cudaFree(im->X); cudaFree(im->Xs); cudaFree(im->keys); cudaFree(im->keys_s); cudaFree(im->ids);
  cudaFree(im->ids_s); cudaFree(im->tile_of); cudaFree(im->start); cudaFree(im->end); cudaFree(im->temp);
}

int IbMarkers::count() const { return im->m; }

void IbMarkers::set_positions_host(const double* X, int m, void* stream) {
  if (m < 0 || m > im->cap) throw std::invalid_argument("IbMarkers: too many markers");
  auto s = static_cast<cudaStream_t>(stream);
  check(cudaMemcpyAsync(im->X, X, sizeof(double) * 3 * m, cudaMemcpyHostToDevice, s), "upload");
  set_positions_device(im->X, m, stream);
}

void IbMarkers::set_positions_device(const double* X, int m, void* stream) {
  if (m < 0 || m > im->cap) throw std::invalid_argument("IbMarkers: too many markers");
  auto s = static_cast<cudaStream_t>(stream);
  if (X != im->X) check(cudaMemcpyAsync(im->X, X, sizeof(double) * 3 * m, cudaMemcpyDeviceToDevice, s), "copy");
  im->m = m;
  check(cudaMemsetAsync(im->start, 0, sizeof(int) * im->ntiles, s), "memset");
  check(cudaMemsetAsync(im->end, 0, sizeof(int) * im->ntiles, s), "memset");
  if (m == 0) return;
  int bs = 128, nb = (m + bs - 1) / bs;
  keys_kernel<<<nb, bs, 0, s>>>(im->g, im->X, m, im->keys, im->ids);
  size_t tb = im->temp_bytes;
  check(cub::DeviceRadixSort::SortPairs(im->temp, tb, im->keys, im->keys_s, im->ids, im->ids_s, m, 0, 64, s), "sort");
  gather_kernel<<<nb, bs, 0, s>>>(im->X, im->ids_s, im->keys_s, m, im->Xs, im->tile_of);
  bins_kernel<<<nb, bs, 0, s>>>(im->tile_of, m, im->start, im->end);
  check(cudaGetLastError(), "launch");
}

void IbMarkers::interp(const double* u0, const double* u1, const double* u2, double* U, void* stream) const {
  if (im->m == 0) return;
  int bs = 128, nb = (im->m + bs - 1) / bs;
  interp_kernel<<<nb, bs, 0, static_cast<cudaStream_t>(stream)>>>(im->g, im->X, im->m, u0, u1, u2, U);
  check(cudaGetLastError(), "interp");
}

void IbMarkers::spread(const double* F, double* f0, double* f1, double* f2, int add, void* stream) const {
  spread_kernel<<<im->ntiles, 256, 0, static_cast<cudaStream_t>(stream)>>>(im->g, im->Xs, im->ids_s, F, im->start,
                                                                             im->end, f0, f1, f2, add);
  check(cudaGetLastError(), "spread");
}

}  // namespace fluidcraft::step3d
