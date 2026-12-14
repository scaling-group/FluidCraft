// Kernel C, BDIM mixing: data movement and host launchers.
//
// Two movers call the same per-point functions (fluidcraft/bdim_mix.cuh) and must
// agree bit for bit:
// * scalar: one thread per face, neighbours read straight from global memory;
// * pack:   one thread per pack of 4 float32 or 2 float64 faces along the last
//           index, 16-byte loads; neighbours along the last index come from
//           the pack itself plus one value on each side.

#include <cstdint>

#include "fluidcraft/bdim_mix.cuh"
#include "fluidcraft/kernels/grid.cuh"
#include "fluidcraft/kernels/launch.h"
#include "fluidcraft/kernels/pack.cuh"

namespace fluidcraft::kernels {
namespace {

template <typename T, int N>
struct MixForwardArgs {
  const T* f[N];
  const T* b[N];
  const T* mu0[N];
  const T* mu1n[N][N];
  int64_t ef[N], eb[N], emu0[N], emu1n[N][N];  // environment strides (0 broadcasts)
  T* u[N];
  T two_h;
};

template <typename T, int N>
struct MixAdjointArgs {
  const T* w[N];
  const T* mu0[N];
  const T* mu1n[N][N];
  int64_t ew[N], emu0[N], emu1n[N][N];
  T* ct_f[N];
  T* ct_b[N];
  T two_h;
};

// ---- scalar mover -----------------------------------------------------------

template <typename T, int N>
__global__ void __launch_bounds__(kBlockX * kBlockY)
mix_forward_scalar(const MixForwardArgs<T, N> a, const Extent<N> x, const int64_t envs) {
  for_each_cell<N>(x, envs, [&](int64_t env, const int (&i)[N]) {
    const Cell<N> c = make_cell<N>(x, i);
#pragma unroll
    for (int d = 0; d < N; ++d) {
      const T* f = a.f[d] + env * a.ef[d];
      const T* b = a.b[d] + env * a.eb[d];
      T gp[N], gm[N], m1[N];
#pragma unroll
      for (int e = 0; e < N; ++e) {
        gp[e] = load(f + c.up[e]) - load(b + c.up[e]);
        gm[e] = load(f + c.down[e]) - load(b + c.down[e]);
        m1[e] = load(a.mu1n[d][e] + env * a.emu1n[d][e] + c.at);
      }
      const T mu0 = load(a.mu0[d] + env * a.emu0[d] + c.at);
      a.u[d][env * x.cells + c.at] =
          bdim_mix_point<T, N>(load(f + c.at), load(b + c.at), mu0, m1, gp, gm, a.two_h);
    }
  });
}

template <typename T, int N>
__global__ void __launch_bounds__(kBlockX * kBlockY)
mix_adjoint_scalar(const MixAdjointArgs<T, N> a, const Extent<N> x, const int64_t envs) {
  for_each_cell<N>(x, envs, [&](int64_t env, const int (&i)[N]) {
    const Cell<N> c = make_cell<N>(x, i);
#pragma unroll
    for (int d = 0; d < N; ++d) {
      const T* w = a.w[d] + env * a.ew[d];
      T qm[N], qp[N];
#pragma unroll
      for (int e = 0; e < N; ++e) {
        const T* m = a.mu1n[d][e] + env * a.emu1n[d][e];
        qm[e] = load(w + c.down[e]) * load(m + c.down[e]);
        qp[e] = load(w + c.up[e]) * load(m + c.up[e]);
      }
      const T mu0 = load(a.mu0[d] + env * a.emu0[d] + c.at);
      T ct_f, ct_b;
      bdim_mix_adjoint_point<T, N>(load(w + c.at), mu0, qm, qp, a.two_h, ct_f, ct_b);
      a.ct_f[d][env * x.cells + c.at] = ct_f;
      a.ct_b[d][env * x.cells + c.at] = ct_b;
    }
  });
}

// ---- pack mover -------------------------------------------------------------

template <typename T, int N>
__global__ void __launch_bounds__(kPackBlockX * kPackBlockY)
mix_forward_pack(const MixForwardArgs<T, N> a, const Extent<N> x, const int64_t envs) {
  constexpr int V = PackWidth<T>::value;
  constexpr int L = N - 1;  // the contiguous index
  for_each_pack<N, V>(x, envs, [&](int64_t env, const PackCell<N>& c) {
#pragma unroll
    for (int d = 0; d < N; ++d) {
      const T* f = a.f[d] + env * a.ef[d];
      const T* b = a.b[d] + env * a.eb[d];
      const Segment<T, V> fs = load_segment<T, N, V>(f, c);
      const Segment<T, V> bs = load_segment<T, N, V>(b, c);
      Pack<T, V> fu[N], fd[N], bu[N], bd[N], m1[N];
#pragma unroll
      for (int e = 0; e < L; ++e) {
        fu[e] = load_pack(f + c.up[e]);
        fd[e] = load_pack(f + c.down[e]);
        bu[e] = load_pack(b + c.up[e]);
        bd[e] = load_pack(b + c.down[e]);
      }
#pragma unroll
      for (int e = 0; e < N; ++e) m1[e] = load_pack(a.mu1n[d][e] + env * a.emu1n[d][e] + c.at);
      const Pack<T, V> mu0 = load_pack(a.mu0[d] + env * a.emu0[d] + c.at);
      Pack<T, V> out;
#pragma unroll
      for (int k = 0; k < V; ++k) {
        T gp[N], gm[N], mk[N];
#pragma unroll
        for (int e = 0; e < L; ++e) {
          gp[e] = fu[e].v[k] - bu[e].v[k];
          gm[e] = fd[e].v[k] - bd[e].v[k];
        }
        gp[L] = fs.at(k + 1) - bs.at(k + 1);
        gm[L] = fs.at(k - 1) - bs.at(k - 1);
#pragma unroll
        for (int e = 0; e < N; ++e) mk[e] = m1[e].v[k];
        out.v[k] = bdim_mix_point<T, N>(fs.p.v[k], bs.p.v[k], mu0.v[k], mk, gp, gm, a.two_h);
      }
      store_pack(a.u[d] + env * x.cells + c.at, out);
    }
  });
}

template <typename T, int N>
__global__ void __launch_bounds__(kPackBlockX * kPackBlockY)
mix_adjoint_pack(const MixAdjointArgs<T, N> a, const Extent<N> x, const int64_t envs) {
  constexpr int V = PackWidth<T>::value;
  constexpr int L = N - 1;
  for_each_pack<N, V>(x, envs, [&](int64_t env, const PackCell<N>& c) {
#pragma unroll
    for (int d = 0; d < N; ++d) {
      const T* w = a.w[d] + env * a.ew[d];
      const Segment<T, V> ws = load_segment<T, N, V>(w, c);
      const T* ml = a.mu1n[d][L] + env * a.emu1n[d][L];
      const Segment<T, V> ms = load_segment<T, N, V>(ml, c);
      Pack<T, V> wu[N], wd[N], mu[N], md[N];
#pragma unroll
      for (int e = 0; e < L; ++e) {
        const T* m = a.mu1n[d][e] + env * a.emu1n[d][e];
        wu[e] = load_pack(w + c.up[e]);
        wd[e] = load_pack(w + c.down[e]);
        mu[e] = load_pack(m + c.up[e]);
        md[e] = load_pack(m + c.down[e]);
      }
      const Pack<T, V> mu0 = load_pack(a.mu0[d] + env * a.emu0[d] + c.at);
      Pack<T, V> cf, cb;
#pragma unroll
      for (int k = 0; k < V; ++k) {
        T qm[N], qp[N];
#pragma unroll
        for (int e = 0; e < L; ++e) {
          qm[e] = wd[e].v[k] * md[e].v[k];
          qp[e] = wu[e].v[k] * mu[e].v[k];
        }
        qm[L] = ws.at(k - 1) * ms.at(k - 1);
        qp[L] = ws.at(k + 1) * ms.at(k + 1);
        bdim_mix_adjoint_point<T, N>(ws.p.v[k], mu0.v[k], qm, qp, a.two_h, cf.v[k], cb.v[k]);
      }
      store_pack(a.ct_f[d] + env * x.cells + c.at, cf);
      store_pack(a.ct_b[d] + env * x.cells + c.at, cb);
    }
  });
}

// ---- launchers --------------------------------------------------------------

bool aligned(const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; }

// mover: 0 picks the pack mover when the last size is a multiple of the pack
// width and every pointer is 16-byte aligned; 1 forces scalar, 2 forces pack
// (an error when the pack mover cannot run); other mover codes are errors.
// Returns 0 scalar, 1 pack, -1 error.
template <typename T, int N>
int pick_mover(int mover, const Extent<N>& x, const void* const* ptrs, int count) {
  bool ok = x.n[N - 1] % PackWidth<T>::value == 0;
  for (int k = 0; k < count; ++k) ok = ok && aligned(ptrs[k]);
  if (mover == 1) return 0;
  if (mover == 2) return ok ? 1 : -1;
  if (mover != 0) return -1;
  return ok ? 1 : 0;
}

template <typename T, int N>
cudaError_t forward(const Shape& s, const void* const* in, const int64_t* in_envs,
                    void* const* out, double h, int mover, cudaStream_t stream) {
  const Extent<N> x = make_extent<N>(s);
  MixForwardArgs<T, N> a{};
  int k = 0;
  for (int d = 0; d < N; ++d, ++k) {
    a.f[d] = static_cast<const T*>(in[k]);
    a.ef[d] = env_stride(in_envs[k], x.cells);
  }
  for (int d = 0; d < N; ++d, ++k) {
    a.b[d] = static_cast<const T*>(in[k]);
    a.eb[d] = env_stride(in_envs[k], x.cells);
  }
  for (int d = 0; d < N; ++d, ++k) {
    a.mu0[d] = static_cast<const T*>(in[k]);
    a.emu0[d] = env_stride(in_envs[k], x.cells);
  }
  for (int d = 0; d < N; ++d) {
    for (int e = 0; e < N; ++e, ++k) {
      a.mu1n[d][e] = static_cast<const T*>(in[k]);
      a.emu1n[d][e] = env_stride(in_envs[k], x.cells);
    }
  }
  for (int d = 0; d < N; ++d) a.u[d] = static_cast<T*>(out[d]);
  a.two_h = static_cast<T>(2.0 * h);
  const void* ptrs[3 * N + N * N + N];
  for (int j = 0; j < k; ++j) ptrs[j] = in[j];
  for (int d = 0; d < N; ++d) ptrs[k + d] = out[d];
  const int pick = pick_mover<T, N>(mover, x, ptrs, k + N);
  if (pick < 0) return cudaErrorInvalidValue;
  if (pick == 1) {
    const PointLaunch<N> l = pack_launch<N>(x, s.envs, PackWidth<T>::value);
    mix_forward_pack<T, N><<<l.grid, l.block, 0, stream>>>(a, x, s.envs);
  } else {
    const PointLaunch<N> l = point_launch<N>(x, s.envs);
    mix_forward_scalar<T, N><<<l.grid, l.block, 0, stream>>>(a, x, s.envs);
  }
  return cudaGetLastError();
}

template <typename T, int N>
cudaError_t adjoint(const Shape& s, const void* const* in, const int64_t* in_envs,
                    void* const* out, double h, int mover, cudaStream_t stream) {
  const Extent<N> x = make_extent<N>(s);
  MixAdjointArgs<T, N> a{};
  int k = 0;
  for (int d = 0; d < N; ++d, ++k) {
    a.w[d] = static_cast<const T*>(in[k]);
    a.ew[d] = env_stride(in_envs[k], x.cells);
  }
  for (int d = 0; d < N; ++d, ++k) {
    a.mu0[d] = static_cast<const T*>(in[k]);
    a.emu0[d] = env_stride(in_envs[k], x.cells);
  }
  for (int d = 0; d < N; ++d) {
    for (int e = 0; e < N; ++e, ++k) {
      a.mu1n[d][e] = static_cast<const T*>(in[k]);
      a.emu1n[d][e] = env_stride(in_envs[k], x.cells);
    }
  }
  for (int d = 0; d < N; ++d) {
    a.ct_f[d] = static_cast<T*>(out[d]);
    a.ct_b[d] = static_cast<T*>(out[N + d]);
  }
  a.two_h = static_cast<T>(2.0 * h);
  const void* ptrs[2 * N + N * N + 2 * N];
  for (int j = 0; j < k; ++j) ptrs[j] = in[j];
  for (int d = 0; d < 2 * N; ++d) ptrs[k + d] = out[d];
  const int pick = pick_mover<T, N>(mover, x, ptrs, k + 2 * N);
  if (pick < 0) return cudaErrorInvalidValue;
  if (pick == 1) {
    const PointLaunch<N> l = pack_launch<N>(x, s.envs, PackWidth<T>::value);
    mix_adjoint_pack<T, N><<<l.grid, l.block, 0, stream>>>(a, x, s.envs);
  } else {
    const PointLaunch<N> l = point_launch<N>(x, s.envs);
    mix_adjoint_scalar<T, N><<<l.grid, l.block, 0, stream>>>(a, x, s.envs);
  }
  return cudaGetLastError();
}

template <typename T, int N>
struct Forward {
  template <typename... A>
  static cudaError_t run(A... a) { return forward<T, N>(a...); }
};

template <typename T, int N>
struct Adjoint {
  template <typename... A>
  static cudaError_t run(A... a) { return adjoint<T, N>(a...); }
};

template <template <typename, int> class Fn, typename... Args>
cudaError_t dispatch(DType t, int ndim, Args... args) {
  if (t == DType::F32 && ndim == 2) return Fn<float, 2>::run(args...);
  if (t == DType::F32 && ndim == 3) return Fn<float, 3>::run(args...);
  if (t == DType::F64 && ndim == 2) return Fn<double, 2>::run(args...);
  if (t == DType::F64 && ndim == 3) return Fn<double, 3>::run(args...);
  return cudaErrorInvalidValue;
}

}  // namespace

cudaError_t bdim_mix_forward(DType t, const Shape& s, const void* const* in,
                             const int64_t* in_envs, void* const* out, double h, int mover,
                             cudaStream_t stream) {
  return dispatch<Forward>(t, s.ndim, s, in, in_envs, out, h, mover, stream);
}

cudaError_t bdim_mix_adjoint(DType t, const Shape& s, const void* const* in,
                             const int64_t* in_envs, void* const* out, double h, int mover,
                             cudaStream_t stream) {
  return dispatch<Adjoint>(t, s.ndim, s, in, in_envs, out, h, mover, stream);
}

}  // namespace fluidcraft::kernels
