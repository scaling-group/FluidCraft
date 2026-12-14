// The marker-IB coupler (include/fluidcraft/step3d/ib_couple.h).

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "fluidcraft/step3d/ib_couple.h"

namespace fluidcraft::step3d {

namespace {

void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("ib_couple: ") + what + ": " + cudaGetErrorString(e));
}

constexpr int kThreads = 256;
constexpr int kDotBlocks = 512;   // the fixed partition of every inner product
constexpr int kMaxUnknowns = 2048;

unsigned blocks_for(int64_t n) { return static_cast<unsigned>(std::min<int64_t>((n + kThreads - 1) / kThreads, 65535)); }

// partial sums of x . y over a fixed partition: block b sums its contiguous chunk in index order, then a fixed tree
__global__ void dot_part(int64_t n, const double* __restrict__ x, const double* __restrict__ y, double* part) {
  __shared__ double sh[kThreads];
  const int64_t chunk = (n + kDotBlocks - 1) / kDotBlocks;
  const int64_t lo = blockIdx.x * chunk, hi = (lo + chunk < n) ? lo + chunk : n;
  double acc = 0.0;
  for (int64_t i = lo + threadIdx.x; i < hi; i += kThreads) acc += x[i] * y[i];
  sh[threadIdx.x] = acc;
  __syncthreads();
  for (int s = kThreads / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) part[blockIdx.x] = sh[0];
}

__global__ void axpy_k(int64_t n, double a, const double* __restrict__ x, double* __restrict__ y) {
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    y[i] += a * x[i];
}

// y = a x + b z
__global__ void lin_k(int64_t n, double a, const double* __restrict__ x, double b, const double* __restrict__ z,
                      double* __restrict__ y) {
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    y[i] = a * x[i] + (z ? b * z[i] : 0.0);
}

// r1 = s (-K p - div) on the live cells, 0 on the dead ones (A = -K on the live cells)
__global__ void pres_rows(int64_t n, const double* __restrict__ kp, const double* __restrict__ dv,
                          const unsigned char* __restrict__ dead, double s, double* __restrict__ out) {
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    out[i] = (dead && dead[i]) ? 0.0 : s * (-kp[i] - dv[i]);
}

// e_d -= g_d (three face arrays)
__global__ void sub3(int64_t n, double* e0, double* e1, double* e2, const double* g0, const double* g1,
                     const double* g2) {
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    e0[i] -= g0[i];
    e1[i] -= g1[i];
    e2[i] -= g2[i];
  }
}

// the 2D marker vector (M, 2) -> the device markers (M K, 3): copy c of marker j at j K + c, axis 0 zero, inactive
// markers zero
__global__ void pack3(int m, int K, const int* __restrict__ act, const double* __restrict__ F, double* __restrict__ F3) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= m * K) return;
  const int j = idx / K;
  const bool on = act[j] != 0;
  F3[3 * idx] = 0.0;
  F3[3 * idx + 1] = on ? F[2 * j] : 0.0;
  F3[3 * idx + 2] = on ? F[2 * j + 1] : 0.0;
}

// U (M, 3) = the mean of the K copies' interpolations (fixed order)
__global__ void average_k(int m, int K, const double* __restrict__ U3, double* __restrict__ U) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= 3 * m) return;
  const int j = idx / 3, e = idx % 3;
  double acc = 0.0;
  for (int c = 0; c < K; ++c) acc += U3[3 * (j * K + c) + e];
  U[idx] = acc / K;
}

// marker rows of the operator: s (U + C F - c1 Sf^T d) on active markers (U the interpolation of e - mu G p; the
// last term only with the structure block: fa[a] the free unknown of marker unknown a, or -1), s F otherwise
__global__ void marker_rows(int m, const int* __restrict__ act, const double* __restrict__ U3,
                            const double* __restrict__ C, const double* __restrict__ F, double s,
                            double* __restrict__ out, const int* __restrict__ fa = nullptr,
                            const double* __restrict__ d = nullptr, double c1 = 0.0) {
  const int a = blockIdx.x * blockDim.x + threadIdx.x;
  const int nm = 2 * m;
  if (a >= nm) return;
  const int j = a / 2, e = a % 2;
  if (!act[j]) {
    out[a] = s * F[a];
    return;
  }
  double v = U3[3 * j + 1 + e];
  if (C) {
    double cf = 0.0;
    for (int b = 0; b < nm; ++b) cf += C[static_cast<int64_t>(a) * nm + b] * (act[b / 2] ? F[b] : 0.0);
    v += cf;
  }
  if (fa && fa[a] >= 0) v -= c1 * d[fa[a]];
  out[a] = s * v;
}

// structure rows (block3): s (Kt d + c0 Sf F); af[k] the active marker unknown on free unknown k, or -1
__global__ void struct_rows(int nf, const double* __restrict__ Kt, const double* __restrict__ d,
                            const int* __restrict__ af, const double* __restrict__ F, double c0, double s,
                            double* __restrict__ out) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= nf) return;
  double acc = 0.0;
  for (int l = 0; l < nf; ++l) acc += Kt[static_cast<int64_t>(k) * nf + l] * d[l];
  if (af[k] >= 0) acc += c0 * F[af[k]];
  out[k] = s * acc;
}

// out = is r3 - c0 Sf z (the structure's right-hand side of the preconditioner's 2 x 2 block)
__global__ void struct_rhs(int nf, const double* __restrict__ r3, double is, const double* __restrict__ z,
                           const int* __restrict__ af, double c0, double* __restrict__ out) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= nf) return;
  out[k] = is * r3[k] - (af[k] >= 0 ? c0 * z[af[k]] : 0.0);
}

// out = r + c1 Sf^T y3
__global__ void marker_add(int nm, const int* __restrict__ fa, const double* __restrict__ y3, double c1,
                           const double* __restrict__ r, double* __restrict__ out) {
  const int a = blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= nm) return;
  out[a] = r[a] + (fa[a] >= 0 ? c1 * y3[fa[a]] : 0.0);
}

// the marker block's right-hand side in the preconditioner: r2 / s + U (active), r2 / s (inactive: the identity)
__global__ void prec_rhs(int m, const int* __restrict__ act, const double* __restrict__ r2, double is,
                         const double* __restrict__ U3, double* __restrict__ out) {
  const int a = blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= 2 * m) return;
  const int j = a / 2, e = a % 2;
  out[a] = act[j] ? is * r2[a] + U3[3 * j + 1 + e] : is * r2[a];
}

// b2 = V - E mixed on active markers, 0 otherwise
__global__ void marker_rhs(int m, const int* __restrict__ act, const double* __restrict__ V,
                           const double* __restrict__ U3, double* __restrict__ out) {
  const int a = blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= 2 * m) return;
  const int j = a / 2, e = a % 2;
  out[a] = act[j] ? V[a] - U3[3 * j + 1 + e] : 0.0;
}

// active markers keep x, inactive ones 0
__global__ void mask_markers(int m, const int* __restrict__ act, double* x) {
  const int a = blockIdx.x * blockDim.x + threadIdx.x;
  if (a < 2 * m && !act[a / 2]) x[a] = 0.0;
}

// fluidcraft.ref.markers.ib.roma
__device__ __forceinline__ double roma(double r) {
  const double a = fabs(r);
  if (a <= 0.5) return (1.0 + sqrt(fmax(1.0 - 3.0 * a * a, 0.0))) / 3.0;
  if (a <= 1.5) return (5.0 - 3.0 * a - sqrt(fmax(1.0 - 3.0 * (1.0 - a) * (1.0 - a), 0.0))) / 6.0;
  return 0.0;
}

struct TableDev {
  int q;
  double radius, h;
  int n0, n1, g0, g1;
  double c0, c1;
  const double* resp;  // (q^2, 2, 2, n0, n1)
};

// component e of the response of source slot `slot`, direction d, interpolated at the box point (y0, y1)
// (fluidcraft.ref.markers.ib.Transfer.interp on the table's box: component e on the lower e-faces)
__device__ double table_interp(const TableDev& t, int slot, int d, int e, double y0, double y1) {
  const double s0 = y0 / t.h - (e == 0 ? 0.0 : 0.5) + t.g0;
  const double s1 = y1 / t.h - (e == 1 ? 0.0 : 0.5) + t.g1;
  const int c0 = static_cast<int>(rint(s0)), c1 = static_cast<int>(rint(s1));
  const int64_t plane = static_cast<int64_t>(t.n0) * t.n1;
  const double* f = t.resp + ((static_cast<int64_t>(slot) * 2 + d) * 2 + e) * plane;
  double acc = 0.0;
  for (int k0 = -1; k0 <= 1; ++k0) {
    const int i0 = c0 + k0;
    const double w0 = roma(s0 - i0);
    for (int k1 = -1; k1 <= 1; ++k1) {
      const int i1 = c1 + k1;
      const double w = w0 * roma(s1 - i1);
      if (i0 < 0 || i0 >= t.n0 || i1 < 0 || i1 >= t.n1) continue;
      acc += w * f[static_cast<int64_t>(i0) * t.n1 + i1];
    }
  }
  return acc;
}

// B~ (fluidcraft.ref.markers.lattice_green.assemble, before the symmetrization): entry (i e, j d), one thread each
__global__ void btilde_k(TableDev t, int m, const double* __restrict__ X2, double* __restrict__ B) {
  const int nm = 2 * m;
  const int64_t idx = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (idx >= static_cast<int64_t>(nm) * nm) return;
  const int row = static_cast<int>(idx / nm), col = static_cast<int>(idx % nm);
  const int i = row / 2, e = row % 2, j = col / 2, d = col % 2;
  const double dx0 = X2[2 * i] - X2[2 * j], dx1 = X2[2 * i + 1] - X2[2 * j + 1];
  if (sqrt(dx0 * dx0 + dx1 * dx1) > t.radius) {
    B[idx] = 0.0;
    return;
  }
  const double fr0 = X2[2 * j] / t.h - floor(X2[2 * j] / t.h), fr1 = X2[2 * j + 1] / t.h - floor(X2[2 * j + 1] / t.h);
  const int k0 = min(max(static_cast<int>(floor(fr0 * t.q)), 0), t.q - 1);
  const int k1 = min(max(static_cast<int>(floor(fr1 * t.q)), 0), t.q - 1);
  const double src0 = t.c0 + (k0 + 0.5) / t.q * t.h, src1 = t.c1 + (k1 + 0.5) / t.q * t.h;
  B[idx] = table_interp(t, k0 * t.q + k1, d, e, src0 + dx0, src1 + dx1);
}

// A = (B + B^T) / 2 + C on the active pairs, the identity on inactive rows and columns (lower triangle used)
__global__ void finish_k(int m, const int* __restrict__ act, const double* __restrict__ B,
                         const double* __restrict__ C, double* __restrict__ A) {
  const int nm = 2 * m;
  const int64_t idx = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (idx >= static_cast<int64_t>(nm) * nm) return;
  const int r = static_cast<int>(idx / nm), c = static_cast<int>(idx % nm);
  if (!act[r / 2] || !act[c / 2]) {
    A[idx] = r == c ? 1.0 : 0.0;
    return;
  }
  double v = 0.5 * (B[idx] + B[static_cast<int64_t>(c) * nm + r]);
  if (C) v += C[idx];
  A[idx] = v;
}

// Cholesky (lower, in place), one block, column by column
__global__ void chol_k(int n, double* T, int* fail) {
  for (int c = 0; c < n; ++c) {
    if (threadIdx.x == 0) {
      const double d = T[static_cast<int64_t>(c) * n + c];
      if (!(d > 0.0)) *fail = c + 1;
      T[static_cast<int64_t>(c) * n + c] = sqrt(d);
    }
    __syncthreads();
    for (int i = c + 1 + threadIdx.x; i < n; i += blockDim.x) T[static_cast<int64_t>(i) * n + c] /= T[static_cast<int64_t>(c) * n + c];
    __syncthreads();
    for (int i = c + 1 + threadIdx.x; i < n; i += blockDim.x)
      for (int j = c + 1; j <= i; ++j)
        T[static_cast<int64_t>(i) * n + j] -= T[static_cast<int64_t>(i) * n + c] * T[static_cast<int64_t>(j) * n + c];
    __syncthreads();
  }
}

// x = (L L^T)^-1 r, one thread, fixed order
__global__ void chol_solve_k(int n, const double* __restrict__ T, const double* __restrict__ r, double* __restrict__ x) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  for (int i = 0; i < n; ++i) {
    double acc = r[i];
    for (int j = 0; j < i; ++j) acc -= T[static_cast<int64_t>(i) * n + j] * x[j];
    x[i] = acc / T[static_cast<int64_t>(i) * n + i];
  }
  for (int i = n - 1; i >= 0; --i) {
    double acc = x[i];
    for (int j = i + 1; j < n; ++j) acc -= T[static_cast<int64_t>(j) * n + i] * x[j];
    x[i] = acc / T[static_cast<int64_t>(i) * n + i];
  }
}

struct Buf {
  double* p = nullptr;
  void alloc(size_t n) { ck(cudaMalloc(&p, sizeof(double) * std::max<size_t>(n, 1)), "malloc"); }
  ~Buf() { cudaFree(p); }
};

// dense host Cholesky (lower, in place) and solve
void host_chol(int n, std::vector<double>& T) {
  for (int c = 0; c < n; ++c) {
    double d = T[static_cast<size_t>(c) * n + c];
    for (int k = 0; k < c; ++k) d -= T[static_cast<size_t>(c) * n + k] * T[static_cast<size_t>(c) * n + k];
    if (!(d > 0.0)) throw std::runtime_error("ib_couple: structure tangent not positive definite");
    const double l = std::sqrt(d);
    T[static_cast<size_t>(c) * n + c] = l;
    for (int i = c + 1; i < n; ++i) {
      double v = T[static_cast<size_t>(i) * n + c];
      for (int k = 0; k < c; ++k) v -= T[static_cast<size_t>(i) * n + k] * T[static_cast<size_t>(c) * n + k];
      T[static_cast<size_t>(i) * n + c] = v / l;
    }
  }
}

void host_solve(int n, const std::vector<double>& L, std::vector<double>& x) {
  for (int i = 0; i < n; ++i) {
    double acc = x[i];
    for (int j = 0; j < i; ++j) acc -= L[static_cast<size_t>(i) * n + j] * x[j];
    x[i] = acc / L[static_cast<size_t>(i) * n + i];
  }
  for (int i = n - 1; i >= 0; --i) {
    double acc = x[i];
    for (int j = i + 1; j < n; ++j) acc -= L[static_cast<size_t>(j) * n + i] * x[j];
    x[i] = acc / L[static_cast<size_t>(i) * n + i];
  }
}

}  // namespace

struct IbCoupler::Impl {
  const Flow& flow;
  IbCoupleConfig c;
  int M = 0, nm = 0, K = 1;   // K: device copies of each marker (one per plane pair along axis 0)
  int64_t N = 0, L = 0, Lmax = 0;   // L: the Krylov length of the current solve (N + 2M, + nf with block3)
  double h = 0.0;
  int nx[3] = {0, 0, 0};
  std::unique_ptr<IbMarkers> mk;
  std::unique_ptr<IbBeam> beam;
  TableDev td{};
  Buf resp, Vb, Zb, xv, bv, wv, tv;          // FGMRES (L each; V (m + 1) L, Z m L)
  Buf e0, e1, e2, g0, g1, g2, kp, dv;         // field scratch (N each)
  Buf F3, U3, X3, Ua, X2, Vm, Cm, Bm, Am, rm, ym; // marker scratch
  Buf Fk[2];                                  // the stage solutions F1, F2 (2 M)
  // block3: nf free structure unknowns in the Krylov vector during stage-2 solves
  int nf = 0, s3on = 0;
  double s3 = 1.0, c1s = 0.0;   // c1s = gamma / (beta dt)
  Buf Ktd, Kfd, t3, rm2;
  int* fa_d = nullptr;   // (2M) free unknown of each active marker unknown, or -1
  int* af_d = nullptr;   // (nf) active marker unknown on each free unknown, or -1
  std::vector<int> fa_h, af_h;
  Buf part;
  int* act = nullptr;
  int* fail = nullptr;
  double count_live = 0.0;
  int compatible = 0;
  const unsigned char* dead = nullptr;
  std::vector<double> hpart;
  // markers and structure (host)
  std::vector<double> Xp, Vp;                  // prescribed (M, 2)
  std::vector<double> q, v, a, F2host;
  std::vector<int> fixed, free_idx, free_of;   // free_of[k]: position of unknown k among the free ones, or -1
  bool have_C = false;
  // step state
  std::vector<double> qp, qn;
  IbStepInfo info, cur;

  Impl(const Flow& f, const IbCoupleConfig& cfg) : flow(f), c(cfg) {}

  cudaStream_t st = nullptr;

  double dot(const double* x, const double* y, int64_t n) {
    dot_part<<<kDotBlocks, kThreads, 0, st>>>(n, x, y, part.p);
    ck(cudaGetLastError(), "dot");
    ck(cudaMemcpyAsync(hpart.data(), part.p, sizeof(double) * kDotBlocks, cudaMemcpyDeviceToHost, st), "dot copy");
    ck(cudaStreamSynchronize(st), "dot sync");
    double s = 0.0;
    for (int b = 0; b < kDotBlocks; ++b) s += hpart[b];
    return s;
  }

  // Ua (M, 3) = E u averaged over the copies
  void interp(const double* u0, const double* u1, const double* u2) {
    mk->interp(u0, u1, u2, U3.p, st);
    average_k<<<(3 * M + 127) / 128, 128, 0, st>>>(M, K, U3.p, Ua.p);
    ck(cudaGetLastError(), "average");
  }

  void axpy(double a_, const double* x, double* y, int64_t n) {
    axpy_k<<<blocks_for(n), kThreads, 0, st>>>(n, a_, x, y);
    ck(cudaGetLastError(), "axpy");
  }

  void lin(double a_, const double* x, double b_, const double* z, double* y, int64_t n) {
    lin_k<<<blocks_for(n), kThreads, 0, st>>>(n, a_, x, b_, z, y);
    ck(cudaGetLastError(), "lin");
  }

  // the stage's data during one solve
  double s1 = 1.0, s2 = 1.0;
  const double* Cuse = nullptr;

  // out = op(x) (fluidcraft.ref.markers.block_fgmres.solve_stage op)
  void op(Recorder& r, const double* x, double* out) {
    const double* p = x;
    const double* F = x + N;
    pack3<<<(M * K + 127) / 128, 128, 0, st>>>(M, K, act, F, F3.p);
    mk->spread(F3.p, e0.p, e1.p, e2.p, 0, st);
    flow.poisson()->record_apply(st, p, kp.p);
    flow.record_divergence(r, e0.p, e1.p, e2.p, dv.p);
    pres_rows<<<blocks_for(N), kThreads, 0, st>>>(N, kp.p, dv.p, dead, s1, out);
    flow.record_gradient(r, p, g0.p, g1.p, g2.p);
    sub3<<<blocks_for(N), kThreads, 0, st>>>(N, e0.p, e1.p, e2.p, g0.p, g1.p, g2.p);
    interp(e0.p, e1.p, e2.p);
    if (s3on) {
      const double* d = x + N + nm;
      marker_rows<<<(nm + 127) / 128, 128, 0, st>>>(M, act, Ua.p, nullptr, F, s2, out + N, fa_d, d, c1s);
      struct_rows<<<(nf + 127) / 128, 128, 0, st>>>(nf, Ktd.p, d, af_d, F, c.c0, s3, out + N + nm);
    } else {
      marker_rows<<<(nm + 127) / 128, 128, 0, st>>>(M, act, Ua.p, Cuse, F, s2, out + N);
    }
    ck(cudaGetLastError(), "op");
  }

  // z = prec(v)
  void prec(Recorder& r, const double* vin, double* z) {
    double* y1 = z;
    double* y2 = z + N;
    lin(1.0 / s1, vin, 0.0, nullptr, tv.p, N);                // r1 / s1
    flow.poisson()->record_vcycle(st, tv.p, kp.p);            // M r ~ K^-1 r = -A^-1 r
    lin(-1.0, kp.p, 0.0, nullptr, y1, N);
    if (compatible) flow.poisson()->record_live_mean(st, y1);
    flow.record_gradient(r, y1, g0.p, g1.p, g2.p);
    interp(g0.p, g1.p, g2.p);
    prec_rhs<<<(nm + 127) / 128, 128, 0, st>>>(M, act, vin + N, 1.0 / s2, Ua.p, rm.p);
    chol_solve_k<<<1, 32, 0, st>>>(nm, Am.p, rm.p, ym.p);
    if (s3on) {  // the 2 x 2 block [B~, -c1 Sf^T; c0 Sf, Kt] through K_eff (fluidcraft.ref.markers.block_fgmres.solve_stage3)
      double* y3 = z + N + nm;
      struct_rhs<<<(nf + 127) / 128, 128, 0, st>>>(nf, vin + N + nm, 1.0 / s3, ym.p, af_d, c.c0, t3.p);
      chol_solve_k<<<1, 32, 0, st>>>(nf, Kfd.p, t3.p, y3);
      marker_add<<<(nm + 127) / 128, 128, 0, st>>>(nm, fa_d, y3, c1s, rm.p, rm2.p);
      chol_solve_k<<<1, 32, 0, st>>>(nm, Am.p, rm2.p, ym.p);
    }
    // inactive markers: y2 = r2 / s2 (the identity rows of A)
    ck(cudaMemcpyAsync(y2, ym.p, sizeof(double) * nm, cudaMemcpyDeviceToDevice, st), "y2");
    ck(cudaGetLastError(), "prec");
  }

  // (B~ + C) for the current marker positions, factored
  void factor(const std::vector<double>* C) {
    btilde_k<<<static_cast<unsigned>((static_cast<int64_t>(nm) * nm + kThreads - 1) / kThreads), kThreads, 0, st>>>(
        td, M, X2.p, Bm.p);
    const double* cd = nullptr;
    if (C) {
      ck(cudaMemcpyAsync(Cm.p, C->data(), sizeof(double) * nm * nm, cudaMemcpyHostToDevice, st), "C");
      cd = Cm.p;
    }
    finish_k<<<static_cast<unsigned>((static_cast<int64_t>(nm) * nm + kThreads - 1) / kThreads), kThreads, 0, st>>>(
        M, act, Bm.p, cd, Am.p);
    ck(cudaMemsetAsync(fail, 0, sizeof(int), st), "fail");
    chol_k<<<1, kThreads, 0, st>>>(nm, Am.p, fail);
    int hf = 0;
    ck(cudaMemcpyAsync(&hf, fail, sizeof(int), cudaMemcpyDeviceToHost, st), "fail copy");
    ck(cudaStreamSynchronize(st), "factor");
    if (hf) throw std::runtime_error("ib_couple: B~ + C not positive definite (column " + std::to_string(hf - 1) + ")");
    Cuse = C ? Cm.p : nullptr;
  }

  // marker positions (M, 2) -> the device (the plane's axis-0 coordinate x0)
  void set_positions(const std::vector<double>& X) {
    std::vector<double> X3h(3 * static_cast<size_t>(M) * K);
    for (int j = 0; j < M; ++j)
      for (int cc = 0; cc < K; ++cc) {
        const size_t i = static_cast<size_t>(j) * K + cc;
        X3h[3 * i] = (2 * cc + 1) * h;      // s = 1/2 along axis 0: weights 1/2 on planes 2 cc and 2 cc + 1
        X3h[3 * i + 1] = X[2 * j];
        X3h[3 * i + 2] = X[2 * j + 1];
      }
    ck(cudaMemcpyAsync(X2.p, X.data(), sizeof(double) * nm, cudaMemcpyHostToDevice, st), "X2");
    mk->set_positions_host(X3h.data(), M * K, st);
    ck(cudaStreamSynchronize(st), "positions");
  }

  // One stage solve with the positions already set: V (2M, host), the stage's mixed field, the warm start in phi
  // (the flow's stage potential) and Fk[k] (the marker start); F into Fk[k], phi in place. Returns the iterations.
  // block3: R0f (the structure residual on the free unknowns) adds the third block; dq comes back in dq_out.
  int solve(Recorder& r, int k, const std::vector<double>& V, const std::string& mixed, double* phi,
            const std::vector<double>* R0f = nullptr, std::vector<double>* dq_out = nullptr) {
    s3on = R0f != nullptr;
    L = N + nm + (s3on ? nf : 0);
    const std::string mp = flow.field(mixed);
    const double* m0 = static_cast<const double*>(flow.device(mp + "0"));
    const double* m1 = static_cast<const double*>(flow.device(mp + "1"));
    const double* m2 = static_cast<const double*>(flow.device(mp + "2"));
    // b = [s1 D mixed ; s2 (V - E mixed)]
    double* b1 = bv.p;
    double* b2 = bv.p + N;
    flow.record_divergence(r, m0, m1, m2, b1);
    interp(m0, m1, m2);
    ck(cudaMemcpyAsync(Vm.p, V.data(), sizeof(double) * nm, cudaMemcpyHostToDevice, st), "V");
    marker_rhs<<<(nm + 127) / 128, 128, 0, st>>>(M, act, Vm.p, Ua.p, b2);
    const double nb1 = dot(b1, b1, N), nb2 = dot(b2, b2, nm);
    int nact = 0;
    for (int j = 0; j < M; ++j) nact += c.active[j] ? 1 : 0;
    const double w1 = h / std::sqrt(count_live), w2 = 1.0 / std::sqrt(std::max(2.0 * nact, 1.0));
    double nb3 = 0.0, w3 = 0.0;
    if (s3on) {
      for (int i = 0; i < nf; ++i) nb3 += (*R0f)[i] * (*R0f)[i];
      w3 = 1.0 / (c.c0 * std::sqrt(std::max(static_cast<double>(nf), 1.0)));
    }
    const double bn = std::sqrt(w1 * w1 * nb1 + w2 * w2 * nb2 + w3 * w3 * nb3);
    const double sb = bn > 0.0 ? 1.0 / bn : 1.0;
    s1 = w1 * sb;
    s2 = w2 * sb;
    s3 = w3 * sb;
    lin(s1, b1, 0.0, nullptr, b1, N);
    lin(s2, b2, 0.0, nullptr, b2, nm);
    if (s3on) {  // b3 = -s3 R0f; the start dq = 0
      std::vector<double> b3(nf);
      for (int i = 0; i < nf; ++i) b3[i] = -s3 * (*R0f)[i];
      ck(cudaMemcpyAsync(bv.p + N + nm, b3.data(), sizeof(double) * nf, cudaMemcpyHostToDevice, st), "b3");
      ck(cudaMemsetAsync(xv.p + N + nm, 0, sizeof(double) * nf, st), "dq0");
      ck(cudaStreamSynchronize(st), "b3 sync");
    }
    // x0 = [phi ; F_k masked]
    ck(cudaMemcpyAsync(xv.p, phi, sizeof(double) * N, cudaMemcpyDeviceToDevice, st), "x0");
    ck(cudaMemcpyAsync(xv.p + N, Fk[k].p, sizeof(double) * nm, cudaMemcpyDeviceToDevice, st), "F0");
    mask_markers<<<(nm + 127) / 128, 128, 0, st>>>(M, act, xv.p + N);
    const int its = fgmres(r);
    // the true residual
    op(r, xv.p, wv.p);
    lin(1.0, bv.p, -1.0, wv.p, wv.p, L);
    const double rt = std::sqrt(dot(wv.p, wv.p, L));
    cur.true_residual = std::max(cur.true_residual, rt);
    cur.vcycles += its;
    ck(cudaMemcpyAsync(phi, xv.p, sizeof(double) * N, cudaMemcpyDeviceToDevice, st), "phi");
    ck(cudaMemcpyAsync(Fk[k].p, xv.p + N, sizeof(double) * nm, cudaMemcpyDeviceToDevice, st), "F");
    mask_markers<<<(nm + 127) / 128, 128, 0, st>>>(M, act, Fk[k].p);
    if (s3on && dq_out) {
      dq_out->resize(nf);
      ck(cudaMemcpyAsync(dq_out->data(), xv.p + N + nm, sizeof(double) * nf, cudaMemcpyDeviceToHost, st), "dq");
    }
    // the flow's solve record: iterations, r.r, b.b (relres = the true residual)
    const double rec[3] = {static_cast<double>(its), rt * rt, 1.0};
    double* res = static_cast<double*>(flow.device("res")) + 3 * k;
    ck(cudaMemcpyAsync(res, rec, sizeof(rec), cudaMemcpyHostToDevice, st), "res");
    ck(cudaStreamSynchronize(st), "solve");
    s3on = 0;
    L = N + nm;
    return its;
  }

  // fluidcraft.ref.markers.block_fgmres.fgmres on (xv, bv); returns the iterations
  int fgmres(Recorder& r) {
    const int m = c.m;
    double* V = Vb.p;
    double* Z = Zb.p;
    int its = 0;
    double res = INFINITY;
    std::vector<double> H(static_cast<size_t>(m + 1) * m), cs(m), sn(m), g(m + 1), y(m);
    while (res > c.tol && its < m * c.max_cycles) {
      op(r, xv.p, wv.p);
      lin(1.0, bv.p, -1.0, wv.p, V, L);                       // r = b - op(x)
      const double beta = std::sqrt(dot(V, V, L));
      lin(beta > 0.0 ? 1.0 / beta : 1.0, V, 0.0, nullptr, V, L);
      std::fill(H.begin(), H.end(), 0.0);
      std::fill(g.begin(), g.end(), 0.0);
      g[0] = beta;
      res = beta;
      int j = 0;
      while (j < m && res > c.tol) {
        double* vj = V + static_cast<int64_t>(j) * L;
        double* zj = Z + static_cast<int64_t>(j) * L;
        prec(r, vj, zj);
        op(r, zj, wv.p);
        std::vector<double> hcol(m + 1, 0.0);
        for (int i = 0; i <= j; ++i) {
          const double* vi = V + static_cast<int64_t>(i) * L;
          const double hij = dot(wv.p, vi, L);
          axpy(-hij, vi, wv.p, L);
          hcol[i] = hij;
        }
        const double hn = std::sqrt(dot(wv.p, wv.p, L));
        hcol[j + 1] = hn;
        lin(hn > 0.0 ? 1.0 / hn : 1.0, wv.p, 0.0, nullptr, V + static_cast<int64_t>(j + 1) * L, L);
        for (int i = 0; i < j; ++i) {
          const double a_ = hcol[i], b_ = hcol[i + 1];
          hcol[i] = cs[i] * a_ + sn[i] * b_;
          hcol[i + 1] = -sn[i] * a_ + cs[i] * b_;
        }
        const double a_ = hcol[j], b_ = hcol[j + 1];
        const double den = std::sqrt(a_ * a_ + b_ * b_);
        const double cj = den > 0.0 ? a_ / den : 1.0, sj = den > 0.0 ? b_ / den : 0.0;
        hcol[j] = den;
        hcol[j + 1] = 0.0;
        cs[j] = cj;
        sn[j] = sj;
        const double gj = g[j];
        g[j] = cj * gj;
        g[j + 1] = -sj * gj;
        for (int i = 0; i <= m; ++i) H[static_cast<size_t>(i) * m + j] = hcol[i];
        ++j;
        res = std::fabs(g[j]);
      }
      // y = H[:j, :j]^-1 g[:j] (upper triangular), x += Z y
      for (int i = j - 1; i >= 0; --i) {
        double acc = g[i];
        for (int k = i + 1; k < j; ++k) acc -= H[static_cast<size_t>(i) * m + k] * y[k];
        y[i] = acc / H[static_cast<size_t>(i) * m + i];
      }
      for (int i = 0; i < j; ++i) axpy(y[i], Z + static_cast<int64_t>(i) * L, xv.p, L);
      its += j;
      if (!std::isfinite(res)) break;
    }
    return its;
  }

  // ---------------------------------------------------------------- structure (fluidcraft.ref.markers.ib.make_ib_fsi)
  int nq() const { return static_cast<int>(q.size()); }
  double accel(int i, const std::vector<double>& qn1) const {
    const double dt = c.dt;
    return (qn1[i] - q[i] - dt * v[i] - dt * dt * (0.5 - c.beta) * a[i]) / (c.beta * dt * dt);
  }
  double velocity(int i, const std::vector<double>& qn1) const {
    return v[i] + c.dt * ((1.0 - c.gamma) * a[i] + c.gamma * accel(i, qn1));
  }

  void pre_step() {
    cur = IbStepInfo{};
    if (!c.structure) {
      set_positions(Xp);
      return;
    }
    const int n = nq();
    qp.assign(n, 0.0);
    const double dt = c.dt;
    for (int i = 0; i < n; ++i) qp[i] = fixed[i] ? q[i] : q[i] + dt * v[i] + dt * dt * (0.5 - c.beta) * a[i];
    std::vector<double> X(nm);
    for (int k2 = 0; k2 < nm; ++k2) X[k2] = qp[c.marker_dofs[k2]];
    set_positions(X);
  }

  std::vector<double> stage1_velocity() const {
    if (!c.structure) return Vp;
    std::vector<double> V(nm);
    for (int k2 = 0; k2 < nm; ++k2) {
      const int i = c.marker_dofs[k2];
      V[k2] = fixed[i] ? 0.0 : velocity(i, qp);
    }
    return V;
  }

  void stage(Recorder& r, int k) {
    double* phi = static_cast<double*>(flow.device(flow.field(k ? "phi2" : "phi1")));
    const std::string mixed = k ? "mixed2" : "mixed1";
    if (k == 0) {
      factor(nullptr);
      cur.stage1_krylov = solve(r, 0, stage1_velocity(), mixed, phi);
      return;
    }
    if (!c.structure) {
      factor(nullptr);
      ck(cudaMemcpyAsync(Fk[1].p, Fk[0].p, sizeof(double) * nm, cudaMemcpyDeviceToDevice, st), "F start");
      cur.krylov.push_back(solve(r, 1, Vp, mixed, phi));
      cur.nonlinear = 1;
      return;
    }
    newton(r, phi, mixed);
  }

  void newton(Recorder& r, double* phi, const std::string& mixed) {
    const int n = nq(), nf = static_cast<int>(free_idx.size());
    const double dt = c.dt, am = c.am, af = c.af, beta = c.beta;
    const double c1 = c.gamma / (beta * dt);
    std::vector<double> F1(nm), F2(nm);
    ck(cudaMemcpyAsync(F1.data(), Fk[0].p, sizeof(double) * nm, cudaMemcpyDeviceToHost, st), "F1");
    ck(cudaStreamSynchronize(st), "F1 sync");
    // the stage-2 marker start: the previous step's F2 (fluidcraft.ref.markers.ib outer_block takes F2 of the last iteration)
    std::vector<double> qk = qp;
    std::vector<double> fint, K;
    cur.converged = 0;
    for (int it = 1; it <= c.nl_maxit; ++it) {
      std::vector<double> X(nm), V(nm), ak(n), qa(n);
      for (int i = 0; i < n; ++i) {
        ak[i] = accel(i, qk);
        qa[i] = (1.0 - af) * qk[i] + af * q[i];
      }
      for (int k2 = 0; k2 < nm; ++k2) {
        const int i = c.marker_dofs[k2];
        X[k2] = qk[i];
        V[k2] = c.active[k2 / 2] ? velocity(i, qk) : 0.0;
      }
      beam->internal(qa, fint, K);
      // R0 = M ((1 - am) ak + am a) + fint(qa) - load + c0 S (F1 / 2)
      std::vector<double> R0(n);
      for (int i = 0; i < n; ++i) {
        double acc = 0.0;
        for (int j = 0; j < n; ++j) acc += c.mass[static_cast<size_t>(i) * n + j] * ((1.0 - am) * ak[j] + am * a[j]);
        R0[i] = acc + fint[i] - c.load[i];
      }
      for (int k2 = 0; k2 < nm; ++k2)
        if (c.active[k2 / 2]) R0[c.marker_dofs[k2]] += c.c0 * 0.5 * F1[k2];
      // kt on the free unknowns, factored
      std::vector<double> T(static_cast<size_t>(nf) * nf);
      for (int a_ = 0; a_ < nf; ++a_)
        for (int b_ = 0; b_ < nf; ++b_) {
          const int i = free_idx[a_], j = free_idx[b_];
          T[static_cast<size_t>(a_) * nf + b_] = c.mass[static_cast<size_t>(i) * n + j] * ((1.0 - am) / (beta * dt * dt)) +
                                                 (1.0 - af) * K[static_cast<size_t>(i) * n + j];
        }
      if (c.block3) {
        std::vector<double> rf(nf);
        for (int a_ = 0; a_ < nf; ++a_) rf[a_] = R0[free_idx[a_]];
        set_positions(X);  // the structure as a third block: K^ uploaded, K_eff factored, dq from FGMRES
        factor(nullptr);   // B~ alone (Am)
        std::vector<double> Ah(static_cast<size_t>(nm) * nm);
        ck(cudaMemcpy(Ah.data(), Am.p, sizeof(double) * nm * nm, cudaMemcpyDeviceToHost), "B~ factor");
        const std::vector<double>& Kt = T;   // the tangent on the free unknowns, not factored (it may be indefinite)
        std::vector<double> Ke = Kt;
        for (int l = 0; l < nf; ++l) {
          if (af_h[l] < 0) continue;
          std::vector<double> col(nm, 0.0);
          col[af_h[l]] = 1.0;
          host_solve(nm, Ah, col);   // B~^-1 e_a (the lower Cholesky factor of B~)
          for (int k2 = 0; k2 < nf; ++k2)
            if (af_h[k2] >= 0) Ke[static_cast<size_t>(k2) * nf + l] += c.c0 * c1 * col[af_h[k2]];
        }
        for (int a_ = 0; a_ < nf; ++a_)   // symmetric part (B~ is symmetric; rounding only)
          for (int b_ = 0; b_ < a_; ++b_) {
            const double v_ = 0.5 * (Ke[static_cast<size_t>(a_) * nf + b_] + Ke[static_cast<size_t>(b_) * nf + a_]);
            Ke[static_cast<size_t>(a_) * nf + b_] = Ke[static_cast<size_t>(b_) * nf + a_] = v_;
          }
        host_chol(nf, Ke);   // throws if K_eff is not positive definite
        ck(cudaMemcpyAsync(Ktd.p, Kt.data(), sizeof(double) * nf * nf, cudaMemcpyHostToDevice, st), "Kt");
        ck(cudaMemcpyAsync(Kfd.p, Ke.data(), sizeof(double) * nf * nf, cudaMemcpyHostToDevice, st), "Keff");
        if (it == 1) ck(cudaMemcpyAsync(Fk[1].p, F2host.data(), sizeof(double) * nm, cudaMemcpyHostToDevice, st), "F2 start");
        std::vector<double> V0(nm), dqf;
        for (int a_ = 0; a_ < nm; ++a_) V0[a_] = V[a_];
        cur.krylov.push_back(solve(r, 1, V0, mixed, phi, &rf, &dqf));
        ck(cudaMemcpyAsync(F2.data(), Fk[1].p, sizeof(double) * nm, cudaMemcpyDeviceToHost, st), "F2");
        ck(cudaStreamSynchronize(st), "F2 sync");
        qn = qk;
        double dqm = 0.0, xm = 0.0;
        std::vector<double> dq(n, 0.0);
        for (int a_ = 0; a_ < nf; ++a_) dq[free_idx[a_]] = dqf[a_];
        for (int i = 0; i < n; ++i) qn[i] = qk[i] + dq[i];
        for (int k2 = 0; k2 < nm; ++k2) {
          dqm += dq[c.marker_dofs[k2]] * dq[c.marker_dofs[k2]];
          xm += X[k2] * X[k2];
        }
        const double rel = std::sqrt(dqm) / std::max(std::sqrt(xm), 1e-30);
        cur.rel.push_back(rel);
        cur.nonlinear = it;
        F2host = F2;
        if (!std::isfinite(rel)) break;
        if (rel <= c.nl_tol) {
          cur.converged = 1;
          break;
        }
        qk = qn;
        continue;
      }
      host_chol(nf, T);
      // kinv columns of the markers' free unknowns: cm = c0 c1 Sf^T kt^-1 Sf; Vt = V - c1 Sf^T kt^-1 R0
      std::vector<double> rf(nf);
      for (int a_ = 0; a_ < nf; ++a_) rf[a_] = R0[free_idx[a_]];
      std::vector<double> kr = rf;
      host_solve(nf, T, kr);
      std::vector<double> Cmat(static_cast<size_t>(nm) * nm, 0.0);
      std::vector<std::vector<double>> col(nm);
      for (int b_ = 0; b_ < nm; ++b_) {
        const int fb = free_of[c.marker_dofs[b_]];
        if (fb < 0 || !c.active[b_ / 2]) continue;
        col[b_].assign(nf, 0.0);
        col[b_][fb] = 1.0;
        host_solve(nf, T, col[b_]);
      }
      for (int a_ = 0; a_ < nm; ++a_) {
        const int fa = free_of[c.marker_dofs[a_]];
        if (fa < 0 || !c.active[a_ / 2]) continue;
        for (int b_ = 0; b_ < nm; ++b_)
          if (!col[b_].empty()) Cmat[static_cast<size_t>(a_) * nm + b_] = c.c0 * c1 * col[b_][fa];
      }
      std::vector<double> Vt(nm);
      for (int a_ = 0; a_ < nm; ++a_) {
        const int fa = free_of[c.marker_dofs[a_]];
        Vt[a_] = V[a_] - ((fa >= 0 && c.active[a_ / 2]) ? c1 * kr[fa] : 0.0);
      }
      set_positions(X);
      factor(&Cmat);
      if (it == 1) ck(cudaMemcpyAsync(Fk[1].p, F2host.data(), sizeof(double) * nm, cudaMemcpyHostToDevice, st), "F2 start");
      cur.krylov.push_back(solve(r, 1, Vt, mixed, phi));
      ck(cudaMemcpyAsync(F2.data(), Fk[1].p, sizeof(double) * nm, cudaMemcpyDeviceToHost, st), "F2");
      ck(cudaStreamSynchronize(st), "F2 sync");
      // dq_free = -kt^-1 (R0_free + c0 Sf F2)
      std::vector<double> dqf = rf;
      for (int a_ = 0; a_ < nm; ++a_) {
        const int fa = free_of[c.marker_dofs[a_]];
        if (fa >= 0 && c.active[a_ / 2]) dqf[fa] += c.c0 * F2[a_];
      }
      host_solve(nf, T, dqf);
      qn = qk;
      double dqm = 0.0, xm = 0.0;
      std::vector<double> dq(n, 0.0);
      for (int a_ = 0; a_ < nf; ++a_) dq[free_idx[a_]] = -dqf[a_];
      for (int i = 0; i < n; ++i) qn[i] = qk[i] + dq[i];
      for (int k2 = 0; k2 < nm; ++k2) {
        dqm += dq[c.marker_dofs[k2]] * dq[c.marker_dofs[k2]];
        xm += X[k2] * X[k2];
      }
      const double rel = std::sqrt(dqm) / std::max(std::sqrt(xm), 1e-30);
      cur.rel.push_back(rel);
      cur.nonlinear = it;
      F2host = F2;
      if (!std::isfinite(rel)) break;
      if (rel <= c.nl_tol) {
        cur.converged = 1;
        break;
      }
      qk = qn;
    }
  }

  void post_step() {
    if (c.structure) {
      const int n = nq();
      std::vector<double> an(n), vn(n);
      for (int i = 0; i < n; ++i) {
        an[i] = fixed[i] ? 0.0 : accel(i, qn);
        vn[i] = fixed[i] ? 0.0 : velocity(i, qn);
      }
      q = qn;
      v = vn;
      a = an;
    } else {
      F2host.resize(nm);
      ck(cudaMemcpyAsync(F2host.data(), Fk[1].p, sizeof(double) * nm, cudaMemcpyDeviceToHost, st), "F2");
      ck(cudaStreamSynchronize(st), "F2 sync");
    }
    info = cur;
  }
};

IbCoupler::IbCoupler(const Flow& flow, const IbCoupleConfig& cfg) : im(std::make_unique<Impl>(flow, cfg)) {
  Impl& s = *im;
  const IbCoupleConfig& c = s.c;
  s.M = c.markers;
  s.nm = 2 * s.M;
  if (s.M <= 0) throw std::invalid_argument("IbCoupler: no markers");
  if (s.nm > kMaxUnknowns) throw std::invalid_argument("IbCoupler: at most 1024 markers (dense B~ + C)");
  if (static_cast<int>(c.active.size()) != s.M) throw std::invalid_argument("IbCoupler: active must have M entries");
  if (c.m < 1) throw std::invalid_argument("IbCoupler: m >= 1");
  poisson3d::Solver* ps = flow.poisson();
  if (!ps) throw std::invalid_argument("IbCoupler: the flow has no Poisson solver");
  s.compatible = c.compatible;
  for (int d = 0; d < 3; ++d) s.nx[d] = c.n[d];
  if (s.nx[0] < 2 || s.nx[0] % 2 || !c.periodic[0])
    throw std::invalid_argument("IbCoupler: only 2D cases so far: n[0] even, periodic, fields uniform along axis 0");
  s.K = s.nx[0] / 2;
  if (!(c.h > 0.0)) throw std::invalid_argument("IbCoupler: h");
  s.h = c.h;
  s.N = static_cast<int64_t>(s.nx[0]) * s.nx[1] * s.nx[2];
  s.L = s.N + s.nm;
  s.Lmax = s.L;
  // the markers on the flow's grid
  IbGrid g;
  for (int d = 0; d < 3; ++d) {
    g.n[d] = s.nx[d];
    g.periodic[d] = c.periodic[d];
  }
  g.h = s.h;
  for (int d = 0; d < 3; ++d) g.ghost[d] = c.ghost[d];
  s.mk = std::make_unique<IbMarkers>(g, s.M * s.K);
  // the table
  const IbTable& t = c.table;
  const size_t tsz = static_cast<size_t>(t.q) * t.q * 4 * t.shape[0] * t.shape[1];
  if (t.responses.size() != tsz) throw std::invalid_argument("IbCoupler: table responses of the wrong size");
  s.resp.alloc(tsz);
  ck(cudaMemcpy(s.resp.p, t.responses.data(), sizeof(double) * tsz, cudaMemcpyHostToDevice), "table");
  s.td = TableDev{t.q, t.radius, s.h, t.shape[0], t.shape[1], t.ghost[0], t.ghost[1], t.centre[0], t.centre[1], s.resp.p};
  // buffers
  if (c.block3) {
    if (!c.structure) throw std::invalid_argument("IbCoupler: block3 needs the structure");
    int nfree = 0;
    for (int v_ : c.beam.fixed) nfree += v_ ? 0 : 1;
    s.nf = nfree;
    s.Lmax = s.N + s.nm + s.nf;
    s.c1s = c.gamma / (c.beta * c.dt);
  }
  s.Vb.alloc(static_cast<size_t>(c.m + 1) * s.Lmax);
  s.Zb.alloc(static_cast<size_t>(c.m) * s.Lmax);
  for (Buf* b : {&s.xv, &s.bv, &s.wv}) b->alloc(s.Lmax);
  for (Buf* b : {&s.tv, &s.e0, &s.e1, &s.e2, &s.g0, &s.g1, &s.g2, &s.kp, &s.dv}) b->alloc(s.N);
  s.F3.alloc(3 * static_cast<size_t>(s.M) * s.K);
  s.U3.alloc(3 * static_cast<size_t>(s.M) * s.K);
  s.X3.alloc(3 * static_cast<size_t>(s.M) * s.K);
  s.Ua.alloc(3 * s.M);
  s.X2.alloc(s.nm);
  s.Vm.alloc(s.nm);
  s.rm.alloc(s.nm);
  s.ym.alloc(s.nm);
  s.Fk[0].alloc(s.nm);
  s.Fk[1].alloc(s.nm);
  ck(cudaMemset(s.Fk[0].p, 0, sizeof(double) * s.nm), "F1 zero");
  ck(cudaMemset(s.Fk[1].p, 0, sizeof(double) * s.nm), "F2 zero");
  const size_t mm = static_cast<size_t>(s.nm) * s.nm;
  s.Cm.alloc(mm);
  s.Bm.alloc(mm);
  s.Am.alloc(mm);
  s.part.alloc(kDotBlocks);
  s.hpart.assign(kDotBlocks, 0.0);
  ck(cudaMalloc(&s.act, sizeof(int) * s.M), "act");
  ck(cudaMemcpy(s.act, c.active.data(), sizeof(int) * s.M, cudaMemcpyHostToDevice), "act copy");
  ck(cudaMalloc(&s.fail, sizeof(int)), "fail");
  s.F2host.assign(s.nm, 0.0);
  s.Xp.assign(s.nm, 0.0);
  s.Vp.assign(s.nm, 0.0);
  if (c.structure) {
    s.beam = std::make_unique<IbBeam>(c.beam);
    const int n = s.beam->unknowns();
    if (static_cast<int>(c.mass.size()) != n * n || static_cast<int>(c.load.size()) != n ||
        static_cast<int>(c.marker_dofs.size()) != s.nm || static_cast<int>(c.beam.fixed.size()) != n)
      throw std::invalid_argument("IbCoupler: structure arrays of the wrong size");
    s.fixed = c.beam.fixed;
    s.free_of.assign(n, -1);
    for (int i = 0; i < n; ++i)
      if (!s.fixed[i]) {
        s.free_of[i] = static_cast<int>(s.free_idx.size());
        s.free_idx.push_back(i);
      }
    s.q.assign(n, 0.0);
    s.v.assign(n, 0.0);
    s.a.assign(n, 0.0);
    if (c.block3) {
      const int nf = static_cast<int>(s.free_idx.size());
      s.fa_h.assign(s.nm, -1);
      s.af_h.assign(nf, -1);
      for (int a_ = 0; a_ < s.nm; ++a_) {
        if (!c.active[a_ / 2]) continue;
        const int f = s.free_of[c.marker_dofs[a_]];
        s.fa_h[a_] = f;
        if (f >= 0) s.af_h[f] = a_;
      }
      s.Ktd.alloc(static_cast<size_t>(nf) * nf);
      s.Kfd.alloc(static_cast<size_t>(nf) * nf);
      s.t3.alloc(nf);
      s.rm2.alloc(s.nm);
      ck(cudaMalloc(&s.fa_d, sizeof(int) * std::max(s.nm, 1)), "fa");
      ck(cudaMalloc(&s.af_d, sizeof(int) * std::max(nf, 1)), "af");
      ck(cudaMemcpy(s.fa_d, s.fa_h.data(), sizeof(int) * s.nm, cudaMemcpyHostToDevice), "fa copy");
      ck(cudaMemcpy(s.af_d, s.af_h.data(), sizeof(int) * nf, cudaMemcpyHostToDevice), "af copy");
    }
  }
}

IbCoupler::~IbCoupler() {
  if (im) {
    cudaFree(im->act);
    cudaFree(im->fail);
    cudaFree(im->fa_d);
    cudaFree(im->af_d);
  }
}

void IbCoupler::record(const Point& p, Recorder& r) {
  Impl& s = *im;
  const bool mine = p.slot == Slot::PreStep || p.slot == Slot::PostStep ||
                    (p.slot == Slot::Flow && (p.sub == Sub::EllipticSolve || p.sub == Sub::Couple));
  if (!mine) return;
  if (r.mode() == Mode::Collect) {
    if (p.slot == Slot::Flow) r.launch(p.sub == Sub::EllipticSolve ? "ib_solve" : "ib_spread", 0.0, [](cudaStream_t) {});
    return;
  }
  if (r.mode() != Mode::Host) throw std::logic_error("IbCoupler: host-driven flows only (FlowConfig::host = 1)");
  s.st = r.stream();
  if (s.dead == nullptr) {
    s.dead = static_cast<const unsigned char*>(s.flow.poisson()->device("dead"));
    std::vector<unsigned char> d(s.N);
    ck(cudaMemcpy(d.data(), s.dead, s.N, cudaMemcpyDeviceToHost), "dead");
    s.count_live = 0.0;
    for (int64_t i = 0; i < s.N; ++i) s.count_live += d[i] ? 0.0 : 1.0;
  }
  if (p.slot == Slot::PreStep) {
    s.pre_step();
  } else if (p.slot == Slot::PostStep) {
    s.post_step();
  } else if (p.sub == Sub::EllipticSolve) {
    if (p.stage == 0) ck(cudaMemcpyAsync(s.Fk[0].p, s.F2host.data(), sizeof(double) * s.nm, cudaMemcpyHostToDevice, s.st), "F0");
    s.stage(r, p.stage);
  } else {  // Couple: E^T F_k added to the stage's mixed field
    const std::string mp = s.flow.field(p.stage ? "mixed2" : "mixed1");
    pack3<<<(s.M * s.K + 127) / 128, 128, 0, s.st>>>(s.M, s.K, s.act, s.Fk[p.stage].p, s.F3.p);
    s.mk->spread(s.F3.p, static_cast<double*>(s.flow.device(mp + "0")), static_cast<double*>(s.flow.device(mp + "1")),
                 static_cast<double*>(s.flow.device(mp + "2")), 1, s.st);
    ck(cudaGetLastError(), "couple");
  }
}

void IbCoupler::set_markers(const std::vector<double>& X, const std::vector<double>& V) {
  if (static_cast<int>(X.size()) != im->nm || static_cast<int>(V.size()) != im->nm)
    throw std::invalid_argument("IbCoupler::set_markers: (M, 2) each");
  im->Xp = X;
  im->Vp = V;
}

void IbCoupler::set_structure(const std::vector<double>& q, const std::vector<double>& v, const std::vector<double>& a) {
  if (!im->c.structure) throw std::logic_error("IbCoupler: no structure");
  const int n = im->nq();
  if (static_cast<int>(q.size()) != n || static_cast<int>(v.size()) != n || static_cast<int>(a.size()) != n)
    throw std::invalid_argument("IbCoupler::set_structure: sizes");
  im->q = q;
  im->v = v;
  im->a = a;
}

void IbCoupler::structure(std::vector<double>& q, std::vector<double>& v, std::vector<double>& a) const {
  q = im->q;
  v = im->v;
  a = im->a;
}

std::vector<double> IbCoupler::forces(int stage) const {
  std::vector<double> F(im->nm);
  ck(cudaMemcpy(F.data(), im->Fk[stage ? 1 : 0].p, sizeof(double) * im->nm, cudaMemcpyDeviceToHost), "forces");
  return F;
}

void IbCoupler::set_forces(const std::vector<double>& F2) {
  if (static_cast<int>(F2.size()) != im->nm) throw std::invalid_argument("IbCoupler::set_forces: (M, 2)");
  im->F2host = F2;
}

const IbStepInfo& IbCoupler::last() const { return im->info; }

}  // namespace fluidcraft::step3d
