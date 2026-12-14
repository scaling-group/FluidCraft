// Schur complement on the rigid modes: influence right-hand sides,
// generalized impulses, the small solve and the field update.
//
// Reference: stage() of fluidcraft.ref.free_body.make_coupled_step (rigid body) and
// of _make_deforming_step (deforming body), with the window path of
// fluidcraft.perf.deforming (finish_w): the body only changes the field inside its
// window, so every sum runs over the window, in the fixed tree of
// ops.fixed_sum over the flattened window (sums.cuh).
//
//   influence      w_k = coef mix(0, b = e_k) on the window faces and
//                  rhs_k = live ? D w_k : 0 at the centres (k = 0, 1, 2);
//   impulse_part   stage 1 of the 28 window sums of a stage: for the pressure
//                  column and the three responses, the mixing part
//                  <e_j, mixed - f_ref> (4 face sums) and the pressure part
//                  <own_c phi, D(mu0 e_j)> (3 cell sums);
//   fold_kernel    stage 2 (sums.cuh);
//   schur_solve    stage 3, one thread per environment: the impulses Q and dQ/dv,
//                  the residual of the momentum balance, its Jacobian and the
//                  3 x 3 solve for dv (no round trip to the host);
//   field_update   u += sum_k dv_k (w_k - mu0 G phi_k), phi += sum_k dv_k phi_k.
//
// Divisions by h, 2h and dt are multiplications by their reciprocals, as XLA
// compiles the reference (point.cuh).

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "fluidcraft/body2d/body.h"
#include "fluidcraft/body2d/common.cuh"
#include "fluidcraft/body2d/fold.cuh"
#include "fluidcraft/body2d/point.cuh"
#include "fluidcraft/body2d/sums.cuh"

namespace fluidcraft {
namespace body2d {
namespace {

constexpr int kImpSums = 7;
constexpr int kImpFields = 4;
constexpr int kThreads = 256;

__device__ __forceinline__ double own_at(const BodyWindow& bw, int env, int kx, int ky, int bitpos) {
  if (!bw.own) return 1.0;
  if (kx < 0 || ky < 0 || kx >= bw.win[0] || ky >= bw.win[1]) return 0.0;
  const int64_t W = static_cast<int64_t>(bw.win[0]) * bw.win[1];
  return static_cast<double>((bw.own[env * W + static_cast<int64_t>(kx) * bw.win[1] + ky] >> bitpos) & 1);
}

struct InfArgs {
  Grid2 g;
  BodyWindow bw;
  const double* mu0[2];
  const double* mu1n[2][2];
  double coef, inv_two_h, inv_h;
  double* ws[3][2];
  double* rhs[3];
};

// w_k on window face (kx, ky) of set d, 0 outside the window (where it vanishes).
__device__ __forceinline__ double ws_value(const InfArgs& a, int env, const double* lev, int k, int d,
                                           int kx, int ky) {
  const BodyWindow& bw = a.bw;
  const int w0 = bw.win[0];
  if (kx < 0 || ky < 0 || kx >= w0 || ky >= bw.win[1]) return 0.0;
  const int* st = bw.start + 4 * env;
  const int n0 = a.g.n[0], n1 = a.g.n[1];
  const int ix = stored_index(st[0], kx, n0), iy = stored_index(st[1], ky, n1);
  const int64_t at = static_cast<int64_t>(env) * n0 * n1 + static_cast<int64_t>(ix) * n1 + iy;
  const double mu0 = a.mu0[d][at];
  const double m1x = a.mu1n[d][0][at], m1y = a.mu1n[d][1][at];
  // e_k masked by own at the face and its four neighbours (g = 0 - e)
  auto e_of = [&](int lx, int ly) { return own_at(bw, env, lx, ly, d) * mode_at(lev, w0, k, d, lx, ly); };
  const double e = e_of(kx, ky);
  const double gxp = 0.0 - e_of(kx + 1, ky), gxm = 0.0 - e_of(kx - 1, ky);
  const double gyp = 0.0 - e_of(kx, ky + 1), gym = 0.0 - e_of(kx, ky - 1);
  const double ddn = ((0.0 + m1x * (gxp - gxm)) + m1y * (gyp - gym)) * a.inv_two_h;
  return a.coef * (((mu0 * 0.0) + ((1.0 - mu0) * e)) + ddn);
}

__global__ void __launch_bounds__(kThreads) influence_kernel(InfArgs a) {
  griddep_begin();
  const int env = blockIdx.y;
  const BodyWindow& bw = a.bw;
  const int w0 = bw.win[0], w1 = bw.win[1];
  const int64_t W = static_cast<int64_t>(w0) * w1;
  const int64_t f = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (f >= W) return;
  const int kx = static_cast<int>(f / w1), ky = static_cast<int>(f - static_cast<int64_t>(kx) * w1);
  const int* st = bw.start + 4 * env;
  const int n0 = a.g.n[0], n1 = a.g.n[1];
  const int64_t base = static_cast<int64_t>(env) * n0 * n1;
  const int ix = stored_index(st[0], kx, n0), iy = stored_index(st[1], ky, n1);
  const int64_t at = base + static_cast<int64_t>(ix) * n1 + iy;
  const double* lev = bw.lev + static_cast<int64_t>(env) * lev_size(w0, w1);
  bool live = true;
  if (bw.live) {
    const int NW = words_of(w1);
    live = bit_of(bw.live + static_cast<int64_t>(env) * w0 * NW, NW, kx, ky);
  }
  for (int k = 0; k < 3; ++k) {
    const double w_0 = ws_value(a, env, lev, k, 0, kx, ky);
    const double w_1 = ws_value(a, env, lev, k, 1, kx, ky);
    if (a.ws[k][0]) a.ws[k][0][at] = w_0;
    if (a.ws[k][1]) a.ws[k][1][at] = w_1;
    if (a.rhs[k]) {
      const double w_0n = ws_value(a, env, lev, k, 0, kx + 1, ky);
      const double w_1n = ws_value(a, env, lev, k, 1, kx, ky + 1);
      const double div = ((0.0 + (w_0n - w_0)) + (w_1n - w_1)) * a.inv_h;
      a.rhs[k][at] = live ? div : 0.0;
    }
  }
  if (bw.valid[2 * env]) {
    const int jx = stored_index(st[2], kx, n0), jy = stored_index(st[3], ky, n1);
    const bool inside = window_index(jx, st[0], w0, n0, a.g.periodic[0]) >= 0 &&
                        window_index(jy, st[1], w1, n1, a.g.periodic[1]) >= 0;
    if (!inside) {
      const int64_t o = base + static_cast<int64_t>(jx) * n1 + jy;
      for (int k = 0; k < 3; ++k) {
        if (a.ws[k][0]) a.ws[k][0][o] = 0.0;
        if (a.ws[k][1]) a.ws[k][1][o] = 0.0;
        if (a.rhs[k]) a.rhs[k][o] = 0.0;
      }
    }
  }
}

struct ImpArgs {
  Grid2 g;
  BodyWindow bw;
  SchurFields f;
  double inv_h;
  int64_t P;
  double* part;  // [env][field * 7 + k][P]
};

__global__ void __launch_bounds__(kThreads) impulse_part_kernel(ImpArgs a) {
  griddep_begin();
  const int64_t p = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  const int field = blockIdx.y, env = blockIdx.z;
  if (p >= a.P) return;
  const BodyWindow& bw = a.bw;
  const int w0 = bw.win[0], w1 = bw.win[1];
  const int64_t W = static_cast<int64_t>(w0) * w1;
  const int* st = bw.start + 4 * env;
  const int n0 = a.g.n[0], n1 = a.g.n[1];
  const int64_t base = static_cast<int64_t>(env) * n0 * n1;
  const double* phi = a.f.phi[field];
  const int64_t ps = a.f.phi_stride;
  const double* lev = bw.lev + static_cast<int64_t>(env) * lev_size(w0, w1);
  double out[kImpSums];
  fold_class<kPartJ, kImpSums>(
      [&](int j, double (&t)[kImpSums]) {
        const int64_t fw = p + j * a.P;
        if (fw >= W) {
#pragma unroll
          for (int k = 0; k < kImpSums; ++k) t[k] = 0.0;
          return;
        }
        const int kx = static_cast<int>(fw / w1), ky = static_cast<int>(fw - static_cast<int64_t>(kx) * w1);
        const int ix = stored_index(st[0], kx, n0), iy = stored_index(st[1], ky, n1);
        const int ixp = ix + 1 == n0 ? 0 : ix + 1, iyp = iy + 1 == n1 ? 0 : iy + 1;
        const int64_t at = base + static_cast<int64_t>(ix) * n1 + iy;
        const int64_t atx = base + static_cast<int64_t>(ixp) * n1 + iy;
        const int64_t aty = base + static_cast<int64_t>(ix) * n1 + iyp;
        double dl[2];
        for (int d = 0; d < 2; ++d) {
          if (field == 0) {
            dl[d] = a.f.mixed[d][at] - a.f.fref[d][at];
          } else {
            const double fr = a.f.fref[d][at];
            dl[d] = (fr + a.f.ws[field - 1][d][at]) - fr;
          }
        }
        const double o0 = own_at(bw, env, kx, ky, 0), o1 = own_at(bw, env, kx, ky, 1);
        const double oc = own_at(bw, env, kx, ky, 2);
        const double r20 = mode_at(lev, w0, 2, 0, kx, ky), r21 = mode_at(lev, w0, 2, 1, kx, ky);
        t[0] = (o0 * 1.0) * dl[0];
        t[1] = (o1 * 1.0) * dl[1];
        t[2] = (o0 * r20) * dl[0];
        t[3] = (o1 * r21) * dl[1];
        // D(mu0 e_j) with the unmasked rigid modes; e_20 depends on y only, e_21 on x only
        const double m0 = a.f.mu0[0][at], m0x = a.f.mu0[0][atx];
        const double m1 = a.f.mu0[1][at], m1y = a.f.mu0[1][aty];
        const double r20x = mode_at(lev, w0, 2, 0, kx + 1, ky), r21y = mode_at(lev, w0, 2, 1, kx, ky + 1);
        const double D0 = ((0.0 + (m0x * 1.0 - m0 * 1.0)) + (m1y * 0.0 - m1 * 0.0)) * a.inv_h;
        const double D1 = ((0.0 + (m0x * 0.0 - m0 * 0.0)) + (m1y * 1.0 - m1 * 1.0)) * a.inv_h;
        const double D2 = ((0.0 + (m0x * r20x - m0 * r20)) + (m1y * r21y - m1 * r21)) * a.inv_h;
        const double op = oc * phi[at * ps];
        t[4] = op * D0;
        t[5] = op * D1;
        t[6] = op * D2;
      },
      out);
  double* part = a.part + (static_cast<int64_t>(env) * kImpFields + field) * kImpSums * a.P;
#pragma unroll
  for (int k = 0; k < kImpSums; ++k) part[k * a.P + p] = out[k];
}

struct SolveArgs {
  const double* sums;  // [env][28]
  int envs;
  double vol, inv_dt;
  SchurParams p;
  double cs;  // coef * (s - 1)
  SchurState st;
};

__device__ __forceinline__ void matvec3(const double* a, const double* x, double* y) {
  for (int i = 0; i < 3; ++i) y[i] = ((0.0 + a[3 * i] * x[0]) + a[3 * i + 1] * x[1]) + a[3 * i + 2] * x[2];
}

__global__ void schur_solve_kernel(SolveArgs a) {
  griddep_begin();
  const int env = blockIdx.x * blockDim.x + threadIdx.x;
  if (env >= a.envs) return;
  const double vol = a.vol;
  const double* sm = a.sums + static_cast<int64_t>(env) * kImpFields * kImpSums;
  double Q[4][3];
  for (int fi = 0; fi < kImpFields; ++fi) {
    auto S = [&](int k) { return sm[fi * kImpSums + k]; };
    const double mix0 = vol * ((0.0 + S(0)) + 0.0);
    const double mix1 = vol * ((0.0 + 0.0) + S(1));
    const double mix2 = vol * ((0.0 + S(2)) + S(3));
    Q[fi][0] = mix0 + vol * S(4);
    Q[fi][1] = mix1 + vol * S(5);
    Q[fi][2] = mix2 + vol * S(6);
  }
  const SchurState& st = a.st;
  const int e3 = 3 * env, e9 = 9 * env;
  double imp[3], dimp[9];
  for (int j = 0; j < 3; ++j) {
    imp[j] = Q[0][j];
    for (int k = 0; k < 3; ++k) dimp[3 * j + k] = Q[k + 1][j];  // d_imp[j][k] = dQ_j / dv_k
  }
  const int64_t ms = st.mass_stride > 0 ? st.mass_stride : 9;
  const double* M = st.mass + ms * env;
  const double* Mn = st.mass_n + ms * env;
  double qend[3];
  for (int i = 0; i < 3; ++i) qend[i] = st.q_base[e3 + i] + a.p.coef * st.v_star[e3 + i];
  double res[3];
  const double sm1 = a.p.s - 1.0;
  if (a.p.deforming) {
    double mq[3], mn[3];
    matvec3(M, qend, mq);
    matvec3(Mn, st.q_n + e3, mn);
    for (int i = 0; i < 3; ++i)
      res[i] = ((sm1 * (mq[i] - mn[i])) * a.inv_dt + (st.q_half[e3 + i] + imp[i]) * a.inv_dt) - a.p.force[i];
  } else {
    double sM[9], dq[3], mq[3];
    for (int i = 0; i < 9; ++i) sM[i] = sm1 * M[i];
    for (int i = 0; i < 3; ++i) dq[i] = qend[i] - st.q_n[e3 + i];
    matvec3(sM, dq, mq);
    for (int i = 0; i < 3; ++i)
      res[i] = (mq[i] * a.inv_dt + (st.q_half[e3 + i] + imp[i]) * a.inv_dt) - a.p.force[i];
  }
  double jac[3][3], rhs[3], dv[3];
  for (int i = 0; i < 3; ++i) {
    rhs[i] = -res[i];
    for (int k = 0; k < 3; ++k) jac[i][k] = (a.cs * M[3 * i + k]) * a.inv_dt + dimp[3 * i + k] * a.inv_dt;
  }
  solve_small<3>(jac, rhs, dv);
  double ddv[3];
  matvec3(dimp, dv, ddv);
  for (int i = 0; i < 3; ++i) {
    st.imp[e3 + i] = imp[i];
    st.dv[e3 + i] = dv[i];
    st.v_new[e3 + i] = st.v_star[e3 + i] + dv[i];
    st.imp_new[e3 + i] = imp[i] + ddv[i];
  }
  for (int i = 0; i < 9; ++i) st.d_imp[e9 + i] = dimp[i];
}

struct UpdArgs {
  Grid2 g;
  BodyWindow bw;
  double* u[2];
  double* phi;
  const double* ws[3][2];
  const double* phik[3];
  int64_t ps;
  const double* mu0[2];
  const double* dv;
  double inv_h;
};

__global__ void __launch_bounds__(kThreads) field_update_kernel(UpdArgs a) {
  griddep_begin();
  const int env = blockIdx.y;
  const int n0 = a.g.n[0], n1 = a.g.n[1];
  const int64_t cells = static_cast<int64_t>(n0) * n1;
  const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (i >= cells) return;
  const int ix = static_cast<int>(i / n1), iy = static_cast<int>(i - static_cast<int64_t>(ix) * n1);
  const int64_t base = static_cast<int64_t>(env) * cells;
  const int64_t at = base + i;
  const int ixm = ix == 0 ? n0 - 1 : ix - 1, iym = iy == 0 ? n1 - 1 : iy - 1;
  const int64_t nb[2] = {base + static_cast<int64_t>(ixm) * n1 + iy, base + static_cast<int64_t>(ix) * n1 + iym};
  const int* st = a.bw.start + 4 * env;
  const bool inside = window_index(ix, st[0], a.bw.win[0], n0, a.g.periodic[0]) >= 0 &&
                      window_index(iy, st[1], a.bw.win[1], n1, a.g.periodic[1]) >= 0;
  const double* dv = a.dv + 3 * env;
  double pk[3];
  for (int k = 0; k < 3; ++k) pk[k] = a.phik[k][at * a.ps];
  for (int d = 0; d < 2; ++d) {
    const double mu0 = a.mu0[d][at];
    double acc = 0.0;
    for (int k = 0; k < 3; ++k) {
      const double g = (pk[k] - a.phik[k][nb[d] * a.ps]) * a.inv_h;
      const double w = inside ? a.ws[k][d][at] : 0.0;
      acc = acc + dv[k] * (w - mu0 * g);
    }
    a.u[d][at] = a.u[d][at] + acc;
  }
  a.phi[at * a.ps] = a.phi[at * a.ps] + (((0.0 + dv[0] * pk[0]) + dv[1] * pk[1]) + dv[2] * pk[2]);
}

}  // namespace

size_t schur_part_doubles(const int win[2], int envs) {
  const int64_t W = static_cast<int64_t>(win[0]) * win[1];
  return static_cast<size_t>(kImpFields * kImpSums) * (part1_of(W) + 1) * envs;
}

cudaError_t influence(const Grid2& g, const BodyWindow& bw, const double* const mu0[2],
                      const double* const mu1n[2][2], double coef, double* const ws[3][2],
                      double* const rhs[3], cudaStream_t stream) {
  InfArgs a{};
  a.g = g;
  a.bw = bw;
  for (int d = 0; d < 2; ++d) {
    a.mu0[d] = mu0[d];
    for (int e = 0; e < 2; ++e) a.mu1n[d][e] = mu1n[d][e];
  }
  a.coef = coef;
  a.inv_two_h = 1.0 / (2.0 * g.h);
  a.inv_h = 1.0 / g.h;
  for (int k = 0; k < 3; ++k) {
    a.ws[k][0] = ws[k][0];
    a.ws[k][1] = ws[k][1];
    a.rhs[k] = rhs[k];
  }
  const int64_t W = static_cast<int64_t>(bw.win[0]) * bw.win[1];
  dim3 grid(static_cast<unsigned>((W + kThreads - 1) / kThreads), bw.envs);
  launch(influence_kernel, grid, kThreads, 0, stream, a);
  return cudaGetLastError();
}

cudaError_t impulse_schur(const Grid2& g, const BodyWindow& bw, const SchurFields& f,
                          const SchurParams& p, const SchurState& st, cudaStream_t stream) {
  const int64_t W = static_cast<int64_t>(bw.win[0]) * bw.win[1];
  const int64_t P = part1_of(W);
  const int nsums = kImpFields * kImpSums;
  double* sums = bw.part + static_cast<int64_t>(nsums) * P * bw.envs;
  {
    ImpArgs a{};
    a.g = g;
    a.bw = bw;
    a.f = f;
    a.inv_h = 1.0 / g.h;
    a.P = P;
    a.part = bw.part;
    dim3 grid(static_cast<unsigned>((P + kThreads - 1) / kThreads), kImpFields, bw.envs);
    if (cudaError_t e = launch(impulse_part_kernel, grid, kThreads, 0, stream, a); e != cudaSuccess) return e;
  }
  {
    FoldArgs fa{bw.part, P, nsums, sums};
    if (cudaError_t e = launch_fold(fa, bw.envs, stream); e != cudaSuccess) return e;
  }
  {
    SolveArgs a{};
    a.sums = sums;
    a.envs = bw.envs;
    a.vol = g.h * g.h;
    a.inv_dt = 1.0 / p.dt;
    a.p = p;
    a.cs = p.coef * (p.s - 1.0);
    a.st = st;
    if (cudaError_t e = launch(schur_solve_kernel, (bw.envs + 63) / 64, 64, 0, stream, a); e != cudaSuccess)
      return e;
  }
  return cudaGetLastError();
}

cudaError_t schur_field_update(const Grid2& g, const BodyWindow& bw, double* const u[2],
                               double* phi, const double* const ws[3][2],
                               const double* const phi_k[3], int64_t phi_stride,
                               const double* const mu0[2], const double* dv, cudaStream_t stream) {
  UpdArgs a{};
  a.g = g;
  a.bw = bw;
  a.u[0] = u[0];
  a.u[1] = u[1];
  a.phi = phi;
  for (int k = 0; k < 3; ++k) {
    a.ws[k][0] = ws[k][0];
    a.ws[k][1] = ws[k][1];
    a.phik[k] = phi_k[k];
  }
  a.ps = phi_stride;
  a.mu0[0] = mu0[0];
  a.mu0[1] = mu0[1];
  a.dv = dv;
  a.inv_h = 1.0 / g.h;
  const int64_t cells = static_cast<int64_t>(g.n[0]) * g.n[1];
  dim3 grid(static_cast<unsigned>((cells + kThreads - 1) / kThreads), bw.envs);
  launch(field_update_kernel, grid, kThreads, 0, stream, a);
  return cudaGetLastError();
}

}  // namespace body2d
}  // namespace fluidcraft
