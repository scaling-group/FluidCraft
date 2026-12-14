// Swimmer kinematics on the device: fluidcraft.ref.swimmer2d.placed, so that the whole
// step can place the body from the state (x_c, alpha, t) that lives in device memory.
//
// Two gaits:
//   type 10      the eel of B5: displacement_midline(eel_lateral), x = s, a closed form; with
//                LateralGait::inextensible the same lateral displacement at arc length s,
//                angle_midline(asin(y_s)), integrated like the curvature gait's positions;
//   curvature    the fish of B16: curvature_midline(kappa), theta = int kappa ds and
//                r = int (cos theta, sin theta) ds by the trapezoidal rule, with the
//                reference's fixed-order Hillis-Steele prefix sums (prefix_sum).
// Then outline, polygon_moments, body_frame (centroid at the origin) and the rotation and
// translation of placed. The time derivatives are written out by hand where the reference
// takes jax.jvp, so they agree with it to rounding (the derivative's operation order is
// not JAX's). No equation solving, no allocation.
//
// Included by kinematics.cu (the kernel alone) and swimmer.cu (fused with prep).

#pragma once

#include <cstdint>

#include "fluidcraft/body2d/body.h"
#include "fluidcraft/body2d/common.cuh"
#include "fluidcraft/body2d/fold.cuh"
#include "fluidcraft/body2d/point.cuh"

namespace fluidcraft {
namespace body2d {
namespace {

constexpr int kKinThreads = 1024;

__host__ __device__ __forceinline__ int64_t kin_smem_doubles(int N, int M) {
  return 7 * static_cast<int64_t>(N) + 4 * static_cast<int64_t>(M) + 6 * pow2_ceil(M);
}

struct KinArgs {
  SwimmerDesc d;
  int kind;              // 0 type 10, 1 curvature
  LateralGait gait;
  CurvatureGait curv;
  const double* s;
  const double* width;
  const double* xc;
  const double* alpha;
  const double* t;
  SwimmerWork w;
};

// out[0] = 0, out[i + 1] = prefix sum of inc_j = (0.5 (f_{j+1} + f_j)) (s_{j+1} - s_j)
// (fluidcraft.ref.ops.cumulative_trapezoid with the Hillis-Steele tree of prefix_sum: each
// pass adds x_{i - k} to x_i for k = 1, 2, 4, ...). tmp holds N doubles. Ends with a barrier.
__device__ __forceinline__ void cumtrapz_block(const double* f, const double* s, double* out, double* tmp,
                                               int N) {
  const int n = N - 1;
  for (int i = threadIdx.x; i < n; i += blockDim.x) out[i + 1] = (0.5 * (f[i + 1] + f[i])) * (s[i + 1] - s[i]);
  if (threadIdx.x == 0) out[0] = 0.0;
  __syncthreads();
  for (int k = 1; k < n; k *= 2) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) tmp[i] = out[i + 1] + (i >= k ? out[i + 1 - k] : 0.0);
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i + 1] = tmp[i];
    __syncthreads();
  }
}

// The placed swimmer of environment blockIdx.x into the workspace, by the whole block;
// sh holds kin_smem_doubles(N, M) doubles. Ends after the writes (no barrier).
__device__ __forceinline__ void swimmer_place(const KinArgs& a, double* sh) {
  const int env = blockIdx.x;
  const int N = a.d.npoints, M = a.d.nvert;
  const int npad = static_cast<int>(pow2_ceil(M));
  double* rx = sh;           // body-frame midline, its rate, angle and angle rate
  double* ry = rx + N;
  double* rxt = ry + N;
  double* ryt = rxt + N;
  double* th = ryt + N;
  double* tht = th + N;
  double* tmp = tht + N;     // scratch of the prefix sums
  double* vx = tmp + N;      // body-frame outline and its rate
  double* vy = vx + M;
  double* vxt = vy + M;
  double* vyt = vxt + M;
  double* fs = vyt + M;      // 6 fold arrays of npad
  const double t = a.t[env];
  const double two_pi = 2.0 * kPi;
  const double inv_two_pi = 1.0 / two_pi;
  if (a.kind == 0) {
    const double L = a.gait.length, T = a.gait.period, A = a.gait.amplitude, RP = a.gait.ramp_periods;
    // divisions by the gait's constants are multiplications by reciprocals under jit
    const double inv_L = 1.0 / L, inv_T = 1.0 / T, inv_RP = 1.0 / RP;
    const double inv_c = 1.0 / 1.03125;
    // smooth_ramp(t / (R T)) and its time derivative
    const double tau = t * inv_T;
    const double xr = tau * inv_RP;
    const double cr = clip(xr, 0.0, 1.0);
    const double ramp = cr - sin(two_pi * cr) * inv_two_pi;
    const double ramp_t = (xr > 0.0 && xr < 1.0) ? (1.0 - cos(two_pi * cr)) * (inv_RP * inv_T) : 0.0;
    const double phi_s = two_pi * (1.0 * inv_L);
    const double phi_t = two_pi * (-1.0 * inv_T);
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
      const double s = a.s[i];
      const double a0 = (A * (s * inv_L + 0.03125)) * inv_c;
      const double as = (A * (1.0 * inv_L)) * inv_c;
      const double phi = two_pi * (s * inv_L - tau);
      double sn, cs;
      sincos(phi, &sn, &cs);
      const double y = (a0 * sn) * ramp;
      const double ys = (as * sn + a0 * (cs * phi_s)) * ramp;
      const double yt = (a0 * (cs * phi_t)) * ramp + (a0 * sn) * ramp_t;
      const double yst = (as * (cs * phi_t) - a0 * ((sn * phi_t) * phi_s)) * ramp +
                         (as * sn + a0 * (cs * phi_s)) * ramp_t;
      if (a.gait.inextensible) {
        // angle_midline(asin(y_s)): the tangent angle and its rate; the positions are integrated below
        th[i] = asin(ys);
        tht[i] = yst / sqrt(1.0 - ys * ys);
      } else {
        rx[i] = s;
        ry[i] = y;
        rxt[i] = 0.0;
        ryt[i] = yt;
        th[i] = atan2(ys, 1.0);  // jnp.arctan lowers to atan2(x, 1) (chlo.atan)
        tht[i] = yst / (1.0 + ys * ys);
      }
    }
    __syncthreads();
  } else {
    // kappa = (A_h + (A_t - A_h) s / L) / L sin(2 pi (t/T - s/L)) ramp(t / (R T)) (fluidcraft.bench.b16)
    const CurvatureGait& c = a.curv;
    const double inv_L = 1.0 / c.length, inv_T = 1.0 / c.period, inv_RT = 1.0 / (c.ramp_periods * c.period);
    const double dA = c.a_tail - c.a_head;
    const double xr = t * inv_RT;
    const double cr = clip(xr, 0.0, 1.0);
    const double ramp = cr - sin(two_pi * cr) * inv_two_pi;
    const double ramp_t = (xr > 0.0 && xr < 1.0) ? (1.0 - cos(two_pi * cr)) * inv_RT : 0.0;
    const double phi_t = two_pi * inv_T;
    // kappa into ry, its rate into ryt (scratch until the integrals)
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
      const double s = a.s[i];
      const double amp = (c.a_head + (dA * s) * inv_L) * inv_L;
      const double phi = two_pi * (t * inv_T - s * inv_L);
      double sn, cs;
      sincos(phi, &sn, &cs);
      ry[i] = (amp * sn) * ramp;
      ryt[i] = (amp * (cs * phi_t)) * ramp + (amp * sn) * ramp_t;
    }
    __syncthreads();
    cumtrapz_block(ry, a.s, th, tmp, N);    // theta = int kappa ds
    cumtrapz_block(ryt, a.s, tht, tmp, N);  // theta_t = int kappa_t ds
  }
  if (a.kind != 0 || a.gait.inextensible) {
    // (cos theta, sin theta) and their rates, then r = int (cos, sin) ds (fluidcraft.ref.swimmer2d.integrate_angle)
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
      double sn, cs;
      sincos(th[i], &sn, &cs);
      vx[i] = cs;                      // vx..vyt are scratch here (M >= N)
      vy[i] = sn;
      vxt[i] = -(tht[i] * sn);         // jvp of cos: -(g sin x)
      vyt[i] = tht[i] * cs;            // jvp of sin: g cos x
    }
    __syncthreads();
    cumtrapz_block(vx, a.s, rx, tmp, N);
    cumtrapz_block(vy, a.s, ry, tmp, N);
    cumtrapz_block(vxt, a.s, rxt, tmp, N);
    cumtrapz_block(vyt, a.s, ryt, tmp, N);
  }
  // outline r +- w n, n = (-sin theta, cos theta): head tip, upper side, tail tip, lower side
  const int i0 = a.d.head_tip ? 1 : 0;
  const int i1 = a.d.tail_tip ? N - 1 : N;
  const int nu = i1 - i0;
  for (int v = threadIdx.x; v < M; v += blockDim.x) {
    int i, side;
    int k = v;
    if (a.d.head_tip && k == 0) {
      i = 0;
      side = 0;
    } else {
      k -= a.d.head_tip ? 1 : 0;
      if (k < nu) {
        i = i0 + k;
        side = 1;
      } else {
        k -= nu;
        if (a.d.tail_tip && k == 0) {
          i = N - 1;
          side = 0;
        } else {
          k -= a.d.tail_tip ? 1 : 0;
          i = i1 - 1 - k;
          side = -1;
        }
      }
    }
    const double w = a.width[i];
    double sn, cs;
    sincos(th[i], &sn, &cs);
    const double nx = -sn, ny = cs;
    const double nxt = -(cs * tht[i]), nyt = -(sn * tht[i]);
    double ox, oy, oxt, oyt;
    if (side == 0) {
      ox = rx[i];
      oy = ry[i];
      oxt = rxt[i];
      oyt = ryt[i];
    } else if (side > 0) {
      ox = rx[i] + w * nx;
      oy = ry[i] + w * ny;
      oxt = rxt[i] + w * nxt;
      oyt = ryt[i] + w * nyt;
    } else {
      ox = rx[i] - w * nx;
      oy = ry[i] - w * ny;
      oxt = rxt[i] - w * nxt;
      oyt = ryt[i] - w * nyt;
    }
    vx[v] = ox;
    vy[v] = oy;
    vxt[v] = oxt;
    vyt[v] = oyt;
  }
  __syncthreads();
  // polygon_moments and its time derivative (fixed_sum folds)
  for (int v = threadIdx.x; v < npad; v += blockDim.x) {
    double c0 = 0.0, c1 = 0.0, c2 = 0.0, t0 = 0.0, t1 = 0.0, t2 = 0.0;
    if (v < M) {
      const int u = v + 1 == M ? 0 : v + 1;
      const double x = vx[v], y = vy[v], xn = vx[u], yn = vy[u];
      const double xt = vxt[v], yt = vyt[v], xnt = vxt[u], ynt = vyt[u];
      const double cross = x * yn - xn * y;
      const double cross_t = (xt * yn + x * ynt) - (xnt * y + xn * yt);
      c0 = cross;
      c1 = (x + xn) * cross;
      c2 = (y + yn) * cross;
      t0 = cross_t;
      t1 = (xt + xnt) * cross + (x + xn) * cross_t;
      t2 = (yt + ynt) * cross + (y + yn) * cross_t;
    }
    fs[v] = c0;
    fs[npad + v] = c1;
    fs[2 * npad + v] = c2;
    fs[3 * npad + v] = t0;
    fs[4 * npad + v] = t1;
    fs[5 * npad + v] = t2;
  }
  __syncthreads();
  fold_block<6>(fs, npad, npad);
  const double area = 0.5 * fs[0];
  const double cx = fs[npad] / (6.0 * area), cy = fs[2 * npad] / (6.0 * area);
  const double area_t = 0.5 * fs[3 * npad];
  const double cxt = (fs[4 * npad] - cx * (6.0 * area_t)) / (6.0 * area);
  const double cyt = (fs[5 * npad] - cy * (6.0 * area_t)) / (6.0 * area);
  // placed: x_c + R(alpha) (frame - centroid)
  const double al = a.alpha[env];
  double sa, ca;
  sincos(al, &sa, &ca);
  const double xc0 = a.xc[2 * env], xc1 = a.xc[2 * env + 1];
  const int64_t me = static_cast<int64_t>(env) * N, oe = static_cast<int64_t>(env) * M;
  for (int i = threadIdx.x; i < N; i += blockDim.x) {
    const double fx = rx[i] - cx, fy = ry[i] - cy;
    const double gx = rxt[i] - cxt, gy = ryt[i] - cyt;
    a.w.mx[me + i] = xc0 + (ca * fx - sa * fy);
    a.w.my[me + i] = xc1 + (sa * fx + ca * fy);
    a.w.mth[me + i] = th[i] + al;
    a.w.mvx[me + i] = ca * gx - sa * gy;
    a.w.mvy[me + i] = sa * gx + ca * gy;
    a.w.mrate[me + i] = tht[i];
  }
  for (int v = threadIdx.x; v < M; v += blockDim.x) {
    const double fx = vx[v] - cx, fy = vy[v] - cy;
    a.w.ox[oe + v] = xc0 + (ca * fx - sa * fy);
    a.w.oy[oe + v] = xc1 + (sa * fx + ca * fy);
  }
}

}  // namespace
}  // namespace body2d
}  // namespace fluidcraft
