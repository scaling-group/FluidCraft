// Moving-body kernels: the per-point arithmetic.
//
// Every function here reproduces one expression of the reference layer
// (fluidcraft.ref.swimmer2d, fluidcraft.ref.bdim, fluidcraft.ref.free_body) operation for
// operation, in IEEE double precision without contraction (the library is
// compiled with --fmad=false, see cuda/CMakeLists.txt). The kernels only move
// data to and from these functions: a change of data
// movement must not change a single bit, a change of arithmetic happens here.
//
// Comments name the reference expression each function follows.
//
// Division by a constant: the reference runs under jax.jit, where h, eps, dt and the like
// are Python floats, and XLA's algebraic simplifier rewrites x / c into x * (1 / c) (checked
// on the optimized HLO). Where the reference divides by such a constant these
// functions multiply by its reciprocal, computed in double precision as XLA does; divisions
// by data stay IEEE divisions.

#pragma once

#include <cmath>
#include <cstdint>

namespace fluidcraft {
namespace body2d {

constexpr double kPi = 3.141592653589793;        // jnp.pi
constexpr double kFar = 1.0e6;                   // fluidcraft.ref.bdim.FAR
constexpr double kTiny = 1.0e-12;                // fluidcraft.ref.swimmer2d._TINY
constexpr double kInvPi = 1.0 / kPi;             // x / jnp.pi under jit

// jnp.clip(x, lo, hi) = minimum(hi, maximum(lo, x)); no NaNs reach it.
__host__ __device__ __forceinline__ double clip(double x, double lo, double hi) {
  const double a = x < lo ? lo : x;
  return a > hi ? hi : a;
}

// fluidcraft.ref.bdim.kern0: 1/2 + x/2 + sin(pi x) / (2 pi), exactly 0 below -1 and 1 above 1.
__device__ __forceinline__ double kern0(double x) {
  if (x <= -1.0) return 0.0;
  if (x >= 1.0) return 1.0;
  const double s = clip(x, -1.0, 1.0);
  return (0.5 + 0.5 * s) + (0.5 * sin(kPi * s)) * kInvPi;
}

// fluidcraft.ref.bdim.kern1: (1 - x^2)/4 - (x sin(pi x) + (1 + cos(pi x)) / pi) / (2 pi), 0 for |x| >= 1.
__device__ __forceinline__ double kern1(double x) {
  if (fabs(x) >= 1.0) return 0.0;
  const double s = clip(x, -1.0, 1.0);
  double sn, cs;
  sincos(kPi * s, &sn, &cs);
  return 0.25 * (1.0 - s * s) - (0.5 * (s * sn + (1.0 + cs) * kInvPi)) * kInvPi;
}

// jnp.hypot as JAX 0.12 lowers it (lax.hypot: scaled sqrt(x^2 + y^2)).
__host__ __device__ __forceinline__ double hypot_jax(double x, double y) {
  const double ax = fabs(x), ay = fabs(y);
  const double m = ax >= ay ? ax : ay;
  const bool big = m >= 6.7039039649712985e+153;
  const bool small = m <= 1.4901161193847656e-08;
  const double up = 4.4989137945431964e+161, dn = 2.2227587494850775e-162;
  double xs = x, ys = y, sc = 1.0;
  if (big) {
    xs = x * dn;
    ys = y * dn;
    sc = up;
  } else if (small) {
    xs = x * up;
    ys = y * up;
    sc = dn;
  }
  double r = sqrt(xs * xs + ys * ys) * sc;
  if (ax == INFINITY || ay == INFINITY) r = INFINITY;
  return r;
}

// One segment of fluidcraft.ref.swimmer2d.nearest_segment: squared distance of p to
// the segment from a with edge e, inv_ee = 1 / |e|^2 (0 for a point).
__device__ __forceinline__ double segment_d2(double px, double py, double ax, double ay, double ex,
                                             double ey, double inv_ee) {
  const double dx = px - ax;
  const double dy = py - ay;
  const double tt = clip((dx * ex + dy * ey) * inv_ee, 0.0, 1.0);
  const double rx = dx - tt * ex;
  const double ry = dy - tt * ey;
  return rx * rx + ry * ry;
}

// The precomputed per-segment values of nearest_segment.
__host__ __device__ __forceinline__ double inv_or_zero_pos(double ee) {
  return ee > 0.0 ? 1.0 / ee : 0.0;  // where(ee > 0, 1 / where(ee > 0, ee, 1), 0)
}
__host__ __device__ __forceinline__ double inv_or_zero_nz(double ey) {
  return ey != 0.0 ? 1.0 / ey : 0.0;  // where(ey != 0, 1 / where(ey != 0, ey, 1), 0)
}

// The crossing test of nearest_segment(crossings=True) for the ray from p to +x:
// straddle = (a_y > p_y) != (b_y > p_y), x_int = a_x + ((p_y - a_y) inv_ey) e_x.
__device__ __forceinline__ double crossing_x(double py, double ax, double ay, double ex,
                                             double inv_ey) {
  return ax + ((py - ay) * inv_ey) * ex;
}

// fluidcraft.ref.swimmer2d._segment_point and the normal of polygon_distance for the
// nearest edge (a, a + e): returns the signed distance and the normal.
__device__ __forceinline__ void polygon_point(double px, double py, double ax, double ay, double ex,
                                              double ey, double d2, double sign, double orient,
                                              double& dist_out, double& nx, double& ny) {
  const double ee = ex * ex + ey * ey;
  double t = clip(((px - ax) * ex + (py - ay) * ey) / (ee > 0.0 ? ee : 1.0), 0.0, 1.0);
  t = ee > 0.0 ? t : 0.0;
  const double qx = ax + t * ex;
  const double qy = ay + t * ey;
  const double dist = sqrt(d2);
  if (dist > kTiny) {
    nx = (sign * (px - qx)) / dist;
    ny = (sign * (py - qy)) / dist;
  } else {
    double el = hypot_jax(ex, ey);
    el = el > 0.0 ? el : 1.0;
    nx = (-orient * ey) / el;
    ny = (orient * ex) / el;
  }
  dist_out = sign * dist;
}

// fluidcraft.ref.swimmer2d._foot: Newton iterations on (p - r(t)) . T(t) = 0 along midline segment k.
constexpr int kFootNewton = 3;

__device__ __forceinline__ double midline_foot(double px, double py, double ax, double ay,
                                               double bx, double by, double th0, double th1) {
  const double ex = bx - ax, ey = by - ay;
  const double dth = th1 - th0;
  const double dx = px - ax, dy = py - ay;
  double t = (dx * ex + dy * ey) / (ex * ex + ey * ey);
#pragma unroll
  for (int it = 0; it < kFootNewton; ++it) {
    const double th = th0 + t * dth;
    double s, c;
    sincos(th, &s, &c);
    const double rx = dx - t * ex, ry = dy - t * ey;
    const double f = rx * c + ry * s;
    const double fp = -(ex * c + ey * s) + dth * (ry * c - rx * s);
    t = t - f / fp;
  }
  return t;
}

// The tail of fluidcraft.ref.swimmer2d.section_velocity at foot t on segment (k, k+1):
// component `comp` of r_t(s*) + theta_t(s*) e_z x (p - r(s*)).
__device__ __forceinline__ double section_value(double px, double py, double t, double ax, double ay,
                                                double bx, double by, double vax, double vay,
                                                double vbx, double vby, double wa, double wb,
                                                int comp) {
  const double rx = ax + t * (bx - ax);
  const double ry = ay + t * (by - ay);
  const double w = wa + t * (wb - wa);
  if (comp == 0) {
    const double vx = vax + t * (vbx - vax);
    return vx - w * (py - ry);
  }
  const double vy = vay + t * (vby - vay);
  return vy + w * (px - rx);
}

// Lever arm of fluidcraft.ref.free_body.rigid_modes: r = x - x_c, and with a
// period p the nearest image r - p round(r / p) (round half to even; r / p is
// r * (1 / p) under jit).
__device__ __forceinline__ double lever(double x, double xc, double period, double inv_period) {
  const double r = x - xc;
  if (period > 0.0) return r - period * rint(r * inv_period);
  return r;
}

// Small dense solve as jnp.linalg.solve does it for one right-hand side:
// LU with partial pivoting (first largest |a| as pivot), then the two
// triangular solves. n <= 6.
template <int N>
__host__ __device__ inline void solve_small(const double (&a_in)[N][N], const double (&b_in)[N],
                                            double (&x)[N]) {
  double a[N][N], b[N];
  for (int i = 0; i < N; ++i) {
    b[i] = b_in[i];
    for (int j = 0; j < N; ++j) a[i][j] = a_in[i][j];
  }
  for (int j = 0; j < N; ++j) {
    int p = j;
    double best = fabs(a[j][j]);
    for (int i = j + 1; i < N; ++i)
      if (fabs(a[i][j]) > best) {
        best = fabs(a[i][j]);
        p = i;
      }
    if (p != j) {
      for (int k = 0; k < N; ++k) {
        const double tmp = a[j][k];
        a[j][k] = a[p][k];
        a[p][k] = tmp;
      }
      const double tb = b[j];
      b[j] = b[p];
      b[p] = tb;
    }
    const double piv = a[j][j];
    for (int i = j + 1; i < N; ++i) {
      const double l = a[i][j] / piv;
      a[i][j] = l;
      for (int k = j + 1; k < N; ++k) a[i][k] = a[i][k] - l * a[j][k];
      b[i] = b[i] - l * b[j];
    }
  }
  for (int i = N - 1; i >= 0; --i) {
    double s = b[i];
    for (int k = i + 1; k < N; ++k) s = s - a[i][k] * x[k];
    x[i] = s / a[i][i];
  }
}

}  // namespace body2d
}  // namespace fluidcraft
