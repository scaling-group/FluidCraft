// Swimmers on the 3D core: the device geometry of the swept
// elliptic sections on a planar midline (fluidcraft.ref.swimmer3d) for up to four bodies, and the assembly of the BDIM data
// on the bodies' shared window, in the core's axis order (the reference's x, y, z).
//
// The swimmer's geometry (SwimBody (geom.cuh: Swim), place_nodes, place_segments, the profile, the arc spline, the point-ellipse
// distance, the sections, the section velocity and sdf_eval) follows fluidcraft.ref.swimmer3d operation for operation;
// sdf_eval's outputs are in the reference's order (the normal (x, y, z); the face set q is the reference
// direction). The assembly (kern0, kern1, mu0 with the weak-link pinning, mu1 n, sigma, the owner-masked rigid modes
// and the block-diagonal mass sums) follows fluidcraft.ref.bdim and fluidcraft.ref.swimmer2d with the face set q along
// window axis q and the sums over directions in the reference's order. Compiled with the core's flags (--fmad=false).
//
// Window layout: (x, y, z), axis 2 fastest; window cell c = (k0 w1 + k1) w2 + k2.
//
// The including file defines the namespace alias kern3 for the core's flow.cuh (block_sum) before this file.

#pragma once

#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace fluidcraft::step3d::swim {

constexpr double kPi = 3.141592653589793;
constexpr double kFar = 1.0e6;     // fluidcraft.ref.bdim.FAR
constexpr double kTiny = 1.0e-12;  // swimmer3d._TINY
constexpr int kMaxSamples = 32;
constexpr int kBlock = 16;      // segments per block of the nearest-segment search

// The swimmer in the lab frame (swimmer3d.Placed3D) and the constants of swept_distance.
struct SwimBody {
  const double* mx;   // node positions
  const double* my;
  const double* ang;  // tangent angles
  const double* vx;   // deformation velocity of the nodes
  const double* vy;
  const double* rate;
  const double* ex;   // segment vectors and 1 / |e|^2 (swimmer2d.nearest_segment)
  const double* ey;
  const double* iee;
  int nodes;
  double ds, length, z0;
  double w_h, s_b, s_t, w_t, pa, pb;  // KernProfile
  int samples, golden, newton, bisect;
  double bracket, gold;
  double frac[kMaxSamples];  // jnp.linspace(0, 1, samples)
  int cull;                  // 1: points farther than the bounds below are not evaluated
  double cull_h, cull_v;     // horizontal distance from the midline, height above its plane
  double bb[4];              // x and y range of the nodes
};

// ---------------------------------------------------------------- lab-frame midline

// swimmer3d.placed: node k of the body frame row (6 x nodes: x, y, angle and their rates) rotated by
// yaw and moved to xc; then the segments of swimmer2d.nearest_segment. One block of 1024 threads; the
// extent (largest hypot(node - xc) + width) goes to out[0].
// D = true (the moving-body module of the 3D core): the row is table + rowp[0] * 6 * nodes and the
// pose (xcx, xcy, yaw) is pose[0], pose[1], pose[3], read from device memory.
template <bool D = false>
__global__ void place_nodes(const double* __restrict__ rowh, int nodes, double xcxh, double xcyh, double yawh,
                            const double* __restrict__ width, double* mx, double* my, double* ang, double* vx,
                            double* vy, double* rate, double* out, const int* rowp = nullptr,
                            const double* pose = nullptr) {
  __shared__ double sh[32];
  const double* __restrict__ row = D ? rowh + static_cast<size_t>(rowp[0]) * 6 * nodes : rowh;
  const double xcx = D ? pose[0] : xcxh, xcy = D ? pose[1] : xcyh, yaw = D ? pose[3] : yawh;
  const double c = cos(yaw), s = sin(yaw);
  double ext = 0.0;
  for (int k = threadIdx.x; k < nodes; k += blockDim.x) {
    const double fx = row[k], fy = row[nodes + k];
    const double x = xcx + (c * fx - s * fy);
    const double y = xcy + (s * fx + c * fy);
    mx[k] = x;
    my[k] = y;
    ang[k] = row[2 * nodes + k] + yaw;
    const double rx = row[3 * nodes + k], ry = row[4 * nodes + k];
    vx[k] = c * rx - s * ry;
    vy[k] = s * rx + c * ry;
    rate[k] = row[5 * nodes + k];
    const double e = hypot(x - xcx, y - xcy) + width[k];
    ext = e > ext ? e : ext;
  }
  // block maximum (order-independent)
  const int tid = threadIdx.x;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const double v = __shfl_down_sync(0xffffffffu, ext, o);
    ext = v > ext ? v : ext;
  }
  if ((tid & 31) == 0) sh[tid >> 5] = ext;
  __syncthreads();
  if (tid == 0) {
    double m = 0.0;
    for (int i = 0; i < (int)(blockDim.x >> 5); ++i) m = sh[i] > m ? sh[i] : m;
    out[0] = m;
  }
}

// Segment data and the bounding box of the nodes (out[1..4] = xmin, xmax, ymin, ymax); after place_nodes.
__global__ void place_segments(const double* __restrict__ mx, const double* __restrict__ my, int nodes, double* ex,
                               double* ey, double* iee, double* out) {
  __shared__ double sh[4][32];
  double lo_x = 1e300, hi_x = -1e300, lo_y = 1e300, hi_y = -1e300;
  for (int k = threadIdx.x; k < nodes; k += blockDim.x) {
    const double x = mx[k], y = my[k];
    lo_x = x < lo_x ? x : lo_x;
    hi_x = x > hi_x ? x : hi_x;
    lo_y = y < lo_y ? y : lo_y;
    hi_y = y > hi_y ? y : hi_y;
    if (k < nodes - 1) {
      const double dx = mx[k + 1] - x, dy = my[k + 1] - y;
      const double ee = dx * dx + dy * dy;
      ex[k] = dx;
      ey[k] = dy;
      iee[k] = ee > 0.0 ? 1.0 / ee : 0.0;
    }
  }
  const int tid = threadIdx.x;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    double v = __shfl_down_sync(0xffffffffu, lo_x, o);
    lo_x = v < lo_x ? v : lo_x;
    v = __shfl_down_sync(0xffffffffu, hi_x, o);
    hi_x = v > hi_x ? v : hi_x;
    v = __shfl_down_sync(0xffffffffu, lo_y, o);
    lo_y = v < lo_y ? v : lo_y;
    v = __shfl_down_sync(0xffffffffu, hi_y, o);
    hi_y = v > hi_y ? v : hi_y;
  }
  if ((tid & 31) == 0) {
    sh[0][tid >> 5] = lo_x;
    sh[1][tid >> 5] = hi_x;
    sh[2][tid >> 5] = lo_y;
    sh[3][tid >> 5] = hi_y;
  }
  __syncthreads();
  if (tid == 0) {
    double a = 1e300, b = -1e300, c = 1e300, d = -1e300;
    for (int i = 0; i < (int)(blockDim.x >> 5); ++i) {
      a = sh[0][i] < a ? sh[0][i] : a;
      b = sh[1][i] > b ? sh[1][i] : b;
      c = sh[2][i] < c ? sh[2][i] : c;
      d = sh[3][i] > d ? sh[3][i] : d;
    }
    out[1] = a;
    out[2] = b;
    out[3] = c;
    out[4] = d;
  }
}

// ---------------------------------------------------------------- profile

__device__ __forceinline__ double prof_width(const SwimBody& S, double s) {
  const double head = sqrt(fmax(2.0 * S.w_h * s - s * s, 0.0));
  const double q = (s - S.s_b) / (S.s_t - S.s_b);
  const double mid = S.w_h - (S.w_h - S.w_t) * q * q;
  const double tail = S.w_t * (S.length - s) / (S.length - S.s_t);
  const double out = s < S.s_b ? head : (s < S.s_t ? mid : tail);
  return (s < 0.0 || s > S.length) ? 0.0 : out;
}

__device__ __forceinline__ double prof_height(const SwimBody& S, double s) {
  const double q = (s - S.pa) / S.pa;
  const double out = S.pb * sqrt(fmax(1.0 - q * q, 0.0));
  return (s < 0.0 || s > S.length) ? 0.0 : out;
}

// ---------------------------------------------------------------- arc spline

// jnp.sinc(x) = sin(pi x) / (pi x), 1 at 0
__device__ __forceinline__ double sinc_pi(double x) {
  const double px = kPi * x;
  return x == 0.0 ? 1.0 : sin(px) / px;
}

// swimmer3d._arc: position and angle at arc length sig from a node
__device__ __forceinline__ void arc(double r0x, double r0y, double th0, double kap, double sig, double& rx, double& ry,
                                    double& th) {
  const double half = 0.5 * kap * sig;
  const double chord = sig * sinc_pi(half / kPi);
  const double mean = th0 + half;
  rx = r0x + chord * cos(mean);
  ry = r0y + chord * sin(mean);
  th = th0 + kap * sig;
}

// swimmer3d._foot_arc
__device__ __forceinline__ double foot_arc(const SwimBody& S, double px, double py, int k) {
  const double r0x = S.mx[k], r0y = S.my[k];
  const double th0 = S.ang[k];
  const double kap = (S.ang[k + 1] - th0) / S.ds;
  const double ex = S.mx[k + 1] - r0x, ey = S.my[k + 1] - r0y;
  double sig = S.ds * ((px - r0x) * ex + (py - r0y) * ey) / (ex * ex + ey * ey);
  for (int it = 0; it < S.newton; ++it) {
    double rx, ry, th;
    arc(r0x, r0y, th0, kap, sig, rx, ry, th);
    const double c = cos(th), s = sin(th);
    const double dx = px - rx, dy = py - ry;
    const double f = dx * c + dy * s;
    double fp = -1.0 + kap * (dy * c - dx * s);
    fp = fabs(fp) > 1e-12 ? fp : -1.0;
    sig = sig - f / fp;
  }
  return sig;
}

// ---------------------------------------------------------------- point-ellipse distance

__device__ __forceinline__ double sgn1(double x) { return x < 0.0 ? -1.0 : 1.0; }

// swimmer3d.ellipse_distance (Eberly's bisection). The loop stops when a step leaves the bracket
// unchanged: the map is a function of the bracket alone, so the remaining steps would not change
// it either and the result has the bits of `iters` fixed steps.
__device__ __forceinline__ double ellipse_distance(double u, double v, double a, double b, int iters, double& qu,
                                                   double& qv) {
  const double yu = fabs(u), yv = fabs(v);
  const bool swap = a < b;
  const double e0 = swap ? b : a, e1 = swap ? a : b;
  const double y0 = swap ? yv : yu;
  double y1 = swap ? yu : yv;
  const bool pos = e1 > 0.0;
  const double e0s = pos ? e0 : 1.0, e1s = pos ? e1 : 1.0;
  y1 = y1 < 1e-24 * e1s ? 0.0 : y1;
  const double z0 = y0 / e0s, z1 = y1 / e1s;
  const double g = z0 * z0 + z1 * z1 - 1.0;
  const double t = e0s / e1s;
  const double r0 = t * t;
  const double n0 = r0 * z0;
  double lo = z1 - 1.0;
  double hi = g < 0.0 ? 0.0 : hypot(n0, z1) - 1.0;
  for (int it = 0; it < iters; ++it) {
    const double mid = 0.5 * (lo + hi);
    const double ratio0 = n0 / (mid + r0);
    const double ratio1 = z1 / ((mid + 1.0 != 0.0) ? mid + 1.0 : 1.0);
    const double gm = ratio0 * ratio0 + ratio1 * ratio1 - 1.0;
    const double nlo = gm > 0.0 ? mid : lo;
    const double nhi = gm < 0.0 ? mid : hi;
    if (nlo == lo && nhi == hi) break;
    lo = nlo;
    hi = nhi;
  }
  const double root = 0.5 * (lo + hi);
  const double x0g = r0 * y0 / (root + r0);
  const double x1g = y1 / ((root + 1.0 > 0.0) ? root + 1.0 : 1.0);
  const double numer0 = e0 * y0, denom0 = e0 * e0 - e1 * e1;
  const bool inner = numer0 < denom0;
  const double xde0 = inner ? numer0 / (denom0 > 0.0 ? denom0 : 1.0) : 1.0;
  const double x0a = inner ? e0 * xde0 : e0;
  const double x1a = inner ? e1 * sqrt(fmax(1.0 - xde0 * xde0, 0.0)) : 0.0;
  const bool on = g == 0.0;
  double x0 = y1 > 0.0 ? (y0 > 0.0 ? (on ? y0 : x0g) : 0.0) : x0a;
  double x1 = y1 > 0.0 ? (y0 > 0.0 ? (on ? y1 : x1g) : e1) : x1a;
  x0 = pos ? x0 : fmin(y0, e0);
  x1 = pos ? x1 : 0.0;
  const double dist = hypot(x0 - y0, x1 - y1);
  qu = (swap ? x1 : x0) * sgn1(u);
  qv = (swap ? x0 : x1) * sgn1(v);
  return dist;
}

// ---------------------------------------------------------------- sections

struct Sec {
  double dist, delta, eta, zeta, qe, qz, c, sn, w, h;
};

// swimmer3d._section: distance from the point to the section curve E(s)
__device__ __forceinline__ Sec section(const SwimBody& S, double px, double py, double pz, double s) {
  const int nseg = S.nodes - 1;
  int k = static_cast<int>(floor(s / S.ds));
  k = k < 0 ? 0 : (k > nseg - 1 ? nseg - 1 : k);
  const double sig = s - k * S.ds;
  const double th0 = S.ang[k];
  const double kap = (S.ang[k + 1] - th0) / S.ds;
  double rx, ry, th;
  arc(S.mx[k], S.my[k], th0, kap, sig, rx, ry, th);
  Sec o;
  o.c = cos(th);
  o.sn = sin(th);
  const double dx = px - rx, dy = py - ry;
  o.delta = dx * o.c + dy * o.sn;
  o.eta = dy * o.c - dx * o.sn;
  o.zeta = pz - S.z0;
  o.w = prof_width(S, s);
  o.h = prof_height(S, s);
  const double e = ellipse_distance(o.eta, o.zeta, o.w, o.h, S.bisect, o.qe, o.qz);
  o.dist = sqrt(o.delta * o.delta + e * e);
  return o;
}

// swimmer3d.section_velocity: (r_t + theta_t e_z x (p - r))(s), the horizontal components
__device__ __forceinline__ void section_velocity(const SwimBody& S, double px, double py, double s, double& ux,
                                                 double& uy) {
  const int nseg = S.nodes - 1;
  int k = static_cast<int>(floor(s / S.ds));
  k = k < 0 ? 0 : (k > nseg - 1 ? nseg - 1 : k);
  const double sig = s - k * S.ds;
  const double t0 = S.ang[k], kk = (S.ang[k + 1] - S.ang[k]) / S.ds;
  const double dt0 = S.rate[k], dkk = (S.rate[k + 1] - S.rate[k]) / S.ds;
  // jvp of _arc in (x0, y0, t0, kk) at fixed sig
  const double half = 0.5 * kk * sig, dhalf = 0.5 * dkk * sig;
  const double x = half / kPi, dx = dhalf / kPi;
  const double pix = kPi * x, dpix = kPi * dx;
  double snc = 1.0, dsnc = 0.0;
  if (x != 0.0) {
    const double sp = sin(pix), cp = cos(pix);
    snc = sp / pix;
    dsnc = cp * dpix / pix + (-dpix * sp) / (pix * pix);
  }
  const double chord = sig * snc, dchord = sig * dsnc;
  const double mean = t0 + half, dmean = dt0 + dhalf;
  const double cm = cos(mean), sm = sin(mean);
  const double rx = S.mx[k] + chord * cm;
  const double ry = S.my[k] + chord * sm;
  const double vx = S.vx[k] + (dchord * cm + chord * (-sm) * dmean);
  const double vy = S.vy[k] + (dchord * sm + chord * cm * dmean);
  const double w = dt0 + dkk * sig;
  ux = vx - w * (py - ry);
  uy = vy + w * (px - rx);
}

// ---------------------------------------------------------------- signed distance on the window

// Outputs on the window, per point set q (q < 3: the lower faces across the reference direction q; q = 3:
// the cell centres): dist[q], foot[q], and for q < 3 nrm[q][e] (e the reference component of the
// normal) and udef[q] (the q-component of u_def). One thread per point.
struct SdfOut {
  double* dist;  // [4][cells]
  double* foot;  // [4][cells]
  double* nrm;   // [3][3][cells]
  double* udef;  // [3][cells]
};

// The values of one point (point set q) for one swimmer: what sdf_point writes.
struct SdfVal {
  double dist, foot;
  double nrm[3];  // x, y, z
  double udef;
};

__device__ __forceinline__ void sdf_eval(const SwimBody& S, double px, double py, double pz, int q, SdfVal& v) {
  const int nseg = S.nodes - 1;

  bool far = false;
  if (S.cull) {
    far = fabs(pz - S.z0) > S.cull_v || px < S.bb[0] - S.cull_h || px > S.bb[1] + S.cull_h ||
          py < S.bb[2] - S.cull_h || py > S.bb[3] + S.cull_h;
  }
  // swimmer2d.nearest_segment: the first segment with the smallest squared distance. The segments are
  // searched in blocks of kBlock: every point of a block lies within kBlock / 2 segment lengths
  // (at most ds each) of the block's middle node, so a block whose middle node is farther than the
  // nearest middle node by more than that cannot hold the nearest segment and is skipped. The
  // blocks that remain are scanned in index order with a strict comparison: the brute-force result.
  double best = HUGE_VAL;
  int kb = 0;
  if (!far) {
    const int nblock = (nseg + kBlock - 1) / kBlock;
    const double reach = 0.5 * kBlock * S.ds * (1.0 + 1e-9) + 1e-12;
    double ub = HUGE_VAL;
    for (int b = 0; b < nblock; ++b) {
      const int kc = min(b * kBlock + kBlock / 2, nseg);
      const double dx = px - S.mx[kc], dy = py - S.my[kc];
      const double dc = sqrt(dx * dx + dy * dy);
      ub = dc < ub ? dc : ub;
    }
    if (S.cull && ub - reach > S.cull_h) {
      far = true;
    } else {
      for (int b = 0; b < nblock; ++b) {
        const int kc = min(b * kBlock + kBlock / 2, nseg);
        const double cx = px - S.mx[kc], cy = py - S.my[kc];
        if (sqrt(cx * cx + cy * cy) > ub + reach) continue;
        const int k1 = min((b + 1) * kBlock, nseg);
        for (int k = b * kBlock; k < k1; ++k) {
          const double sex = S.ex[k], sey = S.ey[k];
          const double dx = px - S.mx[k], dy = py - S.my[k];
          double tt = (dx * sex + dy * sey) * S.iee[k];
          tt = tt < 0.0 ? 0.0 : (tt > 1.0 ? 1.0 : tt);
          const double rx = dx - tt * sex, ry = dy - tt * sey;
          const double d2 = rx * rx + ry * ry;
          if (d2 < best) {
            best = d2;
            kb = k;
          }
        }
      }
      if (S.cull && sqrt(best) > S.cull_h) far = true;
    }
  }
  if (far) {
    v.dist = kFar;
    v.foot = 0.0;
    for (int e = 0; e < 3; ++e) v.nrm[e] = 0.0;
    v.udef = 0.0;
    return;
  }
  // swimmer3d.foot
  double sig = foot_arc(S, px, py, kb);
  int k = kb + (sig < 0.0 ? -1 : (sig > S.ds ? 1 : 0));
  k = k < 0 ? 0 : (k > nseg - 1 ? nseg - 1 : k);
  sig = foot_arc(S, px, py, k);
  if (k != 0 && sig < 0.0) sig = 0.0;
  if (k != nseg - 1 && sig > S.ds) sig = S.ds;
  const double s_raw = k * S.ds + sig;
  const double s_star = s_raw < 0.0 ? 0.0 : (s_raw > S.length ? S.length : s_raw);
  const Sec at = section(S, px, py, pz, s_star);
  const bool inside = (s_raw > 0.0) && (s_raw < S.length) &&
                      (at.eta * at.eta * at.h * at.h + at.zeta * at.zeta * at.w * at.w < at.w * at.w * at.h * at.h);
  const double half = S.bracket * at.dist;
  const double lo = fmax(s_star - half, 0.0);
  const double hi = fmin(s_star + half, S.length);
  // the samples of the bracket; the first smallest one
  double d_best = HUGE_VAL, s_best = lo;
  int jb = 0;
  for (int j = 0; j < S.samples; ++j) {
    const double ss = lo + (hi - lo) * S.frac[j];
    const double dk = section(S, px, py, pz, ss).dist;
    if (dk < d_best) {
      d_best = dk;
      s_best = ss;
      jb = j;
    }
  }
  const int ja = jb - 1 < 0 ? 0 : jb - 1, jc = jb + 1 > S.samples - 1 ? S.samples - 1 : jb + 1;
  double a = lo + (hi - lo) * S.frac[ja];
  double b = lo + (hi - lo) * S.frac[jc];
  // swimmer3d._golden
  double cc = b - S.gold * (b - a);
  double dd = a + S.gold * (b - a);
  double fc = section(S, px, py, pz, cc).dist;
  double fd = section(S, px, py, pz, dd).dist;
  for (int it = 0; it < S.golden; ++it) {
    const bool left = fc < fd;
    const double a2 = left ? a : cc, b2 = left ? dd : b;
    const double xn = left ? b2 - S.gold * (b2 - a2) : a2 + S.gold * (b2 - a2);
    const double fn = section(S, px, py, pz, xn).dist;
    const double nc = left ? xn : dd, nd = left ? cc : xn;
    const double nfc = left ? fn : fd, nfd = left ? fc : fn;
    a = a2;
    b = b2;
    cc = nc;
    dd = nd;
    fc = nfc;
    fd = nfd;
  }
  const bool left = fc < fd;
  const double s_gold = left ? cc : dd, d_gold = left ? fc : fd;
  double s_min = d_gold < d_best ? s_gold : s_best;
  const double d_min = fmin(d_gold, d_best);
  s_min = at.dist <= d_min ? s_star : s_min;
  const Sec nr = section(S, px, py, pz, s_min);
  const double sign = inside ? -1.0 : 1.0;
  v.dist = sign * nr.dist;
  v.foot = s_star;
  for (int e = 0; e < 3; ++e) v.nrm[e] = 0.0;
  v.udef = 0.0;
  if (q < 3) {
    const double ge = nr.eta - nr.qe;
    const double gx = nr.delta * nr.c - ge * nr.sn;
    const double gy = nr.delta * nr.sn + ge * nr.c;
    const double gz = nr.zeta - nr.qz;
    const double ne = nr.w > 0.0 ? nr.qe / (nr.w > 0.0 ? nr.w * nr.w : 1.0) : sgn1(nr.eta);
    const double nz = nr.h > 0.0 ? nr.qz / (nr.h > 0.0 ? nr.h * nr.h : 1.0) : 0.0;
    double nn = hypot(ne, nz);
    nn = nn > 0.0 ? nn : 1.0;
    const bool away = nr.dist > kTiny;
    const double safe = away ? nr.dist : 1.0;
    const double nx = away ? sign * gx / safe : -nr.sn * ne / nn;
    const double ny = away ? sign * gy / safe : nr.c * ne / nn;
    const double nzz = away ? sign * gz / safe : nz / nn;
    v.nrm[0] = nx;   // the reference's order: x, y, z
    v.nrm[1] = ny;
    v.nrm[2] = nzz;
    double ux = 0.0, uy = 0.0;
    if (q != 2) section_velocity(S, px, py, s_star, ux, uy);
    v.udef = q == 0 ? ux : (q == 1 ? uy : 0.0);
  }
}


// ---------------------------------------------------------------- the shared window (the core's order)

constexpr int kMaxBodies = 4;
constexpr int kMaxModes = 6;                     // rigid modes of one body
constexpr int kMaxAll = kMaxModes * kMaxBodies;  // of all bodies

// Cells start + k (periodic) of the grid, k < w, per reference direction.
struct Win {
  int n[3];   // grid cells
  int s[3];   // first cell, wrapped into [0, n)
  int u[3];   // first cell, not wrapped (points keep their unwrapped coordinates)
  int w[3];
  int cells;
};

__device__ __forceinline__ int wrapn(int i, int n) {
  i %= n;
  return i < 0 ? i + n : i;
}

__device__ __forceinline__ void win_cell(const Win& W, int c, int& k0, int& k1, int& k2) {
  k2 = c % W.w[2];
  const int q = c / W.w[2];
  k1 = q % W.w[1];
  k0 = q / W.w[1];
}

// Local index of grid cell (i0, i1, i2) (any integers), or -1 outside the window.
__device__ __forceinline__ int win_loc(const Win& W, int i0, int i1, int i2) {
  const int l0 = wrapn(i0 - W.s[0], W.n[0]), l1 = wrapn(i1 - W.s[1], W.n[1]), l2 = wrapn(i2 - W.s[2], W.n[2]);
  if (l0 >= W.w[0] || l1 >= W.w[1] || l2 >= W.w[2]) return -1;
  return (l0 * W.w[1] + l1) * W.w[2] + l2;
}

__device__ __forceinline__ int win_nb(const Win& W, int k0, int k1, int k2, int d0, int d1, int d2) {
  return win_loc(W, W.s[0] + k0 + d0, W.s[1] + k1 + d1, W.s[2] + k2 + d2);
}

// The point of thread t: point set q (0..2 the lower faces across x, y, z; 3 the centres), cell c, coordinates.
__device__ __forceinline__ bool sdf_where(const Win& W, double h, int64_t t, int& q, int& c, double& px, double& py,
                                          double& pz) {
  if (t >= 4 * static_cast<int64_t>(W.cells)) return false;
  q = static_cast<int>(t / W.cells);
  c = static_cast<int>(t - static_cast<int64_t>(q) * W.cells);
  int k0, k1, k2;
  win_cell(W, c, k0, k1, k2);
  px = ((W.u[0] + k0) + (q == 0 ? 0.0 : 0.5)) * h;
  py = ((W.u[1] + k1) + (q == 1 ? 0.0 : 0.5)) * h;
  pz = ((W.u[2] + k2) + (q == 2 ? 0.0 : 0.5)) * h;
  return true;
}

__device__ __forceinline__ void sdf_write(const Win& W, const SdfOut& o, int q, int c, const SdfVal& v) {
  const int64_t iq = static_cast<int64_t>(q) * W.cells + c;
  o.dist[iq] = v.dist;
  o.foot[iq] = v.foot;
  if (q < 3) {
    const int64_t base = static_cast<int64_t>(q) * 3 * W.cells + c;
    for (int e = 0; e < 3; ++e) o.nrm[base + static_cast<int64_t>(e) * W.cells] = v.nrm[e];
    o.udef[iq] = v.udef;
  }
}

struct SwimN {
  SwimBody s[kMaxBodies];
  int nb;
};

// The nearest of nb swimmers at every point of the window (strictly smallest signed distance, the first on ties),
// its index in own[q][c], and per block the points where the second nearest is within `reach` (a contact).
// pose[4 b + 0..3] and box[5 b + 1..4]: body b's centre, yaw and node box (place_segments' out[1..4]).
__global__ void __launch_bounds__(256) sdf_points(const Win* Wd, const SwimN Sp, double h, const SdfOut o,
                                                  const double* pose, const double* box,
                                                  unsigned char* __restrict__ own, double reach,
                                                  double* __restrict__ cpart) {
  __shared__ SwimBody S[kMaxBodies];
  __shared__ double sh[32];
  if (threadIdx.x < Sp.nb) {
    const int b = threadIdx.x;
    S[b] = Sp.s[b];
    S[b].z0 = pose[4 * b + 2];
    for (int j = 0; j < 4; ++j) S[b].bb[j] = box[5 * b + 1 + j];
  }
  __syncthreads();
  const Win& W = *Wd;
  const int64_t t = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  int q, c;
  double px, py, pz;
  double hit = 0.0;
  if (sdf_where(W, h, t, q, c, px, py, pz)) {
    SdfVal best, v;
    sdf_eval(S[0], px, py, pz, q, best);
    int ob = 0;
    double second = HUGE_VAL;
    for (int b = 1; b < Sp.nb; ++b) {
      sdf_eval(S[b], px, py, pz, q, v);
      if (v.dist < best.dist) {
        second = best.dist;
        best = v;
        ob = b;
      } else if (v.dist < second) {
        second = v.dist;
      }
    }
    sdf_write(W, o, q, c, best);
    own[static_cast<int64_t>(q) * W.cells + c] = static_cast<unsigned char>(ob);
    hit = second < reach ? 1.0 : 0.0;
  }
  double a = hit;
  for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = a;
  __syncthreads();
  if (threadIdx.x == 0) {
    double tot = 0.0;
    for (int i = 0; i < static_cast<int>(blockDim.x >> 5); ++i) tot += sh[i];
    cpart[blockIdx.x] = tot;
  }
}

// ---------------------------------------------------------------- block sums

// The core's block sum (flow.cuh): the including file includes flow.cuh first (inside a namespace of its own,
// as rigid.cuh is included by deform.cu) and names it kern3.
using kern3::block_sum;

// out[q] = sum_b part[q nb + b], in index order.
__global__ void fold_rows(const double* __restrict__ part, int nb, int count, double* out) {
  __shared__ double sh[32];
  for (int q = 0; q < count; ++q) {
    double s = 0.0;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) s += part[static_cast<int64_t>(q) * nb + b];
    const double t = block_sum(s, sh);
    if (threadIdx.x == 0) out[q] = t;
  }
}

// ---------------------------------------------------------------- assembly

__device__ __forceinline__ double kern0(double x) {
  const double s = x < -1.0 ? -1.0 : (x > 1.0 ? 1.0 : x);
  const double k = 0.5 + 0.5 * s + 0.5 * sin(kPi * s) / kPi;
  return x <= -1.0 ? 0.0 : (x >= 1.0 ? 1.0 : k);
}

__device__ __forceinline__ double kern1(double x) {
  const double s = x < -1.0 ? -1.0 : (x > 1.0 ? 1.0 : x);
  const double k = 0.25 * (1.0 - s * s) - 0.5 * (s * sin(kPi * s) + (1.0 + cos(kPi * s)) / kPi) / kPi;
  return fabs(x) >= 1.0 ? 0.0 : k;
}

// The window's immersion data (face set q along window axis q = the reference direction q).
struct Imm {
  double* dist;    // [4][cells]
  double* nrm;     // [3][3][cells]: face set, component (x, y, z)
  double* udef;    // [3][cells]
  double* mu0;     // [3][cells]
  double* mu1n;    // [3][3][cells]
  double* sigma;   // [cells]
  double* fluidc;  // [cells]
  unsigned char* live;
  unsigned char* ra;
  unsigned char* rb;
  unsigned char* own;  // [4][cells]
};

__global__ void __launch_bounds__(256) mu_faces(const Win* Wd, const Imm I, double eps) {
  const Win& W = *Wd;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= W.cells) return;
  for (int q = 0; q < 3; ++q) I.mu0[q * W.cells + c] = kern0(I.dist[q * W.cells + c] / eps);
  I.fluidc[c] = kern0(I.dist[3 * W.cells + c] / eps);
}

__device__ __forceinline__ double mu0_at(const Win& W, const Imm& I, int q, int loc) {
  return loc < 0 ? 1.0 : I.mu0[q * W.cells + loc];
}

__global__ void __launch_bounds__(256) pin_init(const Win* Wd, const Imm I) {
  const Win& W = *Wd;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= W.cells) return;
  int k0, k1, k2;
  win_cell(W, c, k0, k1, k2);
  bool dead = true;
  for (int q = 0; q < 3; ++q) {
    const int up = win_nb(W, k0, k1, k2, q == 0, q == 1, q == 2);
    dead = dead && I.mu0[q * W.cells + c] == 0.0 && mu0_at(W, I, q, up) == 0.0;
  }
  I.live[c] = dead ? 0 : 1;
  I.ra[c] = (!dead && I.fluidc[c] >= 0.5) ? 1 : 0;
}

__global__ void __launch_bounds__(256) pin_sweep(const Win* Wd, const Imm I, double threshold,
                                                 const unsigned char* __restrict__ rin, unsigned char* __restrict__ rout) {
  const Win& W = *Wd;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= W.cells) return;
  int k0, k1, k2;
  win_cell(W, c, k0, k1, k2);
  bool out = rin[c] != 0;
  for (int q = 0; q < 3; ++q) {
    const int dn = win_nb(W, k0, k1, k2, -(q == 0), -(q == 1), -(q == 2));
    const int up = win_nb(W, k0, k1, k2, q == 0, q == 1, q == 2);
    const bool rdn = dn < 0 ? true : rin[dn] != 0;
    const bool rup = up < 0 ? true : rin[up] != 0;
    out = out || (I.mu0[q * W.cells + c] >= threshold && rdn) || (mu0_at(W, I, q, up) >= threshold && rup);
  }
  rout[c] = (out && I.live[c]) ? 1 : 0;
}

__global__ void __launch_bounds__(256) pin_apply(const Win* Wd, const Imm I, const unsigned char* __restrict__ reached) {
  const Win& W = *Wd;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= W.cells) return;
  int k0, k1, k2;
  win_cell(W, c, k0, k1, k2);
  const bool weak = I.live[c] && !reached[c];
  for (int q = 0; q < 3; ++q) {
    const int dn = win_nb(W, k0, k1, k2, -(q == 0), -(q == 1), -(q == 2));
    const bool wdn = dn < 0 ? false : (I.live[dn] && !reached[dn]);
    if (weak || wdn) I.mu0[q * W.cells + c] = 0.0;
  }
}

// mu1 n on the faces and sigma = (1 - mu0(centre)) D u_def, the divergence summed in the order x, y, z.
__global__ void __launch_bounds__(256) mu1_sigma(const Win* Wd, const Imm I, double eps, double h, int pinned,
                                                 int sigma_on) {
  const Win& W = *Wd;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= W.cells) return;
  int k0, k1, k2;
  win_cell(W, c, k0, k1, k2);
  double dv[3];
  for (int q = 0; q < 3; ++q) {
    const double m1 = eps * kern1(I.dist[q * W.cells + c] / eps);
    const bool zero = pinned && I.mu0[q * W.cells + c] == 0.0;
    for (int e = 0; e < 3; ++e) {
      const int64_t j = (static_cast<int64_t>(q) * 3 + e) * W.cells + c;
      I.mu1n[j] = zero ? 0.0 : m1 * I.nrm[j];
    }
    const int up = win_nb(W, k0, k1, k2, q == 0, q == 1, q == 2);
    const double uu = up < 0 ? 0.0 : I.udef[q * W.cells + up];
    dv[q] = uu - I.udef[q * W.cells + c];
  }
  const double div = ((dv[0] + dv[1]) + dv[2]) / h;
  I.sigma[c] = sigma_on ? (1.0 - I.fluidc[c]) * div : 0.0;
}

// The rigid modes of nb bodies of mb modes each (mb = 4: Tx, Ty, Tz, Rz; 6: Tx, Ty, Tz, Rx, Ry, Rz), about the
// bodies' centres, nearest periodic image (free_body.rigid_modes).
struct Modes {
  int m, nb, mb;
  int n[3];
  double h;
  double xb[kMaxBodies][3];
  double per[3];
};

__device__ __forceinline__ double mode_rel(const Modes& M, const double* xc, int c, int d, int i0, int i1, int i2) {
  const int i = c == 0 ? i0 : (c == 1 ? i1 : i2);
  const int idx = wrapn(i, M.n[c]);
  const double off = d == c ? 0.0 : 0.5;
  double r = (idx + off) * M.h - xc[c];
  r = r - M.per[c] * rint(r / M.per[c]);
  return r;
}

// Component d (reference direction) of mode j on the lower d-face of cell (i0, i1, i2), unmasked.
__device__ __forceinline__ double mode_val(const Modes& M, int j, int d, int i0, int i1, int i2) {
  const int b = j / M.mb;
  j -= b * M.mb;
  if (j < 3) return j == d ? 1.0 : 0.0;
  const int a = M.mb == 4 ? 2 : j - 3;
  if (a == d) return 0.0;
  const int c = 3 - a - d;
  const double r = mode_rel(M, M.xb[b], c, d, i0, i1, i2);
  const int sgn = ((d - a) * (a - c) * (c - d)) / 2;
  return sgn > 0 ? r : -r;
}

// The block-diagonal mass sums of free_body.momentum_free (the face set and the
// reference direction being the same index here): rows (((b mb + j) mb + k) 3 + d) and ((nb mb mb + b mb + j) 3 + d).
__global__ void __launch_bounds__(256) mass_sums(const Win* Wd, const Imm I, const Modes* Md,
                                                 double* __restrict__ part, int nblk) {
  const Win& W = *Wd;
  const Modes& M = *Md;
  __shared__ double sh[32];
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int nbd = M.nb, mb = M.mb;
  double e[kMaxModes][3], wt[3], ud[3];
  int ob[3] = {0, 0, 0};
  for (int d = 0; d < 3; ++d) {
    wt[d] = 0.0;
    ud[d] = 0.0;
    for (int j = 0; j < kMaxModes; ++j) e[j][d] = 0.0;
  }
  if (c < W.cells) {
    int k0, k1, k2;
    win_cell(W, c, k0, k1, k2);
    for (int d = 0; d < 3; ++d) {
      wt[d] = 1.0 - I.mu0[d * W.cells + c];
      ud[d] = I.udef[d * W.cells + c];
      ob[d] = static_cast<int>(I.own[d * W.cells + c]);
      if (wt[d] != 0.0)
        for (int j = 0; j < mb; ++j) e[j][d] = mode_val(M, ob[d] * mb + j, d, W.s[0] + k0, W.s[1] + k1, W.s[2] + k2);
    }
  }
  for (int b = 0; b < nbd; ++b)
    for (int j = 0; j < mb; ++j) {
      for (int k = 0; k < mb; ++k)
        for (int d = 0; d < 3; ++d) {
          const double t = block_sum(ob[d] == b ? e[j][d] * (wt[d] * e[k][d]) : 0.0, sh);
          if (threadIdx.x == 0) part[(((b * mb + j) * mb + k) * 3 + d) * nblk + blockIdx.x] = t;
        }
      for (int d = 0; d < 3; ++d) {
        const double t = block_sum(ob[d] == b ? e[j][d] * (wt[d] * ud[d]) : 0.0, sh);
        if (threadIdx.x == 0) part[((nbd * mb * mb + b * mb + j) * 3 + d) * nblk + blockIdx.x] = t;
      }
    }
}

// ---------------------------------------------------------------- the geometry's state (one thread)

struct GeomDyn {
  double pose[kMaxBodies][4];   // the bodies' centres (x, y, z) and yaws for the geometry being built
  int row;                      // the kinematics row
  Win win;
  Modes M;
  double gsum[kMaxBodies][5];   // place_nodes / place_segments: extent, node box
  double extent;
  double mass[kMaxAll * kMaxAll], corr[kMaxAll];
  double contact;
  int escape;                   // 1 + the first body outside the shared window, else 0
};

struct GeomConst {
  int nb, mb, m;
  int n[3], win[3], bwin[3];
  int cells;
  double h, vol;
};

// The window of the bodies at pose: its start from the middle of their centres' bounding box (one body: its centre),
// the window escape check, the modes' centres.
__global__ void geom_begin(GeomDyn* d, const GeomConst c) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  double g[3];
  for (int e = 0; e < 3; ++e) {
    double lo = d->pose[0][e], hi = d->pose[0][e];
    for (int b = 1; b < c.nb; ++b) {
      lo = fmin(lo, d->pose[b][e]);
      hi = fmax(hi, d->pose[b][e]);
    }
    g[e] = c.nb == 1 ? d->pose[0][e] : 0.5 * (lo + hi);
  }
  Win W;
  for (int e = 0; e < 3; ++e) {
    W.n[e] = c.n[e];
    W.w[e] = c.win[e];
    W.u[e] = static_cast<int>(floor(g[e] / c.h + 0.0 - 0.5 * c.win[e]));
    W.s[e] = wrapn(W.u[e], c.n[e]);
  }
  W.cells = c.cells;
  d->win = W;
  d->escape = 0;
  for (int b = 0; b < c.nb && c.nb > 1; ++b)
    for (int e = 0; e < 3; ++e) {
      if (c.win[e] >= c.n[e]) continue;
      const int sb = static_cast<int>(floor(d->pose[b][e] / c.h + 0.0 - 0.5 * c.bwin[e]));
      if ((sb < W.u[e] || sb + c.bwin[e] > W.u[e] + c.win[e]) && d->escape == 0) d->escape = b + 1;
    }
  for (int b = 0; b < c.nb; ++b)
    for (int e = 0; e < 3; ++e) d->M.xb[b][e] = d->pose[b][e];
}

// x of a x = b, Gaussian elimination with partial pivoting.
__device__ inline void solve_small(int n, const double* a_in, const double* b_in, double* x) {
  double a[kMaxAll][kMaxAll], b[kMaxAll];
  for (int i = 0; i < n; ++i) {
    b[i] = b_in[i];
    for (int j = 0; j < n; ++j) a[i][j] = a_in[i * n + j];
  }
  for (int k = 0; k < n; ++k) {
    int piv = k;
    for (int i = k + 1; i < n; ++i)
      if (fabs(a[i][k]) > fabs(a[piv][k])) piv = i;
    if (piv != k) {
      for (int j = 0; j < n; ++j) {
        const double t = a[k][j];
        a[k][j] = a[piv][j];
        a[piv][j] = t;
      }
      const double t = b[k];
      b[k] = b[piv];
      b[piv] = t;
    }
    for (int i = k + 1; i < n; ++i) {
      const double l = a[i][k] / a[k][k];
      for (int j = k + 1; j < n; ++j) a[i][j] -= l * a[k][j];
      b[i] -= l * b[k];
    }
  }
  for (int i = n - 1; i >= 0; --i) {
    double s = b[i];
    for (int j = i + 1; j < n; ++j) s -= a[i][j] * x[j];
    x[i] = s / a[i][i];
  }
}

// The extent, the mass matrix (zero off the diagonal blocks) and the momentum correction; the contact count.
// sums: fold_rows of mass_sums ((nb mb mb + m) 3 rows); csum: fold of sdf_points' contact counts.
__global__ void geom_finish(GeomDyn* d, const GeomConst c, const double* sums, const double* csum) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  double ext = d->gsum[0][0];
  for (int b = 1; b < c.nb; ++b) ext = d->gsum[b][0] > ext ? d->gsum[b][0] : ext;
  d->extent = ext;
  d->contact = csum[0];
  const int m = c.m, mb = c.mb, nb = c.nb;
  if (m == 0) return;
  double pm[kMaxAll];
  for (int j = 0; j < m; ++j) {
    const int bj = j / mb;
    for (int k = 0; k < m; ++k) {
      if (k / mb != bj) {
        d->mass[j * m + k] = 0.0;
        continue;
      }
      const double* v = sums + ((bj * mb + (j - bj * mb)) * mb + (k - bj * mb)) * 3;
      d->mass[j * m + k] = c.vol * (((0.0 + v[0]) + v[1]) + v[2]);
    }
    const double* v = sums + (nb * mb * mb + j) * 3;
    pm[j] = c.vol * (((0.0 + v[0]) + v[1]) + v[2]);
  }
  double corr[kMaxAll];
  solve_small(m, d->mass, pm, corr);
  for (int j = 0; j < m; ++j) d->corr[j] = corr[j];
}

}  // namespace fluidcraft::step3d::swim
