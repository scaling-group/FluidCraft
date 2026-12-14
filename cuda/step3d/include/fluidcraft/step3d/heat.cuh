// Kernels of the temperature module of the 3D core (include/fluidcraft/step3d/heat.h). Moved from
// cuda/heat3d/src/kernels.cuh at tag h1-reference with only the
// namespace changed (fluidcraft::heat3d::k -> fluidcraft::step3d::heat): the arithmetic of every kernel is that of
// H1, so the step gives H1's bits. One thread per cell, grid-stride; every per-cell update is a device
// function that writes the reference's expression in the reference's order.
// The build has no implicit FMA contraction (--fmad=false).

#pragma once

#include <cstdint>

namespace fluidcraft::step3d::heat {

struct Grid {
  int n0, n1, n2;
  double h;
  int own0;  // planes the stage kernels work on (n0; HeatConfig::part: the own planes, the halos after them)
};

__device__ __forceinline__ int wrap(int i, int n) { return i < 0 ? i + n : (i >= n ? i - n : i); }

__device__ __forceinline__ void coords(const Grid& g, int64_t i, int& z, int& y, int& x) {
  x = static_cast<int>(i % g.n2);
  const int64_t q = i / g.n2;
  y = static_cast<int>(q % g.n1);
  z = static_cast<int>(q / g.n1);
}

// conduct(T)[i] = -D(-kappa G T)[i] / ... as fluidcraft.ref.heat.make_operators: the flux through the lower
// d-face is -kappa_d (T[i] - T[i - e_d]) / h, the divergence sum_d (F_d[i + e_d] - F_d[i]) / h, negated.
// Periodic indices (jnp.roll); bounded directions read their filled ghost layers.
__device__ __forceinline__ double conduct_at(const Grid& g, const double* __restrict__ t,
                                             const double* __restrict__ k0, const double* __restrict__ k1,
                                             const double* __restrict__ k2, int64_t i, int z, int y, int x) {
  const int64_t n12 = static_cast<int64_t>(g.n1) * g.n2;
  const int64_t izm = wrap(z - 1, g.n0) * n12 + static_cast<int64_t>(y) * g.n2 + x;
  const int64_t izp = wrap(z + 1, g.n0) * n12 + static_cast<int64_t>(y) * g.n2 + x;
  const int64_t base = static_cast<int64_t>(z) * n12;
  const int64_t iym = base + static_cast<int64_t>(wrap(y - 1, g.n1)) * g.n2 + x;
  const int64_t iyp = base + static_cast<int64_t>(wrap(y + 1, g.n1)) * g.n2 + x;
  const int64_t row = base + static_cast<int64_t>(y) * g.n2;
  const int64_t ixm = row + wrap(x - 1, g.n2);
  const int64_t ixp = row + wrap(x + 1, g.n2);
  const double h = g.h;
  const double tc = t[i];
  const double f0 = -k0[i] * ((tc - t[izm]) / h);
  const double f0p = -k0[izp] * ((t[izp] - tc) / h);
  const double f1 = -k1[i] * ((tc - t[iym]) / h);
  const double f1p = -k1[iyp] * ((t[iyp] - tc) / h);
  const double f2 = -k2[i] * ((tc - t[ixm]) / h);
  const double f2p = -k2[ixp] * ((t[ixp] - tc) / h);
  const double div = ((f0p - f0) + (f1p - f1)) + (f2p - f2);
  return -(div / h);
}

struct Coef {
  const double* k0;
  const double* k1;
  const double* k2;
  const double* cap;
  const double* src;   // null: zero source
  const double* b0;    // null: zero b0
  const unsigned char* free;
};

__device__ __forceinline__ double src_at(const Coef& c, int64_t i) { return c.src ? c.src[i] : 0.0; }
__device__ __forceinline__ double b0_at(const Coef& c, int64_t i) { return c.b0 ? c.b0[i] : 0.0; }

// Implicit first stage (heat.make_stages, first): i0 = conduct(T), rhs1 = (C T + dt e0 + (1 - gamma) dt i0)
// / (gamma dt) + b0 with e0 = S; Y = T (the iterate starts from T).
__global__ void __launch_bounds__(256) stage1(Grid g, Coef c, double dt, double c1, double gdt,
                                              const double* __restrict__ t, double* __restrict__ i0,
                                              double* __restrict__ rhs, double* __restrict__ y) {
  const int64_t cells = static_cast<int64_t>(g.own0) * g.n1 * g.n2;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < cells;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int z, yy, x;
    coords(g, i, z, yy, x);
    const double tc = t[i];
    const double cd = c.free[i] ? conduct_at(g, t, c.k0, c.k1, c.k2, i, z, yy, x) : 0.0;
    const double e0 = src_at(c, i);
    i0[i] = cd;
    rhs[i] = (c.cap[i] * tc + dt * e0 + c1 * cd) / gdt + b0_at(c, i);
    y[i] = tc;
  }
}

// Implicit second stage (heat.make_stages, second): i1 = conduct(Y), rhs2 = (C T + 0.5 dt (e0 + e1)
// + dt (0.5 i0 + (0.5 - gamma) i1)) / (gamma dt) + b0; T = Y (the iterate of the second solve). The
// cell reads its own T before writing it; the neighbours read are those of Y.
__global__ void __launch_bounds__(256) stage2(Grid g, Coef c, double dt, double hdt, double gdt, double chalf,
                                              const double* __restrict__ i0, const double* __restrict__ y,
                                              double* __restrict__ rhs, double* t) {
  const int64_t cells = static_cast<int64_t>(g.own0) * g.n1 * g.n2;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < cells;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int z, yy, x;
    coords(g, i, z, yy, x);
    const double tc = t[i];
    const double yc = y[i];
    const double cd = c.free[i] ? conduct_at(g, y, c.k0, c.k1, c.k2, i, z, yy, x) : 0.0;
    const double e = src_at(c, i);
    rhs[i] = (c.cap[i] * tc + hdt * (e + e) + dt * (0.5 * i0[i] + chalf * cd)) / gdt + b0_at(c, i);
    t[i] = yc;
  }
}

// Explicit first stage: r0 = (S + conduct(T)) / C, Y = T + dt r0 on the free cells, T elsewhere.
__global__ void __launch_bounds__(256) ex1(Grid g, Coef c, double dt, const double* __restrict__ t,
                                           double* __restrict__ r0, double* __restrict__ y) {
  const int64_t cells = static_cast<int64_t>(g.own0) * g.n1 * g.n2;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < cells;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int z, yy, x;
    coords(g, i, z, yy, x);
    const double tc = t[i];
    const double cd = c.free[i] ? conduct_at(g, t, c.k0, c.k1, c.k2, i, z, yy, x) : 0.0;
    const double r = (src_at(c, i) + cd) / c.cap[i];
    r0[i] = r;
    y[i] = c.free[i] ? tc + dt * r : tc;
  }
}

// Explicit second stage: r1 = (S + conduct(Y)) / C, T = T + 0.5 dt (r0 + r1) on the free cells.
__global__ void __launch_bounds__(256) ex2(Grid g, Coef c, double hdt, const double* __restrict__ r0,
                                           const double* __restrict__ y, double* t) {
  const int64_t cells = static_cast<int64_t>(g.own0) * g.n1 * g.n2;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < cells;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int z, yy, x;
    coords(g, i, z, yy, x);
    if (!c.free[i]) continue;
    const double cd = conduct_at(g, y, c.k0, c.k1, c.k2, i, z, yy, x);
    const double r1 = (src_at(c, i) + cd) / c.cap[i];
    t[i] = t[i] + hdt * (r0[i] + r1);
  }
}

// ---------------------------------------------------------------- convection (the coupled step, step3d H1)
//
// e = -c_f D(u T^) + S of fluidcraft.ref.heat.make_operators (explicit) on the free cells: the flux through the lower
// d-face is (c_f u_d) T^, T^ the face value of the scheme from the upwind side by the sign of u_d
// (u >= 0: face(T[i - 2e], T[i - e], T[i]); else face(T[i + e], T[i], T[i - e])), the mean of the two cells on the
// boundary faces of a bounded direction. New kernels (stage1c, stage2c); the conduction-only kernels above are
// unchanged.

struct Adv {
  const double* u0;
  const double* u1;
  const double* u2;
  double cf;      // heat capacity of the fluid (Thermal.cf)
  int scheme;     // 0 central, 1 quick, 2 limited QUICK (lo = 1 + beta, hi = beta), 3 first-order upwind
  double lo, hi;
  int edge_a[3];  // per direction the face indices of the two boundary planes (-1: periodic)
  int edge_b[3];
};

__device__ __forceinline__ double median3(double a, double b, double c) {
  return fmax(fmin(a, b), fmin(fmax(a, b), c));
}

// heat.face_central, face_quick, make_face_quick_limited(beta), face_upwind1
__device__ __forceinline__ double face_of(const Adv& a, double up, double c, double dn) {
  if (a.scheme == 0) return 0.5 * (c + dn);
  const double q = 0.125 * ((6.0 * c + 3.0 * dn) - up);
  if (a.scheme == 1) return q;
  if (a.scheme == 3) return c;
  return median3(q, c, median3(a.lo * c - a.hi * up, c, dn));
}

// the convective flux (c_f u_d) T^ through the lower d-face of cell i; tm2, tm1, tc, tp1: T at i - 2e, i - e, i, i + e
__device__ __forceinline__ double conv_flux(const Adv& a, double ud, double tm2, double tm1, double tc, double tp1,
                                            bool edge) {
  double hat;
  if (edge) hat = 0.5 * (tm1 + tc);
  else hat = ud >= 0.0 ? face_of(a, tm2, tm1, tc) : face_of(a, tp1, tc, tm1);
  return (a.cf * ud) * hat;
}

// -D(c_f u T^)[i] (zero source; the caller adds S and applies the free mask)
__device__ __forceinline__ double convect_at(const Grid& g, const Adv& a, const double* __restrict__ t, int64_t i,
                                             int z, int y, int x) {
  const int64_t n12 = static_cast<int64_t>(g.n1) * g.n2;
  const int64_t row = static_cast<int64_t>(z) * n12 + static_cast<int64_t>(y) * g.n2;
  const int64_t zb = static_cast<int64_t>(y) * g.n2 + x, yb = static_cast<int64_t>(z) * n12 + x;
  auto at0 = [&](int k) { return t[static_cast<int64_t>(wrap(k, g.n0)) * n12 + zb]; };
  auto at1 = [&](int k) { return t[yb + static_cast<int64_t>(wrap(k, g.n1)) * g.n2]; };
  auto at2 = [&](int k) { return t[row + wrap(k, g.n2)]; };
  const int64_t izp = static_cast<int64_t>(wrap(z + 1, g.n0)) * n12 + zb;
  const int64_t iyp = yb + static_cast<int64_t>(wrap(y + 1, g.n1)) * g.n2;
  const int64_t ixp = row + wrap(x + 1, g.n2);
  // lower and upper face of each direction
  const double f0 = conv_flux(a, a.u0[i], at0(z - 2), at0(z - 1), at0(z), at0(z + 1), z == a.edge_a[0] || z == a.edge_b[0]);
  const double f0p = conv_flux(a, a.u0[izp], at0(z - 1), at0(z), at0(z + 1), at0(z + 2),
                               z + 1 == a.edge_a[0] || z + 1 == a.edge_b[0]);
  const double f1 = conv_flux(a, a.u1[i], at1(y - 2), at1(y - 1), at1(y), at1(y + 1), y == a.edge_a[1] || y == a.edge_b[1]);
  const double f1p = conv_flux(a, a.u1[iyp], at1(y - 1), at1(y), at1(y + 1), at1(y + 2),
                               y + 1 == a.edge_a[1] || y + 1 == a.edge_b[1]);
  const double f2 = conv_flux(a, a.u2[i], at2(x - 2), at2(x - 1), at2(x), at2(x + 1), x == a.edge_a[2] || x == a.edge_b[2]);
  const double f2p = conv_flux(a, a.u2[ixp], at2(x - 1), at2(x), at2(x + 1), at2(x + 2),
                               x + 1 == a.edge_a[2] || x + 1 == a.edge_b[2]);
  const double div = ((f0p - f0) + (f1p - f1)) + (f2p - f2);
  return -(div / g.h);
}

// e = (free ? -D(c_f u T^) : 0) + S
__device__ __forceinline__ double explicit_at(const Grid& g, const Coef& c, const Adv& a, const double* __restrict__ t,
                                              int64_t i, int z, int y, int x) {
  const double cv = c.free[i] ? convect_at(g, a, t, i, z, y, x) : 0.0;
  return cv + src_at(c, i);
}

// Implicit first stage with convection: e0 = E(T, u^n) (stored for stage 2), i0 = conduct(T),
// rhs1 = (C T + dt e0 + (1 - gamma) dt i0) / (gamma dt) + b0; Y = T.
__global__ void __launch_bounds__(256) stage1c(Grid g, Coef c, Adv a, double dt, double c1, double gdt,
                                               const double* __restrict__ t, double* __restrict__ i0,
                                               double* __restrict__ e0s, double* __restrict__ rhs,
                                               double* __restrict__ y) {
  const int64_t cells = static_cast<int64_t>(g.own0) * g.n1 * g.n2;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < cells;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int z, yy, x;
    coords(g, i, z, yy, x);
    const double tc = t[i];
    const double cd = c.free[i] ? conduct_at(g, t, c.k0, c.k1, c.k2, i, z, yy, x) : 0.0;
    const double e0 = explicit_at(g, c, a, t, i, z, yy, x);
    i0[i] = cd;
    e0s[i] = e0;
    rhs[i] = (c.cap[i] * tc + dt * e0 + c1 * cd) / gdt + b0_at(c, i);
    y[i] = tc;
  }
}

// Implicit second stage with convection: e1 = E(Y, u1), i1 = conduct(Y),
// rhs2 = (C T + 0.5 dt (e0 + e1) + dt (0.5 i0 + (0.5 - gamma) i1)) / (gamma dt) + b0; T = Y.
__global__ void __launch_bounds__(256) stage2c(Grid g, Coef c, Adv a, double dt, double hdt, double gdt, double chalf,
                                               const double* __restrict__ i0, const double* __restrict__ e0s,
                                               const double* __restrict__ y, double* __restrict__ rhs, double* t) {
  const int64_t cells = static_cast<int64_t>(g.own0) * g.n1 * g.n2;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < cells;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int z, yy, x;
    coords(g, i, z, yy, x);
    const double tc = t[i];
    const double yc = y[i];
    const double cd = c.free[i] ? conduct_at(g, y, c.k0, c.k1, c.k2, i, z, yy, x) : 0.0;
    const double e1 = explicit_at(g, c, a, y, i, z, yy, x);
    rhs[i] = (c.cap[i] * tc + hdt * (e0s[i] + e1) + dt * (0.5 * i0[i] + chalf * cd)) / gdt + b0_at(c, i);
    t[i] = yc;
  }
}

// The explicit part on its own (single-operator check): out = E(T, u) as heat.make_operators' explicit.
__global__ void __launch_bounds__(256) op_explicit(Grid g, Coef c, Adv a, const double* __restrict__ t,
                                                   double* __restrict__ out) {
  const int64_t cells = static_cast<int64_t>(g.n0) * g.n1 * g.n2;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < cells;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int z, yy, x;
    coords(g, i, z, yy, x);
    out[i] = explicit_at(g, c, a, t, i, z, yy, x);
  }
}

// ---------------------------------------------------------------- Boussinesq force (fluidcraft.ref.buoyancy.face_force)
//
// a_d = (-beta g_d) (0.5 (T[i - e_d] + T[i]) - t_ref) on the lower d-faces, for the directions with g_d != 0 (the
// others stay zero); written into the flow's force fields of a stage (FlowConfig::force = 2), which the momentum
// adds on the advanced faces only.
struct Buoy {
  double bg[3];   // -beta g_d, as the reference's Python product
  double t_ref;
  double* a[3];   // null: g_d = 0
};

__global__ void __launch_bounds__(256) buoyancy(Grid g, Buoy b, const double* __restrict__ t) {
  const int64_t cells = static_cast<int64_t>(g.n0) * g.n1 * g.n2;
  const int64_t n12 = static_cast<int64_t>(g.n1) * g.n2;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < cells;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int z, yy, x;
    coords(g, i, z, yy, x);
    const double tc = t[i];
    if (b.a[0]) {
      const double tm = t[static_cast<int64_t>(wrap(z - 1, g.n0)) * n12 + static_cast<int64_t>(yy) * g.n2 + x];
      b.a[0][i] = b.bg[0] * (0.5 * (tm + tc) - b.t_ref);
    }
    if (b.a[1]) {
      const double tm = t[static_cast<int64_t>(z) * n12 + static_cast<int64_t>(wrap(yy - 1, g.n1)) * g.n2 + x];
      b.a[1][i] = b.bg[1] * (0.5 * (tm + tc) - b.t_ref);
    }
    if (b.a[2]) {
      const double tm = t[static_cast<int64_t>(z) * n12 + static_cast<int64_t>(yy) * g.n2 + wrap(x - 1, g.n2)];
      b.a[2][i] = b.bg[2] * (0.5 * (tm + tc) - b.t_ref);
    }
  }
}

// conduct on the free cells, zero elsewhere (heat.make_operators, conduct) and the residual
// D(kappa G T) + S on every cell (residual with u = None).
__global__ void __launch_bounds__(256) op_conduct(Grid g, Coef c, const double* __restrict__ t,
                                                  double* __restrict__ out, int residual) {
  const int64_t cells = static_cast<int64_t>(g.n0) * g.n1 * g.n2;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < cells;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int z, yy, x;
    coords(g, i, z, yy, x);
    if (residual) out[i] = conduct_at(g, t, c.k0, c.k1, c.k2, i, z, yy, x) + src_at(c, i);
    else out[i] = c.free[i] ? conduct_at(g, t, c.k0, c.k1, c.k2, i, z, yy, x) : 0.0;
  }
}

// The ghost layers of one bounded direction d (heat.make_fill): every cell of the planes of layers 1, 2
// of side 0, then side 1, is add + sign * (its mirror), the mirror `shift` cells inside.
struct Fill {
  int d;          // direction
  int g, n;       // ghost layers and interior cells along d
  int layers;     // layers filled (1 or 2)
  int shift[2][2];
  int64_t plane;  // cells of a plane
  const double* add;   // [side][layer][plane]
  const double* sign;
  int lo, hi;     // the layers filled are those in [lo, hi) (all of them; HeatConfig::part, d = 0: the own planes)
};

__global__ void __launch_bounds__(256) fill(Grid g, Fill f, double* t) {
  const int na = f.d == 0 ? g.n1 : g.n0;
  const int nb = f.d == 2 ? g.n1 : g.n2;
  const int64_t n12 = static_cast<int64_t>(g.n1) * g.n2;
  for (int64_t p = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; p < f.plane;
       p += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int pa = static_cast<int>(p / nb), pb = static_cast<int>(p % nb);
    (void)na;
    for (int s = 0; s < 2; ++s)
      for (int j = 1; j <= f.layers; ++j) {
        const int layer = s == 0 ? f.g - j : f.g + f.n - 1 + j;
        if (layer < f.lo || layer >= f.hi) continue;
        const int mirror = s == 0 ? layer + f.shift[s][j - 1] : layer - f.shift[s][j - 1];
        int64_t ig, im;
        if (f.d == 0) {
          ig = layer * n12 + static_cast<int64_t>(pa) * g.n2 + pb;
          im = mirror * n12 + static_cast<int64_t>(pa) * g.n2 + pb;
        } else if (f.d == 1) {
          ig = pa * n12 + static_cast<int64_t>(layer) * g.n2 + pb;
          im = pa * n12 + static_cast<int64_t>(mirror) * g.n2 + pb;
        } else {
          ig = pa * n12 + static_cast<int64_t>(pb) * g.n2 + layer;
          im = pa * n12 + static_cast<int64_t>(pb) * g.n2 + mirror;
        }
        const int64_t q = (static_cast<int64_t>(s) * 2 + (j - 1)) * f.plane + p;
        t[ig] = f.add[q] + f.sign[q] * t[im];
      }
  }
}

// Fixed-order block reduction (warp shuffle tree, then the warps in order).
__device__ __forceinline__ double block_sum(double v, double* sh) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) sh[w] = v;
  __syncthreads();
  double s = 0.0;
  if (threadIdx.x == 0)
    for (int k = 0; k < static_cast<int>(blockDim.x >> 5); ++k) s += sh[k];
  return s;
}
__device__ __forceinline__ double block_min(double v, double* sh) {
  for (int o = 16; o > 0; o >>= 1) v = fmin(v, __shfl_down_sync(0xffffffffu, v, o));
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) sh[w] = v;
  __syncthreads();
  double s = v;
  if (threadIdx.x == 0)
    for (int k = 0; k < static_cast<int>(blockDim.x >> 5); ++k) s = fmin(s, sh[k]);
  return s;
}

constexpr int kDiagCells = 4096;  // cells per block of the diagnostics

// Per block: [sum over held & dmask of r, sum over held & !dmask of r, min T, -max T, sum cap T] (free cells).
__global__ void __launch_bounds__(256) diag_parts(Grid g, Coef c, const unsigned char* __restrict__ held,
                                                  const unsigned char* __restrict__ dmask,
                                                  const double* __restrict__ t, double* parts) {
  __shared__ double sh[32];
  const int64_t cells = static_cast<int64_t>(g.n0) * g.n1 * g.n2;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kDiagCells;
  double qa = 0.0, qb = 0.0, lo = 1e308, nhi = 1e308, e = 0.0;
  for (int k = threadIdx.x; k < kDiagCells; k += blockDim.x) {
    const int64_t i = base + k;
    if (i >= cells) break;
    int z, yy, x;
    coords(g, i, z, yy, x);
    if (held[i]) {
      const double r = conduct_at(g, t, c.k0, c.k1, c.k2, i, z, yy, x) + src_at(c, i);
      if (dmask[i]) qa += r;
      else qb += r;
    }
    if (c.free[i]) {
      const double v = t[i];
      lo = fmin(lo, v);
      nhi = fmin(nhi, -v);
      e += c.cap[i] * v;
    }
  }
  const double sa = block_sum(qa, sh);
  const double sb = block_sum(qb, sh);
  const double sl = block_min(lo, sh);
  const double sn = block_min(nhi, sh);
  const double se = block_sum(e, sh);
  if (threadIdx.x == 0) {
    double* o = parts + 5 * static_cast<int64_t>(blockIdx.x);
    o[0] = sa;
    o[1] = sb;
    o[2] = sl;
    o[3] = sn;
    o[4] = se;
  }
}

// History of a step: res = (k1, rr1, bb1, k2, rr2, bb2) copied to hist[counter], counter + 1.
__global__ void step_end(const double* __restrict__ res, double* hist, int cap, int* counter) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const int k = *counter;
    if (k < cap)
      for (int q = 0; q < 6; ++q) hist[6 * static_cast<int64_t>(k) + q] = res[q];
    *counter = k + 1;
  }
}

}  // namespace fluidcraft::step3d::heat
