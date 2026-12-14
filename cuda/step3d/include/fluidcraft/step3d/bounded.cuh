// Kernels of the bounded flow of the 3D core: the
// predictor on a grid with bounded directions, the velocity fill of the ghost layers, and the outflow
// correction. The arithmetic follows fluidcraft.ref.boundary (make_fill, make_outflow, edge_convection,
// _momentum_parts); fields are stored as fluidcraft.ref.grid.Grid stores them (ghost layers included, the
// stencils of flow.cuh read them through the periodic wrap, which on a bounded direction only
// reaches the ghost layers).
//
// Included by cuda/step3d/src/flow.cu only; the periodic kernels of flow.cuh are not changed.

#pragma once

#include "flow.cuh"

namespace fluidcraft::step3d {

constexpr int kWall = 0, kSlip = 1, kInflow = 2, kOutflow = 3;
constexpr int kEdgeCells = 3;  // fluidcraft.ref.boundary.EDGE_CELLS

// The bounded directions of the grid (device constant). A periodic direction has b = 0, g = 0.
struct Bounds {
  int b[3];          // 1: bounded direction
  int g[3], m[3];    // ghost layers and interior cells per direction
  int out[3][2];     // 1: the side is an outflow
  double speed[3][2];
  // FlowConfig::part (MG3c): the partition's axis 0. Local planes 0 .. own - 1 are the global planes start .., then
  // `halo` planes above and `halo` below (modulo n0g); g[0], m[0] are global. pz_on = 0: local = global.
  int pz_on, pz_start, pz_own, pz_halo, pz_n0;
};

// The global axis-0 plane of local plane z (FlowConfig::part), z itself without partitions.
__device__ __forceinline__ int glob0(const Bounds& B, int z) {
  if (!B.pz_on) return z;
  int gz = z < B.pz_own + B.pz_halo ? B.pz_start + z : B.pz_start + z - (B.pz_own + 2 * B.pz_halo);
  gz %= B.pz_n0;
  return gz < 0 ? gz + B.pz_n0 : gz;
}
// The local plane that stores global axis-0 plane gz, or -1 (FlowConfig::part); gz itself without partitions.
__device__ __forceinline__ int loc0(const Bounds& B, int gz) {
  if (!B.pz_on) return gz;
  int d = (gz - B.pz_start) % B.pz_n0;
  if (d < 0) d += B.pz_n0;
  if (d < B.pz_own + B.pz_halo) return d;
  if (d >= B.pz_n0 - B.pz_halo) return d - B.pz_n0 + B.pz_own + 2 * B.pz_halo;
  return -1;
}

// fluidcraft.ref.grid.Grid.face_mask(c): the c-faces the momentum equation advances.
__device__ __forceinline__ bool unknown_face(const Bounds& B, int c, const int i[3]) {
#pragma unroll
  for (int e = 0; e < 3; ++e) {
    if (!B.b[e]) continue;
    const int lo = B.g[e], hi = B.g[e] + B.m[e];
    if (e == c ? !(i[e] > lo && i[e] < hi) : !(i[e] >= lo && i[e] < hi)) return false;
  }
  return true;
}

// fluidcraft.ref.boundary.edge_convection: component c keeps the central scheme within EDGE_CELLS of a bounded side.
__device__ __forceinline__ bool edge_face(const Bounds& B, int c, const int i[3]) {
#pragma unroll
  for (int d = 0; d < 3; ++d) {
    if (!B.b[d]) continue;
    const int g = B.g[d], m = B.m[d];
    const bool high = c == d ? i[d] > g + m - kEdgeCells : i[d] >= g + m - kEdgeCells;
    if (i[d] < g + kEdgeCells || high) return true;
  }
  return false;
}

// Side s of direction c when the c-face at i is a face of an outflow side (fluidcraft.ref.boundary.outflow_faces),
// else -1.
__device__ __forceinline__ int outflow_side(const Bounds& B, int c, const int i[3]) {
  if (!B.b[c]) return -1;
  int s = -1;
  if (B.out[c][0] && i[c] == B.g[c]) s = 0;
  if (B.out[c][1] && i[c] == B.g[c] + B.m[c]) s = 1;
  if (s < 0) return -1;
#pragma unroll
  for (int e = 0; e < 3; ++e)
    if (e != c && B.b[e] && !(i[e] >= B.g[e] && i[e] < B.g[e] + B.m[e])) return -1;
  return s;
}

// ---------------------------------------------------------------- predictor

// The candidate on a bounded grid (fluidcraft.ref.boundary._momentum_parts' rhs, the step's f1 and the corrector):
// r = R(adv) on the advanced faces (central within the edge band, the grid's scheme elsewhere), 0 elsewhere,
// plus the convective rate -U_c (u_b - u_inner) / h on the outflow faces; stage 1 writes base + dt r, stage 2
// (adv + base + dt r) / 2. adv must hold its filled ghost layers. RhsOnly: writes r itself (component checks).
template <int Stage, bool RhsOnly = false, bool Average = true, bool Force = false>
__global__ void __launch_bounds__(BT) predict_b(const Geo g, const Bounds B, const In3 adv, const In3 base,
                                                const Out3 out, const TimeState* __restrict__ ts,
                                                const Accel A = Accel{}) {
  const int x = blockIdx.x * BX + threadIdx.x, y = blockIdx.y * BY + threadIdx.y;
  const int z0 = blockIdx.z * g.lz;
  const double dt = RhsOnly ? 1.0 : ts->dt;
  Geo gc = g;
  gc.scheme = kCentral;
  for (int z = z0; z < z0 + g.lz; ++z) {
    const Nb o = neighbours(g, z, y, x);
    const int i[3] = {glob0(B, z), y, x};  // the predicates read global indices (MG3c); addresses stay local
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      double r = 0.0;
      if (unknown_face(B, c, i)) {
        r = rhs_any(c, edge_face(B, c, i) ? gc : g, adv, o);
        if (Force) r = r + accel_at(A, c, o.c);  // boundary.forced: on the advanced faces only
      }
      const int s = outflow_side(B, c, i);
      if (s >= 0) {
        const double* a = comp_of(adv, c);
        const int n[3] = {g.n0, g.n1, g.n2};
        int j[3] = {z, y, x};  // local addresses
        j[c] = s ? j[c] - 1 : j[c] + 1;
        if (j[c] < 0) j[c] += n[c];
        if (j[c] >= n[c]) j[c] -= n[c];
        const double inner = __ldg(a + ((j[0] * g.n1 + j[1]) * g.n2 + j[2]));
        r = r + (-B.speed[c][s] * (__ldg(a + o.c) - inner)) / g.h;
      }
      double v;
      if (RhsOnly) {
        v = r;
      } else {
        v = fma(dt, r, __ldg(comp_of(base, c) + o.c));
        if (Stage == 2 && Average) v = 0.5 * (__ldg(comp_of(adv, c) + o.c) + v);
      }
      comp_of(out, c)[o.c] = v;
    }
  }
}

// ---------------------------------------------------------------- BDIM mixing on a bounded grid (C3)

// bdim.mix on the band faces of the filled candidate f (fluidcraft.ref.boundary's `immersed`: mix(fill(f))): the
// centre and the neighbours are read from f itself, the result goes to band_out[k] (a copy kernel writes it
// back), so the faces of the band do not depend on each other's results. The arithmetic is band_mix's.
__global__ void __launch_bounds__(256) band_mix_b(const Geo g, const Band bd, const In3 f,
                                                  double* __restrict__ band_out) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= bd.count) return;
  const int i = bd.idx[k];
  const int m = bd.comp[k];
  const double mu0 = bd.mu0[k];
  const double m1[3] = {bd.mu1n[3 * k], bd.mu1n[3 * k + 1], bd.mu1n[3 * k + 2]};
  const int n12 = g.n1 * g.n2;
  const int z = i / n12, y = (i - z * n12) / g.n2, x = i - z * n12 - y * g.n2;
  const double* fc = comp_of(f, m);
  const double* bfield = comp_of(bd.body, m);
  auto fval = [&](int zz, int yy, int xx) { return __ldg(fc + (zz * g.n1 + yy) * g.n2 + xx); };
  auto bval = [&](int zz, int yy, int xx) {
    return bfield ? __ldg(bfield + (zz * g.n1 + yy) * g.n2 + xx) : 0.0;
  };
  const bool any1 = m1[0] != 0.0 || m1[1] != 0.0 || m1[2] != 0.0;
  double fv = 0.0, ddn = 0.0;
  if (mu0 != 0.0 || any1) {
    fv = fval(z, y, x);
    if (any1) {
      double t[3];
#pragma unroll
      for (int e = 0; e < 3; ++e) {
        t[e] = 0.0;
        if (m1[e] != 0.0) {
          const int zp = e == 0 ? wrapi(z + 1, g.n0) : z, zm = e == 0 ? wrapi(z - 1, g.n0) : z;
          const int yp = e == 1 ? wrapi(y + 1, g.n1) : y, ym = e == 1 ? wrapi(y - 1, g.n1) : y;
          const int xp = e == 2 ? wrapi(x + 1, g.n2) : x, xm = e == 2 ? wrapi(x - 1, g.n2) : x;
          const double gp = fval(zp, yp, xp) - bval(zp, yp, xp);
          const double gm = fval(zm, ym, xm) - bval(zm, ym, xm);
          t[e] = m1[e] * (gp - gm);
        }
      }
      ddn = ((t[0] + t[1]) + t[2]) / g.two_h;
    }
  }
  const double bi = bd.b ? bd.b[k] : 0.0;
  band_out[k] = (mu0 * fv + (1.0 - mu0) * bi) + ddn;
}

// ---------------------------------------------------------------- force sums (C3b)

// The momentum exchange of a fixed body by stages (fluidcraft.bench.xc.make_force / b22.make_force): per stage
// I_j = vol sum over the body's own faces of (mixed_j - f_j) + sum over a box of cells of w_j phi, with
// w_j = vol own_cell dmu_j the caller's weights. The first sum is over the band (mixed = f elsewhere on the
// interior faces), from the filled candidate f and band_out before the copy; the second over the box. Partial
// sums per block in a fixed order, folded by one block into the history row of the step.
struct ForceSums {
  const unsigned char* own;  // [band count]: 1 on the body's own faces
  int nb_band, nb_box;
  int box_lo[3], box_n[3];
  const double* w[3];        // box-shaped weights
  double* part;              // [2 stages][2 kinds][3][max(nb_band, nb_box)]
  double* hist;              // [cap][2 stages][6]: mix sums 0..2, pressure sums 3..5
  int cap, stride;           // stride = max(nb_band, nb_box)
};

// Stage 1: mixed - f; stage 2: (u1 + mixed) / 2 - (u1 + f) / 2 (the reference's mixed2 - w on the faces).
template <int Stage>
__global__ void __launch_bounds__(256) force_band(const Band bd, const double* __restrict__ band_out, const In3 f,
                                                  const In3 u1, const ForceSums S) {
  __shared__ double sh[32];
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  double v[3] = {0.0, 0.0, 0.0};
  if (k < bd.count && S.own[k]) {
    const int i = bd.idx[k], m = bd.comp[k];
    const double fk = __ldg(comp_of(f, m) + i), mk = band_out[k];
    if (Stage == 1) {
      v[m] = mk - fk;
    } else {
      const double a = __ldg(comp_of(u1, m) + i);
      v[m] = 0.5 * (a + mk) - 0.5 * (a + fk);
    }
  }
  double* part = S.part + (Stage - 1) * 6 * S.stride;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const double t = block_sum(v[j], sh);
    if (threadIdx.x == 0) part[j * S.stride + blockIdx.x] = t;
  }
}

template <int Stage>
__global__ void __launch_bounds__(256) force_pressure(const Geo g, const double* __restrict__ phi, const ForceSums S) {
  __shared__ double sh[32];
  const int64_t total = static_cast<int64_t>(S.box_n[0]) * S.box_n[1] * S.box_n[2];
  const int64_t c = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  double v[3] = {0.0, 0.0, 0.0};
  if (c < total) {
    const int bz = static_cast<int>(c / (static_cast<int64_t>(S.box_n[1]) * S.box_n[2]));
    const int64_t r = c - static_cast<int64_t>(bz) * S.box_n[1] * S.box_n[2];
    const int by = static_cast<int>(r / S.box_n[2]), bx = static_cast<int>(r - static_cast<int64_t>(by) * S.box_n[2]);
    const int64_t at = (static_cast<int64_t>(S.box_lo[0] + bz) * g.n1 + (S.box_lo[1] + by)) * g.n2 + (S.box_lo[2] + bx);
    const double p = __ldg(phi + at);
#pragma unroll
    for (int j = 0; j < 3; ++j) v[j] = __ldg(S.w[j] + c) * p;
  }
  double* part = S.part + (Stage - 1) * 6 * S.stride + 3 * S.stride;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const double t = block_sum(v[j], sh);
    if (threadIdx.x == 0) part[j * S.stride + blockIdx.x] = t;
  }
}

// FlowConfig::force_slab (MG3d2): the same sums by axis-0 chunks of lz planes, so that they do not depend on a cut
// along axis 0. Band: the band ordered by chunk, chunk_off[j] .. chunk_off[j + 1] the faces of local own chunk j; one
// block per chunk, its faces thread-strided in order. part[q * stride + chunk0 + j]; stride = the global chunks.
template <int Stage>
__global__ void __launch_bounds__(256) force_band_slab(const Band bd, const double* __restrict__ band_out, const In3 f,
                                                       const In3 u1, const ForceSums S, const int* __restrict__ chunk_off,
                                                       int chunk0) {
  __shared__ double sh[32];
  const int j = blockIdx.x;
  double v[3] = {0.0, 0.0, 0.0};
  for (int k = chunk_off[j] + threadIdx.x; k < chunk_off[j + 1]; k += blockDim.x) {
    if (!S.own[k]) continue;
    const int i = bd.idx[k], m = bd.comp[k];
    const double fk = __ldg(comp_of(f, m) + i), mk = band_out[k];
    double t;
    if (Stage == 1) {
      t = mk - fk;
    } else {
      const double a = __ldg(comp_of(u1, m) + i);
      t = 0.5 * (a + mk) - 0.5 * (a + fk);
    }
    v[m] = v[m] + t;
  }
  double* part = S.part + (Stage - 1) * 6 * S.stride;
#pragma unroll
  for (int q = 0; q < 3; ++q) {
    const double t = block_sum(v[q], sh);
    if (threadIdx.x == 0) part[q * S.stride + chunk0 + j] = t;
  }
}

// Box: block j takes the box cells whose global axis-0 plane lies in global chunk chunk0 + j (the box and its weights
// in global coordinates; the potential read at the local plane).
template <int Stage>
__global__ void __launch_bounds__(256) force_pressure_slab(const Geo g, const Bounds B, const double* __restrict__ phi,
                                                           const ForceSums S, int chunk0) {
  __shared__ double sh[32];
  const int j = blockIdx.x;
  const int glo = (chunk0 + j) * g.lz, ghi = glo + g.lz;
  const int zlo = max(glo, S.box_lo[0]), zhi = min(ghi, S.box_lo[0] + S.box_n[0]);
  double v[3] = {0.0, 0.0, 0.0};
  if (zhi > zlo) {
    const int64_t pl = static_cast<int64_t>(S.box_n[1]) * S.box_n[2];
    const int64_t total = static_cast<int64_t>(zhi - zlo) * pl;
    for (int64_t t = threadIdx.x; t < total; t += blockDim.x) {
      const int gz = zlo + static_cast<int>(t / pl);
      const int64_t r = t - static_cast<int64_t>(gz - zlo) * pl;
      const int by = static_cast<int>(r / S.box_n[2]), bx = static_cast<int>(r - static_cast<int64_t>(by) * S.box_n[2]);
      const int64_t c = static_cast<int64_t>(gz - S.box_lo[0]) * pl + r;
      const int zl = loc0(B, gz);
      const int64_t at = (static_cast<int64_t>(zl) * g.n1 + (S.box_lo[1] + by)) * g.n2 + (S.box_lo[2] + bx);
      const double p = __ldg(phi + at);
#pragma unroll
      for (int q = 0; q < 3; ++q) v[q] = v[q] + __ldg(S.w[q] + c) * p;
    }
  }
  double* part = S.part + (Stage - 1) * 6 * S.stride + 3 * S.stride;
#pragma unroll
  for (int q = 0; q < 3; ++q) {
    const double t = block_sum(v[q], sh);
    if (threadIdx.x == 0) part[q * S.stride + chunk0 + j] = t;
  }
}

// One block: the partial sums of the stage folded in index order into the history row of this step.
template <int Stage>
__global__ void force_fold(const ForceSums S, const TimeState* __restrict__ ts) {
  __shared__ double sh[32];
  const double* part = S.part + (Stage - 1) * 6 * S.stride;
  double* row = S.hist + (static_cast<int64_t>(ts->step % S.cap) * 2 + (Stage - 1)) * 6;
  for (int q = 0; q < 6; ++q) {
    const int nb = q < 3 ? S.nb_band : S.nb_box;
    double a = 0.0;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) a += part[q * S.stride + b];
    const double t = block_sum(a, sh);
    if (threadIdx.x == 0) row[q] = t;
  }
}

// The band faces back into the field: stage 1 the mixed value, stage 2 its average with u1 (corrector "once").
template <int Stage>
__global__ void __launch_bounds__(256) band_copy(const Band bd, const double* __restrict__ band_out, const In3 u1,
                                                 const Out3 f) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= bd.count) return;
  const int i = bd.idx[k], m = bd.comp[k];
  double v = band_out[k];
  if (Stage == 2) v = 0.5 * (__ldg(comp_of(u1, m) + i) + v);
  comp_of(f, m)[i] = v;
}

// f = (u1 + f) / 2 on every face (the second stage's average of the filled, mixed candidate; band faces are
// rewritten by band_copy<2> afterwards).
__global__ void __launch_bounds__(BT) average_u1(const Geo g, const In3 u1, const Out3 f) {
  const int x = blockIdx.x * BX + threadIdx.x, y = blockIdx.y * BY + threadIdx.y;
  const int z0 = blockIdx.z * g.lz;
  for (int z = z0; z < z0 + g.lz; ++z) {
    const int c = (z * g.n1 + y) * g.n2 + x;
    f.c0[c] = 0.5 * (__ldg(u1.c0 + c) + f.c0[c]);
    f.c1[c] = 0.5 * (__ldg(u1.c1 + c) + f.c1[c]);
    f.c2[c] = 0.5 * (__ldg(u1.c2 + c) + f.c2[c]);
  }
}

// ---------------------------------------------------------------- adaptive step and inflow factor (C4)

// The outflow maximum of the state on a bounded grid: WaterLily's flux_out over the interior cells only
// (sum_d max(u_d[i + e_d], 0) - min(u_d[i], 0), the arithmetic of `outflow`), per block in part_max, for
// dt_adaptive at the next step's start.
__global__ void __launch_bounds__(BT) outflow_b(const Geo g, const Bounds B, const In3 u, double* __restrict__ part_max) {
  __shared__ double sh[32];
  const int x = blockIdx.x * BX + threadIdx.x, y = blockIdx.y * BY + threadIdx.y;
  const int z0 = blockIdx.z * g.lz;
  double fm = 0.0;
  for (int z = z0; z < z0 + g.lz; ++z) {
    const int i[3] = {glob0(B, z), y, x};
    bool inside = true;
#pragma unroll
    for (int e = 0; e < 3; ++e)
      if (B.b[e] && !(i[e] >= B.g[e] && i[e] < B.g[e] + B.m[e])) inside = false;
    if (!inside) continue;
    const Nb o = neighbours(g, z, y, x);
    const double t0 = fmax(__ldg(u.c0 + o.zp), 0.0) - fmin(__ldg(u.c0 + o.c), 0.0);
    const double t1 = fmax(__ldg(u.c1 + o.yp), 0.0) - fmin(__ldg(u.c1 + o.c), 0.0);
    const double t2 = fmax(__ldg(u.c2 + o.xp), 0.0) - fmin(__ldg(u.c2 + o.c), 0.0);
    fm = maxnan(fm, (t0 + t1) + t2);
  }
  const double t = block_max(fm, sh);
  if (threadIdx.x == 0 && threadIdx.y == 0) part_max[(blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x] = t;
}

// numpy.interp(x, xp, fp) for one column of fp (stride K): fp[0] left of the knots, fp[n - 1] right of them and at
// the last knot, slope (x - xp[j]) + fp[j] with slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]) between.
__device__ __forceinline__ double interp1(double x, const double* xp, const double* fp, int n, int K) {
  if (!(x >= xp[0])) return fp[0];
  if (x >= xp[n - 1]) return fp[(n - 1) * K];
  int lo = 0, hi = n - 1;  // xp[lo] <= x < xp[hi]
  while (hi - lo > 1) {
    const int mid = (lo + hi) / 2;
    if (xp[mid] <= x) lo = mid;
    else hi = mid;
  }
  const double slope = (fp[hi * K] - fp[lo * K]) / (xp[hi] - xp[lo]);
  return slope * (x - xp[lo]) + fp[lo * K];
}

// The inflow factors of this step from a piecewise-linear table (FlowConfig::factor = 3): row 0 of `factors` gets
// g_k(t) and g_k(t + dt) (the fill reads row step % 1 = 0). One thread.
__global__ void factor_interp(const TimeState* __restrict__ ts, const double* __restrict__ knots,
                              const double* __restrict__ values, int n, int K, double* __restrict__ factors) {
  if (threadIdx.x != 0) return;
  const double t = ts->t, t1 = ts->t + ts->dt;
  for (int k = 0; k < K; ++k) {
    factors[k] = interp1(t, knots, values + k, n, K);
    factors[K + k] = interp1(t1, knots, values + k, n, K);
  }
}

// ---------------------------------------------------------------- velocity fill

// One bounded direction d of fluidcraft.ref.boundary.make_fill, both sides, every component. The launches go in
// the reference's order of directions (0, 1, 2), so the corner values are its. Plane values: per side s and
// component c, `val[s][c]` holds nprof planes (nprof = 1 when the side has no profiles) over the two other
// axes (ascending), or is null (zero).
struct FillDir {
  int d, g, m;                 // direction, ghost layers, interior cells
  int kind[2];                 // kWall, kSlip, kInflow, kOutflow per side
  int backflow[2];             // outflow sides: tangential ghosts mirrored to zero where the flow enters
  const double* val[2][3];
  int nprof[2];                // 0: a plain value; K > 0: K profiles summed with the factor vector
  int scaled;                  // 1: a scalar factor multiplies the plain inflow values
  int kf;                      // factor entries per row (max(K, 1)); factors[(step % cap) * 2 * kf + which * kf + k]
  const double* factors;
  int cap, which;              // which: 0 the factor at t (now), 1 at t + dt (new)
  Bounds pz;                   // FlowConfig::part (MG3c): only pz_* are read (direction 0's layers are global)
};

__device__ __forceinline__ double side_value(const FillDir& F, int s, int c, int64_t plane, int64_t pcells,
                                             const double* fac) {
  const double* v = F.val[s][c];
  if (!v) return 0.0;
  if (F.nprof[s] > 0) {
    double t = 0.0;
    for (int k = 0; k < F.nprof[s]; ++k) t = t + fac[k] * __ldg(v + k * pcells + plane);
    return t;
  }
  const double a = __ldg(v + plane);
  return (F.kind[s] == kInflow && F.scaled) ? fac[0] * a : a;
}

// Threads over (layer, p, q): the 2g + 1 layers along d that the fill touches (0..g at the low side, g + m ..
// g + m + g - 1 at the high side) times the plane.
__global__ void __launch_bounds__(256) fill_dir(const Geo g, const FillDir F, const Out3 u,
                                                const TimeState* __restrict__ ts) {
  const int n[3] = {g.n0, g.n1, g.n2};
  const int d = F.d, p = d == 0 ? 1 : 0, q = d == 2 ? 1 : 2;
  const int64_t pcells = static_cast<int64_t>(n[p]) * n[q];
  const int64_t t = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  const int layers = 2 * F.g + 1;
  if (t >= pcells * layers) return;
  const int L = static_cast<int>(t / pcells);
  const int64_t plane = t - L * pcells;
  const int ip = static_cast<int>(plane / n[q]), iq = static_cast<int>(plane - static_cast<int64_t>(ip) * n[q]);
  const int id = L <= F.g ? L : F.m + L - 1;  // low side 0..g, high side g + m .. 2g + m - 1
  // FlowConfig::part (MG3c): direction 0's layers are global planes; a partition writes the ones it stores
  const int idl = d == 0 ? loc0(F.pz, id) : id;
  if (idl < 0) return;
  int i[3];
  i[d] = idl;
  i[p] = ip;
  i[q] = iq;
  const int64_t stride = d == 0 ? static_cast<int64_t>(g.n1) * g.n2 : (d == 1 ? g.n2 : 1);
  const int64_t at = (static_cast<int64_t>(i[0]) * g.n1 + i[1]) * g.n2 + i[2];
  double fac[8] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  if (F.factors) {
    const int row = (ts->step % F.cap) * 2 * F.kf + F.which * F.kf;
    for (int k = 0; k < F.kf && k < 8; ++k) fac[k] = F.factors[row + k];
  }
  const int lo = F.g, hi = F.g + F.m;  // boundary face indices of the two sides
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    double* a = comp_of(u, c);
    if (c == d) {
      // normal component: exterior faces zero, the boundary face from the condition (an outflow keeps it)
      if (id < lo || id > hi) a[at] = 0.0;
      else if (id == lo && F.kind[0] != kOutflow) a[at] = side_value(F, 0, c, plane, pcells, fac);
      else if (id == hi && F.kind[1] != kOutflow) a[at] = side_value(F, 1, c, plane, pcells, fac);
    } else {
      // tangential components: the first ghost layer from the condition, the deeper layers zero
      const int s = id < lo ? 0 : (id >= hi ? 1 : -1);
      if (s < 0) continue;
      const int first = s == 0 ? lo - 1 : hi;
      if (id != first) {
        a[at] = 0.0;
        continue;
      }
      const double inner = a[s == 0 ? at + stride : at - stride];
      if (F.kind[s] == kWall || F.kind[s] == kInflow) {
        a[at] = 2.0 * side_value(F, s, c, plane, pcells, fac) - inner;
      } else if (F.kind[s] == kOutflow && F.backflow[s]) {
        // the normal velocity on the boundary face, averaged onto this tangential face (fluidcraft.ref.boundary
        // make_fill, "backflow"); the outflow's boundary faces are not written by the fill
        const double* un = comp_of(u, d);
        int j[3] = {i[0], i[1], i[2]};
        j[d] = d == 0 ? loc0(F.pz, s == 0 ? lo : hi) : (s == 0 ? lo : hi);
        const int64_t a0 = (static_cast<int64_t>(j[0]) * g.n1 + j[1]) * g.n2 + j[2];
        j[c] = j[c] - 1 < 0 ? j[c] - 1 + n[c] : j[c] - 1;
        const int64_t a1 = (static_cast<int64_t>(j[0]) * g.n1 + j[1]) * g.n2 + j[2];
        const double avg = 0.5 * (un[a0] + un[a1]);
        const bool inward = s == 0 ? avg > 0.0 : avg < 0.0;
        a[at] = inward ? -inner : inner;
      } else {
        a[at] = inner;
      }
    }
  }
}

// ---------------------------------------------------------------- outflow correction

// The flux sums over the boundary faces (fluidcraft.ref.boundary.net_outflux, live = null: every face over the
// interior; with `dead`: only faces next to a live cell). One block per bounded side in the reference's order
// (direction 0, 1, 2; low, high); each block sums its plane in a fixed order. part[k] = sum over side k of u_d.
struct SideList {
  int n;            // sides
  int d[6], s[6];
};

__global__ void __launch_bounds__(1024) side_sums(const Geo g, const Bounds B, const SideList S, const In3 u,
                                                  const unsigned char* __restrict__ dead, double* __restrict__ part) {
  __shared__ double sh[32];
  const int k = blockIdx.x;
  const int d = S.d[k], s = S.s[k];
  const int n[3] = {g.n0, g.n1, g.n2};
  const int p = d == 0 ? 1 : 0, q = d == 2 ? 1 : 2;
  const int bi = B.g[d] + (s ? B.m[d] : 0);
  const int plo = B.b[p] ? B.g[p] : 0, pn = B.b[p] ? B.m[p] : n[p];
  const int qlo = B.b[q] ? B.g[q] : 0, qn = B.b[q] ? B.m[q] : n[q];
  const double* a = comp_of(u, d);
  const int64_t stride = d == 0 ? static_cast<int64_t>(g.n1) * g.n2 : (d == 1 ? g.n2 : 1);
  double acc = 0.0;
  const int64_t total = static_cast<int64_t>(pn) * qn;
  for (int64_t t = threadIdx.x; t < total; t += blockDim.x) {
    int i[3];
    i[d] = bi;
    i[p] = plo + static_cast<int>(t / qn);
    i[q] = qlo + static_cast<int>(t % qn);
    const int64_t at = (static_cast<int64_t>(i[0]) * g.n1 + i[1]) * g.n2 + i[2];
    if (dead && dead[s ? at - stride : at]) continue;  // inner_live: the interior cell next to the face
    acc = acc + a[at];
  }
  const double tot = block_sum(acc, sh);
  if (threadIdx.x == 0) part[k] = tot;
}

// FlowConfig::side_slab (MG3c): the same sums by axis-0 chunks of lz planes, so that no partial sum depends on how
// the grid is cut along axis 0. Block (k, j): side k, local chunk j of the own planes (global chunk j + chunk0); the
// faces of the side with their axis-0 plane in the chunk, in a fixed order (the axis-0 plane outer). A side normal
// to axis 0 lies in one chunk; the other chunks write 0. part[k * nchunk + global chunk].
__global__ void __launch_bounds__(256) side_sums_slab(const Geo g, const Bounds B, const SideList S, const In3 u,
                                                      const unsigned char* __restrict__ dead, double* __restrict__ part,
                                                      int nchunk, int chunk0) {
  __shared__ double sh[32];
  const int k = blockIdx.x, j = blockIdx.y;
  const int d = S.d[k], s = S.s[k];
  const int n[3] = {g.n0, g.n1, g.n2};
  const int p = d == 0 ? 1 : 0, q = d == 2 ? 1 : 2;
  const double* a = comp_of(u, d);
  const int64_t stride = d == 0 ? static_cast<int64_t>(g.n1) * g.n2 : (d == 1 ? g.n2 : 1);
  const int z0 = j * g.lz, z1 = z0 + g.lz;  // local own planes of the chunk
  double acc = 0.0;
  if (d == 0) {
    const int bl = loc0(B, B.g[0] + (s ? B.m[0] : 0));
    if (bl >= z0 && bl < z1) {
      const int plo = B.b[1] ? B.g[1] : 0, pn = B.b[1] ? B.m[1] : n[1];
      const int qlo = B.b[2] ? B.g[2] : 0, qn = B.b[2] ? B.m[2] : n[2];
      const int64_t total = static_cast<int64_t>(pn) * qn;
      for (int64_t t = threadIdx.x; t < total; t += blockDim.x) {
        const int i1 = plo + static_cast<int>(t / qn), i2 = qlo + static_cast<int>(t % qn);
        const int64_t at = (static_cast<int64_t>(bl) * g.n1 + i1) * g.n2 + i2;
        if (dead && dead[s ? at - stride : at]) continue;
        acc = acc + a[at];
      }
    }
  } else {
    const int bi = B.g[d] + (s ? B.m[d] : 0);
    const int qlo = B.b[q] ? B.g[q] : 0, qn = B.b[q] ? B.m[q] : n[q];
    const int64_t total = static_cast<int64_t>(g.lz) * qn;
    for (int64_t t = threadIdx.x; t < total; t += blockDim.x) {
      const int z = z0 + static_cast<int>(t / qn);
      const int gz = glob0(B, z);
      if (B.b[0] && !(gz >= B.g[0] && gz < B.g[0] + B.m[0])) continue;
      int i[3];
      i[0] = z;
      i[d] = bi;
      i[q] = qlo + static_cast<int>(t % qn);
      const int64_t at = (static_cast<int64_t>(i[0]) * g.n1 + i[1]) * g.n2 + i[2];
      if (dead && dead[s ? at - stride : at]) continue;
      acc = acc + a[at];
    }
  }
  const double tot = block_sum(acc, sh);
  if (threadIdx.x == 0) part[static_cast<int64_t>(k) * nchunk + chunk0 + j] = tot;
}

// One block per side: out[k] = the fold of the side's chunk sums in chunk order (threads strided, then the tree).
__global__ void __launch_bounds__(256) side_fold(const double* __restrict__ part, int nchunk, double* __restrict__ out) {
  __shared__ double sh[32];
  const int k = blockIdx.x;
  double a = 0.0;
  for (int c = threadIdx.x; c < nchunk; c += blockDim.x) a += part[static_cast<int64_t>(k) * nchunk + c];
  const double t = block_sum(a, sh);
  if (threadIdx.x == 0) out[k] = t;
}

// The face weights of the "weighted" correction (fluidcraft.ref.boundary.make_outflow's correct(u, live, mu0)): per
// side of S, the BDIM mu0 of the side's boundary faces as a plane over the two other axes (null: unweighted).
struct OutWeights {
  const double* w[6];
};

// u_d -= sign excess / total_area on the outflow faces (with `dead`: next to live cells only), excess the net
// outflux sum over the sides of `part` (sign +1 at the high side, -1 at the low side) times the face area.
// With weights: u_d -= sign excess w / total (total = area times the sum of the weights of the chosen faces).
// Threads over the faces of the outflow sides, side by side (sides of S with out set).
__global__ void __launch_bounds__(256) correct_outflow(const Geo g, const Bounds B, const SideList S,
                                                       const double* __restrict__ part, double area,
                                                       double total_area, const unsigned char* __restrict__ dead,
                                                       const OutWeights W, const Out3 u) {
  double excess = 0.0;
  for (int k = 0; k < S.n; ++k) excess = excess + (S.s[k] ? 1.0 : -1.0) * area * part[k];
  const int n[3] = {g.n0, g.n1, g.n2};
  int64_t t = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  for (int k = 0; k < S.n; ++k) {
    const int d = S.d[k], s = S.s[k];
    if (!B.out[d][s]) continue;
    const int p = d == 0 ? 1 : 0, q = d == 2 ? 1 : 2;
    const int plo = B.b[p] ? B.g[p] : 0, pn = B.b[p] ? B.m[p] : n[p];
    const int qlo = B.b[q] ? B.g[q] : 0, qn = B.b[q] ? B.m[q] : n[q];
    const int64_t total = static_cast<int64_t>(pn) * qn;
    if (t >= total) {
      t -= total;
      continue;
    }
    int i[3];
    i[d] = B.g[d] + (s ? B.m[d] : 0);
    if (d == 0) {  // FlowConfig::part (MG3c): the local plane of the global boundary plane, if stored here
      i[0] = loc0(B, i[0]);
      if (i[0] < 0) return;
    }
    i[p] = plo + static_cast<int>(t / qn);
    i[q] = qlo + static_cast<int>(t % qn);
    const int64_t at = (static_cast<int64_t>(i[0]) * g.n1 + i[1]) * g.n2 + i[2];
    const int64_t stride = d == 0 ? static_cast<int64_t>(g.n1) * g.n2 : (d == 1 ? g.n2 : 1);
    if (dead && dead[s ? at - stride : at]) return;
    const double sign = s ? 1.0 : -1.0;
    double* a = comp_of(u, d);
    if (W.w[k]) a[at] = a[at] - sign * excess * __ldg(W.w[k] + static_cast<int64_t>(i[p]) * n[q] + i[q]) / total_area;
    else a[at] = a[at] - sign * excess / total_area;
    return;
  }
}

// ---------------------------------------------------------------- outflow correction, region by region
// FlowConfig::outflow_regions (fluidcraft.ref.boundary.make_outflow, correct with regions): the live cells form several
// regions that are not connected; the net flux of every region through the domain sides is removed over its own
// outflow faces. R.r[k]: per side of S, the plane of the regions (1 .. nreg, 0: none) of the interior cells next to
// the boundary faces of the side, over the two other axes (ascending), laid out as the planes of OutWeights.
struct RegionPlanes {
  const int* r[6];
};

// Block (k, j): the sum of u_d over the faces of side k whose region is j + 1, in the fixed order of side_sums.
// part[k * nreg + j].
__global__ void __launch_bounds__(1024) side_sums_regions(const Geo g, const Bounds B, const SideList S, const In3 u,
                                                          const RegionPlanes R, int nreg, double* __restrict__ part) {
  __shared__ double sh[32];
  const int k = blockIdx.x, want = static_cast<int>(blockIdx.y) + 1;
  const int d = S.d[k], s = S.s[k];
  const int n[3] = {g.n0, g.n1, g.n2};
  const int p = d == 0 ? 1 : 0, q = d == 2 ? 1 : 2;
  const int bi = B.g[d] + (s ? B.m[d] : 0);
  const int plo = B.b[p] ? B.g[p] : 0, pn = B.b[p] ? B.m[p] : n[p];
  const int qlo = B.b[q] ? B.g[q] : 0, qn = B.b[q] ? B.m[q] : n[q];
  const double* a = comp_of(u, d);
  const int* reg = R.r[k];
  double acc = 0.0;
  const int64_t total = static_cast<int64_t>(pn) * qn;
  for (int64_t t = threadIdx.x; t < total; t += blockDim.x) {
    int i[3];
    i[d] = bi;
    i[p] = plo + static_cast<int>(t / qn);
    i[q] = qlo + static_cast<int>(t % qn);
    if (__ldg(reg + static_cast<int64_t>(i[p]) * n[q] + i[q]) != want) continue;
    acc = acc + a[(static_cast<int64_t>(i[0]) * g.n1 + i[1]) * g.n2 + i[2]];
  }
  const double tot = block_sum(acc, sh);
  if (threadIdx.x == 0) part[static_cast<int64_t>(k) * nreg + (want - 1)] = tot;
}

// u_d -= sign excess_j w / total_j on the outflow faces of region j (w: the weight of the face, 1 without weights),
// excess_j the net outflux of region j: the sum over the sides of sign area part[k * nreg + j], in the order of the
// sides. Threads over the faces of the outflow sides, as correct_outflow.
__global__ void __launch_bounds__(256) correct_outflow_regions(const Geo g, const Bounds B, const SideList S,
                                                               const double* __restrict__ part, double area,
                                                               const double* __restrict__ total_area,
                                                               const RegionPlanes R, int nreg, const OutWeights W,
                                                               const Out3 u) {
  const int n[3] = {g.n0, g.n1, g.n2};
  int64_t t = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  for (int k = 0; k < S.n; ++k) {
    const int d = S.d[k], s = S.s[k];
    if (!B.out[d][s]) continue;
    const int p = d == 0 ? 1 : 0, q = d == 2 ? 1 : 2;
    const int plo = B.b[p] ? B.g[p] : 0, pn = B.b[p] ? B.m[p] : n[p];
    const int qlo = B.b[q] ? B.g[q] : 0, qn = B.b[q] ? B.m[q] : n[q];
    const int64_t total = static_cast<int64_t>(pn) * qn;
    if (t >= total) {
      t -= total;
      continue;
    }
    int i[3];
    i[d] = B.g[d] + (s ? B.m[d] : 0);
    i[p] = plo + static_cast<int>(t / qn);
    i[q] = qlo + static_cast<int>(t % qn);
    const int64_t plane = static_cast<int64_t>(i[p]) * n[q] + i[q];
    const int j = __ldg(R.r[k] + plane) - 1;
    if (j < 0) return;
    const double tot = total_area[j];
    if (!(tot > 0.0)) return;
    double excess = 0.0;
    for (int m = 0; m < S.n; ++m)
      excess = excess + (S.s[m] ? 1.0 : -1.0) * area * part[static_cast<int64_t>(m) * nreg + j];
    const int64_t at = (static_cast<int64_t>(i[0]) * g.n1 + i[1]) * g.n2 + i[2];
    const double sign = s ? 1.0 : -1.0;
    double* a = comp_of(u, d);
    if (W.w[k]) a[at] = a[at] - sign * excess * __ldg(W.w[k] + plane) / tot;
    else a[at] = a[at] - sign * excess / tot;
    return;
  }
}

}  // namespace fluidcraft::step3d
