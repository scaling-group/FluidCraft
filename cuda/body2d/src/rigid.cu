// Free rigid circle with fixed walls on its window: geometry(xc, q)
// of the rigid path of fluidcraft.ref.free_body.make_coupled_step (B14, B4).
//
// The reference evaluates the body on the whole grid. Outside a window of
// radius R + eps + 8 h around x_c the body changes nothing: there its distance
// exceeds eps + 8 h, so where it owns a face (it is nearer than the walls)
// mu0 = 1 and mu1 = 0 whichever owns it, the masked modes meet zero weights in
// the mass matrix and the impulses, and D(mu0 e) vanishes for the rigid modes
// on cells with mu0 = 1. So the window holds the body and the walls' data
// beside it, and the rest of the grid keeps the walls' immersion
// (fill_far_walls), restored on the cells that a moving window leaves.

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

struct Carver {
  char* base;
  size_t off = 0;
  template <typename T>
  T* take(size_t count) {
    off = (off + 255) & ~static_cast<size_t>(255);
    T* p = base ? reinterpret_cast<T*>(base + off) : nullptr;
    off += count * sizeof(T);
    return p;
  }
};

struct StartArgs {
  Grid2 g;
  int win0, win1, envs;
  double inv_h;
  const double* xc;
  int* start;
  int* valid;
  double* lev;
};

// One block per environment: the window start, then the lever-arm tables (no periodic image).
__global__ void rigid_start_kernel(StartArgs a) {
  griddep_begin();
  const int env = blockIdx.x;
  if (threadIdx.x == 0) {
    const int win[2] = {a.win0, a.win1};
    int* st = a.start + 4 * env;
    int* ok = a.valid + 2 * env;
    int s[2];
    for (int k = 0; k < 2; ++k) {
      const double v = floor((a.xc[2 * env + k] * a.inv_h + static_cast<double>(a.g.ghost[k])) -
                             0.5 * static_cast<double>(win[k]));
      int i0 = static_cast<int>(v);
      if (!a.g.periodic[k]) i0 = min(max(i0, 0), a.g.n[k] - win[k]);
      s[k] = i0;
    }
    st[2] = st[0];
    st[3] = st[1];
    ok[0] = ok[1];
    st[0] = s[0];
    st[1] = s[1];
    ok[1] = 1;
  }
  __syncthreads();
  LevArgs la{a.g, a.win0, a.win1, 0, a.start, a.xc, a.lev};
  fill_levers(la, env);
}

// The walls' immersion at a stored face of direction d (own = 0 in the reference).
__device__ __forceinline__ void wall_face(const Walls2& wl, double eps, int d, int64_t cell,
                                          double& mu0, double& m1x, double& m1y, double& b) {
  const double inv_eps = 1.0 / eps;
  if (!wl.d[d]) {
    mu0 = 1.0;
    m1x = 0.0;
    m1y = 0.0;
    b = 0.0;
    return;
  }
  const double x = wl.d[d][cell] * inv_eps;  // d / eps under jit
  mu0 = kern0(x);
  const double m1 = eps * kern1(x);
  m1x = m1 * wl.n[d][0][cell];
  m1y = m1 * wl.n[d][1][cell];
  b = wl.b[d][cell];
}

__device__ __forceinline__ double wall_mu0(const Walls2& wl, double eps, int d, int64_t cell) {
  return wl.d[d] ? kern0(wl.d[d][cell] * (1.0 / eps)) : 1.0;
}

// live and dead of stored cell (ix, iy) from the walls alone, with the face weights
__device__ __forceinline__ void wall_cell(const Immersion2& o, const Walls2& wl, double eps, int64_t at,
                                          int ix, int iy, int n0, int n1) {
  if (!o.live && !o.dead) return;
  const int64_t cell = static_cast<int64_t>(ix) * n1 + iy;
  const int ixp = ix + 1 == n0 ? 0 : ix + 1, iyp = iy + 1 == n1 ? 0 : iy + 1;
  const int64_t cx = static_cast<int64_t>(ixp) * n1 + iy, cy = static_cast<int64_t>(ix) * n1 + iyp;
  write_cell_derived(o, at, wall_mu0(wl, eps, 0, cell) * face_weight_at(o, 0, cell),
                     wall_mu0(wl, eps, 0, cx) * face_weight_at(o, 0, cx),
                     wall_mu0(wl, eps, 1, cell) * face_weight_at(o, 1, cell),
                     wall_mu0(wl, eps, 1, cy) * face_weight_at(o, 1, cy));
}

struct RigidGeoArgs {
  Grid2 g;
  CircleDesc c;
  Walls2 walls;
  const double* xc;
  const double* q;
  RigidWork w;
  Immersion2 out;
};

__global__ void __launch_bounds__(256) rigid_geo_kernel(RigidGeoArgs a) {
  griddep_begin();
  const int env = blockIdx.y;
  const int w0 = a.c.win[0], w1 = a.c.win[1];
  const int64_t W = static_cast<int64_t>(w0) * w1;
  const int64_t f = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (f >= W) return;
  const int kx = static_cast<int>(f / w1), ky = static_cast<int>(f - static_cast<int64_t>(kx) * w1);
  const int* st = a.w.start + 4 * env;
  const int n0 = a.g.n[0], n1 = a.g.n[1];
  const int64_t cells = static_cast<int64_t>(n0) * n1;
  const int64_t base = static_cast<int64_t>(env) * cells;
  const int ix = stored_index(st[0], kx, n0), iy = stored_index(st[1], ky, n1);
  const int64_t cell = static_cast<int64_t>(ix) * n1 + iy;
  const int64_t at = base + cell;
  const int64_t fw = static_cast<int64_t>(env) * W + f;
  const double h = a.g.h;
  const double xc0 = a.xc[2 * env], xc1 = a.xc[2 * env + 1];
  const double* q = a.q + 3 * env;
  const double* lev = a.w.lev + static_cast<int64_t>(env) * lev_size(w0, w1);
  const bool walls = a.walls.d[0] != nullptr;
  uint8_t ownbits = 0;
  for (int d = 0; d < 2; ++d) {
    const double x = stored_coord(ix, a.g.ghost[0], d == 1 ? 0.5 : 0.0, h);
    const double y = stored_coord(iy, a.g.ghost[1], d == 0 ? 0.5 : 0.0, h);
    // body_sdf of B14 / B4: r - R, normal (dx, dy) / r
    const double dx = x - xc0, dy = y - xc1;
    const double r = hypot_jax(dx, dy);
    const double rs = r > 0.0 ? r : 1.0;
    const double db = r - a.c.radius;
    const double nbx = dx / rs, nby = dy / rs;
    double dist = db, nx = nbx, ny = nby, own = 1.0, wb = 0.0;
    if (walls) {
      const double wd = a.walls.d[d][cell];
      const bool o = db < wd;
      own = o ? 1.0 : 0.0;
      dist = o ? db : wd;
      nx = o ? nbx : a.walls.n[d][0][cell];
      ny = o ? nby : a.walls.n[d][1][cell];
      wb = a.walls.b[d][cell];
    }
    const double xx = dist * (1.0 / a.c.eps);  // dist / eps under jit
    const double mu0 = kern0(xx);
    const double m1 = a.c.eps * kern1(xx);
    // rigid modes about x_c (no periodic image in the rigid path), masked by own
    const double m[3] = {own * mode_at(lev, w0, 0, d, kx, ky), own * mode_at(lev, w0, 1, d, kx, ky),
                         own * mode_at(lev, w0, 2, d, kx, ky)};
    const double qe = ((0.0 + q[0] * m[0]) + q[1] * m[1]) + q[2] * m[2];
    const double b = walls ? own * qe + (1.0 - own) * wb : qe;
    if (a.out.mu0[d]) a.out.mu0[d][at] = mu0;
    if (a.out.mu1n[d][0]) a.out.mu1n[d][0][at] = m1 * nx;
    if (a.out.mu1n[d][1]) a.out.mu1n[d][1][at] = m1 * ny;
    if (a.out.body[d]) a.out.body[d][at] = b;
    write_face_derived(a.out, d, at, cell, mu0, m1 * nx, m1 * ny);
    a.w.mu0w[d][fw] = mu0;
    ownbits |= static_cast<uint8_t>(own > 0.0 ? (1 << d) : 0);
  }
  {
    const double x = stored_coord(ix, a.g.ghost[0], 0.5, h);
    const double y = stored_coord(iy, a.g.ghost[1], 0.5, h);
    const double r = hypot_jax(x - xc0, y - xc1);
    const double db = r - a.c.radius;
    const bool oc = walls ? db < a.walls.dc[cell] : true;
    ownbits |= static_cast<uint8_t>(oc ? 4 : 0);
  }
  a.w.own[fw] = ownbits;
  if (a.w.valid[2 * env]) {
    const int jx = stored_index(st[2], kx, n0), jy = stored_index(st[3], ky, n1);
    const bool inside = window_index(jx, st[0], w0, n0, a.g.periodic[0]) >= 0 &&
                        window_index(jy, st[1], w1, n1, a.g.periodic[1]) >= 0;
    if (!inside) {
      const int64_t oc = static_cast<int64_t>(jx) * n1 + jy;
      for (int d = 0; d < 2; ++d) {
        double mu0, m1x, m1y, b;
        wall_face(a.walls, a.c.eps, d, oc, mu0, m1x, m1y, b);
        if (a.out.mu0[d]) a.out.mu0[d][base + oc] = mu0;
        if (a.out.mu1n[d][0]) a.out.mu1n[d][0][base + oc] = m1x;
        if (a.out.mu1n[d][1]) a.out.mu1n[d][1][base + oc] = m1y;
        if (a.out.body[d]) a.out.body[d][base + oc] = b;
        write_face_derived(a.out, d, base + oc, oc, mu0, m1x, m1y);
      }
      wall_cell(a.out, a.walls, a.c.eps, base + oc, jx, jy, n0, n1);
    }
  }
}

struct CellsArgs {
  Grid2 g;
  CircleDesc c;
  Walls2 walls;
  RigidWork w;
  Immersion2 out;
};

// live and dead on the window cells from the window's mu0 (walls alone outside the window)
__global__ void __launch_bounds__(256) rigid_cells_kernel(CellsArgs a) {
  griddep_begin();
  const int env = blockIdx.y;
  const int w0 = a.c.win[0], w1 = a.c.win[1];
  const int64_t W = static_cast<int64_t>(w0) * w1;
  const int64_t f = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (f >= W) return;
  const int kx = static_cast<int>(f / w1), ky = static_cast<int>(f - static_cast<int64_t>(kx) * w1);
  const int* st = a.w.start + 4 * env;
  const int n0 = a.g.n[0], n1 = a.g.n[1];
  const int64_t base = static_cast<int64_t>(env) * n0 * n1;
  const int ix = stored_index(st[0], kx, n0), iy = stored_index(st[1], ky, n1);
  const int ixp = ix + 1 == n0 ? 0 : ix + 1, iyp = iy + 1 == n1 ? 0 : iy + 1;
  const int64_t cell = static_cast<int64_t>(ix) * n1 + iy;
  const int64_t cx = static_cast<int64_t>(ixp) * n1 + iy, cy = static_cast<int64_t>(ix) * n1 + iyp;
  const int64_t fw = static_cast<int64_t>(env) * W + f;
  const double m0 = a.w.mu0w[0][fw], m1 = a.w.mu0w[1][fw];
  const double m0n = kx + 1 < w0 ? a.w.mu0w[0][fw + w1] : wall_mu0(a.walls, a.c.eps, 0, cx);
  const double m1n = ky + 1 < w1 ? a.w.mu0w[1][fw + 1] : wall_mu0(a.walls, a.c.eps, 1, cy);
  write_cell_derived(a.out, base + cell, m0 * face_weight_at(a.out, 0, cell), m0n * face_weight_at(a.out, 0, cx),
                     m1 * face_weight_at(a.out, 1, cell), m1n * face_weight_at(a.out, 1, cy));
}

struct FarArgs {
  Grid2 g;
  int envs;
  double eps;
  Walls2 walls;
  Immersion2 out;
};

__global__ void fill_far_walls_kernel(FarArgs a) {
  griddep_begin();
  const int64_t cells = static_cast<int64_t>(a.g.n[0]) * a.g.n[1];
  const int64_t total = cells * a.envs;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < total;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t cell = i % cells;
    for (int d = 0; d < 2; ++d) {
      double mu0, m1x, m1y, b;
      wall_face(a.walls, a.eps, d, cell, mu0, m1x, m1y, b);
      if (a.out.mu0[d]) a.out.mu0[d][i] = mu0;
      if (a.out.mu1n[d][0]) a.out.mu1n[d][0][i] = m1x;
      if (a.out.mu1n[d][1]) a.out.mu1n[d][1][i] = m1y;
      if (a.out.body[d]) a.out.body[d][i] = b;
      if (a.out.udef[d]) a.out.udef[d][i] = 0.0;
      write_face_derived(a.out, d, i, cell, mu0, m1x, m1y);
    }
    if (a.out.sigma) a.out.sigma[i] = 0.0;
    if (a.out.fluid_c) a.out.fluid_c[i] = 1.0;
    const int ix = static_cast<int>(cell / a.g.n[1]), iy = static_cast<int>(cell - static_cast<int64_t>(ix) * a.g.n[1]);
    wall_cell(a.out, a.walls, a.eps, i, ix, iy, a.g.n[0], a.g.n[1]);
  }
}

__global__ void rigid_reset_kernel(int* valid, int envs) {
  griddep_begin();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 2 * envs) valid[i] = 0;
}

}  // namespace

RigidWork rigid_layout(const CircleDesc& d, void* base) {
  Carver c{static_cast<char*>(base)};
  RigidWork w{};
  const size_t E = d.envs;
  const size_t W = static_cast<size_t>(d.win[0]) * d.win[1];
  const size_t P = part1_of(static_cast<int64_t>(W));
  w.start = c.take<int>(E * 4);
  w.valid = c.take<int>(E * 2);
  w.own = c.take<uint8_t>(E * W);
  w.mu0w[0] = c.take<double>(E * W);
  w.mu0w[1] = c.take<double>(E * W);
  w.lev = c.take<double>(E * lev_size(d.win[0], d.win[1]));
  w.part = c.take<double>(E * 6 * P);
  w.sums = c.take<double>(E * 6);
  w.coef = c.take<double>(E * 15);
  w.bytes = (c.off + 255) & ~static_cast<size_t>(255);
  return w;
}

cudaError_t rigid_reset(const CircleDesc& d, RigidWork& w, cudaStream_t stream) {
  launch(rigid_reset_kernel, (2 * d.envs + 127) / 128, 128, 0, stream, w.valid, d.envs);
  return cudaGetLastError();
}

cudaError_t fill_far_walls(const Grid2& g, int envs, double eps, const Walls2& walls,
                           const Immersion2& out, cudaStream_t stream) {
  FarArgs a{g, envs, eps, walls, out};
  const int64_t total = static_cast<int64_t>(envs) * g.n[0] * g.n[1];
  launch(fill_far_walls_kernel, static_cast<unsigned>(std::min<int64_t>((total + 255) / 256, 8192)), 256, 0, stream, a);
  return cudaGetLastError();
}

cudaError_t rigid_shape(const Grid2& g, const CircleDesc& d, const Walls2& walls, const double* xc,
                        const double* q, RigidWork& w, const Immersion2& out, cudaStream_t stream) {
  if (d.win[0] < 4 || d.win[1] < 4 || d.win[0] > g.n[0] || d.win[1] > g.n[1])
    return cudaErrorInvalidValue;
  {
    StartArgs a{g, d.win[0], d.win[1], d.envs, 1.0 / g.h, xc, w.start, w.valid, w.lev};
    launch(rigid_start_kernel, d.envs, 256, 0, stream, a);
  }
  const int64_t W = static_cast<int64_t>(d.win[0]) * d.win[1];
  {
    RigidGeoArgs a{g, d, walls, xc, q, w, out};
    dim3 grid(static_cast<unsigned>((W + 255) / 256), d.envs);
    launch(rigid_geo_kernel, grid, 256, 0, stream, a);
  }
  if (out.live || out.dead) {
    CellsArgs a{g, d, walls, w, out};
    dim3 grid(static_cast<unsigned>((W + 255) / 256), d.envs);
    launch(rigid_cells_kernel, grid, 256, 0, stream, a);
  }
  {
    MassArgs m{};
    m.mu0w[0] = w.mu0w[0];
    m.mu0w[1] = w.mu0w[1];
    m.pin[0] = m.pin[1] = nullptr;
    m.udef[0] = m.udef[1] = nullptr;
    m.own = w.own;
    m.lev = w.lev;
    m.win0 = d.win[0];
    m.win1 = d.win[1];
    m.NW = words_of(d.win[1]);
    m.P = part1_of(W);
    m.part = w.part;
    if (cudaError_t e = mass_sums(m, 3, 0, g.h * g.h, d.envs, w.sums, w.coef, stream); e != cudaSuccess)
      return e;
  }
  return cudaGetLastError();
}

BodyWindow rigid_window(const CircleDesc& d, const RigidWork& w, const double* xc, double* part) {
  BodyWindow b{};
  b.envs = d.envs;
  b.win[0] = d.win[0];
  b.win[1] = d.win[1];
  b.start = w.start;
  b.valid = w.valid;
  b.xc = xc;
  b.lev = w.lev;
  b.nearest_image = 0;
  b.own = w.own;
  b.live = nullptr;
  b.part = part;
  return b;
}

}  // namespace body2d
}  // namespace fluidcraft
