// XLA FFI handlers of the moving-body parts, for tests and for use from JAX.
//
// The whole-step solver calls the host launchers of fluidcraft/body2d/body.h
// directly; these handlers wrap them so that src/fluidcraft/fast/body.py can run
// them on JAX arrays. Every handler only enqueues work on XLA's stream.
//
// A fresh call (incremental = 0) first fills its full-grid results with the far
// values and starts from a workspace without a previous window; an incremental
// call takes the previous results and workspace as operands aliased to the
// results (jax.ffi.ffi_call input_output_aliases), so the kernels only rewrite the
// window and restore what the previous window left, as in the whole step.

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>

#include "fluidcraft/body2d/body.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
namespace fb = fluidcraft::body2d;

namespace {

ffi::Error status(cudaError_t err, const char* what) {
  if (err == cudaSuccess) return ffi::Error::Success();
  return ffi::Error::Internal(std::string("fluidcraft body kernel ") + what + " failed: " +
                              cudaGetErrorString(err));
}

struct Bufs {
  std::vector<void*> in;
  std::vector<int64_t> in_elems;
  std::vector<void*> out;
  std::vector<int64_t> out_elems;
  std::vector<std::vector<int64_t>> in_dims;
};

ffi::Error decode(const ffi::RemainingArgs& args, const ffi::RemainingRets& rets, Bufs* b) {
  for (size_t k = 0; k < args.size(); ++k) {
    auto buf = args.get<ffi::AnyBuffer>(k);
    if (buf.has_error()) return buf.error();
    b->in.push_back(buf->untyped_data());
    b->in_elems.push_back(static_cast<int64_t>(buf->element_count()));
    const auto dims = buf->dimensions();
    b->in_dims.emplace_back(dims.begin(), dims.end());
  }
  for (size_t k = 0; k < rets.size(); ++k) {
    auto res = rets.get<ffi::AnyBuffer>(k);
    if (res.has_error()) return res.error();
    ffi::AnyBuffer out = **res;
    b->out.push_back(out.untyped_data());
    b->out_elems.push_back(static_cast<int64_t>(out.element_count()));
  }
  return ffi::Error::Success();
}

fb::Grid2 grid_of(int64_t n0, int64_t n1, int64_t g0, int64_t g1, int64_t p0, int64_t p1, double h) {
  fb::Grid2 g{};
  g.n[0] = static_cast<int>(n0);
  g.n[1] = static_cast<int>(n1);
  g.ghost[0] = static_cast<int>(g0);
  g.ghost[1] = static_cast<int>(g1);
  g.periodic[0] = static_cast<int>(p0);
  g.periodic[1] = static_cast<int>(p1);
  g.h = h;
  return g;
}

double* D(void* p) { return static_cast<double*>(p); }
const double* CD(void* p) { return static_cast<const double*>(p); }

fb::Immersion2 immersion_of(const std::vector<void*>& o, size_t first, bool deforming,
                            size_t derived, int64_t cells) {
  fb::Immersion2 im{};
  im.band[0] = static_cast<uint8_t*>(o[derived]);
  im.band[1] = static_cast<uint8_t*>(o[derived]) + cells;
  im.w[0] = D(o[derived + 1]);
  im.w[1] = D(o[derived + 1]) + cells;
  im.live = D(o[derived + 2]);
  im.dead = static_cast<uint8_t*>(o[derived + 3]);
  im.mu0[0] = D(o[first + 0]);
  im.mu0[1] = D(o[first + 1]);
  im.mu1n[0][0] = D(o[first + 2]);
  im.mu1n[0][1] = D(o[first + 3]);
  im.mu1n[1][0] = D(o[first + 4]);
  im.mu1n[1][1] = D(o[first + 5]);
  im.body[0] = D(o[first + 6]);
  im.body[1] = D(o[first + 7]);
  if (deforming) {
    im.sigma = D(o[first + 8]);
    im.fluid_c = D(o[first + 9]);
    im.udef[0] = D(o[first + 10]);
    im.udef[1] = D(o[first + 11]);
  }
  return im;
}

// ---- swimmer shape -------------------------------------------------------------
//
// operands, mode 0 (placed given): mid_x, mid_y, angle, vel_x, vel_y, rate (E, N),
//   outline_x, outline_y (E, M), xc (E, 2), q (E, 3)
// operands, mode 1 (type-10 gait): s (N), width (N), xc (E, 2), alpha (E), t (E), q (E, 3)
// then, if incremental: the 12 full-grid results and the workspace of the last call.
// results (30): mu0 (2), mu1n (4), body (2), sigma, fluid_c, udef (2) as (E, n0, n1);
//   12 coef (E, 15); 13 scal (E, 4); 14 start (E, 4) i32; 15 valid (E, 2) i32;
//   16 dist (3, E, W); 17 nrm (4, E, W); 18 udef_raw (2, E, W);
//   19 pin input bit planes (E, 5, NT) u32; 20 placed midline (6, E, N); 21 outline (2, E, M);
//   22 live bits (E, NT) u32; 23 pinned bits (2, E, NT) u32; 24 fluid_c window (E, W);
//   25 workspace (bytes) u8; 26 band (2, E, n0, n1) u8; 27 w (2, E, n0, n1); 28 live (E, n0, n1);
//   29 dead (E, n0, n1) u8.
// incremental operands: the 12 fields, band, w, live, dead, workspace (aliased to 0..11, 26..29, 25)

constexpr size_t kShapeResults = 30;

ffi::Error SwimmerShapeImpl(cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets rets,
                            int64_t n0, int64_t n1, int64_t g0, int64_t g1, int64_t p0, int64_t p1,
                            double h, int64_t win0, int64_t win1, double eps, double weak_link,
                            int64_t link_sweeps, int64_t sigma, int64_t full, int64_t head_tip,
                            int64_t tail_tip, int64_t mode, double amplitude, double length,
                            double period, double ramp_periods, double a_tail,
                            int64_t inextensible, int64_t incremental) {
  Bufs b;
  if (auto e = decode(args, rets, &b); e.failure()) return e;
  const size_t nin = mode == 0 ? 10 : 6;
  if (b.in.size() != nin + (incremental ? 17 : 0) || b.out.size() != kShapeResults)
    return ffi::Error::InvalidArgument("swimmer_shape: wrong number of operands or results");
  const fb::Grid2 g = grid_of(n0, n1, g0, g1, p0, p1, h);
  fb::SwimmerDesc d{};
  const size_t ixc = mode == 0 ? 8 : 2;
  d.envs = static_cast<int>(b.in_elems[ixc] / 2);
  if (mode == 0) {
    d.npoints = static_cast<int>(b.in_elems[0] / d.envs);
    d.nvert = static_cast<int>(b.in_elems[6] / d.envs);
  } else {
    d.npoints = static_cast<int>(b.in_elems[0]);
    d.nvert = static_cast<int>(b.out_elems[21] / (2 * d.envs));
  }
  d.head_tip = static_cast<int>(head_tip);
  d.tail_tip = static_cast<int>(tail_tip);
  d.win[0] = static_cast<int>(win0);
  d.win[1] = static_cast<int>(win1);
  d.eps = eps;
  d.weak_link = weak_link;
  d.link_sweeps = static_cast<int>(link_sweeps);
  d.sigma = static_cast<int>(sigma);
  d.full = static_cast<int>(full);
  void* wbase = b.out[25];
  fb::SwimmerWork w = fb::swimmer_layout(d, wbase);
  if (static_cast<int64_t>(w.bytes) > b.out_elems[25])
    return ffi::Error::InvalidArgument("swimmer_shape: workspace too small");
  const fb::Immersion2 im = immersion_of(b.out, 0, true, 26, static_cast<int64_t>(d.envs) * n0 * n1);
  const double* xc = CD(b.in[ixc]);
  const double* q = CD(b.in[ixc + (mode == 0 ? 1 : 3)]);
  if (!incremental) {
    if (auto e = status(fb::fill_far(g, d.envs, im, stream), "fill_far"); e.failure()) return e;
    if (auto e = status(fb::swimmer_reset(d, w, stream), "reset"); e.failure()) return e;
  }
  if (mode == 0) {
    const double* mid[6] = {CD(b.in[0]), CD(b.in[1]), CD(b.in[2]), CD(b.in[3]), CD(b.in[4]), CD(b.in[5])};
    const double* outl[2] = {CD(b.in[6]), CD(b.in[7])};
    if (auto e = status(fb::swimmer_place_given(d, mid, outl, w, stream), "place"); e.failure()) return e;
    if (auto e = status(fb::swimmer_shape(g, d, xc, q, w, im, stream), "shape"); e.failure()) return e;
  } else if (mode == 1) {
    fb::LateralGait gait{amplitude, length, period, ramp_periods, static_cast<int>(inextensible)};
    if (auto e = status(fb::swimmer_shape_lateral(g, d, gait, CD(b.in[0]), CD(b.in[1]), xc, CD(b.in[3]),
                                                 CD(b.in[4]), q, w, im, stream),
                        "shape_lateral");
        e.failure())
      return e;
  } else {
    fb::CurvatureGait gait{amplitude, a_tail, length, period, ramp_periods};
    if (auto e = status(fb::swimmer_shape_curvature(g, d, gait, CD(b.in[0]), CD(b.in[1]), xc, CD(b.in[3]),
                                                    CD(b.in[4]), q, w, im, stream),
                        "shape_curvature");
        e.failure())
      return e;
  }
  // small results and window diagnostics
  const int64_t E = d.envs;
  const int64_t W = static_cast<int64_t>(d.win[0]) * d.win[1];
  const int64_t NT = static_cast<int64_t>(d.win[0]) * ((d.win[1] + 31) / 32);
  cudaError_t err = cudaSuccess;
  auto copy = [&](void* dst, const void* src, int64_t bytes) {
    if (err == cudaSuccess) err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream);
  };
  copy(b.out[12], w.coef, E * 15 * sizeof(double));
  copy(b.out[13], w.scal, E * 4 * sizeof(double));
  copy(b.out[14], w.start, E * 4 * sizeof(int));
  copy(b.out[15], w.valid, E * 2 * sizeof(int));
  for (int k = 0; k < 3; ++k) copy(D(b.out[16]) + k * E * W, w.dist[k], E * W * sizeof(double));
  const double* nrm[4] = {w.nrm[0][0], w.nrm[0][1], w.nrm[1][0], w.nrm[1][1]};
  for (int k = 0; k < 4; ++k) copy(D(b.out[17]) + k * E * W, nrm[k], E * W * sizeof(double));
  for (int k = 0; k < 2; ++k) copy(D(b.out[18]) + k * E * W, w.udef[k], E * W * sizeof(double));
  copy(b.out[19], w.bits, E * 5 * NT * sizeof(uint32_t));
  const double* placed[6] = {w.mx, w.my, w.mth, w.mvx, w.mvy, w.mrate};
  for (int k = 0; k < 6; ++k)
    copy(D(b.out[20]) + k * E * d.npoints, placed[k], E * d.npoints * sizeof(double));
  copy(D(b.out[21]), w.ox, E * d.nvert * sizeof(double));
  copy(D(b.out[21]) + E * d.nvert, w.oy, E * d.nvert * sizeof(double));
  copy(b.out[22], w.live, E * NT * sizeof(uint32_t));
  copy(b.out[23], w.pin[0], E * NT * sizeof(uint32_t));
  copy(static_cast<uint32_t*>(b.out[23]) + E * NT, w.pin[1], E * NT * sizeof(uint32_t));
  copy(b.out[24], w.fluidc, E * W * sizeof(double));
  return status(err, "copies");
}

// ---- swimmer body velocity (stage 2) ----------------------------------------
// operands: workspace (u8) of a shape call, xc (E, 2), q (E, 3); results: body (2) (E, n0, n1)

ffi::Error SwimmerBodyImpl(cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets rets,
                           int64_t n0, int64_t n1, int64_t g0, int64_t g1, int64_t p0, int64_t p1,
                           double h, int64_t npoints, int64_t nvert, int64_t win0, int64_t win1) {
  Bufs b;
  if (auto e = decode(args, rets, &b); e.failure()) return e;
  if (b.in.size() != 3 || b.out.size() != 2)
    return ffi::Error::InvalidArgument("swimmer_body: wrong number of operands or results");
  const fb::Grid2 g = grid_of(n0, n1, g0, g1, p0, p1, h);
  fb::SwimmerDesc d{};
  d.envs = static_cast<int>(b.in_elems[1] / 2);
  d.npoints = static_cast<int>(npoints);
  d.nvert = static_cast<int>(nvert);
  d.win[0] = static_cast<int>(win0);
  d.win[1] = static_cast<int>(win1);
  fb::SwimmerWork w = fb::swimmer_layout(d, b.in[0]);
  fb::Immersion2 im{};
  im.body[0] = D(b.out[0]);
  im.body[1] = D(b.out[1]);
  if (auto e = status(fb::fill_far(g, d.envs, im, stream), "fill_far"); e.failure()) return e;
  double* body[2] = {D(b.out[0]), D(b.out[1])};
  return status(fb::swimmer_body_velocity(g, d, CD(b.in[1]), CD(b.in[2]), w, body, stream), "body");
}

// ---- Schur parts -------------------------------------------------------------
// kind 0: swimmer workspace (npoints, nvert, win), kind 1: rigid workspace (win).

fb::BodyWindow window_of(int64_t kind, int envs, int64_t npoints, int64_t nvert, int64_t win0,
                         int64_t win1, void* work, const double* xc, double* part) {
  if (kind == 0) {
    fb::SwimmerDesc d{};
    d.envs = envs;
    d.npoints = static_cast<int>(npoints);
    d.nvert = static_cast<int>(nvert);
    d.win[0] = static_cast<int>(win0);
    d.win[1] = static_cast<int>(win1);
    const fb::SwimmerWork w = fb::swimmer_layout(d, work);
    return fb::swimmer_window(d, w, xc, part);
  }
  fb::CircleDesc c{};
  c.envs = envs;
  c.win[0] = static_cast<int>(win0);
  c.win[1] = static_cast<int>(win1);
  const fb::RigidWork w = fb::rigid_layout(c, work);
  return fb::rigid_window(c, w, xc, part);
}

// operands: mu0 (2), mu1n (4) (E, n0, n1), workspace (u8), xc (E, 2); results: ws (6), rhs (3)
ffi::Error InfluenceImpl(cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets rets,
                         int64_t n0, int64_t n1, int64_t g0, int64_t g1, int64_t p0, int64_t p1,
                         double h, int64_t kind, int64_t npoints, int64_t nvert, int64_t win0,
                         int64_t win1, double coef) {
  Bufs b;
  if (auto e = decode(args, rets, &b); e.failure()) return e;
  if (b.in.size() != 8 || b.out.size() != 9)
    return ffi::Error::InvalidArgument("influence: wrong number of operands or results");
  const fb::Grid2 g = grid_of(n0, n1, g0, g1, p0, p1, h);
  const int envs = static_cast<int>(b.in_elems[7] / 2);
  const fb::BodyWindow bw = window_of(kind, envs, npoints, nvert, win0, win1, b.in[6], CD(b.in[7]), nullptr);
  const double* mu0[2] = {CD(b.in[0]), CD(b.in[1])};
  const double* mu1n[2][2] = {{CD(b.in[2]), CD(b.in[3])}, {CD(b.in[4]), CD(b.in[5])}};
  double* ws[3][2] = {{D(b.out[0]), D(b.out[1])}, {D(b.out[2]), D(b.out[3])}, {D(b.out[4]), D(b.out[5])}};
  double* rhs[3] = {D(b.out[6]), D(b.out[7]), D(b.out[8])};
  const int64_t cells = static_cast<int64_t>(envs) * n0 * n1;
  for (int k = 0; k < 9; ++k)
    if (auto e = status(cudaMemsetAsync(b.out[k], 0, cells * sizeof(double), stream), "memset"); e.failure())
      return e;
  // the fresh results hold zeros: no previous window to restore
  fb::BodyWindow fresh = bw;
  return status(fb::influence(g, fresh, mu0, mu1n, coef, ws, rhs, stream), "influence");
}

// operands: mixed (2), fref (2), ws (6), phi (4), mu0 (2) (E, n0, n1), workspace (u8), xc (E, 2),
//   mass (E, 9), mass_n (E, 9), q_base, v_star, q_n, q_half (E, 3)
// results: imp (E, 3), d_imp (E, 9), dv (E, 3), v_new (E, 3), imp_new (E, 3), part (scratch)
ffi::Error ImpulseImpl(cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets rets,
                       int64_t n0, int64_t n1, int64_t g0, int64_t g1, int64_t p0, int64_t p1,
                       double h, int64_t kind, int64_t npoints, int64_t nvert, int64_t win0,
                       int64_t win1, double s, double dt, double coef, double f0, double f1,
                       double f2, int64_t deforming) {
  Bufs b;
  if (auto e = decode(args, rets, &b); e.failure()) return e;
  if (b.in.size() != 24 || b.out.size() != 6)
    return ffi::Error::InvalidArgument("impulse: wrong number of operands or results");
  const fb::Grid2 g = grid_of(n0, n1, g0, g1, p0, p1, h);
  const int envs = static_cast<int>(b.in_elems[17] / 2);
  const int win[2] = {static_cast<int>(win0), static_cast<int>(win1)};
  if (static_cast<int64_t>(fb::schur_part_doubles(win, envs)) > b.out_elems[5])
    return ffi::Error::InvalidArgument("impulse: scratch too small");
  const fb::BodyWindow bw = window_of(kind, envs, npoints, nvert, win0, win1, b.in[16], CD(b.in[17]),
                                      D(b.out[5]));
  fb::SchurFields f{};
  f.mixed[0] = CD(b.in[0]);
  f.mixed[1] = CD(b.in[1]);
  f.fref[0] = CD(b.in[2]);
  f.fref[1] = CD(b.in[3]);
  for (int k = 0; k < 3; ++k) {
    f.ws[k][0] = CD(b.in[4 + 2 * k]);
    f.ws[k][1] = CD(b.in[5 + 2 * k]);
  }
  for (int k = 0; k < 4; ++k) f.phi[k] = CD(b.in[10 + k]);
  f.phi_stride = 1;
  f.mu0[0] = CD(b.in[14]);
  f.mu0[1] = CD(b.in[15]);
  fb::SchurParams p{};
  p.s = s;
  p.dt = dt;
  p.coef = coef;
  p.force[0] = f0;
  p.force[1] = f1;
  p.force[2] = f2;
  p.deforming = static_cast<int>(deforming);
  fb::SchurState st{};
  st.mass = CD(b.in[18]);
  st.mass_n = CD(b.in[19]);
  st.q_base = CD(b.in[20]);
  st.v_star = CD(b.in[21]);
  st.q_n = CD(b.in[22]);
  st.q_half = CD(b.in[23]);
  st.imp = D(b.out[0]);
  st.d_imp = D(b.out[1]);
  st.dv = D(b.out[2]);
  st.v_new = D(b.out[3]);
  st.imp_new = D(b.out[4]);
  st.mass_stride = 9;
  return status(fb::impulse_schur(g, bw, f, p, st, stream), "impulse");
}

// operands: u (2), phi, ws (6), phi_k (3), mu0 (2) (E, n0, n1), workspace (u8), xc (E, 2), dv (E, 3)
// results: u (2), phi (E, n0, n1)
ffi::Error FieldUpdateImpl(cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets rets,
                           int64_t n0, int64_t n1, int64_t g0, int64_t g1, int64_t p0, int64_t p1,
                           double h, int64_t kind, int64_t npoints, int64_t nvert, int64_t win0,
                           int64_t win1) {
  Bufs b;
  if (auto e = decode(args, rets, &b); e.failure()) return e;
  if (b.in.size() != 17 || b.out.size() != 3)
    return ffi::Error::InvalidArgument("field_update: wrong number of operands or results");
  const fb::Grid2 g = grid_of(n0, n1, g0, g1, p0, p1, h);
  const int envs = static_cast<int>(b.in_elems[15] / 2);
  const fb::BodyWindow bw = window_of(kind, envs, npoints, nvert, win0, win1, b.in[14], CD(b.in[15]), nullptr);
  const int64_t bytes = static_cast<int64_t>(envs) * n0 * n1 * sizeof(double);
  for (int k = 0; k < 3; ++k)
    if (auto e = status(cudaMemcpyAsync(b.out[k], b.in[k], bytes, cudaMemcpyDeviceToDevice, stream), "copy");
        e.failure())
      return e;
  double* u[2] = {D(b.out[0]), D(b.out[1])};
  const double* ws[3][2] = {{CD(b.in[3]), CD(b.in[4])}, {CD(b.in[5]), CD(b.in[6])}, {CD(b.in[7]), CD(b.in[8])}};
  const double* phik[3] = {CD(b.in[9]), CD(b.in[10]), CD(b.in[11])};
  const double* mu0[2] = {CD(b.in[12]), CD(b.in[13])};
  return status(fb::schur_field_update(g, bw, u, D(b.out[2]), ws, phik, 1, mu0, CD(b.in[16]), stream),
                "field_update");
}

// ---- rigid circle --------------------------------------------------------------
// operands: [walls: d (2), n (4), b (2), dc (1, n0, n1)], xc (E, 2), q (E, 3),
//   then if incremental: the 8 full-grid results and the workspace of the last call
// results (17): mu0 (2), mu1n (4), body (2) (E, n0, n1); 8 coef (E, 15); 9 start (E, 4) i32;
//   10 valid (E, 2) i32; 11 own (E, W) u8; 12 workspace (u8);
//   13 band (2, E, n0, n1) u8; 14 w (2, E, n0, n1); 15 live (E, n0, n1); 16 dead (E, n0, n1) u8
// incremental operands: the 8 fields, band, w, live, dead, workspace (aliased to 0..7, 13..16, 12)
ffi::Error RigidShapeImpl(cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets rets,
                          int64_t n0, int64_t n1, int64_t g0, int64_t g1, int64_t p0, int64_t p1,
                          double h, int64_t win0, int64_t win1, double radius, double eps,
                          int64_t walls, int64_t incremental) {
  Bufs b;
  if (auto e = decode(args, rets, &b); e.failure()) return e;
  const size_t nin = (walls ? 9 : 0) + 2;
  if (b.in.size() != nin + (incremental ? 13 : 0) || b.out.size() != 17)
    return ffi::Error::InvalidArgument("rigid_shape: wrong number of operands or results");
  const fb::Grid2 g = grid_of(n0, n1, g0, g1, p0, p1, h);
  fb::Walls2 wl{};
  if (walls) {
    wl.d[0] = CD(b.in[0]);
    wl.d[1] = CD(b.in[1]);
    wl.n[0][0] = CD(b.in[2]);
    wl.n[0][1] = CD(b.in[3]);
    wl.n[1][0] = CD(b.in[4]);
    wl.n[1][1] = CD(b.in[5]);
    wl.b[0] = CD(b.in[6]);
    wl.b[1] = CD(b.in[7]);
    wl.dc = CD(b.in[8]);
  }
  const size_t ixc = walls ? 9 : 0;
  fb::CircleDesc c{};
  c.envs = static_cast<int>(b.in_elems[ixc] / 2);
  c.win[0] = static_cast<int>(win0);
  c.win[1] = static_cast<int>(win1);
  c.radius = radius;
  c.eps = eps;
  fb::RigidWork w = fb::rigid_layout(c, b.out[12]);
  if (static_cast<int64_t>(w.bytes) > b.out_elems[12])
    return ffi::Error::InvalidArgument("rigid_shape: workspace too small");
  const fb::Immersion2 im = immersion_of(b.out, 0, false, 13, static_cast<int64_t>(c.envs) * n0 * n1);
  if (!incremental) {
    if (auto e = status(fb::fill_far_walls(g, c.envs, eps, wl, im, stream), "fill"); e.failure()) return e;
    if (auto e = status(fb::rigid_reset(c, w, stream), "reset"); e.failure()) return e;
  }
  if (auto e = status(fb::rigid_shape(g, c, wl, CD(b.in[ixc]), CD(b.in[ixc + 1]), w, im, stream), "rigid");
      e.failure())
    return e;
  const int64_t E = c.envs, W = static_cast<int64_t>(c.win[0]) * c.win[1];
  cudaError_t err = cudaSuccess;
  auto copy = [&](void* dst, const void* src, int64_t bytes) {
    if (err == cudaSuccess) err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream);
  };
  copy(b.out[8], w.coef, E * 15 * sizeof(double));
  copy(b.out[9], w.start, E * 4 * sizeof(int));
  copy(b.out[10], w.valid, E * 2 * sizeof(int));
  copy(b.out[11], w.own, E * W);
  return status(err, "copies");
}

}  // namespace

#define FLUIDCRAFT_CMD_BUFFER {ffi::Traits::kCmdBufferCompatible}

#define GRID_ATTRS                                                                              \
  .Attr<int64_t>("n0").Attr<int64_t>("n1").Attr<int64_t>("g0").Attr<int64_t>("g1")            \
      .Attr<int64_t>("p0").Attr<int64_t>("p1").Attr<double>("h")

XLA_FFI_DEFINE_HANDLER_SYMBOL(FluidCraftBodySwimmerShape, SwimmerShapeImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .RemainingRets() GRID_ATTRS.Attr<int64_t>("win0")
                                  .Attr<int64_t>("win1")
                                  .Attr<double>("eps")
                                  .Attr<double>("weak_link")
                                  .Attr<int64_t>("link_sweeps")
                                  .Attr<int64_t>("sigma")
                                  .Attr<int64_t>("full")
                                  .Attr<int64_t>("head_tip")
                                  .Attr<int64_t>("tail_tip")
                                  .Attr<int64_t>("mode")
                                  .Attr<double>("amplitude")
                                  .Attr<double>("length")
                                  .Attr<double>("period")
                                  .Attr<double>("ramp_periods")
                                  .Attr<double>("a_tail")
                                  .Attr<int64_t>("inextensible")
                                  .Attr<int64_t>("incremental"),
                              FLUIDCRAFT_CMD_BUFFER);

XLA_FFI_DEFINE_HANDLER_SYMBOL(FluidCraftBodySwimmerBody, SwimmerBodyImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .RemainingRets() GRID_ATTRS.Attr<int64_t>("npoints")
                                  .Attr<int64_t>("nvert")
                                  .Attr<int64_t>("win0")
                                  .Attr<int64_t>("win1"),
                              FLUIDCRAFT_CMD_BUFFER);

XLA_FFI_DEFINE_HANDLER_SYMBOL(FluidCraftBodyInfluence, InfluenceImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .RemainingRets() GRID_ATTRS.Attr<int64_t>("kind")
                                  .Attr<int64_t>("npoints")
                                  .Attr<int64_t>("nvert")
                                  .Attr<int64_t>("win0")
                                  .Attr<int64_t>("win1")
                                  .Attr<double>("coef"),
                              FLUIDCRAFT_CMD_BUFFER);

XLA_FFI_DEFINE_HANDLER_SYMBOL(FluidCraftBodyImpulse, ImpulseImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .RemainingRets() GRID_ATTRS.Attr<int64_t>("kind")
                                  .Attr<int64_t>("npoints")
                                  .Attr<int64_t>("nvert")
                                  .Attr<int64_t>("win0")
                                  .Attr<int64_t>("win1")
                                  .Attr<double>("s")
                                  .Attr<double>("dt")
                                  .Attr<double>("coef")
                                  .Attr<double>("f0")
                                  .Attr<double>("f1")
                                  .Attr<double>("f2")
                                  .Attr<int64_t>("deforming"),
                              FLUIDCRAFT_CMD_BUFFER);

XLA_FFI_DEFINE_HANDLER_SYMBOL(FluidCraftBodyFieldUpdate, FieldUpdateImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .RemainingRets() GRID_ATTRS.Attr<int64_t>("kind")
                                  .Attr<int64_t>("npoints")
                                  .Attr<int64_t>("nvert")
                                  .Attr<int64_t>("win0")
                                  .Attr<int64_t>("win1"),
                              FLUIDCRAFT_CMD_BUFFER);

XLA_FFI_DEFINE_HANDLER_SYMBOL(FluidCraftBodyRigidShape, RigidShapeImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .RemainingRets() GRID_ATTRS.Attr<int64_t>("win0")
                                  .Attr<int64_t>("win1")
                                  .Attr<double>("radius")
                                  .Attr<double>("eps")
                                  .Attr<int64_t>("walls")
                                  .Attr<int64_t>("incremental"),
                              FLUIDCRAFT_CMD_BUFFER);
