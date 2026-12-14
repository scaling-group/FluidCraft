// The 2D step: device buffers, the orchestration of one Heun step and its CUDA graph.
//
// One step (boundary.make_bounded_immersed_step, corrector "once", immerse = bdim.mix):
//   f1 = u + dt R(u)                         predict
//   m1 = correct(mix(fill(f1)))              mix, outflow_correct
//   phi1: D(w G phi1) = D m1 (live cells)    solve, warm start phi
//   u1 = m1 - w G phi1                       project
//   fg = u + dt R(u1), w = (u + u1 + dt R(u1)) / 2
//   m2 = correct((u1 + mix(fill(fg))) / 2)
//   phi2: warm start phi1 / 2;  u = fill(m2 - w G phi2),  phi = 2 phi2
// with the momentum-exchange sums of both stages recorded every step.

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "baseline.cuh"
#include "fluidcraft/graph_compat.h"
#include "types.h"
#include "fused.cuh"
#include "moving.cuh"
#include "point.cuh"
#include "reduce.cuh"
#include "step.h"

namespace fluidcraft::step2d {

#define CK(x)                                                                                    \
  do {                                                                                           \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess)                                                                       \
      throw std::runtime_error(std::string(#x) + " failed: " + cudaGetErrorString(e_) + " at " + \
                               __FILE__ + ":" + std::to_string(__LINE__));                       \
  } while (0)

// Launch through cudaLaunchKernelEx, with programmatic dependent launch when Options::pdl.
#define LAUNCH(kernel, grid, block, smem, stream, ...) \
  launch_kernel(#kernel, kernel, dim3(grid), dim3(block), static_cast<size_t>(smem), stream, ##__VA_ARGS__)

namespace {

struct DevBuf {
  void* p = nullptr;
  size_t bytes = 0;
  int elem = 8;
};

int pow2_at_least(int n) {
  int p = 1;
  while (p < n) p <<= 1;
  return p;
}

}  // namespace

struct Flow::Impl {
  Config c;
  int E = 1, L = 0;
  Lv lv[kMaxLevels];
  int64_t cells = 0;
  int mgT = 8;  // bytes of the multigrid precision
  cudaStream_t s = nullptr, s2 = nullptr;
  std::map<std::string, DevBuf> bufs;

  // reductions
  int nb0 = 0;                // blocks of a level-0 pointwise launch (per env)
  double* part = nullptr;     // E x 4 x nb0 partial sums (at least)
  double* sums = nullptr;     // E x 8 scalars of the current reduction
  double* step_sums = nullptr;  // E x kSums of the current step
  double* fpart = nullptr;      // fused stages: E x kSums x nbF partial sums
  int nbF = 0;
  CgState* cg[8] = {};
  CgState* cg_mov = nullptr;
  CgState* cg_active = nullptr;   // the CgState of the solve being recorded (fused kernels read it)
  int* any = nullptr;
  int* any_acc = nullptr;     // two ints: the loop condition of the kernels that run one block per environment
  int* any_host = nullptr;    // pinned
  // history
  int cap = 0;
  double* hist = nullptr;
  int* hiter = nullptr;
  double* mhist = nullptr;
  int* miter = nullptr;
  int* counter = nullptr;
  // graph
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  cudaGraph_t graph_mov[4] = {};
  cudaGraphExec_t exec_mov[4] = {};
  bool graph_failed = false;
  std::string graph_error;
  // geometry structs
  BcDev bc{};
  BcDevEnv bce{};   // bc and the per-environment boundary data, for the ENV instances of the kernels
  Geom geom{};
  MomentumCoeffs mk{};
  const double* nu_env = nullptr;   // viscosity per environment (Config::env_nu)
  bool env_any = false;             // per-environment data (env_nu or env_bc): the kernels' ENV instances
  int has_outflow = 0;
  std::map<std::string, std::vector<unsigned char>> host_copy;  // small buffers the launches read on the host
  int pad_strip = 32;
  fused::Plan plan{};
  // moving-body state
  fluidcraft::body2d::Grid2 body_grid{};
  fluidcraft::body2d::SwimmerDesc swim_desc{};
  fluidcraft::body2d::LateralGait lateral_gait{};
  fluidcraft::body2d::CurvatureGait curv_gait{};
  fluidcraft::body2d::SwimmerWork swim_work{};
  fluidcraft::body2d::CircleDesc circ_desc{};
  fluidcraft::body2d::RigidWork rigid_work{};
  fluidcraft::body2d::Walls2 walls_dev{};
  fluidcraft::body2d::Immersion2 imm_dev{};
  moving::MovingBufs mb{};
  moving::GalerkinWin gwin{};
  int cw_lev[kMaxLevels][2] = {};
  int rw1_lev[kMaxLevels] = {};
  int step_k_host = 0;

  explicit Impl(const Config& cfg) : c(cfg) {
    if (c.ndim != 2) throw std::invalid_argument("only 2D is implemented");
    E = c.envs;
    if (c.mov.kind != 0 && E != 1) throw std::invalid_argument("moving body requires envs == 1");
    if (c.mov.kind != 0 && (c.env_nu || c.env_body || c.env_bc))
      throw std::invalid_argument("env_nu, env_body and env_bc are for the fixed-body step");
    if (c.env_body && E > 65535) throw std::invalid_argument("env_body supports at most 65535 environments");
    L = c.levels;
    if (L < 2 || L > kMaxLevels) throw std::invalid_argument("need 2 to 16 multigrid levels");
    for (int k = 0; k < L; ++k) lv[k] = Lv{c.lshape[k][0], c.lshape[k][1]};
    if (lv[0].n0 != c.n[0] || lv[0].n1 != c.n[1]) throw std::invalid_argument("level 0 must be the grid");
    cells = cells_of(lv[0]);
    mgT = c.mg_f32 ? 4 : 8;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
    allocate();
    for (int d = 0; d < 2; ++d) {
      bc.g[d] = c.ghost[d];
      bc.n[d] = c.n[d] - 2 * c.ghost[d];
      bc.periodic[d] = c.periodic[d];
      for (int sd = 0; sd < 2; ++sd) {
        bc.kind[d][sd] = c.periodic[d] ? 0 : c.kind[d][sd];
        bc.speed[d][sd] = c.speed[d][sd];
        if (!c.periodic[d] && bc.kind[d][sd] == kOutflowKind) has_outflow = 1;
        for (int cp = 0; cp < 2; ++cp) bc.v[d][sd][cp] = nullptr;
      }
    }
    pad_strip = pow2_at_least(std::max(c.n[0], c.n[1]));
    mk.quarter_inv_h = 1.0 / (4.0 * c.h);
    mk.inv_hh = 1.0 / (c.h * c.h);
    mk.nu = c.nu;
    nu_env = c.env_nu ? ptr("nu_env") : nullptr;
    env_any = c.env_nu || c.env_bc;
    mk.h = c.h;
    // the upwind-biased schemes are in the point stencil of the moving-body step only (rhs_plain)
    if (c.scheme != 0 && (c.scheme < 0 || c.scheme > 2 || c.mov.kind == 0 || c.bounded))
      throw std::invalid_argument("scheme 1 (quick, the default) and 2 (quick_limited) need the moving-body step on a "
                                  "periodic grid; the fixed-body step has the central scheme only: set scheme = 0");
    mk.scheme = c.scheme;
    refresh_geom();
  }

  ~Impl() {
    drop_graph();
    for (auto& kv : bufs) cudaFree(kv.second.p);
    if (any_host) cudaFreeHost(any_host);
    if (s) cudaStreamDestroy(s);
    if (s2) cudaStreamDestroy(s2);
  }

  void* alloc(const std::string& name, size_t bytes, int elem) {
    DevBuf b;
    b.bytes = bytes;
    b.elem = elem;
    CK(cudaMalloc(&b.p, std::max<size_t>(bytes, 16)));
    CK(cudaMemsetAsync(b.p, 0, std::max<size_t>(bytes, 16), s));
    CK(cudaStreamSynchronize(s));
    bufs[name] = b;
    return b.p;
  }

  template <typename T = double>
  T* ptr(const std::string& name) const {
    auto it = bufs.find(name);
    if (it == bufs.end()) return nullptr;
    return static_cast<T*>(it->second.p);
  }

  void allocate() {
    const size_t env_f64 = static_cast<size_t>(E) * cells * 8;
    for (const char* n : {"u0", "u1", "phi", "phi1", "phi2", "f0", "f1", "m0", "m1", "a0", "a1",
                          "wv0", "wv1", "v0", "v1", "rhs", "r", "p", "ap", "z", "zn"})
      alloc(n, env_f64, 8);
    for (const char* n : {"mu0_0", "mu0_1", "mu1n_00", "mu1n_01", "mu1n_10", "mu1n_11", "w_0", "w_1", "live",
                          "fw_0", "fw_1", "oc", "pd_0", "pd_1"})
      alloc(n, cells * 8, 8);
    // the body velocity: shared, or one field per environment written from the amplitudes (Config::env_body)
    for (const char* n : {"body_0", "body_1"}) alloc(n, c.env_body ? env_f64 : cells * 8, 8);
    if (c.env_body) {
      alloc("body_mode_0", cells * 8, 8);
      alloc("body_mode_1", cells * 8, 8);
      alloc("body_amp", static_cast<size_t>(E) * 8, 8);
    }
    if (c.env_nu) alloc("nu_env", static_cast<size_t>(E) * 8, 8);
    if (c.has_sigma) alloc("sigma", cells * 8, 8);
    for (const char* n : {"band_0", "band_1", "dead", "cls"}) alloc(n, cells, 1);
    // multigrid hierarchy and work vectors
    alloc("mg_w0", cells * mgT, mgT);
    alloc("mg_w1", cells * mgT, mgT);
    alloc("mg_diag0", cells * mgT, mgT);
    alloc("mg_live0", cells * mgT, mgT);
    for (int k = 1; k < L; ++k) {
      const int64_t n = cells_of(lv[k]);
      alloc("mg_coef" + std::to_string(k), 25 * n * mgT, mgT);
      alloc("mg_diag" + std::to_string(k), n * mgT, mgT);
      alloc("mg_live" + std::to_string(k), n * mgT, mgT);
    }
    const int64_t S = cells_of(lv[L - 1]);
    if (S > 2048) throw std::invalid_argument("coarsest level larger than 2048 cells");
    alloc("mg_inv", S * S * mgT, mgT);
    alloc("mg_null", S * mgT, mgT);
    for (int k = 0; k < L; ++k) {
      const int64_t n = static_cast<int64_t>(E) * cells_of(lv[k]);
      for (const char* t : {"mg_g", "mg_x", "mg_y"}) alloc(t + std::to_string(k), n * mgT, mgT);
    }
    // reductions
    const dim3 g0 = baseline::grid_of(lv[0], 1);
    nb0 = g0.x * g0.y;
    part = static_cast<double*>(alloc("_part", static_cast<size_t>(E) * 8 * std::max(nb0, 1024) * 8, 8));
    sums = static_cast<double*>(alloc("_sums", static_cast<size_t>(E) * 8 * 8, 8));
    step_sums = static_cast<double*>(alloc("_step_sums", static_cast<size_t>(E) * kSums * 8, 8));
    cg[0] = static_cast<CgState*>(alloc("_cg1", static_cast<size_t>(E) * sizeof(CgState), 8));
    cg[1] = static_cast<CgState*>(alloc("_cg2", static_cast<size_t>(E) * sizeof(CgState), 8));
    any = static_cast<int*>(alloc("_any", 16, 4));
    any_acc = static_cast<int*>(alloc("_any_acc", 16, 4));
    nbF = nb0;
    fpart = static_cast<double*>(alloc("_fpart", static_cast<size_t>(E) * kSums * nbF * 8, 8));
    alloc("bc_flux", static_cast<size_t>(c.env_bc ? E : 1) * 4 * 8, 8);
    if (c.env_bc) alloc("bc_speed", static_cast<size_t>(E) * 4 * 8, 8);
    counter = static_cast<int*>(alloc("_counter", 16, 4));
    CK(cudaMallocHost(&any_host, 16));
    grow_history(c.mov.kind != 0 ? 16384 : 1024);
    fused::allocate_plan(*this);
    if (c.mov.kind != 0) allocate_moving();
  }

  void allocate_moving() {
    const size_t env_f64 = static_cast<size_t>(E) * cells * 8;
    cg_mov = static_cast<CgState*>(alloc("_cg_mov", static_cast<size_t>(E) * kMovingIters * sizeof(CgState), 8));
    cg[0] = cg_mov + 0 * E;
    cg[1] = cg_mov + 4 * E;
    cg[2] = cg_mov + 1 * E;
    cg[3] = cg_mov + 2 * E;
    cg[4] = cg_mov + 3 * E;
    cg[5] = cg_mov + 5 * E;
    cg[6] = cg_mov + 6 * E;
    cg[7] = cg_mov + 7 * E;
    alloc("xc", static_cast<size_t>(E) * 2 * 8, 8);
    alloc("q", static_cast<size_t>(E) * 3 * 8, 8);
    alloc("q_prev", static_cast<size_t>(E) * 3 * 8, 8);
    alloc("alpha", static_cast<size_t>(E) * 8, 8);
    alloc("t", static_cast<size_t>(E) * 8, 8);
    mb = moving::layout_moving_bufs(E, nullptr);
    void* mb_raw = alloc("_moving_work", mb.bytes, 8);
    mb = moving::layout_moving_bufs(E, mb_raw);
    if (c.mov.kind == 1 || c.mov.kind == 2) {
      alloc("swimmer_s", static_cast<size_t>(c.mov.npoints) * 8, 8);
      alloc("swimmer_width", static_cast<size_t>(c.mov.npoints) * 8, 8);
      alloc("fluid_c", env_f64, 8);
      alloc("udef_0", env_f64, 8);
      alloc("udef_1", env_f64, 8);
      swim_desc.envs = E;
      swim_desc.npoints = c.mov.npoints;
      swim_desc.nvert = c.mov.nvert;
      swim_desc.head_tip = c.mov.head_tip;
      swim_desc.tail_tip = c.mov.tail_tip;
      swim_desc.win[0] = c.mov.window_w[0];
      swim_desc.win[1] = c.mov.window_w[1];
      swim_desc.eps = c.mov.eps;
      swim_desc.weak_link = c.mov.weak_link;
      swim_desc.link_sweeps = c.mov.link_sweeps;
      swim_desc.sigma = c.mov.sigma;
      swim_desc.full = 0;   // band mode: the step reads the fields only where band mode computes them
      lateral_gait.amplitude = c.mov.amplitude;
      lateral_gait.length = c.mov.length;
      lateral_gait.period = c.mov.period;
      lateral_gait.ramp_periods = c.mov.ramp_periods;
      lateral_gait.inextensible = c.mov.inextensible;
      curv_gait.a_head = c.mov.a_head;
      curv_gait.a_tail = c.mov.a_tail;
      curv_gait.length = c.mov.length;
      curv_gait.period = c.mov.period;
      curv_gait.ramp_periods = c.mov.ramp_periods;
      swim_work = fluidcraft::body2d::swimmer_layout(swim_desc, nullptr);
      void* sw_raw = alloc("_swimmer_work", swim_work.bytes, 8);
      swim_work = fluidcraft::body2d::swimmer_layout(swim_desc, sw_raw);
    } else if (c.mov.kind == 3) {
      circ_desc.envs = E;
      circ_desc.win[0] = c.mov.window_w[0];
      circ_desc.win[1] = c.mov.window_w[1];
      circ_desc.radius = c.mov.radius;
      circ_desc.eps = c.mov.eps;
      rigid_work = fluidcraft::body2d::rigid_layout(circ_desc, nullptr);
      void* rw_raw = alloc("_rigid_work", rigid_work.bytes, 8);
      rigid_work = fluidcraft::body2d::rigid_layout(circ_desc, rw_raw);
    }
    if (c.mov.has_walls) {
      for (const char* wn : {"wall_d0", "wall_d1", "wall_dc", "wall_n00", "wall_n01", "wall_n10",
                             "wall_n11", "wall_b0", "wall_b1"})
        alloc(wn, cells * 8, 8);
    }
    const size_t sp_n = fluidcraft::body2d::schur_part_doubles(c.mov.window_w, E);
    alloc("_schur_part", sp_n * 8, 8);
    for (int j = 0; j < 3; ++j) {
      const std::string js = std::to_string(j);
      alloc("ws_" + js + "0", env_f64, 8);
      alloc("ws_" + js + "1", env_f64, 8);
      alloc("inf_rhs_" + js, env_f64, 8);
      alloc("inf1_" + js, env_f64, 8);
      alloc("inf2_" + js, env_f64, 8);
      if (c.mov.inf_active) {
        alloc("inf1_prev_" + js, env_f64, 8);
        alloc("inf2_prev_" + js, env_f64, 8);
      }
    }
    if (c.mov.warm_pressure) {
      alloc("p1_prev", env_f64, 8);
      alloc("p1_prev2", env_f64, 8);
    }
    int fw[2] = {c.mov.window_w[0], c.mov.window_w[1]};
    int64_t max_mid = 0;
    for (int k = 1; k < L; ++k) {
      const std::string ks = std::to_string(k);
      gwin.coarsen[k - 1][0] = c.coarsen[k - 1][0];
      gwin.coarsen[k - 1][1] = c.coarsen[k - 1][1];
      const int cshape[2] = {lv[k].n0, lv[k].n1};
      const int fshape[2] = {lv[k - 1].n0, lv[k - 1].n1};
      for (int d = 0; d < 2; ++d) {
        const int cd = c.coarsen[k - 1][d];
        const int cwd = cd ? ((fw[d] + 1) / 2 + 2 * 3 + 1) : fw[d];
        if (cwd + 4 >= cshape[d] || c.mov.has_walls) {
          gwin.full_dir[k - 1][d] = 1;
          cw_lev[k][d] = cshape[d];
          if (d == 1) rw1_lev[k] = fshape[1];
        } else {
          gwin.full_dir[k - 1][d] = 0;
          cw_lev[k][d] = cwd;
          if (d == 1) rw1_lev[k] = cd ? (2 * cwd + 4) : cwd;
        }
      }
      fw[0] = cw_lev[k][0];
      fw[1] = cw_lev[k][1];
      max_mid = std::max<int64_t>(max_mid, 25 * static_cast<int64_t>(lv[k].n0) * lv[k - 1].n1);
      alloc("gcoef" + ks, 25 * cells_of(lv[k]) * 8, 8);
      alloc("ust_f64_" + ks, 25 * 8, 8);
      if (!bufs.count("mg_idiag" + ks)) alloc("mg_idiag" + ks, cells_of(lv[k]) * mgT, mgT);
      if (!bufs.count("mg_uni" + ks)) alloc("mg_uni" + ks, cells_of(lv[k]), 1);
      if (!bufs.count("mg_ust" + ks)) alloc("mg_ust" + ks, 25 * mgT, mgT);
    }
    alloc("_gmid", std::max<int64_t>(max_mid, 256) * 8, 8);
    const int64_t S = cells_of(lv[L - 1]);
    alloc("_dense_work", (3 * S * S + 3 * S) * 8, 8);
  }

  void grow_history(int want) {
    if (want <= cap) return;
    int n = std::max(want, 2 * cap);
    std::vector<double> h_old(static_cast<size_t>(cap) * E * kSums);
    std::vector<int> i_old(static_cast<size_t>(cap) * E * 2);
    std::vector<double> mh_old(c.mov.kind != 0 ? static_cast<size_t>(cap) * E * kMovingSums : 0);
    std::vector<int> mi_old(c.mov.kind != 0 ? static_cast<size_t>(cap) * E * kMovingIters : 0);
    if (cap) {
      CK(cudaStreamSynchronize(s));
      CK(cudaMemcpyAsync(h_old.data(), hist, h_old.size() * 8, cudaMemcpyDeviceToHost, s));
      CK(cudaMemcpyAsync(i_old.data(), hiter, i_old.size() * 4, cudaMemcpyDeviceToHost, s));
      if (c.mov.kind != 0 && mhist && miter) {
        CK(cudaMemcpyAsync(mh_old.data(), mhist, mh_old.size() * 8, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(mi_old.data(), miter, mi_old.size() * 4, cudaMemcpyDeviceToHost, s));
      }
      CK(cudaStreamSynchronize(s));
      cudaFree(bufs["_hist"].p);
      cudaFree(bufs["_hiter"].p);
      if (c.mov.kind != 0 && mhist && miter) {
        cudaFree(bufs["_mhist"].p);
        cudaFree(bufs["_miter"].p);
      }
    }
    hist = static_cast<double*>(alloc("_hist", static_cast<size_t>(n) * E * kSums * 8, 8));
    hiter = static_cast<int*>(alloc("_hiter", static_cast<size_t>(n) * E * 2 * 4, 4));
    if (c.mov.kind != 0) {
      mhist = static_cast<double*>(alloc("_mhist", static_cast<size_t>(n) * E * kMovingSums * 8, 8));
      miter = static_cast<int*>(alloc("_miter", static_cast<size_t>(n) * E * kMovingIters * 4, 4));
    }
    if (cap) {
      CK(cudaMemcpyAsync(hist, h_old.data(), h_old.size() * 8, cudaMemcpyHostToDevice, s));
      CK(cudaMemcpyAsync(hiter, i_old.data(), i_old.size() * 4, cudaMemcpyHostToDevice, s));
      if (c.mov.kind != 0 && mhist && miter) {
        CK(cudaMemcpyAsync(mhist, mh_old.data(), mh_old.size() * 8, cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(miter, mi_old.data(), mi_old.size() * 4, cudaMemcpyHostToDevice, s));
      }
      CK(cudaStreamSynchronize(s));
    }
    cap = n;
    drop_graph();  // the graph holds the old pointers
  }

  void drop_graph() {
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    exec = nullptr;
    graph = nullptr;
    for (int m = 0; m < 4; ++m) {
      if (exec_mov[m]) cudaGraphExecDestroy(exec_mov[m]);
      if (graph_mov[m]) cudaGraphDestroy(graph_mov[m]);
      exec_mov[m] = nullptr;
      graph_mov[m] = nullptr;
    }
  }

  // body_d[e] = body_amp[e] body_mode_d for every environment (Config::env_body).
  void apply_actuation() {
    if (!c.env_body) return;
    const dim3 grid(static_cast<unsigned>((cells + 255) / 256), static_cast<unsigned>(E));
    for (int d = 0; d < 2; ++d) {
      const std::string ds = std::to_string(d);
      baseline::scale_mode<<<grid, 256, 0, s>>>(cells, ptr("body_amp"), ptr("body_mode_" + ds), ptr("body_" + ds));
      CK(cudaGetLastError());
    }
    CK(cudaStreamSynchronize(s));
  }

  void refresh_geom() {
    geom.body_env = c.env_body;
    for (int d = 0; d < 2; ++d) {
      geom.mu0[d] = ptr("mu0_" + std::to_string(d));
      geom.body[d] = ptr("body_" + std::to_string(d));
      geom.band[d] = ptr<unsigned char>("band_" + std::to_string(d));
      geom.w[d] = ptr("w_" + std::to_string(d));
      geom.fw[d] = ptr("fw_" + std::to_string(d));
      geom.pd[d] = ptr("pd_" + std::to_string(d));
      for (int e = 0; e < 2; ++e) geom.mu1n[d][e] = ptr("mu1n_" + std::to_string(d) + std::to_string(e));
      for (int sd = 0; sd < 2; ++sd)
        for (int cp = 0; cp < 2; ++cp)
          bc.v[d][sd][cp] = ptr("bc_" + std::to_string(d) + "_" + std::to_string(sd) + "_" + std::to_string(cp));
    }
    geom.live = ptr("live");
    geom.dead = ptr<unsigned char>("dead");
    geom.cls = ptr<unsigned char>("cls");
    geom.sigma = c.has_sigma ? ptr("sigma") : nullptr;
    geom.oc = ptr("oc");
    static_cast<BcDev&>(bce) = bc;
    bce.env = c.env_bc;
    bce.vstride[0] = c.env_bc ? c.n[1] : 0;   // the lines of the 0-sides run along direction 1
    bce.vstride[1] = c.env_bc ? c.n[0] : 0;
    bce.speed_env = c.env_bc ? ptr("bc_speed") : nullptr;
    if (c.mov.kind != 0) {
      body_grid.n[0] = c.n[0];
      body_grid.n[1] = c.n[1];
      body_grid.ghost[0] = c.ghost[0];
      body_grid.ghost[1] = c.ghost[1];
      body_grid.periodic[0] = c.periodic[0];
      body_grid.periodic[1] = c.periodic[1];
      body_grid.h = c.h;
      for (int d = 0; d < 2; ++d) {
        const std::string ds = std::to_string(d);
        imm_dev.mu0[d] = ptr("mu0_" + ds);
        imm_dev.body[d] = ptr("body_" + ds);
        imm_dev.band[d] = ptr<uint8_t>("band_" + ds);
        imm_dev.w[d] = ptr("w_" + ds);
        imm_dev.udef[d] = ptr("udef_" + ds);
        imm_dev.face_weight[d] = nullptr;
        for (int e = 0; e < 2; ++e) imm_dev.mu1n[d][e] = ptr("mu1n_" + ds + std::to_string(e));
      }
      imm_dev.sigma = ptr("sigma");
      imm_dev.fluid_c = ptr("fluid_c");
      imm_dev.live = ptr("live");
      imm_dev.dead = ptr<uint8_t>("dead");
      if (c.mov.has_walls) {
        walls_dev.d[0] = ptr("wall_d0");
        walls_dev.d[1] = ptr("wall_d1");
        walls_dev.dc = ptr("wall_dc");
        walls_dev.n[0][0] = ptr("wall_n00");
        walls_dev.n[0][1] = ptr("wall_n01");
        walls_dev.n[1][0] = ptr("wall_n10");
        walls_dev.n[1][1] = ptr("wall_n11");
        walls_dev.b[0] = ptr("wall_b0");
        walls_dev.b[1] = ptr("wall_b1");
      }
    }
  }

  // ------------------------------------------------------------ helpers

  // per-kernel event timing of the fused path (profile(); never during capture)
  bool profiling_ = false;
  struct ProfEvent {
    std::string name;
    cudaEvent_t a, b;
  };
  std::vector<ProfEvent> prof_;

  // record mode (kernel_bench): launches are stored, not run, and replayed later in graphs
  bool recording_ = false;
  struct Rec {
    std::string name;
    std::function<void(cudaStream_t)> launch;
  };
  std::vector<Rec> rec_;

  template <typename... KArgs, typename... Args>
  void launch_kernel(const char* name, void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem,
                     cudaStream_t st, Args... args) {
    if (recording_) {
      rec_.push_back({name, [=](cudaStream_t s_) {
                        cudaLaunchConfig_t c_{};
                        c_.gridDim = grid;
                        c_.blockDim = block;
                        c_.dynamicSmemBytes = smem;
                        c_.stream = s_;
                        cudaLaunchKernelEx(&c_, kernel, static_cast<KArgs>(args)...);
                      }});
      return;
    }
    ProfEvent ev{};
    if (profiling_) {
      ev.name = name;
      CK(cudaEventCreate(&ev.a));
      CK(cudaEventCreate(&ev.b));
      CK(cudaEventRecord(ev.a, st));
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    // PDL only for code compiled for sm_90 or newer: elsewhere the kernels' waits are compiled out
    if (c.opt.pdl && ::fluidcraft::body2d::pdl_compiled(reinterpret_cast<const void*>(kernel))) {
      attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr[0].val.programmaticStreamSerializationAllowed = 1;
      cfg.attrs = attr;
      cfg.numAttrs = 1;
    }
    CK(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...));
    if (profiling_) {
      CK(cudaEventRecord(ev.b, st));
      prof_.push_back(ev);
    }
  }

  dim3 g0(int envs) const { return baseline::grid_of(lv[0], envs); }
  static dim3 blk() { return dim3(baseline::BX, baseline::BY, 1); }

  void finish(cudaStream_t st, int K, int nb, double* out) {
    LAUNCH((finish_sums), dim3(K, E), 256, 0, st, nb, part, out);
  }

  void scale(cudaStream_t st, double f, const double* a, double* b) {
    LAUNCH((baseline::scale), 512, 256, 0, st, static_cast<int64_t>(E) * cells, f, a, b);
  }

  // ------------------------------------------------------------ stages

  void stage(cudaStream_t st, int which) {
    const double two_h = 2.0 * c.h;
    double* u0 = ptr("u0"); double* u1 = ptr("u1");
    double* f0 = ptr("f0"); double* f1 = ptr("f1");
    double* v0 = ptr("v0"); double* v1 = ptr("v1");
    double* m0 = which == 0 ? ptr("m0") : ptr("a0");
    double* m1 = which == 0 ? ptr("m1") : ptr("a1");
    double* x = which == 0 ? ptr("phi1") : ptr("phi2");
    if (c.opt.fused) {
      throw std::logic_error("stage() is the baseline path");
    } else {
      // stage 1 predicts from u, stage 2 from v and also writes the Heun average w
      const double* va = which ? v0 : u0;
      const double* vb = which ? v1 : u1;
      double* wa = which ? ptr("wv0") : nullptr;
      double* wb = which ? ptr("wv1") : nullptr;
      if (env_any) {
        LAUNCH((baseline::predict<true>), g0(E), blk(), 0, st, lv[0], bce, c.bounded, mk, nu_env, c.dt, u0, u1, va, vb,
               f0, f1, wa, wb);
      } else {
        LAUNCH((baseline::predict<false>), g0(E), blk(), 0, st, lv[0], bc, c.bounded, mk, nu_env, c.dt, u0, u1, va, vb,
               f0, f1, wa, wb);
      }
      LAUNCH((baseline::mix), g0(E), blk(), 0, st, lv[0], geom, two_h, f0, f1, which ? v0 : nullptr,
                                         which ? v1 : nullptr, m0, m1);
      if (c.bounded && has_outflow)
        LAUNCH((baseline::outflow_correct), E, 256, pad_strip * 8, st, lv[0], bc, c.h, pad_strip, m0, m1);
      LAUNCH((baseline::divergence), g0(E), blk(), 0, st, lv[0], geom, c.bounded, c.h, m0, m1, ptr("rhs"));
    }
    // warm start: phi for stage 1, phi1 / 2 for stage 2
    if (which == 0) scale(st, 1.0, ptr("phi"), x);
    else scale(st, 0.5, ptr("phi1"), x);
    solve(st, which, x, m0, m1);
    double* out0 = which == 0 ? v0 : u0;
    double* out1 = which == 0 ? v1 : u1;
    if (c.opt.fused) {
      throw std::logic_error("stage() is the baseline path");
    } else {
      LAUNCH((baseline::project), g0(E), blk(), 0, st, lv[0], geom, c.h, m0, m1, x, out0, out1);
      if (which == 1 && c.bounded) {
        if (env_any) LAUNCH((baseline::fill<true>), g0(E), blk(), 0, st, lv[0], bce, u0, u1);
        else LAUNCH((baseline::fill<false>), g0(E), blk(), 0, st, lv[0], bc, u0, u1);
      }
      if (c.forces) {
        const double* wf0 = which == 0 ? f0 : ptr("wv0");
        const double* wf1 = which == 0 ? f1 : ptr("wv1");
        LAUNCH((baseline::force_sums), g0(E), blk(), 0, st, lv[0], geom, m0, m1, wf0, wf1, x, part);
        finish(st, 4, nb0, sums);
        copy_sums(st, which);
      }
    }
    if (which == 1) scale(st, 2.0, x, ptr("phi"));
  }

  // step_sums[e][4 which + k] = sums[e][k]
  void copy_sums(cudaStream_t st, int which) {
    LAUNCH((fused::copy_stage_sums), 1, 128, 0, st, E, which, sums, step_sums);
  }

  void step(cudaStream_t st) {
    if (c.mov.kind != 0) {
      step_moving(st, true, true);
      return;
    }
    if (c.opt.fused) {
      step_fused(st);
      return;
    }
    stage(st, 0);
    stage(st, 1);
    LAUNCH((baseline::record), 1, 128, 0, st, E, c.forces, step_sums, cg[0], cg[1], hist, hiter, counter, cap);
  }

  // ------------------------------------------------------------ moving body

  void init_hierarchy_moving(cudaStream_t st) {
    const double cdead = 4.0 / (c.h * c.h);
    const int nb = static_cast<int>((cells + 255) / 256);
    if (c.mg_f32)
      LAUNCH((moving::update_fine_full_kernel<float>), nb, 256, 0, st, lv[0], c.h, cdead, geom.w[0], geom.w[1],
             imm_dev.live, imm_dev.dead, ptr<uint8_t>("cls"), ptr<float>("mg_w0"), ptr<float>("mg_w1"),
             ptr<float>("mg_diag0"), ptr<float>("mg_live0"), static_cast<float*>(nullptr));
    else
      LAUNCH((moving::update_fine_full_kernel<double>), nb, 256, 0, st, lv[0], c.h, cdead, geom.w[0], geom.w[1],
             imm_dev.live, imm_dev.dead, ptr<uint8_t>("cls"), ptr<double>("mg_w0"), ptr<double>("mg_w1"),
             ptr<double>("mg_diag0"), ptr<double>("mg_live0"), static_cast<double*>(nullptr));
    moving::GalerkinWin fgw{};
    for (int k = 1; k < L; ++k) {
      fgw.coarsen[k - 1][0] = c.coarsen[k - 1][0];
      fgw.coarsen[k - 1][1] = c.coarsen[k - 1][1];
      fgw.full_dir[k - 1][0] = 1;
      fgw.full_dir[k - 1][1] = 1;
    }
    const int last_gal = (c.opt.tail && c.tail_level > 0) ? c.tail_level - 1 : L - 1;
    for (int k = 1; k <= last_gal; ++k) {
      const std::string ks = std::to_string(k);
      const int c0 = c.coarsen[k - 1][0], c1 = c.coarsen[k - 1][1];
      const int cw0 = lv[k].n0, cw1 = lv[k].n1, rw1 = lv[k - 1].n1;
      const int nb0_g = static_cast<int>((static_cast<int64_t>(cw0) * rw1 + 255) / 256);
      const int nb1_g = static_cast<int>((static_cast<int64_t>(cw0) * cw1 + 255) / 256);
      const double* gcoef_in = k == 1 ? nullptr : ptr("gcoef" + std::to_string(k - 1));
      if (k == 1)
        LAUNCH((moving::galerkin_pass0_kernel<true>), nb0_g, 256, 0, st, lv[k - 1], lv[k], k, c0, c1, c.periodic[0],
               cw0, rw1, fgw, static_cast<const int*>(nullptr), c.h, geom.w[0], geom.w[1], gcoef_in, ptr("_gmid"));
      else
        LAUNCH((moving::galerkin_pass0_kernel<false>), nb0_g, 256, 0, st, lv[k - 1], lv[k], k, c0, c1, c.periodic[0],
               cw0, rw1, fgw, static_cast<const int*>(nullptr), c.h, geom.w[0], geom.w[1], gcoef_in, ptr("_gmid"));
      if (c.mg_f32) {
        if (k == 1)
          LAUNCH((moving::galerkin_pass1_kernel<float, true>), nb1_g, 256, 0, st, lv[k - 1], lv[k], k, c0, c1,
                 c.periodic[0], c.periodic[1], cw0, cw1, rw1, fgw, static_cast<const int*>(nullptr),
                 static_cast<const int*>(nullptr), ptr("_gmid"), static_cast<const double*>(nullptr), ptr("gcoef" + ks),
                 ptr<float>("mg_coef" + ks), ptr<float>("mg_diag" + ks), ptr<float>("mg_live" + ks),
                 ptr<float>("mg_idiag" + ks), ptr<unsigned char>("mg_uni" + ks), static_cast<const float*>(nullptr));
        else
          LAUNCH((moving::galerkin_pass1_kernel<float, false>), nb1_g, 256, 0, st, lv[k - 1], lv[k], k, c0, c1,
                 c.periodic[0], c.periodic[1], cw0, cw1, rw1, fgw, static_cast<const int*>(nullptr),
                 static_cast<const int*>(nullptr), ptr("_gmid"), static_cast<const double*>(nullptr), ptr("gcoef" + ks),
                 ptr<float>("mg_coef" + ks), ptr<float>("mg_diag" + ks), ptr<float>("mg_live" + ks),
                 ptr<float>("mg_idiag" + ks), ptr<unsigned char>("mg_uni" + ks), static_cast<const float*>(nullptr));
        LAUNCH((moving::init_uniform_stencil_kernel<float>), std::max(1, nb1_g), 256, 0, st, cells_of(lv[k]),
               c.mov.has_walls, ptr("gcoef" + ks), ptr("ust_f64_" + ks), ptr<float>("mg_ust" + ks),
               ptr<unsigned char>("mg_uni" + ks));
      } else {
        if (k == 1)
          LAUNCH((moving::galerkin_pass1_kernel<double, true>), nb1_g, 256, 0, st, lv[k - 1], lv[k], k, c0, c1,
                 c.periodic[0], c.periodic[1], cw0, cw1, rw1, fgw, static_cast<const int*>(nullptr),
                 static_cast<const int*>(nullptr), ptr("_gmid"), static_cast<const double*>(nullptr), ptr("gcoef" + ks),
                 ptr<double>("mg_coef" + ks), ptr<double>("mg_diag" + ks), ptr<double>("mg_live" + ks),
                 ptr<double>("mg_idiag" + ks), ptr<unsigned char>("mg_uni" + ks), static_cast<const double*>(nullptr));
        else
          LAUNCH((moving::galerkin_pass1_kernel<double, false>), nb1_g, 256, 0, st, lv[k - 1], lv[k], k, c0, c1,
                 c.periodic[0], c.periodic[1], cw0, cw1, rw1, fgw, static_cast<const int*>(nullptr),
                 static_cast<const int*>(nullptr), ptr("_gmid"), static_cast<const double*>(nullptr), ptr("gcoef" + ks),
                 ptr<double>("mg_coef" + ks), ptr<double>("mg_diag" + ks), ptr<double>("mg_live" + ks),
                 ptr<double>("mg_idiag" + ks), ptr<unsigned char>("mg_uni" + ks), static_cast<const double*>(nullptr));
        LAUNCH((moving::init_uniform_stencil_kernel<double>), std::max(1, nb1_g), 256, 0, st, cells_of(lv[k]),
               c.mov.has_walls, ptr("gcoef" + ks), ptr("ust_f64_" + ks), ptr<double>("mg_ust" + ks),
               ptr<unsigned char>("mg_uni" + ks));
      }
    }
    if (!(c.opt.tail && c.tail_level > 0)) {
      const std::string ls = std::to_string(L - 1);
      if (c.mg_f32)
        LAUNCH((moving::deflated_inverse_kernel<float>), 1, 256, 0, st, lv[L - 1], ptr("gcoef" + ls), ptr("_dense_work"),
               ptr<float>("mg_inv"), ptr<float>("mg_null"));
      else
        LAUNCH((moving::deflated_inverse_kernel<double>), 1, 256, 0, st, lv[L - 1], ptr("gcoef" + ls), ptr("_dense_work"),
               ptr<double>("mg_inv"), ptr<double>("mg_null"));
    }
    if (c.opt.mg_fused && plan.ok && plan.explicit_levels >= 1) {
      const fused::LevelPlan& lp = plan.lv[0];
      const dim3 g2(lp.grid.x, lp.grid.y, 1);
      LAUNCH((fused::tile_uniform), g2, 256, 0, st, lp.pre, geom.cls, ptr<unsigned char>("_tile_uni_pre"));
      LAUNCH((fused::tile_uniform), g2, 256, 0, st, lp.post, geom.cls, ptr<unsigned char>("_tile_uni_post"));
    }
  }

  void reset_moving() {
    if (c.mov.kind == 0) return;
    CK(cudaStreamSynchronize(s));
    CK(cudaMemsetAsync(ptr("_moving_work"), 0, mb.bytes, s));
    CK(cudaMemsetAsync(ptr("_cg_mov"), 0, static_cast<size_t>(E) * kMovingIters * sizeof(CgState), s));
    step_k_host = 0;
    if (c.mov.kind == 1 || c.mov.kind == 2) {
      CK(fluidcraft::body2d::swimmer_reset(swim_desc, swim_work, s));
      CK(fluidcraft::body2d::fill_far(body_grid, E, imm_dev, s));
    } else if (c.mov.kind == 3) {
      CK(fluidcraft::body2d::rigid_reset(circ_desc, rigid_work, s));
      CK(fluidcraft::body2d::fill_far_walls(body_grid, E, c.mov.eps, walls_dev, imm_dev, s));
    }
    init_hierarchy_moving(s);
    const size_t env_f64 = static_cast<size_t>(E) * cells * 8;
    for (int j = 0; j < 3; ++j) {
      const std::string js = std::to_string(j);
      CK(cudaMemsetAsync(ptr("ws_" + js + "0"), 0, env_f64, s));
      CK(cudaMemsetAsync(ptr("ws_" + js + "1"), 0, env_f64, s));
      CK(cudaMemsetAsync(ptr("inf_rhs_" + js), 0, env_f64, s));
      CK(cudaMemsetAsync(ptr("inf1_" + js), 0, env_f64, s));
      CK(cudaMemsetAsync(ptr("inf2_" + js), 0, env_f64, s));
      if (c.mov.inf_active) {
        CK(cudaMemsetAsync(ptr("inf1_prev_" + js), 0, env_f64, s));
        CK(cudaMemsetAsync(ptr("inf2_prev_" + js), 0, env_f64, s));
      }
    }
    if (c.mov.warm_pressure) {
      CK(cudaMemsetAsync(ptr("p1_prev"), 0, env_f64, s));
      CK(cudaMemsetAsync(ptr("p1_prev2"), 0, env_f64, s));
    }
    for (const char* n : {"r", "p", "ap", "z", "zn", "phi1", "phi2"})
      CK(cudaMemsetAsync(ptr(n), 0, env_f64, s));
    CK(cudaStreamSynchronize(s));
  }

  void update_hierarchy_moving(cudaStream_t st) {
    const int* w_start = (c.mov.kind == 3) ? rigid_work.start : swim_work.start;
    const int* w_valid = (c.mov.kind == 3) ? rigid_work.valid : swim_work.valid;
    const bool full_fine = c.mov.has_walls ||
                           (c.mov.window_w[0] >= lv[0].n0 && c.mov.window_w[1] >= lv[0].n1);
    const double cdead = 4.0 / (c.h * c.h);
    if (full_fine) {
      const int nb = static_cast<int>((cells + 255) / 256);
      if (c.mg_f32)
        LAUNCH((moving::update_fine_full_kernel<float>), nb, 256, 0, st, lv[0], c.h, cdead, geom.w[0], geom.w[1],
               imm_dev.live, imm_dev.dead, ptr<uint8_t>("cls"), ptr<float>("mg_w0"), ptr<float>("mg_w1"),
               ptr<float>("mg_diag0"), ptr<float>("mg_live0"), static_cast<float*>(nullptr));
      else
        LAUNCH((moving::update_fine_full_kernel<double>), nb, 256, 0, st, lv[0], c.h, cdead, geom.w[0], geom.w[1],
               imm_dev.live, imm_dev.dead, ptr<uint8_t>("cls"), ptr<double>("mg_w0"), ptr<double>("mg_w1"),
               ptr<double>("mg_diag0"), ptr<double>("mg_live0"), static_cast<double*>(nullptr));
    } else {
      const int64_t pw = static_cast<int64_t>(c.mov.window_w[0] + 2) * (c.mov.window_w[1] + 2);
      const int nb = static_cast<int>((pw + 255) / 256);
      if (c.mg_f32)
        LAUNCH((moving::update_fine_window_kernel<float>), nb, 256, 0, st, lv[0], c.periodic[0], c.periodic[1],
               w_start, w_valid, c.mov.window_w[0], c.mov.window_w[1], c.h, cdead, geom.w[0], geom.w[1],
               imm_dev.live, imm_dev.dead, ptr<uint8_t>("cls"), ptr<float>("mg_w0"), ptr<float>("mg_w1"),
               ptr<float>("mg_diag0"), ptr<float>("mg_live0"), static_cast<float*>(nullptr));
      else
        LAUNCH((moving::update_fine_window_kernel<double>), nb, 256, 0, st, lv[0], c.periodic[0], c.periodic[1],
               w_start, w_valid, c.mov.window_w[0], c.mov.window_w[1], c.h, cdead, geom.w[0], geom.w[1],
               imm_dev.live, imm_dev.dead, ptr<uint8_t>("cls"), ptr<double>("mg_w0"), ptr<double>("mg_w1"),
               ptr<double>("mg_diag0"), ptr<double>("mg_live0"), static_cast<double*>(nullptr));
    }
    if (c.opt.mg_fused && plan.ok && plan.explicit_levels >= 1) {
      const fused::LevelPlan& lp = plan.lv[0];
      const dim3 g2(lp.grid.x, lp.grid.y, 1);
      LAUNCH((fused::tile_uniform), g2, 256, 0, st, lp.pre, geom.cls, ptr<unsigned char>("_tile_uni_pre"));
      LAUNCH((fused::tile_uniform), g2, 256, 0, st, lp.post, geom.cls, ptr<unsigned char>("_tile_uni_post"));
    }
    const int last_gal = (c.opt.tail && c.tail_level > 0) ? c.tail_level - 1 : L - 1;
    for (int k = 1; k <= last_gal; ++k) {
      const std::string ks = std::to_string(k);
      const int c0 = c.coarsen[k - 1][0], c1 = c.coarsen[k - 1][1];
      const int cw0 = cw_lev[k][0], cw1 = cw_lev[k][1], rw1 = rw1_lev[k];
      const int nb0_g = static_cast<int>((static_cast<int64_t>(cw0) * rw1 + 255) / 256);
      const int nb1_g = static_cast<int>((static_cast<int64_t>(cw0) * cw1 + 255) / 256);
      const double* gcoef_in = k == 1 ? nullptr : ptr("gcoef" + std::to_string(k - 1));
      if (k == 1)
        LAUNCH((moving::galerkin_pass0_kernel<true>), nb0_g, 256, 0, st, lv[k - 1], lv[k], k, c0, c1, c.periodic[0],
               cw0, rw1, gwin, w_start, c.h, geom.w[0], geom.w[1], gcoef_in, ptr("_gmid"));
      else
        LAUNCH((moving::galerkin_pass0_kernel<false>), nb0_g, 256, 0, st, lv[k - 1], lv[k], k, c0, c1, c.periodic[0],
               cw0, rw1, gwin, w_start, c.h, geom.w[0], geom.w[1], gcoef_in, ptr("_gmid"));
      double* gcoef_out = (k == last_gal && c.opt.tail && c.tail_level > 0) ? nullptr : ptr("gcoef" + ks);
      if (c.mg_f32) {
        const float* ust_p = c.mov.has_walls ? nullptr : ptr<float>("mg_ust" + ks);
        if (k == 1)
          LAUNCH((moving::galerkin_pass1_kernel<float, true>), nb1_g, 256, 0, st, lv[k - 1], lv[k], k, c0, c1,
                 c.periodic[0], c.periodic[1], cw0, cw1, rw1, gwin, w_start, w_valid, ptr("_gmid"),
                 ptr("ust_f64_" + ks), gcoef_out, ptr<float>("mg_coef" + ks), ptr<float>("mg_diag" + ks),
                 ptr<float>("mg_live" + ks), ptr<float>("mg_idiag" + ks), ptr<unsigned char>("mg_uni" + ks), ust_p);
        else
          LAUNCH((moving::galerkin_pass1_kernel<float, false>), nb1_g, 256, 0, st, lv[k - 1], lv[k], k, c0, c1,
                 c.periodic[0], c.periodic[1], cw0, cw1, rw1, gwin, w_start, w_valid, ptr("_gmid"),
                 ptr("ust_f64_" + ks), gcoef_out, ptr<float>("mg_coef" + ks), ptr<float>("mg_diag" + ks),
                 ptr<float>("mg_live" + ks), ptr<float>("mg_idiag" + ks), ptr<unsigned char>("mg_uni" + ks), ust_p);
      } else {
        const double* ust_p = c.mov.has_walls ? nullptr : ptr<double>("mg_ust" + ks);
        if (k == 1)
          LAUNCH((moving::galerkin_pass1_kernel<double, true>), nb1_g, 256, 0, st, lv[k - 1], lv[k], k, c0, c1,
                 c.periodic[0], c.periodic[1], cw0, cw1, rw1, gwin, w_start, w_valid, ptr("_gmid"),
                 ptr("ust_f64_" + ks), gcoef_out, ptr<double>("mg_coef" + ks), ptr<double>("mg_diag" + ks),
                 ptr<double>("mg_live" + ks), ptr<double>("mg_idiag" + ks), ptr<unsigned char>("mg_uni" + ks), ust_p);
        else
          LAUNCH((moving::galerkin_pass1_kernel<double, false>), nb1_g, 256, 0, st, lv[k - 1], lv[k], k, c0, c1,
                 c.periodic[0], c.periodic[1], cw0, cw1, rw1, gwin, w_start, w_valid, ptr("_gmid"),
                 ptr("ust_f64_" + ks), gcoef_out, ptr<double>("mg_coef" + ks), ptr<double>("mg_diag" + ks),
                 ptr<double>("mg_live" + ks), ptr<double>("mg_idiag" + ks), ptr<unsigned char>("mg_uni" + ks), ust_p);
      }
    }
    if (!(c.opt.tail && c.tail_level > 0)) {
      const std::string ls = std::to_string(L - 1);
      if (c.mg_f32)
        LAUNCH((moving::deflated_inverse_kernel<float>), 1, 256, 0, st, lv[L - 1], ptr("gcoef" + ls),
               ptr("_dense_work"), ptr<float>("mg_inv"), ptr<float>("mg_null"));
      else
        LAUNCH((moving::deflated_inverse_kernel<double>), 1, 256, 0, st, lv[L - 1], ptr("gcoef" + ls),
               ptr("_dense_work"), ptr<double>("mg_inv"), ptr<double>("mg_null"));
    }
  }

  void stage_moving(cudaStream_t st, int stage_idx, bool solve_inf) {
    const double* w_coef = (c.mov.kind == 3) ? rigid_work.coef : swim_work.coef;
    if (stage_idx == 0) {
      LAUNCH((moving::pre_stage1_kernel), 1, 32, 0, st, E, c.mov.inf_predict, ptr("q"), ptr("q_prev"), mb);
      if (c.mov.kind == 1)
        CK(fluidcraft::body2d::swimmer_shape_lateral(body_grid, swim_desc, lateral_gait, ptr("swimmer_s"), ptr("swimmer_width"),
                                              ptr("xc"), ptr("alpha"), ptr("t"), mb.v_star, swim_work, imm_dev, st));
      else if (c.mov.kind == 2)
        CK(fluidcraft::body2d::swimmer_shape_curvature(body_grid, swim_desc, curv_gait, ptr("swimmer_s"),
                                                 ptr("swimmer_width"), ptr("xc"), ptr("alpha"), ptr("t"), mb.v_star,
                                                 swim_work, imm_dev, st));
      else if (c.mov.kind == 3)
        CK(fluidcraft::body2d::rigid_shape(body_grid, circ_desc, walls_dev, ptr("xc"), mb.v_star, rigid_work, imm_dev, st));
      LAUNCH((moving::save_stage1_shape_kernel), 1, 32, 0, st, E, c.mov.deforming, w_coef, mb);
    } else {
      LAUNCH((moving::pre_stage2_kernel), 1, 32, 0, st, E, c.mov.deforming, c.dt, ptr("xc"), ptr("alpha"), ptr("t"),
             mb);
      if (c.mov.kind == 1)
        CK(fluidcraft::body2d::swimmer_shape_lateral(body_grid, swim_desc, lateral_gait, ptr("swimmer_s"), ptr("swimmer_width"),
                                              mb.xc1, mb.alpha1, mb.t1, mb.v_star, swim_work, imm_dev, st));
      else if (c.mov.kind == 2)
        CK(fluidcraft::body2d::swimmer_shape_curvature(body_grid, swim_desc, curv_gait, ptr("swimmer_s"),
                                                 ptr("swimmer_width"), mb.xc1, mb.alpha1, mb.t1, mb.v_star, swim_work,
                                                 imm_dev, st));
      else if (c.mov.kind == 3)
        CK(fluidcraft::body2d::rigid_shape(body_grid, circ_desc, walls_dev, mb.xc1, mb.v_star, rigid_work, imm_dev, st));
    }
    update_hierarchy_moving(st);

    const int* w_start = (c.mov.kind == 3) ? rigid_work.start : swim_work.start;
    double* m0 = stage_idx == 0 ? ptr("m0") : ptr("a0");
    double* m1 = stage_idx == 0 ? ptr("m1") : ptr("a1");
    double* fref0 = stage_idx == 0 ? ptr("f0") : ptr("wv0");
    double* fref1 = stage_idx == 0 ? ptr("f1") : ptr("wv1");
    double* phi_stage = (stage_idx == 0 && !c.mov.warm_pressure) ? ptr("phi") : ptr("phi2");
    const bool win_compat = false;
    double* p_warm_mix = (win_compat && c.mov.warm_pressure) ? phi_stage : nullptr;
    if (stage_idx == 0)
      LAUNCH((moving::stage_mix_moving<1>), g0(E), blk(), 0, st, lv[0], bc, geom, c.bounded, c.mov.has_walls, mk, c.dt,
             2.0 * c.h, w_start, c.mov.window_w[0], c.mov.window_w[1], ptr("u0"), ptr("u1"), nullptr, nullptr, m0, m1,
             fref0, fref1, c.mov.warm_pressure, mb.step_k, ptr("phi"), ptr("phi1"), ptr("p1_prev"), ptr("p1_prev2"),
             p_warm_mix);
    else
      LAUNCH((moving::stage_mix_moving<2>), g0(E), blk(), 0, st, lv[0], bc, geom, c.bounded, c.mov.has_walls, mk, c.dt,
             2.0 * c.h, w_start, c.mov.window_w[0], c.mov.window_w[1], ptr("u0"), ptr("u1"), ptr("v0"), ptr("v1"), m0,
             m1, fref0, fref1, c.mov.warm_pressure, mb.step_k, ptr("phi"), ptr("phi1"), ptr("p1_prev"), ptr("p1_prev2"),
             p_warm_mix);
    if (c.bounded && has_outflow)
      LAUNCH((fused::outflow_strip), E, 256, pad_strip * 8, st, lv[0], bc, c.env_bc, c.h, ptr("bc_flux"), pad_strip, m0, m1);

    if (c.mov.compat) {
      if (win_compat) {
        const int64_t W = static_cast<int64_t>(c.mov.window_w[0]) * c.mov.window_w[1];
        const int nb_w = static_cast<int>((W + 255) / 256);
        LAUNCH((moving::window_compat_kernel), dim3(nb_w, E, 1), 256, 0, st, lv[0], geom, w_start, c.mov.window_w[0],
               c.mov.window_w[1], ptr("fluid_c"), c.h, m0, m1, part);
        LAUNCH((moving::compat_reduce_kernel), 1, 256, 0, st, E, nb_w, stage_idx, c.h * c.h,
               static_cast<double>(cells), part, mb);
      } else {
        double* p_warm_out = (c.opt.fused && c.mov.warm_pressure) ? phi_stage : nullptr;
        LAUNCH((moving::divergence_compat_kernel), g0(E), blk(), 0, st, lv[0], geom, c.mov.has_walls, c.periodic[0],
               c.periodic[1], w_start, c.mov.window_w[0], c.mov.window_w[1], ptr("fluid_c"), c.h, m0, m1, ptr("rhs"),
               part, stage_idx, c.mov.warm_pressure, mb.step_k, ptr("phi"), ptr("phi1"), ptr("p1_prev"), ptr("p1_prev2"),
               p_warm_out);
        LAUNCH((moving::compat_reduce_kernel), 1, 256, 0, st, E, nb0, stage_idx, c.h * c.h, 0.0, part, mb);
        if (!c.opt.fused)
          LAUNCH((moving::compat_apply_kernel), g0(E), blk(), 0, st, lv[0], geom, ptr("fluid_c"), stage_idx, mb,
                 ptr("rhs"));
      }
    } else if (!c.opt.fused) {
      LAUNCH((baseline::divergence), g0(E), blk(), 0, st, lv[0], geom, c.bounded, c.h, m0, m1, ptr("rhs"));
    }

    if (c.mov.warm_pressure && !(c.mov.compat && c.opt.fused)) {
      if (stage_idx == 0)
        LAUNCH((moving::warm_pressure_stage1_kernel), 512, 256, 0, st, static_cast<int64_t>(E) * cells,
               c.mov.warm_pressure, mb.step_k, ptr("phi"), ptr("p1_prev"), ptr("p1_prev2"), phi_stage);
      else
        LAUNCH((moving::warm_pressure_stage2_kernel), 512, 256, 0, st, static_cast<int64_t>(E) * cells,
               c.mov.warm_pressure, mb.step_k, ptr("phi"), ptr("phi1"), ptr("p1_prev"), ptr("p1_prev2"), phi_stage);
    }
    solve(st, stage_idx, phi_stage, m0, m1, c.mov.compat ? ptr("rhs") : nullptr, c.tol);

    const double* xc_stage = stage_idx == 0 ? ptr("xc") : mb.xc1;
    fluidcraft::body2d::BodyWindow bw =
        (c.mov.kind == 3) ? fluidcraft::body2d::rigid_window(circ_desc, rigid_work, xc_stage, ptr("_schur_part"))
                          : fluidcraft::body2d::swimmer_window(swim_desc, swim_work, xc_stage, ptr("_schur_part"));
    const double stage_coef = stage_idx == 0 ? 1.0 : 0.5;
    const bool need_inf_rhs = !c.opt.fused || solve_inf || c.mov.inf_cycles > 0;
    double* ws_ptrs[3][2];
    double* rhs_ptrs[3];
    double* inf_ptrs[3];
    for (int j = 0; j < 3; ++j) {
      const std::string js = std::to_string(j);
      ws_ptrs[j][0] = ptr("ws_" + js + "0");
      ws_ptrs[j][1] = ptr("ws_" + js + "1");
      rhs_ptrs[j] = need_inf_rhs ? ptr("inf_rhs_" + js) : nullptr;
      inf_ptrs[j] = ptr((stage_idx == 0 ? "inf1_" : "inf2_") + js);
    }
    const double* mu0_c[2] = {geom.mu0[0], geom.mu0[1]};
    const double* mu1n_c[2][2] = {{geom.mu1n[0][0], geom.mu1n[0][1]}, {geom.mu1n[1][0], geom.mu1n[1][1]}};
    CK(fluidcraft::body2d::influence(body_grid, bw, mu0_c, mu1n_c, stage_coef, ws_ptrs, rhs_ptrs, st));

    const int64_t n_env = static_cast<int64_t>(E) * cells;
    const bool fast_inf_warm = (c.mov.inf_active ? c.mov.inf_warm : c.mov.warm_inf) && !c.mov.inf_extrap;
    double pk_scale = 1.0;
    const double* pk_ptrs[3] = {inf_ptrs[0], inf_ptrs[1], inf_ptrs[2]};

    if (fast_inf_warm && stage_idx == 1 && !solve_inf && c.mov.inf_cycles == 0) {
      const int64_t pw = static_cast<int64_t>(c.mov.window_w[0] + 2) * (c.mov.window_w[1] + 2);
      const dim3 g_win(static_cast<unsigned>((pw + 255) / 256), static_cast<unsigned>(E), 1);
      LAUNCH((moving::scale_window_inf3_kernel), g_win, 256, 0, st, lv[0], w_start, c.mov.window_w[0],
             c.mov.window_w[1], ptr("inf1_0"), ptr("inf1_1"), ptr("inf1_2"), ptr("inf2_0"), ptr("inf2_1"),
             ptr("inf2_2"), cg[5], cg[6], cg[7], E);
      pk_ptrs[0] = ptr("inf1_0");
      pk_ptrs[1] = ptr("inf1_1");
      pk_ptrs[2] = ptr("inf1_2");
      pk_scale = 0.5;
    } else if (fast_inf_warm) {
      for (int j = 0; j < 3; ++j) {
        const std::string js = std::to_string(j);
        const int cg_slot = (stage_idx == 0 ? 2 : 5) + j;
        if (stage_idx == 0) {
          if (solve_inf) {
            const double tol_j = c.mov.inf_tol;
            solve(st, cg_slot, inf_ptrs[j], nullptr, nullptr, rhs_ptrs[j], tol_j);
          } else if (c.mov.inf_cycles == 0) {
            LAUNCH((moving::clear_cg_k_kernel), 1, 32, 0, st, cg[cg_slot], E);
          } else {
            for (int cyc = 0; cyc < c.mov.inf_cycles; ++cyc) {
              LAUNCH((moving::inf_residual_kernel), g0(E), blk(), 0, st, lv[0], geom, c.mov.has_walls, c.periodic[0],
                     c.periodic[1], w_start, c.mov.window_w[0], c.mov.window_w[1], c.h, 4.0 / (c.h * c.h), 1.0,
                     rhs_ptrs[j], inf_ptrs[j], ptr("r"), cyc == 0 ? cg[cg_slot] : nullptr, E);
              if (fused_mg()) {
                cg_active = cg[cg_slot];
                if (c.mg_f32) fused::vcycle_cg<float>(*this, st, inf_ptrs[j], -1, inf_ptrs[j], nullptr);
                else fused::vcycle_cg<double>(*this, st, inf_ptrs[j], -1, inf_ptrs[j], nullptr);
              } else {
                precondition(st, ptr("r"), ptr("zn"));
                LAUNCH((moving::add_vec_kernel), 512, 256, 0, st, n_env, ptr("zn"), inf_ptrs[j],
                       static_cast<CgState*>(nullptr), E);
              }
            }
          }
        } else {
          if (solve_inf) {
            scale(st, 0.5, ptr("inf1_" + js), inf_ptrs[j]);
            const double tol_j = c.mov.inf_tol;
            solve(st, cg_slot, inf_ptrs[j], nullptr, nullptr, rhs_ptrs[j], tol_j);
            scale(st, 2.0, inf_ptrs[j], ptr("inf1_" + js));
          } else {
            for (int cyc = 0; cyc < c.mov.inf_cycles; ++cyc) {
              const double sx = (cyc == 0) ? 0.5 : 1.0;
              const double* xin = (cyc == 0) ? ptr("inf1_" + js) : inf_ptrs[j];
              const bool last_cyc = (cyc == c.mov.inf_cycles - 1);
              LAUNCH((moving::inf_residual_kernel), g0(E), blk(), 0, st, lv[0], geom, c.mov.has_walls, c.periodic[0],
                     c.periodic[1], w_start, c.mov.window_w[0], c.mov.window_w[1], c.h, 4.0 / (c.h * c.h), sx,
                     rhs_ptrs[j], xin, ptr("r"), cyc == 0 ? cg[cg_slot] : nullptr, E);
              if (fused_mg()) {
                cg_active = cg[cg_slot];
                const int mode_cg = (cyc == 0 && last_cyc) ? -2 : -1;
                double* x_warm = (cyc == 0 && last_cyc) ? ptr("inf1_" + js) : nullptr;
                if (!last_cyc && cyc == 0) scale(st, 0.5, ptr("inf1_" + js), inf_ptrs[j]);
                const double* xin_vc = (cyc == 0 && last_cyc) ? ptr("inf1_" + js) : inf_ptrs[j];
                if (c.mg_f32) fused::vcycle_cg<float>(*this, st, inf_ptrs[j], mode_cg, xin_vc, x_warm);
                else fused::vcycle_cg<double>(*this, st, inf_ptrs[j], mode_cg, xin_vc, x_warm);
                if (last_cyc && cyc > 0) scale(st, 2.0, inf_ptrs[j], ptr("inf1_" + js));
              } else {
                if (cyc == 0) scale(st, 0.5, ptr("inf1_" + js), inf_ptrs[j]);
                precondition(st, ptr("r"), ptr("zn"));
                LAUNCH((moving::add_vec_kernel), 512, 256, 0, st, n_env, ptr("zn"), inf_ptrs[j],
                       static_cast<CgState*>(nullptr), E);
                if (last_cyc) scale(st, 2.0, inf_ptrs[j], ptr("inf1_" + js));
              }
            }
          }
        }
      }
    } else {
      for (int j = 0; j < 3; ++j) {
        const std::string js = std::to_string(j);
        const int cg_slot = (stage_idx == 0 ? 2 : 5) + j;
        if (!c.mov.inf_active) {
          if (c.mov.warm_inf) {
            if (stage_idx == 0) scale(st, 2.0, ptr("inf2_" + js), inf_ptrs[j]);
            else scale(st, 0.5, ptr("inf1_" + js), inf_ptrs[j]);
          } else {
            LAUNCH((baseline::zero<double>), 256, 256, 0, st, n_env, inf_ptrs[j]);
          }
        } else {
          if (!c.mov.inf_warm) {
            LAUNCH((baseline::zero<double>), 256, 256, 0, st, n_env, inf_ptrs[j]);
          } else if (stage_idx == 0) {
            scale(st, 1.0, ptr("inf2_prev_" + js), inf_ptrs[j]);
          } else if (!solve_inf && c.mov.inf_extrap) {
            LAUNCH((moving::warm_inf_stage2_kernel), 512, 256, 0, st, n_env, ptr("inf1_" + js),
                   ptr("inf1_prev_" + js), ptr("inf2_prev_" + js), inf_ptrs[j]);
          } else {
            scale(st, 0.5, ptr("inf1_" + js), inf_ptrs[j]);
          }
        }
        if (solve_inf) {
          const double tol_j = c.mov.inf_tol;
          solve(st, cg_slot, inf_ptrs[j], nullptr, nullptr, rhs_ptrs[j], tol_j);
        } else {
          LAUNCH((moving::clear_cg_k_kernel), 1, 32, 0, st, cg[cg_slot], E);
          for (int cyc = 0; cyc < c.mov.inf_cycles; ++cyc) {
            LAUNCH((baseline::cg_init), g0(E), blk(), 0, st, lv[0], geom, c.h, 4.0 / (c.h * c.h), rhs_ptrs[j], inf_ptrs[j],
                   ptr("r"), part);
            if (fused_mg()) {
              cg_active = cg[cg_slot];
              if (c.mg_f32) fused::vcycle_cg<float>(*this, st, inf_ptrs[j], 0);
              else fused::vcycle_cg<double>(*this, st, inf_ptrs[j], 0);
              LAUNCH((moving::add_vec_kernel), 512, 256, 0, st, n_env, ptr("z"), inf_ptrs[j],
                     static_cast<CgState*>(nullptr), E);
            } else {
              precondition(st, ptr("r"), ptr("zn"));
              LAUNCH((moving::add_vec_kernel), 512, 256, 0, st, n_env, ptr("zn"), inf_ptrs[j],
                     static_cast<CgState*>(nullptr), E);
            }
          }
        }
        if (stage_idx == 1 && c.mov.inf_active) {
          LAUNCH((moving::save_inf_warm_kernel), 512, 256, 0, st, n_env, ptr("inf1_" + js), ptr("inf2_" + js),
                 ptr("inf1_prev_" + js), ptr("inf2_prev_" + js));
        }
      }
    }

    fluidcraft::body2d::SchurFields sf{};
    sf.mixed[0] = m0;
    sf.mixed[1] = m1;
    sf.fref[0] = fref0;
    sf.fref[1] = fref1;
    for (int j = 0; j < 3; ++j) {
      sf.ws[j][0] = ws_ptrs[j][0];
      sf.ws[j][1] = ws_ptrs[j][1];
    }
    sf.phi[0] = phi_stage;
    sf.phi[1] = inf_ptrs[0];
    sf.phi[2] = inf_ptrs[1];
    sf.phi[3] = inf_ptrs[2];
    sf.phi_stride = 1;
    sf.mu0[0] = geom.mu0[0];
    sf.mu0[1] = geom.mu0[1];
    fluidcraft::body2d::SchurParams sp{};
    sp.s = c.mov.density_ratio;
    sp.dt = c.dt;
    sp.coef = stage_coef;
    sp.force[0] = c.mov.force[0];
    sp.force[1] = c.mov.force[1];
    sp.force[2] = c.mov.force[2];
    sp.deforming = c.mov.deforming;
    fluidcraft::body2d::SchurState sst{};
    sst.mass = w_coef + 3;
    sst.mass_n = mb.mass_n;
    sst.q_base = mb.q_base;
    sst.v_star = mb.v_star;
    sst.q_n = mb.q_n;
    sst.q_half = mb.q_half;
    sst.imp = stage_idx == 0 ? mb.imp1 : mb.imp2;
    sst.d_imp = stage_idx == 0 ? mb.d_imp1 : mb.d_imp2;
    sst.dv = stage_idx == 0 ? mb.dv1 : mb.dv2;
    sst.v_new = stage_idx == 0 ? mb.q1 : mb.v2;
    sst.imp_new = stage_idx == 0 ? mb.imp1_new : mb.imp2_new;
    sst.mass_stride = 15;
    CK(fluidcraft::body2d::impulse_schur(body_grid, bw, sf, sp, sst, st));

    double* out0 = stage_idx == 0 ? ptr("v0") : ptr("u0");
    double* out1 = stage_idx == 0 ? ptr("v1") : ptr("u1");
    double* phi_out = stage_idx == 0 ? ptr("phi1") : ptr("phi");
    double* save_phi2 = (stage_idx == 0 && !c.mov.warm_pressure) ? ptr("phi2") : nullptr;
    const double scale_phi = stage_idx == 0 ? 1.0 : 2.0;
    LAUNCH((moving::project_schur_kernel), g0(E), blk(), 0, st, lv[0], geom, c.mov.has_walls, c.periodic[0],
           c.periodic[1], 1.0 / c.h, w_start, c.mov.window_w[0], c.mov.window_w[1], m0, m1, phi_stage, pk_ptrs[0],
           pk_ptrs[1], pk_ptrs[2], pk_scale, ws_ptrs[0][0], ws_ptrs[0][1], ws_ptrs[1][0], ws_ptrs[1][1],
           ws_ptrs[2][0], ws_ptrs[2][1], sst.dv, scale_phi, out0, out1, phi_out, save_phi2);
    if (c.bounded) {
      if (env_any) LAUNCH((baseline::fill<true>), g0(E), blk(), 0, st, lv[0], bce, out0, out1);
      else LAUNCH((baseline::fill<false>), g0(E), blk(), 0, st, lv[0], bc, out0, out1);
    }
  }

  void step_moving(cudaStream_t st, bool solve1, bool solve2) {
    if (c.mov.fringe_on[0] || c.mov.fringe_on[1]) {   // the following window: damp the velocity before the step
      moving::FringeDev F{};
      for (int e = 0; e < 2; ++e) {
        F.on[e] = c.mov.fringe_on[e];
        F.ahead[e] = c.mov.fringe_ahead[e];
        F.half[e] = c.mov.fringe_half[e];
        F.per[e] = c.mov.fringe_per[e];
      }
      F.rate = c.mov.fringe_rate;
      F.reset = c.mov.fringe_reset;
      LAUNCH((moving::fringe_kernel), g0(E), blk(), 0, st, lv[0], c.h, F, ptr("xc"), ptr("u0"), ptr("u1"));
    }
    stage_moving(st, 0, solve1);
    stage_moving(st, 1, solve2);
    const double* w_coef = (c.mov.kind == 3) ? rigid_work.coef : swim_work.coef;
    LAUNCH((moving::post_step_kernel), 1, 32, 0, st, E, c.mov.deforming, c.dt, w_coef, ptr("xc"), ptr("q"),
           ptr("q_prev"), ptr("alpha"), ptr("t"), mb, cg_mov, hist, hiter, mhist, miter, counter, cap);
  }

  // The fused stage kernels (fused.cuh): predictor and mixing, the outflow strip, the
  // divergence folded into the CG start, projection with the fill, one record kernel.
  void step_fused(cudaStream_t st) {
    const double two_h = 2.0 * c.h;
    double* fp = c.forces ? fpart : nullptr;
    double* u0 = ptr("u0"); double* u1 = ptr("u1");
    double* v0 = ptr("v0"); double* v1 = ptr("v1");
    double* m0 = ptr("m0"); double* m1 = ptr("m1");
    double* a0 = ptr("a0"); double* a1 = ptr("a1");
    double* phi = ptr("phi"); double* phi2 = ptr("phi2");
    const dim3 gs = g0(E);
    if (env_any) {
      LAUNCH((fused::stage_mix<1, true>), gs, blk(), 0, st, lv[0], bce, geom, c.bounded, mk, nu_env, c.dt, two_h, u0, u1, nullptr,
                                                nullptr, m0, m1, fp);
    } else {
      LAUNCH((fused::stage_mix<1, false>), gs, blk(), 0, st, lv[0], bc, geom, c.bounded, mk, nu_env, c.dt, two_h, u0, u1, nullptr,
                                                nullptr, m0, m1, fp);
    }
    if (c.bounded && has_outflow)
      LAUNCH((fused::outflow_strip), E, 256, pad_strip * 8, st, lv[0], bc, c.env_bc, c.h, ptr("bc_flux"), pad_strip, m0, m1);
    solve(st, 0, phi, m0, m1);
    if (env_any) LAUNCH((fused::stage_project<1, true>), gs, blk(), 0, st, lv[0], bce, geom, c.bounded, c.h, m0, m1, phi, v0, v1, phi2, fp);
    else LAUNCH((fused::stage_project<1, false>), gs, blk(), 0, st, lv[0], bc, geom, c.bounded, c.h, m0, m1, phi, v0, v1, phi2, fp);
    if (env_any) {
      LAUNCH((fused::stage_mix<2, true>), gs, blk(), 0, st, lv[0], bce, geom, c.bounded, mk, nu_env, c.dt, two_h, u0, u1, v0, v1, a0,
                                                a1, fp);
    } else {
      LAUNCH((fused::stage_mix<2, false>), gs, blk(), 0, st, lv[0], bc, geom, c.bounded, mk, nu_env, c.dt, two_h, u0, u1, v0, v1, a0,
                                                a1, fp);
    }
    if (c.bounded && has_outflow)
      LAUNCH((fused::outflow_strip), E, 256, pad_strip * 8, st, lv[0], bc, c.env_bc, c.h, ptr("bc_flux"), pad_strip, a0, a1);
    solve(st, 1, phi2, a0, a1);
    if (env_any) LAUNCH((fused::stage_project<2, true>), gs, blk(), 0, st, lv[0], bce, geom, c.bounded, c.h, a0, a1, phi2, u0, u1, phi, fp);
    else LAUNCH((fused::stage_project<2, false>), gs, blk(), 0, st, lv[0], bc, geom, c.bounded, c.h, a0, a1, phi2, u0, u1, phi, fp);
    LAUNCH((fused::record_reduce), 1, 256, 0, st, E, nbF, c.forces, fpart, cg[0], cg[1], hist, hiter, counter, cap);
  }

  // ------------------------------------------------------------ CG

  bool fused_mg() const { return c.opt.mg_fused && plan.ok; }

  void solve(cudaStream_t st, int which, double* x, const double* mx0, const double* mx1,
             const double* rhs_in = nullptr, double tol_override = -1.0) {
    CgState* cs = cg[which];
    cg_active = cs;
    const double tol_use = tol_override > 0.0 ? tol_override : c.tol;
    double* r = ptr("r"); double* p = ptr("p"); double* zn = ptr("zn");
    double* z = c.mg_f32 ? ptr("z") : nullptr;   // flexible coefficient needs the old z
    unsigned long long handle = 0;
    unsigned long long handle_loop = 0;
    cudaGraph_t cap_graph = nullptr;
    const bool capturing = graph_capture_;
    const bool split_init = capturing && fused_mg() && c.mov.kind != 0;
    if (capturing) {
      cudaStreamCaptureStatus cst;
      const cudaGraphNode_t* deps = nullptr;
      size_t nd = 0;
      CK(fluidcraft::capture_info(st, &cst, &cap_graph, &deps, &nd));
      cudaGraphConditionalHandle h;
      CK(cudaGraphConditionalHandleCreate(&h, cap_graph, 0, 0));
      handle = h;
      if (split_init) {
        cudaGraphConditionalHandle hl;
        CK(cudaGraphConditionalHandleCreate(&hl, cap_graph, 0, cudaGraphCondAssignDefault));
        handle_loop = hl;
      }
    }
    if (c.opt.fused && !rhs_in) {
      LAUNCH((fused::cg_init_div), g0(E), blk(), 0, st, lv[0], geom, c.bounded, c.h, 1.0 / (c.h * c.h), 4.0 / (c.h * c.h),
                                                 mx0, mx1, x, r, part);
      LAUNCH((fused::cg_start_reduce), E, 256, 0, st, E, nb0, tol_use, c.maxiter, part, cs, handle,
                                               capturing ? nullptr : any, any_acc);
    } else if (c.opt.fused && c.mov.kind != 0 && rhs_in == ptr("rhs") && c.mov.compat) {
      const int* w_start = (c.mov.kind == 3) ? rigid_work.start : swim_work.start;
      const bool win_compat = false;
      const double* rhs_arg = win_compat ? nullptr : rhs_in;
      LAUNCH((moving::cg_init_compat_kernel), g0(E), blk(), 0, st, lv[0], geom, c.mov.has_walls, c.periodic[0],
             c.periodic[1], w_start, c.mov.window_w[0], c.mov.window_w[1], ptr("fluid_c"), which, mb, c.h,
             4.0 / (c.h * c.h), mx0, mx1, rhs_arg, x, r, part);
      LAUNCH((fused::cg_start_reduce), E, 256, 0, st, E, nb0, tol_use, c.maxiter, part, cs, handle,
             capturing ? nullptr : any, any_acc);
    } else if (c.opt.fused && c.mov.kind != 0 && rhs_in != nullptr) {
      const int* w_start = (c.mov.kind == 3) ? rigid_work.start : swim_work.start;
      LAUNCH((moving::cg_init_inf_kernel), g0(E), blk(), 0, st, lv[0], geom, c.mov.has_walls, c.periodic[0],
             c.periodic[1], w_start, c.mov.window_w[0], c.mov.window_w[1], c.h, 4.0 / (c.h * c.h), rhs_in, x, r, part);
      LAUNCH((fused::cg_start_reduce), E, 256, 0, st, E, nb0, tol_use, c.maxiter, part, cs, handle,
             capturing ? nullptr : any, any_acc);
    } else {
      LAUNCH((baseline::cg_init), g0(E), blk(), 0, st, lv[0], geom, c.h, 4.0 / (c.h * c.h), rhs_in ? rhs_in : ptr("rhs"), x, r, part);
      finish(st, 2, nb0, sums);
      LAUNCH((cg_start), 1, 128, 0, st, E, tol_use, c.maxiter, sums, cs, handle, capturing ? nullptr : any);
    }
    if (split_init) {
      cudaStreamCaptureStatus cst;
      const cudaGraphNode_t* deps = nullptr;
      size_t nd = 0;
      CK(fluidcraft::capture_info(st, &cst, &cap_graph, &deps, &nd));
      cudaGraphNodeParams np0{};
      np0.type = cudaGraphNodeTypeConditional;
      np0.conditional.handle = handle;
      np0.conditional.type = cudaGraphCondTypeWhile;
      np0.conditional.size = 1;
      cudaGraphNode_t node0;
      CK(fluidcraft::graph_add_node(&node0, cap_graph, deps, nd, &np0));
      CK(fluidcraft::update_capture_dependencies(st, &node0, 1, cudaStreamSetCaptureDependencies));
      cudaGraph_t body0 = np0.conditional.phGraph_out[0];
      CK(cudaStreamBeginCaptureToGraph(s2, body0, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed));
      if (c.mg_f32) fused::vcycle_cg<float>(*this, s2, x, 0);
      else fused::vcycle_cg<double>(*this, s2, x, 0);
      LAUNCH((fused::cg_cond), E, 256, 0, s2, E, plan.n_post, c.mg_f32, c.maxiter, 1, plan.part_post, cs, handle_loop,
             static_cast<int*>(nullptr), handle, any_acc);
      CK(cudaStreamEndCapture(s2, &body0));

      CK(fluidcraft::capture_info(st, &cst, &cap_graph, &deps, &nd));
      cudaGraphNodeParams np1{};
      np1.type = cudaGraphNodeTypeConditional;
      np1.conditional.handle = handle_loop;
      np1.conditional.type = cudaGraphCondTypeWhile;
      np1.conditional.size = 1;
      cudaGraphNode_t node1;
      CK(fluidcraft::graph_add_node(&node1, cap_graph, deps, nd, &np1));
      CK(fluidcraft::update_capture_dependencies(st, &node1, 1, cudaStreamSetCaptureDependencies));
      cudaGraph_t body1 = np1.conditional.phGraph_out[0];
      CK(cudaStreamBeginCaptureToGraph(s2, body1, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed));
      fused::cg_iteration(*this, s2, which, x, handle_loop);
      CK(cudaStreamEndCapture(s2, &body1));
      return;
    }
    if (fused_mg()) {
      if (c.mg_f32) fused::vcycle_cg<float>(*this, st, x, 0);
      else fused::vcycle_cg<double>(*this, st, x, 0);
      LAUNCH((fused::cg_cond), E, 256, 0, st, E, plan.n_post, c.mg_f32, c.maxiter, 1, plan.part_post, cs, handle,
                                       capturing ? nullptr : any, 0ULL, any_acc);
    } else {
      precondition(st, r, zn);
      LAUNCH((baseline::dots), g0(E), blk(), 0, st, lv[0], 1, r, zn, nullptr, nullptr, nullptr, nullptr, part);
      finish(st, 1, nb0, sums);
      LAUNCH((cg_first_rz), 1, 128, 0, st, E, sums, cs);
      LAUNCH((baseline::cg_direction), g0(E), blk(), 0, st, lv[0], cs, zn, p, z, 1);
    }
    if (capturing) {
      cudaStreamCaptureStatus cst;
      const cudaGraphNode_t* deps = nullptr;
      size_t nd = 0;
      CK(fluidcraft::capture_info(st, &cst, &cap_graph, &deps, &nd));
      cudaGraphNodeParams np{};
      np.type = cudaGraphNodeTypeConditional;
      np.conditional.handle = handle;
      np.conditional.type = cudaGraphCondTypeWhile;
      np.conditional.size = 1;
      cudaGraphNode_t node;
      CK(fluidcraft::graph_add_node(&node, cap_graph, deps, nd, &np));
      CK(fluidcraft::update_capture_dependencies(st, &node, 1, cudaStreamSetCaptureDependencies));
      cudaGraph_t body = np.conditional.phGraph_out[0];
      CK(cudaStreamBeginCaptureToGraph(s2, body, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed));
      if (fused_mg()) fused::cg_iteration(*this, s2, which, x, handle);
      else iteration(s2, which, x, handle);
      CK(cudaStreamEndCapture(s2, &body));
    } else if (recording_) {
      if (fused_mg()) fused::cg_iteration(*this, st, which, x, 0);
      else iteration(st, which, x, 0);
    } else {
      for (int k = 0; k < c.maxiter + 1; ++k) {
        CK(cudaMemcpyAsync(any_host, any, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        if (!*any_host) break;
        if (fused_mg()) fused::cg_iteration(*this, st, which, x, 0);
        else iteration(st, which, x, 0);
      }
    }
  }

  void iteration(cudaStream_t st, int which, double* x, unsigned long long handle) {
    CgState* cs = cg[which];
    double* r = ptr("r"); double* p = ptr("p"); double* ap = ptr("ap");
    double* zn = ptr("zn");
    double* z = c.mg_f32 ? ptr("z") : nullptr;
    const double cdead = 4.0 / (c.h * c.h);
    LAUNCH((baseline::cg_kp), g0(E), blk(), 0, st, lv[0], geom, c.h, cdead, p, ap, part);
    finish(st, 1, nb0, sums);
    LAUNCH((cg_alpha), 1, 128, 0, st, E, sums, cs);
    LAUNCH((baseline::cg_update), g0(E), blk(), 0, st, lv[0], cs, p, ap, x, r);
    precondition(st, r, zn);
    const int npairs = c.mg_f32 ? 3 : 2;
    LAUNCH((baseline::dots), g0(E), blk(), 0, st, lv[0], npairs, r, zn, r, r, z, z ? r : nullptr, part);
    finish(st, npairs, nb0, sums);
    LAUNCH((cg_beta), 1, 128, 0, st, E, npairs, c.mg_f32, c.maxiter, sums, cs, handle,
                               handle ? nullptr : any);
    LAUNCH((baseline::cg_direction), g0(E), blk(), 0, st, lv[0], cs, zn, p, z, 0);
  }

  // ------------------------------------------------------------ V-cycle

  void precondition(cudaStream_t st, const double* r, double* z) {
    if (c.mg_f32) vcycle<float>(st, r, z);
    else vcycle<double>(st, r, z);
  }

  template <typename T>
  baseline::Fine<T> fine() {
    return baseline::Fine<T>{ptr<T>("mg_w0"), ptr<T>("mg_w1"), ptr<unsigned char>("dead"),
                         ptr<T>("mg_diag0"), ptr<T>("mg_live0"), static_cast<T>(c.h),
                         static_cast<T>(4.0 / (c.h * c.h))};
  }

  template <typename T>
  baseline::Coarse<T> coarse(int k) {
    baseline::Coarse<T> q{ptr<T>("mg_coef" + std::to_string(k)), ptr<T>("mg_diag" + std::to_string(k)),
                      ptr<T>("mg_live" + std::to_string(k))};
    if (c.opt.uniform) {
      q.uni = ptr<unsigned char>("mg_uni" + std::to_string(k));
      q.ust = ptr<T>("mg_ust" + std::to_string(k));
      if (!q.ust) q.uni = nullptr;
    }
    return q;
  }

  baseline::Transfer transfer(int k) const {
    baseline::Transfer t{};
    t.fine = lv[k];
    t.coarse = lv[k + 1];
    for (int d = 0; d < 2; ++d) {
      t.coarsen[d] = c.coarsen[k][d];
      t.periodic[d] = c.periodic[d];
    }
    return t;
  }

  template <typename T>
  void halfsweep(cudaStream_t st, int k, int colour, const T* x, const T* g, T* y) {
    const dim3 gr = baseline::grid_of(lv[k], E);
    if (k == 0) LAUNCH((baseline::halfsweep_fine<T>), gr, blk(), 0, st, lv[0], fine<T>(), colour, x, g, y);
    else LAUNCH((baseline::halfsweep_coarse<T>), gr, blk(), 0, st, lv[k], coarse<T>(k), colour, x, g, y);
  }

  // The baseline V-cycle on levels k0 .. (tail or coarsest) for the right-hand side in
  // mg_g{k0}; the correction ends in mg_x{k0} (the hybrid path: tile kernels above k0).
  template <typename T>
  void subcycle(cudaStream_t st, int k0) {
    T* G[kMaxLevels];
    T* X[kMaxLevels];
    T* Y[kMaxLevels];
    for (int k = 0; k < L; ++k) {
      G[k] = ptr<T>("mg_g" + std::to_string(k));
      X[k] = ptr<T>("mg_x" + std::to_string(k));
      Y[k] = ptr<T>("mg_y" + std::to_string(k));
    }
    const int last = (c.opt.tail && c.tail_level > 0) ? c.tail_level : L - 1;
    for (int k = k0; k < last; ++k) {
      const int c_sweeps = (k >= 3 && k0 > 0 && c.mov.kind != 0 && c.mg_f32)
                               ? 2
                               : ((k0 > 0 && c.mov.kind != 0 && c.mg_f32 && c.tol >= 1e-4) ? 1 : c.sweeps);
      const dim3 gr = baseline::grid_of(lv[k], E);
      if (k == 0) {
        const int64_t n = static_cast<int64_t>(E) * cells_of(lv[k]);
        LAUNCH((baseline::zero<T>), 256, 256, 0, st, n, X[k]);
      }
      const bool y_ready = (k > k0) || (k0 == 1);
      for (int sw = 0; sw < c_sweeps; ++sw) {
        if (sw == 0 && k > 0) {
          if (!y_ready)
            LAUNCH((baseline::first_halfsweep_coarse<T>), gr, blk(), 0, st, lv[k], coarse<T>(k), G[k], X[k], Y[k]);
        } else {
          halfsweep<T>(st, k, 0, X[k], G[k], Y[k]);
        }
        halfsweep<T>(st, k, 1, Y[k], G[k], X[k]);
      }
      if (k == 0) LAUNCH((baseline::residual_fine<T>), gr, blk(), 0, st, lv[0], fine<T>(), X[0], G[0], Y[0]);
      else LAUNCH((baseline::residual_coarse<T>), gr, blk(), 0, st, lv[k], coarse<T>(k), X[k], G[k], Y[k]);
      if (k + 1 < last)
        LAUNCH((baseline::restrict_first_coarse<T>), baseline::grid_of(lv[k + 1], E), blk(), 0, st, transfer(k),
               coarse<T>(k + 1), Y[k], G[k + 1], Y[k + 1]);
      else
        LAUNCH((baseline::restrict_k<T>), baseline::grid_of(lv[k + 1], E), blk(), 0, st, transfer(k), Y[k], G[k + 1]);
    }
    if (last == L - 1) {
      const int S = static_cast<int>(cells_of(lv[L - 1]));
      const int pad = std::max(32, pow2_at_least(S));
      LAUNCH((baseline::dense_solve<T>), E, dim3(32, 8), (pad + S) * sizeof(T), st,
          S, pad, ptr<T>("mg_inv"), ptr<T>("mg_null"), G[L - 1], X[L - 1]);
    } else {
      const int S = static_cast<int>(cells_of(lv[last]));
      LAUNCH((baseline::gemv<T>), dim3((S + 7) / 8, E), 256, 0, st, S, ptr<T>("mg_tail"), G[last], X[last]);
    }
    for (int k = last - 1; k >= k0; --k) {
      const int c_sweeps = (k >= 3 && k0 > 0 && c.mov.kind != 0 && c.mg_f32)
                               ? 2
                               : ((k0 > 0 && c.mov.kind != 0 && c.mg_f32 && c.tol >= 1e-4) ? 1 : c.sweeps);
      const T* live = k == 0 ? ptr<T>("mg_live0") : ptr<T>("mg_live" + std::to_string(k));
      LAUNCH((baseline::prolong_add<T>), baseline::grid_of(lv[k], E), blk(), 0, st, transfer(k), live, X[k + 1], X[k]);
      for (int sw = 0; sw < c_sweeps; ++sw) {
        halfsweep<T>(st, k, 1, X[k], G[k], Y[k]);
        halfsweep<T>(st, k, 0, Y[k], G[k], X[k]);
      }
    }
  }

  template <typename T>
  void vcycle(cudaStream_t st, const double* r, double* z) {
    T* G[kMaxLevels];
    T* X[kMaxLevels];
    T* Y[kMaxLevels];
    for (int k = 0; k < L; ++k) {
      G[k] = ptr<T>("mg_g" + std::to_string(k));
      X[k] = ptr<T>("mg_x" + std::to_string(k));
      Y[k] = ptr<T>("mg_y" + std::to_string(k));
    }
    LAUNCH((baseline::cast<T>), 512, 256, 0, st, static_cast<int64_t>(E) * cells, r, G[0]);
    const int last = (c.opt.tail && c.tail_level > 0) ? c.tail_level : L - 1;
    for (int k = 0; k < last; ++k) {
      const dim3 gr = baseline::grid_of(lv[k], E);
      if (k == 0) {
        const int64_t n = static_cast<int64_t>(E) * cells_of(lv[k]);
        LAUNCH((baseline::zero<T>), 256, 256, 0, st, n, X[k]);
      }
      for (int sw = 0; sw < c.sweeps; ++sw) {
        if (sw == 0 && k > 0)
          LAUNCH((baseline::first_halfsweep_coarse<T>), gr, blk(), 0, st, lv[k], coarse<T>(k), G[k], X[k], Y[k]);
        else
          halfsweep<T>(st, k, 0, X[k], G[k], Y[k]);
        halfsweep<T>(st, k, 1, Y[k], G[k], X[k]);
      }
      if (k == 0) LAUNCH((baseline::residual_fine<T>), gr, blk(), 0, st, lv[0], fine<T>(), X[0], G[0], Y[0]);
      else LAUNCH((baseline::residual_coarse<T>), gr, blk(), 0, st, lv[k], coarse<T>(k), X[k], G[k], Y[k]);
      LAUNCH((baseline::restrict_k<T>), baseline::grid_of(lv[k + 1], E), blk(), 0, st, transfer(k), Y[k], G[k + 1]);
    }
    if (last == L - 1) {
      const int S = static_cast<int>(cells_of(lv[L - 1]));
      const int pad = std::max(32, pow2_at_least(S));
      LAUNCH((baseline::dense_solve<T>), E, dim3(32, 8), (pad + S) * sizeof(T), st, 
          S, pad, ptr<T>("mg_inv"), ptr<T>("mg_null"), G[L - 1], X[L - 1]);
    } else {
      const int S = static_cast<int>(cells_of(lv[last]));
      LAUNCH((baseline::gemv<T>), dim3((S + 7) / 8, E), 256, 0, st, S, ptr<T>("mg_tail"), G[last], X[last]);
    }
    for (int k = last - 1; k >= 0; --k) {
      const T* live = k == 0 ? ptr<T>("mg_live0") : ptr<T>("mg_live" + std::to_string(k));
      LAUNCH((baseline::prolong_add<T>), baseline::grid_of(lv[k], E), blk(), 0, st, transfer(k), live, X[k + 1], X[k]);
      for (int sw = 0; sw < c.sweeps; ++sw) {
        halfsweep<T>(st, k, 1, X[k], G[k], Y[k]);
        halfsweep<T>(st, k, 0, Y[k], G[k], X[k]);
      }
    }
    LAUNCH((baseline::uncast<T>), 512, 256, 0, st, static_cast<int64_t>(E) * cells, X[0], z);
  }

  // ------------------------------------------------------------ driving

  bool graph_capture_ = false;

  void build_graph() {
    drop_graph();
    graph_capture_ = true;
    try {
      CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
      step(s);
      CK(cudaStreamEndCapture(s, &graph));
      CK(cudaGraphInstantiate(&exec, graph, 0));
    } catch (const std::exception& ex) {
      graph_capture_ = false;
      cudaGraph_t junk = nullptr;
      cudaStreamCaptureStatus st2 = cudaStreamCaptureStatusNone;
      cudaStreamIsCapturing(s2, &st2);
      if (st2 != cudaStreamCaptureStatusNone) cudaStreamEndCapture(s2, &junk);
      junk = nullptr;
      cudaStreamEndCapture(s, &junk);
      if (junk) cudaGraphDestroy(junk);
      cudaGetLastError();
      graph_failed = true;
      graph_error = ex.what();
      drop_graph();
      return;
    }
    graph_capture_ = false;
  }

  void build_graph_moving(int mode, bool solve1, bool solve2) {
    if (exec_mov[mode]) cudaGraphExecDestroy(exec_mov[mode]);
    if (graph_mov[mode]) cudaGraphDestroy(graph_mov[mode]);
    exec_mov[mode] = nullptr;
    graph_mov[mode] = nullptr;
    graph_capture_ = true;
    try {
      CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
      step_moving(s, solve1, solve2);
      CK(cudaStreamEndCapture(s, &graph_mov[mode]));
      CK(cudaGraphInstantiate(&exec_mov[mode], graph_mov[mode], 0));
    } catch (const std::exception& ex) {
      graph_capture_ = false;
      cudaGraph_t junk = nullptr;
      cudaStreamCaptureStatus st2 = cudaStreamCaptureStatusNone;
      cudaStreamIsCapturing(s2, &st2);
      if (st2 != cudaStreamCaptureStatusNone) cudaStreamEndCapture(s2, &junk);
      junk = nullptr;
      cudaStreamEndCapture(s, &junk);
      if (junk) cudaGraphDestroy(junk);
      cudaGetLastError();
      graph_failed = true;
      graph_error = ex.what();
      drop_graph();
      return;
    }
    graph_capture_ = false;
  }

  void advance(int n, int recorded) {
    cudaGetLastError();   // clear an error left by a failed launch of another solver
    if (recorded + n > cap) grow_history(recorded + n);
    if (c.opt.mg_fused) fused::prepare(*this);
    if (c.mov.kind != 0) {
      for (int i = 0; i < n; ++i) {
        const int k = step_k_host;
        bool solve1 = true, solve2 = true;
        if (c.mov.inf_active) {
          if (c.mov.inf_stage1 == 1) solve1 = true;
          else if (c.mov.inf_stage1 == 0) solve1 = (k == 0 && c.mov.inf_initial_solve != 0);
          else solve1 = (k % c.mov.inf_stage1) == 0;
          if (c.mov.inf_stage2 == 1) solve2 = true;
          else if (c.mov.inf_stage2 == 0) solve2 = false;
          else solve2 = (k % c.mov.inf_stage2) == 0;
        }
        const int mode = (solve1 ? 2 : 0) + (solve2 ? 1 : 0);
        if (c.opt.graph && !graph_failed && !profiling_ && !recording_) {
          if (!exec_mov[mode]) build_graph_moving(mode, solve1, solve2);
          if (exec_mov[mode]) {
            CK(cudaGraphLaunch(exec_mov[mode], s));
            step_k_host += 1;
            continue;
          }
        }
        step_moving(s, solve1, solve2);
        step_k_host += 1;
      }
      CK(cudaGetLastError());
      return;
    }
    if (c.opt.graph && !graph_failed) {
      if (!exec) build_graph();
      if (exec) {
        for (int i = 0; i < n; ++i) CK(cudaGraphLaunch(exec, s));
        CK(cudaGetLastError());
        return;
      }
    }
    for (int i = 0; i < n; ++i) step(s);
    CK(cudaGetLastError());
  }
};

// ---------------------------------------------------------------- the fused kernels' entry points

}  // namespace fluidcraft::step2d

#include "fused_host.cuh"

namespace fluidcraft::step2d {

Flow::Flow(const Config& c) : cfg_(c), impl_(std::make_unique<Impl>(c)) {}
Flow::~Flow() = default;

void Flow::set(const std::string& name, const void* host, size_t bytes, int dtype_bytes) {
  auto& m = impl_->bufs;
  auto it = m.find(name);
  if (it == m.end()) {
    const bool dynamic = name.rfind("bc_", 0) == 0 || name == "mg_tail";
    if (!dynamic) throw std::invalid_argument("unknown buffer " + name);
    impl_->alloc(name, bytes, dtype_bytes);
    it = m.find(name);
    impl_->drop_graph();
  }
  if (it->second.bytes != bytes)
    throw std::invalid_argument("buffer " + name + " holds " + std::to_string(it->second.bytes) +
                                " bytes, got " + std::to_string(bytes));
  if (it->second.elem != dtype_bytes)
    throw std::invalid_argument("buffer " + name + " has elements of " + std::to_string(it->second.elem) +
                                " bytes, got " + std::to_string(dtype_bytes));
  CK(cudaStreamSynchronize(impl_->s));
  CK(cudaMemcpyAsync(it->second.p, host, bytes, cudaMemcpyHostToDevice, impl_->s));
  CK(cudaStreamSynchronize(impl_->s));
  impl_->refresh_geom();
  if (name == "body_amp" || name == "body_mode_0" || name == "body_mode_1") impl_->apply_actuation();
  if (name.rfind("mg_ust", 0) == 0) {
    const auto* b = static_cast<const unsigned char*>(host);
    impl_->host_copy[name].assign(b, b + bytes);
  }
  if (name == "mg_tail" || name.rfind("mg_ust", 0) == 0 || name.rfind("mg_uni", 0) == 0) impl_->drop_graph();
  if (name == "cls" || name.rfind("mg_diag", 0) == 0 || name.rfind("mg_live", 0) == 0) impl_->plan.prepared = 0;
}

void Flow::get(const std::string& name, void* host, size_t bytes) const {
  auto it = impl_->bufs.find(name);
  if (it == impl_->bufs.end()) throw std::invalid_argument("unknown buffer " + name);
  if (it->second.bytes != bytes) throw std::invalid_argument("size mismatch for " + name);
  CK(cudaStreamSynchronize(impl_->s));
  CK(cudaMemcpyAsync(host, it->second.p, bytes, cudaMemcpyDeviceToHost, impl_->s));
  CK(cudaStreamSynchronize(impl_->s));
}

size_t Flow::bytes(const std::string& name) const {
  auto it = impl_->bufs.find(name);
  return it == impl_->bufs.end() ? 0 : it->second.bytes;
}

std::vector<std::string> Flow::names() const {
  std::vector<std::string> out;
  for (auto& kv : impl_->bufs)
    if (kv.first[0] != '_') out.push_back(kv.first);
  return out;
}

void Flow::advance(int nsteps) {
  impl_->advance(nsteps, recorded_);
  recorded_ += nsteps;
}

void Flow::synchronize() { CK(cudaStreamSynchronize(impl_->s)); }

void Flow::history(double* sums, int* iters) const {
  CK(cudaStreamSynchronize(impl_->s));
  const size_t n = static_cast<size_t>(recorded_) * impl_->E;
  CK(cudaMemcpyAsync(sums, impl_->hist, n * kSums * 8, cudaMemcpyDeviceToHost, impl_->s));
  CK(cudaMemcpyAsync(iters, impl_->hiter, n * 2 * 4, cudaMemcpyDeviceToHost, impl_->s));
  CK(cudaStreamSynchronize(impl_->s));
}

void Flow::moving_history(double* sums, int* iters) const {
  CK(cudaStreamSynchronize(impl_->s));
  const size_t n = static_cast<size_t>(recorded_) * impl_->E;
  if (impl_->mhist && impl_->miter && n > 0) {
    CK(cudaMemcpyAsync(sums, impl_->mhist, n * kMovingSums * 8, cudaMemcpyDeviceToHost, impl_->s));
    CK(cudaMemcpyAsync(iters, impl_->miter, n * kMovingIters * 4, cudaMemcpyDeviceToHost, impl_->s));
    CK(cudaStreamSynchronize(impl_->s));
  }
}

void Flow::reset_moving() { impl_->reset_moving(); }

void Flow::fill_state() {
  auto& im = *impl_;
  if (!im.c.bounded) return;
  CK(cudaStreamSynchronize(im.s));
  baseline::fill<true><<<baseline::grid_of(im.lv[0], im.E), dim3(baseline::BX, baseline::BY, 1), 0, im.s>>>(im.lv[0], im.bce, im.ptr("u0"),
                                                                                      im.ptr("u1"));
  CK(cudaGetLastError());
  CK(cudaStreamSynchronize(im.s));
}

void Flow::clear_history() {
  CK(cudaStreamSynchronize(impl_->s));
  CK(cudaMemsetAsync(impl_->counter, 0, 4, impl_->s));
  CK(cudaStreamSynchronize(impl_->s));
  recorded_ = 0;
}

double Flow::time_steps(int nsteps) {
  advance(1);
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  CK(cudaEventRecord(a, impl_->s));
  advance(nsteps);
  CK(cudaEventRecord(b, impl_->s));
  CK(cudaEventSynchronize(b));
  float ms = 0.f;
  CK(cudaEventElapsedTime(&ms, a, b));
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  return 1e-3 * ms / nsteps;
}

std::vector<std::tuple<std::string, int, double>> Flow::profile(int nsteps) {
  auto& im = *impl_;
  const int graph = im.c.opt.graph;
  im.c.opt.graph = 0;   // host loop: every launch is visible to the events
  im.profiling_ = true;
  im.prof_.clear();
  try {
    advance(nsteps);
  } catch (...) {
    im.profiling_ = false;
    im.c.opt.graph = graph;
    throw;
  }
  im.profiling_ = false;
  im.c.opt.graph = graph;
  CK(cudaStreamSynchronize(im.s));
  std::map<std::string, std::pair<int, double>> agg;
  std::vector<std::string> order;
  for (auto& ev : im.prof_) {
    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, ev.a, ev.b));
    if (!agg.count(ev.name)) order.push_back(ev.name);
    agg[ev.name].first += 1;
    agg[ev.name].second += ms;
    cudaEventDestroy(ev.a);
    cudaEventDestroy(ev.b);
  }
  im.prof_.clear();
  std::vector<std::tuple<std::string, int, double>> out;
  for (auto& n : order) out.emplace_back(n, agg[n].first, agg[n].second);
  return out;
}

std::vector<std::tuple<std::string, int, double>> Flow::kernel_bench(int reps) {
  auto& im = *impl_;
  if (im.fused_mg()) fused::prepare(im);
  im.recording_ = true;
  im.rec_.clear();
  try {
    im.step(im.s);
  } catch (...) {
    im.recording_ = false;
    throw;
  }
  im.recording_ = false;
  std::vector<std::tuple<std::string, int, double>> out;
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  for (auto& r : im.rec_) {
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    CK(cudaStreamBeginCapture(im.s, cudaStreamCaptureModeRelaxed));
    for (int i = 0; i < reps; ++i) r.launch(im.s);
    CK(cudaStreamEndCapture(im.s, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphLaunch(ge, im.s));  // warm up
    CK(cudaEventRecord(a, im.s));
    CK(cudaGraphLaunch(ge, im.s));
    CK(cudaEventRecord(b, im.s));
    CK(cudaEventSynchronize(b));
    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, a, b));
    out.emplace_back(r.name, reps, 1e3 * ms / reps);
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
  }
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  im.rec_.clear();
  CK(cudaGetLastError());
  return out;
}

std::string Flow::describe() const {
  std::ostringstream o;
  const auto& c = impl_->c;
  o << "grid " << c.n[0] << "x" << c.n[1] << " envs " << c.envs << " env_nu " << c.env_nu << " env_body "
    << c.env_body << " env_bc " << c.env_bc << " levels " << c.levels
    << " mg_f32 " << c.mg_f32 << " graph " << c.opt.graph << (impl_->graph_failed ? " (failed: " + impl_->graph_error + ")" : "")
    << " fused " << c.opt.fused << " mg_fused " << c.opt.mg_fused << " tail " << c.opt.tail
    << " tail_level " << c.tail_level << " pdl " << c.opt.pdl
    << " fused_mg_plan " << (impl_->plan.ok ? std::string("ok") : "off (" + impl_->plan.error + ")")
    << " cluster " << (impl_->plan.csize ? "levels " + std::to_string(impl_->plan.ck0) + ".." +
                                               std::to_string(impl_->plan.explicit_levels - 1) + " smem " +
                                               std::to_string(impl_->plan.csmem)
                                         : "off " + impl_->plan.cerror);
  return o.str();
}

}  // namespace fluidcraft::step2d
