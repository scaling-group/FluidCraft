// The whole BDIM step in CUDA: host API.
//
// Plain C++ (no CUDA language features), so that the nanobind module compiled
// by the host compiler can include it. The solver owns every device buffer:
// the state stays resident in GPU memory and one call advances n steps.
//
// Layout of every field: (E, n_0, n_1) for per-environment data or (n_0, n_1)
// for shared data, float64, row-major (C contiguous), ghost layers included:
// the stored shape of fluidcraft.ref.grid.Grid. Velocity component d lives on the
// lower d-faces of the cells.
//
// The arithmetic follows fluidcraft.ref: boundary.make_bounded_immersed_step
// (bounded = 1) or stepper.make_immersed_step (bounded = 0, all directions
// periodic), Heun with WaterLily's second stage ("once"), bdim.mix as the
// immersion, ops.convection_central, the mu0-weighted projection solved by
// poisson.solve_weighted with the multigrid V-cycle of multigrid.make_vcycle
// as preconditioner (Galerkin coarse levels, live-cell masks, deflated dense
// coarsest inverse). The hierarchy is computed by the reference layer and
// uploaded (fluidcraft.fast.setup).

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "fluidcraft/scheme.h"

namespace fluidcraft::step2d {

constexpr int kMaxLevels = 16;

// Execution options; each is one of the measured tricks.
struct Options {
  int graph = 1;         // CUDA graph per step, CG loop in a conditional WHILE node (no host sync)
  int fused = 1;         // fused stage kernels (predictor + mixing + divergence, projection + forces)
  int mg_fused = 1;      // fused multigrid kernels (smoothing on chip, residual + restriction, prolongation + smoothing)
  int tail = 1;          // coarse correction of the last levels as one precomputed dense matrix
  int pdl = 0;           // programmatic dependent launch between consecutive kernels
  int cluster = 0;       // Galerkin levels from `cluster` down and the tail in one thread-block cluster (0: off)
  int uniform = 0;       // baseline coarse operator: uniform-stencil cells read the shared stencil (same bits)
  int tiles = 0;         // fused multigrid: tile kernels on the first `tiles` levels, baseline kernels below (0: all)
};

// Moving-body configuration (Swimmer for B5/B16, Rigid circle for B14).
struct MovingConfig {
  int kind = 0;                 // 0: fixed (default), 1: lateral swimmer, 2: curvature swimmer, 3: rigid circle
  int npoints = 0;
  int nvert = 0;
  int head_tip = 0;
  int tail_tip = 0;
  int window_w[2] = {0, 0};     // body window shape (cells per direction)
  double eps = 0.0;             // eps_cells * h
  double weak_link = 0.0;
  int link_sweeps = 6;
  int sigma = 1;
  double amplitude = 0.125;
  double a_head = 0.0;
  double a_tail = 0.0;
  double length = 1.0;
  double period = 1.0;
  double ramp_periods = 0.0;
  int inextensible = 0;         // type 10 only: the inextensible midline (body.h LateralGait)
  double radius = 0.5;
  int has_walls = 0;
  double density_ratio = 1.0;   // rho_s / rho_f
  double force[3] = {0.0, 0.0, 0.0};
  int deforming = 0;
  int compat = 0;
  int warm_pressure = 0;
  int warm_inf = 0;
  int inf_active = 0;
  int inf_stage1 = 1;
  int inf_stage2 = 1;
  int inf_cycles = 0;
  int inf_warm = 1;
  int inf_extrap = 0;
  int inf_predict = 0;
  int inf_initial_solve = 1;
  double inf_tol = 0.0;
  // Following window (fluidcraft.ref.fringe): a damping zone in direction e whose
  // middle is fringe_ahead[e] from the body centre, half as wide as fringe_half[e]; before every step the
  // velocity is multiplied by exp(-fringe_rate sum_e cos^2(pi xi_e / 2)) in it (fringe_reset: by zero).
  int fringe_on[2] = {0, 0};
  double fringe_ahead[2] = {0.0, 0.0};
  double fringe_half[2] = {1.0, 1.0};
  double fringe_per[2] = {1.0, 1.0};   // box lengths
  double fringe_rate = 0.0;            // dt / tau
  int fringe_reset = 0;
};

struct Config {
  int ndim = 2;
  // convection: 0 central, 1 quick, 2 quick_limited. The moving-body step on a periodic grid has all three; the
  // fixed-body step has the central scheme only and must be given scheme = 0 (the constructor throws otherwise).
  int scheme = kDefaultScheme;
  int n[2] = {0, 0};          // stored shape (ghost layers included)
  int ghost[2] = {0, 0};
  int periodic[2] = {1, 1};
  int envs = 1;
  // Batched environments (fixed body only): env_nu = 1 reads the viscosity of each environment from the buffer
  // "nu_env" (E); env_body = 1 gives each environment its own body velocity a_e m on the faces, from the
  // amplitudes "body_amp" (E) and the shared face fields "body_mode_0", "body_mode_1" (the device writes
  // "body_0", "body_1" as (E, n_0, n_1) whenever one of the three is set).
  int env_nu = 0;
  int env_body = 0;
  // env_bc = 1: the boundary data per environment: the side lines "bc_<d>_<s>_<comp>" as (E, line), the
  // outflow speeds "bc_speed" (E, 4: index 2 d + s) and the constant fluxes "bc_flux" (E, 4).
  int env_bc = 0;
  double h = 0.0, nu = 0.0, dt = 0.0, tol = 1e-10;
  int maxiter = 500;
  int bounded = 1;            // 1: boundary.make_bounded_immersed_step; 0: stepper.make_immersed_step
  int kind[2][2] = {{0, 0}, {0, 0}};
  double speed[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
  int has_sigma = 0;
  int forces = 1;             // record the momentum-exchange sums every step
  // multigrid (levels[0] is the grid itself; the last level is solved densely)
  int levels = 0;
  int lshape[kMaxLevels][2] = {};
  int coarsen[kMaxLevels][2] = {};
  int mg_f32 = 0;             // V-cycle in float32 (the CG stays float64 and takes Polak-Ribiere)
  int sweeps = 2;
  int tail_level = -1;        // first level of the precomputed coarse correction ("mg_tail"), -1: none
  Options opt;
  MovingConfig mov;
};

// Per-step record: momentum-exchange sums and CG iterations.
//   sums[0..1]: sum own_f[j] (mixed1_j - f1_j); [2..3]: sum own_c phi1 D(mu e_j);
//   sums[4..5]: the same for stage 2 with mixed2 and w; [6..7]: stage 2 pressure.
constexpr int kSums = 8;
// Moving-body per-step record:
//   [0..1]: xc_next, [2..4]: q_next, [5]: alpha_next, [6]: t_next, [7..9]: frame_vel,
//   [10..12]: c0, [13..15]: c1, [16..18]: imp1_new, [19..21]: imp2_new, [22..23]: net_source[0..1].
constexpr int kMovingSums = 24;
constexpr int kMovingIters = 8;

class Flow {
 public:
  explicit Flow(const Config& c);
  ~Flow();
  Flow(const Flow&) = delete;
  Flow& operator=(const Flow&) = delete;

  // Host <-> device copies of named buffers (sizes in bytes are checked).
  void set(const std::string& name, const void* host, size_t bytes, int dtype_bytes);
  void get(const std::string& name, void* host, size_t bytes) const;
  size_t bytes(const std::string& name) const;
  std::vector<std::string> names() const;

  // Advance n steps. Per-step sums and iterations accumulate in the history.
  void advance(int nsteps);
  void synchronize();
  int recorded() const { return recorded_; }
  void history(double* sums, int* iters) const;   // recorded() x E x kSums, recorded() x E x 2
  void moving_history(double* sums, int* iters) const;  // recorded() x E x kMovingSums, recorded() x E x kMovingIters
  void reset_moving();
  void clear_history();
  // fill(u) of the state in place with every environment's boundary data (the fill of every step): the fused
  // stage kernels read the state as filled, so a state set from elsewhere is filled before the first step.
  void fill_state();
  // Seconds per step of `nsteps` steps (events), after one warm-up step.
  double time_steps(int nsteps);
  // Per-kernel GPU time (events around each launch of the fused path) over `nsteps` steps run
  // without the graph: (name, launches, total milliseconds).
  std::vector<std::tuple<std::string, int, double>> profile(int nsteps);
  // GPU time of every launch of one fused step (an iteration of each solve included), each
  // replayed `reps` times back to back in its own CUDA graph: (name, reps, microseconds per
  // launch). Overwrites the solver's work buffers and state: set the state again afterwards.
  std::vector<std::tuple<std::string, int, double>> kernel_bench(int reps);
  std::string describe() const;

  struct Impl;

 private:
  Config cfg_;
  std::unique_ptr<Impl> impl_;
  int recorded_ = 0;
};

}  // namespace fluidcraft::step2d
