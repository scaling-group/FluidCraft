// The flow of the 3D core: a grid periodic or bounded per direction, with a fixed body (BDIM band) or none, as a
// recipe of modules on the driver of recipe.h. Host API.
//
// Plain C++ (no CUDA language features), so that a module compiled by the host compiler can include
// it. The arithmetic is that of fluidcraft.ref.stepper.make_immersed_step (fluidcraft.ref.boundary's
// bounded step on bounded directions).
//
// Buffer modes: `production` reuses buffers within the step (11 fields: u, the stage-1 velocity v, one predictor/mixed field f, the potentials x1, x2);
// `staged` keeps every stage field of the reference step under its own name (f1, mixed1, u1, phi1,
// w, mixed2, u2, phi2, each a three-component field "<name>_0..2" or a cell field), for adjoints and
// field-by-field checks, and copies u2, phi2 into the state at the end of the step. Both give the
// same state bit for bit. Here w is the predictor's unmixed Heun average (u1 + u + dt R(u1)) / 2 as
// the device computes it ((u1 + fma(dt, R(u1), u)) / 2), phi1 = x1 and phi2 = x2 the device's
// potentials (the reference's phi2; its returned potential is 2 phi2).
//
// Drive modes: host = 0 records the step as one CUDA graph (the CG loops as conditional WHILE
// nodes); host = 1 launches the same kernels from the host and solves with poisson3d's host loop.
//
// Bounded directions (fluidcraft.ref.boundary.make_bounded_immersed_step without a body): a
// direction with periodic[d] = 0 stores ghost[d] layers per side and a velocity condition per side
// (side_kind: 0 wall, 1 slip, 2 inflow, 3 outflow). Wall and inflow values are uploaded as planes
// "side_d<d>_s<s>_c<c>" (max(K, 1) planes over the two other axes, ascending; zero when not uploaded);
// a time-dependent inflow takes its factors from the table "factors" ([factor_cap][2][max(K, 1)]: the
// factor at the step's start and end, row step % factor_cap). The pressure solve takes the poisson3d
// configuration with the same periodic flags and the weights of fluidcraft.ref.boundary.poisson_weights.

#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "fluidcraft/poisson3d/poisson.h"
#include "fluidcraft/scheme.h"

namespace fluidcraft::step3d {

class Module;    // recipe.h
class Recorder;  // recipe.h

struct FlowConfig {
  int n[3] = {0, 0, 0};
  double h = 0.0, nu = 0.0;
  int scheme = kDefaultScheme;   // convection: 0 central, 1 quick, 2 quick_limited (fluidcraft.ref.ops.CONVECTION)
  int policy = 0;        // 0: fixed dt; 1: adaptive dt = coef / (F / h + 5 nu / h^2) (WaterLily's rule)
  double dt = 0.0;       // the fixed step (policy 0)
  double coef = 1.0;     // policy 1
  double tol = 1e-10;    // CG: |r| <= tol |b|
  int lz = 0;            // planes per block of the field kernels (0: automatic)
  int body = 0;          // 1: BDIM weights in the Poisson solver and a band of mixed faces
  int band_count = 0;    // faces of the band (body = 1)
  int body_field = 0;    // 1: whole body-velocity fields are uploaded ("body0..2"); else at rest
  int hist_cap = 65536;  // steps kept in the history (a ring)
  int fuse = 0;          // 1: without a body, the predictor and the CG start in one kernel (same bits)
  int warm = 0;          // CG warm start: 0 the reference's (2 phi2, phi1 / 2); 1 extrapolated in time
  int buffers = 0;       // 0: production buffers; 1: staged buffers (every stage field kept)
  int host = 0;          // 0: one CUDA graph per step; 1: host-driven
  poisson3d::Config poisson;   // the Poisson solver (graph = 0: the step records its loop)
  // bounded directions (C2); all periodic by default
  int periodic[3] = {1, 1, 1};
  int ghost[3] = {0, 0, 0};
  int side_kind[3][2] = {{-1, -1}, {-1, -1}, {-1, -1}};
  double side_speed[3][2] = {{0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}};  // outflow convection speeds U_c
  int side_backflow[3][2] = {{0, 0}, {0, 0}, {0, 0}};             // outflow: tangential ghosts zero where inflowing
  int side_profiles[3][2] = {{0, 0}, {0, 0}, {0, 0}};             // K profiles of an inflow side (0: one value)
  int factor = 0;        // 0: none; 1: a scalar factor of the plain inflow values; 2: one factor per profile;
                         // 3: the factors computed on the device each step from a piecewise-linear table
                         // ("factor_knots" [factor_nk], "factor_values" [factor_nk][factor_k]; numpy.interp), so
                         // that an adaptive step can take them (C4)
  int factor_nk = 0;
  int factor_k = 1;      // entries per factor row (the profiles K, 1 for a scalar factor)
  int factor_cap = 0;    // rows of the factor table
  int outflow_live = 0;  // outflow correction: 0 "all" faces, 1 "live" (next to live cells only), 2 "weighted"
                         // (live faces, shift in proportion to mu0: planes "outw_d<d>_s<s>"); 3: none by the flow, a module
                         // corrects at the compat point (fluidcraft::step3d::Deform, deform.h: the balance correction)
  double outflow_area = 0.0;  // h^2 times the number of corrected outflow faces (weighted: times the sum of mu0)
  // live cells in several regions that are not connected (0, the default, leaves every
  // launch as it was): N > 1 balances every region on its own, fluidcraft.ref.boundary.make_outflow's correct with
  // regions. "outr_d<d>_s<s>" (int32, one plane per bounded side over the two other axes): the region 1 .. N of the
  // interior cell next to each boundary face, 0 where the face has none (a dead cell, a ghost row); "outr_total"
  // ([N]): per region h^2 times the sum of the weights of its outflow faces (weighted: of mu0; else of 1), 0 for a
  // region without one, which is then left as it is. With outflow_live 1 or 2; not with side_slab or part.
  int outflow_regions = 0;
  // body force (C4; fluidcraft.ref.stepper/boundary force=(a0, a1)): 0 none; 1 the constant acceleration force_c;
  // 2 face fields "force1_0..2" (added to R(u), stage 1) and "force2_0..2" (to R(u1), stage 2), written by the
  // caller or by a module at the stage's pre-stage point (the Boussinesq force of the temperature module)
  int force = 0;
  double force_c[3] = {0.0, 0.0, 0.0};
  // force sums of a fixed body in a bounded flow (C3b): 1 accumulates, every step and stage, the sum over the body's
  // own band faces ("force_own", uint8 per band face) of mixed - f and the sum over the box force_box (first cell,
  // cells per axis) of the weights "force_w0..2" times the potential, into "force_hist" ([hist_cap][2][6])
  int forces = 0;
  int force_box[3][2] = {{0, 0}, {0, 0}, {0, 0}};
  // moving bodies: 1 when a module added with add()
  // (fluidcraft::step3d::Rigid, rigid.h) supplies the geometry, the mixing and the coupling of moving rigid bodies on a
  // bounded grid. The flow then has no fixed band (body = 0), the second-stage candidate is not averaged (the module
  // mixes it and averages it with u1, as with a fixed band) and the immersion module records nothing. 0 (default):
  // every configuration above, launch for launch.
  int moving = 0;
  // the divergence source of a deforming body (heart stage L2): 1 subtracts the cell field
  // "sigma" from the projection's right-hand side on bounded grids (fluidcraft.ref.boundary: D(mixed) - sigma on the live
  // cells), written by a module (deform.h) or the caller. 0 (default): the cg_init of every configuration above.
  int sigma = 0;
  // swimmers (C6c): 1 lets a moving-body module run on an all-periodic grid and write the
  // CG start of every stage itself at the elliptic-start point (x0 into the stage's potential, r = b - K x0 into the
  // solver's "r", the partial sums of b.b and r.r into "part_bb", "part_rr" of device()); the flow then records no
  // cg_init. 0 (default): every configuration above, launch for launch.
  int module_start = 0;
  // For the marker IB (0 leaves every launch as it was): 1 lets a module
  // own the solve of every stage. The flow's cg_init at the elliptic-start point is kept (the start in the stage's
  // potential, r = b - K x0 in the solver's "r", the partial sums in "part_bb", "part_rr"); at the elliptic-solve
  // point the flow records no CG, and the module writes the converged potential into the stage's potential and its
  // record (iterations, r.r, b.b) into "res" (3 k .. 3 k + 2); what it adds to the stage's mixed field at the couple
  // point the projection then carries into the stage's velocity. Not with part.
  int module_solve = 0;
  // 0 leaves every launch as it was: 1 makes this flow one
  // partition of a FlowGroup, stored like poisson3d's partitions (Config::part): along axis 0 the own planes p_start ..
  // p_start + p_own - 1 first, then p_halo planes above and p_halo below (n[0] = p_own + 2 p_halo, modulo p_n0). The
  // field kernels run over the own planes only; their partial sums go to this partition's place in arrays of the
  // global size and are folded over all of them. poisson must be the matching poisson3d partition (part = 1, the same
  // p_own, p_start, p_halo, p_n0). Axis 0 periodic (since MG3b axes 1 and 2 may be bounded, without an outflow
  // side), no body, production buffers, graph-driven (host = 0); the FlowGroup records the step.
  int part = 0;
  int p_own = 0, p_start = 0, p_halo = 0, p_n0 = 0;
  // 0 leaves every launch as it was: 1 takes the outflow correction's flux sums by
  // axis-0 chunks of lz planes and folds them per side (side_sums_slab, side_fold), so that they do not depend on a
  // cut along axis 0; needed with part = 1 and an outflow side. A different summation order than side_sums: the
  // results agree to round-off.
  int side_slab = 0;
  // 0 leaves every launch as it was: 1 takes the force sums of a fixed body (forces
  // = 1) by axis-0 chunks of lz planes: the band ordered by chunk with "band_chunk" (the offsets of this flow's own
  // chunks), the box cells by the chunk of their plane; needed with part = 1 and forces = 1. A different summation
  // order than force_band, force_pressure: the sums agree to round-off.
  int force_slab = 0;
};

class Flow {
 public:
  explicit Flow(const FlowConfig& c);
  ~Flow();
  Flow(const Flow&) = delete;
  Flow& operator=(const Flow&) = delete;

  // Named device buffers (sizes and element sizes are checked): the state, the band, the sides and, in the staged
  // mode, the stage fields.
  void set(const std::string& name, const void* host, size_t bytes, int elem);
  void get(const std::string& name, void* host, size_t bytes) const;
  std::vector<std::string> names() const;
  void poisson_set(const std::string& name, const void* host, size_t bytes, int elem);

  // Adds a module to the step's recipe (before prepare(); it records after the flow's own modules at every
  // point). A module reads the flow's buffers by name (device()) when it records.
  void add(std::shared_ptr<Module> m);
  // Device pointer of a named buffer ("u0", "v0", "x2", ...; "ts": the TimeState of flow.cuh, "res": the
  // six solve records; "part_bb", "part_rr": the CG start's partial sums, one per block of the field kernels).
  void* device(const std::string& name) const;
  // The three-component field (prefix of "<prefix>0..2") or cell field of a stage role in the buffer mode:
  // "u" (state), "u1" (stage-1 velocity), "cand1", "cand2" (candidates), "mixed1", "mixed2", "phi1", "phi2".
  std::string field(const std::string& role) const;

  void prepare();
  // Nothing here changes a step: the state carried from one
  // step to the next (velocity, potentials, warm-start potential, outflow maxima, time state, history rings, force
  // history, and what the modules name) copied aside on the step's stream (snapshot), back (restore), or from another
  // flow of the same configuration (copy_state_from; both on one device). last_solves: the six solve records of the
  // last step (iterations, r.r, b.b of stage 1 and 2), after a synchronization.
  void snapshot();
  void restore();
  void copy_state_from(const Flow& other);
  std::vector<double> last_solves();
  void set_time(double t, int step);
  void refresh();
  void advance(int nsteps);
  int run_until(double t_end, int max_steps);
  void synchronize();
  std::tuple<double, double, int> time_state() const;
  std::vector<double> history(int n) const;
  std::vector<double> diagnostics();

  std::vector<double> time_steps(int nsteps, int reps);
  std::vector<std::tuple<std::string, double, double>> kernel_bench(int reps);
  // The recipe: for every point of the step, the modules and launch names recorded there
  // ("<slot>[ <stage>][ <sub>]: <module>/<launch>", one line per launch, in order).
  std::vector<std::string> recipe() const;
  // Component checks on bounded grids, on the named three-component field
  // "<prefix>0..2": the velocity fill with the factor at the step's start (which = 0) or end (1); the outflow
  // correction; the momentum right-hand side of `adv` into `out` (r itself, without dt and base).
  void fill_field(const std::string& prefix, int which);
  void correct_field(const std::string& prefix);
  void rhs_field(const std::string& adv, const std::string& out);
  std::string describe() const;

  // For a module of moving bodies (FlowConfig::moving, rigid.h): the Poisson solver (its weights "w0..w2" and coarse
  // levels are rewritten on the device every stage); the launches of the velocity fill of the named three-component
  // field with the factor at the step's start (which = 0) or end (1); the second stage's average f = (u1 + f) / 2.
  poisson3d::Solver* poisson() const;
  void record_fill(Recorder& r, const std::string& name, const std::string& field, int which) const;
  void record_average(Recorder& r, const std::string& u1, const std::string& f) const;
  // For the marker IB (nothing above changed): the divergence D f of the
  // named three-component field into the cell array `out` with cg_init's arithmetic, zero on the dead cells of a
  // bounded grid (no sigma, no sign); the weighted gradient w_d G_d phi of the cell array `phi` into the named
  // three-component field `out` with project's arithmetic (the weights 1 on a unit tile), without the subtraction.
  void record_divergence(Recorder& r, const std::string& field, double* out) const;
  void record_gradient(Recorder& r, const double* phi, const std::string& out) const;
  // The same on the caller's arrays (K-IB4): three face arrays in, cell array out; cell
  // array in, three face arrays out.
  void record_divergence(Recorder& r, const double* f0, const double* f1, const double* f2, double* out) const;
  void record_gradient(Recorder& r, const double* phi, double* g0, double* g1, double* g2) const;
  // The number of the CG start's partial sums ("part_bb", "part_rr"), for a module that owns the solve.
  int start_parts() const;

 private:
  friend class FlowGroup;
  struct Impl;
  std::unique_ptr<Impl> im;
};

// N partitions (FlowConfig::part) of one periodic flow
// stepped as one. Loopback (no devices, or all the same): every partition on one device, one CUDA graph per step;
// peer: one partition per device, one graph per device. Each launch of the step is recorded for every partition in
// turn (the recipe's Collect order), with the halo copies and partial-sum gathers of poisson3d::Group between them and the
// pressure solves recorded by poisson3d::Group::record_solve. The result equals one Flow's with the same lz bit for bit.
class FlowGroup {
 public:
  explicit FlowGroup(const std::vector<FlowConfig>& parts, const std::vector<int>& devices = {});
  // MG3f: a group over flows owned elsewhere (each with FlowConfig::part, for example the flows of
  // the partitions of a Rigid), which must outlive the group. Their modules' launches are recorded with the copies
  // the modules ask for (Module::group_exchange).
  explicit FlowGroup(const std::vector<Flow*>& flows, const std::vector<int>& devices = {});
  ~FlowGroup();
  FlowGroup(const FlowGroup&) = delete;
  FlowGroup& operator=(const FlowGroup&) = delete;
  int parts() const;
  Flow& part(int i);
  void select(int i) const;
  // After every partition's uploads: prepares them, gathers the start's outflow maxima, records the step.
  void prepare();
  // The initial outflow maxima (after a new state): each partition's own, then gathered.
  void refresh();
  void advance(int nsteps);

 private:
  struct GImpl;
  std::unique_ptr<GImpl> g;
};

}  // namespace fluidcraft::step3d
