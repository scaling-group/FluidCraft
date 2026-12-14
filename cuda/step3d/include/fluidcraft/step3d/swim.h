// Swimmers on the 3D core: the geometry of up to four swimmers of
// fluidcraft.ref.swimmer3d on their shared window, in the core's axis order (the reference's x, y, z), and the assembly of
// the BDIM data there (mu0 with the weak-link pinning, mu1 n, sigma, the owner of every face, the block-diagonal mass
// matrix and the momentum correction of u_def), recorded as a module of the core's flow (S2 and S3). Host API, plain
// C++.
//
// Window arrays (names for get()): "dist" [4][cells] (faces across x, y, z, then the centres), "foot" [4][cells],
// "nrm" [3][3][cells] (face set, component x, y, z), "udef" [3][cells], "mu0" [3][cells], "mu1n" [3][3][cells],
// "sigma", "fluidc" [cells], "own" (uint8 [4][cells]). Uploads: "table" (float64 [bodies][rows][6][nodes]: body-frame
// x, y, tangent angle and their rates), "width" (float64 [nodes]), "frac" (float64 [samples], a host parameter).

#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "flow.h"

namespace fluidcraft::step3d {

struct SwimConfig {
  int n[3] = {0, 0, 0};       // grid cells, x, y, z
  double h = 0.0;
  double eps = 0.0;           // BDIM half width
  int win[3] = {0, 0, 0};     // the shared window
  int bwin[3] = {0, 0, 0};    // one body's window (the escape check)
  int bodies = 1;
  int dofs = 0;               // free modes per body: 0 (prescribed motion), 4 or 6
  int sigma = 1;
  double weak_link = 0.0;     // > 0: pin weakly linked live cells (free bodies only)
  int link_sweeps = 6;
  double contact_cells = 2.0; // a point within eps + contact_cells h of two bodies is a contact
  int cull = 1;
  // the swimmer (fluidcraft.ref.swimmer3d): midline nodes, spacing, length, profile (w_h, s_b, s_t, w_t, a, b), sampling
  int nodes = 0;
  double ds = 0.0, length = 1.0;
  double prof[6] = {0.04, 0.04, 0.95, 0.01, 0.51, 0.08};
  int samples = 24, golden = 20, newton = 4, bisect = 100;
  double bracket = 3.0;
  int rows = 0;               // rows of each body's kinematics table
};

// The step of swimmers on the core's flow (S2: one swimmer with a prescribed motion; S3: free bodies): the
// time step, the following window (fluidcraft.ref.fringe: per direction the zone's offset from the centre, its half width;
// rate = dt / tau, reset for tau = 0), the rows of the step record kept on the device.
struct SwimRun {
  int fringe_on[3] = {0, 0, 0};
  double fringe_ahead[3] = {0, 0, 0};
  double fringe_half[3] = {1, 1, 1};
  double fringe_rate = 0.0;
  int fringe_reset = 0;
  int hist_cap = 1024;
  // free bodies (S3): density ratios, the generalized external force over rho_f (all bodies' modes in a row), the
  // influence policy (0: both stages solve; 1: "reuse", stage 2 reuses the stored functions with one V-cycle), stage 1
  // linearized about 2 q - q_prev (predict), the residual of reused functions reported (report)
  double dens[4] = {1.0, 1.0, 1.0, 1.0};
  double force[24] = {};
  int influence = 0;
  int predict = 0;
  int report = 1;
  // power: the work each body does on the fluid in a step, appended to the record (one value per body); free
  // bodies only. fringe_body: several bodies, the following window centred on this body (-1: the middle of the
  // centres' bounding box)
  int power = 0;
  int fringe_body = -1;
};

// The flow (FlowConfig: all periodic, fixed step, production buffers; moving and module_start are set here) plus the
// swimmers' module: at the pre-step point the following window and the stage's pose; at every stage's pre-stage the
// geometry on the window, the Poisson weights of the window (the previous window cleared), the
// hierarchy by Galerkin passes and the coarsest inverse, the fluid sum; at immerse the mixing on the window; at compat
// the projection's right-hand side made compatible (the imbalance spread over the fluid in proportion to mu0); at the
// elliptic start the CG start; the flow solves and projects. Buffers: the flow's ("u0..2", "x2", ...) and the
// geometry's (the window arrays above). The record of a step: t, the two pressure solves' iterations and relative residuals,
// the two imbalances, the fluid sum, contact points, escape, step.
class Swim {
 public:
  Swim(const FlowConfig& fc, const SwimConfig& sc, const SwimRun& run);
  ~Swim();
  Swim(const Swim&) = delete;
  Swim& operator=(const Swim&) = delete;

  Flow& flow();
  void set(const std::string& name, const void* host, size_t bytes, int elem);
  // Part of a geometry buffer from byte offset on (the gait control rewrites rows of the kinematics table "table")
  void set_part(const std::string& name, size_t offset, const void* host, size_t bytes, int elem);
  void get(const std::string& name, void* host, size_t bytes) const;
  void prepare();
  void set_state(const std::vector<double>& xc, const std::vector<double>& yaw, double t, int step);
  // set_state and the generalized velocities q, q_prev (all bodies' modes in a row)
  void set_bodies(const std::vector<double>& xc, const std::vector<double>& yaw, const std::vector<double>& q,
                  const std::vector<double>& q_prev, double t, int step);
  // [t, step, per body x, y, z, yaw, q (m), q_prev (m), first contact step, first escape step, escape body]
  std::vector<double> state() const;
  // The control: a generalized force over rho_f per mode (all bodies' modes in a row), added to the run's force
  // from the next step on, until it is set again (zero at creation).
  void set_control(const std::vector<double>& force);
  void advance(int nsteps);
  // Report only (S4): the wall time in ms of one stage's geometry and hierarchy (the PreStage launches, host-driven,
  // the mean of reps after one warm-up) at the current state. It rewrites the stage's geometry and weights: for timing
  // at the end of a run.
  double geometry_ms(int reps);
  std::vector<double> history(int n) const;
  int history_width() const;
  std::vector<std::string> recipe() const;
  std::string describe() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> im;
};

}  // namespace fluidcraft::step3d
