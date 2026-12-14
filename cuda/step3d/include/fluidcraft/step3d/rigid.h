// Moving rigid bodies on the bounded flow of the 3D core: the step of
// fluidcraft.ref.free_body.make_coupled_step with bc (one free rigid
// body, six degrees of freedom, walls = None) as the core's flow (flow.h, FlowConfig::moving = 1) plus one
// module that records, at the points of the core's step,
//
//   pre-step        the body's first stage (geometry at the state's centre, v* = q)
//   pre-stage       the stage's Poisson weights (mu0 times the face weights), poisson3d's refresh, the coarse
//                   levels by Galerkin passes on the device, the coarsest level's deflated inverse
//   immerse         the mixing of the filled candidate with the body velocity v*, its impulse; the mixed field
//                   filled again (prescribed faces kept) and, in stage 2, averaged with u1
//   elliptic solve  after the pressure: one influence solve per unknown (CG from zero)
//   couple          the mass matrix, the impulses and their derivatives; the Schur system with the stops (one thread)
//   project         after the core's projection: u += sum dv_k (w_k - mu G phi_k), phi += sum dv_k phi_k
//   post-stage 1    the second stage's positions, v*, q_base, the impulse so far, the stage's stops
//   post-step       q_(n+1), the positions, the fluid's force, the record of the step
//
// so that the whole step is one CUDA graph (FlowConfig::host = 0) or the same launches from the host (1). The
// bodies are free spheres or boxes hinged about fixed axes (V3). Host API, plain C++.

#pragma once

#include <memory>
#include <string>
#include <vector>
#include <limits>

#include "flow.h"

namespace fluidcraft::step3d {

// One body: shape 0 a free sphere (radius; six unknowns, V and Omega about its centre; force: the generalized
// external force over rho_f), shape 1 a box hinged about a fixed axis (half sizes hs along its axes e0 and its
// centre c0 relative to the hinge at angle 0; the hinge point and unit axis; one unknown, the angular velocity
// about the axis; force[0]: the external torque over rho_f; the stops lower <= angle <= upper, +-infinity: none),
// shape 2 a fixed tube (fluid inside) of `radius` about the line through c0 along the unit axis, at rest, no unknown,
// the first body when present (it plays the walls of fluidcraft.ref.hinged). `form` 1 (V4): a hinged body is a curved
// leaflet (fluidcraft.ref.hinged.leaflet_sdf, its 18 numbers in par; hs unused), the fixed walls an aortic root with a valve
// housing (fluidcraft.ref.hinged.root_sdf about `axis`, its 16 numbers in par; radius and c0 unused).
constexpr int kRigidPar = 20;
struct RigidBody {
  int shape = 0;
  int form = 0;
  double par[kRigidPar] = {};
  double radius = 0.0;
  double hs[3] = {0, 0, 0}, c0[3] = {0, 0, 0};
  double e0[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  double hinge[3] = {0, 0, 0}, axis[3] = {0, 0, 1};
  double lower = -1e300, upper = 1e300;
  double density_ratio = 1.0;
  double force[6] = {0, 0, 0, 0, 0, 0};
};

struct RigidConfig {
  std::vector<RigidBody> bodies;  // at most 4, at most 8 unknowns in all
  double eps = 0.0;               // BDIM half width (eps_cells * h)
  int hist_cap = 4096;            // steps of the record kept on the device
  // Widths in cells of the level-0 region about the moving bodies
  // that each rebuild recomputes (the union of the bands at two rebuilds must fit); 0, 0, 0: every rebuild whole.
  int region[3] = {0, 0, 0};
};

class Rigid {
 public:
  Rigid(const FlowConfig& fc, const RigidConfig& rc);
  ~Rigid();
  Rigid(const Rigid&) = delete;
  Rigid& operator=(const Rigid&) = delete;

  Flow& flow();
  void prepare();
  // The bodies' state: q and q_prev (K unknowns each, in body order), the sphere centres (3 per body; any value
  // for a box) and the hinge angles (1 per body; any value for a sphere), time, step count.
  void set_body(const std::vector<double>& q, const std::vector<double>& q_prev, const std::vector<double>& xc,
                const std::vector<double>& theta, double t, int step);
  // The control: a generalized force over rho_f per unknown (K entries, body order), added to the bodies' own
  // external force from the next step on, until it is set again (zero at creation). It lives with the bodies'
  // state on the device, so snapshot, restore and copy_state_from carry it; the recorded step is unchanged.
  void set_control(const std::vector<double>& force);
  // [q (K), q_prev (K), xc (3 per body), theta (per body), t, step, force (K), stop (K), side (K)]
  std::vector<double> body() const;
  void advance(int nsteps);
  // Rows of history_width() doubles for the last n steps (rigid.cuh, step_end): t, q, force, stop, side, q_prev
  // (8 each), sphere centres (4 x 3), hinge angles (4), iterations of the two stages' solves (pressure, then one
  // influence function per unknown; 9 each), their relative residuals.
  std::vector<double> history(int n);
  int history_width() const;
  // Per coarse level, the blocks stored by the last rebuild (-1 for
  // a level not stored by blocks).
  std::vector<int> block_counts() const;
  // The state a step carries (the flow's, the bodies', the
  // record) aside, back, or from another Rigid of the same configuration; the last step's solve records.
  void snapshot();
  void restore();
  void copy_state_from(const Rigid& other);
  std::vector<double> last_solves() const;
  // M2a: the uniform stencil of block-stored level k on the device (125 values of the cycle precision; the same as the
  // solver's "uni<k>"), before prepare().
  void set_block_uni(int k, const void* host, size_t bytes);
  // M2a: the float64 level k rebuilt on the device for the stored state, sampled at cell (1, 2, 4) of each block
  // ([blocks][125]); before prepare(), after set_body().
  std::vector<double> level_samples(int k);
  std::vector<std::string> recipe() const;
  std::string describe() const;

 private:
  friend class RigidGroup;
  struct Impl;
  std::unique_ptr<Impl> im;
};

// N partitions (FlowConfig::part with the matching
// poisson3d partition) of one flow with moving rigid bodies, stepped as one by a FlowGroup over their flows: loopback (all on
// one device) or peer (one partition per device). Each partition evaluates the bodies' geometry by global cell, sums
// over its own cells and rebuilds the coarse levels from the whole grid's weights; the bodies' state is the same on
// every partition. The result equals one Rigid's with the same lz bit for bit (criteria R3, R4).
class RigidGroup {
 public:
  RigidGroup(const std::vector<FlowConfig>& flows, const std::vector<RigidConfig>& rigids,
             const std::vector<int>& devices = {});
  ~RigidGroup();
  RigidGroup(const RigidGroup&) = delete;
  RigidGroup& operator=(const RigidGroup&) = delete;
  Rigid& part(int i);
  void select(int i) const;
  // After every partition's uploads and set_body(): prepares the flows, records the step, rebuilds the levels.
  void prepare();
  void advance(int nsteps);

 private:
  std::vector<std::unique_ptr<Rigid>> parts_;
  std::vector<int> dev_;
  std::unique_ptr<FlowGroup> fg_;
  bool prepared_ = false;
};

}  // namespace fluidcraft::step3d
