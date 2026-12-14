// The marker-IB coupler on the 3D core: a module that owns the
// pressure solve of every flow stage (FlowConfig::module_solve) and solves the stage's (phi, F) by one unnested,
// restarted FGMRES(m) with the block lower-triangular preconditioner of fluidcraft.ref.markers.block_fgmres: one V-cycle of the
// flow's poisson3d solver for the pressure block (then the live constant removed, Config::compatible), (B~ + C)^-1 for
// the marker block, B~ looked up from the table of fluidcraft.ref.markers.lattice_green. The discrete system and the residual measure
// are those of fluidcraft.ref.markers.block_fgmres.solve_stage; the strong coupling with a beam (structure = 1) that of the block
// version of fluidcraft.ref.markers.ib.make_ib_fsi.
//
// Host-driven (FlowConfig::host = 1): the Hessenberg matrix and the Givens rotations of FGMRES, the structure's
// Newton iteration and its dense algebra (free unknowns only) run on the host in float64; every field and marker
// vector stays on the device. Inner products: one partial sum per block of a fixed partition, summed on the host in
// a fixed order (deterministic). (B~ + C) is assembled on the device (one thread per entry, fixed order), factored by
// a dense Cholesky in one block and solved by one thread in a fixed order (M n <= 2048).
//
// Only 2D cases for now: n[0] even and periodic, every field uniform along axis 0; marker j is K =
// n[0] / 2 device markers with one force, at x0 = (2 c + 1) h, where the Roma weights along axis 0 are 1/2 on planes
// 2 c and 2 c + 1 (E^T is half the 2D one; E, averaged over the copies, the 2D one); the markers' unknowns are along
// axes 1 and 2. The caller scales the 2D table and c0 by 1/2 and reads F / 2.

#pragma once

#include <memory>
#include <vector>

#include "fluidcraft/step3d/flow.h"
#include "fluidcraft/step3d/ib_markers.h"
#include "fluidcraft/step3d/ib_beam.h"
#include "fluidcraft/step3d/recipe.h"

namespace fluidcraft::step3d {

// The B~ table (fluidcraft.ref.markers.lattice_green.Table) of a 2D box: responses (q^2, 2 source directions, 2 components, n0, n1).
struct IbTable {
  int q = 4;
  double radius = 0.0;          // length units
  int shape[2] = {0, 0};        // the box's stored cells
  int ghost[2] = {0, 0};
  double centre[2] = {0.0, 0.0};
  std::vector<double> responses;
};

struct IbCoupleConfig {
  // the flow's grid (the caller's FlowConfig and poisson3d::Config): stored cells, ghost layers, periodic axes, spacing;
  // compatible: the flow's poisson3d solver projects the live constant (Config::compatible)
  int n[3] = {0, 0, 0};
  int ghost[3] = {0, 0, 0};
  int periodic[3] = {1, 1, 1};
  double h = 0.0;
  int compatible = 0;
  int markers = 0;              // M
  std::vector<int> active;      // (M,) 1: in the constraint
  double tol = 1e-6;            // FGMRES: |r| <= tol in the scaled residual (fluidcraft.ref.markers.block_fgmres)
  int m = 10, max_cycles = 20;
  IbTable table;
  // structure = 1: the beam (marker j's unknowns marker_dofs[2 j], marker_dofs[2 j + 1] in q), generalized-alpha
  int structure = 0;
  IbBeamConfig beam;            // the internal force and tangent (IbBeam::internal)
  std::vector<double> mass;     // (nq, nq)
  std::vector<double> load;     // (nq,), constant in time
  std::vector<int> marker_dofs; // (M, 2)
  double am = 0.0, af = 0.0, gamma = 0.5, beta = 0.25, dt = 0.0;
  double c0 = 0.0;              // rho_f h^2 / dt
  double nl_tol = 1e-7;
  int nl_maxit = 20;
  // (option (ii); 0 leaves everything as it was): 1 solves each stage-2
  // iteration's structure update dq as a third FGMRES block (fluidcraft.ref.markers.block_fgmres.solve_stage3), with the added mass
  // K_eff = K^ + c0 c1 Sf B~^-1 Sf^T in the preconditioner, instead of eliminating dq through K^-1 (which fails when
  // K^ turns indefinite, a light structure under compression).
  int block3 = 0;
};

// What one step did.
struct IbStepInfo {
  int stage1_krylov = 0;            // FGMRES iterations of stage 1
  std::vector<int> krylov;          // of each stage-2 solve (one per nonlinear iteration)
  std::vector<double> rel;          // |dq| / |X| of each nonlinear iteration
  int vcycles = 0;                  // V-cycles of the step (one per preconditioner application)
  double true_residual = 0.0;       // the largest |b - A x| (scaled) after a solve
  int nonlinear = 0;
  int converged = 1;
};

class IbCoupler final : public Module {
 public:
  // flow: host = 1, module_solve = 1, a 2D case (n[0] even, periodic); add the coupler to the flow before prepare().
  IbCoupler(const Flow& flow, const IbCoupleConfig& c);
  ~IbCoupler() override;
  const char* name() const override { return "ib"; }
  void record(const Point& p, Recorder& r) override;

  // Prescribed markers (structure = 0): positions and velocities (M, 2) along axes 1, 2, used by both stages.
  void set_markers(const std::vector<double>& X, const std::vector<double>& V);
  // The structure's state (structure = 1).
  void set_structure(const std::vector<double>& q, const std::vector<double>& v, const std::vector<double>& a);
  void structure(std::vector<double>& q, std::vector<double>& v, std::vector<double>& a) const;
  // The marker unknowns of the last stage solves (M, 2): F1 (stage 1), F2 (stage 2; the next step's start).
  std::vector<double> forces(int stage) const;
  void set_forces(const std::vector<double>& F2);
  const IbStepInfo& last() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> im;
};

}  // namespace fluidcraft::step3d
