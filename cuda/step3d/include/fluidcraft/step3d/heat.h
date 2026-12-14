// The temperature module of the 3D core and the core's
// temperature-only configuration. Host API.
//
// The module is the H1 temperature step (cuda/heat3d at tag h1-reference) moved
// onto the step driver of recipe.h: one step of fluidcraft.ref.heat.make_stages (conduction, u = None) on a 3D
// grid, recorded at the driver's points
//
//   scalar 1    fill(T), stage1 (i0 = D(kappa G T), the right-hand side, Y = T), the solve of
//               (C / (gamma dt) - L) Y = rhs1 by cuda/poisson3d in shift mode, fill(Y)
//               (explicit conduction: fill(T), ex1, fill(Y))
//   scalar 2    stage2 (i1, the right-hand side, T = Y), the second solve with T as the iterate
//               (explicit conduction: ex2)
//   post-step   the step's history (iterations, r.r and b.b of the two solves)
//
// which are the launches of H1's record_step in its order, with the same kernels, arguments and launch
// shapes. The temperature-only configuration (class Heat) is a recipe with this module alone: the scalar
// points and the end of the step, as one CUDA graph per step.
//
// Cells are float64, (n0, n1, n2) row-major, axis 2 fastest; a face quantity lives on the lower face of its
// cell (fluidcraft.ref.grid). Bounded directions carry ghost layers, filled from per-plane tables (fill:
// T_ghost = add + sign T_mirror, fluidcraft.ref.heat.make_fill).
//
// Plain C++ (no CUDA language features), so that a module compiled by the host compiler can include it.

#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace fluidcraft::poisson3d {
struct Config;
}

namespace fluidcraft::step3d {

class Flow;  // flow.h

struct HeatConfig {
  int n[3] = {0, 0, 0};          // stored cells, ghost layers included
  double h = 0.0;
  int periodic[3] = {1, 1, 1};   // 0: bounded direction with ghost layers
  int ghost[3] = {0, 0, 0};      // ghost layers per side of each bounded direction
  int implicit = 1;              // 1: implicit conduction (two solves, cuda/poisson3d); 0: explicit Heun
  double dt = 0.0;
  // the scalars of the reference's expressions, computed on the host as the reference computes them:
  // c[0] = dt, c[1] = (1 - gamma) dt, c[2] = gamma dt, c[3] = 0.5 dt, c[4] = 0.5 - gamma
  double c[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
  int has_source = 0;            // 0: the source is zero (not read)
  int has_b0 = 0;                // 0: b0 is zero (not read)
  int hist = 1024;               // steps kept in the history
  // per bounded direction d, side s, layer j (1, 2): the cell offset from the ghost to its mirror
  int shift[3][2][2] = {};
  int layers[3] = {0, 0, 0};     // layers filled per side (min(ghost, 2)); 0 for periodic directions
  // convection -c_f D(u T^) (the coupled step; implicit conduction only): 0 none (conduction, C5); 1 with the
  // velocity of a coupled flow (couple()) or, temperature-only, uploaded face fields "ua0..2" (stage 1) and
  // "ub0..2" (stage 2; frozen = 1: "ua" for both stages)
  int advect = 0;
  int frozen = 0;
  int scheme = 2;                // face value: 0 central, 1 quick, 2 limited QUICK, 3 first-order upwind
  double face_lo = 2.0;          // limited QUICK: 1 + beta and beta (fluidcraft.ref.heat.make_face_quick_limited)
  double face_hi = 1.0;
  double cf = 1.0;               // heat capacity of the fluid (Thermal.cf)
  // Boussinesq force into a coupled flow (fluidcraft.ref.buoyancy.face_force; the flow has force = 2): written at each
  // flow stage's pre-stage point, from T (stage 1) and Y (stage 2)
  int buoyancy = 0;
  double bg[3] = {0.0, 0.0, 0.0};  // -beta g_d
  double t_ref = 0.0;
  // One slab of a grid split along axis 0. n[0] = p_own + 2 p_halo local planes (own planes, then p_halo above,
  // then p_halo below); the kernels work on the own planes and read the halos; p_start and p_n0 place the slab in the grid of p_n0 planes
  // (axis 0 bounded: the ghost fill and the convection's boundary faces by global plane). The solve's configuration
  // has poisson3d::Config::part with the same fields. Temperature-only (no couple()); no diagnostics or single operators.
  int part = 0;
  int p_own = 0, p_start = 0, p_halo = 0, p_n0 = 0;
};

// The temperature-only configuration of the core: the temperature module alone on the step driver.
// The interface is that of H1's fluidcraft::heat3d::Solver.
class Heat {
 public:
  // `pc`: the configuration of the solve (cuda/poisson3d, shift = 1); ignored (may be null) for explicit conduction.
  Heat(const HeatConfig& c, const fluidcraft::poisson3d::Config* pc);
  ~Heat();
  Heat(const Heat&) = delete;
  Heat& operator=(const Heat&) = delete;

  // Named buffers of the module: "T", "Y", "i0" (implicit) or "r0" (explicit), "k0".."k2", "cap", "src",
  // "b0", "free" (uint8), "dmask" (uint8, diagnostics), "held" (uint8), "fadd<d>", "fsign<d>" (fill tables,
  // [side][layer][plane]).
  void set(const std::string& name, const void* host, size_t bytes, int elem);
  void get(const std::string& name, void* host, size_t bytes) const;
  // Buffers of the solve (cuda/poisson3d) by their poisson3d names.
  void pset(const std::string& name, const void* host, size_t bytes, int elem);

  // Couples the temperature to a flow of the core (before prepare() of both; same stored grid): the module joins the
  // flow's recipe (scalar stage 1 reads the state u^n, scalar stage 2 the first-stage velocity u1; with buoyancy it
  // writes the flow's force fields at the pre-stage points). Then prepare() this, then the flow; the flow's advance()
  // steps both, step() here is refused. Keep both objects alive together.
  void couple(Flow& flow);
  // After the uploads: prepares the solve and records the step graph (the recipe, captured; not when coupled).
  void prepare();
  // `count` steps (graph launches), then waits.
  void step(int count);
  // Per step: iterations, r.r and b.b of the two solves (zeros for explicit conduction).
  std::vector<double> history() const;
  void reset_history();

  // Single operators on named buffers (HC-0 (b)): the ghost fill in place; conduct (src filled) into dst;
  // the residual D(kappa G T) + S of fluidcraft.ref.heat.make_operators (u = None) into dst.
  void op_fill(const std::string& name);
  void op_conduct(const std::string& src, const std::string& dst);
  void op_residual(const std::string& src, const std::string& dst);
  // The explicit part E(T, u) = (free ? -D(c_f u T^) : 0) + S of src (filled by the caller) with the stage-1
  // velocity of the module, into dst (advect = 1).
  void op_explicit(const std::string& src, const std::string& dst);
  // Diagnostics of T (filled first): heat rate of the held cells in "dmask" and outside it
  // (-h^3 sum of the residual), min and max of T over the free cells, sum of cap T h^3 over the free cells.
  std::vector<double> diagnostics();

  // Timing: ms per step over `count` graph launches (CUDA events, after the caller's warm-up).
  double time_steps(int count);
  // The module's kernels of one step, each launched `reps` times on its own: name, ms per launch, model bytes.
  std::vector<std::tuple<std::string, double, double>> kernel_bench(int reps);
  // The recipe: for every point of the step, the launches recorded there
  // ("<slot>[ <stage>][ <sub>]: <module>/<launch>", one line per launch, in order).
  std::vector<std::string> recipe() const;
  std::string describe() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> im;
};

}  // namespace fluidcraft::step3d
