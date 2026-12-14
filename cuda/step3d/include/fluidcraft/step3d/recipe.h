// The step driver of the 3D core: one step is a fixed sequence of
// places ("points"), modules record their launches at the points they own, and the driver plays
// the sequence in one of three modes.
//
//   step:  pre-step | scalar stage 1 | flow stage 1 | flow stage 2 | scalar stage 2 | post-step
//   flow stage:  pre-stage, candidate, fill, immerse, compat, elliptic start, elliptic solve,
//                couple, project, post-stage
//
// Modes: Capture records into a stream that is being captured (the whole step becomes one CUDA
// graph; a CG solve becomes poisson3d's start, a conditional WHILE node with poisson3d's loop body, and poisson3d's
// result copy); Host launches directly on a stream that is not captured (a CG solve is poisson3d's
// host_solve; for modules with host logic, debugging and Nsight Compute); Collect keeps every launch
// outside the CG loops as a closure (per-launch timing and the byte model; a solve leaves a marker).
//
// The order of the launches is the order of the points, and at one point the order in which the
// modules were added. Host code (included by .cu files only).

#pragma once

#include <utility>

#include <cuda_runtime.h>

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "fluidcraft/poisson3d/poisson.h"

namespace fluidcraft::step3d {

enum class Slot { PreStep, Scalar, Flow, PostStep };

enum class Sub { None, PreStage, Candidate, Fill, Immerse, Compat, EllipticStart, EllipticSolve, Couple, Project, PostStage };

struct Point {
  Slot slot;
  int stage;  // 0 or 1 for Scalar and Flow, -1 for PreStep and PostStep
  Sub sub;    // Flow only (Sub::None elsewhere)
};

// The points of one step, in order.
const std::vector<Point>& step_points();
const char* slot_name(Slot s);
const char* sub_name(Sub s);

enum class Mode { Capture, Host, Collect };


// A CG solve of the elliptic-solve point: the caller's start kernel (elliptic start) has written x0
// into `x`, r = b - K x0 into the solver's "r", and the per-block partial sums of b.b and r.r.
//
// from_x (poisson3d's shift mode, the temperature): poisson3d's own start from the x0 in `x` and the right-hand side in
// its "rhs" (poisson3d::Solver::record_start_x); part_bb, part_rr, nparts and tol are not read. Capture mode only
// (the host loop of the shift mode is not there yet; Host throws).
struct Solve {
  poisson3d::Solver* solver;
  const double* part_bb;
  const double* part_rr;
  int nparts;
  double tol;
  double* x;    // the iterate
  double* res;  // device double[3]: iterations, r.r, b.b of the solve
  bool from_x = false;
};

// One launch kept by Collect: name, model bytes, the launch on a given stream. A CG solve is kept as
// an entry with `solve` set and no launch (it marks the place; the per-launch timing skips it).
// The solve's parameters (`sv`), the point and the module that recorded the
// entry, for the partitioned step (FlowGroup), which records the solves itself and asks the module for the copies a
// launch calls for (Module::group_exchange).
class Module;
struct Launch {
  std::string name;
  double bytes;
  std::function<void(cudaStream_t)> run;
  bool solve = false;
  Solve sv{};
  Point point{Slot::PreStep, -1, Sub::None};
  const Module* mod = nullptr;
};

class Recorder {
 public:
  // q: the step's stream; q2: a second stream, on which Capture records the CG loop bodies.
  Recorder(Mode mode, cudaStream_t q, cudaStream_t q2) : mode_(mode), q_(q), q2_(q2) {}
  Mode mode() const { return mode_; }
  cudaStream_t stream() const { return q_; }
  // A launch (or any other work on the stream, such as a copy) of a module.
  void launch(const std::string& name, double bytes, const std::function<void(cudaStream_t)>& f);
  void solve(const Solve& s);
  // Collect: the launches kept so far (the list is emptied).
  std::vector<Launch> take();
  // MG3f: the point and the module recording next (set by Recipe::record; kept with each Collect entry).
  void at(const Point& p, const Module* m) {
    point_ = p;
    mod_ = m;
  }

 private:
  Mode mode_;
  cudaStream_t q_, q2_;
  std::vector<Launch> recs_;
  Point point_{Slot::PreStep, -1, Sub::None};
  const Module* mod_ = nullptr;
};

// The copies between the partitions of a step (FlowGroup)
// that one launch of a module calls for: halos of fine-level cell buffers of 8-byte values (pointer, planes on each
// side) and partial sums in arrays of the global size (array, offset, length in doubles), in the same order on every
// partition.
struct Exchange {
  std::vector<std::pair<void*, int>> halo;
  struct Seg {
    double* p;
    int off, len;
  };
  std::vector<Seg> gather;
};

class Module {
 public:
  virtual ~Module() = default;
  virtual const char* name() const = 0;
  // Records this module's launches at point p (nothing at the points it does not own).
  virtual void record(const Point& p, Recorder& r) = 0;
  // The device memory this module carries from one step to the
  // next (pointer, bytes), for Flow::snapshot, restore and copy_state_from. 0: the module carries none (default).
  virtual void carried(std::vector<std::pair<void*, size_t>>& out) const { (void)out; }
  // M-L0: called after this flow's state was restored or copied from another flow (a module that keeps state derived
  // from the carried one rebuilds it here). Nothing by default.
  virtual void after_state_change() {}
  // MG3f: on a partition (FlowConfig::part), the copies launch `name` (recorded at point p) calls for once every
  // partition has run it. Nothing by default.
  virtual void group_exchange(const std::string& name, const Point& p, Exchange& ex) const {
    (void)name;
    (void)p;
    (void)ex;
  }
};

class Recipe {
 public:
  void add(std::shared_ptr<Module> m) { mods_.push_back(std::move(m)); }
  const std::vector<std::shared_ptr<Module>>& modules() const { return mods_; }
  // Every point in order; at each point every module in the order added.
  void record(Recorder& r) const;
  // The step as one CUDA graph: capture on q (q2 records the CG loop bodies), instantiate. The capture is
  // ended (and the partial graph dropped) when a module throws.
  cudaGraphExec_t capture(cudaStream_t q, cudaStream_t q2) const;
  // One step in Host mode.
  void run_host(cudaStream_t q, cudaStream_t q2) const;
  // Every launch of one step outside the CG loops (Collect mode).
  std::vector<Launch> collect(cudaStream_t q) const;

 private:
  std::vector<std::shared_ptr<Module>> mods_;
};

}  // namespace fluidcraft::step3d
