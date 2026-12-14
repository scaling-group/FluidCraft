// The step driver of the 3D core: the points of a step, the three modes of a Recorder, the recipe
// as one CUDA graph (include/fluidcraft/step3d/recipe.h).

#include <stdexcept>
#include <string>
#include <vector>

#include "fluidcraft/step3d/recipe.h"
#include "fluidcraft/graph_compat.h"

namespace fluidcraft::step3d {

namespace {

void check(cudaError_t e, const char* what, int line) {
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error at step3d/recipe.cu:") + std::to_string(line) + " (" + what +
                             "): " + cudaGetErrorString(e));
  }
}
#define CK(x) check((x), #x, __LINE__)

std::vector<Point> make_points() {
  const Sub subs[] = {Sub::PreStage,      Sub::Candidate,     Sub::Fill,   Sub::Immerse, Sub::Compat,
                      Sub::EllipticStart, Sub::EllipticSolve, Sub::Couple, Sub::Project, Sub::PostStage};
  std::vector<Point> v;
  v.push_back({Slot::PreStep, -1, Sub::None});
  v.push_back({Slot::Scalar, 0, Sub::None});
  for (int stage = 0; stage < 2; ++stage)
    for (Sub s : subs) v.push_back({Slot::Flow, stage, s});
  v.push_back({Slot::Scalar, 1, Sub::None});
  v.push_back({Slot::PostStep, -1, Sub::None});
  return v;
}

}  // namespace

const std::vector<Point>& step_points() {
  static const std::vector<Point> points = make_points();
  return points;
}

const char* slot_name(Slot s) {
  switch (s) {
    case Slot::PreStep: return "pre-step";
    case Slot::Scalar: return "scalar";
    case Slot::Flow: return "flow";
    case Slot::PostStep: return "post-step";
  }
  return "?";
}

const char* sub_name(Sub s) {
  switch (s) {
    case Sub::None: return "";
    case Sub::PreStage: return "pre-stage";
    case Sub::Candidate: return "candidate";
    case Sub::Fill: return "fill";
    case Sub::Immerse: return "immerse";
    case Sub::Compat: return "compat";
    case Sub::EllipticStart: return "elliptic-start";
    case Sub::EllipticSolve: return "elliptic-solve";
    case Sub::Couple: return "couple";
    case Sub::Project: return "project";
    case Sub::PostStage: return "post-stage";
  }
  return "?";
}

void Recorder::launch(const std::string& name, double bytes, const std::function<void(cudaStream_t)>& f) {
  if (mode_ == Mode::Collect) {
    Launch l{name, bytes, f, false};
    l.point = point_;
    l.mod = mod_;
    recs_.push_back(std::move(l));
    return;
  }
  f(q_);
  CK(cudaGetLastError());
}

// Capture: poisson3d's start (fold of the partial sums, CG state, condition), the loop as a conditional
// WHILE node whose body poisson3d records on q2, poisson3d's result copy.
// Host: poisson3d's host loop, then the result to the device. Collect: a marker (the field kernels only).
void Recorder::solve(const Solve& s) {
  if (mode_ == Mode::Collect) {
    Launch l{"cg_solve", 0.0, nullptr, true};
    l.sv = s;
    l.point = point_;
    l.mod = mod_;
    recs_.push_back(std::move(l));
    return;
  }
  if (mode_ == Mode::Host) {
    if (s.from_x) throw std::logic_error("Recorder::solve: from_x has no host-driven path yet (Capture only)");
    double res3[3] = {0.0, 0.0, 0.0};
    s.solver->host_solve(q_, s.part_bb, s.part_rr, s.nparts, s.tol, s.x, res3);
    CK(cudaMemcpyAsync(s.res, res3, sizeof(res3), cudaMemcpyHostToDevice, q_));
    CK(cudaStreamSynchronize(q_));
    return;
  }
  cudaStreamCaptureStatus cst;
  cudaGraph_t cap = nullptr;
  const cudaGraphNode_t* deps = nullptr;
  size_t nd = 0;
  CK(fluidcraft::capture_info(q_, &cst, &cap, &deps, &nd));
  if (cst != cudaStreamCaptureStatusActive) throw std::logic_error("Recorder::solve: Capture needs a capturing stream");
  cudaGraphConditionalHandle h;
  CK(cudaGraphConditionalHandleCreate(&h, cap, 0, 0));
  if (s.from_x) s.solver->record_start_x(q_, s.x, h);
  else s.solver->record_start(q_, s.part_bb, s.part_rr, s.nparts, s.tol, h);
  CK(fluidcraft::capture_info(q_, &cst, &cap, &deps, &nd));
  cudaGraphNodeParams np{};
  np.type = cudaGraphNodeTypeConditional;
  np.conditional.handle = h;
  np.conditional.type = cudaGraphCondTypeWhile;
  np.conditional.size = 1;
  cudaGraphNode_t node;
  CK(fluidcraft::graph_add_node(&node, cap, deps, nd, &np));
  CK(fluidcraft::update_capture_dependencies(q_, &node, 1, cudaStreamSetCaptureDependencies));
  cudaGraph_t bodyg = np.conditional.phGraph_out[0];
  CK(cudaStreamBeginCaptureToGraph(q2_, bodyg, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed));
  s.solver->record_body(q2_, h, s.x);
  CK(cudaStreamEndCapture(q2_, &bodyg));
  s.solver->record_result(q_, s.res);
}

std::vector<Launch> Recorder::take() {
  std::vector<Launch> out;
  out.swap(recs_);
  return out;
}

void Recipe::record(Recorder& r) const {
  for (const Point& p : step_points())
    for (const auto& m : mods_) {
      r.at(p, m.get());
      m->record(p, r);
    }
}

cudaGraphExec_t Recipe::capture(cudaStream_t q, cudaStream_t q2) const {
  cudaGraph_t graph;
  CK(cudaStreamBeginCapture(q, cudaStreamCaptureModeRelaxed));
  try {
    Recorder r(Mode::Capture, q, q2);
    record(r);
  } catch (...) {
    cudaGraph_t junk = nullptr;
    cudaStreamCaptureStatus st2 = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(q2, &st2);
    if (st2 != cudaStreamCaptureStatusNone) cudaStreamEndCapture(q2, &junk);
    junk = nullptr;
    cudaStreamEndCapture(q, &junk);
    if (junk) cudaGraphDestroy(junk);
    cudaGetLastError();
    throw;
  }
  CK(cudaStreamEndCapture(q, &graph));
  cudaGraphExec_t exec = nullptr;
  CK(cudaGraphInstantiate(&exec, graph, 0));
  CK(cudaGraphDestroy(graph));
  return exec;
}

void Recipe::run_host(cudaStream_t q, cudaStream_t q2) const {
  Recorder r(Mode::Host, q, q2);
  record(r);
}

std::vector<Launch> Recipe::collect(cudaStream_t q) const {
  Recorder r(Mode::Collect, q, nullptr);
  record(r);
  return r.take();
}

}  // namespace fluidcraft::step3d
