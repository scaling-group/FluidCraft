// The temperature module of the 3D core and its temperature-only configuration (include/fluidcraft/step3d/heat.h).
//
// Moved from cuda/heat3d/src/solver.cu at tag h1-reference. What changed is only where the launches
// are recorded: H1's Impl::record_step becomes the record() of a module on the driver of recipe.h, and the
// step graph is the driver's capture of a recipe with this module alone. The module records exactly the
// launches of H1's record_step, with the same kernels, arguments and launch shapes, in the same order:
//
//   scalar 1    fill(T) (one launch per bounded direction), stage1, the solve (record_start_x, a conditional
//               WHILE node with poisson3d's loop body, record_result), fill(Y); explicit: fill(T), ex1, fill(Y)
//   scalar 2    stage2, the solve with T as the iterate; explicit: ex2
//   post-step   step_end (the history of the step)
//
// The solves go through the driver (Recorder::solve with from_x: poisson3d's shift-mode start from the iterate
// already in x, record_start_x). Capture mode only: poisson3d has no host loop for the shift mode yet, so the
// driver's Host mode refuses.
//
// Convection and coupling (step3d H1; HeatConfig::advect, buoyancy): with advect = 1 the stages are stage1c and
// stage2c (the explicit part E(T, u) = -c_f D(u T^) + S, e0 kept for stage 2) and read the stage-1 velocity u^n and
// the stage-2 velocity u1: the uploaded "ua0..2", "ub0..2" (temperature-only) or, after couple(), the flow's state
// and first-stage fields. Coupled, the module records into the flow's recipe; with buoyancy it also writes the
// flow's force fields at the pre-stage point of each flow stage (from T, then from Y), the order of
// fluidcraft.ref.buoyancy.make_step. Without advect every launch is the one above.

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "fluidcraft/step3d/flow.h"
#include "fluidcraft/step3d/heat.cuh"
#include "fluidcraft/step3d/heat.h"
#include "fluidcraft/step3d/recipe.h"
#include "fluidcraft/poisson3d/poisson.h"

namespace fluidcraft::step3d {

namespace {

void check(cudaError_t e, const char* what, int line) {
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error at step3d/heat.cu:") + std::to_string(line) + " (" + what +
                             "): " + cudaGetErrorString(e));
  }
}
#define CK(x) check((x), #x, __LINE__)

struct Buf {
  void* p = nullptr;
  size_t bytes = 0;
  int elem = 0;
};

int64_t cells3(const int* n) { return static_cast<int64_t>(n[0]) * n[1] * n[2]; }

// What the temperature module reads when it records (after prepare()); owned by the configuration.
struct HeatState {
  HeatConfig c;
  std::unique_ptr<poisson3d::Solver> ps;
  cudaStream_t s = nullptr;   // the step's stream
  cudaStream_t s2 = nullptr;  // the stream on which the driver captures the CG loop bodies
  std::map<std::string, Buf> bufs;
  int64_t cells = 0;
  double* res = nullptr;      // (k1, rr1, bb1, k2, rr2, bb2) of the current step
  double* hist = nullptr;     // [hist][6]
  int* counter = nullptr;
  double* parts = nullptr;    // diagnostics
  int ndiag = 0;
  // convection and coupling (advect, buoyancy)
  const double* vel[2][3] = {{nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr}};  // stage 1, stage 2
  double* force[2][3] = {{nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr}};      // the flow's force fields
  bool coupled = false;

  template <typename P = void>
  P* ptr(const std::string& name) const {
    auto it = bufs.find(name);
    if (it == bufs.end()) throw std::invalid_argument("step3d heat: no buffer " + name);
    return static_cast<P*>(it->second.p);
  }

  heat::Grid grid() const { return heat::Grid{c.n[0], c.n[1], c.n[2], c.h, c.part ? c.p_own : c.n[0]}; }

  heat::Coef coef() const {
    heat::Coef f;
    f.k0 = ptr<double>("k0");
    f.k1 = ptr<double>("k1");
    f.k2 = ptr<double>("k2");
    f.cap = ptr<double>("cap");
    f.src = c.has_source ? ptr<double>("src") : nullptr;
    f.b0 = c.has_b0 ? ptr<double>("b0") : nullptr;
    f.free = ptr<unsigned char>("free");
    return f;
  }

  unsigned blocks() const { return static_cast<unsigned>(std::min<int64_t>((cells + 255) / 256, 1 << 20)); }

  // the convection of stage k (0, 1)
  heat::Adv adv(int k) const {
    heat::Adv a;
    a.u0 = vel[k][0];
    a.u1 = vel[k][1];
    a.u2 = vel[k][2];
    a.cf = c.cf;
    a.scheme = c.scheme;
    a.lo = c.face_lo;
    a.hi = c.face_hi;
    for (int d = 0; d < 3; ++d) {
      a.edge_a[d] = c.periodic[d] ? -1 : c.ghost[d];
      a.edge_b[d] = c.periodic[d] ? -1 : c.n[d] - c.ghost[d];
    }
    if (c.part && !c.periodic[0]) {  // MG3e2: the boundary faces of axis 0 by global plane, local where own (else -1)
      const int ga = c.ghost[0], gb = c.p_n0 - c.ghost[0];
      a.edge_a[0] = (ga - c.p_start >= 0 && ga - c.p_start <= c.p_own) ? ga - c.p_start : -1;
      a.edge_b[0] = (gb - c.p_start >= 0 && gb - c.p_start <= c.p_own) ? gb - c.p_start : -1;
    }
    return a;
  }

  // the Boussinesq force written at flow stage k
  heat::Buoy buoy(int k) const {
    heat::Buoy b;
    for (int d = 0; d < 3; ++d) {
      b.bg[d] = c.bg[d];
      b.a[d] = c.bg[d] != 0.0 ? force[k][d] : nullptr;
    }
    b.t_ref = c.t_ref;
    return b;
  }

  heat::Fill fill_of(int d) const {
    heat::Fill f;
    f.d = d;
    f.g = c.ghost[d];
    f.n = c.n[d] - 2 * c.ghost[d];
    f.layers = c.layers[d];
    for (int s_ = 0; s_ < 2; ++s_)
      for (int j = 0; j < 2; ++j) f.shift[s_][j] = c.shift[d][s_][j];
    f.plane = cells / c.n[d];
    f.add = ptr<double>("fadd" + std::to_string(d));
    f.sign = ptr<double>("fsign" + std::to_string(d));
    f.lo = 0;
    f.hi = c.n[d];
    if (c.part && d == 0) {  // MG3e2: the ghost layers of axis 0 by global plane; only those among the own planes
      f.g = c.ghost[0] - c.p_start;
      f.n = c.p_n0 - 2 * c.ghost[0];
      f.hi = c.p_own;
    }
    return f;
  }

  // the ghost fill of every bounded direction on stream q (directions in order)
  void fill(cudaStream_t q, double* t) const {
    for (int d = 0; d < 3; ++d) {
      if (c.periodic[d]) continue;
      const heat::Fill f = fill_of(d);
      const unsigned nb = static_cast<unsigned>(std::min<int64_t>((f.plane + 255) / 256, 1 << 20));
      heat::fill<<<nb, 256, 0, q>>>(grid(), f, t);
      CK(cudaGetLastError());
    }
  }

  // model bytes of the stage kernels (as H1's kernel_bench counts them)
  double extra() const { return (c.has_source ? 8.0 : 0.0) + (c.has_b0 ? 8.0 : 0.0); }
  double n() const { return static_cast<double>(cells); }
  double bytes_stage1() const { return n() * (8 + 24 + 8 + 1 + 24 + extra()); }
  double bytes_stage2() const { return n() * (8 + 8 + 8 + 24 + 8 + 1 + 16 + extra()); }
  double bytes_ex1() const { return n() * (8 + 24 + 8 + 1 + 16 + extra() / 2); }
  double bytes_ex2() const { return n() * (8 + 8 + 24 + 8 + 1 + 16 + extra() / 2); }
  // with convection: three velocities read, e0 written (stage 1) or read (stage 2)
  double bytes_stage1c() const { return bytes_stage1() + n() * 32; }
  double bytes_stage2c() const { return bytes_stage2() + n() * 32; }
  double bytes_buoyancy() const {
    int k = 0;
    for (int d = 0; d < 3; ++d) k += c.bg[d] != 0.0;
    return n() * (8 + 8 * k);
  }
};

// ---------------------------------------------------------------- the module

// The temperature: the two scalar stages of fluidcraft.ref.heat.make_stages (conduction) and the step's history.
class TemperatureModule final : public Module {
 public:
  explicit TemperatureModule(const HeatState& h) : h_(h) {}
  const char* name() const override { return "temperature"; }

  void record(const Point& p, Recorder& r) override {
    if (p.slot == Slot::Scalar && p.stage == 0) {
      double* T = h_.ptr<double>("T");
      double* Y = h_.ptr<double>("Y");
      fill(r, T, "fill_T");
      const heat::Grid g = h_.grid();
      const heat::Coef f = h_.coef();
      const unsigned nb = h_.blocks();
      const double c0 = h_.c.c[0], c1 = h_.c.c[1], c2 = h_.c.c[2];
      if (h_.c.implicit) {
        double* i0 = h_.ptr<double>("i0");
        double* rhs = static_cast<double*>(h_.ps->device("rhs"));
        if (h_.c.advect) {
          double* e0 = h_.ptr<double>("e0");
          const heat::Adv a = h_.adv(0);
          r.launch("stage1c", h_.bytes_stage1c(), [=](cudaStream_t q) {
            heat::stage1c<<<nb, 256, 0, q>>>(g, f, a, c0, c1, c2, T, i0, e0, rhs, Y);
          });
        } else {
          r.launch("stage1", h_.bytes_stage1(), [=](cudaStream_t q) {
            heat::stage1<<<nb, 256, 0, q>>>(g, f, c0, c1, c2, T, i0, rhs, Y);
          });
        }
        solve(r, Y, h_.res);
      } else {
        double* r0 = h_.ptr<double>("r0");
        r.launch("ex1", h_.bytes_ex1(), [=](cudaStream_t q) { heat::ex1<<<nb, 256, 0, q>>>(g, f, c0, T, r0, Y); });
      }
      fill(r, Y, "fill_Y");
    } else if (p.slot == Slot::Scalar && p.stage == 1) {
      double* T = h_.ptr<double>("T");
      double* Y = h_.ptr<double>("Y");
      const heat::Grid g = h_.grid();
      const heat::Coef f = h_.coef();
      const unsigned nb = h_.blocks();
      const double c0 = h_.c.c[0], c2 = h_.c.c[2], c3 = h_.c.c[3], c4 = h_.c.c[4];
      if (h_.c.implicit) {
        double* i0 = h_.ptr<double>("i0");
        double* rhs = static_cast<double*>(h_.ps->device("rhs"));
        if (h_.c.advect) {
          const double* e0 = h_.ptr<double>("e0");
          const heat::Adv a = h_.adv(1);
          r.launch("stage2c", h_.bytes_stage2c(), [=](cudaStream_t q) {
            heat::stage2c<<<nb, 256, 0, q>>>(g, f, a, c0, c3, c2, c4, i0, e0, Y, rhs, T);
          });
        } else {
          r.launch("stage2", h_.bytes_stage2(), [=](cudaStream_t q) {
            heat::stage2<<<nb, 256, 0, q>>>(g, f, c0, c3, c2, c4, i0, Y, rhs, T);
          });
        }
        solve(r, T, h_.res + 3);
      } else {
        double* r0 = h_.ptr<double>("r0");
        r.launch("ex2", h_.bytes_ex2(), [=](cudaStream_t q) { heat::ex2<<<nb, 256, 0, q>>>(g, f, c3, r0, Y, T); });
      }
    } else if (p.slot == Slot::Flow && p.sub == Sub::PreStage && h_.coupled && h_.c.buoyancy) {
      // the force of this flow stage from the temperature of the same stage (T, then Y)
      const double* src = h_.ptr<double>(p.stage == 0 ? "T" : "Y");
      const heat::Grid g = h_.grid();
      const heat::Buoy b = h_.buoy(p.stage);
      const unsigned nb = h_.blocks();
      r.launch(p.stage == 0 ? "buoyancy1" : "buoyancy2", h_.bytes_buoyancy(),
               [=](cudaStream_t q) { heat::buoyancy<<<nb, 256, 0, q>>>(g, b, src); });
    } else if (p.slot == Slot::PostStep) {
      double* res = h_.res;
      double* hist = h_.hist;
      const int cap = h_.c.hist;
      int* counter = h_.counter;
      r.launch("step_end", 0.0, [=](cudaStream_t q) { heat::step_end<<<1, 32, 0, q>>>(res, hist, cap, counter); });
    }
  }

 private:
  // the ghost fill of every bounded direction, one launch per direction
  void fill(Recorder& r, double* t, const char* what) const {
    for (int d = 0; d < 3; ++d) {
      if (h_.c.periodic[d]) continue;
      const heat::Fill f = h_.fill_of(d);
      const heat::Grid g = h_.grid();
      const unsigned nb = static_cast<unsigned>(std::min<int64_t>((f.plane + 255) / 256, 1 << 20));
      r.launch(std::string(what) + std::to_string(d), 0.0,
               [=](cudaStream_t q) { heat::fill<<<nb, 256, 0, q>>>(g, f, t); });
    }
  }

  // a shift-mode solve on the iterate x (poisson3d's start from x0 in x and its "rhs"), result into dst
  void solve(Recorder& r, double* x, double* dst) const {
    Solve sv{h_.ps.get(), nullptr, nullptr, 0, 0.0, x, dst};
    sv.from_x = true;
    r.solve(sv);
  }

  const HeatState& h_;
};

std::string point_label(const Point& p) {
  std::string s = slot_name(p.slot);
  if (p.stage >= 0) s += " " + std::to_string(p.stage + 1);
  if (p.sub != Sub::None) s += std::string(" ") + sub_name(p.sub);
  return s;
}

}  // namespace

// ---------------------------------------------------------------- the temperature-only configuration

struct Heat::Impl {
  HeatState st;
  Recipe recipe;
  std::shared_ptr<TemperatureModule> module;
  cudaGraphExec_t exec = nullptr;
  bool prepared = false;
  int nsteps = 0;

  Impl(const HeatConfig& cfg, const poisson3d::Config* pc) {
    HeatConfig& c = st.c;
    c = cfg;
    st.cells = cells3(c.n);
    if (st.cells <= 0 || !(c.h > 0.0)) throw std::invalid_argument("step3d heat: bad grid");
    for (int d = 0; d < 3; ++d) {
      if (c.periodic[d] && (c.ghost[d] || c.layers[d]))
        throw std::invalid_argument("step3d heat: periodic direction with ghosts");
      if (!c.periodic[d] && (c.ghost[d] < 1 || c.layers[d] < 1 || c.layers[d] > 2 || c.layers[d] > c.ghost[d]))
        throw std::invalid_argument("step3d heat: bounded direction needs ghost layers");
    }
    if (c.hist < 1) throw std::invalid_argument("step3d heat: hist must be positive");
    if (c.advect && !c.implicit) throw std::invalid_argument("step3d heat: convection needs implicit conduction");
    if (c.scheme < 0 || c.scheme > 3) throw std::invalid_argument("step3d heat: scheme must be 0 to 3");
    if (c.buoyancy && !c.advect) throw std::invalid_argument("step3d heat: buoyancy needs convection (a coupled flow)");
    if (c.part) {  // MG3e2
      if (c.p_own < 4 || c.p_halo < 3 || c.n[0] != c.p_own + 2 * c.p_halo || c.p_start < 0 ||
          c.p_start + c.p_own > c.p_n0)
        throw std::invalid_argument("step3d heat: part needs n[0] = p_own + 2 p_halo, p_own >= 4, p_halo >= 3 and "
                                    "p_start + p_own <= p_n0");
      if (c.buoyancy) throw std::invalid_argument("step3d heat: part is temperature-only (no buoyancy)");
      if (c.implicit && (!pc || !pc->part || pc->p_own != c.p_own || pc->p_start != c.p_start ||
                         pc->p_halo != c.p_halo || pc->p_n0 != c.p_n0))
        throw std::invalid_argument("step3d heat: part needs the solve's configuration with the same partition");
    }
    CK(cudaStreamCreateWithFlags(&st.s, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&st.s2, cudaStreamNonBlocking));
    const int64_t cells = st.cells;
    alloc("T", cells, 8);
    alloc("Y", cells, 8);
    alloc(c.implicit ? "i0" : "r0", cells, 8);
    if (c.advect) {
      alloc("e0", cells, 8);
      // the temperature-only velocities (replaced by the flow's when coupled)
      for (int d = 0; d < 3; ++d) alloc("ua" + std::to_string(d), cells, 8);
      if (!c.frozen)
        for (int d = 0; d < 3; ++d) alloc("ub" + std::to_string(d), cells, 8);
      for (int d = 0; d < 3; ++d) {
        st.vel[0][d] = st.ptr<double>("ua" + std::to_string(d));
        st.vel[1][d] = st.ptr<double>((c.frozen ? "ua" : "ub") + std::to_string(d));
      }
    }
    alloc("k0", cells, 8);
    alloc("k1", cells, 8);
    alloc("k2", cells, 8);
    alloc("cap", cells, 8);
    if (c.has_source) alloc("src", cells, 8);
    if (c.has_b0) alloc("b0", cells, 8);
    alloc("free", cells, 1);
    alloc("held", cells, 1);
    alloc("dmask", cells, 1);
    alloc("scratch", cells, 8);
    for (int d = 0; d < 3; ++d)
      if (!c.periodic[d]) {
        const int64_t plane = cells / c.n[d];
        alloc("fadd" + std::to_string(d), 4 * plane, 8);
        alloc("fsign" + std::to_string(d), 4 * plane, 8);
      }
    if (c.implicit) {
      if (!pc) throw std::invalid_argument("step3d heat: implicit conduction needs the solve's configuration");
      for (int d = 0; d < 3; ++d)
        if (pc->n[d] != c.n[d] || pc->periodic[d] != c.periodic[d])
          throw std::invalid_argument("step3d heat: the solve's grid differs");
      if (!pc->shift) throw std::invalid_argument("step3d heat: the solve must be in shift mode");
      st.ps = std::make_unique<poisson3d::Solver>(*pc);
    }
    CK(cudaMalloc(&st.res, 6 * sizeof(double)));
    CK(cudaMemsetAsync(st.res, 0, 6 * sizeof(double), st.s));
    CK(cudaMalloc(&st.hist, 6 * sizeof(double) * static_cast<size_t>(c.hist)));
    CK(cudaMemsetAsync(st.hist, 0, 6 * sizeof(double) * static_cast<size_t>(c.hist), st.s));
    CK(cudaMalloc(&st.counter, sizeof(int)));
    CK(cudaMemsetAsync(st.counter, 0, sizeof(int), st.s));
    st.ndiag = static_cast<int>((cells + heat::kDiagCells - 1) / heat::kDiagCells);
    CK(cudaMalloc(&st.parts, 5 * sizeof(double) * st.ndiag));
    // the zero fills (here and in alloc) are on the step's stream and waited for
    CK(cudaStreamSynchronize(st.s));
    module = std::make_shared<TemperatureModule>(st);
    recipe.add(module);
  }

  ~Impl() {
    if (exec) cudaGraphExecDestroy(exec);
    for (auto& kv : st.bufs) cudaFree(kv.second.p);
    cudaFree(st.res);
    cudaFree(st.hist);
    cudaFree(st.counter);
    cudaFree(st.parts);
    st.ps.reset();
    if (st.s) cudaStreamDestroy(st.s);
    if (st.s2) cudaStreamDestroy(st.s2);
  }

  void alloc(const std::string& name, int64_t n, int elem) {
    Buf b;
    b.bytes = static_cast<size_t>(n) * elem;
    b.elem = elem;
    CK(cudaMalloc(&b.p, std::max<size_t>(b.bytes, 16)));
    CK(cudaMemsetAsync(b.p, 0, std::max<size_t>(b.bytes, 16), st.s));  // waited for at the end of the constructor
    st.bufs[name] = b;
  }

  void build_graph() {
    if (exec) {
      CK(cudaGraphExecDestroy(exec));
      exec = nullptr;
    }
    exec = recipe.capture(st.s, st.s2);
  }

  std::vector<std::string> recipe_lines() const {
    std::vector<std::string> out;
    for (const Point& p : step_points())
      for (const auto& m : recipe.modules()) {
        Recorder r(Mode::Collect, st.s, nullptr);
        m->record(p, r);
        for (auto& l : r.take()) out.push_back(point_label(p) + ": " + m->name() + "/" + l.name);
      }
    return out;
  }
};

Heat::Heat(const HeatConfig& c, const poisson3d::Config* pc) : im(std::make_unique<Impl>(c, pc)) {}
Heat::~Heat() = default;

void Heat::set(const std::string& name, const void* host, size_t bytes, int elem) {
  auto it = im->st.bufs.find(name);
  if (it == im->st.bufs.end()) throw std::invalid_argument("step3d heat: no buffer " + name);
  if (it->second.bytes != bytes || it->second.elem != elem)
    throw std::invalid_argument("step3d heat: size or type mismatch for " + name);
  // on the step's stream and waited for
  CK(cudaMemcpyAsync(it->second.p, host, bytes, cudaMemcpyHostToDevice, im->st.s));
  CK(cudaStreamSynchronize(im->st.s));
}

void Heat::get(const std::string& name, void* host, size_t bytes) const {
  auto it = im->st.bufs.find(name);
  if (it == im->st.bufs.end()) throw std::invalid_argument("step3d heat: no buffer " + name);
  if (it->second.bytes != bytes) throw std::invalid_argument("step3d heat: size mismatch for " + name);
  CK(cudaMemcpyAsync(host, it->second.p, bytes, cudaMemcpyDeviceToHost, im->st.s));
  CK(cudaStreamSynchronize(im->st.s));
}

void Heat::pset(const std::string& name, const void* host, size_t bytes, int elem) {
  if (!im->st.ps) throw std::logic_error("step3d heat: no solve (explicit conduction)");
  im->st.ps->set(name, host, bytes, elem);
}

void Heat::couple(Flow& flow) {
  HeatState& h = im->st;
  if (im->prepared) throw std::logic_error("step3d heat: couple() before prepare()");
  if (h.coupled) throw std::logic_error("step3d heat: already coupled");
  if (h.c.part) throw std::logic_error("step3d heat: part is temperature-only (no couple)");
  if (!h.c.advect) throw std::invalid_argument("step3d heat: a coupled temperature needs advect = 1");
  const std::string u = flow.field("u"), u1 = flow.field("u1");
  for (int d = 0; d < 3; ++d) {
    h.vel[0][d] = static_cast<const double*>(flow.device(u + std::to_string(d)));
    h.vel[1][d] = static_cast<const double*>(flow.device(u1 + std::to_string(d)));
  }
  if (h.c.buoyancy)
    for (int k = 0; k < 2; ++k)
      for (int d = 0; d < 3; ++d)
        if (h.c.bg[d] != 0.0)  // throws when the flow has no force fields (FlowConfig::force != 2)
          h.force[k][d] = static_cast<double*>(flow.device("force" + std::to_string(k + 1) + "_" + std::to_string(d)));
  flow.add(im->module);
  h.coupled = true;
}

void Heat::prepare() {
  if (im->st.ps) im->st.ps->prepare();
  CK(cudaDeviceSynchronize());
  if (!im->st.coupled && !im->st.c.part) im->build_graph();  // HeatConfig::part: no graph of its own
  im->prepared = true;
}

void Heat::step(int count) {
  if (im->st.coupled) throw std::logic_error("step3d heat: coupled; the flow's advance() steps the temperature");
  if (im->st.c.part) throw std::logic_error("step3d heat: part; a partition is not stepped on its own");
  if (!im->prepared) throw std::logic_error("step3d heat: prepare() first");
  for (int i = 0; i < count; ++i) CK(cudaGraphLaunch(im->exec, im->st.s));
  CK(cudaStreamSynchronize(im->st.s));
  im->nsteps += count;
}

std::vector<double> Heat::history() const {
  int n = 0;
  CK(cudaStreamSynchronize(im->st.s));
  CK(cudaMemcpy(&n, im->st.counter, sizeof(int), cudaMemcpyDeviceToHost));
  n = std::min(n, im->st.c.hist);
  std::vector<double> out(6 * static_cast<size_t>(n));
  if (n) CK(cudaMemcpy(out.data(), im->st.hist, out.size() * sizeof(double), cudaMemcpyDeviceToHost));
  return out;
}

void Heat::reset_history() {
  CK(cudaMemsetAsync(im->st.counter, 0, sizeof(int), im->st.s));
  CK(cudaStreamSynchronize(im->st.s));
}

void Heat::op_fill(const std::string& name) {
  if (im->st.c.part) throw std::logic_error("step3d heat: not on a partition (MG3e2)");
  im->st.fill(im->st.s, im->st.ptr<double>(name));
  CK(cudaStreamSynchronize(im->st.s));
}

void Heat::op_conduct(const std::string& src, const std::string& dst) {
  if (im->st.c.part) throw std::logic_error("step3d heat: not on a partition (MG3e2)");
  const HeatState& h = im->st;
  heat::op_conduct<<<h.blocks(), 256, 0, h.s>>>(h.grid(), h.coef(), h.ptr<double>(src), h.ptr<double>(dst), 0);
  CK(cudaGetLastError());
  CK(cudaStreamSynchronize(h.s));
}

void Heat::op_residual(const std::string& src, const std::string& dst) {
  if (im->st.c.part) throw std::logic_error("step3d heat: not on a partition (MG3e2)");
  const HeatState& h = im->st;
  heat::op_conduct<<<h.blocks(), 256, 0, h.s>>>(h.grid(), h.coef(), h.ptr<double>(src), h.ptr<double>(dst), 1);
  CK(cudaGetLastError());
  CK(cudaStreamSynchronize(h.s));
}

void Heat::op_explicit(const std::string& src, const std::string& dst) {
  if (im->st.c.part) throw std::logic_error("step3d heat: not on a partition (MG3e2)");
  const HeatState& h = im->st;
  if (!h.c.advect) throw std::logic_error("step3d heat: op_explicit needs advect = 1");
  heat::op_explicit<<<h.blocks(), 256, 0, h.s>>>(h.grid(), h.coef(), h.adv(0), h.ptr<double>(src), h.ptr<double>(dst));
  CK(cudaGetLastError());
  CK(cudaStreamSynchronize(h.s));
}

std::vector<double> Heat::diagnostics() {
  if (im->st.c.part) throw std::logic_error("step3d heat: not on a partition (MG3e2)");
  const HeatState& h = im->st;
  double* T = h.ptr<double>("T");
  h.fill(h.s, T);
  heat::diag_parts<<<h.ndiag, 256, 0, h.s>>>(h.grid(), h.coef(), h.ptr<unsigned char>("held"),
                                             h.ptr<unsigned char>("dmask"), T, h.parts);
  CK(cudaGetLastError());
  std::vector<double> p(5 * static_cast<size_t>(h.ndiag));
  CK(cudaMemcpyAsync(p.data(), h.parts, p.size() * sizeof(double), cudaMemcpyDeviceToHost, h.s));
  CK(cudaStreamSynchronize(h.s));
  // fold the blocks in index order
  double qa = 0.0, qb = 0.0, lo = 1e308, nhi = 1e308, e = 0.0;
  for (int b = 0; b < h.ndiag; ++b) {
    qa += p[5 * b];
    qb += p[5 * b + 1];
    lo = std::min(lo, p[5 * b + 2]);
    nhi = std::min(nhi, p[5 * b + 3]);
    e += p[5 * b + 4];
  }
  const double h3 = h.c.h * h.c.h * h.c.h;
  return {-h3 * qa, -h3 * qb, lo, -nhi, h3 * e};
}

double Heat::time_steps(int count) {
  if (im->st.c.part) throw std::logic_error("step3d heat: not on a partition (MG3e2)");
  if (im->st.coupled) throw std::logic_error("step3d heat: coupled; time the flow's steps");
  if (!im->prepared) throw std::logic_error("step3d heat: prepare() first");
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  CK(cudaEventRecord(a, im->st.s));
  for (int i = 0; i < count; ++i) CK(cudaGraphLaunch(im->exec, im->st.s));
  CK(cudaEventRecord(b, im->st.s));
  CK(cudaEventSynchronize(b));
  float ms = 0.0f;
  CK(cudaEventElapsedTime(&ms, a, b));
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  im->nsteps += count;
  return static_cast<double>(ms) / count;
}

// Each kernel on its own, `reps` launches between two events (as H1's kernel_bench); the state is
// overwritten (call before a run or reload the state afterwards).
std::vector<std::tuple<std::string, double, double>> Heat::kernel_bench(int reps) {
  if (im->st.c.part) throw std::logic_error("step3d heat: not on a partition (MG3e2)");
  const HeatState& h = im->st;
  std::vector<std::tuple<std::string, double, double>> out;
  const heat::Grid g = h.grid();
  const heat::Coef f = h.coef();
  const unsigned nb = h.blocks();
  double* T = h.ptr<double>("T");
  double* Y = h.ptr<double>("Y");
  double* scr = h.ptr<double>("scratch");
  auto timed = [&](const std::string& name, double bytes, auto fn) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    fn();
    CK(cudaEventRecord(a, h.s));
    for (int r = 0; r < reps; ++r) fn();
    CK(cudaEventRecord(b, h.s));
    CK(cudaEventSynchronize(b));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    out.emplace_back(name, static_cast<double>(ms) / reps, bytes);
  };
  bool bounded = false;
  for (int d = 0; d < 3; ++d) bounded = bounded || !h.c.periodic[d];
  if (bounded) timed("fill", 0.0, [&] { h.fill(h.s, scr); });
  if (h.c.implicit) {
    double* i0 = h.ptr<double>("i0");
    double* rhs = static_cast<double*>(h.ps->device("rhs"));
    // model: T, three conductivities, cap, free read once; i0, rhs, Y written
    timed("stage1", h.bytes_stage1(), [&] {
      heat::stage1<<<nb, 256, 0, h.s>>>(g, f, h.c.c[0], h.c.c[1], h.c.c[2], T, i0, rhs, Y);
    });
    // model: T, Y, i0, three conductivities, cap, free read; rhs, T written
    timed("stage2", h.bytes_stage2(), [&] {
      heat::stage2<<<nb, 256, 0, h.s>>>(g, f, h.c.c[0], h.c.c[3], h.c.c[2], h.c.c[4], i0, Y, rhs, scr);
    });
  } else {
    double* r0 = h.ptr<double>("r0");
    timed("ex1", h.bytes_ex1(), [&] { heat::ex1<<<nb, 256, 0, h.s>>>(g, f, h.c.c[0], T, r0, Y); });
    timed("ex2", h.bytes_ex2(), [&] { heat::ex2<<<nb, 256, 0, h.s>>>(g, f, h.c.c[3], r0, Y, scr); });
  }
  CK(cudaGetLastError());
  return out;
}

std::vector<std::string> Heat::recipe() const { return im->recipe_lines(); }

std::string Heat::describe() const {
  const HeatConfig& c = im->st.c;
  std::ostringstream o;
  o << "step3d heat n=" << c.n[0] << "x" << c.n[1] << "x" << c.n[2] << " h=" << c.h << " periodic=" << c.periodic[0]
    << c.periodic[1] << c.periodic[2] << " implicit=" << c.implicit << " dt=" << c.dt << " source=" << c.has_source
    << " b0=" << c.has_b0;
  if (c.advect)
    o << " advect scheme=" << c.scheme << " lo=" << c.face_lo << " hi=" << c.face_hi << " cf=" << c.cf
      << " frozen=" << c.frozen << " coupled=" << im->st.coupled;
  if (c.buoyancy) o << " buoyancy bg=(" << c.bg[0] << "," << c.bg[1] << "," << c.bg[2] << ") t_ref=" << c.t_ref;
  if (im->st.ps) o << "\n" << im->st.ps->describe();
  return o.str();
}


}  // namespace fluidcraft::step3d
