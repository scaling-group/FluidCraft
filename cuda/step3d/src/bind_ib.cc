// The binding of the IB markers (include/fluidcraft/step3d/ib_markers.h) into _fluidcraft_step3d.
// fluidcraft.fast.ib3d wraps it. Host arrays in and out (the tests compare with fluidcraft.ref.markers.ib.Transfer); the device
// interface is what the coupled step (K-IB2 and later) uses.

#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <cuda_runtime.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "fluidcraft/step3d/flow.h"
#include "fluidcraft/step3d/ib_markers.h"
#include "fluidcraft/step3d/ib_beam.h"
#include "fluidcraft/step3d/ib_couple.h"
#include "fluidcraft/step3d/recipe.h"
#include "fluidcraft/poisson3d/poisson.h"

namespace nb = nanobind;
using fluidcraft::step3d::IbGrid;
using fluidcraft::step3d::IbMarkers;
using fluidcraft::step3d::IbBeam;
using fluidcraft::step3d::IbBeamConfig;
using fluidcraft::step3d::Flow;

namespace {

using Arr = nb::ndarray<double, nb::c_contig, nb::device::cpu>;
namespace c3 = fluidcraft::step3d;

void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct DevBuf {
  double* p = nullptr;
  explicit DevBuf(size_t n) { ck(cudaMalloc(&p, sizeof(double) * (n ? n : 1)), "malloc"); }
  ~DevBuf() { cudaFree(p); }
};

// ---------------------------------------------------------------- K-IB2 checks

std::vector<double> to_host(const double* d, size_t n) {
  std::vector<double> v(n);
  ck(cudaMemcpy(v.data(), d, sizeof(double) * n, cudaMemcpyDeviceToHost), "download");
  return v;
}

// One of the coupler exports on host arrays: the flow's step stream is waited for, the export is launched from the
// host (Recorder in Host mode) on a stream of its own, and waited for.
template <typename F>
void on_stream(Flow& f, F fn) {
  f.synchronize();
  cudaStream_t q, q2;
  ck(cudaStreamCreate(&q), "stream");
  ck(cudaStreamCreate(&q2), "stream");
  try {
    c3::Recorder r(c3::Mode::Host, q, q2);
    fn(r, q);
    ck(cudaStreamSynchronize(q), "sync");
  } catch (...) {
    cudaStreamDestroy(q);
    cudaStreamDestroy(q2);
    throw;
  }
  cudaStreamDestroy(q);
  cudaStreamDestroy(q2);
}

// A module that records at the elliptic-solve point the CG the projection module records there (the hand-over
// check (c) of FlowConfig::module_solve).
class SolveModule final : public c3::Module {
 public:
  explicit SolveModule(const Flow& f, double tol) : f_(f), tol_(tol) {}
  const char* name() const override { return "ib_solve"; }
  void record(const c3::Point& p, c3::Recorder& r) override {
    if (p.slot != c3::Slot::Flow || p.sub != c3::Sub::EllipticSolve) return;
    double* x = static_cast<double*>(f_.device(f_.field(p.stage ? "phi2" : "phi1")));
    double* res = static_cast<double*>(f_.device("res")) + 3 * p.stage;
    r.solve(c3::Solve{f_.poisson(), static_cast<const double*>(f_.device("part_bb")),
                      static_cast<const double*>(f_.device("part_rr")), f_.start_parts(), tol_, x, res});
  }

 private:
  const Flow& f_;
  double tol_;
};

class PyMarkers {
 public:
  PyMarkers(std::vector<int> n, std::vector<int> ghost, std::vector<int> periodic, double h, int capacity) {
    if (n.size() != 3 || ghost.size() != 3 || periodic.size() != 3) throw std::invalid_argument("need 3 axes");
    for (int e = 0; e < 3; ++e) {
      g_.n[e] = n[e];
      g_.ghost[e] = ghost[e];
      g_.periodic[e] = periodic[e];
    }
    g_.h = h;
    cells_ = static_cast<size_t>(n[0]) * n[1] * n[2];
    m_ = std::make_unique<IbMarkers>(g_, capacity);
  }

  void set_positions(Arr X) {
    if (X.ndim() != 2 || X.shape(1) != 3) throw std::invalid_argument("X must be (m, 3)");
    m_->set_positions_host(X.data(), static_cast<int>(X.shape(0)));
    ck(cudaDeviceSynchronize(), "set_positions");
  }

  std::vector<double> interp(Arr u0, Arr u1, Arr u2) {
    Arr us[3] = {u0, u1, u2};
    for (auto& a : us)
      if (a.size() != cells_) throw std::invalid_argument("field size");
    DevBuf d0(cells_), d1(cells_), d2(cells_), U(3 * static_cast<size_t>(m_->count()));
    ck(cudaMemcpy(d0.p, u0.data(), sizeof(double) * cells_, cudaMemcpyHostToDevice), "up");
    ck(cudaMemcpy(d1.p, u1.data(), sizeof(double) * cells_, cudaMemcpyHostToDevice), "up");
    ck(cudaMemcpy(d2.p, u2.data(), sizeof(double) * cells_, cudaMemcpyHostToDevice), "up");
    m_->interp(d0.p, d1.p, d2.p, U.p);
    std::vector<double> out(3 * static_cast<size_t>(m_->count()));
    ck(cudaMemcpy(out.data(), U.p, sizeof(double) * out.size(), cudaMemcpyDeviceToHost), "down");
    return out;
  }

  std::tuple<std::vector<double>, std::vector<double>, std::vector<double>> spread(Arr F) {
    if (F.size() != 3 * static_cast<size_t>(m_->count())) throw std::invalid_argument("F must be (m, 3)");
    DevBuf dF(F.size()), f0(cells_), f1(cells_), f2(cells_);
    ck(cudaMemcpy(dF.p, F.data(), sizeof(double) * F.size(), cudaMemcpyHostToDevice), "up");
    m_->spread(dF.p, f0.p, f1.p, f2.p, 0);
    std::vector<double> a(cells_), b(cells_), c(cells_);
    ck(cudaMemcpy(a.data(), f0.p, sizeof(double) * cells_, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(b.data(), f1.p, sizeof(double) * cells_, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(c.data(), f2.p, sizeof(double) * cells_, cudaMemcpyDeviceToHost), "down");
    return {a, b, c};
  }


 private:
  IbGrid g_;
  size_t cells_ = 0;
  std::unique_ptr<IbMarkers> m_;
};

class PyBeam {
 public:
  PyBeam(std::vector<double> node_xy, std::vector<double> node_theta, std::vector<int> elements, double EA, double GA,
         double EI, double rhoA, double rhoI, std::vector<int> fixed, double dt, double rho_inf, double tol, int newton) {
    IbBeamConfig c;
    c.node_xy = node_xy;
    c.node_theta = node_theta;
    c.elements = elements;
    c.EA = EA; c.GA = GA; c.EI = EI; c.rhoA = rhoA; c.rhoI = rhoI;
    c.fixed = fixed;
    c.dt = dt; c.rho_inf = rho_inf; c.tol = tol; c.newton = newton;
    b_ = std::make_unique<IbBeam>(c);
  }
  std::tuple<std::vector<double>, std::vector<double>> internal(std::vector<double> x) {
    std::vector<double> fi, K;
    b_->internal(x, fi, K);
    return {fi, K};
  }

 private:
  std::unique_ptr<IbBeam> b_;
};

// ---------------------------------------------------------------- the coupler (K-IB4)

template <typename T>
T dget(const nb::dict& d, const char* k, T def) {
  return d.contains(k) ? nb::cast<T>(d[k]) : def;
}

template <typename T>
std::vector<T> dvec(const nb::dict& d, const char* k) {
  return d.contains(k) ? nb::cast<std::vector<T>>(d[k]) : std::vector<T>{};
}

class PyCoupler {
 public:
  // flow: the flow it joins (before its prepare()); d: the fields of IbCoupleConfig (lists for the arrays)
  PyCoupler(Flow& flow, const nb::dict& d) {
    fluidcraft::step3d::IbCoupleConfig c;
    const auto n = dvec<int>(d, "n"), ghost = dvec<int>(d, "ghost"), per = dvec<int>(d, "periodic");
    if (n.size() != 3 || ghost.size() != 3 || per.size() != 3) throw std::invalid_argument("n, ghost, periodic: 3 each");
    for (int e = 0; e < 3; ++e) {
      c.n[e] = n[e];
      c.ghost[e] = ghost[e];
      c.periodic[e] = per[e];
    }
    c.h = dget<double>(d, "h", 0.0);
    c.compatible = dget<int>(d, "compatible", 0);
    c.markers = dget<int>(d, "markers", 0);
    c.active = dvec<int>(d, "active");
    c.tol = dget<double>(d, "tol", 1e-6);
    c.m = dget<int>(d, "m", 10);
    c.max_cycles = dget<int>(d, "max_cycles", 20);
    c.table.q = dget<int>(d, "table_q", 4);
    c.table.radius = dget<double>(d, "table_radius", 0.0);
    const auto ts = dvec<int>(d, "table_shape"), tg = dvec<int>(d, "table_ghost");
    const auto tc = dvec<double>(d, "table_centre");
    if (ts.size() != 2 || tg.size() != 2 || tc.size() != 2) throw std::invalid_argument("table: 2D box");
    for (int e = 0; e < 2; ++e) {
      c.table.shape[e] = ts[e];
      c.table.ghost[e] = tg[e];
      c.table.centre[e] = tc[e];
    }
    c.table.responses = dvec<double>(d, "table_responses");
    c.structure = dget<int>(d, "structure", 0);
    if (c.structure) {
      IbBeamConfig& b = c.beam;
      b.node_xy = dvec<double>(d, "node_xy");
      b.node_theta = dvec<double>(d, "node_theta");
      b.elements = dvec<int>(d, "elements");
      b.EA = dget<double>(d, "EA", 0.0);
      b.GA = dget<double>(d, "GA", 0.0);
      b.EI = dget<double>(d, "EI", 0.0);
      b.rhoA = dget<double>(d, "rhoA", 0.0);
      b.rhoI = dget<double>(d, "rhoI", 0.0);
      b.fixed = dvec<int>(d, "fixed");
      b.dt = dget<double>(d, "dt", 0.0);
      b.rho_inf = dget<double>(d, "rho_inf", 1.0);
      c.mass = dvec<double>(d, "mass");
      c.load = dvec<double>(d, "load");
      c.marker_dofs = dvec<int>(d, "marker_dofs");
      c.am = dget<double>(d, "am", 0.0);
      c.af = dget<double>(d, "af", 0.0);
      c.gamma = dget<double>(d, "gamma", 0.5);
      c.beta = dget<double>(d, "beta", 0.25);
      c.dt = dget<double>(d, "dt", 0.0);
      c.c0 = dget<double>(d, "c0", 0.0);
      c.nl_tol = dget<double>(d, "nl_tol", 1e-7);
      c.nl_maxit = dget<int>(d, "nl_maxit", 20);
      c.block3 = dget<int>(d, "block3", 0);
    }
    c_ = std::make_shared<fluidcraft::step3d::IbCoupler>(flow, c);
    flow.add(c_);
  }
  void set_markers(std::vector<double> X, std::vector<double> V) { c_->set_markers(X, V); }
  void set_structure(std::vector<double> q, std::vector<double> v, std::vector<double> a) {
    c_->set_structure(q, v, a);
  }
  std::tuple<std::vector<double>, std::vector<double>, std::vector<double>> structure() const {
    std::vector<double> q, v, a;
    c_->structure(q, v, a);
    return {q, v, a};
  }
  std::vector<double> forces(int stage) const { return c_->forces(stage); }
  void set_forces(std::vector<double> F) { c_->set_forces(F); }
  // (stage-1 iterations, stage-2 iterations per nonlinear iteration, |dq|/|X| per iteration, V-cycles, the largest
  // true residual, nonlinear iterations, converged)
  std::tuple<int, std::vector<int>, std::vector<double>, int, double, int, int> last() const {
    const auto& i = c_->last();
    return {i.stage1_krylov, i.krylov, i.rel, i.vcycles, i.true_residual, i.nonlinear, i.converged};
  }

 private:
  std::shared_ptr<fluidcraft::step3d::IbCoupler> c_;
};

}  // namespace

void bind_ib(nb::module_& m) {
  nb::class_<PyCoupler>(m, "IbCoupler")
      .def(nb::init<Flow&, const nb::dict&>())
      .def("set_markers", &PyCoupler::set_markers)
      .def("set_structure", &PyCoupler::set_structure)
      .def("structure", &PyCoupler::structure)
      .def("forces", &PyCoupler::forces)
      .def("set_forces", &PyCoupler::set_forces)
      .def("last", &PyCoupler::last);
  nb::class_<PyBeam>(m, "IbBeam")
      .def(nb::init<std::vector<double>, std::vector<double>, std::vector<int>, double, double, double, double, double,
                    std::vector<int>, double, double, double, int>())
      .def("internal", &PyBeam::internal);
  nb::class_<PyMarkers>(m, "IbMarkers")
      .def(nb::init<std::vector<int>, std::vector<int>, std::vector<int>, double, int>(), nb::arg("n"),
           nb::arg("ghost"), nb::arg("periodic"), nb::arg("h"), nb::arg("capacity"))
      .def("set_positions", &PyMarkers::set_positions)
      .def("interp", &PyMarkers::interp)
      .def("spread", &PyMarkers::spread);

  // K-IB2 checks: the coupler exports on host arrays of the flow's cell count.
  m.def("projection_apply", [](Flow& f, Arr x) {
    const size_t n = x.size();
    DevBuf dx(n), dy(n);
    ck(cudaMemcpy(dx.p, x.data(), sizeof(double) * n, cudaMemcpyHostToDevice), "upload");
    on_stream(f, [&](c3::Recorder&, cudaStream_t q) { f.poisson()->record_apply(q, dx.p, dy.p); });
    return to_host(dy.p, n);
  });
  m.def("projection_vcycle", [](Flow& f, Arr r) {
    const size_t n = r.size();
    DevBuf dr(n), dz(n);
    ck(cudaMemcpy(dr.p, r.data(), sizeof(double) * n, cudaMemcpyHostToDevice), "upload");
    on_stream(f, [&](c3::Recorder&, cudaStream_t q) { f.poisson()->record_vcycle(q, dr.p, dz.p); });
    return to_host(dz.p, n);
  });
  // the same cycle through the existing host interface: r into the solver's "r", host_vcycle, "z" out (widened)
  m.def("projection_vcycle_host", [](Flow& f, Arr r) {
    const size_t n = r.size();
    fluidcraft::poisson3d::Solver* ps = f.poisson();
    double* dr = static_cast<double*>(ps->device("r"));
    on_stream(f, [&](c3::Recorder&, cudaStream_t q) {
      ck(cudaMemcpyAsync(dr, r.data(), sizeof(double) * n, cudaMemcpyHostToDevice, q), "upload");
      ps->host_vcycle(q);
    });
    std::vector<double> z(n);
    if (ps->cycle_f32()) {
      std::vector<float> zf(n);
      ck(cudaMemcpy(zf.data(), ps->device("z"), sizeof(float) * n, cudaMemcpyDeviceToHost), "download");
      for (size_t i = 0; i < n; ++i) z[i] = static_cast<double>(zf[i]);
    } else {
      ck(cudaMemcpy(z.data(), ps->device("z"), sizeof(double) * n, cudaMemcpyDeviceToHost), "download");
    }
    return z;
  });
  m.def("projection_live_mean", [](Flow& f, Arr v) {
    const size_t n = v.size();
    DevBuf dv(n);
    ck(cudaMemcpy(dv.p, v.data(), sizeof(double) * n, cudaMemcpyHostToDevice), "upload");
    on_stream(f, [&](c3::Recorder&, cudaStream_t q) { f.poisson()->record_live_mean(q, dv.p); });
    return to_host(dv.p, n);
  });
  m.def("projection_divergence", [](Flow& f, const std::string& field, size_t n) {
    DevBuf d(n);
    on_stream(f, [&](c3::Recorder& r, cudaStream_t) { f.record_divergence(r, field, d.p); });
    return to_host(d.p, n);
  });
  // the gradient of phi into the named three-component field (read back with Flow.get_f64)
  m.def("projection_gradient", [](Flow& f, Arr phi, const std::string& out) {
    const size_t n = phi.size();
    DevBuf d(n);
    ck(cudaMemcpy(d.p, phi.data(), sizeof(double) * n, cudaMemcpyHostToDevice), "upload");
    on_stream(f, [&](c3::Recorder& r, cudaStream_t) { f.record_gradient(r, d.p, out); });
  });
  m.def("add_ib_solve_module", [](Flow& f, double tol) { f.add(std::make_shared<SolveModule>(f, tol)); });
}
