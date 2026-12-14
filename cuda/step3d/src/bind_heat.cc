// The temperature part of the extension _fluidcraft_step3d (src/module.cc): the
// temperature-only configuration of the 3D core (include/fluidcraft/step3d/heat.h; fluidcraft.fast.heat3d wraps it).
// Its class Heat has the interface of H1's _fluidcraft_heat3d.Solver (tag h1-reference), so fluidcraft.fast.heat3d
// drives either with the same calls.

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "fluidcraft/step3d/flow.h"
#include "fluidcraft/step3d/heat.h"
#include "fluidcraft/poisson3d/poisson.h"

namespace nb = nanobind;
using fluidcraft::step3d::Flow;
using fluidcraft::step3d::Heat;
using fluidcraft::step3d::HeatConfig;

namespace {

template <typename T>
T get(const nb::dict& d, const char* key, T fallback) {
  if (!d.contains(key)) return fallback;
  return nb::cast<T>(d[key]);
}

template <int N>
void get_ints(const nb::dict& d, const char* key, int (&out)[N]) {
  if (!d.contains(key)) return;
  auto v = nb::cast<std::vector<int>>(d[key]);
  if (static_cast<int>(v.size()) != N) throw std::invalid_argument(std::string(key) + ": wrong length");
  for (int i = 0; i < N; ++i) out[i] = v[i];
}

void get_table(const nb::dict& d, const char* key, int (&out)[fluidcraft::poisson3d::kMaxLevels][3], int rows) {
  if (!d.contains(key)) return;
  auto v = nb::cast<std::vector<std::vector<int>>>(d[key]);
  if (static_cast<int>(v.size()) != rows) throw std::invalid_argument(std::string(key) + " needs one row per level");
  for (int i = 0; i < rows; ++i) {
    if (v[i].size() != 3) throw std::invalid_argument(std::string(key) + " rows need 3 entries");
    for (int j = 0; j < 3; ++j) out[i][j] = v[i][j];
  }
}

// the configuration of the solve, read as _fluidcraft_poisson3d reads it (cuda/poisson3d/src/module.cc)
fluidcraft::poisson3d::Config parse_p3d(const nb::dict& d) {
  fluidcraft::poisson3d::Config c;
  auto n = nb::cast<std::vector<int>>(d["n"]);
  if (n.size() != 3) throw std::invalid_argument("n needs 3 entries");
  for (int i = 0; i < 3; ++i) c.n[i] = n[i];
  c.h = get<double>(d, "h", 0.0);
  c.levels = get<int>(d, "levels", 0);
  if (c.levels < 2 || c.levels > fluidcraft::poisson3d::kMaxLevels) throw std::invalid_argument("bad levels");
  get_table(d, "lshape", c.lshape, c.levels);
  get_table(d, "coarsen", c.coarsen, c.levels);
  get_table(d, "wstart", c.wstart, c.levels);
  get_table(d, "wwidth", c.wwidth, c.levels);
  c.mg_f32 = get<int>(d, "mg_f32", 1);
  c.tol = get<double>(d, "tol", 1e-10);
  c.maxiter = get<int>(d, "maxiter", 500);
  c.tail_level = get<int>(d, "tail_level", -1);
  c.lz = get<int>(d, "lz", 0);
  c.graph = get<int>(d, "graph", 1);
  c.bounded = get<int>(d, "bounded", 0);
  c.shift = get<int>(d, "shift", 0);
  c.ctiled = get<int>(d, "ctiled", 0);
  c.cphase = get<int>(d, "cphase", 0);
  c.pw = get<double>(d, "pw", 0.0);
  c.pcd = get<double>(d, "pcd", 0.0);
  if (d.contains("ctile")) {
    auto v = nb::cast<std::vector<int>>(d["ctile"]);
    if (static_cast<int>(v.size()) != c.levels) throw std::invalid_argument("ctile needs one entry per level");
    for (int i = 0; i < c.levels; ++i) c.ctile[i] = v[i];
  }
  get_ints<3>(d, "periodic", c.periodic);
  // one slab of a grid split along axis 0 (poisson3d Config::part)
  c.part = get<int>(d, "part", 0);
  c.p_own = get<int>(d, "p_own", 0);
  c.p_start = get<int>(d, "p_start", 0);
  c.p_halo = get<int>(d, "p_halo", 0);
  c.p_n0 = get<int>(d, "p_n0", 0);
  c.p_la = get<int>(d, "p_la", 1);
  return c;
}

HeatConfig parse(const nb::dict& d) {
  HeatConfig c;
  get_ints<3>(d, "n", c.n);
  c.h = get<double>(d, "h", 0.0);
  get_ints<3>(d, "periodic", c.periodic);
  get_ints<3>(d, "ghost", c.ghost);
  get_ints<3>(d, "layers", c.layers);
  c.implicit = get<int>(d, "implicit", 1);
  c.dt = get<double>(d, "dt", 0.0);
  auto cs = nb::cast<std::vector<double>>(d["c"]);
  if (cs.size() != 5) throw std::invalid_argument("c needs 5 entries");
  for (int i = 0; i < 5; ++i) c.c[i] = cs[i];
  c.has_source = get<int>(d, "has_source", 0);
  c.has_b0 = get<int>(d, "has_b0", 0);
  c.hist = get<int>(d, "hist", 1024);
  if (d.contains("shift")) {
    auto v = nb::cast<std::vector<int>>(d["shift"]);  // [d][side][layer], 12 entries
    if (v.size() != 12) throw std::invalid_argument("shift needs 12 entries");
    for (int a = 0; a < 3; ++a)
      for (int s = 0; s < 2; ++s)
        for (int j = 0; j < 2; ++j) c.shift[a][s][j] = v[(a * 2 + s) * 2 + j];
  }
  // convection and coupling (step3d H1)
  c.advect = get<int>(d, "advect", 0);
  c.frozen = get<int>(d, "frozen", 0);
  c.scheme = get<int>(d, "scheme", 2);
  c.face_lo = get<double>(d, "face_lo", 2.0);
  c.face_hi = get<double>(d, "face_hi", 1.0);
  c.cf = get<double>(d, "cf", 1.0);
  c.buoyancy = get<int>(d, "buoyancy", 0);
  if (d.contains("bg")) {
    auto v = nb::cast<std::vector<double>>(d["bg"]);
    if (v.size() != 3) throw std::invalid_argument("bg needs 3 entries");
    for (int i = 0; i < 3; ++i) c.bg[i] = v[i];
  }
  c.t_ref = get<double>(d, "t_ref", 0.0);
  // MG3e2: one slab of a grid split along axis 0
  c.part = get<int>(d, "part", 0);
  c.p_own = get<int>(d, "p_own", 0);
  c.p_start = get<int>(d, "p_start", 0);
  c.p_halo = get<int>(d, "p_halo", 0);
  c.p_n0 = get<int>(d, "p_n0", 0);
  return c;
}

using HostArray = nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>;

int dtype_bytes(const nb::dlpack::dtype& t) {
  if (t == nb::dtype<double>()) return 8;
  if (t == nb::dtype<float>()) return 4;
  if (t == nb::dtype<uint8_t>()) return 1;
  if (t == nb::dtype<int32_t>()) return 4;  // "tslot<k>" of the solve (poisson3d Config::ctiled)
  throw std::invalid_argument("buffers take float64, float32, int32 or uint8 arrays");
}

template <typename T>
nb::ndarray<nb::numpy, T> owned(std::vector<size_t> shape) {
  size_t n = 1;
  for (size_t s : shape) n *= s;
  T* data = new T[n > 0 ? n : 1];
  nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<T*>(p); });
  return nb::ndarray<nb::numpy, T>(data, shape.size(), shape.data(), owner);
}

}  // namespace

void bind_heat(nb::module_& m) {
  // the temperature-only configuration (conduction, implicit solves through cuda/poisson3d in shift mode)
  nb::class_<Heat>(m, "Heat")
      .def("__init__",
           [](Heat* s, const nb::dict& d, nb::object pd) {
             if (pd.is_none()) {
               new (s) Heat(parse(d), nullptr);
             } else {
               const fluidcraft::poisson3d::Config pc = parse_p3d(nb::cast<nb::dict>(pd));
               new (s) Heat(parse(d), &pc);
             }
           },
           nb::arg("cfg"), nb::arg("poisson3d").none())
      .def("set",
           [](Heat& s, const std::string& name, HostArray a) {
             const int eb = dtype_bytes(a.dtype());
             s.set(name, a.data(), a.size() * eb, eb);
           })
      .def("pset",
           [](Heat& s, const std::string& name, HostArray a) {
             const int eb = dtype_bytes(a.dtype());
             s.pset(name, a.data(), a.size() * eb, eb);
           })
      .def("get_f64",
           [](const Heat& s, const std::string& name, std::vector<size_t> shape) {
             auto out = owned<double>(shape);
             s.get(name, out.data(), out.size() * 8);
             return out;
           })
      .def("couple", [](Heat& s, Flow& f) { s.couple(f); }, nb::keep_alive<1, 2>())
      .def("prepare",
           [](Heat& s) {
             nb::gil_scoped_release release;
             s.prepare();
           })
      .def("step",
           [](Heat& s, int count) {
             nb::gil_scoped_release release;
             s.step(count);
           })
      .def("history", &Heat::history)
      .def("reset_history", &Heat::reset_history)
      .def("op_fill", &Heat::op_fill)
      .def("op_conduct", &Heat::op_conduct)
      .def("op_residual", &Heat::op_residual)
      .def("op_explicit", &Heat::op_explicit)
      .def("diagnostics", &Heat::diagnostics)
      .def("time_steps",
           [](Heat& s, int count) {
             nb::gil_scoped_release release;
             return s.time_steps(count);
           })
      .def("kernel_bench",
           [](Heat& s, int reps) {
             nb::gil_scoped_release release;
             return s.kernel_bench(reps);
           })
      .def("recipe", &Heat::recipe)
      .def("describe", &Heat::describe);
}
