// The binding of the swimmers' geometry on the 3D core (include/fluidcraft/step3d/swim.h) into the extension
// _fluidcraft_step3d (src/module.cc); fluidcraft.fast.swim3d wraps it.

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "fluidcraft/step3d/swim.h"

namespace nb = nanobind;
using fluidcraft::step3d::FlowConfig;
using fluidcraft::step3d::Swim;
using fluidcraft::step3d::SwimConfig;
using fluidcraft::step3d::SwimRun;

FlowConfig flow_config_from(const nb::dict& d);  // src/bind_flow.cc

namespace {

using HostArray = nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>;

int dtype_bytes(const nb::dlpack::dtype& t) {
  if (t == nb::dtype<double>()) return 8;
  if (t == nb::dtype<uint8_t>()) return 1;
  if (t == nb::dtype<float>()) return 4;
  throw std::invalid_argument("swim buffers take float64, float32 or uint8 arrays");
}

template <typename T>
T get(const nb::dict& d, const char* key, T fallback) {
  return d.contains(key) ? nb::cast<T>(d[key]) : fallback;
}

template <typename V>
void get_vec(const nb::dict& d, const char* key, V* out, size_t n) {
  if (!d.contains(key)) return;
  auto v = nb::cast<std::vector<V>>(d[key]);
  if (v.size() != n) throw std::invalid_argument(std::string(key) + " has the wrong length");
  for (size_t i = 0; i < n; ++i) out[i] = v[i];
}

SwimConfig parse(const nb::dict& d) {
  SwimConfig c;
  get_vec<int>(d, "n", c.n, 3);
  get_vec<int>(d, "win", c.win, 3);
  get_vec<int>(d, "bwin", c.bwin, 3);
  c.h = get<double>(d, "h", 0.0);
  c.eps = get<double>(d, "eps", 0.0);
  c.bodies = get<int>(d, "bodies", 1);
  c.dofs = get<int>(d, "dofs", 0);
  c.sigma = get<int>(d, "sigma", 1);
  c.weak_link = get<double>(d, "weak_link", 0.0);
  c.link_sweeps = get<int>(d, "link_sweeps", 6);
  c.contact_cells = get<double>(d, "contact_cells", 2.0);
  c.cull = get<int>(d, "cull", 1);
  c.nodes = get<int>(d, "nodes", 0);
  c.ds = get<double>(d, "ds", 0.0);
  c.length = get<double>(d, "length", 1.0);
  get_vec<double>(d, "prof", c.prof, 6);
  c.samples = get<int>(d, "samples", 24);
  c.golden = get<int>(d, "golden", 20);
  c.newton = get<int>(d, "newton", 4);
  c.bisect = get<int>(d, "bisect", 100);
  c.bracket = get<double>(d, "bracket", 3.0);
  c.rows = get<int>(d, "rows", 0);
  return c;
}

SwimRun parse_run(const nb::dict& d) {
  SwimRun r;
  get_vec<int>(d, "fringe_on", r.fringe_on, 3);
  get_vec<double>(d, "fringe_ahead", r.fringe_ahead, 3);
  get_vec<double>(d, "fringe_half", r.fringe_half, 3);
  r.fringe_rate = get<double>(d, "fringe_rate", 0.0);
  r.fringe_reset = get<int>(d, "fringe_reset", 0);
  r.hist_cap = get<int>(d, "hist_cap", 1024);
  if (d.contains("dens")) {
    auto v = nb::cast<std::vector<double>>(d["dens"]);
    if (v.size() > 4) throw std::invalid_argument("dens has at most 4 entries");
    for (size_t i = 0; i < v.size(); ++i) r.dens[i] = v[i];
  }
  if (d.contains("force")) {
    auto v = nb::cast<std::vector<double>>(d["force"]);
    if (v.size() > 24) throw std::invalid_argument("force has at most 24 entries");
    for (size_t i = 0; i < v.size(); ++i) r.force[i] = v[i];
  }
  r.influence = get<int>(d, "influence", 0);
  r.predict = get<int>(d, "predict", 0);
  r.report = get<int>(d, "report", 1);
  r.power = get<int>(d, "power", 0);
  r.fringe_body = get<int>(d, "fringe_body", -1);
  return r;
}

}  // namespace

void bind_swim(nb::module_& m) {
  nb::class_<Swim>(m, "Swim")
      .def("__init__", [](Swim* s, const nb::dict& flow, const nb::dict& swim, const nb::dict& run) {
        new (s) Swim(flow_config_from(flow), parse(swim), parse_run(run));
      })
      .def("set",
           [](Swim& s, const std::string& name, HostArray a) {
             const int eb = dtype_bytes(a.dtype());
             s.set(name, a.data(), a.size() * eb, eb);
           })
      .def("set_part",
           [](Swim& s, const std::string& name, int64_t offset_elems, HostArray a) {
             const int eb = dtype_bytes(a.dtype());
             s.set_part(name, static_cast<size_t>(offset_elems) * eb, a.data(), a.size() * eb, eb);
           })
      .def("poisson_set",
           [](Swim& s, const std::string& name, HostArray a) {
             const int eb = dtype_bytes(a.dtype());
             s.flow().poisson_set(name, a.data(), a.size() * eb, eb);
           })
      .def("get_f64",
           [](const Swim& s, const std::string& name, size_t n) {
             std::vector<double> out(n);
             s.get(name, out.data(), n * 8);
             return out;
           })
      .def("prepare", [](Swim& s) { s.prepare(); })
      .def("set_state", &Swim::set_state)
      .def("set_bodies", &Swim::set_bodies)
      .def("set_control", &Swim::set_control)
      .def("state", &Swim::state)
      .def("advance",
           [](Swim& s, int n) {
             nb::gil_scoped_release release;
             s.advance(n);
           })
      .def("geometry_ms",
           [](Swim& s, int reps) {
             nb::gil_scoped_release release;
             return s.geometry_ms(reps);
           })
      .def("history", &Swim::history)
      .def("history_width", &Swim::history_width)
      .def("recipe", &Swim::recipe)
      .def("describe", &Swim::describe);
}
