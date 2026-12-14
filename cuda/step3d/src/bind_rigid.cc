// The binding of moving rigid bodies on the bounded flow of the 3D core (include/fluidcraft/step3d/rigid.h) into
// the extension _fluidcraft_step3d (src/module.cc); fluidcraft.fast.rigid3d wraps it.

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "fluidcraft/step3d/rigid.h"

namespace nb = nanobind;
using fluidcraft::step3d::FlowConfig;
using fluidcraft::step3d::Rigid;
using fluidcraft::step3d::RigidConfig;
using fluidcraft::step3d::RigidGroup;

FlowConfig flow_config_from(const nb::dict& d);  // src/bind_flow.cc

namespace {

template <typename T>
void vec(const nb::dict& d, const char* key, T* out, size_t n) {
  if (!d.contains(key)) return;
  auto v = nb::cast<std::vector<T>>(d[key]);
  if (v.size() != n) throw std::invalid_argument(std::string(key) + ": wrong number of entries");
  for (size_t i = 0; i < n; ++i) out[i] = v[i];
}

fluidcraft::step3d::RigidBody parse_body(const nb::dict& d) {
  fluidcraft::step3d::RigidBody c;
  if (d.contains("shape")) c.shape = nb::cast<int>(d["shape"]);
  if (d.contains("radius")) c.radius = nb::cast<double>(d["radius"]);
  if (d.contains("form")) c.form = nb::cast<int>(d["form"]);
  if (d.contains("par")) {
    auto v = nb::cast<std::vector<double>>(d["par"]);
    if (v.size() > static_cast<size_t>(fluidcraft::step3d::kRigidPar)) throw std::invalid_argument("par: too many entries");
    for (size_t i = 0; i < v.size(); ++i) c.par[i] = v[i];
  }
  vec(d, "hs", c.hs, 3);
  vec(d, "c0", c.c0, 3);
  vec(d, "hinge", c.hinge, 3);
  vec(d, "axis", c.axis, 3);
  if (d.contains("e0")) {
    auto v = nb::cast<std::vector<std::vector<double>>>(d["e0"]);
    if (v.size() != 3) throw std::invalid_argument("e0 needs 3 rows");
    for (int i = 0; i < 3; ++i) {
      if (v[i].size() != 3) throw std::invalid_argument("e0 rows need 3 entries");
      for (int j = 0; j < 3; ++j) c.e0[i][j] = v[i][j];
    }
  }
  if (d.contains("lower")) c.lower = nb::cast<double>(d["lower"]);
  if (d.contains("upper")) c.upper = nb::cast<double>(d["upper"]);
  if (d.contains("density_ratio")) c.density_ratio = nb::cast<double>(d["density_ratio"]);
  vec(d, "force", c.force, 6);
  return c;
}

RigidConfig parse_rigid(const nb::dict& d) {
  RigidConfig c;
  if (d.contains("eps")) c.eps = nb::cast<double>(d["eps"]);
  if (d.contains("hist_cap")) c.hist_cap = nb::cast<int>(d["hist_cap"]);
  if (!d.contains("bodies")) throw std::invalid_argument("missing bodies");
  for (auto item : nb::cast<nb::list>(d["bodies"])) c.bodies.push_back(parse_body(nb::cast<nb::dict>(item)));
  if (d.contains("region")) {  // RigidConfig::region
    auto v = nb::cast<std::vector<int>>(d["region"]);
    if (v.size() != 3) throw std::invalid_argument("region needs 3 entries");
    for (int e = 0; e < 3; ++e) c.region[e] = v[e];
  }
  return c;
}

using HostArray = nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>;

int dtype_bytes(const nb::dlpack::dtype& t) {
  if (t == nb::dtype<double>()) return 8;
  if (t == nb::dtype<float>()) return 4;
  if (t == nb::dtype<int32_t>()) return 4;
  if (t == nb::dtype<uint8_t>()) return 1;
  throw std::invalid_argument("buffers take float64, float32, int32 or uint8 arrays");
}

}  // namespace

void bind_rigid(nb::module_& m) {
  nb::class_<Rigid>(m, "Rigid")
      .def("__init__", [](Rigid* s, const nb::dict& flow, const nb::dict& body) {
        new (s) Rigid(flow_config_from(flow), parse_rigid(body));
      })
      .def("set",
           [](Rigid& s, const std::string& name, HostArray a) {
             const int eb = dtype_bytes(a.dtype());
             s.flow().set(name, a.data(), a.size() * eb, eb);
           })
      .def("poisson_set",
           [](Rigid& s, const std::string& name, HostArray a) {
             const int eb = dtype_bytes(a.dtype());
             s.flow().poisson_set(name, a.data(), a.size() * eb, eb);
           })
      .def("get_f64",
           [](Rigid& s, const std::string& name, std::vector<size_t> shape) {
             size_t n = 1;
             for (size_t v : shape) n *= v;
             double* data = new double[n > 0 ? n : 1];
             nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
             s.flow().get(name, data, n * 8);
             return nb::ndarray<nb::numpy, double>(data, shape.size(), shape.data(), owner);
           })
      .def("prepare",
           [](Rigid& s) {
             nb::gil_scoped_release release;
             s.prepare();
           })
      .def("set_time", [](Rigid& s, double t, int step) { s.flow().set_time(t, step); })
      .def("refresh", [](Rigid& s) { s.flow().refresh(); })
      .def("set_body",
           [](Rigid& s, std::vector<double> q, std::vector<double> q_prev, std::vector<double> xc,
              std::vector<double> theta, double t, int step) { s.set_body(q, q_prev, xc, theta, t, step); })
      .def("set_control", [](Rigid& s, std::vector<double> force) { s.set_control(force); })
      .def("body", &Rigid::body)
      .def("advance",
           [](Rigid& s, int n) {
             nb::gil_scoped_release release;
             s.advance(n);
           })
      .def("history", &Rigid::history)
      .def("cg_log", [](Rigid& s) { return s.flow().poisson()->cg_log(); })  // M-CG: the pressure and influence solves
      .def("history_width", &Rigid::history_width)
      .def("block_counts", &Rigid::block_counts)
      .def("snapshot", [](Rigid& s) { s.snapshot(); })
      .def("restore", [](Rigid& s) { s.restore(); })
      .def("copy_state_from", [](Rigid& s, const Rigid& o) { s.copy_state_from(o); })
      .def("last_solves", &Rigid::last_solves)
      .def("level_samples",
           [](Rigid& s, int k) {
             std::vector<double> out;
             {
               nb::gil_scoped_release release;
               out = s.level_samples(k);
             }
             return out;
           })
      .def("set_block_uni",
           [](Rigid& s, int k, HostArray a) {
             const int eb = dtype_bytes(a.dtype());
             s.set_block_uni(k, a.data(), a.size() * eb);
           })
      .def("flow_history", [](Rigid& s, int n) { return s.flow().history(n); })
      // MT: the step's launches, each timed on its own, with their model bytes (the flow's kernel_bench); the
      // state is overwritten
      .def("kernel_bench",
           [](Rigid& s, int reps) {
             nb::gil_scoped_release release;
             return s.flow().kernel_bench(reps);
           })
      .def("time_state", [](Rigid& s) { return s.flow().time_state(); })
      .def("recipe", &Rigid::recipe)
      .def("describe", &Rigid::describe);
  // Partitions of one flow with moving rigid bodies along axis 0, stepped as one: loopback (no devices) or one partition
  // per listed device (peer). part(i) is partition i's Rigid (owned by
  // the group); select(i) makes its device current before any call on it.
  nb::class_<RigidGroup>(m, "RigidGroup")
      .def("__init__",
           [](RigidGroup* g, const std::vector<nb::dict>& flows, const std::vector<nb::dict>& bodies,
              const std::vector<int>& devices) {
             std::vector<FlowConfig> fs;
             std::vector<RigidConfig> rs;
             for (const nb::dict& d : flows) fs.push_back(flow_config_from(d));
             for (const nb::dict& d : bodies) rs.push_back(parse_rigid(d));
             new (g) RigidGroup(fs, rs, devices);
           },
           nb::arg("flows"), nb::arg("bodies"), nb::arg("devices") = std::vector<int>())
      .def("select", &RigidGroup::select)
      .def("part", &RigidGroup::part, nb::rv_policy::reference_internal)
      .def("prepare",
           [](RigidGroup& g) {
             nb::gil_scoped_release release;
             g.prepare();
           })
      .def("advance",
           [](RigidGroup& g, int n) {
             nb::gil_scoped_release release;
             g.advance(n);
           });
}
