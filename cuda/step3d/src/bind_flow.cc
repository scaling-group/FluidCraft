// The binding of the flow of the 3D core (include/fluidcraft/step3d/flow.h) into the extension _fluidcraft_step3d
// (src/module.cc), with any of its configurations; fluidcraft.cuda.step3d wraps it.

#include <cstdint>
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

namespace nb = nanobind;
using fluidcraft::step3d::Flow;
using fluidcraft::step3d::FlowConfig;
using fluidcraft::step3d::FlowGroup;

namespace {

template <typename T>
T get(const nb::dict& d, const char* key, T fallback) {
  if (!d.contains(key)) return fallback;
  return nb::cast<T>(d[key]);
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

template <typename T>
void get3(const nb::dict& d, const char* key, T (&out)[3]) {
  if (!d.contains(key)) return;
  auto v = nb::cast<std::vector<T>>(d[key]);
  if (v.size() != 3) throw std::invalid_argument(std::string(key) + " needs 3 entries");
  for (int i = 0; i < 3; ++i) out[i] = v[i];
}

template <typename T>
void get32(const nb::dict& d, const char* key, T (&out)[3][2]) {
  if (!d.contains(key)) return;
  auto v = nb::cast<std::vector<std::vector<T>>>(d[key]);
  if (v.size() != 3) throw std::invalid_argument(std::string(key) + " needs 3 rows");
  for (int i = 0; i < 3; ++i) {
    if (v[i].size() != 2) throw std::invalid_argument(std::string(key) + " rows need 2 entries");
    for (int j = 0; j < 2; ++j) out[i][j] = v[i][j];
  }
}

fluidcraft::poisson3d::Config parse_poisson(const nb::dict& d) {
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
  c.stag_k = get<int>(d, "stag_k", 20);  // poisson3d::Config::stag_k, accept (M-CG)
  c.accept = get<double>(d, "accept", 100.0);
  c.tail_level = get<int>(d, "tail_level", -1);
  c.lz = get<int>(d, "lz", 0);
  get3(d, "periodic", c.periodic);
  c.compatible = get<int>(d, "compatible", 0);
  c.wdev = get<int>(d, "wdev", 0);
  c.part = get<int>(d, "part", 0);  // poisson3d::Config::part
  c.p_own = get<int>(d, "p_own", 0);
  c.p_start = get<int>(d, "p_start", 0);
  c.p_halo = get<int>(d, "p_halo", 0);
  c.p_n0 = get<int>(d, "p_n0", 0);
  c.p_la = get<int>(d, "p_la", 1);
  // poisson3d::Config::ctiled (absent: 0, every coarse level as before)
  c.ctiled = get<int>(d, "ctiled", 0);
  if (d.contains("ctile")) {
    auto v = nb::cast<std::vector<int>>(d["ctile"]);
    if (static_cast<int>(v.size()) != c.levels) throw std::invalid_argument("ctile needs one entry per level");
    for (int i = 0; i < c.levels; ++i) c.ctile[i] = v[i];
  }
  c.graph = 0;
  return c;
}

FlowConfig parse(const nb::dict& d) {
  FlowConfig c;
  get3(d, "n", c.n);
  c.h = get<double>(d, "h", 0.0);
  c.nu = get<double>(d, "nu", 0.0);
  c.scheme = get<int>(d, "scheme", fluidcraft::kDefaultScheme);
  c.policy = get<int>(d, "policy", 0);
  c.dt = get<double>(d, "dt", 0.0);
  c.coef = get<double>(d, "coef", 1.0);
  c.tol = get<double>(d, "tol", 1e-10);
  c.lz = get<int>(d, "lz", 0);
  c.body = get<int>(d, "body", 0);
  c.band_count = get<int>(d, "band_count", 0);
  c.body_field = get<int>(d, "body_field", 0);
  c.hist_cap = get<int>(d, "hist_cap", 65536);
  c.fuse = get<int>(d, "fuse", 0);
  c.warm = get<int>(d, "warm", 0);
  c.buffers = get<int>(d, "buffers", 0);
  c.host = get<int>(d, "host", 0);
  get3(d, "periodic", c.periodic);
  get3(d, "ghost", c.ghost);
  get32(d, "side_kind", c.side_kind);
  get32(d, "side_speed", c.side_speed);
  if (d.contains("side_backflow")) get32(d, "side_backflow", c.side_backflow);
  get32(d, "side_profiles", c.side_profiles);
  c.factor = get<int>(d, "factor", 0);
  c.factor_k = get<int>(d, "factor_k", 1);
  c.factor_cap = get<int>(d, "factor_cap", 0);
  c.factor_nk = get<int>(d, "factor_nk", 0);
  c.outflow_live = get<int>(d, "outflow_live", 0);
  c.outflow_area = get<double>(d, "outflow_area", 0.0);
  c.outflow_regions = get<int>(d, "outflow_regions", 0);
  c.force = get<int>(d, "force", 0);
  get3(d, "force_c", c.force_c);
  c.forces = get<int>(d, "forces", 0);
  get32(d, "force_box", c.force_box);
  c.moving = get<int>(d, "moving", 0);
  c.sigma = get<int>(d, "sigma", 0);
  c.module_start = get<int>(d, "module_start", 0);
  c.module_solve = get<int>(d, "module_solve", 0);
  c.side_slab = get<int>(d, "side_slab", 0);  // FlowConfig::side_slab (MG3c)
  c.force_slab = get<int>(d, "force_slab", 0);  // FlowConfig::force_slab (MG3d2)
  c.part = get<int>(d, "part", 0);  // FlowConfig::part (MG3a)
  c.p_own = get<int>(d, "p_own", 0);
  c.p_start = get<int>(d, "p_start", 0);
  c.p_halo = get<int>(d, "p_halo", 0);
  c.p_n0 = get<int>(d, "p_n0", 0);
  if (!d.contains("poisson")) throw std::invalid_argument("missing poisson");
  c.poisson = parse_poisson(nb::cast<nb::dict>(d["poisson"]));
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

template <typename T>
nb::ndarray<nb::numpy, T> owned(std::vector<size_t> shape) {
  size_t n = 1;
  for (size_t s : shape) n *= s;
  T* data = new T[n > 0 ? n : 1];
  nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<T*>(p); });
  return nb::ndarray<nb::numpy, T>(data, shape.size(), shape.data(), owner);
}

}  // namespace

// The configuration parser, for the binding of moving bodies (src/bind_rigid.cc).
FlowConfig flow_config_from(const nb::dict& d) { return parse(d); }

void bind_flow(nb::module_& m) {
  // Partitions of one periodic flow stepped as one.
  nb::class_<FlowGroup>(m, "FlowGroup")
      .def("__init__",
           [](FlowGroup* g, const std::vector<nb::dict>& ds, const std::vector<int>& devices) {
             std::vector<FlowConfig> cs;
             for (const nb::dict& d : ds) cs.push_back(parse(d));
             new (g) FlowGroup(cs, devices);
           },
           nb::arg("parts"), nb::arg("devices") = std::vector<int>())
      .def("set",
           [](FlowGroup& g, int i, const std::string& name, HostArray a) {
             const int eb = dtype_bytes(a.dtype());
             g.select(i);
             g.part(i).set(name, a.data(), a.size() * eb, eb);
           })
      .def("poisson_set",
           [](FlowGroup& g, int i, const std::string& name, HostArray a) {
             const int eb = dtype_bytes(a.dtype());
             g.select(i);
             g.part(i).poisson_set(name, a.data(), a.size() * eb, eb);
           })
      .def("get_f64",
           [](FlowGroup& g, int i, const std::string& name, std::vector<size_t> shape) {
             auto out = owned<double>(shape);
             g.select(i);
             g.part(i).get(name, out.data(), out.size() * 8);
             return out;
           })
      .def("set_time",
           [](FlowGroup& g, double t, int step) {
             for (int i = 0; i < g.parts(); ++i) {
               g.select(i);
               g.part(i).set_time(t, step);
             }
           })
      .def("prepare",
           [](FlowGroup& g) {
             nb::gil_scoped_release release;
             g.prepare();
           })
      .def("refresh", &FlowGroup::refresh)
      .def("advance",
           [](FlowGroup& g, int n) {
             nb::gil_scoped_release release;
             g.advance(n);
           })
      .def("time_state",
           [](FlowGroup& g, int i) {
             g.select(i);
             return g.part(i).time_state();
           })
      .def("history", [](FlowGroup& g, int i, int n) {
        g.select(i);
        return g.part(i).history(n);
      })
      .def("cg_log", [](FlowGroup& g, int i) {  // M-CG: partition i's pressure solver log
        g.select(i);
        return g.part(i).poisson()->cg_log();
      });
  nb::class_<Flow>(m, "Flow")
      .def("__init__", [](Flow* s, const nb::dict& d) { new (s) Flow(parse(d)); })
      .def("set",
           [](Flow& s, const std::string& name, HostArray a) {
             const int eb = dtype_bytes(a.dtype());
             s.set(name, a.data(), a.size() * eb, eb);
           })
      .def("snapshot", [](Flow& s) { s.snapshot(); })  // M-L0
      .def("restore", [](Flow& s) { s.restore(); })
      .def("copy_state_from", [](Flow& s, const Flow& o) { s.copy_state_from(o); })
      .def("last_solves", [](Flow& s) { return s.last_solves(); })
      .def("cg_log", [](Flow& s) { return s.poisson()->cg_log(); })  // M-CG
      .def("cg_log_reset", [](Flow& s) { s.poisson()->cg_log_reset(); })
      .def("poisson_set",
           [](Flow& s, const std::string& name, HostArray a) {
             const int eb = dtype_bytes(a.dtype());
             s.poisson_set(name, a.data(), a.size() * eb, eb);
           })
      .def("get_f64",
           [](const Flow& s, const std::string& name, std::vector<size_t> shape) {
             auto out = owned<double>(shape);
             s.get(name, out.data(), out.size() * 8);
             return out;
           })
      .def("names", &Flow::names)
      .def("prepare",
           [](Flow& s) {
             nb::gil_scoped_release release;
             s.prepare();
           })
      .def("set_time", &Flow::set_time)
      .def("refresh", &Flow::refresh)
      .def("advance",
           [](Flow& s, int n) {
             nb::gil_scoped_release release;
             s.advance(n);
           })
      .def("run_until",
           [](Flow& s, double t_end, int max_steps) {
             nb::gil_scoped_release release;
             return s.run_until(t_end, max_steps);
           })
      .def("synchronize",
           [](Flow& s) {
             nb::gil_scoped_release release;
             s.synchronize();
           })
      .def("time_state", &Flow::time_state)
      .def("history", &Flow::history)
      .def("diagnostics",
           [](Flow& s) {
             nb::gil_scoped_release release;
             return s.diagnostics();
           })
      .def("time_steps",
           [](Flow& s, int nsteps, int reps) {
             nb::gil_scoped_release release;
             return s.time_steps(nsteps, reps);
           })
      .def("kernel_bench",
           [](Flow& s, int reps) {
             nb::gil_scoped_release release;
             return s.kernel_bench(reps);
           })
      .def("recipe", &Flow::recipe)
      .def("fill_field", &Flow::fill_field)
      .def("correct_field", &Flow::correct_field)
      .def("rhs_field", &Flow::rhs_field)
      .def("describe", &Flow::describe);
}
