// Python extension _fluidcraft_step2d: the whole-step CUDA solver (fluidcraft.fast wraps it).

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "step.h"

namespace nb = nanobind;
using fluidcraft::step2d::Config;
using fluidcraft::step2d::Flow;

namespace {

template <typename T>
T get(const nb::dict& d, const char* key, T fallback) {
  if (!d.contains(key)) return fallback;
  return nb::cast<T>(d[key]);
}

template <typename T, size_t N>
void get_list(const nb::dict& d, const char* key, T (&out)[N]) {
  if (!d.contains(key)) return;
  auto v = nb::cast<std::vector<T>>(d[key]);
  if (v.size() != N) throw std::invalid_argument(std::string(key) + " needs " + std::to_string(N) + " entries");
  for (size_t i = 0; i < N; ++i) out[i] = v[i];
}

template <typename T, size_t N, size_t M>
void get_table(const nb::dict& d, const char* key, T (&out)[N][M], size_t rows) {
  if (!d.contains(key)) return;
  auto v = nb::cast<std::vector<std::vector<T>>>(d[key]);
  if (v.size() != rows || rows > N) throw std::invalid_argument(std::string(key) + " has the wrong number of rows");
  for (size_t i = 0; i < rows; ++i) {
    if (v[i].size() != M) throw std::invalid_argument(std::string(key) + " has the wrong number of columns");
    for (size_t j = 0; j < M; ++j) out[i][j] = v[i][j];
  }
}

Config parse(const nb::dict& d) {
  Config c;
  c.ndim = get<int>(d, "ndim", 2);
  get_list(d, "n", c.n);
  get_list(d, "ghost", c.ghost);
  get_list(d, "periodic", c.periodic);
  c.envs = get<int>(d, "envs", 1);
  c.env_nu = get<int>(d, "env_nu", 0);
  c.env_body = get<int>(d, "env_body", 0);
  c.env_bc = get<int>(d, "env_bc", 0);
  c.scheme = get<int>(d, "scheme", fluidcraft::kDefaultScheme);
  c.h = get<double>(d, "h", 0.0);
  c.nu = get<double>(d, "nu", 0.0);
  c.dt = get<double>(d, "dt", 0.0);
  c.tol = get<double>(d, "tol", 1e-10);
  c.maxiter = get<int>(d, "maxiter", 500);
  c.bounded = get<int>(d, "bounded", 1);
  get_table(d, "kind", c.kind, 2);
  get_table(d, "speed", c.speed, 2);
  c.has_sigma = get<int>(d, "has_sigma", 0);
  c.forces = get<int>(d, "forces", 1);
  c.levels = get<int>(d, "levels", 0);
  get_table(d, "lshape", c.lshape, c.levels);
  get_table(d, "coarsen", c.coarsen, c.levels);
  c.mg_f32 = get<int>(d, "mg_f32", 0);
  c.sweeps = get<int>(d, "sweeps", 2);
  c.tail_level = get<int>(d, "tail_level", -1);
  if (d.contains("options")) {
    nb::dict o = nb::cast<nb::dict>(d["options"]);
    c.opt.graph = get<int>(o, "graph", c.opt.graph);
    c.opt.fused = get<int>(o, "fused", c.opt.fused);
    c.opt.mg_fused = get<int>(o, "mg_fused", c.opt.mg_fused);
    c.opt.tail = get<int>(o, "tail", c.opt.tail);
    c.opt.pdl = get<int>(o, "pdl", c.opt.pdl);
    c.opt.cluster = get<int>(o, "cluster", c.opt.cluster);
    c.opt.uniform = get<int>(o, "uniform", c.opt.uniform);
    c.opt.tiles = get<int>(o, "tiles", c.opt.tiles);
  }
  if (d.contains("moving")) {
    nb::dict mv = nb::cast<nb::dict>(d["moving"]);
    c.mov.kind = get<int>(mv, "kind", c.mov.kind);
    c.mov.npoints = get<int>(mv, "npoints", c.mov.npoints);
    c.mov.nvert = get<int>(mv, "nvert", c.mov.nvert);
    c.mov.head_tip = get<int>(mv, "head_tip", c.mov.head_tip);
    c.mov.tail_tip = get<int>(mv, "tail_tip", c.mov.tail_tip);
    get_list(mv, "window_w", c.mov.window_w);
    c.mov.eps = get<double>(mv, "eps", c.mov.eps);
    c.mov.weak_link = get<double>(mv, "weak_link", c.mov.weak_link);
    c.mov.link_sweeps = get<int>(mv, "link_sweeps", c.mov.link_sweeps);
    c.mov.sigma = get<int>(mv, "sigma", c.mov.sigma);
    c.mov.amplitude = get<double>(mv, "amplitude", c.mov.amplitude);
    c.mov.a_head = get<double>(mv, "a_head", c.mov.a_head);
    c.mov.a_tail = get<double>(mv, "a_tail", c.mov.a_tail);
    c.mov.length = get<double>(mv, "length", c.mov.length);
    c.mov.period = get<double>(mv, "period", c.mov.period);
    c.mov.ramp_periods = get<double>(mv, "ramp_periods", c.mov.ramp_periods);
    c.mov.inextensible = get<int>(mv, "inextensible", c.mov.inextensible);
    c.mov.radius = get<double>(mv, "radius", c.mov.radius);
    c.mov.has_walls = get<int>(mv, "has_walls", c.mov.has_walls);
    c.mov.density_ratio = get<double>(mv, "density_ratio", c.mov.density_ratio);
    get_list(mv, "force", c.mov.force);
    c.mov.deforming = get<int>(mv, "deforming", c.mov.deforming);
    c.mov.compat = get<int>(mv, "compat", c.mov.compat);
    c.mov.warm_pressure = get<int>(mv, "warm_pressure", c.mov.warm_pressure);
    c.mov.warm_inf = get<int>(mv, "warm_inf", c.mov.warm_inf);
    c.mov.inf_active = get<int>(mv, "inf_active", c.mov.inf_active);
    c.mov.inf_stage1 = get<int>(mv, "inf_stage1", c.mov.inf_stage1);
    c.mov.inf_stage2 = get<int>(mv, "inf_stage2", c.mov.inf_stage2);
    c.mov.inf_cycles = get<int>(mv, "inf_cycles", c.mov.inf_cycles);
    c.mov.inf_warm = get<int>(mv, "inf_warm", c.mov.inf_warm);
    c.mov.inf_extrap = get<int>(mv, "inf_extrap", c.mov.inf_extrap);
    c.mov.inf_predict = get<int>(mv, "inf_predict", c.mov.inf_predict);
    c.mov.inf_initial_solve = get<int>(mv, "inf_initial_solve", c.mov.inf_initial_solve);
    c.mov.inf_tol = get<double>(mv, "inf_tol", c.mov.inf_tol);
    get_list(mv, "fringe_on", c.mov.fringe_on);
    get_list(mv, "fringe_ahead", c.mov.fringe_ahead);
    get_list(mv, "fringe_half", c.mov.fringe_half);
    get_list(mv, "fringe_per", c.mov.fringe_per);
    c.mov.fringe_rate = get<double>(mv, "fringe_rate", c.mov.fringe_rate);
    c.mov.fringe_reset = get<int>(mv, "fringe_reset", c.mov.fringe_reset);
  }
  return c;
}

using HostArray = nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>;  // read-only arrays accepted

int dtype_bytes(const nb::dlpack::dtype& t) {
  if (t == nb::dtype<double>()) return 8;
  if (t == nb::dtype<float>()) return 4;
  if (t == nb::dtype<uint8_t>()) return 1;
  if (t == nb::dtype<int32_t>()) return 4;
  throw std::invalid_argument("buffers take float64, float32, uint8 or int32 arrays");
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

NB_MODULE(_fluidcraft_step2d, m) {
  m.doc() = "fluidcraft whole-step BDIM solver in CUDA (sm_90): state resident on the GPU";
  nb::class_<Flow>(m, "Flow")
      .def("__init__", [](Flow* s, const nb::dict& d) { new (s) Flow(parse(d)); })
      .def("set",
           [](Flow& s, const std::string& name, HostArray a) {
             const int eb = dtype_bytes(a.dtype());
             s.set(name, a.data(), a.size() * eb, eb);
           })
      .def("get_f64",
           [](const Flow& s, const std::string& name, std::vector<size_t> shape) {
             auto out = owned<double>(shape);
             s.get(name, out.data(), out.size() * 8);
             return out;
           })
      .def("get_f32",
           [](const Flow& s, const std::string& name, std::vector<size_t> shape) {
             auto out = owned<float>(shape);
             s.get(name, out.data(), out.size() * 4);
             return out;
           })
      .def("bytes", &Flow::bytes)
      .def("names", &Flow::names)
      .def("advance",
           [](Flow& s, int n) {
             nb::gil_scoped_release release;
             s.advance(n);
           })
      .def("synchronize",
           [](Flow& s) {
             nb::gil_scoped_release release;
             s.synchronize();
           })
      .def("history",
           [](const Flow& s, int envs) {
             const size_t n = static_cast<size_t>(s.recorded());
             auto sums = owned<double>({n, static_cast<size_t>(envs), static_cast<size_t>(fluidcraft::step2d::kSums)});
             auto iters = owned<int32_t>({n, static_cast<size_t>(envs), 2});
             s.history(sums.data(), iters.data());
             return nb::make_tuple(sums, iters);
           })
      .def("moving_history",
           [](const Flow& s, int envs) {
             const size_t n = static_cast<size_t>(s.recorded());
             auto sums = owned<double>({n, static_cast<size_t>(envs), static_cast<size_t>(fluidcraft::step2d::kMovingSums)});
             auto iters = owned<int32_t>({n, static_cast<size_t>(envs), static_cast<size_t>(fluidcraft::step2d::kMovingIters)});
             s.moving_history(sums.data(), iters.data());
             return nb::make_tuple(sums, iters);
           })
      .def("reset_moving", &Flow::reset_moving)
      .def("clear_history", &Flow::clear_history)
      .def("fill_state", &Flow::fill_state)
      .def("time_steps",
           [](Flow& s, int n) {
             nb::gil_scoped_release release;
             return s.time_steps(n);
           })
      .def("profile",
           [](Flow& s, int n) {
             std::vector<std::tuple<std::string, int, double>> r;
             {
               nb::gil_scoped_release release;
               r = s.profile(n);
             }
             nb::list out;
             for (auto& t : r) out.append(nb::make_tuple(std::get<0>(t), std::get<1>(t), std::get<2>(t)));
             return out;
           })
      .def("kernel_bench",
           [](Flow& s, int reps) {
             std::vector<std::tuple<std::string, int, double>> r;
             {
               nb::gil_scoped_release release;
               r = s.kernel_bench(reps);
             }
             nb::list out;
             for (auto& t : r) out.append(nb::make_tuple(std::get<0>(t), std::get<1>(t), std::get<2>(t)));
             return out;
           })
      .def("describe", &Flow::describe);
}
