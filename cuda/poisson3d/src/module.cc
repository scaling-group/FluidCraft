// Python extension _fluidcraft_poisson3d: the 3D Poisson solver (fluidcraft.fast.poisson3d wraps it).

#include <cuda_runtime.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "fluidcraft/poisson3d/poisson.h"

namespace nb = nanobind;
using fluidcraft::poisson3d::Config;
using fluidcraft::poisson3d::Group;
using fluidcraft::poisson3d::Solver;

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

Config parse(const nb::dict& d) {
  Config c;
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
  c.wdev = get<int>(d, "wdev", 0);
  c.compatible = get<int>(d, "compatible", 0);
  c.stag_k = get<int>(d, "stag_k", 20);  // M-CG
  c.accept = get<double>(d, "accept", 100.0);
  if (d.contains("ctile")) {
    auto v = nb::cast<std::vector<int>>(d["ctile"]);
    if (static_cast<int>(v.size()) != c.levels) throw std::invalid_argument("ctile needs one entry per level");
    for (int i = 0; i < c.levels; ++i) c.ctile[i] = v[i];
  }
  c.recip = get<int>(d, "recip", 0);
  if (d.contains("periodic")) {
    auto p = nb::cast<std::vector<int>>(d["periodic"]);
    if (p.size() != 3) throw std::invalid_argument("periodic needs 3 entries");
    for (int i = 0; i < 3; ++i) c.periodic[i] = p[i];
  }
  // Config::part
  c.part = get<int>(d, "part", 0);
  c.p_own = get<int>(d, "p_own", 0);
  c.p_start = get<int>(d, "p_start", 0);
  c.p_halo = get<int>(d, "p_halo", 0);
  c.p_n0 = get<int>(d, "p_n0", 0);
  c.p_la = get<int>(d, "p_la", 1);
  return c;
}

using HostArray = nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>;

int dtype_bytes(const nb::dlpack::dtype& t) {
  if (t == nb::dtype<double>()) return 8;
  if (t == nb::dtype<float>()) return 4;
  if (t == nb::dtype<uint8_t>()) return 1;
  if (t == nb::dtype<int32_t>()) return 4;  // "tslot<k>" (Config::ctiled)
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

NB_MODULE(_fluidcraft_poisson3d, m) {
  m.doc() = "fluidcraft 3D weighted Poisson solver in CUDA (sm_90): multigrid-preconditioned CG, state on the GPU";
  // The current device's free and total memory in bytes, and the dynamic shared memory one block may opt in to
  // (fluidcraft.capacity: the memory check before a 3D object is built, and the fine-level variant).
  m.def("device_info", []() {
    size_t free_b = 0, total_b = 0;
    int dev = 0, optin = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
      cudaGetLastError();
      throw std::runtime_error("device_info: no CUDA device");
    }
    return nb::make_tuple(free_b, total_b, optin);
  });
  // Partitions of one grid along axis 0 solved as one CG (loopback on one device, or one partition per device).
  nb::class_<Group>(m, "Group")
      .def("__init__",
           [](Group* g, const std::vector<nb::dict>& ds, const std::vector<int>& devices) {
             std::vector<Config> cs;
             for (const nb::dict& d : ds) cs.push_back(parse(d));
             new (g) Group(cs, devices);
           },
           nb::arg("parts"), nb::arg("devices") = std::vector<int>())
      .def("set",
           [](Group& g, int i, const std::string& name, HostArray a) {
             const int eb = dtype_bytes(a.dtype());
             g.select(i);
             g.part(i).set(name, a.data(), a.size() * eb, eb);
           })
      .def("get_f64",
           [](Group& g, int i, const std::string& name, std::vector<size_t> shape) {
             auto out = owned<double>(shape);
             g.select(i);
             g.part(i).get(name, out.data(), out.size() * 8);
             return out;
           })
      .def("prepare",
           [](Group& g) {
             nb::gil_scoped_release release;
             g.prepare();
           })
      .def("solve",
           [](Group& g) {
             nb::gil_scoped_release release;
             return g.solve();
           })
      .def("relres", &Group::relres)
      .def("iterations", &Group::iterations)
      .def("devices", &Group::devices);
  nb::class_<Solver>(m, "Solver")
      .def("__init__", [](Solver* s, const nb::dict& d) { new (s) Solver(parse(d)); })
      .def("set",
           [](Solver& s, const std::string& name, HostArray a) {
             const int eb = dtype_bytes(a.dtype());
             s.set(name, a.data(), a.size() * eb, eb);
           })
      .def("get_f64",
           [](const Solver& s, const std::string& name, std::vector<size_t> shape) {
             auto out = owned<double>(shape);
             s.get(name, out.data(), out.size() * 8);
             return out;
           })
      .def("get_f32",
           [](const Solver& s, const std::string& name, std::vector<size_t> shape) {
             auto out = owned<float>(shape);
             s.get(name, out.data(), out.size() * 4);
             return out;
           })
      .def("names", &Solver::names)
      .def("bytes", &Solver::bytes)
      .def("prepare",
           [](Solver& s) {
             nb::gil_scoped_release release;
             s.prepare();
           })
      .def("solve",
           [](Solver& s) {
             nb::gil_scoped_release release;
             return s.solve();
           })
      .def("relres", &Solver::relres)
      .def("cg_log", &Solver::cg_log)  // M-CG
      .def("kernel_bench",
           [](Solver& s, int reps) {
             nb::gil_scoped_release release;
             return s.kernel_bench(reps);
           })
      .def("bench_pre",
           [](Solver& s, int reps, int input_f64) {
             nb::gil_scoped_release release;
             return s.bench_pre(reps, input_f64);
           })
      .def("describe", &Solver::describe);
}
