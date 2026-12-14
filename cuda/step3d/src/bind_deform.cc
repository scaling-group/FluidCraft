// The binding of a deforming body on the bounded flow of the 3D core (include/fluidcraft/step3d/deform.h) into the
// extension _fluidcraft_step3d (src/module.cc); fluidcraft.fast.deform3d wraps it.

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "fluidcraft/step3d/deform.h"

namespace nb = nanobind;
using fluidcraft::step3d::Deform;
using fluidcraft::step3d::DeformConfig;
using fluidcraft::step3d::FlowConfig;

FlowConfig flow_config_from(const nb::dict& d);  // src/bind_flow.cc

namespace {

using HostArray = nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>;

int dtype_bytes(const nb::dlpack::dtype& t) {
  if (t == nb::dtype<double>()) return 8;
  if (t == nb::dtype<float>()) return 4;
  if (t == nb::dtype<int32_t>()) return 4;
  if (t == nb::dtype<uint8_t>()) return 1;
  throw std::invalid_argument("buffers take float64, float32, int32 or uint8 arrays");
}

}  // namespace

void bind_deform(nb::module_& m) {
  nb::class_<Deform>(m, "Deform")
      .def("__init__", [](Deform* s, const nb::dict& flow, const nb::dict& body) {
        DeformConfig c;
        if (body.contains("hist_cap")) c.hist_cap = nb::cast<int>(body["hist_cap"]);
        new (s) Deform(flow_config_from(flow), c);
      })
      .def("set",
           [](Deform& s, const std::string& name, HostArray a) {
             const int eb = dtype_bytes(a.dtype());
             s.set(name, a.data(), a.size() * eb, eb);
           })
      .def("set_device",
           [](Deform& s, const std::string& name, uintptr_t ptr, size_t bytes) {
             s.set_device(name, reinterpret_cast<const void*>(ptr), bytes);
           })
      .def("poisson_set",
           [](Deform& s, const std::string& name, HostArray a) {
             const int eb = dtype_bytes(a.dtype());
             s.flow().poisson_set(name, a.data(), a.size() * eb, eb);
           })
      .def("get_f64",
           [](Deform& s, const std::string& name, std::vector<size_t> shape) {
             size_t n = 1;
             for (size_t v : shape) n *= v;
             double* data = new double[n > 0 ? n : 1];
             nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
             s.get(name, data, n * 8);
             return nb::ndarray<nb::numpy, double>(data, shape.size(), shape.data(), owner);
           })
      .def("prepare",
           [](Deform& s) {
             nb::gil_scoped_release release;
             s.prepare();
           })
      .def("set_time", [](Deform& s, double t, int step) { s.flow().set_time(t, step); })
      .def("refresh", [](Deform& s) { s.flow().refresh(); })
      .def("advance",
           [](Deform& s, int n) {
             nb::gil_scoped_release release;
             s.advance(n);
           })
      .def("history", &Deform::history)
      .def("history_width", &Deform::history_width)
      .def("flow_history", [](Deform& s, int n) { return s.flow().history(n); })
      .def("time_state", [](Deform& s) { return s.flow().time_state(); })
      .def("cg_log", [](Deform& s) { return s.flow().poisson()->cg_log(); })  // M-CG
      .def("recipe", &Deform::recipe)
      .def("describe", &Deform::describe);
}
