// Python extension _fluidcraft_step3d. Each part of the core binds itself in its own
// file: the flow with any configuration in src/bind_flow.cc, the temperature-only configuration in
// src/bind_heat.cc, moving rigid bodies in src/bind_rigid.cc, a deforming body in src/bind_deform.cc, swimmers in
// src/bind_swim.cc, the IB markers in src/bind_ib.cc.

#include <nanobind/nanobind.h>

namespace nb = nanobind;

void bind_flow(nb::module_& m);
void bind_heat(nb::module_& m);
void bind_rigid(nb::module_& m);
void bind_deform(nb::module_& m);
void bind_swim(nb::module_& m);
void bind_ib(nb::module_& m);

NB_MODULE(_fluidcraft_step3d, m) {
  m.doc() = "fluidcraft 3D CUDA core (sm_90)";
  bind_flow(m);
  bind_heat(m);
  bind_rigid(m);
  bind_deform(m);
  bind_swim(m);
  bind_ib(m);
}
