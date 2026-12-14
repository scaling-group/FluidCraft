// Python extension _fluidcraft_body2d: XLA FFI handlers of the moving-body
// parts as capsules and the workspace sizes.
// fluidcraft.fast.body registers the capsules with jax.ffi.

#include <cstdint>

#include <nanobind/nanobind.h>

#include "fluidcraft/body2d/body.h"
#include "xla/ffi/api/c_api.h"

namespace nb = nanobind;
namespace fb = fluidcraft::body2d;

extern "C" {
XLA_FFI_Error* FluidCraftBodySwimmerShape(XLA_FFI_CallFrame*);
XLA_FFI_Error* FluidCraftBodySwimmerBody(XLA_FFI_CallFrame*);
XLA_FFI_Error* FluidCraftBodyInfluence(XLA_FFI_CallFrame*);
XLA_FFI_Error* FluidCraftBodyImpulse(XLA_FFI_CallFrame*);
XLA_FFI_Error* FluidCraftBodyFieldUpdate(XLA_FFI_CallFrame*);
XLA_FFI_Error* FluidCraftBodyRigidShape(XLA_FFI_CallFrame*);
}

namespace {

nb::capsule capsule(XLA_FFI_Error* (*fn)(XLA_FFI_CallFrame*)) {
  return nb::capsule(reinterpret_cast<void*>(fn));
}

int64_t swimmer_bytes(int envs, int npoints, int nvert, int win0, int win1) {
  fb::SwimmerDesc d{};
  d.envs = envs;
  d.npoints = npoints;
  d.nvert = nvert;
  d.win[0] = win0;
  d.win[1] = win1;
  return static_cast<int64_t>(fb::swimmer_layout(d, nullptr).bytes);
}

int64_t rigid_bytes(int envs, int win0, int win1) {
  fb::CircleDesc c{};
  c.envs = envs;
  c.win[0] = win0;
  c.win[1] = win1;
  return static_cast<int64_t>(fb::rigid_layout(c, nullptr).bytes);
}

int64_t part_doubles(int win0, int win1, int envs) {
  const int win[2] = {win0, win1};
  return static_cast<int64_t>(fb::schur_part_doubles(win, envs));
}

}  // namespace

NB_MODULE(_fluidcraft_body2d, m) {
  m.doc() = "fluidcraft moving-body CUDA parts (sm_90): XLA FFI handlers, workspace sizes";
  m.def("registrations", []() {
    nb::dict d;
    d["fluidcraft_body2d_swimmer_shape"] = capsule(FluidCraftBodySwimmerShape);
    d["fluidcraft_body2d_swimmer_body"] = capsule(FluidCraftBodySwimmerBody);
    d["fluidcraft_body2d_influence"] = capsule(FluidCraftBodyInfluence);
    d["fluidcraft_body2d_impulse"] = capsule(FluidCraftBodyImpulse);
    d["fluidcraft_body2d_field_update"] = capsule(FluidCraftBodyFieldUpdate);
    d["fluidcraft_body2d_rigid_shape"] = capsule(FluidCraftBodyRigidShape);
    return d;
  });
  m.def("swimmer_workspace_bytes", &swimmer_bytes, nb::arg("envs"), nb::arg("npoints"), nb::arg("nvert"),
        nb::arg("win0"), nb::arg("win1"));
  m.def("rigid_workspace_bytes", &rigid_bytes, nb::arg("envs"), nb::arg("win0"), nb::arg("win1"));
  m.def("schur_part_doubles", &part_doubles, nb::arg("win0"), nb::arg("win1"), nb::arg("envs"));
}
