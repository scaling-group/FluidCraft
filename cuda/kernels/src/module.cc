// Python extension _fluidcraft_kernels: XLA FFI handlers as capsules.
// fluidcraft.kernels registers the capsules with jax.ffi.

#include <nanobind/nanobind.h>

#include "xla/ffi/api/c_api.h"

namespace nb = nanobind;

extern "C" {
XLA_FFI_Error* FluidCraftBdimMixForward(XLA_FFI_CallFrame*);
XLA_FFI_Error* FluidCraftBdimMixAdjoint(XLA_FFI_CallFrame*);
XLA_FFI_Error* FluidCraftAdvectForward(XLA_FFI_CallFrame*);
XLA_FFI_Error* FluidCraftAdvectTangent(XLA_FFI_CallFrame*);
XLA_FFI_Error* FluidCraftAdvectAdjoint(XLA_FFI_CallFrame*);
XLA_FFI_Error* FluidCraftRbgsForward(XLA_FFI_CallFrame*);
XLA_FFI_Error* FluidCraftRbgsAdjoint(XLA_FFI_CallFrame*);
}

namespace {

nb::capsule capsule(XLA_FFI_Error* (*fn)(XLA_FFI_CallFrame*)) {
  return nb::capsule(reinterpret_cast<void*>(fn));
}

}  // namespace

NB_MODULE(_fluidcraft_kernels, m) {
  m.doc() = "fluidcraft CUDA kernels (sm_90): XLA FFI handlers";
  m.def("registrations", []() {
    nb::dict d;
    d["fluidcraft_bdim_mix_forward"] = capsule(FluidCraftBdimMixForward);
    d["fluidcraft_bdim_mix_adjoint"] = capsule(FluidCraftBdimMixAdjoint);
    d["fluidcraft_advect_forward"] = capsule(FluidCraftAdvectForward);
    d["fluidcraft_advect_tangent"] = capsule(FluidCraftAdvectTangent);
    d["fluidcraft_advect_adjoint"] = capsule(FluidCraftAdvectAdjoint);
    d["fluidcraft_rbgs_forward"] = capsule(FluidCraftRbgsForward);
    d["fluidcraft_rbgs_adjoint"] = capsule(FluidCraftRbgsAdjoint);
    return d;
  });
}
