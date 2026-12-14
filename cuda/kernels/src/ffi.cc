// XLA FFI handlers of the fluidcraft kernels.
//
// Each handler checks the buffers XLA passes, then calls the host launcher in
// fluidcraft/kernels/launch.h on XLA's stream. Every operand is (E_k, n_0, ..., n_{N-1})
// with E_k in {1, E}; every result is (E, n_0, ..., n_{N-1}). All operands and
// results share one dtype, float32 or float64.
//
// The handlers only enqueue kernels on the given stream, so they are declared
// command-buffer compatible: XLA may record them into CUDA graphs.

#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>

#include "fluidcraft/kernels/launch.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

struct Buffers {
  fluidcraft::kernels::DType dtype = fluidcraft::kernels::DType::F32;
  fluidcraft::kernels::Shape shape{};
  std::vector<const void*> in;
  std::vector<int64_t> in_envs;
  std::vector<void*> out;
};

ffi::Error dtype_of(ffi::DataType t, fluidcraft::kernels::DType* out) {
  if (t == ffi::DataType::F32) {
    *out = fluidcraft::kernels::DType::F32;
    return ffi::Error::Success();
  }
  if (t == ffi::DataType::F64) {
    *out = fluidcraft::kernels::DType::F64;
    return ffi::Error::Success();
  }
  return ffi::Error::InvalidArgument("fluidcraft kernels take float32 or float64 arrays");
}

// Decode n_in operands and n_out results of rank ndim + 1 into `b`.
ffi::Error decode(const ffi::RemainingArgs& args, const ffi::RemainingRets& rets, int64_t ndim,
                  size_t n_in, size_t n_out, Buffers* b) {
  if (ndim != 2 && ndim != 3) return ffi::Error::InvalidArgument("ndim must be 2 or 3");
  if (args.size() != n_in || rets.size() != n_out) {
    return ffi::Error::InvalidArgument("expected " + std::to_string(n_in) + " operands and " +
                                       std::to_string(n_out) + " results, got " +
                                       std::to_string(args.size()) + " and " +
                                       std::to_string(rets.size()));
  }
  b->shape.ndim = static_cast<int>(ndim);
  b->shape.envs = 1;
  b->in.reserve(n_in);
  b->in_envs.reserve(n_in);
  b->out.reserve(n_out);
  ffi::DataType first = ffi::DataType::INVALID;
  for (size_t k = 0; k < n_in; ++k) {
    auto buf = args.get<ffi::AnyBuffer>(k);
    if (buf.has_error()) return buf.error();
    const auto dims = buf->dimensions();
    if (static_cast<int64_t>(dims.size()) != ndim + 1)
      return ffi::Error::InvalidArgument("operand " + std::to_string(k) + " has the wrong rank");
    if (k == 0) {
      first = buf->element_type();
      if (auto e = dtype_of(first, &b->dtype); e.failure()) return e;
      for (int64_t d = 0; d < ndim; ++d) b->shape.n[d] = dims[d + 1];
    } else {
      if (buf->element_type() != first)
        return ffi::Error::InvalidArgument("all operands must share one dtype");
      for (int64_t d = 0; d < ndim; ++d)
        if (dims[d + 1] != b->shape.n[d])
          return ffi::Error::InvalidArgument("all operands must share one grid");
    }
    if (dims[0] != 1) {
      if (b->shape.envs != 1 && b->shape.envs != dims[0])
        return ffi::Error::InvalidArgument("environment counts must be 1 or E");
      b->shape.envs = dims[0];
    }
    b->in.push_back(buf->untyped_data());
    b->in_envs.push_back(dims[0]);
  }
  for (size_t k = 0; k < n_out; ++k) {
    auto res = rets.get<ffi::AnyBuffer>(k);
    if (res.has_error()) return res.error();
    ffi::AnyBuffer out = **res;
    const auto dims = out.dimensions();
    if (static_cast<int64_t>(dims.size()) != ndim + 1 || dims[0] != b->shape.envs ||
        out.element_type() != first)
      return ffi::Error::InvalidArgument("result " + std::to_string(k) + " has the wrong type");
    for (int64_t d = 0; d < ndim; ++d)
      if (dims[d + 1] != b->shape.n[d])
        return ffi::Error::InvalidArgument("results must share the operand grid");
    b->out.push_back(out.untyped_data());
  }
  return ffi::Error::Success();
}

ffi::Error status(cudaError_t err) {
  if (err == cudaSuccess) return ffi::Error::Success();
  return ffi::Error::Internal(std::string("fluidcraft kernel launch failed: ") +
                              cudaGetErrorString(err));
}

// ---- kernel C ---------------------------------------------------------------

ffi::Error BdimMixForwardImpl(cudaStream_t stream, ffi::RemainingArgs args,
                              ffi::RemainingRets rets, int64_t ndim, double h, int64_t mover) {
  Buffers b;
  const size_t n = static_cast<size_t>(ndim);
  if (auto e = decode(args, rets, ndim, 3 * n + n * n, n, &b); e.failure()) return e;
  return status(fluidcraft::kernels::bdim_mix_forward(b.dtype, b.shape, b.in.data(), b.in_envs.data(),
                                         b.out.data(), h, static_cast<int>(mover), stream));
}

ffi::Error BdimMixAdjointImpl(cudaStream_t stream, ffi::RemainingArgs args,
                              ffi::RemainingRets rets, int64_t ndim, double h, int64_t mover) {
  Buffers b;
  const size_t n = static_cast<size_t>(ndim);
  if (auto e = decode(args, rets, ndim, 2 * n + n * n, 2 * n, &b); e.failure()) return e;
  return status(fluidcraft::kernels::bdim_mix_adjoint(b.dtype, b.shape, b.in.data(), b.in_envs.data(),
                                         b.out.data(), h, static_cast<int>(mover), stream));
}

// ---- kernel A ---------------------------------------------------------------

using AdvectLauncher = cudaError_t (*)(fluidcraft::kernels::DType, const fluidcraft::kernels::Shape&, const void* const*,
                                       const int64_t*, void* const*, double, double, double, int,
                                       cudaStream_t);

ffi::Error advect(AdvectLauncher launch, size_t inputs_per_dim, cudaStream_t stream,
                  const ffi::RemainingArgs& args, const ffi::RemainingRets& rets, int64_t ndim,
                  double h, double nu, double dt, int64_t mover) {
  Buffers b;
  const size_t n = static_cast<size_t>(ndim);
  if (auto e = decode(args, rets, ndim, inputs_per_dim * n, n, &b); e.failure()) return e;
  return status(launch(b.dtype, b.shape, b.in.data(), b.in_envs.data(), b.out.data(), h, nu, dt,
                       static_cast<int>(mover), stream));
}

ffi::Error AdvectForwardImpl(cudaStream_t stream, ffi::RemainingArgs args,
                             ffi::RemainingRets rets, int64_t ndim, double h, double nu,
                             double dt, int64_t mover) {
  return advect(fluidcraft::kernels::advect_forward, 1, stream, args, rets, ndim, h, nu, dt, mover);
}

ffi::Error AdvectTangentImpl(cudaStream_t stream, ffi::RemainingArgs args,
                             ffi::RemainingRets rets, int64_t ndim, double h, double nu,
                             double dt, int64_t mover) {
  return advect(fluidcraft::kernels::advect_tangent, 2, stream, args, rets, ndim, h, nu, dt, mover);
}

ffi::Error AdvectAdjointImpl(cudaStream_t stream, ffi::RemainingArgs args,
                             ffi::RemainingRets rets, int64_t ndim, double h, double nu,
                             double dt, int64_t mover) {
  return advect(fluidcraft::kernels::advect_adjoint, 2, stream, args, rets, ndim, h, nu, dt, mover);
}

// ---- kernel B ---------------------------------------------------------------

ffi::Error RbgsForwardImpl(cudaStream_t stream, ffi::RemainingArgs args,
                           ffi::RemainingRets rets, int64_t ndim, double h, int64_t sweeps,
                           bool red_first, int64_t mover) {
  Buffers b;
  const size_t n = static_cast<size_t>(ndim);
  if (auto e = decode(args, rets, ndim, 2 + n, 1, &b); e.failure()) return e;
  return status(fluidcraft::kernels::rbgs_forward(b.dtype, b.shape, b.in.data(), b.in_envs.data(),
                                     b.out.data(), h, static_cast<int>(sweeps), red_first,
                                     static_cast<int>(mover), stream));
}

ffi::Error RbgsAdjointImpl(cudaStream_t stream, ffi::RemainingArgs args,
                           ffi::RemainingRets rets, int64_t ndim, double h, int64_t sweeps,
                           bool red_first, int64_t mover) {
  Buffers b;
  const size_t n = static_cast<size_t>(ndim);
  if (auto e = decode(args, rets, ndim, 1 + n, 2, &b); e.failure()) return e;
  return status(fluidcraft::kernels::rbgs_adjoint(b.dtype, b.shape, b.in.data(), b.in_envs.data(),
                                     b.out.data(), h, static_cast<int>(sweeps), red_first,
                                     static_cast<int>(mover), stream));
}

}  // namespace

#define FLUIDCRAFT_CMD_BUFFER {ffi::Traits::kCmdBufferCompatible}

XLA_FFI_DEFINE_HANDLER_SYMBOL(FluidCraftBdimMixForward, BdimMixForwardImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .RemainingRets()
                                  .Attr<int64_t>("ndim")
                                  .Attr<double>("h")
                                  .Attr<int64_t>("mover"),
                              FLUIDCRAFT_CMD_BUFFER);

XLA_FFI_DEFINE_HANDLER_SYMBOL(FluidCraftBdimMixAdjoint, BdimMixAdjointImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .RemainingRets()
                                  .Attr<int64_t>("ndim")
                                  .Attr<double>("h")
                                  .Attr<int64_t>("mover"),
                              FLUIDCRAFT_CMD_BUFFER);

XLA_FFI_DEFINE_HANDLER_SYMBOL(FluidCraftAdvectForward, AdvectForwardImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .RemainingRets()
                                  .Attr<int64_t>("ndim")
                                  .Attr<double>("h")
                                  .Attr<double>("nu")
                                  .Attr<double>("dt")
                                  .Attr<int64_t>("mover"),
                              FLUIDCRAFT_CMD_BUFFER);

XLA_FFI_DEFINE_HANDLER_SYMBOL(FluidCraftAdvectTangent, AdvectTangentImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .RemainingRets()
                                  .Attr<int64_t>("ndim")
                                  .Attr<double>("h")
                                  .Attr<double>("nu")
                                  .Attr<double>("dt")
                                  .Attr<int64_t>("mover"),
                              FLUIDCRAFT_CMD_BUFFER);

XLA_FFI_DEFINE_HANDLER_SYMBOL(FluidCraftAdvectAdjoint, AdvectAdjointImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .RemainingRets()
                                  .Attr<int64_t>("ndim")
                                  .Attr<double>("h")
                                  .Attr<double>("nu")
                                  .Attr<double>("dt")
                                  .Attr<int64_t>("mover"),
                              FLUIDCRAFT_CMD_BUFFER);

XLA_FFI_DEFINE_HANDLER_SYMBOL(FluidCraftRbgsForward, RbgsForwardImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .RemainingRets()
                                  .Attr<int64_t>("ndim")
                                  .Attr<double>("h")
                                  .Attr<int64_t>("sweeps")
                                  .Attr<bool>("red_first")
                                  .Attr<int64_t>("mover"),
                              FLUIDCRAFT_CMD_BUFFER);

XLA_FFI_DEFINE_HANDLER_SYMBOL(FluidCraftRbgsAdjoint, RbgsAdjointImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .RemainingRets()
                                  .Attr<int64_t>("ndim")
                                  .Attr<double>("h")
                                  .Attr<int64_t>("sweeps")
                                  .Attr<bool>("red_first")
                                  .Attr<int64_t>("mover"),
                              FLUIDCRAFT_CMD_BUFFER);
