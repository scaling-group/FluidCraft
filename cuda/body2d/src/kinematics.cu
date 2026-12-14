// Swimmer kinematics on the device: the type-10 gait alone
// (kinematics.cuh); swimmer.cu fuses the same device function with prep.

#include <cuda_runtime.h>

#include <cstdint>

#include "fluidcraft/body2d/body.h"
#include "fluidcraft/body2d/kinematics.cuh"

namespace fluidcraft {
namespace body2d {
namespace {

__global__ void __launch_bounds__(kKinThreads) lateral_kernel(KinArgs a) {
  griddep_begin();
  extern __shared__ double sh[];
  swimmer_place(a, sh);
}

}  // namespace

cudaError_t swimmer_place_lateral(const SwimmerDesc& d, const LateralGait& gait, const double* s,
                                 const double* width, const double* xc, const double* alpha,
                                 const double* t, SwimmerWork& w, cudaStream_t stream) {
  const size_t smem = static_cast<size_t>(kin_smem_doubles(d.npoints, d.nvert)) * sizeof(double);
  // once per device, at most what the device allows
  const size_t lim = opt_in_smem(reinterpret_cast<const void*>(lateral_kernel), 220 * 1024);
  if (smem > lim) return cudaErrorInvalidValue;
  KinArgs a{d, 0, gait, CurvatureGait{}, s, width, xc, alpha, t, w};
  launch(lateral_kernel, d.envs, kKinThreads, smem, stream, a);
  return cudaGetLastError();
}

}  // namespace body2d
}  // namespace fluidcraft
