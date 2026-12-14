# Kernels and their host launchers (include/fluidcraft/kernels/launch.h) and the extension _fluidcraft_kernels.
# The launchers take raw device pointers and a CUDA stream. The shared headers (advect.cuh, bdim_mix.cuh) are in
# cuda/include.
#
# Included from cuda/CMakeLists.txt; uses its FLUIDCRAFT_CUDA_FLAGS (no fast math, no FMA contraction),
# FLUIDCRAFT_CXX_FLAGS and XLA_FFI_INCLUDE_DIR.

add_library(fluidcraft_kernels STATIC
  src/bdim_mix.cu
  src/advect.cu
  src/smoother.cu)
target_include_directories(fluidcraft_kernels PUBLIC include ${PROJECT_SOURCE_DIR}/include)
target_compile_options(fluidcraft_kernels PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:${FLUIDCRAFT_CUDA_FLAGS}>)
target_link_libraries(fluidcraft_kernels PUBLIC CUDA::cudart_static)
set_target_properties(fluidcraft_kernels PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

# XLA FFI handlers and the nanobind module (fluidcraft.cuda.kernels).
nanobind_add_module(_fluidcraft_kernels NB_STATIC src/ffi.cc src/module.cc)
target_include_directories(_fluidcraft_kernels PRIVATE "${XLA_FFI_INCLUDE_DIR}")
target_compile_options(_fluidcraft_kernels PRIVATE ${FLUIDCRAFT_CXX_FLAGS})
target_link_libraries(_fluidcraft_kernels PRIVATE fluidcraft_kernels CUDA::cudart_static)
