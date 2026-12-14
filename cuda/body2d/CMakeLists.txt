# Moving-body parts of the whole-step solver:
# swimmer and rigid-body geometry on the body's window, BDIM weights, weak-link
# pinning, momentum-free deformation, sigma, and the Schur parts (influence
# right-hand sides, fixed-order impulses, the small solve on the device).
#
# Included from cuda/CMakeLists.txt; uses its FLUIDCRAFT_CUDA_FLAGS (no fast math,
# no FMA contraction) and XLA_FFI_INCLUDE_DIR.
#
#   fluidcraft_body2d   static library with the host launchers of include/fluidcraft/body2d/body.h,
#                       for the whole-step solver to link;
#   _fluidcraft_body2d  Python extension: XLA FFI handlers (fluidcraft.cuda.body2d) and the workspace sizes.

add_library(fluidcraft_body2d STATIC
  src/swimmer.cu
  src/schur.cu
  src/rigid.cu
  src/kinematics.cu)
target_include_directories(fluidcraft_body2d PUBLIC include)
target_compile_options(fluidcraft_body2d PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:${FLUIDCRAFT_CUDA_FLAGS} --resource-usage>)
target_link_libraries(fluidcraft_body2d PUBLIC CUDA::cudart_static)
set_target_properties(fluidcraft_body2d PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

nanobind_add_module(_fluidcraft_body2d NB_STATIC src/ffi.cc src/module.cc)
target_include_directories(_fluidcraft_body2d PRIVATE include "${XLA_FFI_INCLUDE_DIR}")
target_compile_options(_fluidcraft_body2d PRIVATE ${FLUIDCRAFT_CXX_FLAGS})
target_link_libraries(_fluidcraft_body2d PRIVATE fluidcraft_body2d CUDA::cudart_static)
