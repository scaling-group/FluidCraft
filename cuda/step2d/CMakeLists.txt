# The whole-step BDIM solver of 2D: the extension _fluidcraft_step2d.
# Built from cuda/CMakeLists.txt with the same flags as the kernels (determinism: no
# fast-math, no implicit FMA, IEEE division and square root, denormals kept).

add_library(fluidcraft_step2d STATIC src/step.cu)
target_include_directories(fluidcraft_step2d PRIVATE src ${PROJECT_SOURCE_DIR}/include)
target_compile_options(fluidcraft_step2d PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:${FLUIDCRAFT_CUDA_FLAGS}>)
target_link_libraries(fluidcraft_step2d PUBLIC fluidcraft_body2d CUDA::cudart_static)
set_target_properties(fluidcraft_step2d PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

nanobind_add_module(_fluidcraft_step2d NB_STATIC src/module.cc)
target_include_directories(_fluidcraft_step2d PRIVATE src ${PROJECT_SOURCE_DIR}/include)
target_compile_options(_fluidcraft_step2d PRIVATE ${FLUIDCRAFT_CXX_FLAGS})
target_link_libraries(_fluidcraft_step2d PRIVATE fluidcraft_step2d CUDA::cudart_static)
