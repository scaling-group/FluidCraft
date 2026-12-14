# The 3D weighted Poisson solver: the library fluidcraft_poisson3d (src/solver.cu) and
# the extension _fluidcraft_poisson3d; its host interface is include/fluidcraft/poisson3d/poisson.h (and the
# per-cell operator include/fluidcraft/poisson3d/operator.cuh, used by the 3D step). Built from cuda/CMakeLists.txt
# with the same flags as the kernels (determinism: no fast-math, no implicit FMA, IEEE division and square root, denormals kept).

add_library(fluidcraft_poisson3d STATIC src/solver.cu)
target_include_directories(fluidcraft_poisson3d PUBLIC include PRIVATE src ${PROJECT_SOURCE_DIR}/include)
target_compile_options(fluidcraft_poisson3d PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:${FLUIDCRAFT_CUDA_FLAGS} --extended-lambda>)
target_link_libraries(fluidcraft_poisson3d PUBLIC CUDA::cudart_static)
set_target_properties(fluidcraft_poisson3d PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

nanobind_add_module(_fluidcraft_poisson3d NB_STATIC src/module.cc)
target_include_directories(_fluidcraft_poisson3d PRIVATE src)
target_compile_options(_fluidcraft_poisson3d PRIVATE ${FLUIDCRAFT_CXX_FLAGS})
target_link_libraries(_fluidcraft_poisson3d PRIVATE fluidcraft_poisson3d CUDA::cudart_static)
