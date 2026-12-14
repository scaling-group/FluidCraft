# The 3D CUDA core: the field kernels
# (include/fluidcraft/step3d/flow.cuh, namespace fluidcraft::step3d), the step
# driver (src/recipe.cu), the flow with its modules (src/flow.cu) and the temperature module with the
# temperature-only configuration (src/heat.cu, kernels in include/fluidcraft/step3d/heat.cuh) and moving
# rigid bodies on the bounded flow (src/rigid.cu, kernels in include/fluidcraft/step3d/rigid.cuh; valve case V1) and
# swimmers (src/swim.cu, kernels in include/fluidcraft/step3d/swim.cuh; C6c).
# The extension _fluidcraft_step3d (src/module.cc, one binding file per
# part: src/bind_heat.cc for the temperature-only configuration). It uses the 3D Poisson solver through its host interface (cuda/poisson3d/include/fluidcraft/poisson3d/poisson.h), so
# FLUIDCRAFT_WITH_POISSON3D must be on. Same determinism flags as the other kernels.

if(NOT TARGET fluidcraft_poisson3d)
  message(FATAL_ERROR "cuda/step3d needs cuda/poisson3d (FLUIDCRAFT_WITH_POISSON3D=ON)")
endif()

add_library(fluidcraft_step3d STATIC src/recipe.cu src/flow.cu src/heat.cu src/rigid.cu src/deform.cu src/swim.cu
            src/ib_markers.cu src/ib_beam.cu src/ib_couple.cu)
target_include_directories(fluidcraft_step3d PUBLIC include ${PROJECT_SOURCE_DIR}/include)
target_compile_options(fluidcraft_step3d PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:${FLUIDCRAFT_CUDA_FLAGS} --extended-lambda>)
target_link_libraries(fluidcraft_step3d PUBLIC fluidcraft_poisson3d CUDA::cudart_static)
set_target_properties(fluidcraft_step3d PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

# The Python extension _fluidcraft_step3d (fluidcraft.cuda.step3d, fluidcraft.cuda.heat3d): the flow with any configuration,
# bounded directions included, and the temperature-only configuration (C5).
nanobind_add_module(_fluidcraft_step3d NB_STATIC src/module.cc src/bind_flow.cc src/bind_heat.cc src/bind_rigid.cc src/bind_deform.cc src/bind_swim.cc
                    src/bind_ib.cc)
target_include_directories(_fluidcraft_step3d PRIVATE include)
target_compile_options(_fluidcraft_step3d PRIVATE ${FLUIDCRAFT_CXX_FLAGS})
target_link_libraries(_fluidcraft_step3d PRIVATE fluidcraft_step3d fluidcraft_poisson3d CUDA::cudart_static)
