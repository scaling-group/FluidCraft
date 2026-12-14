# fluidcraft performance layer: CUDA kernels, built for sm_90 by default.
#
#   cmake -S cuda -B build -G Ninja -DPython_EXECUTABLE=$(which python)
#   cmake --build build
#
# GPU architectures: CMAKE_CUDA_ARCHITECTURES, default 90 (built for sm_90, tested on H200). Another list is
# given on the command line, for example -DCMAKE_CUDA_ARCHITECTURES=native (the GPUs of this machine) or
# -DCMAKE_CUDA_ARCHITECTURES="86;120"; docs/gpus.md lists what was measured on which GPU.
#
# Produces the Python extension _fluidcraft_kernels from cuda/kernels (XLA FFI handlers exported as
# capsules through nanobind) and the optional parts below. The Python package fluidcraft.cuda.kernels imports the
# extension when its directory is on sys.path.

cmake_minimum_required(VERSION 3.26)
# The default must be set before project(): CMake otherwise fills in the compiler's own default.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  set(CMAKE_CUDA_ARCHITECTURES 90 CACHE STRING "GPU architectures of the CUDA kernels (default 90; native, 86;120, ...)")
endif()
project(fluidcraft_cuda LANGUAGES CXX CUDA)
# A build tree configured before this option existed holds the compiler's default (52 or 75) that CMake cached
# itself, with its own help string; the earlier CMakeLists replaced it with 90 after project(). It was never a
# choice, so the default applies. A value given on the command line carries another help string and stays.
get_property(fluidcraft_arch_help CACHE CMAKE_CUDA_ARCHITECTURES PROPERTY HELPSTRING)
if(fluidcraft_arch_help STREQUAL "CUDA architectures")
  set(CMAKE_CUDA_ARCHITECTURES 90 CACHE STRING "GPU architectures of the CUDA kernels (default 90; native, 86;120, ...)"
      FORCE)
endif()
message(STATUS "fluidcraft CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(CUDAToolkit REQUIRED)
find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind CONFIG REQUIRED)

execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import jax.ffi; print(jax.ffi.include_dir())"
  OUTPUT_VARIABLE XLA_FFI_INCLUDE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
message(STATUS "XLA FFI headers: ${XLA_FFI_INCLUDE_DIR}")

# Determinism: no fast-math, no implicit FMA
# contraction, IEEE division and square root, denormals kept. FMA is written
# explicitly where it is wanted.
set(FLUIDCRAFT_CUDA_FLAGS
    --fmad=false
    --prec-div=true
    --prec-sqrt=true
    --ftz=false
    -lineinfo
    -Xptxas=-warn-spills)
set(FLUIDCRAFT_CXX_FLAGS -fno-fast-math -ffp-contract=off)

# Kernels and their host launchers, and the extension _fluidcraft_kernels (cuda/kernels); always built.
add_subdirectory(kernels)

# Moving-body parts (cuda/body2d): library fluidcraft_body2d and
# extension _fluidcraft_body2d.
option(FLUIDCRAFT_WITH_BODY2D "Build the moving-body parts (cuda/body2d)" ON)
if(FLUIDCRAFT_WITH_BODY2D)
  add_subdirectory(body2d)
endif()

# The whole-step solver (cuda/step2d): extension _fluidcraft_step2d.
# Each part is optional, so that a failing part can be switched off without losing _fluidcraft_kernels.
option(FLUIDCRAFT_WITH_STEP2D "Build the whole-step solver (cuda/step2d)" ON)
if(FLUIDCRAFT_WITH_STEP2D AND FLUIDCRAFT_WITH_BODY2D)
  add_subdirectory(step2d)
endif()

# The 3D weighted Poisson solver (cuda/poisson3d): extension _fluidcraft_poisson3d.
option(FLUIDCRAFT_WITH_POISSON3D "Build the 3D Poisson solver (cuda/poisson3d)" ON)
if(FLUIDCRAFT_WITH_POISSON3D)
  add_subdirectory(poisson3d)
endif()

# The 3D core (cuda/step3d): library fluidcraft_step3d (the field
# kernels, the step driver, the flow). Needs cuda/poisson3d.
option(FLUIDCRAFT_WITH_STEP3D "Build the 3D core (cuda/step3d)" ON)
if(FLUIDCRAFT_WITH_STEP3D AND FLUIDCRAFT_WITH_POISSON3D)
  add_subdirectory(step3d)
endif()

# Further source folders, each with a CMakeLists.txt of its own, built against the targets above (a list of
# absolute paths; empty by default). Each folder installs its own modules.
set(FLUIDCRAFT_EXTRA_DIRS "" CACHE STRING "further CMake source folders built against these targets")
foreach(fluidcraft_dir IN LISTS FLUIDCRAFT_EXTRA_DIRS)
  get_filename_component(fluidcraft_dir_name "${fluidcraft_dir}" NAME)
  add_subdirectory("${fluidcraft_dir}" "${CMAKE_BINARY_DIR}/extra/${fluidcraft_dir_name}")
endforeach()

# Install: every extension module this configuration built, side by side in one folder,
#   cmake --install build --prefix <folder>
# The modules link the CUDA runtime statically, so the folder needs nothing else; Python finds them once
# <folder> is on sys.path (cuda/install.sh writes a .pth file for this; docs/install.md).
foreach(fluidcraft_ext IN ITEMS _fluidcraft_kernels _fluidcraft_body2d _fluidcraft_step2d _fluidcraft_poisson3d
                               _fluidcraft_step3d)
  if(TARGET ${fluidcraft_ext})
    install(TARGETS ${fluidcraft_ext} LIBRARY DESTINATION . RUNTIME DESTINATION .)
  endif()
endforeach()
# The architectures beside the modules, one line (for example 90, or 86;120): fluidcraft.status() compares them
# with the compute capability of the GPUs it finds. native, all and all-major are written as the list CMake
# resolved them to.
set(fluidcraft_archs "${CMAKE_CUDA_ARCHITECTURES}")
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "native" AND CMAKE_CUDA_ARCHITECTURES_NATIVE)
  set(fluidcraft_archs "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
elseif(CMAKE_CUDA_ARCHITECTURES STREQUAL "all" AND CMAKE_CUDA_ARCHITECTURES_ALL)
  set(fluidcraft_archs "${CMAKE_CUDA_ARCHITECTURES_ALL}")
elseif(CMAKE_CUDA_ARCHITECTURES STREQUAL "all-major" AND CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR)
  set(fluidcraft_archs "${CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR}")
endif()
install(CODE "file(WRITE \"\${CMAKE_INSTALL_PREFIX}/fluidcraft-cuda-archs.txt\" \"${fluidcraft_archs}\\n\")")
