// Convection schemes of the device steps, by the codes of fluidcraft.cuda.schemes, and the scheme a
// step's Config holds when none is given. This is the one definition of the default in the CUDA
// layer: QUICK, as fluidcraft.ref.ops.DEFAULT_CONVECTION. The Python
// wrappers always pass the scheme they resolved; the default here serves a Config built directly.

#pragma once

namespace fluidcraft {

constexpr int kSchemeCentral = 0, kSchemeQuick = 1, kSchemeQuickLimited = 2;
// QUICK with WENO-Z weights (ops.CONVECTION["weno3"]); the 3D core (Flow3D) only, through fluidcraft.cuda.schemes.
constexpr int kSchemeWeno3 = 3;
constexpr int kDefaultScheme = kSchemeQuick;

}  // namespace fluidcraft
