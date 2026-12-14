// A 2D geometrically exact (Simo-Reissner) beam on the device: the arithmetic of fluidcraft.ref.structures.solid
// (beam2d) with the element's internal force and tangent written out (the reference takes them by automatic
// differentiation).
//
// Unknowns per node: x, y, theta (node j: 3j, 3j + 1, 3j + 2). Elements of two nodes with the reference length L0 and
// curvature k0 (from the nodal angles, as beam2d). One CUDA block assembles (elements in two passes, even then odd,
// so no two threads add to the same entry); all sums in a fixed order (deterministic).
// Plain C++ host API.

#pragma once

#include <memory>
#include <vector>

namespace fluidcraft::step3d {

struct IbBeamConfig {
  std::vector<double> node_xy;      // (N, 2) reference positions
  std::vector<double> node_theta;   // (N,) reference angles
  std::vector<int> elements;        // (E, 2) node pairs
  double EA = 0.0, GA = 0.0, EI = 0.0, rhoA = 0.0, rhoI = 0.0;
  std::vector<int> fixed;           // (3N,) 1 where the unknown is fixed
  double dt = 0.0, rho_inf = 1.0;
  double tol = 1e-12;               // Newton: max|r| / scale <= tol, or the update <= 1e-14 max(1, max|q|)
  int newton = 30;
};

class IbBeam {
 public:
  explicit IbBeam(const IbBeamConfig& c);
  ~IbBeam();
  IbBeam(const IbBeam&) = delete;
  IbBeam& operator=(const IbBeam&) = delete;
  int unknowns() const;
  // Internal force and tangent at q (host), for the tests.
  void internal(const std::vector<double>& q, std::vector<double>& fint, std::vector<double>& K);

 private:
  struct Impl;
  std::unique_ptr<Impl> im;
};

}  // namespace fluidcraft::step3d
