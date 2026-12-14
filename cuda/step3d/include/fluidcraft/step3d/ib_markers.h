// Markers of the immersed-boundary (IB) thin structures on the 3D core: storage, deterministic binning, and the
// Roma 3-point interpolation E and spreading E^T (parts P1 and P2).
//
// Plain C++ host API. The arithmetic is that of fluidcraft.ref.markers.ib.Transfer: component d lives on the lower d-faces of
// the stored (n0, n1, n2) grid (fluidcraft.ref.grid: a bounded direction stores ghost[d] layers per side), the marker
// X (length units) has the continuous stored index s_e = X_e / h - o_e + ghost[e] for component d, with o_e = 0 for
// e = d and 1/2 otherwise; E takes the 3 x 3 x 3 faces around rint(s) with the weights phi(r0) phi(r1) phi(r2).
//
// Determinism: the markers are sorted by (tile of 8^3 cells, position inside the tile
// quantized to h / 128) with a stable radix sort, so the order does not depend on the input order unless two markers
// lie within h / 128 of each other; E^T is a gather, one thread per face, summing over the markers of the 27
// neighbouring tiles in a fixed order (tile offsets ascending, then the sorted order). No atomics.

#pragma once

#include <memory>
#include <vector>

namespace fluidcraft::step3d {

struct IbGrid {
  int n[3] = {0, 0, 0};          // stored cells per axis (ghost layers included)
  int ghost[3] = {0, 0, 0};      // ghost layers per side (0 in periodic directions)
  int periodic[3] = {1, 1, 1};
  double h = 0.0;
};

constexpr int kIbTile = 8;       // cells per tile edge

class IbMarkers {
 public:
  IbMarkers(const IbGrid& g, int capacity);
  ~IbMarkers();
  IbMarkers(const IbMarkers&) = delete;
  IbMarkers& operator=(const IbMarkers&) = delete;

  int count() const;
  // Positions (m x 3, axis order 0, 1, 2), from the host or from device memory; both sort and bin on `stream`.
  void set_positions_host(const double* X, int m, void* stream = nullptr);
  void set_positions_device(const double* X, int m, void* stream = nullptr);
  // U = E u (device: u0..u2 face fields of the stored grid, U m x 3 in the input order of the markers).
  void interp(const double* u0, const double* u1, const double* u2, double* U, void* stream = nullptr) const;
  // f = E^T F (add = 0) or f += E^T F (add = 1) on every face (device: F m x 3, in the input order).
  void spread(const double* F, double* f0, double* f1, double* f2, int add, void* stream = nullptr) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> im;
};

}  // namespace fluidcraft::step3d
