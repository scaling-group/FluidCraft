// A deforming body with a prescribed shape and surface motion on the bounded flow of the 3D core (heart stage L2): the step of
// fluidcraft.ref.prescribed_deforming.make_deforming_step (fluidcraft.ref.boundary's bounded step
// with outflow = "balance") as the core's flow (flow.h, FlowConfig::moving = 1, sigma = 1, outflow_live = 3) plus one
// module. The geometry of the step's end (the BDIM data mu0, mu1 n and the body velocity on every face, and the
// divergence source sigma at the cell centres) is set by the caller before each step, as the reference measures
// it (fluidcraft.fast.deform3d computes it with the reference's functions and uploads it). The module records, at the
// points of the core's step,
//
//   pre-stage 1     the Poisson weights mu0 times the face weights, poisson3d's refresh, the coarse levels by Galerkin
//                   passes on the device, the coarsest level's deflated inverse (the kernels of rigid.cuh)
//   immerse         the mixing of the filled candidate (bdim.mix), the mixed field filled again (prescribed faces
//                   kept) and, in stage 2, averaged with u1
//   compat          the balance correction (fluidcraft.ref.boundary.make_outflow, balance=sigma): the sum of the
//                   projection's right-hand side over the live cells is removed on the outflow faces next to live
//                   cells in proportion to their mu0; the sums before and after into the record of the step
//
// so that the whole step is one CUDA graph (FlowConfig::host = 0) or the same launches from the host (1). Host API,
// plain C++.

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "flow.h"

namespace fluidcraft::step3d {

struct DeformConfig {
  int hist_cap = 65536;  // steps of the record kept on the device (a ring)
};

class Deform {
 public:
  Deform(const FlowConfig& fc, const DeformConfig& dc);
  ~Deform();
  Deform(const Deform&) = delete;
  Deform& operator=(const Deform&) = delete;

  Flow& flow();
  void prepare();
  // A named buffer of the module ("mu0_<d>", "mu1n_<d><e>", "body<d>": cell-sized float64) or of the flow.
  void set(const std::string& name, const void* host, size_t bytes, int elem);
  // The same from device memory on the current device (a copy on the step's stream, synchronized).
  void set_device(const std::string& name, const void* dev, size_t bytes);
  void get(const std::string& name, void* host, size_t bytes) const;
  void advance(int nsteps);
  // Rows of history_width() doubles for the last n steps (at most hist_cap): t, then per stage the excess before
  // the correction, the excess after it, the net flux out through the outflow faces next to live cells after it,
  // the share total (h^2 times the sum of mu0 over those faces).
  std::vector<double> history(int n);
  int history_width() const;
  std::vector<std::string> recipe() const;
  std::string describe() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> im;
};

}  // namespace fluidcraft::step3d
