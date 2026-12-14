// Swimmers on the 3D core (include/fluidcraft/step3d/swim.h; kernels in include/fluidcraft/step3d/swim.cuh and
// swim_stage.cuh): the step of a swimmer with a prescribed motion or free bodies on the core's all-periodic flow (Swim),
// in the core's axis order.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cstdint>
#include <cuda_runtime.h>

// The core's field kernels under a name of their own (they are also compiled in flow.cu; deform.cu does the same
// with rigid.cuh), poisson3d's operator arithmetic with them.
namespace swk {
#include "fluidcraft/step3d/flow.cuh"
}  // namespace swk
namespace kern3 = ::swk::fluidcraft::step3d;
namespace kop = ::swk::fluidcraft::poisson3d::op;
// rigid.cuh's hierarchy kernels (the Galerkin passes over the whole grid, the coarsest dense inverse), as deform.cu.
namespace swr {
#include "fluidcraft/step3d/rigid.cuh"
}  // namespace swr
namespace rbs = ::swr::fluidcraft::step3d::rb;

#include "fluidcraft/step3d/swim_stage.cuh"
#include "fluidcraft/step3d/flow.h"
#include "fluidcraft/step3d/recipe.h"
#include "fluidcraft/step3d/swim.h"
#include "fluidcraft/poisson3d/poisson.h"
#include "fluidcraft/step3d/swim_hierarchy.cuh"

namespace fluidcraft::step3d {

namespace {

void check(cudaError_t e, const char* what, int line) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("CUDA error at step3d/swim.cu:") + std::to_string(line) + " (" + what +
                             "): " + cudaGetErrorString(e));
}
#define CK(x) check((x), #x, __LINE__)

struct Buf {
  void* p = nullptr;
  size_t bytes = 0;
  int elem = 0;
};

}  // namespace

using namespace swim;

// The geometry of the bodies' shared window: buffers and the launches of one geometry (the pose and the kinematics
// row in device memory, GeomDyn), used by Swim at every stage of a step.
struct GeomCore {
  SwimConfig c;
  int nb = 1, mb = 0, m = 0;
  int wcells = 0, nbw = 0, gpts = 0;
  std::map<std::string, Buf> bufs;
  std::vector<double> frac;
  GeomDyn* dyn = nullptr;
  double* part = nullptr;
  double* cpart = nullptr;
  double* sums = nullptr;
  GeomConst gc{};

  explicit GeomCore(const SwimConfig& cfg, cudaStream_t s) : c(cfg) {
    nb = c.bodies;
    if (nb < 1 || nb > kMaxBodies) throw std::invalid_argument("swim: 1 to 4 bodies");
    if (c.dofs != 0 && c.dofs != 4 && c.dofs != 6) throw std::invalid_argument("swim: dofs 0, 4 or 6");
    if (nb > 1 && c.dofs == 0) throw std::invalid_argument("swim: several bodies need dofs 4 or 6");
    mb = c.dofs;
    m = nb * mb;
    if (c.nodes < 3 || c.rows < 1) throw std::invalid_argument("swim: nodes and rows");
    if (c.samples < 2 || c.samples > kMaxSamples) throw std::invalid_argument("swim: samples in [2, 32]");
    int64_t wc = 1;
    for (int d = 0; d < 3; ++d) {
      if (c.win[d] < 1 || c.win[d] > c.n[d]) throw std::invalid_argument("swim: the window must fit the grid");
      if (nb > 1 && (c.bwin[d] < 1 || c.bwin[d] > c.win[d])) throw std::invalid_argument("swim: bwin inside win");
      wc *= c.win[d];
    }
    if (4 * wc >= (int64_t(1) << 31)) throw std::invalid_argument("swim: the window is too large");
    wcells = static_cast<int>(wc);
    nbw = (wcells + 255) / 256;
    gpts = static_cast<int>((4 * wc + 255) / 256);
    alloc(s, "table", static_cast<int64_t>(nb) * c.rows * 6 * c.nodes, 8);
    alloc(s, "width", c.nodes, 8);
    for (const char* nm : {"mx", "my", "ang", "vx", "vy", "rate", "ex", "ey", "iee"}) alloc(s, nm, int64_t(nb) * c.nodes, 8);
    alloc(s, "dist", 4 * wc, 8);
    alloc(s, "foot", 4 * wc, 8);
    alloc(s, "nrm", 9 * wc, 8);
    alloc(s, "udef", 3 * wc, 8);
    alloc(s, "mu0", 3 * wc, 8);
    alloc(s, "mu1n", 9 * wc, 8);
    alloc(s, "sigma", wc, 8);
    alloc(s, "fluidc", wc, 8);
    alloc(s, "live", wc, 1);
    alloc(s, "ra", wc, 1);
    alloc(s, "rb", wc, 1);
    alloc(s, "own", 4 * wc, 1);
    alloc(s, "mw", 3 * wc, 8);
    const int rows = std::max({(nb * mb * mb + m) * 3 + 1, 3 * m + 3 * nb, 1});  // mix_window's, power included
    CK(cudaMalloc(&part, sizeof(double) * static_cast<size_t>(rows) * nbw));
    CK(cudaMalloc(&cpart, sizeof(double) * std::max(gpts, 1)));
    CK(cudaMalloc(&sums, sizeof(double) * 2048));
    CK(cudaMalloc(&dyn, sizeof(GeomDyn)));
    frac.resize(c.samples);
    for (int j = 0; j < c.samples; ++j) frac[j] = static_cast<double>(j) / (c.samples - 1);
    gc.nb = nb;
    gc.mb = mb;
    gc.m = m;
    for (int d = 0; d < 3; ++d) {
      gc.n[d] = c.n[d];
      gc.win[d] = c.win[d];
      gc.bwin[d] = nb > 1 ? c.bwin[d] : c.win[d];
    }
    gc.cells = wcells;
    gc.h = c.h;
    gc.vol = c.h * c.h * c.h;
    GeomDyn h0{};
    h0.M.m = m;
    h0.M.nb = nb;
    h0.M.mb = mb > 0 ? mb : 1;
    h0.M.h = c.h;
    for (int d = 0; d < 3; ++d) {
      h0.M.n[d] = c.n[d];
      h0.M.per[d] = c.n[d] * c.h;
    }
    CK(cudaMemcpyAsync(dyn, &h0, sizeof(GeomDyn), cudaMemcpyHostToDevice, s));
    CK(cudaStreamSynchronize(s));
  }

  ~GeomCore() {
    for (auto& kv : bufs) cudaFree(kv.second.p);
    cudaFree(part);
    cudaFree(cpart);
    cudaFree(sums);
    cudaFree(dyn);
  }

  void alloc(cudaStream_t s, const std::string& name, int64_t n, int elem) {
    Buf b;
    b.bytes = static_cast<size_t>(n) * elem;
    b.elem = elem;
    CK(cudaMalloc(&b.p, std::max<size_t>(b.bytes, 16)));
    CK(cudaMemsetAsync(b.p, 0, std::max<size_t>(b.bytes, 16), s));
    bufs[name] = b;
  }

  template <typename P = double>
  P* ptr(const std::string& name) const {
    auto it = bufs.find(name);
    if (it == bufs.end()) throw std::invalid_argument("swim: no buffer " + name);
    return static_cast<P*>(it->second.p);
  }

  bool has(const std::string& name) const { return bufs.count(name) > 0; }

  void set(cudaStream_t s, const std::string& name, const void* host, size_t bytes, int elem) {
    if (name == "frac") {
      if (elem != 8 || bytes != static_cast<size_t>(c.samples) * 8) throw std::invalid_argument("frac: float64[samples]");
      std::memcpy(frac.data(), host, bytes);
      return;
    }
    auto it = bufs.find(name);
    if (it == bufs.end()) throw std::invalid_argument("swim: no buffer " + name);
    if (it->second.bytes != bytes || it->second.elem != elem) throw std::invalid_argument(name + ": size mismatch");
    CK(cudaMemcpyAsync(it->second.p, host, bytes, cudaMemcpyHostToDevice, s));
    CK(cudaStreamSynchronize(s));
  }

  // Part of a buffer from byte `offset` on (the gait control's rows of the kinematics table): every stream idle first,
  // then on the step's stream and waited for, as set.
  void set_part(cudaStream_t s, const std::string& name, size_t offset, const void* host, size_t bytes, int elem) {
    auto it = bufs.find(name);
    if (it == bufs.end()) throw std::invalid_argument("swim: no buffer " + name);
    if (it->second.elem != elem) throw std::invalid_argument(name + ": element size mismatch");
    if (offset % static_cast<size_t>(elem) != 0 || offset + bytes > it->second.bytes)
      throw std::out_of_range(name + ": the part lies outside the buffer");
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpyAsync(static_cast<char*>(it->second.p) + offset, host, bytes, cudaMemcpyHostToDevice, s));
    CK(cudaStreamSynchronize(s));
  }

  void get(cudaStream_t s, const std::string& name, void* host, size_t bytes) const {
    auto it = bufs.find(name);
    if (it == bufs.end()) throw std::invalid_argument("swim: no buffer " + name);
    if (it->second.bytes != bytes) throw std::invalid_argument(name + ": size mismatch");
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(host, it->second.p, bytes, cudaMemcpyDeviceToHost));
  }

  Imm imm() const {
    Imm I;
    I.dist = ptr("dist");
    I.nrm = ptr("nrm");
    I.udef = ptr("udef");
    I.mu0 = ptr("mu0");
    I.mu1n = ptr("mu1n");
    I.sigma = ptr("sigma");
    I.fluidc = ptr("fluidc");
    I.live = ptr<unsigned char>("live");
    I.ra = ptr<unsigned char>("ra");
    I.rb = ptr<unsigned char>("rb");
    I.own = ptr<unsigned char>("own");
    return I;
  }

  // The swimmer of body b: its placed nodes and the cull bounds.
  SwimBody swim_b(int b) const {
    SwimBody S;
    const size_t o = static_cast<size_t>(b) * c.nodes;
    S.mx = ptr("mx") + o;
    S.my = ptr("my") + o;
    S.ang = ptr("ang") + o;
    S.vx = ptr("vx") + o;
    S.vy = ptr("vy") + o;
    S.rate = ptr("rate") + o;
    S.ex = ptr("ex") + o;
    S.ey = ptr("ey") + o;
    S.iee = ptr("iee") + o;
    S.nodes = c.nodes;
    S.ds = c.ds;
    S.length = c.length;
    S.z0 = 0.0;
    S.w_h = c.prof[0];
    S.s_b = c.prof[1];
    S.s_t = c.prof[2];
    S.w_t = c.prof[3];
    S.pa = c.prof[4];
    S.pb = c.prof[5];
    S.samples = c.samples;
    S.golden = c.golden;
    S.newton = c.newton;
    S.bisect = c.bisect;
    S.bracket = c.bracket;
    S.gold = 0.5 * (std::sqrt(5.0) - 1.0);
    for (int j = 0; j < kMaxSamples; ++j) S.frac[j] = j < c.samples ? frac[j] : 0.0;
    S.cull = c.cull;
    const double slack = nb > 1 ? c.eps + (1.5 + c.contact_cells) * c.h : c.eps + 1.5 * c.h;
    S.cull_h = c.prof[0] + slack;
    S.cull_v = c.prof[5] + slack;
    for (int j = 0; j < 4; ++j) S.bb[j] = 0.0;
    return S;
  }

  // The launches of one geometry at the pose and row in dyn: the window, the placed nodes, the signed distance,
  // mu0 with the pinning, mu1 n and sigma. The mass sums and the finish follow in record_finish (after the weights,
  // when the step needs the fluid sum).
  void record_geometry(Recorder& r) const {
    GeomDyn* d = dyn;
    const GeomConst k = gc;
    r.launch("geom_begin", 0.0, [=](cudaStream_t st) { geom_begin<<<1, 1, 0, st>>>(d, k); });
    const double* width = ptr("width");
    const int nodes = c.nodes;
    for (int b = 0; b < nb; ++b) {
      const size_t o = static_cast<size_t>(b) * c.nodes;
      const double* table = ptr("table") + static_cast<size_t>(b) * c.rows * 6 * c.nodes;
      double *mx = ptr("mx") + o, *my = ptr("my") + o, *ang = ptr("ang") + o, *vx = ptr("vx") + o,
             *vy = ptr("vy") + o, *rate = ptr("rate") + o, *ex = ptr("ex") + o, *ey = ptr("ey") + o,
             *iee = ptr("iee") + o;
      double* gs = &d->gsum[b][0];
      double* pb = &d->pose[b][0];
      r.launch("place_nodes", 0.0, [=](cudaStream_t st) {
        place_nodes<true><<<1, 1024, 0, st>>>(table, nodes, 0.0, 0.0, 0.0, width, mx, my, ang, vx, vy, rate, gs,
                                              &d->row, pb);
      });
      r.launch("place_segments",
               0.0, [=](cudaStream_t st) { place_segments<<<1, 1024, 0, st>>>(mx, my, nodes, ex, ey, iee, gs); });
    }
    SwimN SN{};
    for (int b = 0; b < nb; ++b) SN.s[b] = swim_b(b);
    SN.nb = nb;
    const SdfOut o{ptr("dist"), ptr("foot"), ptr("nrm"), ptr("udef")};
    const Win* W = &d->win;
    const double h = c.h, eps = c.eps, reach = c.eps + c.contact_cells * c.h;
    unsigned char* own = ptr<unsigned char>("own");
    double* cp = cpart;
    const double* poses = &d->pose[0][0];
    const double* boxes = &d->gsum[0][0];
    const unsigned gp = static_cast<unsigned>(gpts);
    r.launch("sdf_points", 0.0, [=](cudaStream_t st) {
      sdf_points<<<gp, 256, 0, st>>>(W, SN, h, o, poses, boxes, own, reach, cp);
    });
    double* sc = sums + 2040;
    const int ng = gpts;
    r.launch("fold_contact", 0.0, [=](cudaStream_t st) { fold_rows<<<1, 256, 0, st>>>(cp, ng, 1, sc); });
    const Imm I = imm();
    const unsigned gw = static_cast<unsigned>(nbw);
    r.launch("mu_faces", 0.0, [=](cudaStream_t st) { mu_faces<<<gw, 256, 0, st>>>(W, I, eps); });
    const bool pin = m > 0 && c.weak_link > 0.0;
    if (pin) {
      r.launch("pin_init", 0.0, [=](cudaStream_t st) { pin_init<<<gw, 256, 0, st>>>(W, I); });
      unsigned char* a = I.ra;
      unsigned char* bb = I.rb;
      const double wl = c.weak_link;
      for (int it = 0; it < c.link_sweeps; ++it) {
        r.launch("pin_sweep", 0.0, [=](cudaStream_t st) { pin_sweep<<<gw, 256, 0, st>>>(W, I, wl, a, bb); });
        std::swap(a, bb);
      }
      r.launch("pin_apply", 0.0, [=](cudaStream_t st) { pin_apply<<<gw, 256, 0, st>>>(W, I, a); });
    }
    const int sg = c.sigma;
    r.launch("mu1_sigma", 0.0, [=](cudaStream_t st) { mu1_sigma<<<gw, 256, 0, st>>>(W, I, eps, h, pin ? 1 : 0, sg); });
  }

  // The mass sums and geom_finish (extent, mass matrix, correction, contact count).
  void record_finish(Recorder& r) const {
    GeomDyn* d = dyn;
    const GeomConst k = gc;
    const Imm I = imm();
    const Win* W = &d->win;
    const unsigned gw = static_cast<unsigned>(nbw);
    double* pt = part;
    double* sm = sums;
    const int nbk = nbw, cnt = (nb * mb * mb + m) * 3;
    if (m > 0) {
      const Modes* Md = &d->M;
      r.launch("mass_sums", 0.0, [=](cudaStream_t st) {
        mass_sums<<<gw, 256, 0, st>>>(W, I, Md, pt, nbk);
        fold_rows<<<1, 256, 0, st>>>(pt, nbk, cnt, sm);
      });
    }
    r.launch("geom_finish", 0.0, [=](cudaStream_t st) { geom_finish<<<1, 1, 0, st>>>(d, k, sm, sm + 2040); });
  }
};

// ---------------------------------------------------------------- the step (S2 prescribed motion, S3 free bodies)

namespace {

// The record of one stage.
struct StageRec {
  double v[kMaxAll];
  double imp[kMaxAll];
  double iters[1 + kMaxAll], res[1 + kMaxAll];
  double imbalance;
  double work[kMaxBodies];  // power: the work of each body on the fluid in the stage
};

// The bodies' state and the stage's scalars on the device (core.cuh BodyDyn without the geometry, which is GeomDyn).
struct StepDyn {
  double xc[kMaxBodies][3];
  double yaw[kMaxBodies];
  double t;
  int step;
  double q[kMaxAll], q_prev[kMaxAll];
  double gcen[3];       // the middle of the centres' bounding box (the following window's centre)
  double fluid_total;
  double spread;
  BodyVel B;
  Dv dv;
  double mixpart[kMaxAll];
  double mixu[kMaxBodies];  // power: the deformation part of each body's mixing work in the stage
  double res3[1 + kMaxAll][3];
  StageRec s[2];
  double mass0[kMaxAll * kMaxAll], c0[kMaxAll], ext0;
  double frame0[kMaxAll], q_half[kMaxAll], q_base[kMaxAll], t1;
  double contact_now;
  int escape_now;
  int first_contact, first_escape, escape_body;
  int hn;
  double ctl[kMaxAll];  // the control's generalized force over rho_f (Swim::set_control), added to force
};

struct StepConst {
  int nb, mb, m;
  double dt, vol;
  double dens[kMaxBodies];
  double force[kMaxAll];
  int predict;
  int hw, hcap;
  int power, fringe_body;
};

__device__ __forceinline__ double relres_d(const double* r3) {
  const double b = sqrt(r3[2]);
  return sqrt(r3[1]) / (b > 0.0 ? b : 1.0);
}

// Before stage 1: the pose of the step's first stage (the state's centres and yaws, row = step).
__global__ void step_begin(StepDyn* s, GeomDyn* g, int nb) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  for (int b = 0; b < nb; ++b) {
    for (int e = 0; e < 3; ++e) g->pose[b][e] = s->xc[b][e];
    g->pose[b][3] = s->yaw[b];
  }
  g->row = s->step;
  s->contact_now = 0.0;
  s->escape_now = 0;
}

// After the stage's geometry and weights: the fluid sum (cells outside the window are fluid), contact and escape.
__global__ void stage_fluid(StepDyn* s, const GeomDyn* g, const double* sums, int64_t cells, int wcells) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  s->fluid_total = static_cast<double>(cells - wcells) + sums[0];
  s->contact_now = s->contact_now + g->contact;
  if (g->escape && !s->escape_now) s->escape_now = g->escape;
}

// core.cuh stage_begin: the predicted velocity and the correction (stage 1 keeps mass0, c0 and the extent).
__global__ void stage_begin(StepDyn* d, const GeomDyn* g, const StepConst c, int stage) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const int m = c.m;
  if (stage == 0) {
    d->ext0 = g->extent;
    for (int j = 0; j < kMaxAll * kMaxAll; ++j) d->mass0[j] = g->mass[j];
    for (int j = 0; j < kMaxAll; ++j) {
      d->c0[j] = g->corr[j];
      d->q_half[j] = 0.0;
      d->q_base[j] = 0.0;
    }
    for (int k = 0; k < kMaxAll; ++k) d->B.q[k] = 0.0;
    for (int k = 0; k < m; ++k) d->B.q[k] = c.predict ? 2.0 * d->q[k] - d->q_prev[k] : d->q[k];
  }
  d->B.m = m;
  for (int k = 0; k < kMaxAll; ++k) d->B.c[k] = 0.0;
  for (int k = 0; k < m; ++k) d->B.c[k] = g->corr[k];
  StageRec z{};
  d->s[stage] = z;
  d->dv.m = m;
  for (int k = 0; k < kMaxAll; ++k) d->dv.v[k] = 0.0;
}

__global__ void stage_mix(StepDyn* d, const StepConst c, const double* sums) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  for (int j = 0; j < kMaxAll; ++j) d->mixpart[j] = 0.0;
  for (int j = 0; j < c.m; ++j)
    d->mixpart[j] = c.vol * (((0.0 + sums[j * 3]) + sums[j * 3 + 1]) + sums[j * 3 + 2]);
  if (c.power)
    for (int b = 0; b < c.nb; ++b) {
      const double* v = sums + 3 * c.m + 3 * b;
      d->mixu[b] = c.vol * (((0.0 + v[0]) + v[1]) + v[2]);
    }
}

__global__ void stage_spread(StepDyn* s, const double* sums, int stage, double vol) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const double imbalance = sums[0];
  s->spread = imbalance / s->fluid_total;
  s->s[stage].imbalance = imbalance * vol;
}

// The record of solve j (0 pressure: the flow's record, 1 + k: influence k) of the stage.
__global__ void stage_solved(StepDyn* d, const double* r3, int stage, int j) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  d->s[stage].iters[j] = r3[0];
  d->s[stage].res[j] = relres_d(r3);
}

__global__ void stage_reported(StepDyn* d, int stage, int j, const double* sums) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const double bn = sqrt(sums[0]);
  d->s[stage].res[j] = sqrt(sums[1]) / (bn > 0.0 ? bn : 1.0);
}

// core.cuh stage_schur (several bodies).
__global__ void stage_schur(StepDyn* d, const GeomDyn* g, const StepConst c, const double* sums, int stage,
                            double coef) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const int m = c.m, mb = c.mb;
  const double* sm = sums;
  const double vol = c.vol;
  double imp[kMaxAll], dimp[kMaxAll * kMaxAll];
  for (int j = 0; j < m; ++j) {
    imp[j] = d->mixpart[j] + vol * sm[j];
    const int bj = j / mb;
    for (int k = 0; k < m; ++k) {
      double mix = 0.0;
      if (k / mb == bj) {
        const double* v = sm + m + m * m + ((bj * mb + (j - bj * mb)) * mb + (k - bj * mb)) * 3;
        mix = ((0.0 + v[0]) + v[1]) + v[2];
      }
      dimp[j * m + k] = vol * mix + vol * sm[m + j * m + k];
    }
  }
  double nres[kMaxAll], jac[kMaxAll * kMaxAll], dv[kMaxAll];
  for (int j = 0; j < m; ++j) {
    const double sr = c.dens[j / mb] - 1.0;
    double mq = 0.0, mn = 0.0;
    for (int k = 0; k < m; ++k) {
      const double q_end = d->q_base[k] + coef * d->B.q[k];
      mq = mq + g->mass[j * m + k] * q_end;
      mn = mn + d->mass0[j * m + k] * d->q[k];
    }
    const double res = sr * (mq - mn) / c.dt + (d->q_half[j] + imp[j]) / c.dt - (c.force[j] + d->ctl[j]);
    nres[j] = -res;
    for (int k = 0; k < m; ++k) jac[j * m + k] = coef * sr * g->mass[j * m + k] / c.dt + dimp[j * m + k] / c.dt;
  }
  solve_small(m, jac, nres, dv);
  for (int j = 0; j < m; ++j) {
    d->dv.v[j] = dv[j];
    d->s[stage].v[j] = d->B.q[j] + dv[j];
    double acc = 0.0;
    for (int k = 0; k < m; ++k) acc = acc + dimp[j * m + k] * dv[k];
    d->s[stage].imp[j] = imp[j] + acc;
  }
  if (c.power) {
    // the work of each body in the stage: rigid part v_end . Q_end, deformation part at the stage's end
    const int nbd = c.nb;
    const int base = m + m * m + 3 * nbd * mb * mb;
    for (int b = 0; b < nbd; ++b) {
      double w = d->mixu[b] + vol * sm[base + b];
      for (int k = 0; k < m; ++k) w = w + dv[k] * (vol * sm[base + nbd + b * m + k]);
      for (int k = 0; k < mb; ++k) {
        const double* v = sm + base + nbd + nbd * m + (b * mb + k) * 3;
        w = w + dv[b * mb + k] * (vol * (((0.0 + v[0]) + v[1]) + v[2]));
      }
      double r = 0.0;
      for (int k = b * mb; k < (b + 1) * mb; ++k) r = r + d->s[stage].v[k] * d->s[stage].imp[k];
      d->s[stage].work[b] = r + w;
    }
  }
}

// After stage 1: frame0, the pose of stage 2, t1, stage 2's v*, q_base, q_half (core.cuh stage1_end; a prescribed
// motion keeps the pose).
__global__ void stage1_end(StepDyn* d, GeomDyn* g, const StepConst c) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const int m = c.m, mb = c.mb;
  for (int k = 0; k < kMaxAll; ++k) d->frame0[k] = 0.0;
  for (int k = 0; k < m; ++k) d->frame0[k] = d->q[k] - d->c0[k];
  for (int b = 0; b < c.nb; ++b) {
    const int o = b * mb;
    for (int e = 0; e < 3; ++e) g->pose[b][e] = m > 0 ? d->xc[b][e] + c.dt * d->frame0[o + e] : d->xc[b][e];
    g->pose[b][3] = m > 0 ? d->yaw[b] + c.dt * d->frame0[o + mb - 1] : d->yaw[b];
  }
  d->t1 = d->t + c.dt;
  g->row = d->step + 1;
  const StageRec& s1 = d->s[0];
  for (int k = 0; k < kMaxAll; ++k) {
    d->B.q[k] = 0.0;
    d->q_base[k] = 0.0;
    d->q_half[k] = 0.0;
  }
  for (int k = 0; k < m; ++k) {
    d->B.q[k] = 2.0 * s1.v[k] - d->q[k];
    d->q_base[k] = 0.5 * s1.v[k];
    d->q_half[k] = 0.5 * s1.imp[k];
  }
}

// The end of the step (core.cuh step_end): the bodies' update, the record. Row: t; per body x, y, z, yaw; q, frame,
// c0 (m each); the iterations of the two stages' solves (1 + m each), their residuals; the two imbalances; the
// extent; the fluid sum; contact points; escape.
__global__ void step_end(StepDyn* d, const GeomDyn* g, const StepConst c, double* hist, const double* res) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const int m = c.m, mb = c.mb;
  double q2[kMaxAll] = {}, frame[kMaxAll] = {};
  for (int k = 0; k < m; ++k) {
    q2[k] = d->q_base[k] + 0.5 * d->s[1].v[k];
    frame[k] = 0.5 * (d->frame0[k] + q2[k] - g->corr[k]);
  }
  if (m > 0) {
    for (int b = 0; b < c.nb; ++b) {
      const int o = b * mb;
      for (int e = 0; e < 3; ++e) d->xc[b][e] = d->xc[b][e] + c.dt * frame[o + e];
      d->yaw[b] = d->yaw[b] + c.dt * frame[o + mb - 1];
    }
  }
  for (int k = 0; k < m; ++k) {
    d->q_prev[k] = d->q[k];
    d->q[k] = q2[k];
  }
  d->t = d->t1;
  d->step += 1;
  // the pressure solves' records are the flow's (res: iterations, r.r, b.b per stage)
  for (int k = 0; k < 2; ++k) {
    d->s[k].iters[0] = res[3 * k];
    d->s[k].res[0] = relres_d(res + 3 * k);
  }
  const int slot = d->hn < c.hcap ? d->hn : c.hcap - 1;
  double* row = hist + static_cast<int64_t>(slot) * c.hw;
  for (int i = 0; i < c.hw; ++i) row[i] = 0.0;
  int o = 0;
  row[o++] = d->t;
  for (int b = 0; b < c.nb; ++b) {
    for (int e = 0; e < 3; ++e) row[o++] = d->xc[b][e];
    row[o++] = d->yaw[b];
  }
  for (int k = 0; k < m; ++k) row[o++] = d->q[k];
  for (int k = 0; k < m; ++k) row[o++] = frame[k];
  for (int k = 0; k < m; ++k) row[o++] = d->c0[k];
  for (int s = 0; s < 2; ++s)
    for (int k = 0; k < 1 + m; ++k) row[o++] = d->s[s].iters[k];
  for (int s = 0; s < 2; ++s)
    for (int k = 0; k < 1 + m; ++k) row[o++] = d->s[s].res[k];
  row[o++] = d->s[0].imbalance;
  row[o++] = d->s[1].imbalance;
  row[o++] = d->ext0 < g->extent ? g->extent : d->ext0;
  row[o++] = d->fluid_total;
  row[o++] = d->contact_now;
  row[o++] = static_cast<double>(d->escape_now);
  if (c.power)
    for (int b = 0; b < c.nb; ++b) row[o++] = 0.5 * d->s[0].work[b] + d->s[1].work[b];
  if (d->contact_now > 0.0 && d->first_contact == 0) d->first_contact = d->step;
  if (d->escape_now != 0 && d->first_escape == 0) {
    d->first_escape = d->step;
    d->escape_body = d->escape_now - 1;
  }
  for (int e = 0; e < 3; ++e) {
    double lo = d->xc[0][e], hi = d->xc[0][e];
    for (int b = 1; b < c.nb; ++b) {
      lo = fmin(lo, d->xc[b][e]);
      hi = fmax(hi, d->xc[b][e]);
    }
    d->gcen[e] = c.nb == 1 ? d->xc[0][e] : c.fringe_body >= 0 ? d->xc[c.fringe_body][e] : 0.5 * (lo + hi);
  }
  d->hn += 1;
}

}  // namespace

struct Swim::Impl {
  FlowConfig fc;
  SwimConfig sc;
  SwimRun run;
  std::unique_ptr<Flow> flow;
  poisson3d::Solver* ps = nullptr;
  cudaStream_t s = nullptr;
  std::unique_ptr<GeomCore> geo;
  Geo G{};
  dim3 grid3, block3;
  int nparts = 0;
  int64_t cells = 0;
  StepDyn* dyn = nullptr;
  StepConst kc{};
  int m = 0, hw = 0;
  double* pk[kMaxAll] = {};
  double* spart = nullptr;  // the Schur sums' partials
  double* hist = nullptr;
  double* rhs0 = nullptr;
  double* part = nullptr;  // div_rhs and fluid_sum partials
  double* sums = nullptr;
  int pending = 0;
  std::vector<double> host_hist;
  // rigid.cuh's hierarchy (as Deform)
  rbs::G rg{};
  int L = 0;
  double* gk[poisson3d::kMaxLevels] = {};
  double *ga = nullptr, *gb = nullptr, *dn = nullptr;
  std::vector<rbs::Pass> passes[poisson3d::kMaxLevels];
  int last_off[poisson3d::kMaxLevels][3] = {};
  // S4b: the coarse levels on the body window (swim_hierarchy.cuh; poisson3d Config::wdev)
  bool cwin = false;
  CoarseConst cc{};
  CoarseDyn* cdyn = nullptr;
  int* wstart_dev = nullptr;
  std::vector<WPass> wpasses[poisson3d::kMaxLevels];
  std::map<std::string, std::vector<double>> host_uni;
  std::vector<void*> owned;

  double* alloc(size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(n, 2) * sizeof(double)));
    CK(cudaMemset(p, 0, std::max<size_t>(n, 2) * sizeof(double)));
    owned.push_back(p);
    return static_cast<double*>(p);
  }

  Impl(const FlowConfig& f, const SwimConfig& c, const SwimRun& rn) : fc(f), sc(c), run(rn) {
    if (sc.dofs == 0 && sc.bodies != 1) throw std::invalid_argument("Swim: several bodies need free modes");
    for (int d = 0; d < 3; ++d) {
      if (!fc.periodic[d]) throw std::invalid_argument("Swim: an all-periodic grid");
      if (fc.n[d] != sc.n[d]) throw std::invalid_argument("Swim: the swimmers' grid is the flow's");
    }
    if (fc.policy != 0 || fc.warm != 0 || fc.force != 0 || fc.fuse != 0 || fc.buffers != 0)
      throw std::invalid_argument("Swim: a fixed step, the reference's warm start, no force, unfused, production buffers");
    fc.moving = 1;
    fc.module_start = 1;
    flow = std::make_unique<Flow>(fc);
    ps = flow->poisson();
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    geo = std::make_unique<GeomCore>(sc, s);
    cells = static_cast<int64_t>(fc.n[0]) * fc.n[1] * fc.n[2];
    // the field kernels' geometry (flow.cu's Geo for this configuration)
    int lz = fc.lz;
    const int64_t tiles = static_cast<int64_t>(fc.n[2] / kern3::BX) * (fc.n[1] / kern3::BY);
    if (lz <= 0) {
      lz = 1;
      for (int cand : {32, 16, 8, 4, 2, 1})
        if (fc.n[0] % cand == 0 && tiles * (fc.n[0] / cand) >= 2048) {
          lz = cand;
          break;
        }
    }
    G.n0 = fc.n[0];
    G.n1 = fc.n[1];
    G.n2 = fc.n[2];
    G.lz = lz;
    G.ntx = fc.n[2] / 32;
    G.ntiles = G.ntx * (fc.n[1] / 32);
    G.h = fc.h;
    G.nu = fc.nu;
    G.two_h = 2.0 * fc.h;
    G.quarter_inv_h = 1.0 / (4.0 * fc.h);
    G.inv_hh = 1.0 / (fc.h * fc.h);
    G.ih2 = 1.0 / (fc.h * fc.h);
    G.diagu = 6.0 / (fc.h * fc.h);
    G.scheme = fc.scheme;
    grid3 = dim3(fc.n[2] / kern3::BX, fc.n[1] / kern3::BY, fc.n[0] / lz);
    block3 = dim3(kern3::BX, kern3::BY, 1);
    nparts = static_cast<int>(grid3.x * grid3.y * grid3.z);
    void* p = nullptr;
    CK(cudaMalloc(&p, sizeof(StepDyn)));
    CK(cudaMemset(p, 0, sizeof(StepDyn)));
    owned.push_back(p);
    dyn = static_cast<StepDyn*>(p);
    m = geo->m;
    const int nbd = geo->nb, mb = geo->mb;
    if (run.power && m == 0) throw std::invalid_argument("Swim: power needs free bodies");
    if (run.fringe_body < -1 || run.fringe_body >= nbd)
      throw std::invalid_argument("Swim: fringe_body must be -1 (the group's centre) or a body index");
    hw = 1 + 4 * nbd + 3 * m + 4 * (1 + m) + 6 + (run.power ? nbd : 0);
    kc.nb = nbd;
    kc.mb = mb > 0 ? mb : 1;
    kc.m = m;
    kc.dt = fc.dt;
    kc.vol = fc.h * fc.h * fc.h;
    for (int b = 0; b < kMaxBodies; ++b) kc.dens[b] = run.dens[b];
    for (int j = 0; j < kMaxAll; ++j) kc.force[j] = run.force[j];
    kc.predict = run.predict;
    kc.hw = hw;
    kc.power = run.power;
    kc.fringe_body = run.fringe_body;
    kc.hcap = std::max(run.hist_cap, 1);
    for (int k = 0; k < m; ++k) pk[k] = alloc(static_cast<size_t>(cells));
    const int pw = run.power ? nbd + nbd * m + 3 * nbd * mb : 0;  // schur_sums' power rows
    spart = alloc(static_cast<size_t>(std::max(m + m * m + 3 * nbd * mb * mb + pw, 1)) * geo->nbw);
    hist = alloc(static_cast<size_t>(kc.hcap) * hw);
    rhs0 = alloc(static_cast<size_t>(cells));
    part = alloc(static_cast<size_t>(std::max<int64_t>(nparts, geo->nbw)));
    sums = alloc(8);
    for (int e = 0; e < 3; ++e) {
      rg.n[e] = fc.n[e];
      rg.b[e] = 0;
      rg.g[e] = 0;
      rg.m[e] = fc.n[e];
    }
    rg.cells = cells;
    rg.h = fc.h;
    plan();
    flow->add(std::make_shared<Mod>(this));
  }

  ~Impl() {
    flow.reset();
    geo.reset();
    for (void* p : owned) cudaFree(p);
    if (s) cudaStreamDestroy(s);
  }

  size_t lev_cells(int k) const {
    const int* sh = fc.poisson.lshape[k];
    return static_cast<size_t>(sh[0]) * sh[1] * sh[2];
  }

  size_t lev_wcells(int k) const {
    const int* w = fc.poisson.wwidth[k];
    return static_cast<size_t>(w[0]) * w[1] * w[2];
  }

  // The coarse levels on the body window (the passes over the core's axes 0, 1, 2).
  void plan_window() {
    const poisson3d::Config& pc = fc.poisson;
    if (!pc.wdev) throw std::invalid_argument("Swim: window coarse levels need the device window starts (wdev = 1)");
    for (int d = 0; d < 3; ++d)
      if (!pc.coarsen[0][d]) throw std::invalid_argument("Swim: the fine level must halve every direction");
    for (int d = 0; d < 3; ++d)
      if (pc.wwidth[L - 1][d] != pc.lshape[L - 1][d])
        throw std::invalid_argument("Swim: the body window must cover the coarsest level");
    cc.levels = L;
    for (int k = 0; k < L; ++k)
      for (int d = 0; d < 3; ++d) {
        cc.lshape[k][d] = pc.lshape[k][d];
        cc.coarsen[k][d] = pc.coarsen[k][d];
        cc.wwidth[k][d] = pc.wwidth[k][d];
      }
    size_t need = 1;
    for (int k = 1; k < L; ++k) {
      int dims[3], offs[3], halved = 0;
      for (int d = 0; d < 3; ++d) {
        const bool f = pc.coarsen[k - 1][d] != 0;
        const bool whole = pc.wwidth[k][d] == pc.lshape[k][d];
        halved += f ? 1 : 0;
        dims[d] = f ? (whole ? pc.lshape[k - 1][d] : 2 * pc.wwidth[k][d] + 8) : pc.wwidth[k][d];
        offs[d] = k == 1 ? 3 : 5;
      }
      if (!halved) throw std::invalid_argument("Swim: a coarse level without a halved direction");
      wpasses[k].clear();
      int done = 0;
      for (int ax = 0; ax < 3; ++ax) {
        if (!pc.coarsen[k - 1][ax]) continue;
        WPass p{};
        p.axis = ax;
        for (int d = 0; d < 3; ++d) {
          p.ni[d] = offs[d];
          p.gi[d] = dims[d];
        }
        offs[ax] = 5;
        dims[ax] = pc.wwidth[k][ax];
        for (int d = 0; d < 3; ++d) {
          p.no[d] = offs[d];
          p.go[d] = dims[d];
        }
        p.whole = pc.wwidth[k][ax] == pc.lshape[k][ax] ? 1 : 0;
        ++done;
        p.scale = done == halved ? 1.0 / static_cast<double>(1 << halved) : 1.0;
        if (wpasses[k].empty()) {
          cc.first_axis[k] = ax;
          cc.first_whole[k] = p.whole;
        }
        wpasses[k].push_back(p);
        need = std::max(need, static_cast<size_t>(p.no[0]) * p.no[1] * p.no[2] * p.go[0] * p.go[1] * p.go[2]);
      }
      for (int d = 0; d < 3; ++d)
        if (offs[d] != 5) throw std::invalid_argument("Swim: a window level's stencil must be radius 2");
      gk[k] = alloc(static_cast<size_t>(rbs::kSt) * lev_wcells(k));
    }
    ga = alloc(need);
    gb = alloc(need);
    void* p = nullptr;
    CK(cudaMalloc(&p, sizeof(CoarseDyn)));
    CK(cudaMemset(p, 0, sizeof(CoarseDyn)));
    owned.push_back(p);
    cdyn = static_cast<CoarseDyn*>(p);
    wstart_dev = static_cast<int*>(ps->device("wstart"));
    const size_t nc = lev_cells(L - 1);
    if (nc > 4096) throw std::invalid_argument("Swim: the coarsest level is too large for the dense inverse");
    dn = alloc(3 * nc * nc + 4 * nc);
  }

  // Deform::Impl::plan: the Galerkin passes of every coarse level (coarse levels stored whole); a level stored on a
  // window: plan_window.
  void plan() {
    const poisson3d::Config& pc = fc.poisson;
    L = pc.levels;
    for (int k = 1; k < L; ++k)
      for (int d = 0; d < 3; ++d)
        if (pc.wwidth[k][d] != pc.lshape[k][d]) cwin = true;
    if (cwin) {
      plan_window();
      return;
    }
    size_t need = 1;
    for (int k = 1; k < L; ++k) {
      int offs[3], dims[3], halved = 0;
      for (int d = 0; d < 3; ++d) {
        offs[d] = k == 1 ? 3 : 5;
        dims[d] = pc.lshape[k - 1][d];
        halved += pc.coarsen[k - 1][d] ? 1 : 0;
        if (pc.wwidth[k][d] != pc.lshape[k][d] || pc.wstart[k][d] != 0)
          throw std::invalid_argument("Swim: the coarse levels must be stored whole");
      }
      if (!halved) throw std::invalid_argument("Swim: a coarse level without a halved direction");
      int done = 0;
      passes[k].clear();
      for (int ax = 0; ax < 3; ++ax) {
        if (!pc.coarsen[k - 1][ax]) continue;
        rbs::Pass p{};
        p.axis = ax;
        for (int d = 0; d < 3; ++d) {
          p.ni[d] = offs[d];
          p.gi[d] = dims[d];
        }
        offs[ax] = 5;
        dims[ax] = pc.lshape[k][ax];
        for (int d = 0; d < 3; ++d) {
          p.no[d] = offs[d];
          p.go[d] = dims[d];
        }
        p.periodic = 1;
        p.faces = (k == 1 && done == 0) ? 1 : 0;
        ++done;
        p.scale = done == halved ? 1.0 / static_cast<double>(1 << halved) : 1.0;
        p.hh = fc.h * fc.h;
        passes[k].push_back(p);
        need = std::max(need, static_cast<size_t>(p.no[0]) * p.no[1] * p.no[2] * p.go[0] * p.go[1] * p.go[2]);
      }
      for (int d = 0; d < 3; ++d) last_off[k][d] = offs[d];
      gk[k] = alloc(static_cast<size_t>(rbs::kSt) * lev_cells(k));
    }
    ga = alloc(need);
    gb = alloc(need);
    const size_t nc = lev_cells(L - 1);
    if (nc > 4096) throw std::invalid_argument("Swim: the coarsest level is too large for the dense inverse");
    dn = alloc(3 * nc * nc + 4 * nc);
  }

  In3 in3(const std::string& p) const {
    return In3{static_cast<const double*>(flow->device(p + "0")), static_cast<const double*>(flow->device(p + "1")),
               static_cast<const double*>(flow->device(p + "2"))};
  }
  Out3 out3(const std::string& p) const {
    return Out3{static_cast<double*>(flow->device(p + "0")), static_cast<double*>(flow->device(p + "1")),
                static_cast<double*>(flow->device(p + "2"))};
  }
  Weights wts() const {
    Weights w;
    w.w0 = static_cast<const double*>(ps->device("w0"));
    w.w1 = static_cast<const double*>(ps->device("w1"));
    w.w2 = static_cast<const double*>(ps->device("w2"));
    w.dead = static_cast<const unsigned char*>(ps->device("dead"));
    w.uflag = static_cast<const unsigned char*>(ps->device("uflag"));
    return w;
  }

  struct Mod final : Module {
    Impl* im;
    explicit Mod(Impl* i) : im(i) {}
    const char* name() const override { return "swim"; }
    void record(const Point& p, Recorder& r) override { im->record(p, r); }
  };

  // The stage's geometry, the Poisson weights of the window (the previous window cleared first: the geometry kernels
  // write the new window into dyn, so the old one is cleared before geom_begin), the hierarchy, the fluid sum.
  void record_stage_geometry(Recorder& r) {
    GeomDyn* gd = geo->dyn;
    double* w0 = static_cast<double*>(ps->device("w0"));
    double* w1 = static_cast<double*>(ps->device("w1"));
    double* w2 = static_cast<double*>(ps->device("w2"));
    const unsigned gw = static_cast<unsigned>(geo->nbw);
    const Win* W = &gd->win;
    r.launch("weights_clear", 0.0,
             [=](cudaStream_t st) { weights_window<<<gw, 256, 0, st>>>(W, nullptr, w0, w1, w2); });
    geo->record_geometry(r);
    const double* mu0 = geo->ptr("mu0");
    r.launch("weights_window", 0.0, [=](cudaStream_t st) { weights_window<<<gw, 256, 0, st>>>(W, mu0, w0, w1, w2); });
    poisson3d::Solver* pss = ps;
    r.launch("refresh_weights", 0.0, [=](cudaStream_t st) { pss->refresh_weights(st); });
    record_hierarchy(r, w0, w1, w2);
    const double* fl = geo->ptr("fluidc");
    const unsigned char* dead = static_cast<const unsigned char*>(ps->device("dead"));
    double* pt = part;
    double* sm = sums;
    const int nb = geo->nbw;
    StepDyn* sd = dyn;
    const int64_t nc = cells;
    const int wc = geo->wcells;
    r.launch("fluid_sum", 0.0, [=](cudaStream_t st) {
      fluid_sum<<<gw, 256, 0, st>>>(W, fl, dead, pt);
      fold_rows<<<1, 256, 0, st>>>(pt, nb, 1, sm);
      stage_fluid<<<1, 1, 0, st>>>(sd, gd, sm, nc, wc);
    });
    geo->record_finish(r);
  }

  // The coarse levels on the body window: the windows' starts from the body window,
  // the passes, the levels in the V-cycle's precision.
  void record_hierarchy_window(Recorder& r, double* w0, double* w1, double* w2) {
    const bool f32 = ps->cycle_f32() != 0;
    const Win* W = &geo->dyn->win;
    const CoarseConst c = cc;
    CoarseDyn* cd = cdyn;
    int* ws = wstart_dev;
    r.launch("coarse_windows", 0.0, [=](cudaStream_t st) { coarse_windows<<<1, 1, 0, st>>>(W, c, cd, ws); });
    FaceSrc F{};
    for (int d = 0; d < 3; ++d) F.n[d] = fc.n[d];
    F.hh = fc.h * fc.h;
    F.w[0] = w0;
    F.w[1] = w1;
    F.w[2] = w2;
    LevWin prev{};
    for (int k = 1; k < L; ++k) {
      const std::vector<WPass>& pp = wpasses[k];
      const Region* Rd = &cd->rg[k];
      const int* ls = cd->lstart[k - 1];
      const double* src = nullptr;
      for (size_t q = 0; q < pp.size(); ++q) {
        const WPass P = pp[q];
        double* dst = q + 1 == pp.size() ? gk[k] : (q % 2 == 0 ? ga : gb);
        const int64_t total = static_cast<int64_t>(P.no[0]) * P.no[1] * P.no[2] * P.go[0] * P.go[1] * P.go[2];
        const unsigned gp = static_cast<unsigned>((total + 255) / 256);
        if (q == 0) {
          const LevWin pv = prev;
          if (k == 1)
            r.launch("wgal_first", 0.0, [=](cudaStream_t st) { wgal_first<true><<<gp, 256, 0, st>>>(P, Rd, F, pv, ls, dst); });
          else
            r.launch("wgal_first", 0.0, [=](cudaStream_t st) { wgal_first<false><<<gp, 256, 0, st>>>(P, Rd, F, pv, ls, dst); });
        } else {
          const double* in = src;
          r.launch("wgal_pass", 0.0, [=](cudaStream_t st) { wgal_pass<<<gp, 256, 0, st>>>(P, in, dst); });
        }
        src = dst;
      }
      const int64_t wc = static_cast<int64_t>(lev_wcells(k));
      if (k < L - 1) {
        const std::string K = std::to_string(k);
        const unsigned gf = static_cast<unsigned>((wc + 255) / 256);
        double* out = gk[k];
        if (f32) {
          float *o = static_cast<float*>(ps->device("coef" + K)), *dg = static_cast<float*>(ps->device("diag" + K)),
                *lv = static_cast<float*>(ps->device("live" + K));
          r.launch("level_finish", 0.0,
                   [=](cudaStream_t st) { rbs::level_finish<float><<<gf, 256, 0, st>>>(wc, out, o, dg, lv); });
        } else {
          double *o = static_cast<double*>(ps->device("coef" + K)), *dg = static_cast<double*>(ps->device("diag" + K)),
                 *lv = static_cast<double*>(ps->device("live" + K));
          r.launch("level_finish", 0.0,
                   [=](cudaStream_t st) { rbs::level_finish<double><<<gf, 256, 0, st>>>(wc, out, o, dg, lv); });
        }
        // the level as the next one reads it (its start from cdyn->lstart[k])
        for (int d = 0; d < 3; ++d) {
          prev.n[d] = fc.poisson.lshape[k][d];
          prev.s[d] = 0;
          prev.w[d] = fc.poisson.wwidth[k][d];
        }
        prev.cells = static_cast<int>(wc);
        prev.coef = gk[k];
        auto it = host_uni.find("uni" + K);
        if (it == host_uni.end() || it->second.size() != static_cast<size_t>(kWSt))
          throw std::logic_error("Swim: uni" + K + " (125 float64) was not set");
        for (int o = 0; o < kWSt; ++o) prev.uni[o] = it->second[o];
      }
    }
    record_coarsest(r, f32);
  }

  // Deform::Impl::record_geometry's hierarchy: Galerkin passes over the whole grid, the coarsest dense inverse.
  void record_hierarchy(Recorder& r, double* w0, double* w1, double* w2) {
    if (cwin) {
      record_hierarchy_window(r, w0, w1, w2);
      return;
    }
    const rbs::F3 WF{w0, w1, w2};
    const bool f32 = ps->cycle_f32() != 0;
    for (int k = 1; k < L; ++k) {
      const double* src = k == 1 ? nullptr : gk[k - 1];
      for (size_t q = 0; q < passes[k].size(); ++q) {
        const rbs::Pass P = passes[k][q];
        double* dst = q % 2 == 0 ? ga : gb;
        const int64_t total = static_cast<int64_t>(P.no[0]) * P.no[1] * P.no[2] * P.go[0] * P.go[1] * P.go[2];
        const unsigned gp = static_cast<unsigned>((total + 255) / 256);
        const double* in = src;
        r.launch("gal_pass", 0.0, [=](cudaStream_t st) { rbs::gal_pass<<<gp, 256, 0, st>>>(P, WF, in, dst); });
        src = dst;
      }
      const int64_t lc = static_cast<int64_t>(lev_cells(k));
      const int n0 = last_off[k][0], n1 = last_off[k][1], n2 = last_off[k][2];
      double* out = gk[k];
      const double* in = src;
      const unsigned gpad = static_cast<unsigned>((lc * rbs::kSt + 255) / 256);
      r.launch("pad", 0.0, [=](cudaStream_t st) { rbs::pad<<<gpad, 256, 0, st>>>(lc, n0, n1, n2, in, out); });
      if (k < L - 1) {
        const std::string K = std::to_string(k);
        const unsigned gf = static_cast<unsigned>((lc + 255) / 256);
        if (f32) {
          float *o = static_cast<float*>(ps->device("coef" + K)), *dg = static_cast<float*>(ps->device("diag" + K)),
                *lv = static_cast<float*>(ps->device("live" + K));
          r.launch("level_finish", 0.0,
                   [=](cudaStream_t st) { rbs::level_finish<float><<<gf, 256, 0, st>>>(lc, out, o, dg, lv); });
        } else {
          double *o = static_cast<double*>(ps->device("coef" + K)), *dg = static_cast<double*>(ps->device("diag" + K)),
                 *lv = static_cast<double*>(ps->device("live" + K));
          r.launch("level_finish", 0.0,
                   [=](cudaStream_t st) { rbs::level_finish<double><<<gf, 256, 0, st>>>(lc, out, o, dg, lv); });
        }
      }
    }
    record_coarsest(r, f32);
  }

  // The coarsest level's dense deflated inverse (the level is stored whole in both layouts).
  void record_coarsest(Recorder& r, bool f32) {
    const int* sh = fc.poisson.lshape[L - 1];
    const int s0 = sh[0], s1 = sh[1], s2 = sh[2];
    const int64_t N = static_cast<int64_t>(lev_cells(L - 1));
    const double* coef = gk[L - 1];
    double* a = dn;
    double* gg = a + N * N;
    double* mm = gg + N * N;
    double* nr = mm + N * N;
    double* d0 = nr + N;
    double* l = d0 + N;
    double* mk = l + N;
    if (f32) {
      float* inv = static_cast<float*>(ps->device("inv"));
      float* nul = static_cast<float*>(ps->device("null"));
      r.launch("coarsest_dense", 0.0, [=](cudaStream_t st) {
        rbs::coarsest_dense<float><<<1, 1024, 0, st>>>(s0, s1, s2, coef, a, gg, mm, nr, d0, l, mk, inv, nul);
      });
    } else {
      double* inv = static_cast<double*>(ps->device("inv"));
      double* nul = static_cast<double*>(ps->device("null"));
      r.launch("coarsest_dense", 0.0, [=](cudaStream_t st) {
        rbs::coarsest_dense<double><<<1, 1024, 0, st>>>(s0, s1, s2, coef, a, gg, mm, nr, d0, l, mk, inv, nul);
      });
    }
  }

  // The influence functions' buffers and the stage's potential as the Schur kernels read them.
  Phis phis(double* xd) const {
    Phis P{};
    P.x = xd;
    for (int j = 0; j < m; ++j) P.p[j] = pk[j];
    return P;
  }

  void record(const Point& p, Recorder& r) {
    const Geo g = G;
    const dim3 gr = grid3, bl = block3;
    StepDyn* sd = dyn;
    GeomDyn* gd = geo->dyn;
    const StepConst kk = kc;
    const int nbod = sc.bodies;
    if (p.slot == Slot::PreStep) {
      if (run.fringe_on[0] || run.fringe_on[1] || run.fringe_on[2]) {
        FringeDev F;
        for (int e = 0; e < 3; ++e) {
          F.on[e] = run.fringe_on[e];
          F.xs[e] = run.fringe_ahead[e];
          F.half[e] = run.fringe_half[e];
          F.per[e] = fc.n[e] * fc.h;
        }
        F.rate = run.fringe_rate;
        F.reset = run.fringe_reset;
        const Out3 u = out3(flow->field("u"));
        const double* xcd = nbod == 1 ? &sd->xc[0][0] : sd->gcen;
        r.launch("fringe", 0.0, [=](cudaStream_t st) { fringe_kernel<<<gr, bl, 0, st>>>(g, F, u, xcd); });
      }
      r.launch("step_begin", 0.0, [=](cudaStream_t st) { step_begin<<<1, 1, 0, st>>>(sd, gd, nbod); });
      return;
    }
    if (p.slot == Slot::PostStep) {
      const double* res = static_cast<const double*>(flow->device("res"));
      double* hs = hist;
      r.launch("step_end", 0.0, [=](cudaStream_t st) { step_end<<<1, 1, 0, st>>>(sd, gd, kk, hs, res); });
      return;
    }
    if (p.slot != Slot::Flow) return;
    const int k = p.stage;
    const double coef = k == 0 ? 1.0 : 0.5;
    const Imm I = geo->imm();
    const Win* W = &gd->win;
    const Modes* Md = &gd->M;
    const unsigned gw = static_cast<unsigned>(geo->nbw);
    double* xd = static_cast<double*>(flow->device(flow->field(k ? "phi2" : "phi1")));
    switch (p.sub) {
      case Sub::PreStage: {
        record_stage_geometry(r);
        r.launch("stage_begin", 0.0, [=](cudaStream_t st) { stage_begin<<<1, 1, 0, st>>>(sd, gd, kk, k); });
        break;
      }
      case Sub::Immerse: {
        const In3 F = in3(flow->field(k ? "cand2" : "cand1")), U = in3(flow->field("u")), V = in3(flow->field("u1"));
        const Out3 Fo = out3(flow->field(k ? "cand2" : "cand1"));
        double* mw = geo->ptr("mw");
        double* pt = geo->part;
        const int nb = geo->nbw;
        const double dt = fc.dt;
        const BodyVel* Bd = &sd->B;
        const int pwr = run.power;
        if (k == 0)
          r.launch("mix_window", 0.0, [=](cudaStream_t st) {
            mix_window<1><<<gw, 256, 0, st>>>(g, W, I, Md, Bd, F, V, U, dt, mw, pt, nb, pwr);
          });
        else
          r.launch("mix_window", 0.0, [=](cudaStream_t st) {
            mix_window<2><<<gw, 256, 0, st>>>(g, W, I, Md, Bd, F, V, U, dt, mw, pt, nb, pwr);
          });
        r.launch("copy_window", 0.0, [=](cudaStream_t st) { copy_window<<<gw, 256, 0, st>>>(W, mw, Fo); });
        if (m > 0) {
          double* sm = geo->sums;
          const int cnt = 3 * m + (run.power ? 3 * geo->nb : 0);
          r.launch("stage_mix", 0.0, [=](cudaStream_t st) {
            fold_rows<<<1, 256, 0, st>>>(pt, nb, cnt, sm);
            stage_mix<<<1, 1, 0, st>>>(sd, kk, sm);
          });
        }
        break;
      }
      case Sub::Compat: {
        const In3 F = in3(flow->field(k ? "mixed2" : "mixed1"));
        const double* sig = I.sigma;
        const unsigned char* dead = static_cast<const unsigned char*>(ps->device("dead"));
        double* rh = rhs0;
        double* pt = part;
        double* sm = sums;
        const int np = nparts;
        const double vol = fc.h * fc.h * fc.h;
        r.launch("div_rhs", 0.0, [=](cudaStream_t st) {
          div_rhs<<<gr, bl, 0, st>>>(g, W, F, sig, dead, rh, pt);
          fold_rows<<<1, 256, 0, st>>>(pt, np, 1, sm);
          stage_spread<<<1, 1, 0, st>>>(sd, sm, k, vol);
        });
        break;
      }
      case Sub::EllipticStart: {
        const double* xs = static_cast<const double*>(flow->device(k ? flow->field("phi1") : flow->field("phi2")));
        const double scale = k == 0 ? 2.0 : 0.5;
        double* rr = static_cast<double*>(ps->device("r"));
        double* pbb = static_cast<double*>(flow->device("part_bb"));
        double* prr = static_cast<double*>(flow->device("part_rr"));
        const Weights w = wts();
        const double* rh = rhs0;
        const double* fl = I.fluidc;
        const double* sp = &sd->spread;
        r.launch("cg_init_m", 0.0, [=](cudaStream_t st) {
          cg_init_m<<<gr, bl, 0, st>>>(g, W, rh, sp, fl, xs, scale, xd, rr, w, pbb, prr);
        });
        break;
      }
      case Sub::EllipticSolve: {  // after the flow's pressure solve: the influence functions
        if (m == 0) break;
        const bool reuse = k == 1 && run.influence == 1;
        double* rr = static_cast<double*>(ps->device("r"));
        double* pbb = static_cast<double*>(flow->device("part_bb"));
        double* prr = static_cast<double*>(flow->device("part_rr"));
        const Weights w = wts();
        const int np = nparts;
        for (int j = 0; j < m; ++j) {
          double* p_j = pk[j];
          if (!reuse) {
            r.launch("inf_init", 0.0, [=](cudaStream_t st) {
              inf_init<<<gr, bl, 0, st>>>(g, W, I, Md, j, coef, 0.0, p_j, rr, w, pbb, prr);
            });
            r.solve(Solve{ps, pbb, prr, np, fc.tol, p_j, sd->res3[1 + j]});
            double* r3 = sd->res3[1 + j];
            r.launch("solved", 0.0, [=](cudaStream_t st) { stage_solved<<<1, 1, 0, st>>>(sd, r3, k, 1 + j); });
          } else {
            r.launch("inf_init", 0.0, [=](cudaStream_t st) {
              inf_init<<<gr, bl, 0, st>>>(g, W, I, Md, j, coef, coef, p_j, rr, w, pbb, prr);
            });
            poisson3d::Solver* pss = ps;
            r.launch("vcycle", 0.0, [=](cudaStream_t st) { pss->host_vcycle(st); });
            const int64_t n = cells;
            if (ps->cycle_f32()) {
              const float* z = static_cast<const float*>(ps->device("z"));
              r.launch("add_cycle", 0.0, [=](cudaStream_t st) { add_cycle<float><<<1024, 256, 0, st>>>(n, coef, z, p_j); });
            } else {
              const double* z = static_cast<const double*>(ps->device("z"));
              r.launch("add_cycle", 0.0, [=](cudaStream_t st) { add_cycle<double><<<1024, 256, 0, st>>>(n, coef, z, p_j); });
            }
            if (run.report) {
              double* sm = sums;
              r.launch("inf_report", 0.0, [=](cudaStream_t st) {
                inf_init<<<gr, bl, 0, st>>>(g, W, I, Md, j, coef, 1.0, p_j, rr, w, pbb, prr);
                fold_rows<<<1, 256, 0, st>>>(pbb, np, 1, sm);
                fold_rows<<<1, 256, 0, st>>>(prr, np, 1, sm + 1);
                stage_reported<<<1, 1, 0, st>>>(sd, k, 1 + j, sm);
              });
            }
          }
        }
        break;
      }
      case Sub::Couple: {
        if (m == 0) break;
        const Phis P = phis(xd);
        double* sp = spart;
        double* sm = geo->sums;
        const int nb = geo->nbw;
        const int nbd = geo->nb, mbd = geo->mb;
        const int cnt = m + m * m + 3 * nbd * mbd * mbd + (run.power ? nbd + nbd * m + 3 * nbd * mbd : 0);
        const BodyVel* Bd = &sd->B;
        const int pwr = run.power;
        r.launch("schur_sums", 0.0, [=](cudaStream_t st) {
          schur_sums<<<gw, 256, 0, st>>>(g, W, I, Md, coef, P, sp, nb, Bd, pwr);
          fold_rows<<<1, 256, 0, st>>>(sp, nb, cnt, sm);
          stage_schur<<<1, 1, 0, st>>>(sd, gd, kk, sm, k, coef);
        });
        break;
      }
      case Sub::Project: {  // after the flow's projection: the Schur update of the field and of the potential
        if (m == 0) break;
        const Phis P = phis(xd);
        const Dv* dvd = &sd->dv;
        const Out3 uo = out3(flow->field(k ? "u" : "u1"));
        const Weights w = wts();
        const int64_t n = cells;
        r.launch("project_add", 0.0, [=](cudaStream_t st) {
          project_add<<<gr, bl, 0, st>>>(g, W, I, Md, coef, P, dvd, uo, w);
          axpy_modes<<<1024, 256, 0, st>>>(n, dvd, P, xd);
        });
        break;
      }
      case Sub::PostStage: {
        if (k == 0) r.launch("stage1_end", 0.0, [=](cudaStream_t st) { stage1_end<<<1, 1, 0, st>>>(sd, gd, kk); });
        break;
      }
      default:
        break;
    }
  }

  // The body velocity of a prescribed motion: m = 0 (u_def alone).
  void* bv = nullptr;
  const void* body_vel() {
    if (!bv) {
      BodyVel z{};
      z.m = 0;
      CK(cudaMalloc(&bv, sizeof(BodyVel)));
      CK(cudaMemcpy(bv, &z, sizeof(BodyVel), cudaMemcpyHostToDevice));
      owned.push_back(bv);
    }
    return bv;
  }

  void drain() {
    if (!pending) return;
    flow->synchronize();
    const int cap = std::max(run.hist_cap, 1);
    std::vector<double> rows(static_cast<size_t>(std::min(pending, cap)) * hw);
    CK(cudaMemcpy(rows.data(), hist, rows.size() * sizeof(double), cudaMemcpyDeviceToHost));
    host_hist.insert(host_hist.end(), rows.begin(), rows.end());
    CK(cudaMemset(&dyn->hn, 0, sizeof(int)));
    pending = 0;
  }

  // Several bodies: the first contact or window escape of the steps run so far, as an error.
  void check_faults() {
    if (sc.bodies == 1) return;
    flow->synchronize();
    StepDyn h;
    CK(cudaMemcpy(&h, dyn, sizeof(StepDyn), cudaMemcpyDeviceToHost));
    if (h.first_contact > 0) {
      std::ostringstream o;
      o << "bodies came into contact at step " << h.first_contact << " (points within eps + " << sc.contact_cells
        << " h of two bodies); the state after it is not valid";
      throw std::runtime_error(o.str());
    }
    if (h.first_escape > 0) {
      std::ostringstream o;
      o << "body " << h.escape_body << " left the shared window at step " << h.first_escape
        << "; the state after it is not valid (a wider window: win)";
      throw std::runtime_error(o.str());
    }
  }
};

Swim::Swim(const FlowConfig& fc, const SwimConfig& sc, const SwimRun& run) : im(std::make_unique<Impl>(fc, sc, run)) {}
Swim::~Swim() = default;

Flow& Swim::flow() { return *im->flow; }

void Swim::set(const std::string& name, const void* host, size_t bytes, int elem) {
  if (name.rfind("uni", 0) == 0) {  // the uniform stencils of the coarse levels (float64), read by the window passes
    if (elem != 8) throw std::invalid_argument("Swim: " + name + " in float64");
    const double* v = static_cast<const double*>(host);
    im->host_uni[name] = std::vector<double>(v, v + bytes / 8);
    return;
  }
  if (im->geo->has(name) || name == "frac") {
    im->geo->set(im->s, name, host, bytes, elem);
    return;
  }
  im->flow->set(name, host, bytes, elem);
}

void Swim::set_part(const std::string& name, size_t offset, const void* host, size_t bytes, int elem) {
  if (!im->geo->has(name)) throw std::invalid_argument("Swim::set_part: a geometry buffer (the table), not " + name);
  im->geo->set_part(im->s, name, offset, host, bytes, elem);
}

void Swim::get(const std::string& name, void* host, size_t bytes) const {
  im->flow->synchronize();
  if (name.rfind("hier_g", 0) == 0) {  // a coarse level's Galerkin coefficients ([125][stored cells], float64)
    const int k = std::stoi(name.substr(6));
    if (k < 1 || k >= im->L) throw std::out_of_range("Swim: no coarse level " + name);
    const size_t have = static_cast<size_t>(rbs::kSt) * (im->cwin ? im->lev_wcells(k) : im->lev_cells(k)) * 8;
    CK(cudaMemcpy(host, im->gk[k], std::min(bytes, have), cudaMemcpyDeviceToHost));
    return;
  }
  if (name == "hier_starts") {  // the coarse windows' wrapped starts, [levels][3] as float64 (0: whole levels)
    CoarseDyn h{};
    if (im->cwin) CK(cudaMemcpy(&h, im->cdyn, sizeof(CoarseDyn), cudaMemcpyDeviceToHost));
    std::vector<double> v(static_cast<size_t>(im->L) * 3, 0.0);
    for (int k = 0; k < im->L; ++k)
      for (int d = 0; d < 3; ++d) v[3 * k + d] = static_cast<double>(h.lstart[k][d]);
    std::memcpy(host, v.data(), std::min(bytes, v.size() * 8));
    return;
  }
  if (im->geo->has(name)) {
    im->geo->get(im->s, name, host, bytes);
    return;
  }
  im->flow->get(name, host, bytes);
}

void Swim::prepare() { im->flow->prepare(); }

void Swim::set_state(const std::vector<double>& xc, const std::vector<double>& yaw, double t, int step) {
  const int nb = im->sc.bodies;
  if (static_cast<int>(xc.size()) != 3 * nb || static_cast<int>(yaw.size()) != nb)
    throw std::invalid_argument("Swim: 3 centre entries and one yaw per body");
  im->drain();
  im->flow->synchronize();
  StepDyn h{};
  for (int b = 0; b < nb; ++b) {
    for (int e = 0; e < 3; ++e) h.xc[b][e] = xc[3 * b + e];
    h.yaw[b] = yaw[b];
  }
  for (int e = 0; e < 3; ++e) {
    double lo = h.xc[0][e], hi = h.xc[0][e];
    for (int b = 1; b < nb; ++b) {
      lo = std::fmin(lo, h.xc[b][e]);
      hi = std::fmax(hi, h.xc[b][e]);
    }
    h.gcen[e] = nb == 1 ? h.xc[0][e] : im->run.fringe_body >= 0 ? h.xc[im->run.fringe_body][e] : 0.5 * (lo + hi);
  }
  h.t = t;
  h.step = step;
  // the control stays until it is set again (Swim::set_control), as on the other bodies' steps
  CK(cudaMemcpy(h.ctl, reinterpret_cast<const char*>(im->dyn) + offsetof(StepDyn, ctl), sizeof(h.ctl),
                cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(im->dyn, &h, sizeof(StepDyn), cudaMemcpyHostToDevice));
  im->flow->set_time(t, step);
}

void Swim::set_bodies(const std::vector<double>& xc, const std::vector<double>& yaw, const std::vector<double>& q,
                      const std::vector<double>& q_prev, double t, int step) {
  set_state(xc, yaw, t, step);
  StepDyn h;
  CK(cudaMemcpy(&h, im->dyn, sizeof(StepDyn), cudaMemcpyDeviceToHost));
  for (int k = 0; k < kMaxAll; ++k) {
    h.q[k] = k < im->m && k < static_cast<int>(q.size()) ? q[k] : 0.0;
    h.q_prev[k] = k < im->m && k < static_cast<int>(q_prev.size()) ? q_prev[k] : 0.0;
  }
  CK(cudaMemcpy(im->dyn, &h, sizeof(StepDyn), cudaMemcpyHostToDevice));
}

void Swim::set_control(const std::vector<double>& force) {
  if (static_cast<int>(force.size()) != im->m) throw std::invalid_argument("set_control: one entry per mode of all bodies");
  double c[kMaxAll] = {};
  for (int j = 0; j < im->m; ++j) c[j] = force[j];
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(reinterpret_cast<char*>(im->dyn) + offsetof(StepDyn, ctl), c, sizeof(c), cudaMemcpyHostToDevice));
  CK(cudaDeviceSynchronize());
}

std::vector<double> Swim::state() const {
  im->flow->synchronize();
  StepDyn h;
  CK(cudaMemcpy(&h, im->dyn, sizeof(StepDyn), cudaMemcpyDeviceToHost));
  std::vector<double> v = {h.t, static_cast<double>(h.step)};
  for (int b = 0; b < im->sc.bodies; ++b) {
    for (int e = 0; e < 3; ++e) v.push_back(h.xc[b][e]);
    v.push_back(h.yaw[b]);
  }
  for (int k = 0; k < im->m; ++k) v.push_back(h.q[k]);
  for (int k = 0; k < im->m; ++k) v.push_back(h.q_prev[k]);
  v.push_back(static_cast<double>(h.first_contact));
  v.push_back(static_cast<double>(h.first_escape));
  v.push_back(static_cast<double>(h.escape_body));
  return v;
}

void Swim::advance(int nsteps) {
  const int cap = std::max(im->run.hist_cap, 1);
  for (int i = 0; i < nsteps; ++i) {
    im->flow->advance(1);
    im->pending += 1;
    if (im->pending == cap) im->drain();
  }
  im->drain();
  im->check_faults();
}

double Swim::geometry_ms(int reps) {
  reps = std::max(reps, 1);
  CK(cudaDeviceSynchronize());
  {
    Recorder r(Mode::Host, im->s, im->s);
    im->record_stage_geometry(r);
  }
  CK(cudaStreamSynchronize(im->s));
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < reps; ++i) {
    Recorder r(Mode::Host, im->s, im->s);
    im->record_stage_geometry(r);
  }
  CK(cudaStreamSynchronize(im->s));
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
}

std::vector<double> Swim::history(int n) const {
  const int have = static_cast<int>(im->host_hist.size() / im->hw);
  n = std::min(n, have);
  return std::vector<double>(im->host_hist.end() - static_cast<ptrdiff_t>(n) * im->hw, im->host_hist.end());
}

int Swim::history_width() const { return im->hw; }

std::vector<std::string> Swim::recipe() const { return im->flow->recipe(); }

std::string Swim::describe() const { return std::string("Swim (S2): ") + im->flow->describe(); }

}  // namespace fluidcraft::step3d
