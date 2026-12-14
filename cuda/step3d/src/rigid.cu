// Moving rigid bodies on the bounded flow of the 3D core (include/fluidcraft/step3d/rigid.h; kernels in
// include/fluidcraft/step3d/rigid.cuh).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "fluidcraft/step3d/recipe.h"
#include "fluidcraft/step3d/rigid.cuh"
#include "fluidcraft/step3d/rigid.h"
#include "fluidcraft/poisson3d/poisson.h"

namespace fluidcraft::step3d {

namespace {

void check(cudaError_t e, const char* what, int line) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("CUDA error at step3d/rigid.cu:") + std::to_string(line) + " (" + what +
                             "): " + cudaGetErrorString(e));
}
#define CK(x) check((x), #x, __LINE__)

bool at(const Point& p, Sub sub) { return p.slot == Slot::Flow && p.sub == sub; }

}  // namespace

struct Rigid::Impl {
  FlowConfig fc;
  RigidConfig rc;
  std::unique_ptr<Flow> flow;
  poisson3d::Solver* ps = nullptr;
  rb::G g{};
  // MG3f (FlowConfig::part): the whole grid's G, for the weights the Galerkin passes read and the region plan (equal
  // to g without part)
  rb::G gG{};
  double* wg[3] = {};  // MG3f: the Poisson weights of the whole grid (part only; the Galerkin passes read them)
  rb::Bodies B{};
  int K = 0;
  int nb = 0;   // blocks of 256 cells (the whole grid's: the stride of the partial sums and their fold)
  int nbo = 0;  // MG3f: blocks of this slab's own cells (nb without part)
  int L = 0;
  std::vector<void*> owned;
  double *mo[3] = {}, *pk[rb::kK] = {};
  double *part_mix = nullptr, *part_face = nullptr, *part_cell = nullptr, *part_bb = nullptr, *part_rr = nullptr;
  double* sums = nullptr;
  double* gk[poisson3d::kMaxLevels] = {};
  double *ga = nullptr, *gb = nullptr;
  double* dn = nullptr;  // coarsest scratch: a, g, mm (N x N), nr, d0, l, mk (N)
  unsigned long long* cl_mx = nullptr;         // M-CL: the level's largest centre
  unsigned char* cl_fl = nullptr;  // M-CL: the dropped cells of a level (the largest level's size)
  double* hist = nullptr;
  rb::Dyn* dyn = nullptr;
  std::vector<rb::Pass> passes[poisson3d::kMaxLevels];
  int last_off[poisson3d::kMaxLevels][3] = {};
  std::vector<double> host_hist;
  int pending = 0;
  bool prepared = false;
  // Coarse levels by blocks (the levels the solver stores by blocks,
  // Config::ctiled with ctile[k] >= 0 the capacity in blocks): the per-block flags, and on the device the count of
  // stored blocks per level and the overflow flag (blk_scan).
  int* blk_flag[poisson3d::kMaxLevels] = {};
  void* blk_uni[poisson3d::kMaxLevels] = {};  // the level's uniform stencil on the device (cycle precision; set_block_uni)
  int* blk_count = nullptr;  // [kMaxLevels]
  int* blk_over = nullptr;   // [1]
  // Galerkin near the bodies (RigidConfig::region): the plan, the device state of
  // gal_regions (previous box, error), the level and pass region starts; `built`: a whole rebuild after set_body.
  bool region_on = false;
  bool built = false;
  rb::RegionCfg rcfg{};
  int* reg_st = nullptr;  // [7]
  int* reg_ls = nullptr;  // [kMaxLevels * 3]
  int* reg_ps = nullptr;  // [kMaxLevels * 3 * 3]
  bool blocked(int k) const { return fc.poisson.ctiled && k >= 1 && k < L - 1 && fc.poisson.ctile[k] >= 0; }
  int64_t lev_blocks(int k) const { return static_cast<int64_t>(lev_cells(k)) / 64; }
  int* ialloc(size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(int)));
    CK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(int)));
    owned.push_back(p);
    return static_cast<int*>(p);
  }
  // after a synchronization: throws when a rebuilt level needed more blocks than its capacity (M2a) or when the
  // bodies' boxes did not fit the fixed region (M2b)
  void check_blocks() const {
    if (blk_over) {
      int over = 0;
      CK(cudaMemcpy(&over, blk_over, sizeof(int), cudaMemcpyDeviceToHost));
      if (over)
        throw std::runtime_error("Rigid: a coarse level needed more stored blocks than its capacity (Config::ctile; "
                                 "raise the capacity)");
    }
    if (reg_st) {
      int err = 0;
      CK(cudaMemcpy(&err, reg_st + 6, sizeof(int), cudaMemcpyDeviceToHost));
      if (err)
        throw std::runtime_error("Rigid: the bodies' bands at two rebuilds did not fit the region (RigidConfig::region; "
                                 "widen it)");
    }
  }

  // M2b: the region plan (level and pass widths on the host; starts on the device, gal_regions)
  void plan_region() {
    const poisson3d::Config& pc = fc.poisson;
    rb::RegionCfg& C = rcfg;
    C.L = L;
    for (int d = 0; d < 3; ++d) C.per[d] = fc.periodic[d];
    C.nbod = B.n;
    C.extra = rc.eps + fc.h;
    for (int b = 0; b < B.n; ++b) {
      const rb::Body& bd = B.b[b];
      if (bd.form != 0) throw std::invalid_argument("Rigid: region needs bodies of form 0 (bounding spheres)");
      if (bd.shape == rb::kSphere) {
        C.use[b] = 1;
        C.rad[b] = bd.radius;
      } else if (bd.shape == rb::kBox) {
        C.use[b] = 1;
        C.rad[b] = std::sqrt(bd.hs[0] * bd.hs[0] + bd.hs[1] * bd.hs[1] + bd.hs[2] * bd.hs[2]);
      } else {
        C.use[b] = 0;  // a fixed tube: in every rebuild alike
      }
    }
    for (int d = 0; d < 3; ++d) {
      C.n[0][d] = gG.n[d];  // MG3f: the whole grid's fine level
      C.w[0][d] = rc.region[d] > 0 ? std::min(rc.region[d], C.n[0][d]) : C.n[0][d];  // 0: the whole direction
    }
    for (int k = 1; k < L; ++k) {
      for (int d = 0; d < 3; ++d) {
        C.n[k][d] = pc.lshape[k][d];
        C.co[k][d] = pc.coarsen[k - 1][d];
        const int wp = C.w[k - 1][d] >= C.n[k - 1][d] ? C.n[k][d] : (C.co[k][d] ? (C.w[k - 1][d] + 1) / 2 + 3 : C.w[k - 1][d]);
        C.w[k][d] = std::min(wp, C.n[k][d]);
      }
      C.np[k] = static_cast<int>(passes[k].size());
      int W[3] = {C.w[k][0], C.w[k][1], C.w[k][2]};
      for (int q = C.np[k] - 1; q >= 0; --q) {
        const rb::Pass& P = passes[k][q];
        C.pax[k][q] = P.axis;
        for (int d = 0; d < 3; ++d) {
          C.pg[k][q][d] = P.go[d];
          C.pw[k][q][d] = std::min(W[d], P.go[d]);
          W[d] = C.pw[k][q][d];
        }
        const int ax = P.axis;
        W[ax] = W[ax] >= P.go[ax] ? P.gi[ax] : std::min(2 * W[ax] + 2, P.gi[ax]);
      }
    }
    reg_st = ialloc(7);
    reg_ls = ialloc(static_cast<size_t>(poisson3d::kMaxLevels) * 3);
    reg_ps = ialloc(static_cast<size_t>(poisson3d::kMaxLevels) * 9);
    region_on = true;
  }

  // M2b: the poses of the stored state, a whole rebuild, the region's previous box (outside any graph)
  void rebuild_whole() {
    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    rb::place_state<<<1, 1, 0, st>>>(B, dyn);
    CK(cudaGetLastError());
    Recorder r(Mode::Host, st, st);
    record_geometry(r, true);
    rb::gal_regions<<<1, 1, 0, st>>>(rcfg, gG, dyn, 1, reg_st, reg_ls, reg_ps);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(st));
    CK(cudaStreamDestroy(st));
    built = true;
  }

  double* alloc(size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(n, 2) * sizeof(double)));
    CK(cudaMemset(p, 0, std::max<size_t>(n, 2) * sizeof(double)));
    owned.push_back(p);
    return static_cast<double*>(p);
  }

  Impl(const FlowConfig& f, const RigidConfig& r) : fc(f), rc(r) {
    fc.moving = 1;
    const int nbod = static_cast<int>(rc.bodies.size());
    if (nbod < 1 || nbod > rb::kMaxBodies) throw std::invalid_argument("Rigid: 1 to 4 bodies");
    if (!(rc.eps > 0.0)) throw std::invalid_argument("Rigid: eps must be > 0");
    B.n = nbod;
    B.eps = rc.eps;
    for (int b = 0; b < nbod; ++b) {
      const RigidBody& r0 = rc.bodies[b];
      rb::Body& o = B.b[b];
      o.shape = r0.shape;
      if (r0.shape == 0) {
        if (!(r0.radius > 0.0)) throw std::invalid_argument("Rigid: a sphere needs a radius > 0");
        o.dof = 6;
      } else if (r0.shape == 1) {
        o.dof = 1;
      } else if (r0.shape == 2) {
        if (r0.form == 0 && !(r0.radius > 0.0)) throw std::invalid_argument("Rigid: a tube needs a radius > 0");
        if (b != 0) throw std::invalid_argument("Rigid: a tube (fixed walls) must be the first body");
        o.dof = 0;
      } else {
        throw std::invalid_argument("Rigid: shape 0 (sphere), 1 (hinged box) or 2 (fixed tube)");
      }
      if (r0.form != 0 && r0.form != 1) throw std::invalid_argument("Rigid: form 0 or 1");
      if (r0.form == 1 && r0.shape == 0) throw std::invalid_argument("Rigid: form 1 is a leaflet or a root");
      o.form = r0.form;
      for (int i = 0; i < 20; ++i) o.par[i] = r0.par[i];
      o.first = K;
      o.radius = r0.radius;
      for (int e = 0; e < 3; ++e) {
        o.hs[e] = r0.hs[e];
        o.c0[e] = r0.c0[e];
        o.hinge[e] = r0.hinge[e];
        o.axis[e] = r0.axis[e];
        for (int f = 0; f < 3; ++f) o.e0[e][f] = r0.e0[e][f];
      }
      o.lower = r0.lower;
      o.upper = r0.upper;
      o.stops = (r0.lower > -1e299 || r0.upper < 1e299) ? 1 : 0;
      if (o.stops && r0.shape != 1) throw std::invalid_argument("Rigid: stops are for hinged bodies");
      if (K + o.dof > rb::kK) throw std::invalid_argument("Rigid: at most 8 unknowns");
      for (int k = 0; k < o.dof; ++k) {
        B.ext[K + k] = r0.force[k];
        B.s[K + k] = r0.density_ratio;
      }
      K += o.dof;
    }
    B.K = K;
    if (K < 1) throw std::invalid_argument("Rigid: at least one unknown");
    if (fc.policy != 0) throw std::invalid_argument("Rigid: a fixed step (policy 0)");
    if (fc.warm != 0) throw std::invalid_argument("Rigid: the reference's warm start (warm 0)");
    if (fc.force != 0) throw std::invalid_argument("Rigid: no body force on the fluid");
    flow = std::make_unique<Flow>(fc);
    ps = flow->poisson();
    for (int d = 0; d < 3; ++d) {
      g.n[d] = fc.n[d];
      g.b[d] = fc.periodic[d] ? 0 : 1;
      g.g[d] = fc.periodic[d] ? 0 : fc.ghost[d];
      g.m[d] = fc.n[d] - 2 * g.g[d];
    }
    g.cells = static_cast<int64_t>(fc.n[0]) * fc.n[1] * fc.n[2];
    g.h = fc.h;
    g.eps = rc.eps;
    g.lcells = g.cells;
    nb = static_cast<int>((g.cells + 255) / 256);
    nbo = nb;
    const int64_t plane = static_cast<int64_t>(fc.n[1]) * fc.n[2];
    if (fc.part) {  // MG3f: one slab; global indices in the geometry, own cells in the sums and updates
      if (fc.host) throw std::invalid_argument("Rigid: part needs host = 0 (the FlowGroup records the step)");
      if ((fc.p_own * plane) % 256 || (fc.p_start * plane) % 256)
        throw std::invalid_argument("Rigid: part needs p_own n1 n2 and p_start n1 n2 multiples of 256");
      g.part = 1;
      g.p_start = fc.p_start;
      g.p_own = fc.p_own;
      g.nl0 = fc.n[0];
      g.n[0] = fc.p_n0;
      g.m[0] = fc.p_n0 - 2 * g.g[0];
      g.cells = fc.p_own * plane;
      g.boff = fc.p_start * plane / 256;
      nb = static_cast<int>(static_cast<int64_t>(fc.p_n0) * plane / 256);
      nbo = static_cast<int>(g.cells / 256);
    }
    gG = g;
    gG.part = 0;
    gG.p_start = gG.p_own = gG.nl0 = 0;
    gG.boff = 0;
    gG.cells = gG.lcells = static_cast<int64_t>(gG.n[0]) * plane;
    if (fc.part)
      for (int d = 0; d < 3; ++d) wg[d] = alloc(static_cast<size_t>(gG.cells));
    const size_t N = static_cast<size_t>(g.lcells);
    for (int d = 0; d < 3; ++d) mo[d] = alloc(N);
    for (int k = 0; k < K; ++k) pk[k] = alloc(N);
    part_mix = alloc(static_cast<size_t>(3 * K) * nb);
    part_face = alloc(static_cast<size_t>(6 * K * K) * nb);
    part_cell = alloc(static_cast<size_t>((1 + K) * K) * nb);
    part_bb = alloc(nb);
    part_rr = alloc(nb);
    sums = alloc(rb::kRowsMix + rb::kRowsFace + rb::kRowsCell);
    hist = alloc(static_cast<size_t>(std::max(rc.hist_cap, 1)) * rb::hist_width());
    void* dp = nullptr;
    CK(cudaMalloc(&dp, sizeof(rb::Dyn)));
    CK(cudaMemset(dp, 0, sizeof(rb::Dyn)));
    owned.push_back(dp);
    dyn = static_cast<rb::Dyn*>(dp);
    plan();
    flow->add(std::make_shared<Mod>(this));
  }

  ~Impl() {
    flow.reset();
    for (void* p : owned) cudaFree(p);
  }

  // The Galerkin passes of every coarse level (multigrid.galerkin) and the scratch they need.
  void plan() {
    const poisson3d::Config& pc = fc.poisson;
    L = pc.levels;
    size_t need = 1;
    for (int k = 1; k < L; ++k) {
      int offs[3], dims[3], halved = 0;
      for (int d = 0; d < 3; ++d) {
        offs[d] = k == 1 ? 3 : 5;
        dims[d] = k == 1 ? gG.n[d] : pc.lshape[k - 1][d];  // MG3f: the whole grid's fine level
        halved += pc.coarsen[k - 1][d] ? 1 : 0;
        if (pc.coarsen[k - 1][d] && pc.lshape[k][d] * 2 != dims[d])
          throw std::invalid_argument("Rigid: a coarsened direction must halve");
        if (!pc.coarsen[k - 1][d] && pc.lshape[k][d] != dims[d])
          throw std::invalid_argument("Rigid: level shapes and coarsening flags differ");
        if (pc.wwidth[k][d] != pc.lshape[k][d] || pc.wstart[k][d] != 0)
          throw std::invalid_argument("Rigid: the coarse levels must be stored whole (bounded hierarchy)");
      }
      if (!halved) throw std::invalid_argument("Rigid: a coarse level without a halved direction");
      int done = 0;
      passes[k].clear();
      for (int ax = 0; ax < 3; ++ax) {
        if (!pc.coarsen[k - 1][ax]) continue;
        rb::Pass p{};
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
        p.periodic = fc.periodic[ax];
        p.faces = (k == 1 && done == 0) ? 1 : 0;
        ++done;
        p.scale = done == halved ? 1.0 / static_cast<double>(1 << halved) : 1.0;
        p.hh = fc.h * fc.h;
        passes[k].push_back(p);
        need = std::max(need, static_cast<size_t>(p.no[0]) * p.no[1] * p.no[2] * p.go[0] * p.go[1] * p.go[2]);
      }
      for (int d = 0; d < 3; ++d) last_off[k][d] = offs[d];
      gk[k] = alloc(static_cast<size_t>(rb::kSt) * lev_cells(k));
    }
    ga = alloc(need);
    gb = alloc(need);
    if (fc.poisson.ctiled) {
      for (int k = 1; k < L - 1; ++k) {
        if (!blocked(k)) continue;
        const int* s = fc.poisson.lshape[k];
        if (s[0] % 2 || s[1] % 4 || s[2] % 8) throw std::invalid_argument("Rigid: a block-stored level must divide into 2 x 4 x 8");
        blk_flag[k] = ialloc(static_cast<size_t>(lev_blocks(k)));
      }
      blk_count = ialloc(poisson3d::kMaxLevels);
      blk_over = ialloc(1);
    }
    if (rc.region[0] > 0 || rc.region[1] > 0 || rc.region[2] > 0) plan_region();
    const size_t nc = lev_cells(L - 1);
    if (nc > 4096) throw std::invalid_argument("Rigid: the coarsest level is too large for the dense inverse");
    dn = alloc(3 * nc * nc + 4 * nc);
    cl_mx = reinterpret_cast<unsigned long long*>(alloc(1));
    cl_fl = reinterpret_cast<unsigned char*>(alloc((lev_cells(1) + 7) / 8));
  }

  size_t lev_cells(int k) const {
    const int* s = fc.poisson.lshape[k];
    return static_cast<size_t>(s[0]) * s[1] * s[2];
  }

  rb::F3 f3(const std::string& p) const {
    return rb::F3{static_cast<const double*>(flow->device(p + "0")), static_cast<const double*>(flow->device(p + "1")),
                  static_cast<const double*>(flow->device(p + "2"))};
  }
  rb::W3 w3(const std::string& p) const {
    return rb::W3{static_cast<double*>(flow->device(p + "0")), static_cast<double*>(flow->device(p + "1")),
                  static_cast<double*>(flow->device(p + "2"))};
  }
  rb::W3 pw() const {
    return rb::W3{static_cast<double*>(ps->device("w0")), static_cast<double*>(ps->device("w1")),
                  static_cast<double*>(ps->device("w2"))};
  }

  // ------------------------------------------------------------ the module

  struct Mod final : Module {
    Impl* im;
    explicit Mod(Impl* i) : im(i) {}
    const char* name() const override { return "rigid"; }
    void record(const Point& p, Recorder& r) override { im->record(p, r); }
    // M-L0: the bodies' state and the record ring go with the flow's state; the
    // levels kept by the region rebuild (M2b) are rebuilt whole for the new state.
    void carried(std::vector<std::pair<void*, size_t>>& out) const override {
      out.emplace_back(im->dyn, sizeof(rb::Dyn));
      out.emplace_back(im->hist, sizeof(double) * static_cast<size_t>(std::max(im->rc.hist_cap, 1)) * rb::hist_width());
    }
    void after_state_change() override {
      if (im->region_on) im->rebuild_whole();
    }
    void group_exchange(const std::string& name, const Point& p, Exchange& ex) const override {
      im->exchange(name, p, ex);
    }
  };

  // MG3f: the copies between partitions after this module's launches (FlowGroup): the partial sums of this slab's
  // blocks in every row, the residual's halo before an influence solve, the stage's velocity and potential after the
  // Schur update.
  void exchange(const std::string& name, const Point& p, Exchange& ex) const {
    if (!fc.part) return;
    const int boff = static_cast<int>(g.boff);
    auto rows = [&](double* a, int count) {
      for (int q = 0; q < count; ++q) ex.gather.push_back({a, q * nb + boff, nbo});
    };
    if (name == "mix1" || name == "mix2") {
      rows(part_mix, 3 * K);
    } else if (name == "inf_init") {
      ex.halo.emplace_back(ps->device("r"), 5);
      rows(part_bb, 1);
      rows(part_rr, 1);
    } else if (name == "face_sums") {
      rows(part_face, 6 * K * K);
    } else if (name == "cell_sums") {
      rows(part_cell, (1 + K) * K);
    } else if (name == "schur_update") {
      const std::string u = p.stage == 0 ? "v" : "u";
      for (int d = 0; d < 3; ++d) ex.halo.emplace_back(flow->device(u + std::to_string(d)), 4);
      ex.halo.emplace_back(flow->device(p.stage == 0 ? "x1" : "x2"), 2);
    }
  }
  // M-L0: the host side of the record at the snapshot
  int snap_pending = 0;
  size_t snap_hist = 0;

  // whole = true: every level rebuilt whole (always, without RigidConfig::region; else after set_body only)
  void record_geometry(Recorder& r, bool whole = false, bool finish = true) {
    const rb::G G = g;
    const rb::Bodies Bs = B;
    rb::Dyn* d = dyn;
    const unsigned nbc = static_cast<unsigned>((g.lcells + 255) / 256);
    const rb::W3 W = pw();
    r.launch("weights", 0.0, [=](cudaStream_t st) { rb::weights<<<nbc, 256, 0, st>>>(G, Bs, d, W); });
    if (fc.part) {  // MG3f: the whole grid's weights (the same cells as one GPU) for the Galerkin passes
      const rb::G GG = gG;
      const rb::W3 WG{wg[0], wg[1], wg[2]};
      const unsigned nbg = static_cast<unsigned>((gG.cells + 255) / 256);
      r.launch("weights_g", 0.0, [=](cudaStream_t st) { rb::weights<<<nbg, 256, 0, st>>>(GG, Bs, d, WG); });
    }
    poisson3d::Solver* pss = ps;
    if (finish)  // level_samples runs before the solver is prepared; the Galerkin reads the float64 weights only
      r.launch("refresh_weights", 0.0, [=](cudaStream_t st) { pss->refresh_weights(st); });
    const rb::F3 WF = fc.part ? rb::F3{wg[0], wg[1], wg[2]} : rb::F3{W.c0, W.c1, W.c2};
    const bool f32 = ps->cycle_f32() != 0;
    const bool reg = region_on && !whole;
    const int p0 = fc.periodic[0], p1 = fc.periodic[1], p2 = fc.periodic[2];
    if (reg) {
      const rb::RegionCfg C = rcfg;
      const rb::G GG = gG;
      int *rs = reg_st, *rl = reg_ls, *rp = reg_ps;
      r.launch("gal_regions", 0.0, [=](cudaStream_t st) { rb::gal_regions<<<1, 1, 0, st>>>(C, GG, d, 0, rs, rl, rp); });
    }
    for (int k = 1; k < L; ++k) {
      const double* src = k == 1 ? nullptr : gk[k - 1];
      for (size_t q = 0; q < passes[k].size(); ++q) {
        const rb::Pass P = passes[k][q];
        double* dst = q % 2 == 0 ? ga : gb;
        const double* in = src;
        if (reg) {
          const int* sp = reg_ps + (k * 3 + static_cast<int>(q)) * 3;
          const int w0 = rcfg.pw[k][q][0], w1 = rcfg.pw[k][q][1], w2 = rcfg.pw[k][q][2];
          const int64_t total = static_cast<int64_t>(P.no[0]) * P.no[1] * P.no[2] * w0 * w1 * w2;
          const unsigned gp = static_cast<unsigned>((total + 255) / 256);
          r.launch("gal_pass_r", 0.0, [=](cudaStream_t st) {
            rb::gal_pass_r<<<gp, 256, 0, st>>>(P, WF, in, dst, sp, w0, w1, w2, p0, p1, p2);
          });
        } else {
          const int64_t total = static_cast<int64_t>(P.no[0]) * P.no[1] * P.no[2] * P.go[0] * P.go[1] * P.go[2];
          const unsigned gp = static_cast<unsigned>((total + 255) / 256);
          r.launch("gal_pass", 0.0, [=](cudaStream_t st) { rb::gal_pass<<<gp, 256, 0, st>>>(P, WF, in, dst); });
        }
        src = dst;
      }
      const int64_t cells = static_cast<int64_t>(lev_cells(k));
      const int n0 = last_off[k][0], n1 = last_off[k][1], n2 = last_off[k][2];
      double* out = gk[k];
      const double* in = src;
      if (reg) {
        const int* sl = reg_ls + k * 3;
        const int* sh = fc.poisson.lshape[k];
        const int s0 = sh[0], s1 = sh[1], s2 = sh[2];
        const int w0 = rcfg.w[k][0], w1 = rcfg.w[k][1], w2 = rcfg.w[k][2];
        const unsigned gpr = static_cast<unsigned>((static_cast<int64_t>(w0) * w1 * w2 * rb::kSt + 255) / 256);
        r.launch("pad_r", 0.0, [=](cudaStream_t st) {
          rb::pad_r<<<gpr, 256, 0, st>>>(cells, s0, s1, s2, n0, n1, n2, in, out, sl, w0, w1, w2, p0, p1, p2);
        });
      } else {
        const unsigned gpad = static_cast<unsigned>((cells * rb::kSt + 255) / 256);
        r.launch("pad", 0.0, [=](cudaStream_t st) { rb::pad<<<gpad, 256, 0, st>>>(cells, n0, n1, n2, in, out); });
      }
      {  // M-CL: drop the cells whose centre is below kCoarseLiveTau of the level's largest (the whole level)
        const int* ls = fc.poisson.lshape[k];
        const int l0 = ls[0], l1 = ls[1], l2 = ls[2];
        unsigned long long* mx = cl_mx;
        unsigned char* fl = cl_fl;
        const unsigned gcl = static_cast<unsigned>((cells + 255) / 256);
        const unsigned gmx = static_cast<unsigned>(std::min<int64_t>((cells + 255) / 256, 1024));
        r.launch("cl_max0", 0.0, [=](cudaStream_t st) { rb::cl_max0<<<1, 1, 0, st>>>(mx); });
        r.launch("cl_max", 0.0, [=](cudaStream_t st) { rb::cl_max<<<gmx, 256, 0, st>>>(cells, out, mx); });
        r.launch("cl_flag", 0.0, [=](cudaStream_t st) { rb::cl_flag<<<gcl, 256, 0, st>>>(cells, out, mx, fl); });
        r.launch("cl_mask", 0.0, [=](cudaStream_t st) { rb::cl_mask<<<gcl, 256, 0, st>>>(cells, l0, l1, l2, fl, out); });
      }
      if (!finish) continue;  // level_samples: the float64 levels only
      if (blocked(k)) {  // M2a: the level in the solver's block layout
        const std::string K = std::to_string(k);
        const int ln1 = fc.poisson.lshape[k][1], ln2 = fc.poisson.lshape[k][2];
        const int64_t nblk = lev_blocks(k);
        const int cap = fc.poisson.ctile[k];
        const int64_t wc = static_cast<int64_t>(cap) * 64;
        int* fl = blk_flag[k];
        int* ts = static_cast<int*>(ps->device("tslot" + K));
        int* cnt = blk_count + k;
        int* ov = blk_over;
        const unsigned gb_ = static_cast<unsigned>(nblk);
        if (f32) {
          if (!blk_uni[k]) throw std::logic_error("Rigid: set_block_uni(" + K + ") before prepare()");
          const float* un = static_cast<const float*>(blk_uni[k]);
          float *o = static_cast<float*>(ps->device("coef" + K)), *dg = static_cast<float*>(ps->device("diag" + K)),
                *lv = static_cast<float*>(ps->device("live" + K));
          r.launch("blk_mark", 0.0, [=](cudaStream_t st) { rb::blk_mark<float><<<gb_, 64, 0, st>>>(ln1, ln2, cells, out, un, fl); });
          r.launch("blk_scan", 0.0, [=](cudaStream_t st) { rb::blk_scan<<<1, 1024, 0, st>>>(nblk, fl, ts, cap, cnt, ov); });
          r.launch("blk_gather", 0.0, [=](cudaStream_t st) {
            rb::blk_gather<float><<<gb_, 64, 0, st>>>(ln1, ln2, cells, out, ts, wc, o, dg, lv);
          });
        } else {
          if (!blk_uni[k]) throw std::logic_error("Rigid: set_block_uni(" + K + ") before prepare()");
          const double* un = static_cast<const double*>(blk_uni[k]);
          double *o = static_cast<double*>(ps->device("coef" + K)), *dg = static_cast<double*>(ps->device("diag" + K)),
                 *lv = static_cast<double*>(ps->device("live" + K));
          r.launch("blk_mark", 0.0, [=](cudaStream_t st) { rb::blk_mark<double><<<gb_, 64, 0, st>>>(ln1, ln2, cells, out, un, fl); });
          r.launch("blk_scan", 0.0, [=](cudaStream_t st) { rb::blk_scan<<<1, 1024, 0, st>>>(nblk, fl, ts, cap, cnt, ov); });
          r.launch("blk_gather", 0.0, [=](cudaStream_t st) {
            rb::blk_gather<double><<<gb_, 64, 0, st>>>(ln1, ln2, cells, out, ts, wc, o, dg, lv);
          });
        }
      } else if (k < L - 1) {
        const std::string K = std::to_string(k);
        const unsigned gf = static_cast<unsigned>((cells + 255) / 256);
        if (f32) {
          float *o = static_cast<float*>(ps->device("coef" + K)), *dg = static_cast<float*>(ps->device("diag" + K)),
                *lv = static_cast<float*>(ps->device("live" + K));
          r.launch("level_finish", 0.0,
                   [=](cudaStream_t st) { rb::level_finish<float><<<gf, 256, 0, st>>>(cells, out, o, dg, lv); });
        } else {
          double *o = static_cast<double*>(ps->device("coef" + K)), *dg = static_cast<double*>(ps->device("diag" + K)),
                 *lv = static_cast<double*>(ps->device("live" + K));
          r.launch("level_finish", 0.0,
                   [=](cudaStream_t st) { rb::level_finish<double><<<gf, 256, 0, st>>>(cells, out, o, dg, lv); });
        }
      }
    }
    if (!finish) return;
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
        rb::coarsest_dense<float><<<1, 1024, 0, st>>>(s0, s1, s2, coef, a, gg, mm, nr, d0, l, mk, inv, nul);
      });
    } else {
      double* inv = static_cast<double*>(ps->device("inv"));
      double* nul = static_cast<double*>(ps->device("null"));
      r.launch("coarsest_dense", 0.0, [=](cudaStream_t st) {
        rb::coarsest_dense<double><<<1, 1024, 0, st>>>(s0, s1, s2, coef, a, gg, mm, nr, d0, l, mk, inv, nul);
      });
    }
  }

  void record(const Point& p, Recorder& r) {
    rb::Dyn* d = dyn;
    const rb::G G = g;
    const rb::Bodies Bs = B;
    const int NB = nb, KK = K;
    const unsigned nbc = static_cast<unsigned>(nbo);  // MG3f: this slab's own blocks (all of them without part)
    const double dt = fc.dt;
    if (p.slot == Slot::PreStep) {
      r.launch("body_begin", 0.0, [=](cudaStream_t st) { rb::step_begin<<<1, 1, 0, st>>>(Bs, d, dt); });
      return;
    }
    if (p.slot == Slot::PostStep) {
      double* hs = hist;
      const int cap = std::max(rc.hist_cap, 1);
      r.launch("body_end", 0.0, [=](cudaStream_t st) { rb::step_end<<<1, 1, 0, st>>>(Bs, d, dt, hs, cap); });
      return;
    }
    if (p.slot != Slot::Flow) return;
    const int k = p.stage;
    const double coef = k == 0 ? 1.0 : 0.5;
    double* xk = static_cast<double*>(flow->device(k == 0 ? "x1" : "x2"));
    rb::Phis P{};
    P.p[0] = xk;
    for (int j = 0; j < K; ++j) P.p[1 + j] = pk[j];
    double* sm = sums;
    switch (p.sub) {
      case Sub::PreStage:
        record_geometry(r);
        break;
      case Sub::Immerse: {
        const rb::F3 F = f3("f"), U1 = f3("v");
        const rb::W3 M{mo[0], mo[1], mo[2]};
        double* pm = part_mix;
        if (k == 0)
          r.launch("mix1", 0.0, [=](cudaStream_t st) { rb::mix<1><<<nbc, 256, 0, st>>>(G, Bs, d, F, U1, M, pm, NB); });
        else
          r.launch("mix2", 0.0, [=](cudaStream_t st) { rb::mix<2><<<nbc, 256, 0, st>>>(G, Bs, d, F, U1, M, pm, NB); });
        r.launch("fold_mix", 0.0, [=](cudaStream_t st) { rb::fold_rows<<<1, 256, 0, st>>>(pm, NB, 3 * KK, sm); });
        const rb::W3 Fo = w3("f");
        const size_t fb = static_cast<size_t>(G.cells) * sizeof(double);
        r.launch("copy_mixed", 0.0, [=](cudaStream_t st) {
          CK(cudaMemcpyAsync(Fo.c0, M.c0, fb, cudaMemcpyDeviceToDevice, st));
          CK(cudaMemcpyAsync(Fo.c1, M.c1, fb, cudaMemcpyDeviceToDevice, st));
          CK(cudaMemcpyAsync(Fo.c2, M.c2, fb, cudaMemcpyDeviceToDevice, st));
        });
        flow->record_fill(r, k ? "refill2" : "refill1", "f", 1);
        if (k == 1) flow->record_average(r, "v", "f");
        break;
      }
      case Sub::EllipticSolve: {
        const double* res = static_cast<const double*>(flow->device("res")) + 3 * k;
        r.launch("solved", 0.0, [=](cudaStream_t st) { rb::solved<<<1, 1, 0, st>>>(d, k, 0, res); });
        const unsigned char* dead = static_cast<const unsigned char*>(ps->device("dead"));
        double* rr = static_cast<double*>(ps->device("r"));
        double *pbb = part_bb, *prr = part_rr;
        for (int j = 0; j < K; ++j) {
          double* x = pk[j];
          r.launch("inf_init", 0.0, [=](cudaStream_t st) {
            rb::inf_init<<<nbc, 256, 0, st>>>(G, Bs, d, j, coef, dead, x, rr, pbb, prr);
          });
          r.solve(Solve{ps, part_bb, part_rr, nb, fc.tol, x, &d->res3[1 + j][0]});
          r.launch("solved", 0.0, [=](cudaStream_t st) { rb::solved<<<1, 1, 0, st>>>(d, k, 1 + j, nullptr); });
        }
        break;
      }
      case Sub::Couple: {
        double *pf = part_face, *pc = part_cell;
        r.launch("face_sums", 0.0, [=](cudaStream_t st) { rb::face_sums<<<nbc, 256, 0, st>>>(G, Bs, d, coef, pf, NB); });
        r.launch("cell_sums", 0.0, [=](cudaStream_t st) { rb::cell_sums<<<nbc, 256, 0, st>>>(G, Bs, d, P, pc, NB); });
        r.launch("fold_sums", 0.0, [=](cudaStream_t st) {
          rb::fold_rows<<<1, 256, 0, st>>>(pf, NB, 6 * KK * KK, sm + 3 * KK);
          rb::fold_rows<<<1, 256, 0, st>>>(pc, NB, (1 + KK) * KK, sm + 3 * KK + 6 * KK * KK);
        });
        const double vol = fc.h * fc.h * fc.h;
        r.launch("schur", 0.0, [=](cudaStream_t st) { rb::schur<<<1, 1, 0, st>>>(Bs, d, sm, k, coef, vol, dt); });
        break;
      }
      case Sub::Project: {
        const rb::W3 W = pw();
        const rb::F3 mu{W.c0, W.c1, W.c2};
        const rb::W3 U = w3(k == 0 ? "v" : "u");
        r.launch("schur_update", 0.0,
                 [=](cudaStream_t st) { rb::schur_update<<<nbc, 256, 0, st>>>(G, Bs, d, coef, mu, P, U, xk); });
        break;
      }
      case Sub::PostStage:
        if (k == 0) r.launch("stage1_end", 0.0, [=](cudaStream_t st) { rb::stage1_end<<<1, 1, 0, st>>>(Bs, d, dt); });
        break;
      default:
        break;
    }
  }

  // ------------------------------------------------------------ state

  rb::Dyn pull() const {
    rb::Dyn h;
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&h, dyn, sizeof(rb::Dyn), cudaMemcpyDeviceToHost));
    return h;
  }

  void push(const rb::Dyn& h) {
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(dyn, &h, sizeof(rb::Dyn), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
  }

  void drain() {
    if (!pending) return;
    std::vector<double> rows(static_cast<size_t>(pending) * rb::hist_width());
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(rows.data(), hist, rows.size() * sizeof(double), cudaMemcpyDeviceToHost));
    host_hist.insert(host_hist.end(), rows.begin(), rows.end());
    rb::Dyn h = pull();
    h.hn = 0;
    push(h);
    pending = 0;
  }
};

Rigid::Rigid(const FlowConfig& fc, const RigidConfig& rc) : im(std::make_unique<Impl>(fc, rc)) {}

// M-L0: the flow's carried state with the bodies' (Mod::carried), and the host side of
// the record (rows not yet drained, rows already drained) kept consistent with it.
void Rigid::snapshot() {
  im->flow->snapshot();
  im->snap_pending = im->pending;
  im->snap_hist = im->host_hist.size();
}

void Rigid::restore() {
  im->flow->restore();
  im->pending = im->snap_pending;
  im->host_hist.resize(im->snap_hist);
}

void Rigid::set_control(const std::vector<double>& force) {
  const int K = im->K;
  if (static_cast<int>(force.size()) != K) throw std::invalid_argument("set_control: one entry per unknown");
  double c[rb::kK] = {};
  for (int k = 0; k < K; ++k) c[k] = force[k];
  im->drain();
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(reinterpret_cast<char*>(im->dyn) + offsetof(rb::Dyn, ctl), c, sizeof(c), cudaMemcpyHostToDevice));
  CK(cudaDeviceSynchronize());
}

void Rigid::copy_state_from(const Rigid& other) {
  if (other.im->K != im->K || other.im->B.n != im->B.n) throw std::invalid_argument("copy_state_from: other bodies");
  im->flow->copy_state_from(*other.im->flow);
  im->pending = other.im->pending;
  im->host_hist = other.im->host_hist;
}

// [iterations of stage 1's 1 + K solves, of stage 2's, relative residuals of stage 1's, of stage 2's] of the last step
std::vector<double> Rigid::last_solves() const {
  const rb::Dyn h = im->pull();
  const int n = 1 + im->K;
  std::vector<double> out;
  for (int k = 0; k < 2; ++k)
    for (int j = 0; j < n; ++j) out.push_back(h.iters[k][j]);
  for (int k = 0; k < 2; ++k)
    for (int j = 0; j < n; ++j) out.push_back(h.res[k][j]);
  return out;
}
Rigid::~Rigid() = default;

Flow& Rigid::flow() { return *im->flow; }

void Rigid::prepare() {
  im->flow->prepare();
  im->prepared = true;
  if (im->region_on) im->rebuild_whole();  // M2b: the state set before prepare (set_body) rebuilt whole once
}

// M2a: the float64 Galerkin level k rebuilt on the device for the bodies at the stored state (set_body), sampled at cell
// (1, 2, 4) of every 2 x 4 x 8 block: [blocks][125]. The caller takes the most frequent stencil as the level's uniform
// one (it must be the device's own bits; the reference hierarchy may round differently).
std::vector<double> Rigid::level_samples(int k) {
  if (k < 1 || k >= im->L - 1) throw std::invalid_argument("level_samples: a coarse level above the coarsest");
  const int* sh = im->fc.poisson.lshape[k];
  if (sh[0] % 2 || sh[1] % 4 || sh[2] % 8) throw std::invalid_argument("level_samples: the level is not in blocks");
  cudaStream_t st = nullptr;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  rb::place_state<<<1, 1, 0, st>>>(im->B, im->dyn);
  CK(cudaGetLastError());
  Recorder r(Mode::Host, st, st);
  im->record_geometry(r, true, false);
  const int64_t cells = static_cast<int64_t>(im->lev_cells(k));
  const int64_t nblk = cells / 64;
  double* buf = nullptr;
  CK(cudaMalloc(&buf, sizeof(double) * nblk * rb::kSt));
  rb::blk_sample<<<static_cast<unsigned>((nblk + 127) / 128), 128, 0, st>>>(sh[1], sh[2], cells, nblk, im->gk[k], buf);
  CK(cudaGetLastError());
  std::vector<double> out(static_cast<size_t>(nblk) * rb::kSt);
  CK(cudaMemcpyAsync(out.data(), buf, sizeof(double) * out.size(), cudaMemcpyDeviceToHost, st));
  CK(cudaStreamSynchronize(st));
  CK(cudaFree(buf));
  CK(cudaStreamDestroy(st));
  return out;
}

void Rigid::set_body(const std::vector<double>& q, const std::vector<double>& q_prev, const std::vector<double>& xc,
                     const std::vector<double>& theta, double t, int step) {
  const int K = im->K, n = im->B.n;
  if (static_cast<int>(q.size()) != K || static_cast<int>(q_prev.size()) != K)
    throw std::invalid_argument("set_body: q and q_prev need one entry per unknown");
  if (static_cast<int>(xc.size()) != 3 * n || static_cast<int>(theta.size()) != n)
    throw std::invalid_argument("set_body: xc needs 3 and theta 1 entry per body");
  im->drain();
  rb::Dyn h = im->pull();
  for (int k = 0; k < rb::kK; ++k) {
    h.q[k] = k < K ? q[k] : 0.0;
    h.q_prev[k] = k < K ? q_prev[k] : 0.0;
    h.force[k] = h.stop[k] = 0.0;
    h.side[k] = 0;
  }
  for (int b = 0; b < n; ++b) {
    for (int e = 0; e < 3; ++e) h.xc[b][e] = xc[3 * b + e];
    h.theta[b] = theta[b];
  }
  h.t = t;
  h.step = step;
  h.hn = 0;
  im->push(h);
  im->host_hist.clear();
  if (im->region_on && im->prepared) im->rebuild_whole();  // M2b: the levels whole once for this state
}

std::vector<double> Rigid::body() const {
  const rb::Dyn h = im->pull();
  const int K = im->K, n = im->B.n;
  std::vector<double> out;
  for (int k = 0; k < K; ++k) out.push_back(h.q[k]);
  for (int k = 0; k < K; ++k) out.push_back(h.q_prev[k]);
  for (int b = 0; b < n; ++b)
    for (int e = 0; e < 3; ++e) out.push_back(h.xc[b][e]);
  for (int b = 0; b < n; ++b) out.push_back(h.theta[b]);
  out.push_back(h.t);
  out.push_back(static_cast<double>(h.step));
  for (int k = 0; k < K; ++k) out.push_back(h.force[k]);
  for (int k = 0; k < K; ++k) out.push_back(h.stop[k]);
  for (int k = 0; k < K; ++k) out.push_back(static_cast<double>(h.side[k]));
  return out;
}

void Rigid::advance(int nsteps) {
  if (!im->prepared) throw std::logic_error("Rigid: prepare() first");
  if (im->fc.part) throw std::logic_error("Rigid: part; the RigidGroup steps the partitions");
  if (im->region_on && !im->built) throw std::logic_error("Rigid: set_body() first (the region rebuild needs a whole one)");
  const int cap = std::max(im->rc.hist_cap, 1);
  for (int i = 0; i < nsteps; ++i) {
    im->flow->advance(1);
    if (++im->pending == cap) im->drain();
  }
  im->flow->synchronize();
  im->check_blocks();
}

void Rigid::set_block_uni(int k, const void* host, size_t bytes) {
  if (!im->blocked(k)) throw std::invalid_argument("set_block_uni: level not stored by blocks");
  const size_t want = static_cast<size_t>(rb::kSt) * (im->ps->cycle_f32() ? 4 : 8);
  if (bytes != want) throw std::invalid_argument("set_block_uni: expected 125 values of the cycle precision");
  if (!im->blk_uni[k]) {
    CK(cudaMalloc(&im->blk_uni[k], want));
    im->owned.push_back(im->blk_uni[k]);
  }
  CK(cudaMemcpy(im->blk_uni[k], host, want, cudaMemcpyHostToDevice));
  CK(cudaDeviceSynchronize());
}

std::vector<int> Rigid::block_counts() const {
  std::vector<int> out(poisson3d::kMaxLevels, -1);
  if (!im->blk_count) return out;
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(out.data(), im->blk_count, sizeof(int) * poisson3d::kMaxLevels, cudaMemcpyDeviceToHost));
  for (int k = 0; k < poisson3d::kMaxLevels; ++k)
    if (!im->blocked(k)) out[k] = -1;
  return out;
}

std::vector<double> Rigid::history(int n) {
  im->drain();
  const int w = rb::hist_width();
  const int rows = static_cast<int>(im->host_hist.size() / w);
  n = std::min(n, rows);
  return std::vector<double>(im->host_hist.end() - static_cast<ptrdiff_t>(n) * w, im->host_hist.end());
}

int Rigid::history_width() const { return rb::hist_width(); }
std::vector<std::string> Rigid::recipe() const { return im->flow->recipe(); }

std::string Rigid::describe() const {
  std::ostringstream o;
  o << "step3d rigid: bodies=" << im->B.n << " unknowns=" << im->K << " eps=" << im->rc.eps << " levels=" << im->L
    << "\n"
    << im->flow->describe();
  return o.str();
}


// ---------------------------------------------------------------- RigidGroup

RigidGroup::RigidGroup(const std::vector<FlowConfig>& flows, const std::vector<RigidConfig>& rigids,
                       const std::vector<int>& devices) {
  if (flows.empty() || flows.size() != rigids.size())
    throw std::invalid_argument("RigidGroup: one flow and one rigid configuration per partition");
  if (!devices.empty() && devices.size() != flows.size())
    throw std::invalid_argument("RigidGroup: one device per partition (or none: all on the current device)");
  int cur = 0;
  CK(cudaGetDevice(&cur));
  for (size_t i = 0; i < flows.size(); ++i) dev_.push_back(devices.empty() ? cur : devices[i]);
  std::vector<Flow*> fl;
  for (size_t i = 0; i < flows.size(); ++i) {
    if (!flows[i].part) throw std::invalid_argument("RigidGroup: every partition needs FlowConfig::part = 1");
    CK(cudaSetDevice(dev_[i]));
    parts_.push_back(std::make_unique<Rigid>(flows[i], rigids[i]));
    fl.push_back(&parts_.back()->flow());
  }
  fg_ = std::make_unique<FlowGroup>(fl, dev_);
  CK(cudaSetDevice(cur));
}

RigidGroup::~RigidGroup() {
  fg_.reset();
  for (size_t i = 0; i < parts_.size(); ++i) {
    CK(cudaSetDevice(dev_[i]));
    parts_[i].reset();
  }
}

Rigid& RigidGroup::part(int i) { return *parts_.at(i); }
void RigidGroup::select(int i) const { CK(cudaSetDevice(dev_.at(i))); }

void RigidGroup::prepare() {
  fg_->prepare();  // every partition's flow prepared, the step recorded with the bodies' launches and exchanges
  for (size_t i = 0; i < parts_.size(); ++i) {
    CK(cudaSetDevice(dev_[i]));
    Rigid::Impl& m = *parts_[i]->im;
    m.prepared = true;
    if (m.region_on) m.rebuild_whole();  // M2b: the state set before prepare rebuilt whole once
  }
  prepared_ = true;
}

void RigidGroup::advance(int nsteps) {
  if (!prepared_) throw std::logic_error("RigidGroup: prepare() first");
  for (auto& r : parts_)
    if (r->im->region_on && !r->im->built)
      throw std::logic_error("RigidGroup: set_body() first (the region rebuild needs a whole one)");
  const int cap = std::max(parts_[0]->im->rc.hist_cap, 1);
  for (int i = 0; i < nsteps; ++i) {
    fg_->advance(1);
    for (size_t p = 0; p < parts_.size(); ++p) {
      CK(cudaSetDevice(dev_[p]));
      Rigid::Impl& m = *parts_[p]->im;
      if (++m.pending == cap) m.drain();
    }
  }
  for (size_t p = 0; p < parts_.size(); ++p) {
    CK(cudaSetDevice(dev_[p]));
    parts_[p]->im->flow->synchronize();
    parts_[p]->im->check_blocks();
  }
}

}  // namespace fluidcraft::step3d
