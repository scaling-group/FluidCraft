// A deforming body with a prescribed shape and surface motion on the bounded flow of the 3D core
// (include/fluidcraft/step3d/deform.h; heart stage L2).
//
// The coarse-level kernels are those of the rigid bodies (rigid.cuh: gal_pass, pad, level_finish, coarsest_dense,
// fold_rows and the grid helpers). rigid.cuh defines its kernels in its own translation unit (rigid.cu), so it is
// included here inside the namespace `lvk`: the same source compiled under other names, nothing in rigid.cuh is
// changed and nothing links twice.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace lvk {
#include "fluidcraft/step3d/rigid.cuh"
}  // namespace lvk

#include "fluidcraft/step3d/deform.h"
#include "fluidcraft/step3d/recipe.h"
#include "fluidcraft/poisson3d/poisson.h"

namespace fluidcraft::step3d {

namespace rbk = ::lvk::fluidcraft::step3d::rb;

namespace {

void check(cudaError_t e, const char* what, int line) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("CUDA error at step3d/deform.cu:") + std::to_string(line) + " (" + what +
                             "): " + cudaGetErrorString(e));
}
#define CK(x) check((x), #x, __LINE__)

constexpr int kRowStage = 4;                 // excess before, excess after, side flux after, share total
constexpr int kHistWidth = 1 + 2 * kRowStage;

// The outflow sides: direction, side, stored index of the boundary face.
struct Outs {
  int n;
  int d[6], s[6], b[6];
};

struct Mu1n {
  const double* c[9];  // mu1 n_e on the d-faces: c[3 d + e]
};

struct Dev {
  int step;                 // steps recorded since the last drain
  double e[2][kRowStage];   // the rows of the current step
};

// ---------------------------------------------------------------- kernels

using rbk::F3;
using rbk::G;
using rbk::W3;

__global__ void __launch_bounds__(256) weights(const G g, const F3 mu0, W3 w) {
  const int64_t c = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (c >= g.cells) return;
  int i[3];
  rbk::cell_of(g, c, i);
  for (int d = 0; d < 3; ++d) w[d][c] = __ldg(mu0[d] + c) * rbk::face_w(g, d, i);
}

// bdim.mix of the filled candidate f: mo = (mu0 f + (1 - mu0) b) + sum_e mu1n_e (gp - gm) / (2 h), g = f - b,
// neighbours by the periodic roll (a bounded direction only wraps between ghost layers). Faces where the mixing is
// the identity (mu0 = 1, mu1 n = 0) copy f.
__global__ void __launch_bounds__(256) mix(const G g, const F3 f, const F3 mu0, const Mu1n m1, const F3 b, W3 mo) {
  const int64_t c = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (c >= g.cells) return;
  int i[3];
  rbk::cell_of(g, c, i);
  for (int d = 0; d < 3; ++d) {
    const double fv = __ldg(f[d] + c);
    const double m0 = __ldg(mu0[d] + c);
    const double n0 = __ldg(m1.c[3 * d] + c), n1 = __ldg(m1.c[3 * d + 1] + c), n2 = __ldg(m1.c[3 * d + 2] + c);
    double out = fv;
    if (!(m0 == 1.0 && n0 == 0.0 && n1 == 0.0 && n2 == 0.0)) {
      const double nn[3] = {n0, n1, n2};
      double ddn = 0.0;
      for (int a = 0; a < 3; ++a) {
        int jp[3], jm[3];
        rbk::shift(g, i, a, 1, jp);
        rbk::shift(g, i, a, -1, jm);
        const int64_t p = rbk::index_of(g, jp), q = rbk::index_of(g, jm);
        const double gp = __ldg(f[d] + p) - __ldg(b[d] + p);
        const double gm = __ldg(f[d] + q) - __ldg(b[d] + q);
        ddn = ddn + nn[a] * (gp - gm);
      }
      ddn = ddn / (2.0 * g.h);
      out = (m0 * fv + (1.0 - m0) * __ldg(b[d] + c)) + ddn;
    }
    mo[d][c] = out;
  }
}

// Per block: the sum over the live cells of (D u - sigma) (fluidcraft.ref.boundary.live_excess without the volume), and
// over the outflow faces next to live cells the mu0 shares and the outward flux.
__global__ void __launch_bounds__(256) balance_sums(const G g, const F3 u, const double* __restrict__ sigma,
                                                    const unsigned char* __restrict__ dead, const Outs O, const F3 mu0,
                                                    double* __restrict__ pe, double* __restrict__ pw,
                                                    double* __restrict__ pf) {
  __shared__ double sh[32];
  const int64_t c = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  double e = 0.0, w = 0.0, fl = 0.0;
  if (c < g.cells && !__ldg(dead + c)) {
    int i[3];
    rbk::cell_of(g, c, i);
    double div = 0.0;
    for (int d = 0; d < 3; ++d) {
      int jp[3];
      rbk::shift(g, i, d, 1, jp);
      div = div + (__ldg(u[d] + rbk::index_of(g, jp)) - __ldg(u[d] + c));
    }
    e = div / g.h - __ldg(sigma + c);
    for (int k = 0; k < O.n; ++k) {
      const int d = O.d[k];
      // the interior cell next to the boundary face: the face's own cell (low side) or the one below it (high side)
      const int cell = O.s[k] ? O.b[k] - 1 : O.b[k];
      if (i[d] != cell) continue;
      bool inside = true;
      for (int a = 0; a < 3; ++a)
        if (a != d && g.b[a] && !(i[a] >= g.g[a] && i[a] < g.g[a] + g.m[a])) inside = false;
      if (!inside) continue;
      int fi[3] = {i[0], i[1], i[2]};
      fi[d] = O.b[k];
      const int64_t fc = rbk::index_of(g, fi);
      w = w + __ldg(mu0[d] + fc);
      fl = fl + (O.s[k] ? 1.0 : -1.0) * __ldg(u[d] + fc);
    }
  }
  const double te = rbk::block_sum(e, sh);
  const double tw = rbk::block_sum(w, sh);
  const double tf = rbk::block_sum(fl, sh);
  if (threadIdx.x == 0) {
    pe[blockIdx.x] = te;
    pw[blockIdx.x] = tw;
    pf[blockIdx.x] = tf;
  }
}

// sums = [E, W, F] (cell volume and face area not yet applied); into the stage's row at slot `at` (0: before,
// 1: after); before: also the share total.
__global__ void balance_fold(const double* __restrict__ pe, const double* __restrict__ pw,
                             const double* __restrict__ pf, int nb, double vol, double area, int stage, int at,
                             Dev* dv, double* __restrict__ out) {
  __shared__ double sh[32];
  double s[3] = {0.0, 0.0, 0.0};
  const double* p[3] = {pe, pw, pf};
  for (int q = 0; q < 3; ++q) {
    double a = 0.0;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) a += p[q][b];
    s[q] = rbk::block_sum(a, sh);
  }
  if (threadIdx.x == 0) {
    const double E = vol * s[0], W = area * s[1], F = area * s[2];
    if (at == 0) {
      out[0] = E;
      out[1] = W;
      dv->e[stage][0] = E;
      dv->e[stage][3] = W;
    } else {
      dv->e[stage][1] = E;
      dv->e[stage][2] = F;
    }
  }
}

// u_f -= sign_f E w_f / total on the outflow faces next to live cells (boundary.make_outflow, balance), one thread per
// face of each outflow side.
__global__ void __launch_bounds__(256) balance_shift(const G g, const Outs O, const unsigned char* __restrict__ dead,
                                                     const F3 mu0, const double* __restrict__ sums, W3 u) {
  const int64_t t = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  const int k = blockIdx.y;
  const int d = O.d[k];
  const int p = d == 0 ? 1 : 0, q = d == 2 ? 1 : 2;
  const int64_t np = g.m[p], nq = g.m[q];
  if (t >= np * nq) return;
  int i[3];
  i[d] = O.s[k] ? O.b[k] - 1 : O.b[k];
  i[p] = g.g[p] + static_cast<int>(t / nq);
  i[q] = g.g[q] + static_cast<int>(t % nq);
  if (__ldg(dead + rbk::index_of(g, i))) return;
  int fi[3] = {i[0], i[1], i[2]};
  fi[d] = O.b[k];
  const int64_t fc = rbk::index_of(g, fi);
  const double sign = O.s[k] ? 1.0 : -1.0;
  const double E = sums[0], total = sums[1];
  u[d][fc] = u[d][fc] - sign * E * __ldg(mu0[d] + fc) / total;
}

__global__ void row_end(Dev* dv, double* __restrict__ hist, int cap) {
  double* row = hist + static_cast<int64_t>(dv->step % cap) * kHistWidth;
  row[0] = static_cast<double>(dv->step);
  for (int s = 0; s < 2; ++s)
    for (int j = 0; j < kRowStage; ++j) row[1 + s * kRowStage + j] = dv->e[s][j];
  dv->step += 1;
}

}  // namespace

// ---------------------------------------------------------------- host

struct Deform::Impl {
  FlowConfig fc;
  DeformConfig dc;
  std::unique_ptr<Flow> flow;
  poisson3d::Solver* ps = nullptr;
  G g{};
  Outs outs{};
  int nb = 0;
  int L = 0;
  std::vector<void*> owned;
  struct Buf {
    double* p;
    size_t bytes;
  };
  std::vector<std::pair<std::string, Buf>> bufs;
  double *mo[3] = {}, *pe = nullptr, *pw = nullptr, *pf = nullptr, *sums = nullptr, *hist = nullptr;
  double* gk[poisson3d::kMaxLevels] = {};
  double *ga = nullptr, *gb = nullptr, *dn = nullptr;
  unsigned long long* cl_mx = nullptr;          // M-CL: the level's largest centre
  unsigned char* cl_fl = nullptr;   // M-CL: the dropped cells of a level (the largest level's size)
  Dev* dev = nullptr;
  std::vector<rbk::Pass> passes[poisson3d::kMaxLevels];
  int last_off[poisson3d::kMaxLevels][3] = {};
  std::vector<double> host_hist;
  int pending = 0;
  bool prepared = false;

  double* alloc(size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(n, 2) * sizeof(double)));
    CK(cudaMemset(p, 0, std::max<size_t>(n, 2) * sizeof(double)));
    owned.push_back(p);
    return static_cast<double*>(p);
  }

  double* named(const std::string& n) const {
    for (auto& kv : bufs)
      if (kv.first == n) return kv.second.p;
    return nullptr;
  }

  Impl(const FlowConfig& f, const DeformConfig& d) : fc(f), dc(d) {
    fc.moving = 1;
    fc.sigma = 1;
    fc.outflow_live = 3;
    if (fc.policy != 0) throw std::invalid_argument("Deform: a fixed step (policy 0)");
    if (fc.warm != 0) throw std::invalid_argument("Deform: the reference's warm start (warm 0)");
    if (fc.force != 0) throw std::invalid_argument("Deform: no body force on the fluid");
    if (!(fc.outflow_area > 0.0)) fc.outflow_area = 1.0;  // not read: the module corrects (outflow_live = 3)
    flow = std::make_unique<Flow>(fc);
    ps = flow->poisson();
    for (int e = 0; e < 3; ++e) {
      g.n[e] = fc.n[e];
      g.b[e] = fc.periodic[e] ? 0 : 1;
      g.g[e] = fc.periodic[e] ? 0 : fc.ghost[e];
      g.m[e] = fc.n[e] - 2 * g.g[e];
    }
    g.cells = static_cast<int64_t>(fc.n[0]) * fc.n[1] * fc.n[2];
    g.h = fc.h;
    nb = static_cast<int>((g.cells + 255) / 256);
    for (int e = 0; e < 3; ++e)
      for (int s = 0; s < 2; ++s)
        if (!fc.periodic[e] && fc.side_kind[e][s] == 3) {
          outs.d[outs.n] = e;
          outs.s[outs.n] = s;
          outs.b[outs.n] = g.g[e] + (s ? g.m[e] : 0);
          ++outs.n;
        }
    if (!outs.n) throw std::invalid_argument("Deform: the balance correction needs an outflow side");
    const size_t N = static_cast<size_t>(g.cells);
    auto add = [&](const std::string& n) { bufs.push_back({n, Buf{alloc(N), N * sizeof(double)}}); };
    for (int e = 0; e < 3; ++e) add("mu0_" + std::to_string(e));
    for (int e = 0; e < 3; ++e)
      for (int a = 0; a < 3; ++a) add("mu1n_" + std::to_string(e) + std::to_string(a));
    for (int e = 0; e < 3; ++e) add("body" + std::to_string(e));
    for (int e = 0; e < 3; ++e) mo[e] = alloc(N);
    pe = alloc(nb);
    pw = alloc(nb);
    pf = alloc(nb);
    sums = alloc(4);
    hist = alloc(static_cast<size_t>(std::max(dc.hist_cap, 1)) * kHistWidth);
    void* dp = nullptr;
    CK(cudaMalloc(&dp, sizeof(Dev)));
    CK(cudaMemset(dp, 0, sizeof(Dev)));
    owned.push_back(dp);
    dev = static_cast<Dev*>(dp);
    plan();
    flow->add(std::make_shared<Mod>(this));
  }

  ~Impl() {
    flow.reset();
    for (void* p : owned) cudaFree(p);
  }

  // The Galerkin passes of every coarse level (multigrid.galerkin) and their scratch; as Rigid::Impl::plan.
  void plan() {
    const poisson3d::Config& pc = fc.poisson;
    L = pc.levels;
    size_t need = 1;
    for (int k = 1; k < L; ++k) {
      int offs[3], dims[3], halved = 0;
      for (int d = 0; d < 3; ++d) {
        offs[d] = k == 1 ? 3 : 5;
        dims[d] = pc.lshape[k - 1][d];
        halved += pc.coarsen[k - 1][d] ? 1 : 0;
        if (pc.coarsen[k - 1][d] && pc.lshape[k][d] * 2 != pc.lshape[k - 1][d])
          throw std::invalid_argument("Deform: a coarsened direction must halve");
        if (!pc.coarsen[k - 1][d] && pc.lshape[k][d] != pc.lshape[k - 1][d])
          throw std::invalid_argument("Deform: level shapes and coarsening flags differ");
        if (pc.wwidth[k][d] != pc.lshape[k][d] || pc.wstart[k][d] != 0)
          throw std::invalid_argument("Deform: the coarse levels must be stored whole (bounded hierarchy)");
      }
      if (!halved) throw std::invalid_argument("Deform: a coarse level without a halved direction");
      int done = 0;
      passes[k].clear();
      for (int ax = 0; ax < 3; ++ax) {
        if (!pc.coarsen[k - 1][ax]) continue;
        rbk::Pass p{};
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
      gk[k] = alloc(static_cast<size_t>(rbk::kSt) * lev_cells(k));
    }
    ga = alloc(need);
    gb = alloc(need);
    const size_t nc = lev_cells(L - 1);
    if (nc > 4096) throw std::invalid_argument("Deform: the coarsest level is too large for the dense inverse");
    dn = alloc(3 * nc * nc + 4 * nc);
    cl_mx = reinterpret_cast<unsigned long long*>(alloc(1));
    cl_fl = reinterpret_cast<unsigned char*>(alloc((lev_cells(1) + 7) / 8));
  }

  size_t lev_cells(int k) const {
    const int* s = fc.poisson.lshape[k];
    return static_cast<size_t>(s[0]) * s[1] * s[2];
  }

  F3 f3(const std::string& p) const {
    return F3{static_cast<const double*>(flow->device(p + "0")), static_cast<const double*>(flow->device(p + "1")),
              static_cast<const double*>(flow->device(p + "2"))};
  }
  W3 w3(const std::string& p) const {
    return W3{static_cast<double*>(flow->device(p + "0")), static_cast<double*>(flow->device(p + "1")),
              static_cast<double*>(flow->device(p + "2"))};
  }
  F3 mine(const std::string& p) const { return F3{named(p + "0"), named(p + "1"), named(p + "2")}; }
  Mu1n mu1n() const {
    Mu1n m{};
    for (int d = 0; d < 3; ++d)
      for (int a = 0; a < 3; ++a) m.c[3 * d + a] = named("mu1n_" + std::to_string(d) + std::to_string(a));
    return m;
  }
  W3 pw3() const {
    return W3{static_cast<double*>(ps->device("w0")), static_cast<double*>(ps->device("w1")),
              static_cast<double*>(ps->device("w2"))};
  }

  struct Mod final : Module {
    Impl* im;
    explicit Mod(Impl* i) : im(i) {}
    const char* name() const override { return "deform"; }
    void record(const Point& p, Recorder& r) override { im->record(p, r); }
  };

  // The stage's Poisson weights and hierarchy (Rigid::Impl::record_geometry without the body's own geometry).
  void record_geometry(Recorder& r) {
    const G Gg = g;
    const unsigned nbc = static_cast<unsigned>(nb);
    const W3 W = pw3();
    const F3 M0{named("mu0_0"), named("mu0_1"), named("mu0_2")};
    r.launch("weights", 0.0, [=](cudaStream_t st) { weights<<<nbc, 256, 0, st>>>(Gg, M0, W); });
    poisson3d::Solver* pss = ps;
    r.launch("refresh_weights", 0.0, [=](cudaStream_t st) { pss->refresh_weights(st); });
    const F3 WF{W.c0, W.c1, W.c2};
    const bool f32 = ps->cycle_f32() != 0;
    for (int k = 1; k < L; ++k) {
      const double* src = k == 1 ? nullptr : gk[k - 1];
      for (size_t q = 0; q < passes[k].size(); ++q) {
        const rbk::Pass P = passes[k][q];
        double* dst = q % 2 == 0 ? ga : gb;
        const int64_t total = static_cast<int64_t>(P.no[0]) * P.no[1] * P.no[2] * P.go[0] * P.go[1] * P.go[2];
        const unsigned gp = static_cast<unsigned>((total + 255) / 256);
        const double* in = src;
        r.launch("gal_pass", 0.0, [=](cudaStream_t st) { rbk::gal_pass<<<gp, 256, 0, st>>>(P, WF, in, dst); });
        src = dst;
      }
      const int64_t cells = static_cast<int64_t>(lev_cells(k));
      const int n0 = last_off[k][0], n1 = last_off[k][1], n2 = last_off[k][2];
      double* out = gk[k];
      const double* in = src;
      const unsigned gpad = static_cast<unsigned>((cells * rbk::kSt + 255) / 256);
      r.launch("pad", 0.0, [=](cudaStream_t st) { rbk::pad<<<gpad, 256, 0, st>>>(cells, n0, n1, n2, in, out); });
      {  // M-CL: drop the cells whose centre is below kCoarseLiveTau of the level's largest
        const int* ls = fc.poisson.lshape[k];
        const int l0 = ls[0], l1 = ls[1], l2 = ls[2];
        unsigned long long* mx = cl_mx;
        unsigned char* fl = cl_fl;
        const unsigned gcl = static_cast<unsigned>((cells + 255) / 256);
        const unsigned gmx = static_cast<unsigned>(std::min<int64_t>((cells + 255) / 256, 1024));
        r.launch("cl_max0", 0.0, [=](cudaStream_t st) { rbk::cl_max0<<<1, 1, 0, st>>>(mx); });
        r.launch("cl_max", 0.0, [=](cudaStream_t st) { rbk::cl_max<<<gmx, 256, 0, st>>>(cells, out, mx); });
        r.launch("cl_flag", 0.0, [=](cudaStream_t st) { rbk::cl_flag<<<gcl, 256, 0, st>>>(cells, out, mx, fl); });
        r.launch("cl_mask", 0.0,
                 [=](cudaStream_t st) { rbk::cl_mask<<<gcl, 256, 0, st>>>(cells, l0, l1, l2, fl, out); });
      }
      if (k < L - 1) {
        const std::string K = std::to_string(k);
        const unsigned gf = static_cast<unsigned>((cells + 255) / 256);
        if (f32) {
          float *o = static_cast<float*>(ps->device("coef" + K)), *dg = static_cast<float*>(ps->device("diag" + K)),
                *lv = static_cast<float*>(ps->device("live" + K));
          r.launch("level_finish", 0.0,
                   [=](cudaStream_t st) { rbk::level_finish<float><<<gf, 256, 0, st>>>(cells, out, o, dg, lv); });
        } else {
          double *o = static_cast<double*>(ps->device("coef" + K)), *dg = static_cast<double*>(ps->device("diag" + K)),
                 *lv = static_cast<double*>(ps->device("live" + K));
          r.launch("level_finish", 0.0,
                   [=](cudaStream_t st) { rbk::level_finish<double><<<gf, 256, 0, st>>>(cells, out, o, dg, lv); });
        }
      }
    }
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
        rbk::coarsest_dense<float><<<1, 1024, 0, st>>>(s0, s1, s2, coef, a, gg, mm, nr, d0, l, mk, inv, nul);
      });
    } else {
      double* inv = static_cast<double*>(ps->device("inv"));
      double* nul = static_cast<double*>(ps->device("null"));
      r.launch("coarsest_dense", 0.0, [=](cudaStream_t st) {
        rbk::coarsest_dense<double><<<1, 1024, 0, st>>>(s0, s1, s2, coef, a, gg, mm, nr, d0, l, mk, inv, nul);
      });
    }
  }

  void record_balance(Recorder& r, int k, int at) {
    const G Gg = g;
    const Outs O = outs;
    const F3 U = f3("f");
    const double* sig = static_cast<const double*>(flow->device("sigma"));
    const unsigned char* dead = static_cast<const unsigned char*>(ps->device("dead"));
    const F3 M0 = mine("mu0_");
    double *a = pe, *b = pw, *c = pf, *s = sums;
    Dev* dv = dev;
    const int NB = nb;
    const unsigned nbc = static_cast<unsigned>(nb);
    const double vol = g.h * g.h * g.h, area = g.h * g.h;
    const std::string tag = std::string(at ? "_after" : "_sums") + std::to_string(k + 1);
    r.launch("balance" + tag, 0.0, [=](cudaStream_t st) {
      balance_sums<<<nbc, 256, 0, st>>>(Gg, U, sig, dead, O, M0, a, b, c);
      balance_fold<<<1, 256, 0, st>>>(a, b, c, NB, vol, area, k, at, dv, s);
    });
  }

  void record(const Point& p, Recorder& r) {
    if (p.slot == Slot::PostStep) {
      Dev* dv = dev;
      double* hs = hist;
      const int cap = std::max(dc.hist_cap, 1);
      r.launch("row_end", 0.0, [=](cudaStream_t st) { row_end<<<1, 1, 0, st>>>(dv, hs, cap); });
      return;
    }
    if (p.slot != Slot::Flow) return;
    const int k = p.stage;
    const G Gg = g;
    const unsigned nbc = static_cast<unsigned>(nb);
    switch (p.sub) {
      case Sub::PreStage:
        if (k == 0) record_geometry(r);  // one geometry per step (fluidcraft.ref.prescribed_deforming)
        break;
      case Sub::Immerse: {
        const F3 F = f3("f"), M0 = mine("mu0_"), B = mine("body");
        const Mu1n M1 = mu1n();
        const W3 M{mo[0], mo[1], mo[2]};
        r.launch(k ? "mix2" : "mix1", 0.0,
                 [=](cudaStream_t st) { mix<<<nbc, 256, 0, st>>>(Gg, F, M0, M1, B, M); });
        const W3 Fo = w3("f");
        const size_t fb = static_cast<size_t>(g.cells) * sizeof(double);
        r.launch("copy_mixed", 0.0, [=](cudaStream_t st) {
          CK(cudaMemcpyAsync(Fo.c0, M.c0, fb, cudaMemcpyDeviceToDevice, st));
          CK(cudaMemcpyAsync(Fo.c1, M.c1, fb, cudaMemcpyDeviceToDevice, st));
          CK(cudaMemcpyAsync(Fo.c2, M.c2, fb, cudaMemcpyDeviceToDevice, st));
        });
        flow->record_fill(r, k ? "refill2" : "refill1", "f", 1);
        if (k == 1) flow->record_average(r, "v", "f");
        break;
      }
      case Sub::Compat: {
        record_balance(r, k, 0);
        const Outs O = outs;
        const unsigned char* dead = static_cast<const unsigned char*>(ps->device("dead"));
        const F3 M0 = mine("mu0_");
        const double* s = sums;
        const W3 U = w3("f");
        int64_t most = 1;
        for (int q = 0; q < outs.n; ++q) {
          const int d = outs.d[q];
          const int a = d == 0 ? 1 : 0, b = d == 2 ? 1 : 2;
          most = std::max<int64_t>(most, static_cast<int64_t>(g.m[a]) * g.m[b]);
        }
        const dim3 gs(static_cast<unsigned>((most + 255) / 256), static_cast<unsigned>(outs.n));
        r.launch(k ? "balance2" : "balance1", 0.0,
                 [=](cudaStream_t st) { balance_shift<<<gs, 256, 0, st>>>(Gg, O, dead, M0, s, U); });
        record_balance(r, k, 1);
        break;
      }
      default:
        break;
    }
  }

  void drain() {
    if (!pending) return;
    const int cap = std::max(dc.hist_cap, 1);
    Dev h{};
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&h, dev, sizeof(Dev), cudaMemcpyDeviceToHost));
    std::vector<double> all(static_cast<size_t>(cap) * kHistWidth);
    CK(cudaMemcpy(all.data(), hist, all.size() * sizeof(double), cudaMemcpyDeviceToHost));
    const int n = std::min(pending, cap);
    for (int j = h.step - n; j < h.step; ++j) {
      const double* row = all.data() + static_cast<size_t>(j % cap) * kHistWidth;
      host_hist.insert(host_hist.end(), row, row + kHistWidth);
    }
    pending = 0;
  }
};

Deform::Deform(const FlowConfig& fc, const DeformConfig& dc) : im(std::make_unique<Impl>(fc, dc)) {}
Deform::~Deform() = default;

Flow& Deform::flow() { return *im->flow; }

void Deform::prepare() {
  im->flow->prepare();
  im->prepared = true;
}

void Deform::set(const std::string& name, const void* host, size_t bytes, int elem) {
  for (auto& kv : im->bufs)
    if (kv.first == name) {
      if (kv.second.bytes != bytes || elem != 8) throw std::invalid_argument(name + ": cell-sized float64 expected");
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(kv.second.p, host, bytes, cudaMemcpyHostToDevice));
      return;
    }
  im->flow->set(name, host, bytes, elem);
}

void Deform::set_device(const std::string& name, const void* src, size_t bytes) {
  void* dst = im->named(name);
  size_t want = 0;
  for (auto& kv : im->bufs)
    if (kv.first == name) want = kv.second.bytes;
  if (!dst) {
    dst = im->flow->device(name);
    want = static_cast<size_t>(im->g.cells) * sizeof(double);
  }
  if (bytes != want) throw std::invalid_argument(name + ": cell-sized float64 expected");
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice));
  CK(cudaDeviceSynchronize());
}

void Deform::get(const std::string& name, void* host, size_t bytes) const {
  for (auto& kv : im->bufs)
    if (kv.first == name) {
      if (kv.second.bytes != bytes) throw std::invalid_argument(name + ": size mismatch");
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(host, kv.second.p, bytes, cudaMemcpyDeviceToHost));
      return;
    }
  im->flow->get(name, host, bytes);
}

void Deform::advance(int nsteps) {
  if (!im->prepared) throw std::logic_error("Deform: prepare() first");
  const int cap = std::max(im->dc.hist_cap, 1);
  for (int i = 0; i < nsteps; ++i) {
    im->flow->advance(1);
    if (++im->pending == cap) im->drain();
  }
  im->flow->synchronize();
}

std::vector<double> Deform::history(int n) {
  im->drain();
  const int rows = static_cast<int>(im->host_hist.size() / kHistWidth);
  n = std::min(n, rows);
  return std::vector<double>(im->host_hist.end() - static_cast<ptrdiff_t>(n) * kHistWidth, im->host_hist.end());
}

int Deform::history_width() const { return kHistWidth; }
std::vector<std::string> Deform::recipe() const { return im->flow->recipe(); }

std::string Deform::describe() const {
  std::ostringstream o;
  o << "step3d deform: outflow sides=" << im->outs.n << " levels=" << im->L << "\n" << im->flow->describe();
  return o.str();
}

}  // namespace fluidcraft::step3d
