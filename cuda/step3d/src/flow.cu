// The flow of the 3D core (include/fluidcraft/step3d/flow.h): the
// buffers of the two buffer modes, the modules of the step,
// the step recipe on the driver of recipe.h, the host loops, timing.
//
// The modules record these launches, in this order (the periodic configuration; bounded directions add their
// sides):
//
//   pre-step              time          dt (adaptive), warm_coef (extrapolated warm start)
//   flow k candidate      momentum      predict<k> (or predict_cg<k>: fused with the CG start)
//   flow k immerse        immersion     band_mix<k> (staged buffers: the candidate copied first)
//   flow k elliptic start projection    cg_init (not after predict_cg)
//   flow k elliptic solve projection    the CG solve of poisson3d (driver)
//   flow k project        projection    project<k == 2>
//   flow 2 post-stage     projection    staged buffers: u2, phi2 into the state
//   post-step             time          step_end
//
// The fill, compat, couple and pre-stage points and the scalar slots are empty in this configuration
// (all periodic, fixed body, no scalar).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "fluidcraft/step3d/flow.h"
#include "fluidcraft/step3d/bounded.cuh"  // and flow.cuh
#include "fluidcraft/step3d/recipe.h"

namespace fluidcraft::step3d {

namespace {

void check(cudaError_t e, const char* what, int line) {
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error at step3d/flow.cu:") + std::to_string(line) + " (" + what +
                             "): " + cudaGetErrorString(e));
  }
}
#define CK(x) check((x), #x, __LINE__)

struct Buf {
  void* p = nullptr;
  size_t bytes = 0;
  int elem = 0;
};

// The buffer names of one flow stage: the candidate (unmixed predictor), the mixed field the
// projection reads, the projected velocity (three-component prefixes: "<prefix>0..2") and the
// potential the solve iterates on.
struct StageNames {
  std::string cand, mixed, out, phi;
};

// What the modules share. The modules read it when they record (after prepare()).
struct FlowState {
  FlowConfig c;
  std::unique_ptr<poisson3d::Solver> ps;
  cudaStream_t s = nullptr, s2 = nullptr;
  std::map<std::string, Buf> bufs;
  Geo geo{};
  Weights wts{};
  Band band{};
  int64_t cells = 0;
  int nparts = 0;
  dim3 grid3, block3;
  double* part_bb = nullptr;
  double* part_rr = nullptr;
  double* part_max = nullptr;
  // FlowConfig::part (MG3a, MG3b): the folds run over nfold partial sums, the kernels write theirs at part_off (without part:
  // nfold = nparts, part_off = 0, so every pointer below is the array itself)
  int nfold = 0, part_off = 0;
  double* w_bb() const { return part_bb + part_off; }
  double* w_rr() const { return part_rr + part_off; }
  double* w_max() const { return part_max + part_off; }
  double* res = nullptr;  // [6]: per solve iterations, r.r, b.b
  TimeState* ts = nullptr;
  Hist hist{};
  StageNames stage[2];
  // bounded directions (C2)
  bool bounded = false;
  Bounds bnd{};
  SideList sides{};           // every bounded side, in the reference's order (direction 0, 1, 2; low, high)
  int64_t outflow_faces = 0;  // faces of the outflow sides (the correction's threads)
  double* part_side = nullptr;
  // FlowConfig::side_slab (MG3c): per side, one partial sum per global axis-0 chunk; this flow writes chunk0 ..
  double* part_slab = nullptr;
  int slab_chunks = 0, slab_chunk0 = 0;
  // FlowConfig::force_slab (MG3d2): the global axis-0 chunks and this flow's first one
  int force_chunks = 0, force_chunk0 = 0;

  bool staged() const { return c.buffers != 0; }
  bool has_outflow() const { return outflow_faces > 0; }
  // the force sums of a fixed body (C3b)
  ForceSums forces_of() const {
    ForceSums S{};
    S.own = ptr<unsigned char>("force_own");
    S.nb_band = static_cast<int>((std::max(c.band_count, 1) + 255) / 256);
    int64_t tot = 1;
    for (int d = 0; d < 3; ++d) {
      S.box_lo[d] = c.force_box[d][0];
      S.box_n[d] = c.force_box[d][1];
      tot *= c.force_box[d][1];
      S.w[d] = ptr("force_w" + std::to_string(d));
    }
    S.nb_box = static_cast<int>((tot + 255) / 256);
    S.stride = std::max(S.nb_band, S.nb_box);
    if (c.force_slab) {  // MG3d2: one partial sum per global axis-0 chunk, for both kinds
      S.nb_band = S.nb_box = S.stride = force_chunks;
    }
    S.part = ptr("force_part");
    S.hist = ptr("force_hist");
    S.cap = std::max(c.hist_cap, 1);
    return S;
  }
  bool any_profiles() const {
    for (int d = 0; d < 3; ++d)
      for (int s = 0; s < 2; ++s)
        if (c.side_profiles[d][s]) return true;
    return false;
  }
  // the body force of stage k (C4)
  Accel accel(int k) const {
    Accel A{};
    for (int m = 0; m < 3; ++m) {
      A.c[m] = c.force == 1 ? c.force_c[m] : 0.0;
      A.f[m] = c.force == 2 ? ptr("force" + std::to_string(k + 1) + "_" + std::to_string(m)) : nullptr;
    }
    return A;
  }

  // The fill of direction d with the factor at the step's start (which = 0) or end (1).
  FillDir fill_of(int d, int which) const {
    FillDir F{};
    F.d = d;
    F.g = bnd.g[d];
    F.m = bnd.m[d];
    for (int s = 0; s < 2; ++s) {
      F.kind[s] = c.side_kind[d][s];
      F.backflow[s] = c.side_backflow[d][s];
      F.nprof[s] = c.side_profiles[d][s];
      for (int e = 0; e < 3; ++e)
        F.val[s][e] = ptr("side_d" + std::to_string(d) + "_s" + std::to_string(s) + "_c" + std::to_string(e));
    }
    F.scaled = c.factor == 1 || (c.factor == 3 && !any_profiles());
    F.kf = std::max(c.factor_k, 1);
    F.pz = bnd;  // FlowConfig::part (MG3c): direction 0's layers are global
    F.factors = c.factor ? ptr("factors") : nullptr;
    F.cap = c.factor == 3 ? 1 : std::max(c.factor_cap, 1);
    F.which = which;
    return F;
  }
  unsigned fill_blocks(int d) const {
    const int n[3] = {c.n[0], c.n[1], c.n[2]};
    const int64_t pc = static_cast<int64_t>(n[d == 0 ? 1 : 0]) * n[d == 2 ? 1 : 2];
    return static_cast<unsigned>((pc * (2 * bnd.g[d] + 1) + 255) / 256);
  }
  double fill_bytes(int d) const {
    const int n[3] = {c.n[0], c.n[1], c.n[2]};
    const double pc = static_cast<double>(n[d == 0 ? 1 : 0]) * n[d == 2 ? 1 : 2];
    return pc * (2 * bnd.g[d] + 1) * 3 * 16.0;
  }
  // without a body the predictor and the CG start may be one kernel (production buffers only)
  bool fused() const { return c.fuse && !band.count && !wts.w0; }

  template <typename P = double>
  P* ptr(const std::string& name) const {
    auto it = bufs.find(name);
    if (it == bufs.end()) throw std::invalid_argument("no buffer " + name);
    return static_cast<P*>(it->second.p);
  }
  In3 in3(const std::string& p) const { return In3{ptr(p + "0"), ptr(p + "1"), ptr(p + "2")}; }
  Out3 out3(const std::string& p) const { return Out3{ptr(p + "0"), ptr(p + "1"), ptr(p + "2")}; }
  double field_bytes(double per_cell) const { return per_cell * static_cast<double>(cells); }
  double* r_cg() const { return static_cast<double*>(ps->device("r")); }
};

bool at(const Point& p, Sub sub) { return p.slot == Slot::Flow && p.sub == sub; }

// ---------------------------------------------------------------- modules

// The launches of the boundary module on a named field (also the component checks of Flow).
void record_fill(const FlowState& f, Recorder& r, const std::string& name, const std::string& field, int which) {
  const Geo g = f.geo;
  const Out3 u = f.out3(field);
  TimeState* tsp = f.ts;
  for (int d = 0; d < 3; ++d) {
    if (!f.bnd.b[d]) continue;
    const FillDir F = f.fill_of(d, which);
    const unsigned nb = f.fill_blocks(d);
    r.launch(name + "_d" + std::to_string(d), f.fill_bytes(d),
             [=](cudaStream_t st) { fill_dir<<<nb, 256, 0, st>>>(g, F, u, tsp); });
  }
}

void record_correct(const FlowState& f, Recorder& r, const std::string& name, const std::string& field) {
  if (!f.has_outflow() || f.c.outflow_live == 3) return;  // 3: a module corrects (deform.h)
  const Geo g = f.geo;
  const Bounds B = f.bnd;
  const SideList S = f.sides;
  const In3 a = f.in3(field);
  const Out3 b = f.out3(field);
  const unsigned char* dead = f.c.outflow_live ? f.wts.dead : nullptr;
  double* part = f.part_side;
  const double area = f.c.h * f.c.h, total = f.c.outflow_area;
  const unsigned nb = static_cast<unsigned>((f.outflow_faces + 255) / 256);
  OutWeights W{};
  if (f.c.outflow_live == 2)
    for (int k = 0; k < S.n; ++k)
      if (B.out[S.d[k]][S.s[k]]) W.w[k] = f.ptr("outw_d" + std::to_string(S.d[k]) + "_s" + std::to_string(S.s[k]));
  if (f.c.outflow_regions > 1) {  // every region of the live cells balanced on its own
    RegionPlanes R{};
    for (int k = 0; k < S.n; ++k)
      R.r[k] = f.ptr<int>("outr_d" + std::to_string(S.d[k]) + "_s" + std::to_string(S.s[k]));
    const int nreg = f.c.outflow_regions;
    const double* tot = f.ptr("outr_total");
    const dim3 grid(S.n, nreg);
    r.launch(name + "_sums", 0.0,
             [=](cudaStream_t st) { side_sums_regions<<<grid, 1024, 0, st>>>(g, B, S, a, R, nreg, part); });
    r.launch(name, 0.0, [=](cudaStream_t st) {
      correct_outflow_regions<<<nb, 256, 0, st>>>(g, B, S, part, area, tot, R, nreg, W, b);
    });
    return;
  }
  if (f.c.side_slab) {  // MG3c: the sums by axis-0 chunks, then folded per side (the FlowGroup gathers between)
    double* ps = f.part_slab;
    const int nch = f.slab_chunks, c0 = f.slab_chunk0;
    const dim3 grid(S.n, f.grid3.z);
    r.launch(name + "_slab", 0.0,
             [=](cudaStream_t st) { side_sums_slab<<<grid, 256, 0, st>>>(g, B, S, a, dead, ps, nch, c0); });
    r.launch(name + "_fold", 0.0, [=](cudaStream_t st) { side_fold<<<S.n, 256, 0, st>>>(ps, nch, part); });
  } else {
    r.launch(name + "_sums", 0.0, [=](cudaStream_t st) { side_sums<<<S.n, 1024, 0, st>>>(g, B, S, a, dead, part); });
  }
  r.launch(name, 0.0, [=](cudaStream_t st) {
    correct_outflow<<<nb, 256, 0, st>>>(g, B, S, part, area, total, dead, W, b);
  });
}

// The domain boundaries (fluidcraft.ref.boundary): the state filled with the factor at t (pre-step); the candidate
// filled with the factor at t + dt (fill); the outflow correction of the mixed field (compat); each stage's
// projected velocity filled at t + dt (post-stage: the second-stage right-hand side reads the filled u1, the
// state is fill(u2)).
class BoundaryModule final : public Module {
 public:
  explicit BoundaryModule(const FlowState& f) : f_(f) {}
  const char* name() const override { return "boundary"; }
  void record(const Point& p, Recorder& r) override {
    if (p.slot == Slot::PreStep) {
      if (f_.c.factor == 3) {  // the factors of this step from the table, after dt (the time module came first)
        const TimeState* tsp = f_.ts;
        const double* kn = f_.ptr("factor_knots");
        const double* va = f_.ptr("factor_values");
        double* fa = f_.ptr("factors");
        const int n = f_.c.factor_nk, K = std::max(f_.c.factor_k, 1);
        r.launch("factor", 0.0, [=](cudaStream_t st) { factor_interp<<<1, 32, 0, st>>>(tsp, kn, va, n, K, fa); });
      }
      record_fill(f_, r, "fill_state", "u", 0);
    } else if (at(p, Sub::Fill)) {
      record_fill(f_, r, p.stage ? "fill_cand2" : "fill_cand1", f_.stage[p.stage].cand, 1);
    } else if (at(p, Sub::Compat)) {
      record_correct(f_, r, p.stage ? "outflow2" : "outflow1", f_.stage[p.stage].mixed);
    } else if (at(p, Sub::PostStage)) {
      record_fill(f_, r, p.stage ? "fill_u2" : "fill_u1", f_.stage[p.stage].out, 1);
      if (p.stage == 1 && f_.c.policy == 1) {  // the outflow maximum of the filled state, interior cells only
        const Geo g = f_.geo;
        const Bounds B = f_.bnd;
        const In3 u = f_.in3(f_.stage[1].out);
        double* pm = f_.w_max();
        const dim3 gr = f_.grid3, bl = f_.block3;
        r.launch("outflow_b", f_.field_bytes(48),
                 [=](cudaStream_t st) { outflow_b<<<gr, bl, 0, st>>>(g, B, u, pm); });
      }
    }
  }

 private:
  const FlowState& f_;
};

// The time step (adaptive), the coefficients of the extrapolated warm start, the end of the step.
class TimeModule final : public Module {
 public:
  explicit TimeModule(const FlowState& f) : f_(f) {}
  const char* name() const override { return "time"; }
  void record(const Point& p, Recorder& r) override {
    TimeState* tsp = f_.ts;
    if (p.slot == Slot::PreStep) {
      if (f_.c.policy == 1) {
        const double* pm = f_.part_max;
        const int np = f_.nfold;
        const double coef = f_.c.coef, h = f_.c.h, nu = f_.c.nu;
        r.launch("dt", 8.0 * np, [=](cudaStream_t st) { dt_adaptive<<<1, 256, 0, st>>>(pm, np, coef, h, nu, tsp); });
      }
      if (f_.c.warm) r.launch("warm_coef", 0.0, [=](cudaStream_t st) { warm_coef<<<1, 32, 0, st>>>(tsp); });
    } else if (p.slot == Slot::PostStep) {
      double* rs = f_.res;
      const Hist hs = f_.hist;
      r.launch("step_end", 0.0, [=](cudaStream_t st) { step_end<<<1, 32, 0, st>>>(tsp, rs, hs); });
    }
  }

 private:
  const FlowState& f_;
};

// The candidate of each stage: f = u + dt R(u) (stage 1), (u1 + u + dt R(u1)) / 2 (stage 2); fused
// with the CG start when there is no body.
class MomentumModule final : public Module {
 public:
  explicit MomentumModule(const FlowState& f) : f_(f) {}
  const char* name() const override { return "momentum"; }
  void record(const Point& p, Recorder& r) override {
    if (!at(p, Sub::Candidate)) return;
    const Geo g = f_.geo;
    const dim3 gr = f_.grid3, bl = f_.block3;
    TimeState* tsp = f_.ts;
    const In3 U = f_.in3("u");
    const In3 adv = p.stage == 0 ? U : f_.in3(f_.stage[0].out);
    const Out3 out = f_.out3(f_.stage[p.stage].cand);
    if (f_.fused()) {
      const dim3 blf(BX, BYF, 1);
      const int wm = f_.c.warm;
      double* xd = f_.ptr(f_.stage[p.stage].phi);
      double* rr = f_.r_cg();
      double* pbb = f_.w_bb();
      double* prr = f_.w_rr();
      if (p.stage == 0) {
        double* xs = f_.ptr("x2");
        r.launch("predict_cg1", f_.field_bytes(72), [=](cudaStream_t st) {
          if (wm) predict_cg<1, 1><<<gr, blf, 0, st>>>(g, U, U, out, tsp, xs, nullptr, 2.0, xd, rr, pbb, prr);
          else predict_cg<1, 0><<<gr, blf, 0, st>>>(g, U, U, out, tsp, xs, nullptr, 2.0, xd, rr, pbb, prr);
        });
      } else {
        double* xs = f_.ptr(f_.stage[0].phi);
        double* x1p = wm ? f_.ptr("x1p") : nullptr;
        r.launch("predict_cg2", f_.field_bytes(wm ? 104 : 96), [=](cudaStream_t st) {
          if (wm) predict_cg<2, 1><<<gr, blf, 0, st>>>(g, adv, U, out, tsp, xs, x1p, 0.5, xd, rr, pbb, prr);
          else predict_cg<2, 0><<<gr, blf, 0, st>>>(g, adv, U, out, tsp, xs, nullptr, 0.5, xd, rr, pbb, prr);
        });
      }
      return;
    }
    const bool fo = f_.c.force != 0;
    const Accel A = f_.accel(p.stage);
    if (f_.bounded) {
      const Bounds B = f_.bnd;
      if (p.stage == 0)
        r.launch("predict1", f_.field_bytes(48), [=](cudaStream_t st) {
          if (fo) predict_b<1, false, true, true><<<gr, bl, 0, st>>>(g, B, U, U, out, tsp, A);
          else predict_b<1><<<gr, bl, 0, st>>>(g, B, U, U, out, tsp);
        });
      // C3, V1: the candidate unaveraged; the immersion mixes it and averages. MG3d: a partition of a flow with a body
      // takes this path also when none of the band's faces is its own (the immersion's average2 is recorded there too)
      else if (f_.band.count || f_.c.moving || (f_.c.part && f_.c.body))
        r.launch("predict2", f_.field_bytes(64), [=](cudaStream_t st) {
          if (fo) predict_b<2, false, false, true><<<gr, bl, 0, st>>>(g, B, adv, U, out, tsp, A);
          else predict_b<2, false, false><<<gr, bl, 0, st>>>(g, B, adv, U, out, tsp);
        });
      else
        r.launch("predict2", f_.field_bytes(72), [=](cudaStream_t st) {
          if (fo) predict_b<2, false, true, true><<<gr, bl, 0, st>>>(g, B, adv, U, out, tsp, A);
          else predict_b<2><<<gr, bl, 0, st>>>(g, B, adv, U, out, tsp);
        });
      return;
    }
    if (fo) {
      if (p.stage == 0)
        r.launch("predict1", f_.field_bytes(48),
                 [=](cudaStream_t st) { predict<1, true><<<gr, bl, 0, st>>>(g, U, U, out, tsp, A); });
      else
        r.launch("predict2", f_.field_bytes(72),
                 [=](cudaStream_t st) { predict<2, true><<<gr, bl, 0, st>>>(g, adv, U, out, tsp, A); });
      return;
    }
    if (p.stage == 0)
      r.launch("predict1", f_.field_bytes(48), [=](cudaStream_t st) { predict<1><<<gr, bl, 0, st>>>(g, U, U, out, tsp); });
    else
      r.launch("predict2", f_.field_bytes(72), [=](cudaStream_t st) { predict<2><<<gr, bl, 0, st>>>(g, adv, U, out, tsp); });
  }

 private:
  const FlowState& f_;
};

// BDIM mixing on the band of a fixed body (bdim.mix where it is not the identity; stage 2 averages
// with u1). The staged buffers copy the candidate into the mixed field first.
class ImmersionModule final : public Module {
 public:
  explicit ImmersionModule(const FlowState& f) : f_(f) {}
  const char* name() const override { return "immersion"; }
  void record(const Point& p, Recorder& r) override {
    if (!at(p, Sub::Immerse)) return;
    const StageNames& sn = f_.stage[p.stage];
    if (f_.staged()) {
      const In3 a = f_.in3(sn.cand);
      const Out3 b = f_.out3(sn.mixed);
      const size_t fb = static_cast<size_t>(f_.cells) * sizeof(double);
      r.launch(p.stage ? "copy_mixed2" : "copy_mixed1", f_.field_bytes(48), [=](cudaStream_t st) {
        CK(cudaMemcpyAsync(b.c0, a.c0, fb, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(b.c1, a.c1, fb, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(b.c2, a.c2, fb, cudaMemcpyDeviceToDevice, st));
      });
    }
    const Band bd = f_.band;
    // FlowConfig::part with a body (MG3d): every partition records the band's launches, also with no face of its
    // own (one block that returns at once), so that the partitions record the same launches
    const bool part_body = f_.c.part && f_.c.body;
    if (!bd.count && !part_body) return;
    const Geo g = f_.geo;
    TimeState* tsp = f_.ts;
    const In3 U = f_.in3("u");
    const In3 adv = p.stage == 0 ? U : f_.in3(f_.stage[0].out);
    const Out3 out = f_.out3(sn.mixed);
    const unsigned nb = std::max(static_cast<unsigned>((bd.count + 255) / 256), part_body ? 1u : 0u);
    if (f_.bounded) {
      // C3: mix the filled candidate (the mixed field holds it), through band_out; stage 2 averages with u1
      const In3 F = f_.in3(sn.mixed);
      double* bo = f_.ptr("band_out");
      const dim3 gr = f_.grid3, bl = f_.block3;
      r.launch(p.stage ? "band2" : "band1", 0.0,
               [=](cudaStream_t st) { band_mix_b<<<nb, 256, 0, st>>>(g, bd, F, bo); });
      if (f_.c.forces) {  // the momentum-exchange sums of the stage (mixed - f before the copy)
        const ForceSums S = f_.forces_of();
        const int k = p.stage;
        if (f_.c.force_slab) {  // MG3d2: by axis-0 chunks (the band ordered by chunk)
          const int* co = f_.ptr<int>("band_chunk");
          const int c0 = f_.force_chunk0;
          const unsigned nch = f_.grid3.z;
          r.launch(k ? "force_band2" : "force_band1", 0.0, [=](cudaStream_t st) {
            if (k) force_band_slab<2><<<nch, 256, 0, st>>>(bd, bo, F, adv, S, co, c0);
            else force_band_slab<1><<<nch, 256, 0, st>>>(bd, bo, F, adv, S, co, c0);
          });
        } else
        r.launch(k ? "force_band2" : "force_band1", 0.0, [=](cudaStream_t st) {
          if (k) force_band<2><<<S.nb_band, 256, 0, st>>>(bd, bo, F, adv, S);
          else force_band<1><<<S.nb_band, 256, 0, st>>>(bd, bo, F, adv, S);
        });
      }
      // prescribed = "kept": the mixed candidate is filled once more (the prescribed boundary faces keep their
      // values); stage 2 then averages the filled, mixed candidate with u1 (corrector "once")
      r.launch(p.stage ? "band_copy2" : "band_copy1", 0.0,
               [=](cudaStream_t st) { band_copy<1><<<nb, 256, 0, st>>>(bd, bo, adv, out); });
      record_fill(f_, r, p.stage ? "refill2" : "refill1", sn.mixed, 1);
      if (p.stage == 1)
        r.launch("average2", f_.field_bytes(72),
                 [=](cudaStream_t st) { average_u1<<<gr, bl, 0, st>>>(g, adv, out); });
      return;
    }
    if (f_.c.force) {  // the band recomputes the candidate, so it adds the force too
      const Accel A = f_.accel(p.stage);
      if (p.stage == 0)
        r.launch("band1", 0.0,
                 [=](cudaStream_t st) { band_mix<1, true><<<nb, 256, 0, st>>>(g, bd, U, U, out, tsp, A); });
      else
        r.launch("band2", 0.0,
                 [=](cudaStream_t st) { band_mix<2, true><<<nb, 256, 0, st>>>(g, bd, adv, U, out, tsp, A); });
      return;
    }
    if (p.stage == 0)
      r.launch("band1", 0.0, [=](cudaStream_t st) { band_mix<1><<<nb, 256, 0, st>>>(g, bd, U, U, out, tsp); });
    else
      r.launch("band2", 0.0, [=](cudaStream_t st) { band_mix<2><<<nb, 256, 0, st>>>(g, bd, adv, U, out, tsp); });
  }

 private:
  const FlowState& f_;
};

// The mu0-weighted projection: the divergence and the CG start (warm start: 2 phi2 of the last step,
// then phi1 / 2, or extrapolated), the solve, the projection (stage 2 with the outflow maximum for the
// next adaptive step and the copy phi1 -> x1p of the extrapolated warm start). Staged buffers: u2 and
// phi2 into the state after stage 2.
class ProjectionModule final : public Module {
 public:
  explicit ProjectionModule(const FlowState& f) : f_(f) {}
  const char* name() const override { return "projection"; }
  void record(const Point& p, Recorder& r) override {
    if (p.slot != Slot::Flow) return;
    const int k = p.stage;
    const StageNames& sn = f_.stage[k];
    const int wm = f_.c.warm;
    double* x1p = wm ? f_.ptr("x1p") : nullptr;
    double* xd = f_.ptr(sn.phi);
    if (p.sub == Sub::EllipticStart) {
      if (f_.fused()) return;  // predict_cg wrote x0, r and the partial sums
      if (f_.c.module_start) return;  // a module writes the start (swimmers, FlowConfig::module_start)
      const Geo g = f_.geo;
      const dim3 gr = f_.grid3, bl = f_.block3;
      const In3 F = f_.in3(sn.mixed);
      const Weights w = f_.wts;
      TimeState* tsp = f_.ts;
      double* rr = f_.r_cg();
      double* pb = f_.w_bb();
      double* pr = f_.w_rr();
      double* xs = k == 0 ? f_.ptr("x2") : f_.ptr(f_.stage[0].phi);
      double* xs2 = k == 0 ? nullptr : x1p;
      const double scale = k == 0 ? 2.0 : 0.5;
      if (f_.bounded) {  // the right-hand side only on the live cells
        if (f_.c.sigma) {  // a deforming body's divergence source (heart stage L2)
          const double* sg = f_.ptr("sigma");
          r.launch(k ? "cg_init2" : "cg_init1", f_.field_bytes(wm && xs2 ? 65 : 57), [=](cudaStream_t st) {
            if (wm) cg_init<1, true, true><<<gr, bl, 0, st>>>(g, F, xs, xs2, scale, k, tsp, xd, rr, w, pb, pr, sg);
            else cg_init<0, true, true><<<gr, bl, 0, st>>>(g, F, xs, nullptr, scale, k, tsp, xd, rr, w, pb, pr, sg);
          });
          return;
        }
        r.launch(k ? "cg_init2" : "cg_init1", f_.field_bytes(wm && xs2 ? 57 : 49), [=](cudaStream_t st) {
          if (wm) cg_init<1, true><<<gr, bl, 0, st>>>(g, F, xs, xs2, scale, k, tsp, xd, rr, w, pb, pr);
          else cg_init<0, true><<<gr, bl, 0, st>>>(g, F, xs, nullptr, scale, k, tsp, xd, rr, w, pb, pr);
        });
        return;
      }
      r.launch(k ? "cg_init2" : "cg_init1", f_.field_bytes(wm && xs2 ? 56 : 48), [=](cudaStream_t st) {
        if (wm) cg_init<1><<<gr, bl, 0, st>>>(g, F, xs, xs2, scale, k, tsp, xd, rr, w, pb, pr);
        else cg_init<0><<<gr, bl, 0, st>>>(g, F, xs, nullptr, scale, k, tsp, xd, rr, w, pb, pr);
      });
    } else if (p.sub == Sub::EllipticSolve) {
      if (f_.c.module_solve) return;  // a module owns the solve (marker IB, FlowConfig::module_solve)
      r.solve(Solve{f_.ps.get(), f_.part_bb, f_.part_rr, f_.nfold, f_.c.tol, xd, f_.res + 3 * k});
    } else if (p.sub == Sub::Couple && f_.c.forces) {  // the pressure sums of the stage and the fold (C3b)
      const Geo g = f_.geo;
      const ForceSums S = f_.forces_of();
      TimeState* tsp = f_.ts;
      if (f_.c.force_slab) {  // MG3d2: by axis-0 chunks
        const Bounds Bd = f_.bnd;
        const int c0 = f_.force_chunk0;
        const unsigned nch = f_.grid3.z;
        r.launch(k ? "force_pressure2" : "force_pressure1", 0.0, [=](cudaStream_t st) {
          if (k) force_pressure_slab<2><<<nch, 256, 0, st>>>(g, Bd, xd, S, c0);
          else force_pressure_slab<1><<<nch, 256, 0, st>>>(g, Bd, xd, S, c0);
        });
      } else
      r.launch(k ? "force_pressure2" : "force_pressure1", 0.0, [=](cudaStream_t st) {
        if (k) force_pressure<2><<<S.nb_box, 256, 0, st>>>(g, xd, S);
        else force_pressure<1><<<S.nb_box, 256, 0, st>>>(g, xd, S);
      });
      r.launch(k ? "force_fold2" : "force_fold1", 0.0, [=](cudaStream_t st) {
        if (k) force_fold<2><<<1, 256, 0, st>>>(S, tsp);
        else force_fold<1><<<1, 256, 0, st>>>(S, tsp);
      });
    } else if (p.sub == Sub::Project) {
      const Geo g = f_.geo;
      const dim3 gr = f_.grid3, bl = f_.block3;
      const In3 F = f_.in3(sn.mixed);
      const Out3 u = f_.out3(sn.out);
      const Weights w = f_.wts;
      if (k == 0) {
        r.launch("project1", f_.field_bytes(56),
                 [=](cudaStream_t st) { project<false><<<gr, bl, 0, st>>>(g, F, xd, u, w, nullptr); });
      } else {
        double* pm = f_.w_max();
        double* x1 = f_.ptr(f_.stage[0].phi);
        r.launch("project2", f_.field_bytes(wm ? 72 : 56),
                 [=](cudaStream_t st) { project<true><<<gr, bl, 0, st>>>(g, F, xd, u, w, pm, x1, x1p); });
      }
    } else if (p.sub == Sub::PostStage && k == 1 && f_.staged()) {
      const In3 a = f_.in3(sn.out);
      const Out3 b = f_.out3("u");
      const double* pa = f_.ptr(sn.phi);
      double* pb = f_.ptr("x2");
      const size_t fb = static_cast<size_t>(f_.cells) * sizeof(double);
      r.launch("copy_state", f_.field_bytes(64), [=](cudaStream_t st) {
        CK(cudaMemcpyAsync(b.c0, a.c0, fb, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(b.c1, a.c1, fb, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(b.c2, a.c2, fb, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(pb, pa, fb, cudaMemcpyDeviceToDevice, st));
      });
    }
  }

 private:
  const FlowState& f_;
};

std::string point_label(const Point& p) {
  std::string s = slot_name(p.slot);
  if (p.stage >= 0) s += " " + std::to_string(p.stage + 1);
  if (p.sub != Sub::None) s += std::string(" ") + sub_name(p.sub);
  return s;
}

}  // namespace

// ---------------------------------------------------------------- the flow

struct Flow::Impl {
  FlowState f;
  Recipe recipe;
  double* dparts = nullptr;  // [8][nparts]
  double* dout = nullptr;    // [8]
  TimeState* ts_host = nullptr;
  cudaGraphExec_t exec = nullptr;
  bool prepared = false;
  int nalloc = 0;                  // entries of part_bb, part_rr, part_max
  std::vector<void*> snap;         // M-L0: the snapshot, one copy per carried region (in carried()'s order)

  // M-L0: the device memory a step carries to the next
  std::vector<std::pair<void*, size_t>> carried() const {
    std::vector<std::pair<void*, size_t>> v;
    for (const char* nm : {"u0", "u1", "u2", "x1", "x2", "x1p", "phi1", "phi2", "force_hist"}) {
      auto it = f.bufs.find(nm);
      if (it != f.bufs.end()) v.emplace_back(it->second.p, it->second.bytes);
    }
    v.emplace_back(f.part_max, sizeof(double) * nalloc);
    v.emplace_back(f.ts, sizeof(TimeState));
    v.emplace_back(f.hist.t, sizeof(double) * f.hist.cap);
    v.emplace_back(f.hist.dt, sizeof(double) * f.hist.cap);
    v.emplace_back(f.hist.res, sizeof(double) * 6 * f.hist.cap);
    for (const auto& m : recipe.modules()) m->carried(v);
    return v;
  }

  void snapshot() {
    const auto v = carried();
    if (snap.size() != v.size()) {
      for (void* q : snap) cudaFree(q);
      snap.assign(v.size(), nullptr);
      for (size_t i = 0; i < v.size(); ++i) CK(cudaMalloc(&snap[i], std::max<size_t>(v[i].second, 16)));
    }
    for (size_t i = 0; i < v.size(); ++i)
      CK(cudaMemcpyAsync(snap[i], v[i].first, v[i].second, cudaMemcpyDeviceToDevice, f.s));
  }

  void restore() {
    const auto v = carried();
    if (snap.size() != v.size()) throw std::logic_error("Flow::restore: no snapshot");
    for (size_t i = 0; i < v.size(); ++i)
      CK(cudaMemcpyAsync(v[i].first, snap[i], v[i].second, cudaMemcpyDeviceToDevice, f.s));
    CK(cudaStreamSynchronize(f.s));
    for (const auto& m : recipe.modules()) m->after_state_change();
  }

  void copy_state_from(const Impl& o) {
    const auto v = carried(), w = o.carried();
    if (v.size() != w.size()) throw std::invalid_argument("Flow::copy_state_from: the flows carry different state");
    for (size_t i = 0; i < v.size(); ++i)
      if (v[i].second != w[i].second) throw std::invalid_argument("Flow::copy_state_from: sizes differ");
    CK(cudaStreamSynchronize(o.f.s));
    for (size_t i = 0; i < v.size(); ++i)
      CK(cudaMemcpyAsync(v[i].first, w[i].first, v[i].second, cudaMemcpyDeviceToDevice, f.s));
    CK(cudaStreamSynchronize(f.s));
    for (const auto& m : recipe.modules()) m->after_state_change();
  }

  std::vector<double> last_solves() {
    std::vector<double> out(6);
    CK(cudaMemcpyAsync(out.data(), f.res, sizeof(double) * 6, cudaMemcpyDeviceToHost, f.s));
    CK(cudaStreamSynchronize(f.s));
    return out;
  }

  explicit Impl(const FlowConfig& cfg) {
    FlowConfig& c = f.c;
    c = cfg;
    for (int d = 0; d < 3; ++d)
      if (c.n[d] != c.poisson.n[d]) throw std::invalid_argument("poisson.n must equal n");
    if (c.n[2] % BX || c.n[1] % 32) throw std::invalid_argument("axes 1 and 2 must be multiples of 32");
    if (c.buffers < 0 || c.buffers > 1) throw std::invalid_argument("buffers must be 0 (production) or 1 (staged)");
    if (c.buffers && c.fuse) throw std::invalid_argument("fuse needs the production buffers (buffers = 0)");
    if (c.force < 0 || c.force > 2) throw std::invalid_argument("force must be 0 (none), 1 (constant) or 2 (fields)");
    if (c.force && c.fuse) throw std::invalid_argument("a body force needs the unfused predictor (fuse = 0)");
    if (c.moving && (c.body || c.buffers || c.forces ||
                     (c.periodic[0] + c.periodic[1] + c.periodic[2] == 3 && !c.module_start)))
      throw std::invalid_argument("moving bodies: a bounded grid (or module_start), production buffers, no fixed body, no force sums");
    if (c.module_start && (!c.moving || c.fuse || c.warm))
      throw std::invalid_argument("module_start: a moving-body module, no fused start, the reference's warm start");
    if (c.module_solve && c.part) throw std::invalid_argument("module_solve: not with part");
    f.cells = static_cast<int64_t>(c.n[0]) * c.n[1] * c.n[2];
    if (f.cells >= (int64_t(1) << 31)) throw std::invalid_argument("at most 2^31 - 1 cells (32-bit offsets)");
    int lz = c.lz;
    const int64_t tiles = static_cast<int64_t>(c.n[2] / BX) * (c.n[1] / BY);
    if (lz <= 0) {
      lz = 1;
      for (int cand : {32, 16, 8, 4, 2, 1})
        if (c.n[0] % cand == 0 && tiles * (c.n[0] / cand) >= 2048) {
          lz = cand;
          break;
        }
    }
    if (c.n[0] % lz) throw std::invalid_argument("lz must divide n[0]");
    Geo& geo = f.geo;
    geo.n0 = c.n[0];
    geo.n1 = c.n[1];
    geo.n2 = c.n[2];
    geo.lz = lz;
    geo.ntx = c.n[2] / 32;
    geo.ntiles = geo.ntx * (c.n[1] / 32);
    geo.h = c.h;
    geo.nu = c.nu;
    geo.two_h = 2.0 * c.h;
    geo.quarter_inv_h = 1.0 / (4.0 * c.h);
    geo.inv_hh = 1.0 / (c.h * c.h);
    geo.ih2 = 1.0 / (c.h * c.h);  // as poisson3d's Geom<double>
    geo.diagu = 6.0 / (c.h * c.h);
    if (c.scheme < 0 || c.scheme > 3)
      throw std::invalid_argument("scheme must be 0 (central), 1 (quick), 2 (quick_limited) or 3 (weno3)");
    geo.scheme = c.scheme;
    f.grid3 = dim3(c.n[2] / BX, c.n[1] / BY, c.n[0] / lz);
    f.block3 = dim3(BX, BY, 1);
    f.nparts = static_cast<int>(f.grid3.x * f.grid3.y * f.grid3.z);
    f.nfold = f.nparts;
    if (c.part) {  // FlowConfig::part (MG3a): the own chunks along axis 0 only
      const poisson3d::Config& q = c.poisson;
      if (c.module_start)  // swimmers are not partitioned yet (MG3f: moving rigid bodies are)
        throw std::invalid_argument("part: no module_start (swimmers) yet");
      // MG3c: bounded axis 0 (inlet, outlet) and outflow sides; the outflow sums slab-aligned (side_slab = 1)
      bool outflow = false;
      for (int d = 0; d < 3; ++d)
        for (int s = 0; s < 2; ++s)
          if (!c.periodic[d] && c.side_kind[d][s] == 3) {
            outflow = true;
            if (d != 0 && !c.periodic[0])
              throw std::invalid_argument("part: an outflow side normal to axis 1 or 2 needs a periodic axis 0 yet");
          }
      if (outflow && !c.side_slab)
        throw std::invalid_argument("part: outflow sides need the slab-aligned sums (side_slab = 1)");
      // MG3f: the weighted outflow correction (outflow_live = 2): static plane weights, uploaded per partition
      // MG3d, MG3d2: a fixed body (its band cut to the partition); its force sums by axis-0 chunks (force_slab = 1)
      if (c.forces && !c.force_slab)
        throw std::invalid_argument("part: the force sums of a fixed body need force_slab = 1");
      if (c.buffers || c.host || c.sigma || c.force == 2)
        throw std::invalid_argument("part: production buffers, host = 0, no force fields");
      if (!q.part || q.p_own != c.p_own || q.p_start != c.p_start || q.p_halo != c.p_halo || q.p_n0 != c.p_n0)
        throw std::invalid_argument("part: poisson must be the matching poisson3d partition");
      if (c.n[0] != c.p_own + 2 * c.p_halo || c.p_own % lz || c.p_start % lz || (2 * c.p_halo) % lz || c.p_n0 % lz ||
          c.p_halo < 8)
        throw std::invalid_argument("part: n[0] = p_own + 2 p_halo, p_own, p_start, 2 p_halo and p_n0 multiples of lz");
      f.grid3.z = c.p_own / lz;
      f.nparts = static_cast<int>(f.grid3.x * f.grid3.y * f.grid3.z);
      f.nfold = static_cast<int>(f.grid3.x * f.grid3.y) * (c.p_n0 / lz);
      f.part_off = static_cast<int>(f.grid3.x * f.grid3.y) * (c.p_start / lz);
    }

    setup_bounds();

    poisson3d::Config pc = c.poisson;
    pc.graph = 0;  // the step records the CG loop into its own graph (host mode: poisson3d's host loop)
    f.ps = std::make_unique<poisson3d::Solver>(pc);

    CK(cudaStreamCreateWithFlags(&f.s, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&f.s2, cudaStreamNonBlocking));
    if (!f.staged()) {
      for (const char* nm : {"u0", "u1", "u2", "v0", "v1", "v2", "f0", "f1", "f2", "x1", "x2"}) alloc(nm, f.cells, 8);
      f.stage[0] = {"f", "f", "v", "x1"};
      f.stage[1] = {"f", "f", "u", "x2"};
    } else {
      for (const char* nm : {"u0", "u1", "u2", "x2"}) alloc(nm, f.cells, 8);
      for (const char* pre : {"f1_", "mixed1_", "u1_", "w_", "mixed2_", "u2_"})
        for (int d = 0; d < 3; ++d) alloc(std::string(pre) + std::to_string(d), f.cells, 8);
      alloc("phi1", f.cells, 8);
      alloc("phi2", f.cells, 8);
      f.stage[0] = {"f1_", "mixed1_", "u1_", "phi1"};
      f.stage[1] = {"w_", "mixed2_", "u2_", "phi2"};
    }
    if (c.warm) alloc("x1p", f.cells, 8);
    if (c.sigma) {
      if (!f.bounded) throw std::invalid_argument("sigma: bounded grids only");
      alloc("sigma", f.cells, 8);
    }
    if (c.force == 2)
      for (int k = 1; k <= 2; ++k)
        for (int m = 0; m < 3; ++m) alloc("force" + std::to_string(k) + "_" + std::to_string(m), f.cells, 8);
    if (f.bounded) {
      for (int d = 0; d < 3; ++d) {
        if (!f.bnd.b[d]) continue;
        const int64_t pc3 = static_cast<int64_t>(c.n[d == 0 ? 1 : 0]) * c.n[d == 2 ? 1 : 2];
        for (int s = 0; s < 2; ++s)
          for (int e = 0; e < 3; ++e)
            alloc("side_d" + std::to_string(d) + "_s" + std::to_string(s) + "_c" + std::to_string(e),
                  std::max(c.side_profiles[d][s], 1) * pc3, 8);
      }
      if (c.factor)
        alloc("factors", static_cast<int64_t>(c.factor == 3 ? 1 : c.factor_cap) * 2 * std::max(c.factor_k, 1), 8);
      if (c.factor == 3) {
        alloc("factor_knots", c.factor_nk, 8);
        alloc("factor_values", static_cast<int64_t>(c.factor_nk) * std::max(c.factor_k, 1), 8);
      }
      if (c.body) alloc("band_out", std::max(c.band_count, 1), 8);
      if (c.forces) {
        if (!c.body) throw std::invalid_argument("forces need a body");
        alloc("force_own", std::max(c.band_count, 1), 1);
        int64_t tot = 1;
        for (int d = 0; d < 3; ++d) {
          const int nd = (d == 0 && c.part) ? c.p_n0 : c.n[d];  // MG3d2: a partition's box is global along axis 0
          if (c.force_box[d][0] < 0 || c.force_box[d][1] < 1 || c.force_box[d][0] + c.force_box[d][1] > nd)
            throw std::invalid_argument("force_box out of the grid");
          tot *= c.force_box[d][1];
        }
        for (int d = 0; d < 3; ++d) alloc("force_w" + std::to_string(d), tot, 8);
        int64_t stride = std::max<int64_t>((std::max(c.band_count, 1) + 255) / 256, (tot + 255) / 256);
        if (c.force_slab) {  // MG3d2: the global chunks; the band's chunk offsets of this flow's own chunks
          f.force_chunks = (c.part ? c.p_n0 : c.n[0]) / f.geo.lz;
          f.force_chunk0 = c.part ? c.p_start / f.geo.lz : 0;
          stride = f.force_chunks;
          alloc("band_chunk", static_cast<int64_t>(f.grid3.z) + 1, 4);
        }
        alloc("force_part", 2 * 6 * stride, 8);
        alloc("force_hist", static_cast<int64_t>(std::max(c.hist_cap, 1)) * 12, 8);
      }
      if (c.outflow_live == 2)
        for (int d = 0; d < 3; ++d)
          for (int s = 0; s < 2; ++s)
            if (f.bnd.b[d] && f.bnd.out[d][s])
              alloc("outw_d" + std::to_string(d) + "_s" + std::to_string(s),
                    static_cast<int64_t>(c.n[d == 0 ? 1 : 0]) * c.n[d == 2 ? 1 : 2], 8);
      if (c.outflow_regions > 1) {
        for (int d = 0; d < 3; ++d)
          for (int s = 0; s < 2; ++s)
            if (f.bnd.b[d])
              alloc("outr_d" + std::to_string(d) + "_s" + std::to_string(s),
                    static_cast<int64_t>(c.n[d == 0 ? 1 : 0]) * c.n[d == 2 ? 1 : 2], 4);
        alloc("outr_total", c.outflow_regions, 8);
      }
      CK(cudaMalloc(&f.part_side, sizeof(double) * 6 * std::max(c.outflow_regions, 1)));
      if (c.side_slab) {  // MG3c
        f.slab_chunks = (c.part ? c.p_n0 : c.n[0]) / f.geo.lz;
        f.slab_chunk0 = c.part ? c.p_start / f.geo.lz : 0;
        CK(cudaMalloc(&f.part_slab, sizeof(double) * 6 * f.slab_chunks));
        CK(cudaMemsetAsync(f.part_slab, 0, sizeof(double) * 6 * f.slab_chunks, f.s));
      }
    }
    if (c.body) {
      const int64_t nb = std::max(c.band_count, 1);
      alloc("band_idx", nb, 4);
      alloc("band_comp", nb, 1);
      alloc("band_mu0", nb, 8);
      alloc("band_mu1n", 3 * nb, 8);
      alloc("band_b", nb, 8);
      if (c.body_field)
        for (const char* nm : {"body0", "body1", "body2"}) alloc(nm, f.cells, 8);
    }
    const int nparts = f.nparts;
    nalloc = std::max(f.nparts, f.nfold);  // FlowConfig::part: the global count
    CK(cudaMalloc(&f.part_bb, sizeof(double) * nalloc));
    CK(cudaMalloc(&f.part_rr, sizeof(double) * nalloc));
    CK(cudaMalloc(&f.part_max, sizeof(double) * nalloc));
    CK(cudaMemsetAsync(f.part_max, 0, sizeof(double) * nalloc, f.s));
    CK(cudaMalloc(&dparts, sizeof(double) * 8 * nparts));
    CK(cudaMalloc(&dout, sizeof(double) * 8));
    CK(cudaMalloc(&f.res, sizeof(double) * 6));
    CK(cudaMemsetAsync(f.res, 0, sizeof(double) * 6, f.s));
    CK(cudaMalloc(&f.ts, sizeof(TimeState)));
    CK(cudaMallocHost(&ts_host, sizeof(TimeState)));
    Hist& hist = f.hist;
    hist.cap = std::max(c.hist_cap, 1);
    CK(cudaMalloc(&hist.t, sizeof(double) * hist.cap));
    CK(cudaMalloc(&hist.dt, sizeof(double) * hist.cap));
    CK(cudaMalloc(&hist.res, sizeof(double) * 6 * hist.cap));
    CK(cudaMemsetAsync(hist.t, 0, sizeof(double) * hist.cap, f.s));
    CK(cudaMemsetAsync(hist.dt, 0, sizeof(double) * hist.cap, f.s));
    CK(cudaMemsetAsync(hist.res, 0, sizeof(double) * 6 * hist.cap, f.s));
    TimeState t0{};
    t0.dt = c.policy == 0 ? c.dt : 0.0;
    t0.w1 = 2.0;
    t0.w2a = 0.5;
    // the zero fills (here and in alloc) and this upload are on the step's stream and waited for
    CK(cudaMemcpyAsync(f.ts, &t0, sizeof(TimeState), cudaMemcpyHostToDevice, f.s));
    CK(cudaStreamSynchronize(f.s));

    recipe.add(std::make_shared<TimeModule>(f));
    if (f.bounded) recipe.add(std::make_shared<BoundaryModule>(f));
    recipe.add(std::make_shared<MomentumModule>(f));
    recipe.add(std::make_shared<ImmersionModule>(f));
    recipe.add(std::make_shared<ProjectionModule>(f));
  }

  ~Impl() {
    if (exec) cudaGraphExecDestroy(exec);
    for (void* q : snap) cudaFree(q);
    for (auto& kv : f.bufs) cudaFree(kv.second.p);
    cudaFree(f.part_bb);
    cudaFree(f.part_rr);
    cudaFree(f.part_max);
    cudaFree(dparts);
    cudaFree(dout);
    cudaFree(f.res);
    cudaFree(f.part_side);
    if (f.part_slab) cudaFree(f.part_slab);
    cudaFree(f.ts);
    cudaFreeHost(ts_host);
    cudaFree(f.hist.t);
    cudaFree(f.hist.dt);
    cudaFree(f.hist.res);
    f.ps.reset();
    if (f.s) cudaStreamDestroy(f.s);
    if (f.s2) cudaStreamDestroy(f.s2);
  }

  // The bounded directions (C2): checks, Bounds, the side list, the outflow faces.
  void setup_bounds() {
    const FlowConfig& c = f.c;
    for (int d = 0; d < 3; ++d)
      if (c.periodic[d] != 0 && c.periodic[d] != 1) throw std::invalid_argument("periodic entries must be 0 or 1");
    f.bounded = !(c.periodic[0] && c.periodic[1] && c.periodic[2]);
    if (!f.bounded) return;
    if (c.fuse) throw std::invalid_argument("bounded directions: no fused predictor");
    if (c.factor < 0 || c.factor > 3) throw std::invalid_argument("factor must be 0, 1, 2 or 3");
    if (c.factor == 3 && c.factor_nk < 2) throw std::invalid_argument("factor = 3: factor_nk >= 2 knots");
    if (c.outflow_live < 0 || c.outflow_live > 3)
      throw std::invalid_argument("outflow_live: 0 all, 1 live, 2 weighted, 3 by a module");
    if (c.outflow_live == 3 && !c.moving) throw std::invalid_argument("outflow_live = 3 needs a module (moving = 1)");
    if (c.outflow_regions < 0 || c.outflow_regions == 1)
      throw std::invalid_argument("outflow_regions: 0 (one correction) or the number of regions, at least 2");
    if (c.outflow_regions && ((c.outflow_live != 1 && c.outflow_live != 2) || c.side_slab || c.part))
      throw std::invalid_argument("outflow_regions: with outflow_live 1 or 2, not with side_slab or part");
    if (c.factor && ((c.factor != 3 && c.factor_cap < 1) || c.factor_k < 1 || c.factor_k > 8))
      throw std::invalid_argument("factor: factor_cap >= 1 (tables) and 1 <= factor_k <= 8");
    f.sides.n = 0;
    for (int d = 0; d < 3; ++d) {
      if (c.poisson.periodic[d] != c.periodic[d]) throw std::invalid_argument("poisson.periodic must equal periodic");
      f.bnd.b[d] = !c.periodic[d];
      if (c.periodic[d]) {
        if (c.ghost[d]) throw std::invalid_argument("a periodic direction has no ghost layers");
        f.bnd.g[d] = 0;
        f.bnd.m[d] = c.n[d];
        continue;
      }
      const int nd = (d == 0 && c.part) ? c.p_n0 : c.n[d];  // FlowConfig::part (MG3c): axis 0 is global
      if (c.ghost[d] < 1 || nd - 2 * c.ghost[d] < 4)
        throw std::invalid_argument("a bounded direction needs ghost >= 1 and at least 4 interior cells");
      f.bnd.g[d] = c.ghost[d];
      f.bnd.m[d] = nd - 2 * c.ghost[d];
      for (int s = 0; s < 2; ++s) {
        const int k = c.side_kind[d][s];
        if (k < kWall || k > kOutflow) throw std::invalid_argument("side_kind must be 0 (wall) .. 3 (outflow)");
        if (k == kOutflow && !(c.side_speed[d][s] > 0.0)) throw std::invalid_argument("an outflow needs a speed > 0");
        if (c.side_backflow[d][s] && k != kOutflow) throw std::invalid_argument("side_backflow is for outflow sides");
        if (c.side_profiles[d][s] && (k != kInflow || (c.factor != 2 && c.factor != 3) ||
                                      c.side_profiles[d][s] != c.factor_k))
          throw std::invalid_argument("profiles: inflow sides only, factor = 2 or 3 and factor_k profiles each");
        if (k == kInflow && c.factor == 2 && c.side_profiles[d][s] != c.factor_k)
          throw std::invalid_argument("factor = 2: every inflow side needs factor_k profiles");
        f.bnd.out[d][s] = k == kOutflow;
        f.bnd.speed[d][s] = c.side_speed[d][s];
        f.sides.d[f.sides.n] = d;
        f.sides.s[f.sides.n] = s;
        ++f.sides.n;
      }
    }
    f.outflow_faces = 0;
    for (int d = 0; d < 3; ++d)
      for (int s = 0; s < 2; ++s)
        if (f.bnd.b[d] && f.bnd.out[d][s]) {
          const int p = d == 0 ? 1 : 0, q = d == 2 ? 1 : 2;
          f.outflow_faces += static_cast<int64_t>(f.bnd.m[p]) * f.bnd.m[q];
        }
    if (f.outflow_faces && !(c.outflow_area > 0.0)) throw std::invalid_argument("outflow sides need outflow_area > 0");
    if (c.part) {  // MG3c: the partition's axis 0 in the bounds (glob0, loc0)
      f.bnd.pz_on = 1;
      f.bnd.pz_start = c.p_start;
      f.bnd.pz_own = c.p_own;
      f.bnd.pz_halo = c.p_halo;
      f.bnd.pz_n0 = c.p_n0;
    }
  }

  void fill_field(const std::string& prefix, int which) {
    if (!prepared || !f.bounded) throw std::logic_error("fill_field: a prepared bounded flow");
    Recorder r(Mode::Host, f.s, f.s2);
    fluidcraft::step3d::record_fill(f, r, "fill", prefix, which);
    CK(cudaStreamSynchronize(f.s));
  }

  void correct_field(const std::string& prefix) {
    if (!prepared || !f.bounded) throw std::logic_error("correct_field: a prepared bounded flow");
    Recorder r(Mode::Host, f.s, f.s2);
    record_correct(f, r, "outflow", prefix);
    CK(cudaStreamSynchronize(f.s));
  }

  void rhs_field(const std::string& adv, const std::string& out) {
    if (!prepared || !f.bounded) throw std::logic_error("rhs_field: a prepared bounded flow");
    const In3 a = f.in3(adv);
    predict_b<1, true><<<f.grid3, f.block3, 0, f.s>>>(f.geo, f.bnd, a, a, f.out3(out), f.ts);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(f.s));
  }

  void alloc(const std::string& name, int64_t n, int elem) {
    Buf b;
    b.bytes = static_cast<size_t>(n) * elem;
    b.elem = elem;
    CK(cudaMalloc(&b.p, std::max<size_t>(b.bytes, 16)));
    CK(cudaMemsetAsync(b.p, 0, std::max<size_t>(b.bytes, 16), f.s));  // waited for at the end of the constructor
    f.bufs[name] = b;
  }

  bool host() const { return f.c.host != 0; }

  void build_graph() {
    if (exec) {
      CK(cudaGraphExecDestroy(exec));
      exec = nullptr;
    }
    if (host() || f.c.part) return;  // FlowConfig::part: the FlowGroup records the step
    exec = recipe.capture(f.s, f.s2);
  }

  // One step on the step's stream: the graph, or the recipe launched from the host.
  void step() {
    if (host()) recipe.run_host(f.s, f.s2);
    else CK(cudaGraphLaunch(exec, f.s));
  }

  void prepare() {
    f.ps->prepare();
    if (f.c.body || f.bounded || f.c.module_start) {  // module_start: the swimmers' weights on a periodic grid
      f.wts.w0 = static_cast<const double*>(f.ps->device("w0"));
      f.wts.w1 = static_cast<const double*>(f.ps->device("w1"));
      f.wts.w2 = static_cast<const double*>(f.ps->device("w2"));
      f.wts.dead = static_cast<const unsigned char*>(f.ps->device("dead"));
      f.wts.uflag = static_cast<const unsigned char*>(f.ps->device("uflag"));
      if (f.ps->tiles() != f.geo.ntiles) throw std::logic_error("poisson3d tiles differ");
    }
    if (f.c.body) {
      f.band.count = f.c.band_count;
      f.band.idx = f.ptr<int>("band_idx");
      f.band.comp = f.ptr<unsigned char>("band_comp");
      f.band.mu0 = f.ptr("band_mu0");
      f.band.mu1n = f.ptr("band_mu1n");
      f.band.b = f.ptr("band_b");
      if (f.c.body_field) f.band.body = f.in3("body");
      else f.band.body = In3{nullptr, nullptr, nullptr};
    } else {
      if (!f.bounded && !f.c.module_start) f.wts = Weights{nullptr, nullptr, nullptr, nullptr, nullptr};
      f.band = Band{};
    }
    prepared = true;
    refresh();
    build_graph();
  }

  void refresh() {
    if (f.bounded) outflow_b<<<f.grid3, f.block3, 0, f.s>>>(f.geo, f.bnd, f.in3("u"), f.w_max());
    else outflow<<<f.grid3, f.block3, 0, f.s>>>(f.geo, f.in3("u"), f.w_max());
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(f.s));
  }

  void set_time(double t, int step) {
    TimeState h{};
    h.t = t;
    h.dt = f.c.policy == 0 ? f.c.dt : 0.0;
    h.step = step;
    h.nhist = 0;
    h.w1 = 2.0;
    h.w2a = 0.5;
    // on the step's stream and waited for: the step launched next reads it
    CK(cudaMemcpyAsync(f.ts, &h, sizeof(TimeState), cudaMemcpyHostToDevice, f.s));
    CK(cudaStreamSynchronize(f.s));
  }

  void advance(int n) {
    if (!prepared) throw std::logic_error("prepare() first");
    for (int i = 0; i < n; ++i) step();
  }

  int run_until(double t_end, int max_steps) {
    if (!prepared) throw std::logic_error("prepare() first");
    CK(cudaMemcpyAsync(ts_host, f.ts, sizeof(TimeState), cudaMemcpyDeviceToHost, f.s));
    CK(cudaStreamSynchronize(f.s));
    int n = 0;
    while (ts_host->t < t_end && n < max_steps) {
      step();
      CK(cudaMemcpyAsync(ts_host, f.ts, sizeof(TimeState), cudaMemcpyDeviceToHost, f.s));
      CK(cudaStreamSynchronize(f.s));
      ++n;
    }
    return n;
  }

  std::vector<double> history(int n) const {
    const Hist& hist = f.hist;
    TimeState h{};
    CK(cudaMemcpy(&h, f.ts, sizeof(TimeState), cudaMemcpyDeviceToHost));
    n = std::min(n, std::min(h.step, hist.cap));
    std::vector<double> t(hist.cap), dt(hist.cap), rs(6 * static_cast<size_t>(hist.cap));
    CK(cudaMemcpy(t.data(), hist.t, sizeof(double) * hist.cap, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(dt.data(), hist.dt, sizeof(double) * hist.cap, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(rs.data(), hist.res, sizeof(double) * 6 * hist.cap, cudaMemcpyDeviceToHost));
    std::vector<double> out;
    out.reserve(8 * static_cast<size_t>(n));
    for (int k = h.step - n; k < h.step; ++k) {
      const int j = k % hist.cap;
      out.push_back(t[j]);
      out.push_back(dt[j]);
      for (int q = 0; q < 6; ++q) out.push_back(rs[6 * j + q]);
    }
    return out;
  }

  std::vector<double> diagnostics() {
    diag_parts<<<f.grid3, f.block3, 0, f.s>>>(f.geo, f.in3("u"), dparts, f.nparts);
    CK(cudaGetLastError());
    diag_fold<<<1, 256, 0, f.s>>>(dparts, f.nparts, static_cast<double>(f.cells), dout);
    CK(cudaGetLastError());
    std::vector<double> out(8);
    CK(cudaMemcpyAsync(out.data(), dout, sizeof(double) * 8, cudaMemcpyDeviceToHost, f.s));
    CK(cudaStreamSynchronize(f.s));
    return out;
  }

  // ------------------------------------------------------------ timing

  double time_graph(const std::function<void(cudaStream_t)>& fn, int reps) {
    cudaStream_t s = f.s;
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
    for (int i = 0; i < reps; ++i) fn(s);
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphLaunch(ge, s));
    CK(cudaStreamSynchronize(s));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a, s));
    CK(cudaGraphLaunch(ge, s));
    CK(cudaEventRecord(b, s));
    CK(cudaEventSynchronize(b));
    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    return static_cast<double>(ms) / reps;
  }

  std::vector<double> time_steps(int nsteps, int reps) {
    if (!prepared) throw std::logic_error("prepare() first");
    cudaStream_t s = f.s;
    std::vector<double> out;
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int r = 0; r < reps; ++r) {
      CK(cudaStreamSynchronize(s));
      CK(cudaEventRecord(a, s));
      for (int i = 0; i < nsteps; ++i) step();
      CK(cudaEventRecord(b, s));
      CK(cudaEventSynchronize(b));
      float ms = 0.f;
      CK(cudaEventElapsedTime(&ms, a, b));
      out.push_back(static_cast<double>(ms) / nsteps);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return out;
  }

  // The launches replay on the solver's buffers; the state (u, x2, the time) is saved and restored.
  std::vector<std::tuple<std::string, double, double>> kernel_bench(int reps) {
    if (!prepared) throw std::logic_error("prepare() first");
    cudaStream_t s = f.s;
    const size_t fb = static_cast<size_t>(f.cells) * sizeof(double);
    std::vector<void*> keep;
    const char* names[4] = {"u0", "u1", "u2", "x2"};
    for (const char* nm : names) {
      void* p = nullptr;
      CK(cudaMalloc(&p, fb));
      CK(cudaMemcpyAsync(p, f.ptr(nm), fb, cudaMemcpyDeviceToDevice, s));
      keep.push_back(p);
    }
    TimeState tkeep{};
    CK(cudaMemcpyAsync(&tkeep, f.ts, sizeof(TimeState), cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    std::vector<std::tuple<std::string, double, double>> out;
    try {
      for (auto& l : recipe.collect(s))
        if (!l.solve) out.emplace_back(l.name, time_graph(l.run, reps), l.bytes);
    } catch (...) {
      for (void* p : keep) cudaFree(p);
      throw;
    }
    for (int k = 0; k < 4; ++k) {
      CK(cudaMemcpyAsync(f.ptr(names[k]), keep[k], fb, cudaMemcpyDeviceToDevice, s));
    }
    CK(cudaMemcpyAsync(f.ts, &tkeep, sizeof(TimeState), cudaMemcpyHostToDevice, s));
    CK(cudaStreamSynchronize(s));
    for (void* p : keep) cudaFree(p);
    refresh();
    return out;
  }

  std::vector<std::string> recipe_lines() const {
    std::vector<std::string> out;
    for (const Point& p : step_points())
      for (const auto& m : recipe.modules()) {
        Recorder r(Mode::Collect, f.s, nullptr);
        m->record(p, r);
        for (auto& l : r.take()) out.push_back(point_label(p) + ": " + m->name() + "/" + l.name);
      }
    return out;
  }

  std::string describe() const {
    const FlowConfig& c = f.c;
    std::ostringstream o;
    o << "step3d flow grid " << c.n[0] << "x" << c.n[1] << "x" << c.n[2] << " h=" << c.h << " nu=" << c.nu
      << " policy=" << (c.policy ? "adaptive" : "fixed") << " dt=" << c.dt << " coef=" << c.coef << " tol=" << c.tol
      << " lz=" << f.geo.lz << " blocks=" << f.nparts << " body=" << c.body << " band=" << c.band_count
      << " body_field=" << c.body_field << " fuse=" << (c.fuse && !c.body) << " warm=" << c.warm
      << " buffers=" << (c.buffers ? "staged" : "production") << " drive=" << (c.host ? "host" : "graph") << "\n"
      << f.ps->describe();
    return o.str();
  }
};

// ---------------------------------------------------------------- public interface

Flow::Flow(const FlowConfig& c) : im(std::make_unique<Impl>(c)) {}
Flow::~Flow() = default;

void Flow::set(const std::string& name, const void* host, size_t bytes, int elem) {
  auto it = im->f.bufs.find(name);
  if (it == im->f.bufs.end()) throw std::invalid_argument("no buffer " + name);
  if (it->second.bytes != bytes || it->second.elem != elem)
    throw std::invalid_argument(name + ": expected " + std::to_string(it->second.bytes) + " bytes of " +
                                std::to_string(it->second.elem) + "-byte elements, got " + std::to_string(bytes) +
                                " of " + std::to_string(elem));
  // On the step's stream and waited for: a plain cudaMemcpy goes through the default stream, which is not
  // ordered with this non-blocking stream, and from pageable memory it may return before the data has reached
  // the device.
  CK(cudaMemcpyAsync(it->second.p, host, bytes, cudaMemcpyHostToDevice, im->f.s));
  CK(cudaStreamSynchronize(im->f.s));
}

void Flow::get(const std::string& name, void* host, size_t bytes) const {
  auto it = im->f.bufs.find(name);
  if (it == im->f.bufs.end()) throw std::invalid_argument("no buffer " + name);
  if (it->second.bytes != bytes) throw std::invalid_argument(name + ": size mismatch");
  CK(cudaMemcpy(host, it->second.p, bytes, cudaMemcpyDeviceToHost));
}

std::vector<std::string> Flow::names() const {
  std::vector<std::string> v;
  for (auto& kv : im->f.bufs) v.push_back(kv.first);
  return v;
}

void Flow::poisson_set(const std::string& name, const void* host, size_t bytes, int elem) {
  im->f.ps->set(name, host, bytes, elem);
}

void Flow::add(std::shared_ptr<Module> m) {
  if (im->prepared) throw std::logic_error("Flow::add: before prepare()");
  im->recipe.add(std::move(m));
}

void* Flow::device(const std::string& name) const {
  if (name == "ts") return im->f.ts;
  if (name == "res") return im->f.res;
  if (name == "part_bb") return im->f.part_bb;
  if (name == "part_rr") return im->f.part_rr;
  return im->f.ptr<void>(name);
}

std::string Flow::field(const std::string& role) const {
  const auto& st = im->f.stage;
  if (role == "u") return "u";
  if (role == "u1") return st[0].out;
  if (role == "cand1") return st[0].cand;
  if (role == "cand2") return st[1].cand;
  if (role == "mixed1") return st[0].mixed;
  if (role == "mixed2") return st[1].mixed;
  if (role == "phi1") return st[0].phi;
  if (role == "phi2") return st[1].phi;
  throw std::invalid_argument("Flow::field: unknown role " + role);
}

void Flow::prepare() { im->prepare(); }
void Flow::set_time(double t, int step) { im->set_time(t, step); }
void Flow::refresh() { im->refresh(); }

void Flow::advance(int nsteps) { im->advance(nsteps); }
void Flow::snapshot() { im->snapshot(); }
void Flow::restore() { im->restore(); }
void Flow::copy_state_from(const Flow& other) { im->copy_state_from(*other.im); }
std::vector<double> Flow::last_solves() { return im->last_solves(); }
int Flow::run_until(double t_end, int max_steps) { return im->run_until(t_end, max_steps); }
void Flow::synchronize() { CK(cudaStreamSynchronize(im->f.s)); }

std::tuple<double, double, int> Flow::time_state() const {
  TimeState h{};
  CK(cudaMemcpy(&h, im->f.ts, sizeof(TimeState), cudaMemcpyDeviceToHost));
  return {h.t, h.dt, h.step};
}

std::vector<double> Flow::history(int n) const { return im->history(n); }
std::vector<double> Flow::diagnostics() { return im->diagnostics(); }
std::vector<double> Flow::time_steps(int nsteps, int reps) { return im->time_steps(nsteps, reps); }

std::vector<std::tuple<std::string, double, double>> Flow::kernel_bench(int reps) { return im->kernel_bench(reps); }

std::vector<std::string> Flow::recipe() const { return im->recipe_lines(); }
void Flow::fill_field(const std::string& prefix, int which) { im->fill_field(prefix, which); }
void Flow::correct_field(const std::string& prefix) { im->correct_field(prefix); }
void Flow::rhs_field(const std::string& adv, const std::string& out) { im->rhs_field(adv, out); }
std::string Flow::describe() const { return im->describe(); }

poisson3d::Solver* Flow::poisson() const { return im->f.ps.get(); }

void Flow::record_fill(Recorder& r, const std::string& name, const std::string& field, int which) const {
  fluidcraft::step3d::record_fill(im->f, r, name, field, which);
}

void Flow::record_average(Recorder& r, const std::string& u1, const std::string& f) const {
  const Geo g = im->f.geo;
  const dim3 gr = im->f.grid3, bl = im->f.block3;
  const In3 a = im->f.in3(u1);
  const Out3 b = im->f.out3(f);
  r.launch("average", im->f.field_bytes(72), [=](cudaStream_t st) { average_u1<<<gr, bl, 0, st>>>(g, a, b); });
}

void Flow::record_divergence(Recorder& r, const std::string& field, double* out) const {
  if (!im->prepared) throw std::logic_error("Flow::record_divergence: prepare() first");
  const Geo g = im->f.geo;
  const dim3 gr = im->f.grid3, bl = im->f.block3;
  const In3 a = im->f.in3(field);
  const Weights w = im->f.wts;
  if (im->f.bounded)
    r.launch("divergence", im->f.field_bytes(33),
             [=](cudaStream_t st) { divergence_k<true><<<gr, bl, 0, st>>>(g, a, w, out); });
  else
    r.launch("divergence", im->f.field_bytes(32),
             [=](cudaStream_t st) { divergence_k<false><<<gr, bl, 0, st>>>(g, a, w, out); });
}

int Flow::start_parts() const { return im->f.nfold; }

void Flow::record_divergence(Recorder& r, const double* f0, const double* f1, const double* f2, double* out) const {
  if (!im->prepared) throw std::logic_error("Flow::record_divergence: prepare() first");
  const Geo g = im->f.geo;
  const dim3 gr = im->f.grid3, bl = im->f.block3;
  const In3 a{f0, f1, f2};
  const Weights w = im->f.wts;
  if (im->f.bounded)
    r.launch("divergence", im->f.field_bytes(33),
             [=](cudaStream_t st) { divergence_k<true><<<gr, bl, 0, st>>>(g, a, w, out); });
  else
    r.launch("divergence", im->f.field_bytes(32),
             [=](cudaStream_t st) { divergence_k<false><<<gr, bl, 0, st>>>(g, a, w, out); });
}

void Flow::record_gradient(Recorder& r, const double* phi, double* g0, double* g1, double* g2) const {
  if (!im->prepared) throw std::logic_error("Flow::record_gradient: prepare() first");
  const Geo g = im->f.geo;
  const dim3 gr = im->f.grid3, bl = im->f.block3;
  const Out3 u{g0, g1, g2};
  const Weights w = im->f.wts;
  r.launch("gradient", im->f.field_bytes(w.w0 ? 56 : 32),
           [=](cudaStream_t st) { gradient_k<<<gr, bl, 0, st>>>(g, phi, u, w); });
}

void Flow::record_gradient(Recorder& r, const double* phi, const std::string& out) const {
  if (!im->prepared) throw std::logic_error("Flow::record_gradient: prepare() first");
  const Geo g = im->f.geo;
  const dim3 gr = im->f.grid3, bl = im->f.block3;
  const Out3 u = im->f.out3(out);
  const Weights w = im->f.wts;
  r.launch("gradient", im->f.field_bytes(w.w0 ? 56 : 32),
           [=](cudaStream_t st) { gradient_k<<<gr, bl, 0, st>>>(g, phi, u, w); });
}


// ---------------------------------------------------------------- FlowGroup

namespace {
// Halo depths of the flow's fields (with room): the velocity (QUICK and the fused
// predictor read two planes beyond a chunk, plus the predictor's next plane), the candidate (the divergence reads one
// plane up), the potentials (the gradient and the warm start read one plane), the CG residual (poisson3d's pre: five).
constexpr int kHaloU = 4, kHaloF = 2, kHaloX = 2, kHaloR = 5;
}  // namespace

struct FlowGroup::GImpl {
  std::vector<std::unique_ptr<Flow>> owned;  // the partitions this group made (none for a group over others' flows)
  std::vector<Flow*> parts;
  std::vector<int> dev;
  bool peer = false;
  std::unique_ptr<poisson3d::Group> pg;  // over the partitions' Poisson solvers: copies, barriers, the solves
  std::vector<cudaGraphExec_t> execs;
  bool prepared = false;

  int n() const { return static_cast<int>(parts.size()); }
  FlowState& fs(int p) { return parts[p]->im->f; }
  void on(int p) const { CK(cudaSetDevice(dev[p])); }
  int lead(int p) const { return peer ? p : 0; }

  // The halo of the named cell or face-component buffer of every partition, d planes on each side.
  void halo(const std::string& name, int d) {
    std::vector<void*> ptrs;
    std::vector<int> n0, own;
    for (int p = 0; p < n(); ++p) {
      ptrs.push_back(fs(p).ptr<void>(name));
      n0.push_back(fs(p).c.n[0]);
      own.push_back(fs(p).c.p_own);
    }
    const int64_t pb = static_cast<int64_t>(fs(0).c.n[1]) * fs(0).c.n[2] * 8;
    pg->record_halo(ptrs, n0, own, pb, d);
  }
  void halo3(const std::string& prefix, int d) {
    for (int m = 0; m < 3; ++m) halo(prefix + std::to_string(m), d);
  }
  void halo_r() {
    std::vector<void*> ptrs;
    std::vector<int> n0, own;
    for (int p = 0; p < n(); ++p) {
      ptrs.push_back(fs(p).ps->device("r"));
      n0.push_back(fs(p).c.n[0]);
      own.push_back(fs(p).c.p_own);
    }
    const int64_t pb = static_cast<int64_t>(fs(0).c.n[1]) * fs(0).c.n[2] * 8;
    pg->record_halo(ptrs, n0, own, pb, kHaloR);
  }
  // Each partition's partial sums (`which`: 0 b.b, 1 r.r, 2 the outflow maxima) into every other partition's array.
  void gather(int which) {
    std::vector<double*> ptrs;
    std::vector<int> off, len;
    for (int p = 0; p < n(); ++p) {
      FlowState& f = fs(p);
      ptrs.push_back(which == 0 ? f.part_bb : (which == 1 ? f.part_rr : f.part_max));
      off.push_back(f.part_off);
      len.push_back(f.nparts);
    }
    pg->record_gather(ptrs, off, len);
  }

  // After launch `nm` of every partition: the copies it calls for, between two barriers (peer).
  void after(const std::string& nm) {
    const bool cand = nm == "predict1" || nm == "predict2";
    const bool fused = nm == "predict_cg1" || nm == "predict_cg2";
    const bool init = nm == "cg_init1" || nm == "cg_init2";
    const bool proj1 = nm == "project1", proj2 = nm == "project2";
    // outflow_b (bounded grids, adaptive step): the outflow maxima are written again after the last fill (MG3b)
    const bool omax = nm == "outflow_b";
    // the slab-aligned outflow sums (MG3c): each partition's chunks of every side
    const bool slab = nm.size() > 5 && nm.compare(nm.size() - 5, 5, "_slab") == 0;
    // a fixed body (MG3d): the mixed field after the immersion point (periodic: the band; bounded: the refill of the
    // mixed candidate and stage 2's average); the partitions mixed only their own faces
    // the force sums by chunks (MG3d2): each partition's chunks of the three components of the stage
    const bool fband = fs(0).c.force_slab && (nm == "force_band1" || nm == "force_band2");
    const bool fpres = fs(0).c.force_slab && (nm == "force_pressure1" || nm == "force_pressure2");
    const bool mixed1 = (nm == "band1" && !fs(0).bounded) || nm.rfind("refill1", 0) == 0;
    // MG3f: a moving-body module's stage-2 average of the mixed candidate with u1 ("average", Flow::record_average)
    const bool mixed2 = (nm == "band2" && !fs(0).bounded) || nm.rfind("refill2", 0) == 0 || nm == "average2" ||
                        nm == "average";
    if (!(cand || fused || init || proj1 || proj2 || omax || slab || mixed1 || mixed2 || fband || fpres)) return;
    pg->record_barrier();
    const int k = (nm.back() == '2') ? 1 : 0;
    if (cand || fused) halo3(fs(0).stage[k].cand, kHaloF);
    if (fused || init) {
      halo_r();
      halo(fs(0).stage[k].phi, kHaloX);
      gather(0);
      gather(1);
    }
    if (proj1) halo3(fs(0).stage[0].out, kHaloU);
    if (proj2) {
      halo3(fs(0).stage[1].out, kHaloU);
      gather(2);
      if (fs(0).c.warm) halo("x1p", kHaloX);
    }
    if (omax) gather(2);
    if (fband || fpres) {
      const int stage = nm.back() == '2' ? 1 : 0;
      for (int q = 0; q < 3; ++q) {
        std::vector<double*> ptrs;
        std::vector<int> off, len;
        for (int p = 0; p < n(); ++p) {
          FlowState& f = fs(p);
          const ForceSums S = f.forces_of();
          ptrs.push_back(S.part);
          off.push_back((stage * 6 + (fpres ? 3 : 0) + q) * S.stride + f.force_chunk0);
          len.push_back(static_cast<int>(f.grid3.z));
        }
        pg->record_gather(ptrs, off, len);
      }
    }
    if (mixed1) halo3(fs(0).stage[0].mixed, kHaloF);
    if (mixed2) halo3(fs(0).stage[1].mixed, kHaloF);
    if (slab)
      for (int k = 0; k < fs(0).sides.n; ++k) {
        std::vector<double*> ptrs;
        std::vector<int> off, len;
        for (int p = 0; p < n(); ++p) {
          FlowState& f = fs(p);
          ptrs.push_back(f.part_slab);
          off.push_back(k * f.slab_chunks + f.slab_chunk0);
          len.push_back(static_cast<int>(f.grid3.z));
        }
        pg->record_gather(ptrs, off, len);
      }
    pg->record_barrier();
  }

  // MG3f: the copies a module's launch calls for (Module::group_exchange), between two barriers (peer).
  void module_after(const std::vector<std::vector<Launch>>& L, size_t j) {
    const int N = n();
    if (!L[0][j].mod) return;
    std::vector<Exchange> ex(N);
    for (int p = 0; p < N; ++p)
      if (L[p][j].mod) L[p][j].mod->group_exchange(L[p][j].name, L[p][j].point, ex[p]);
    for (int p = 1; p < N; ++p)
      if (ex[p].halo.size() != ex[0].halo.size() || ex[p].gather.size() != ex[0].gather.size())
        throw std::logic_error("FlowGroup: the partitions' modules ask for different exchanges");
    if (ex[0].halo.empty() && ex[0].gather.empty()) return;
    pg->record_barrier();
    const int64_t pb = static_cast<int64_t>(fs(0).c.n[1]) * fs(0).c.n[2] * 8;
    for (size_t q = 0; q < ex[0].halo.size(); ++q) {
      std::vector<void*> ptrs;
      std::vector<int> n0, own;
      for (int p = 0; p < N; ++p) {
        ptrs.push_back(ex[p].halo[q].first);
        n0.push_back(fs(p).c.n[0]);
        own.push_back(fs(p).c.p_own);
      }
      pg->record_halo(ptrs, n0, own, pb, ex[0].halo[q].second);
    }
    for (size_t q = 0; q < ex[0].gather.size(); ++q) {
      std::vector<double*> ptrs;
      std::vector<int> off, len;
      for (int p = 0; p < N; ++p) {
        ptrs.push_back(ex[p].gather[q].p);
        off.push_back(ex[p].gather[q].off);
        len.push_back(ex[p].gather[q].len);
      }
      pg->record_gather(ptrs, off, len);
    }
    pg->record_barrier();
  }

  void build() {
    const int N = n();
    const int K = peer ? N : 1;
    std::vector<void*> qs(N), q2s(N);
    for (int p = 0; p < N; ++p) {
      qs[p] = fs(lead(p)).s;
      q2s[p] = fs(lead(p)).s2;
    }
    // every partition's launches of one step, in the recipe's order (Collect mode records closures only)
    std::vector<std::vector<Launch>> L;
    for (int p = 0; p < N; ++p) {
      on(p);
      L.push_back(parts[p]->im->recipe.collect(fs(p).s));
    }
    const size_t m = L[0].size();
    for (int p = 1; p < N; ++p) {
      if (L[p].size() != m) throw std::logic_error("FlowGroup: the partitions record different launches");
      for (size_t j = 0; j < m; ++j)
        if (L[p][j].name != L[0][j].name || L[p][j].solve != L[0][j].solve)
          throw std::logic_error("FlowGroup: the partitions record different launches");
    }
    std::vector<cudaGraph_t> graphs(K, nullptr);
    for (int k = 0; k < K; ++k) {
      on(lead(k));
      CK(cudaStreamBeginCapture(static_cast<cudaStream_t>(qs[lead(k)]), cudaStreamCaptureModeRelaxed));
    }
    try {
      pg->set_streams(qs);
      for (size_t j = 0; j < m; ++j) {
        if (L[0][j].solve) {
          // the solve's parameters as recorded (MG3f: a module's solves too; nparts is the global fold count)
          std::vector<const double*> bb, rr;
          std::vector<double*> x, res;
          std::vector<void*> xh;
          for (int p = 0; p < N; ++p) {
            const Solve& sv = L[p][j].sv;
            bb.push_back(sv.part_bb);
            rr.push_back(sv.part_rr);
            x.push_back(sv.x);
            xh.push_back(sv.x);
            res.push_back(sv.res);
          }
          pg->record_solve(q2s, bb, rr, L[0][j].sv.nparts, L[0][j].sv.tol, x, res);
          pg->record_barrier();
          std::vector<int> n0, ow;
          for (int p = 0; p < N; ++p) {
            n0.push_back(fs(p).c.n[0]);
            ow.push_back(fs(p).c.p_own);
          }
          pg->record_halo(xh, n0, ow, static_cast<int64_t>(fs(0).c.n[1]) * fs(0).c.n[2] * 8, kHaloX);
          pg->record_barrier();
          continue;
        }
        for (int p = 0; p < N; ++p) {
          on(p);
          L[p][j].run(static_cast<cudaStream_t>(qs[p]));
          CK(cudaGetLastError());
        }
        after(L[0][j].name);
        module_after(L, j);
      }
      for (int k = 0; k < K; ++k) {
        on(lead(k));
        CK(cudaStreamEndCapture(static_cast<cudaStream_t>(qs[lead(k)]), &graphs[k]));
      }
    } catch (...) {
      for (int k = 0; k < K; ++k) {
        on(lead(k));
        for (cudaStream_t q : {fs(lead(k)).s2, fs(lead(k)).s}) {
          cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
          cudaStreamIsCapturing(q, &st);
          if (st != cudaStreamCaptureStatusNone) {
            cudaGraph_t junk = nullptr;
            cudaStreamEndCapture(q, &junk);
            if (junk) cudaGraphDestroy(junk);
          }
        }
      }
      cudaGetLastError();
      throw;
    }
    for (int k = 0; k < K; ++k) {
      on(lead(k));
      cudaGraphExec_t e;
      CK(cudaGraphInstantiate(&e, graphs[k], 0));
      CK(cudaGraphDestroy(graphs[k]));
      execs.push_back(e);
    }
  }

  // The outflow maxima of each partition's own blocks into every other partition's array (outside any graph).
  void gather_max_host() {
    const int N = n();
    for (int s = 0; s < N; ++s) {
      on(s);
      CK(cudaStreamSynchronize(fs(s).s));
    }
    for (int s = 0; s < N; ++s)
      for (int p = 0; p < N; ++p) {
        if (p == s) continue;
        CK(cudaMemcpyPeer(fs(p).part_max + fs(s).part_off, dev[p], fs(s).part_max + fs(s).part_off, dev[s],
                          sizeof(double) * fs(s).nparts));
      }
  }
};

FlowGroup::FlowGroup(const std::vector<FlowConfig>& cfgs, const std::vector<int>& devices)
    : g(std::make_unique<GImpl>()) {
  if (cfgs.empty()) throw std::invalid_argument("FlowGroup: no partitions");
  int cur = 0;
  CK(cudaGetDevice(&cur));
  if (!devices.empty() && devices.size() != cfgs.size())
    throw std::invalid_argument("FlowGroup: one device per partition (or none: all on the current device)");
  for (size_t i = 0; i < cfgs.size(); ++i) g->dev.push_back(devices.empty() ? cur : devices[i]);
  for (int d : g->dev)
    if (d != g->dev[0]) g->peer = true;
  for (size_t i = 0; i < cfgs.size(); ++i) {
    if (!cfgs[i].part) throw std::invalid_argument("FlowGroup: every partition needs FlowConfig::part = 1");
    g->on(static_cast<int>(i));
    g->owned.push_back(std::make_unique<Flow>(cfgs[i]));
    g->parts.push_back(g->owned.back().get());
  }
  std::vector<poisson3d::Solver*> ss;
  for (auto& f : g->parts) ss.push_back(f->poisson());
  g->pg = std::make_unique<poisson3d::Group>(ss, g->dev);  // checks that the partitions follow each other
  CK(cudaSetDevice(cur));
}

FlowGroup::FlowGroup(const std::vector<Flow*>& flows, const std::vector<int>& devices) : g(std::make_unique<GImpl>()) {
  if (flows.empty()) throw std::invalid_argument("FlowGroup: no partitions");
  int cur = 0;
  CK(cudaGetDevice(&cur));
  if (!devices.empty() && devices.size() != flows.size())
    throw std::invalid_argument("FlowGroup: one device per partition (or none: all on the current device)");
  for (size_t i = 0; i < flows.size(); ++i) g->dev.push_back(devices.empty() ? cur : devices[i]);
  for (int d : g->dev)
    if (d != g->dev[0]) g->peer = true;
  for (Flow* f : flows) {
    if (!f->im->f.c.part) throw std::invalid_argument("FlowGroup: every partition needs FlowConfig::part = 1");
    g->parts.push_back(f);
  }
  std::vector<poisson3d::Solver*> ss;
  for (Flow* f : g->parts) ss.push_back(f->poisson());
  g->pg = std::make_unique<poisson3d::Group>(ss, g->dev);
  CK(cudaSetDevice(cur));
}

FlowGroup::~FlowGroup() {
  if (!g) return;
  for (int k = 0; k < static_cast<int>(g->execs.size()); ++k) {
    g->on(g->lead(k));
    cudaGraphExecDestroy(g->execs[k]);
  }
  g->pg.reset();
  for (int p = 0; p < static_cast<int>(g->owned.size()); ++p) {
    g->on(p);
    g->owned[p].reset();
  }
}

int FlowGroup::parts() const { return g->n(); }
Flow& FlowGroup::part(int i) { return *g->parts.at(i); }
void FlowGroup::select(int i) const { g->on(i); }

void FlowGroup::prepare() {
  for (int p = 0; p < g->n(); ++p) {
    g->on(p);
    g->parts[p]->prepare();
  }
  g->gather_max_host();
  for (int k = 0; k < static_cast<int>(g->execs.size()); ++k) {
    g->on(g->lead(k));
    CK(cudaGraphExecDestroy(g->execs[k]));
  }
  g->execs.clear();
  g->build();
  g->prepared = true;
}

void FlowGroup::refresh() {
  for (int p = 0; p < g->n(); ++p) {
    g->on(p);
    g->parts[p]->refresh();
  }
  g->gather_max_host();
}

void FlowGroup::advance(int nsteps) {
  if (!g->prepared) throw std::logic_error("FlowGroup: prepare() first");
  for (int p = 0; p < g->n(); ++p) {
    g->on(p);
    CK(cudaDeviceSynchronize());
  }
  for (int i = 0; i < nsteps; ++i)
    for (int k = 0; k < static_cast<int>(g->execs.size()); ++k) {
      g->on(g->lead(k));
      CK(cudaGraphLaunch(g->execs[k], g->fs(g->lead(k)).s));
    }
  for (int k = 0; k < static_cast<int>(g->execs.size()); ++k) {
    g->on(g->lead(k));
    CK(cudaStreamSynchronize(g->fs(g->lead(k)).s));
  }
  if (g->pg->barrier_errors()) throw std::runtime_error("FlowGroup: a barrier wait timed out");
}

}  // namespace fluidcraft::step3d
