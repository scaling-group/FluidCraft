// Host orchestration of the 3D Poisson solver: buffers, the V-cycle, the CG loop as one
// CUDA graph with a conditional WHILE node, timing.

#include <cuda/atomic>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "coarse.cuh"
#include "reduce.cuh"
#include "fine.cuh"
#include "fine_fallback.cuh"
#include "fluidcraft/graph_compat.h"
#include "fluidcraft/poisson3d/poisson.h"

namespace fluidcraft::poisson3d {

namespace {

void check(cudaError_t e, const char* what, int line) {
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error at solver.cu:") + std::to_string(line) + " (" + what +
                             "): " + cudaGetErrorString(e));
  }
}
#define CK(x) check((x), #x, __LINE__)

struct Buf {
  void* p = nullptr;
  size_t bytes = 0;
  int elem = 0;
};

struct Rec {
  std::string name;
  int level;
  double bytes;
  std::function<void(cudaStream_t)> run;
  std::string tag;  // Config::part (MG2b): the coarse buffer this launch writes, for the Group's halo exchange
};

int64_t cells3(const int* n) { return static_cast<int64_t>(n[0]) * n[1] * n[2]; }

// Kernel variants, set through set("opt", float64 array)
// before or after prepare(); the default is the baseline kernels. Entries in order:
//   0 pre   1: fine pre-smoothing by strip::pre2 (same bits as pre)
//   1 post  1: fine post-smoothing by strip::post2 (same bits as post)
//   2 tx    tile width of pre2 in the float32 cycle (32 or 64; the float64 cycle uses 32 x 16)
//   3 coarse  1: coarse half-sweeps and residuals by the factorized kernel coarse::fac_tile on
//           the levels of at least 2^20 cells whose uniform stencil matches the tensor form (an
//           arithmetic change)
//   4 first   1: the first iteration of a solve from x = 0 skips what it does not need: init writes
//           r only (not x = 0 and z = 0), upd does not read x, post2 does not read z_old (same bits)
//   5 unr     unroll of the strip kernels' march: 6 (compile-time queue) or 2 (queue shifted by moves,
//           a third of the code); tx = 64 needs unr = 6
struct Opt {
  int pre = 0;
  int post = 0;
  int tx = 32;
  int coarse = 0;
  int first = 0;
  int unr = 6;
};

// 1D Galerkin of a constant stencil s (offsets -2..2) with the interpolation of the reference
// (fine 2I + t takes coarse I with weights 1/4, 3/4, 3/4, 1/4 for t = -1..2), halved: the 1D
// factor of the restriction P^T / 2 per halved direction.
void galerkin1(const double (&s)[5], double (&c)[5]) {
  const double w[4] = {0.25, 0.75, 0.75, 0.25};
  for (double& v : c) v = 0.0;
  for (int t = -1; t <= 2; ++t)
    for (int u = -1; u <= 2; ++u)
      for (int d = -2; d <= 2; ++d) {
        const int o = 2 * d + u - t;
        if (o >= -2 && o <= 2) c[d + 2] += 0.5 * w[t + 1] * s[o + 2] * w[u + 1];
      }
}

// Config::shift: the CG state of a solve that starts from the caller's x0, with the partial sums of
// b.b / diag and r.r / diag (fluidcraft.ref.helmholtz.make_solver); the flag for a graph or a host loop.
__global__ void cg_start_parts_any(const double* __restrict__ pbb, const double* __restrict__ prr, int nb, double tol,
                                   int maxiter, int flexible, CgState* st, unsigned long long handle, int* any) {
  __shared__ double sh[32];
  const double bb = fold(pbb, nb, sh);
  const double rr = fold(prr, nb, sh);
  if (threadIdx.x == 0) {
    CgState s{};
    s.bb = bb;
    s.rr = rr;
    const double bnorm = sqrt(bb);
    s.target = tol * (bnorm > 0.0 ? bnorm : 1.0);
    s.k = 0;
    s.maxiter = maxiter;
    s.flexible = flexible;
    s.active = (0 < maxiter) && (sqrt(s.rr) > s.target);
    *st = s;
    if (handle) cudaGraphSetConditional(handle, s.active ? 1u : 0u);
    if (any) *any = s.active;
  }
}

}  // namespace

struct Solver::Impl {
  Config c;
  cudaStream_t s = nullptr, s2 = nullptr;
  std::map<std::string, Buf> bufs;
  std::map<std::string, std::vector<unsigned char>> host_uni;  // uniform stencils (kernel parameters)
  int64_t cells = 0;
  int ntx = 0, ntiles = 0, lz = 0, nzc = 0, nb = 0, nb_init = 0;
  // Config::part: the folds run over the global partial sums (nb_fold, nbi_fold), this partition writes its own at
  // part_off and init_off; the linear kernels of the start cover the own cells only (cells_own). Without part the
  // folds equal nb, nb_init, the offsets 0 and cells_own = cells.
  int nb_fold = 0, nbi_fold = 0, part_off = 0, init_off = 0, nbi_own = 0;
  int64_t cells_own = 0;
  int explicit_last = 0;  // last coarse level smoothed explicitly
  int dense_level = 0;    // level solved densely (tail or coarsest)
  bool use_tail = false;
  double nonuni_cells = 0.0;
  // The fine level on the generic kernels (fine_fallback.cuh) instead of the streaming ones (fine.cuh): chosen when the
  // device's dynamic shared memory per block (smem_optin) is less than the streaming kernels of the cycle precision
  // ask for (fine_need), or forced by the environment variable FLUIDCRAFT_POISSON3D_FALLBACK=1 (0: never). strips_ok:
  // the strip variants (opt pre, post) fit too.
  bool generic = false;
  bool strips_ok = true;
  size_t smem_optin = 0, fine_need = 0;
  double* part = nullptr;
  double* part_init = nullptr;
  double* part_init2 = nullptr;  // Config::shift: the partial sums of r.r / diag of the start
  // Config::compatible: the live sums of the field projected, the projected field's dot partials, the live count
  double* part_c = nullptr;
  double* part_p = nullptr;
  double* live_n = nullptr;
  CgState* st = nullptr;
  int* any = nullptr;
  int* any_host = nullptr;
  // M-CG, the float64 cycle with stag_k > 0 only: the log of the solves that
  // stopped without converging (kCgLog entries of 6 doubles) and its counters (solves finished, entries written)
  double* cglog = nullptr;
  unsigned long long* cgcnt = nullptr;
  double* rec_x = nullptr;  // the iterate of the solve recorded last (record_body, record_start_x, Group)
  bool guard() const { return c.stag_k > 0 && !c.mg_f32; }
  cudaGraphExec_t exec = nullptr;
  bool prepared = false;
  bool recip_ready = false;  // Config::recip: "rdiag", "rdiag<k>" are filled (prepare)
  bool recording = false;
  Opt opt;
  // factorized coarse kernels: per level, the 1D factors, whether they reproduce the uploaded
  // uniform stencil, the axis-0 chunk, and the largest relative difference found
  coarse::Fac<double> fac[kMaxLevels] = {};
  bool fac_ok[kMaxLevels] = {};
  int fac_lz[kMaxLevels] = {};
  double fac_err[kMaxLevels] = {};
  std::vector<Rec> recs;
  std::string cur_tag;  // the tag of the next recorded launches (coarse_cycle sets it; Config::part, MG2b)

  explicit Impl(const Config& cfg) : c(cfg) {
    if (c.levels < 2 || c.levels > kMaxLevels) throw std::invalid_argument("levels must lie in [2, 12]");
    for (int d = 0; d < 3; ++d)
      if (c.n[d] != c.lshape[0][d]) throw std::invalid_argument("lshape[0] must equal n");
    if (c.n[1] % 32 || c.n[2] % 32) throw std::invalid_argument("axes 1 and 2 must be multiples of 32");
    if (!(c.coarsen[0][0] && c.coarsen[0][1] && c.coarsen[0][2]))
      throw std::invalid_argument("the fine level must halve every direction");
    for (int k = 1; k < c.levels; ++k)
      for (int d = 0; d < 3; ++d) {
        int want = c.coarsen[k - 1][d] ? c.lshape[k - 1][d] / 2 : c.lshape[k - 1][d];
        if (c.part && k == c.p_la && d == 0) want = c.p_n0 >> k;  // Config::part: levels p_la .. are global
        if (c.lshape[k][d] != want) throw std::invalid_argument("lshape does not follow coarsen");
        if (k < c.levels - 1 && c.lshape[k][2] % 2) throw std::invalid_argument("coarse axis 2 must be even");
      }
    cells = cells3(c.n);
    ntx = c.n[2] / 32;
    ntiles = ntx * (c.n[1] / 32);
    lz = c.lz;
    if (lz <= 0) {
      lz = 2;
      for (int cand : {128, 64, 32, 16, 8, 4, 2})
        if (c.n[0] % cand == 0 && static_cast<int64_t>(ntiles) * (c.n[0] / cand) >= 250) {
          lz = cand;
          break;
        }
      if (static_cast<int64_t>(ntiles) * (c.n[0] / lz) < 250) {
        for (int cand : {8, 4, 2})
          if (c.n[0] % cand == 0) {
            lz = cand;
            break;
          }
      }
    }
    if (lz % 2 || c.n[0] % lz || lz > 128) throw std::invalid_argument("lz must be even, at most 128 and divide n[0]");
    nzc = c.n[0] / lz;
    nb = ntiles * nzc;
    nb_init = static_cast<int>((cells + fine::kInitCells - 1) / fine::kInitCells);
    nb_fold = nb;
    nbi_fold = nbi_own = nb_init;
    cells_own = cells;
    if (c.part) {
      const int64_t plane = static_cast<int64_t>(c.n[1]) * c.n[2];
      if (c.bounded || c.compatible || c.wdev)  // MG3e1: the shift mode too
        throw std::invalid_argument("part: bounded = 0, compatible = 0, wdev = 0");
      // MG3c: a bounded axis 0 only with every coarse level global (their bounded transfers read global indices); the
      // fine level's own transfers are periodic, and the ring of halos reads the planes the undivided array wraps to
      if (!c.periodic[0] && c.p_la != 1)
        throw std::invalid_argument("part: a bounded axis 0 needs p_la = 1 (every coarse level global)");
      if (c.shift && c.p_la != 1)  // MG3e1: the coarse diagonals are uploaded global
        throw std::invalid_argument("part: shift = 1 needs p_la = 1 (every coarse level global)");
      if (c.p_la < 1 || c.p_la > c.levels - 1 || (c.p_la > 1 && (c.p_halo >> (c.p_la - 1)) < 4) ||
          (c.p_own % (1 << c.p_la)) || (c.p_start % (1 << c.p_la)) || (c.p_halo % (1 << c.p_la)))
        throw std::invalid_argument("part: 1 <= p_la < levels, a halo of at least 4 on level p_la - 1, p_own, "
                                    "p_start and p_halo multiples of 2^p_la");
      if (c.p_own <= 0 || c.p_halo < 8 || c.p_halo % 2 || c.p_own < c.p_halo || c.n[0] != c.p_own + 2 * c.p_halo)
        throw std::invalid_argument("part: n[0] = p_own + 2 p_halo, p_halo even and at least 8, p_own >= p_halo");
      if (c.p_own % lz || (2 * c.p_halo) % lz || c.p_n0 % lz || c.p_start % lz || c.p_start + c.p_own > c.p_n0)
        throw std::invalid_argument("part: p_own, 2 p_halo, p_start and p_n0 multiples of lz, p_start + p_own <= p_n0");
      if ((c.p_own * plane) % fine::kInitCells || (c.p_start * plane) % fine::kInitCells ||
          (c.p_n0 * plane) % fine::kInitCells)
        throw std::invalid_argument("part: p_own, p_start and p_n0 times n1 n2 multiples of 8192");
      nzc = c.p_own / lz;  // the fine kernels' chunks: the own planes only
      nb = ntiles * nzc;
      nb_fold = ntiles * (c.p_n0 / lz);
      part_off = ntiles * (c.p_start / lz);
      cells_own = static_cast<int64_t>(c.p_own) * plane;
      nbi_own = static_cast<int>(cells_own / fine::kInitCells);
      nbi_fold = static_cast<int>(static_cast<int64_t>(c.p_n0) * plane / fine::kInitCells);
      init_off = static_cast<int>(static_cast<int64_t>(c.p_start) * plane / fine::kInitCells);
    }
    use_tail = c.tail_level > 0;
    if (use_tail && c.tail_level >= c.levels - 1) throw std::invalid_argument("tail_level must be below the coarsest");
    if (c.bounded && c.graph) throw std::invalid_argument("bounded: the patch V-cycle is host-launched (graph = 0)");
    if (c.shift && c.bounded) throw std::invalid_argument("shift and bounded are separate modes");
    if (c.shift && use_tail) throw std::invalid_argument("shift: no tail matrix (the coarsest level's inverse only)");
    if (c.cphase && !c.shift) throw std::invalid_argument("cphase needs shift = 1");
    if (c.ctiled)
      for (int k = 1; k < c.levels - 1; ++k)
        if (c.ctile[k] >= 0 && !coarse::blocked(c.lshape[k][0], c.lshape[k][1], c.lshape[k][2]))
          throw std::invalid_argument("ctiled: a block-stored level must divide into 2 x 4 x 8 blocks");
    for (int d = 0; d < 3; ++d)
      if (c.periodic[d] != 0 && c.periodic[d] != 1) throw std::invalid_argument("periodic entries must be 0 or 1");
    if (!(c.periodic[0] && c.periodic[1] && c.periodic[2]) && c.bounded)
      throw std::invalid_argument("bounded directions (periodic = 0) do not go with the bounded patch mode (bounded = 1)");
    if (c.recip && !c.shift) throw std::invalid_argument("recip needs shift = 1");
    if (c.compatible != 0 && c.compatible != 1) throw std::invalid_argument("compatible must be 0 or 1");
    if (c.compatible && (c.mg_f32 || c.shift || c.bounded))
      throw std::invalid_argument("compatible needs the float64 cycle (mg_f32 = 0), shift = 0 and bounded = 0");
    dense_level = use_tail ? c.tail_level : c.levels - 1;
    explicit_last = dense_level - 1;

    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
    const int T = c.mg_f32 ? 4 : 8;
    choose_fine(T);
    alloc("rhs", cells, 8);
    alloc("x", cells, 8);
    alloc("r", cells, 8);
    alloc("pa", cells, 8);
    alloc("pb", cells, 8);
    alloc("z", cells, T);
    alloc("xmg", cells, T);
    if (generic) alloc("fbres", cells, T);  // the fine residual between the generic pre's sweeps and restriction
    alloc("w0", cells, 8);
    alloc("w1", cells, 8);
    alloc("w2", cells, 8);
    alloc("v0", cells, T);
    alloc("v1", cells, T);
    alloc("v2", cells, T);
    alloc("dead", cells, 1);
    alloc("uflag", static_cast<int64_t>(c.n[0]) * ntiles, 1);
    if (c.bounded) alloc("cdiag", cells, T);
    if (c.shift) {
      // h^2 s in the cycle precision ("cdiag", the V-cycle) and in float64 ("cdiag64", the CG);
      // "sdead" is the caller's mask of cells without an unknown (prepare copies it to "dead")
      alloc("cdiag", cells, T);
      alloc("cdiag64", cells, 8);
      alloc("sdead", cells, 1);
      if (c.recip) alloc("rdiag", cells, T);  // Config::recip, filled in prepare()
    }
    if (c.mg_f32) alloc("g32", cells, 4);
    if (c.part) {  // the local staging arrays of level p_la (Config::part; level 1 when p_la = 1: "g1s", "xb1s")
      const int L = c.p_la;
      const int64_t cl = static_cast<int64_t>(c.n[0] >> L) * (c.n[1] >> L) * (c.n[2] >> L);
      alloc("g" + std::to_string(L) + "s", cl, T);
      alloc("xb" + std::to_string(L) + "s", cl, T);
    }
    for (int k = 1; k < c.levels; ++k) {
      const int64_t ck = cells3(c.lshape[k]);
      const std::string K = std::to_string(k);
      alloc("xa" + K, ck, T);
      alloc("xb" + K, ck, T);
      alloc("g" + K, ck, T);
      alloc("res" + K, ck, T);
      if (k < c.levels - 1 && tile_stored(k)) {
        const int64_t wc = static_cast<int64_t>(c.ctile[k]) * coarse::kBlockCells;
        alloc("coef" + K, std::max<int64_t>(wc * kStencil, 1), T);
        alloc("diag" + K, std::max<int64_t>(wc, 1), T);
        alloc("live" + K, std::max<int64_t>(wc, 1), T);
        alloc("tslot" + K, cells3(c.lshape[k]) / coarse::kBlockCells, 4);
      } else if (k < c.levels - 1) {
        const int64_t wc = cells3(c.wwidth[k]);
        alloc("coef" + K, std::max<int64_t>(wc * kStencil, 1), T);
        alloc("diag" + K, std::max<int64_t>(wc, 1), T);
        alloc("live" + K, std::max<int64_t>(wc, 1), T);
      }
      if (k < c.levels - 1 && c.recip) alloc("rdiag" + K, static_cast<int64_t>(bufs.at("diag" + K).bytes / T), T);
    }
    if (c.wdev) {  // the device copy of the window starts (Config::wdev), from the Config
      if (c.ctiled) throw std::invalid_argument("wdev: the box windows only (ctiled = 0)");
      alloc("wstart", static_cast<int64_t>(kMaxLevels) * 3, 4);
      CK(cudaMemcpyAsync(ptr<int>("wstart"), &c.wstart[0][0], sizeof(int) * kMaxLevels * 3, cudaMemcpyHostToDevice, s));
    }
    const int64_t nc = cells3(c.lshape[c.levels - 1]);
    alloc("inv", nc * nc, T);
    alloc("null", nc, T);
    if (use_tail) {
      const int64_t nt = cells3(c.lshape[c.tail_level]);
      alloc("tail", nt * nt, T);
    }
    // partial sums: the 32 x 32 tile kernels use nb blocks; the strip kernels of the float64
    // cycle (32 x 16 tiles) use twice as many
    CK(cudaMalloc(&part, sizeof(double) * 2 * std::max(2 * std::max(nb, nb_fold), 1)));
    CK(cudaMalloc(&part_init, sizeof(double) * std::max(std::max(nb_init, nbi_fold), 1)));
    if (c.shift) CK(cudaMalloc(&part_init2, sizeof(double) * std::max(std::max(nb_init, nbi_fold), 1)));
    if (c.compatible) {
      CK(cudaMalloc(&part_c, sizeof(double) * std::max(nb_init, 1)));
      CK(cudaMalloc(&part_p, sizeof(double) * std::max(nb_init, 1)));
      CK(cudaMalloc(&live_n, sizeof(double)));
    }
    CK(cudaMalloc(&st, sizeof(CgState)));
    CK(cudaMemsetAsync(st, 0, sizeof(CgState), s));
    if (c.stag_k < 0 || (c.stag_k > 0 && !(c.accept >= 1.0)))
      throw std::invalid_argument("stag_k must be >= 0 and accept >= 1");
    if (guard()) {  // M-CG
      alloc("xbest", cells, 8);
      CK(cudaMalloc(&cglog, sizeof(double) * 6 * kCgLog));
      CK(cudaMalloc(&cgcnt, sizeof(unsigned long long) * 2));
      CK(cudaMemsetAsync(cgcnt, 0, sizeof(unsigned long long) * 2, s));
    }
    CK(cudaMalloc(&any, sizeof(int)));
    CK(cudaMallocHost(&any_host, sizeof(int)));
    // the zero fills (here and in alloc) are on this solver's stream and waited for: every later launch, on
    // whatever stream, finds them done
    CK(cudaStreamSynchronize(s));
  }

  ~Impl() {
    if (exec) cudaGraphExecDestroy(exec);
    for (auto& kv : bufs) cudaFree(kv.second.p);
    cudaFree(part);
    cudaFree(part_init);
    if (part_init2) cudaFree(part_init2);
    if (part_c) cudaFree(part_c);
    if (part_p) cudaFree(part_p);
    if (live_n) cudaFree(live_n);
    cudaFree(st);
    cudaFree(any);
    cudaFreeHost(any_host);
    if (cglog) cudaFree(cglog);
    if (cgcnt) cudaFree(cgcnt);
    if (s) cudaStreamDestroy(s);
    if (s2) cudaStreamDestroy(s2);
  }

  // The streaming fine-level kernels or the generic ones (see `generic`).
  void choose_fine(int tb) {
    int dev = 0, optin = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    smem_optin = static_cast<size_t>(optin);
    if (tb == 4)
      fine_need = std::max({fine::pre_smem_bytes<float>(), fine::post_smem_bytes<float>(),
                            fine::post_smem_bytes<float, float, 3>(), fine::dir_smem_bytes<float>()});
    else
      fine_need = std::max({fine::pre_smem_bytes<double>(), fine::post_smem_bytes<double>(),
                            fine::dir_smem_bytes<double>()});
    // beside the dynamic part, the kernels' static shared memory: the plane flags and a fold buffer
    constexpr size_t kStatic = fine::kMaxSteps + 32 * sizeof(double);
    generic = smem_optin < fine_need + kStatic;
    if (const char* e = std::getenv("FLUIDCRAFT_POISSON3D_FALLBACK")) {
      if (e[0] == '1') generic = true;
      if (e[0] == '0') generic = false;
    }
    if (generic && c.part)
      throw std::invalid_argument("the generic fine-level kernels (FLUIDCRAFT_POISSON3D_FALLBACK, or a GPU with less "
                                  "shared memory per block than the streaming kernels need) do not go with part");
  }

  void alloc(const std::string& name, int64_t n, int elem) {
    Buf b;
    b.bytes = static_cast<size_t>(n) * elem;
    b.elem = elem;
    CK(cudaMalloc(&b.p, std::max<size_t>(b.bytes, 16)));
    CK(cudaMemsetAsync(b.p, 0, std::max<size_t>(b.bytes, 16), s));  // waited for at the end of the constructor
    bufs[name] = b;
  }

  template <typename P = void>
  P* ptr(const std::string& name) const {
    auto it = bufs.find(name);
    if (it == bufs.end()) throw std::invalid_argument("no buffer " + name);
    return static_cast<P*>(it->second.p);
  }

  // ---------------------------------------------------------------- launches

  template <typename F>
  void launch(const std::string& name, int level, double bytes, cudaStream_t st_, F f) {
    if (recording) {
      recs.push_back({name, level, bytes, std::function<void(cudaStream_t)>(f), cur_tag});
      return;
    }
    f(st_);
    CK(cudaGetLastError());
  }

  template <typename T>
  fine::Geom<T> geom() const {
    fine::Geom<T> g;
    g.n0 = c.n[0];
    g.n1 = c.n[1];
    g.n2 = c.n[2];
    g.lz = lz;
    g.ntx = ntx;
    g.ntiles = ntiles;
    g.ih2 = static_cast<T>(1.0 / (c.h * c.h));
    g.diagu = static_cast<T>(6.0 / (c.h * c.h));
    g.invu = static_cast<T>(c.h * c.h / 6.0);
    if (sizeof(T) == 8) {
      g.w0 = reinterpret_cast<const T*>(ptr("w0"));
      g.w1 = reinterpret_cast<const T*>(ptr("w1"));
      g.w2 = reinterpret_cast<const T*>(ptr("w2"));
    } else {
      g.w0 = reinterpret_cast<const T*>(ptr("v0"));
      g.w1 = reinterpret_cast<const T*>(ptr("v1"));
      g.w2 = reinterpret_cast<const T*>(ptr("v2"));
    }
    g.dead = ptr<unsigned char>("dead");
    g.uflag = ptr<unsigned char>("uflag");
    // bounded: the extra diagonal is stored in the cycle precision only (the V-cycle reads it)
    if (c.bounded && static_cast<int>(sizeof(T)) == (c.mg_f32 ? 4 : 8)) g.cdiag = ptr<T>("cdiag");
    // shift: float64 kernels (the CG, a float64 cycle) read "cdiag64", a float32 cycle "cdiag"
    if (c.shift) g.cdiag = sizeof(T) == 8 ? ptr<T>("cdiag64") : ptr<T>("cdiag");
    if (c.cphase) {  // the phase constants in this precision: casts of the float64 numbers, as the stored copies
      g.pw = static_cast<T>(c.pw);
      g.pcd = static_cast<T>(c.pcd);
    }
    return g;
  }

  // weights of the V-cycle: float64 cycles read the float64 weights
  template <typename T>
  fine::Geom<T> geom_cycle() const {
    fine::Geom<T> g = geom<T>();
    if (sizeof(T) == 8) {
      g.w0 = reinterpret_cast<const T*>(ptr("w0"));
      g.w1 = reinterpret_cast<const T*>(ptr("w1"));
      g.w2 = reinterpret_cast<const T*>(ptr("w2"));
    }
    if (c.recip && recip_ready) g.rdiag = ptr<T>("rdiag");  // Config::recip: the cycle multiplies
    return g;
  }

  template <typename T, bool WD = false>
  coarse::Lev<T, WD> lev(int k) const {
    coarse::Lev<T, WD> L{};
    L.n0 = c.lshape[k][0];
    L.n1 = c.lshape[k][1];
    L.n2 = c.lshape[k][2];
    L.ws0 = c.wstart[k][0];
    L.ws1 = c.wstart[k][1];
    L.ws2 = c.wstart[k][2];
    L.ww0 = c.wwidth[k][0];
    L.ww1 = c.wwidth[k][1];
    L.ww2 = c.wwidth[k][2];
    L.wcells = cells3(c.wwidth[k]);
    const std::string K = std::to_string(k);
    L.coef = ptr<T>("coef" + K);
    L.diag = ptr<T>("diag" + K);
    L.live = ptr<T>("live" + K);
    L.tslot = nullptr;
    L.wsd = WD ? ptr<int>("wstart") + 3 * k : nullptr;  // Config::wdev: the WD instances read it
    if (k < c.levels - 1 && tile_stored(k)) {
      L.wcells = static_cast<int64_t>(c.ctile[k]) * coarse::kBlockCells;
      L.tslot = ptr<int>("tslot" + K);
    }
    auto it = host_uni.find("uni" + K);
    if (it != host_uni.end()) {
      if (it->second.size() != sizeof(T) * kStencil) throw std::invalid_argument("uni" + K + " has the wrong size");
      std::memcpy(L.uni, it->second.data(), sizeof(T) * kStencil);
    }
    if (c.recip && recip_ready && k < c.levels - 1) {  // Config::recip: the stored reciprocals
      L.rdiag = ptr<T>("rdiag" + K);
      L.urd = T(1) / L.uni[coarse::kCentre];
    }
    return L;
  }

  // Config::ctiled: level k stored by tiles
  bool tile_stored(int k) const { return c.ctiled && k >= 1 && c.ctile[k] >= 0; }

  coarse::Transfer transfer(int k) const {
    coarse::Transfer t;
    t.n0 = c.lshape[k][0];
    t.n1 = c.lshape[k][1];
    t.n2 = c.lshape[k][2];
    t.c0 = c.lshape[k + 1][0];
    t.c1 = c.lshape[k + 1][1];
    t.c2 = c.lshape[k + 1][2];
    if (c.part && c.p_la > 1 && k + 1 == c.p_la) t.c0 = c.lshape[k][0] / 2;  // MG2b: the local staging level
    t.f0 = c.coarsen[k][0];
    t.f1 = c.coarsen[k][1];
    t.f2 = c.coarsen[k][2];
    t.bnd = (c.periodic[0] ? 0 : 1) | (c.periodic[1] ? 0 : 2) | (c.periodic[2] ? 0 : 4);  // read by B = 2 only
    return t;
  }

  // Config::periodic: some direction bounded (the B = 2 transfers between coarse levels)
  bool axes_bounded() const { return !(c.periodic[0] && c.periodic[1] && c.periodic[2]); }

  dim3 fine_grid() const { return dim3(ntiles, nzc); }

  // ---------------------------------------------------------------- strip kernels (Opt)

  dim3 strip_grid(int tx, int ty) const {
    if (c.n[2] % tx || c.n[1] % ty) throw std::invalid_argument("the strip tiles must divide axes 1 and 2");
    return dim3((c.n[1] / ty) * (c.n[2] / tx), nzc);
  }

  // A strip variant larger than the device allows is not registered; the options that use it then refuse (vcycle).
  template <typename T, typename G, int TX, int TY, bool SK, int UNR = 6>
  void pre2_attr() {
    const size_t b = fine::strip::pre2_smem_bytes<T, G, TX, TY>();
    if (b > smem_optin) {
      strips_ok = false;
      return;
    }
    CK(cudaFuncSetAttribute(fine::strip::pre2<T, G, TX, TY, SK, UNR>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            static_cast<int>(b)));
  }
  template <typename T, int TX, int TY, bool SK, int UNR = 6>
  void post2_attr() {
    const size_t b = fine::strip::post2_smem_bytes<T, T, TX, TY>();
    if (b > smem_optin) {
      strips_ok = false;
      return;
    }
    CK(cudaFuncSetAttribute(fine::strip::post2<T, T, TX, TY, SK, UNR>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            static_cast<int>(b)));
  }

  // pre2 in the cycle precision T reading G: TX from opt.tx (float32 cycle), 32 x 16 tiles (float64)
  template <typename T, typename G, bool SK = false>
  void run_pre2(const fine::PreArgs<T, G>& a, cudaStream_t q) const {
    if (opt.unr == 2) {
      if constexpr (sizeof(T) == 4) {
        using C = fine::strip::PreCfg<32, 32>;
        fine::strip::pre2<T, G, 32, 32, SK, 2>
            <<<strip_grid(32, 32), C::L::THREADS, fine::strip::pre2_smem_bytes<T, G, 32, 32>(), q>>>(a);
      } else if constexpr (SK || sizeof(G) != 8) {
        throw std::logic_error("pre2 in the float64 cycle: float64 input, no timing experiments");
      } else {
        using C = fine::strip::PreCfg<32, 16>;
        fine::strip::pre2<T, G, 32, 16, false, 2>
            <<<strip_grid(32, 16), C::L::THREADS, fine::strip::pre2_smem_bytes<T, G, 32, 16>(), q>>>(a);
      }
      return;
    }
    if constexpr (sizeof(T) == 4) {
      if (opt.tx == 64) {
        using C = fine::strip::PreCfg<64, 32>;
        fine::strip::pre2<T, G, 64, 32, SK>
            <<<strip_grid(64, 32), C::L::THREADS, fine::strip::pre2_smem_bytes<T, G, 64, 32>(), q>>>(a);
      } else {
        using C = fine::strip::PreCfg<32, 32>;
        fine::strip::pre2<T, G, 32, 32, SK>
            <<<strip_grid(32, 32), C::L::THREADS, fine::strip::pre2_smem_bytes<T, G, 32, 32>(), q>>>(a);
      }
    } else if constexpr (SK || sizeof(G) != 8) {
      throw std::logic_error("pre2 in the float64 cycle: float64 input, no timing experiments");
    } else {
      using C = fine::strip::PreCfg<32, 16>;
      fine::strip::pre2<T, G, 32, 16, false>
          <<<strip_grid(32, 16), C::L::THREADS, fine::strip::pre2_smem_bytes<T, G, 32, 16>(), q>>>(a);
    }
  }

  template <typename T, bool SK = false>
  void run_post2(const fine::PostArgs<T, T>& a, cudaStream_t q) const {
    if (opt.unr == 2) {
      if constexpr (sizeof(T) == 4) {
        using C = fine::strip::PostCfg<32, 32>;
        fine::strip::post2<T, T, 32, 32, SK, 2>
            <<<strip_grid(32, 32), C::L::THREADS, fine::strip::post2_smem_bytes<T, T, 32, 32>(), q>>>(a);
      } else if constexpr (SK) {
        throw std::logic_error("post2 in the float64 cycle: no timing experiments");
      } else {
        using C = fine::strip::PostCfg<32, 16>;
        fine::strip::post2<T, T, 32, 16, false, 2>
            <<<strip_grid(32, 16), C::L::THREADS, fine::strip::post2_smem_bytes<T, T, 32, 16>(), q>>>(a);
      }
      return;
    }
    if constexpr (sizeof(T) == 4) {
      using C = fine::strip::PostCfg<32, 32>;
      fine::strip::post2<T, T, 32, 32, SK>
          <<<strip_grid(32, 32), C::L::THREADS, fine::strip::post2_smem_bytes<T, T, 32, 32>(), q>>>(a);
    } else if constexpr (SK) {
      throw std::logic_error("post2 in the float64 cycle: no timing experiments");
    } else {
      using C = fine::strip::PostCfg<32, 16>;
      fine::strip::post2<T, T, 32, 16, false>
          <<<strip_grid(32, 16), C::L::THREADS, fine::strip::post2_smem_bytes<T, T, 32, 16>(), q>>>(a);
    }
  }

  // blocks of the post kernel in use: its partial sums r.z and r.z_old
  int post_blocks() const {
    if (!opt.post) return nb_fold;  // nb_fold = nb without Config::part
    const dim3 g = c.mg_f32 ? strip_grid(32, 32) : strip_grid(32, 16);
    return static_cast<int>(g.x * g.y);
  }

  // ---------------------------------------------------------------- byte model

  double fine_bytes(const char* kind, int tb, int gb) const {
    const double n = static_cast<double>(cells), nu = nonuni_cells;
    const std::string k(kind);
    // Config::recip: every cell of pre and post also reads its stored reciprocal
    const double rd = recip_ready ? n * tb : 0.0;
    if (k == "pre") return n * (gb + tb + tb / 8.0) + nu * (3.0 * tb + 1.0) + rd;
    if (k == "post") return n * (8.0 + tb + tb / 8.0 + 2.0 * tb) + nu * (3.0 * tb + 1.0) + rd;
    if (k == "dir") return n * (tb + 16.0) + nu * 25.0;
    if (k == "upd") return n * 40.0 + nu * 25.0;
    if (k == "init") return n * (24.0 + tb);
    return 0.0;
  }

  // ---------------------------------------------------------------- the V-cycle

  // tiled coarse kernels on levels that divide into 4 x 8 x 32 tiles and are large enough
  bool use_tiles(int k) const {
    const int* n = c.lshape[k];
    if (c.part && k < c.p_la) {  // Config::part: the choice of the undivided level, so the same kernels run
      const int g[3] = {c.p_n0 >> k, n[1], n[2]};
      const bool t = coarse::tiled(g[0], g[1], g[2]) && cells3(g) >= 131072;
      if (t && !coarse::tiled(n[0], n[1], n[2])) throw std::invalid_argument("part: a local level is not tiled");
      return t;
    }
    return coarse::tiled(n[0], n[1], n[2]) && cells3(n) >= 131072;
  }

  template <typename T, bool WD = false>
  void hs_launch(int k, const coarse::Lev<T, WD>& L, int colour, const T* xin, const T* g, T* xout, double bytes,
                 cudaStream_t st_) {
    const int64_t ck = cells3(c.lshape[k]);
    if (use_fac(k)) {
      const coarse::Fac<T> F = fac_t<T>(k);
      const dim3 grid = fac_grid(k);
      const int lzc = fac_lz[k];
      launch("hs", k, bytes, st_, [=](cudaStream_t q) {
        coarse::fac_tile<T, 0><<<grid, coarse::kFThreads, coarse::fac_smem_bytes<T>(), q>>>(L, F, lzc, colour, xin, g,
                                                                                           xout);
      });
    } else if (use_tiles(k)) {
      const unsigned nt = static_cast<unsigned>(ck / coarse::kTileCells);
      launch("hs", k, bytes, st_, [=](cudaStream_t q) {
        coarse::hs_tile<T><<<nt, coarse::kTileThreads, 0, q>>>(L, colour, xin, g, xout);
      });
    } else {
      const unsigned gp = static_cast<unsigned>((ck / 2 + 255) / 256);
      launch("hs", k, bytes, st_,
             [=](cudaStream_t q) { coarse::hs<T><<<gp, 256, 0, q>>>(L, colour, xin, g, xout); });
    }
  }

  // WD = true (Config::wdev): the coarse kernels' instances that read the window starts from device memory
  template <typename T, bool WD = false>
  void coarse_cycle(cudaStream_t st_) {
    for (int k = 1; k <= explicit_last; ++k) {
      const std::string K = std::to_string(k);
      const coarse::Lev<T, WD> L = lev<T, WD>(k);
      T* xa = ptr<T>("xa" + K);
      T* xb = ptr<T>("xb" + K);
      T* g = ptr<T>("g" + K);
      T* res = ptr<T>("res" + K);
      const int64_t ck = cells3(c.lshape[k]);
      const double wc = static_cast<double>(L.wcells);
      const int bs = 256;
      const unsigned gc = static_cast<unsigned>((ck + bs - 1) / bs), gp = static_cast<unsigned>((ck / 2 + bs - 1) / bs);
      const double tb = sizeof(T);
      const bool dist = c.part && k < c.p_la;  // Config::part (MG2b): a distributed level, its outputs tagged
      const std::string ta = dist ? "xa" + K : "", tb_ = dist ? "xb" + K : "";
      cur_tag = ta;
      launch("hs_first", k, ck * 2 * tb + wc * 2 * tb, st_,
             [=](cudaStream_t q) { coarse::hs_first<T><<<gc, bs, 0, q>>>(L, g, xa); });
      const double hsb = ck * 3 * tb + wc * (kStencil / 2.0 + 2) * tb;
      cur_tag = tb_;
      hs_launch<T>(k, L, 1, xa, g, xb, hsb, st_);
      cur_tag = ta;
      hs_launch<T>(k, L, 0, xb, g, xa, hsb, st_);
      cur_tag = tb_;
      hs_launch<T>(k, L, 1, xa, g, xb, hsb, st_);
      cur_tag = dist ? "res" + K : "";
      if (use_fac(k)) {
        const coarse::Fac<T> F = fac_t<T>(k);
        const dim3 grid = fac_grid(k);
        const int lzc = fac_lz[k];
        launch("residual", k, ck * 3 * tb + wc * (kStencil + 1) * tb, st_, [=](cudaStream_t q) {
          coarse::fac_tile<T, 1><<<grid, coarse::kFThreads, coarse::fac_smem_bytes<T>(), q>>>(L, F, lzc, 0, xb, g, res);
        });
      } else if (use_tiles(k)) {
        const unsigned nt = static_cast<unsigned>(ck / coarse::kTileCells);
        launch("residual", k, ck * 3 * tb + wc * (kStencil + 1) * tb, st_, [=](cudaStream_t q) {
          coarse::residual_tile<T><<<nt, coarse::kTileThreads, 0, q>>>(L, xb, g, res);
        });
      } else {
        launch("residual", k, ck * 3 * tb + wc * (kStencil + 1) * tb, st_,
               [=](cudaStream_t q) { coarse::residual<T><<<gc, bs, 0, q>>>(L, xb, g, res); });
      }
      cur_tag = "";
      const coarse::Transfer tr = transfer(k);
      const int halved = tr.f0 + tr.f1 + tr.f2;
      const T scale = static_cast<T>(1.0 / (1 << halved));
      // Config::part (MG2b): from the last distributed level into the local staging array of level p_la
      const bool stage = c.part && c.p_la > 1 && k + 1 == c.p_la;
      const int64_t cn = stage ? static_cast<int64_t>(tr.c0) * tr.c1 * tr.c2 : cells3(c.lshape[k + 1]);
      T* gnext = ptr<T>(stage ? "g" + std::to_string(k + 1) + "s" : "g" + std::to_string(k + 1));
      if (c.bounded) {
        launch("restrict", k, ck * tb + cn * tb, st_, [=](cudaStream_t q) {
          coarse::restrict_res<T, 1><<<static_cast<unsigned>((cn + bs - 1) / bs), bs, 0, q>>>(tr, scale, res, gnext);
        });
        continue;
      }
      if (axes_bounded()) {
        launch("restrict", k, ck * tb + cn * tb, st_, [=](cudaStream_t q) {
          coarse::restrict_res<T, 2><<<static_cast<unsigned>((cn + bs - 1) / bs), bs, 0, q>>>(tr, scale, res, gnext);
        });
        continue;
      }
      launch("restrict", k, ck * tb + cn * tb, st_, [=](cudaStream_t q) {
        coarse::restrict_res<T><<<static_cast<unsigned>((cn + bs - 1) / bs), bs, 0, q>>>(tr, scale, res, gnext);
      });
    }
    // dense level: tail matrix or coarsest inverse; the result goes to its xb
    {
      const int k = dense_level;
      const std::string K = std::to_string(k);
      const int n = static_cast<int>(cells3(c.lshape[k]));
      T* g = ptr<T>("g" + K);
      T* xb = ptr<T>("xb" + K);
      if (use_tail) {
        const T* M = ptr<T>("tail");
        launch("tail", k, static_cast<double>(n) * n * sizeof(T), st_, [=](cudaStream_t q) {
          coarse::tail_gemv<T><<<(n * 32 + 255) / 256, 256, 0, q>>>(n, M, g, xb);
        });
      } else {
        const T* inv = ptr<T>("inv");
        const T* nul = ptr<T>("null");
        const int threads = std::min(1024, std::max(32, ((n + 7) / 8 + 31) / 32 * 32));
        launch("dense", k, static_cast<double>(n) * n * sizeof(T), st_, [=](cudaStream_t q) {
          coarse::dense<T><<<1, threads, n * sizeof(T), q>>>(n, inv, nul, g, xb);
        });
      }
    }
    for (int k = explicit_last; k >= 1; --k) {
      const std::string K = std::to_string(k);
      const coarse::Lev<T, WD> L = lev<T, WD>(k);
      T* xa = ptr<T>("xa" + K);
      T* xb = ptr<T>("xb" + K);
      T* g = ptr<T>("g" + K);
      const bool stage = c.part && c.p_la > 1 && k + 1 == c.p_la;  // Config::part (MG2b): the local staging array
      const T* enext = ptr<T>(stage ? "xb" + std::to_string(k + 1) + "s" : "xb" + std::to_string(k + 1));
      const bool dist = c.part && k < c.p_la;
      cur_tag = dist ? "xb" + K : "";
      const int64_t ck = cells3(c.lshape[k]);
      const double wc = static_cast<double>(L.wcells);
      const int bs = 256;
      const unsigned gc = static_cast<unsigned>((ck + bs - 1) / bs), gp = static_cast<unsigned>((ck / 2 + bs - 1) / bs);
      const double tb = sizeof(T);
      const coarse::Transfer tr = transfer(k);
      if (c.bounded)
        launch("prolong", k, ck * 2 * tb + cells3(c.lshape[k + 1]) * tb, st_,
               [=](cudaStream_t q) { coarse::prolong_add<T, 1><<<gc, bs, 0, q>>>(L, tr, enext, xb); });
      else if (axes_bounded())
        launch("prolong", k, ck * 2 * tb + cells3(c.lshape[k + 1]) * tb, st_,
               [=](cudaStream_t q) { coarse::prolong_add<T, 2><<<gc, bs, 0, q>>>(L, tr, enext, xb); });
      else
      launch("prolong", k, ck * 2 * tb + cells3(c.lshape[k + 1]) * tb, st_,
             [=](cudaStream_t q) { coarse::prolong_add<T><<<gc, bs, 0, q>>>(L, tr, enext, xb); });
      const double hsb = ck * 3 * tb + wc * (kStencil / 2.0 + 2) * tb;
      (void)gp;
      const std::string ta = dist ? "xa" + K : "", tb_ = dist ? "xb" + K : "";
      cur_tag = ta;
      hs_launch<T>(k, L, 1, xb, g, xa, hsb, st_);
      cur_tag = tb_;
      hs_launch<T>(k, L, 0, xa, g, xb, hsb, st_);
      cur_tag = ta;
      hs_launch<T>(k, L, 1, xb, g, xa, hsb, st_);
      cur_tag = tb_;
      hs_launch<T>(k, L, 0, xa, g, xb, hsb, st_);
      cur_tag = "";
    }
  }

  // ---------------------------------------------------------------- the generic fine level (fine_fallback.cuh)

  static int gen_blocks(int64_t n) {
    const int64_t b = (n + fine::fallback::kThreads - 1) / fine::fallback::kThreads;
    return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(b, 65535)));
  }

  // The V-cycle with the generic fine level: pre (four half-sweeps, residual, restriction), the coarse levels as
  // with the streaming kernels, post (r.z_old, prolongation, four half-sweeps, r.z). B, R: as pre and post.
  template <typename T, int B, int R>
  void vcycle_generic_t(cudaStream_t st_) {
    namespace fallback = fine::fallback;
    const fine::Geom<T> f = geom_cycle<T>();
    const double* r = ptr<double>("r");
    T* xmg = ptr<T>("xmg");
    T* res = ptr<T>("fbres");
    T* gc = ptr<T>("g1");
    T* z = ptr<T>("z");
    const T* ec = ptr<T>("xb1");
    const int64_t n = cells;
    const int nbk = gen_blocks(n), nbc = gen_blocks(n / 8);
    constexpr int NT = fallback::kThreads;
    launch("pre_g1", 0, 0.0, st_, [=](cudaStream_t q) { fallback::hs<T, B, R, 1><<<nbk, NT, 0, q>>>(f, r, xmg, 0); });
    for (int col : {1, 0, 1})
      launch("pre_g", 0, 0.0, st_, [=](cudaStream_t q) { fallback::hs<T, B, R, 0><<<nbk, NT, 0, q>>>(f, r, xmg, col); });
    launch("pre_res", 0, 0.0, st_, [=](cudaStream_t q) { fallback::residual<T, B><<<nbk, NT, 0, q>>>(f, r, xmg, res); });
    launch("pre_restrict", 0, 0.0, st_,
           [=](cudaStream_t q) { fallback::restrict_fine<T><<<nbc, NT, 0, q>>>(f, res, gc); });
    if (c.wdev) coarse_cycle<T, true>(st_);
    else coarse_cycle<T>(st_);
    double* pz = part + part_off;
    const int nbp = post_blocks();
    launch("post_rzo", 0, 0.0, st_, [=](cudaStream_t q) { fallback::dot<T><<<nbp, NT, 0, q>>>(n, r, z, pz + nbp); });
    launch("post_prolong", 0, 0.0, st_, [=](cudaStream_t q) { fallback::prolong<T><<<nbk, NT, 0, q>>>(f, xmg, ec, z); });
    for (int col : {1, 0, 1, 0})
      launch("post_g", 0, 0.0, st_, [=](cudaStream_t q) { fallback::hs<T, B, R, 0><<<nbk, NT, 0, q>>>(f, r, z, col); });
    launch("post_rz", 0, 0.0, st_, [=](cudaStream_t q) { fallback::dot<T><<<nbp, NT, 0, q>>>(n, r, z, pz); });
  }

  template <typename T>
  void vcycle_generic(cudaStream_t st_) {
    if (!(c.bounded || c.shift)) vcycle_generic_t<T, 0, 0>(st_);
    else if (geom_cycle<T>().rdiag) vcycle_generic_t<T, 1, 1>(st_);
    else vcycle_generic_t<T, 1, 0>(st_);
  }

  template <typename T>
  void vcycle(cudaStream_t st_) {
    if (generic) {
      vcycle_generic<T>(st_);
      return;
    }
    if ((opt.pre || opt.post) && !strips_ok)
      throw std::logic_error("the strip kernels (options pre, post) need more shared memory per block than this GPU "
                             "allows");
    fine::PreArgs<T, double> pa;
    pa.f = geom_cycle<T>();
    pa.g = ptr<double>("r");
    pa.xmg = ptr<T>("xmg");
    pa.gc = ptr<T>(c.part && c.p_la == 1 ? "g1s" : "g1");
    pa.skip = 0;
    const dim3 grid = fine_grid();
    const size_t smem_pre = fine::pre_smem_bytes<T>();
    if (c.bounded || c.shift) {  // the base kernels with the extra diagonal (B = 1); the coarse levels as below
      if (opt.pre || opt.post || opt.coarse || opt.first)
        throw std::logic_error("bounded, shift: only the default kernel variants");
      if (pa.f.rdiag)  // Config::recip: the R = 1 instances
        launch("pre", 0, fine_bytes("pre", sizeof(T), 8), st_, [=](cudaStream_t q) {
          fine::pre<T, double, 1, 1><<<grid, fine::kPreThreads, smem_pre, q>>>(pa);
        });
      else
      launch("pre", 0, fine_bytes("pre", sizeof(T), 8), st_, [=](cudaStream_t q) {
        fine::pre<T, double, 1><<<grid, fine::kPreThreads, smem_pre, q>>>(pa);
      });
      if (c.wdev) coarse_cycle<T, true>(st_);
    else coarse_cycle<T>(st_);
      fine::PostArgs<T, T> pb;
      pb.f = geom_cycle<T>();
      pb.r = ptr<double>("r");
      pb.xmg = ptr<T>("xmg");
      pb.ec = ptr<T>(c.part && c.p_la == 1 ? "xb1s" : "xb1");  // Config::part (MG3e1): the staged correction
      pb.z = ptr<T>("z");
      pb.part = part + part_off;
      pb.nb = post_blocks();
      pb.skip = 0;
      pb.st = st;
      pb.first = 0;
      const size_t smem_pb = fine::post_smem_bytes<T>();
      if (pb.f.rdiag)
        launch("post", 0, fine_bytes("post", sizeof(T), 8), st_, [=](cudaStream_t q) {
          fine::post<T, T, fine::kPostPD, 1, 1><<<grid, fine::kPostThreads, smem_pb, q>>>(pb);
        });
      else
      launch("post", 0, fine_bytes("post", sizeof(T), 8), st_, [=](cudaStream_t q) {
        fine::post<T, T, fine::kPostPD, 1><<<grid, fine::kPostThreads, smem_pb, q>>>(pb);
      });
      return;
    }
    if (opt.pre) {
      launch("pre", 0, fine_bytes("pre", sizeof(T), 8), st_, [=](cudaStream_t q) { run_pre2<T, double>(pa, q); });
    } else {
      launch("pre", 0, fine_bytes("pre", sizeof(T), 8), st_, [=](cudaStream_t q) {
        fine::pre<T, double><<<grid, fine::kPreThreads, smem_pre, q>>>(pa);
      });
    }
    if (c.wdev) coarse_cycle<T, true>(st_);
    else coarse_cycle<T>(st_);
    fine::PostArgs<T, T> po;
    po.f = geom_cycle<T>();
    po.r = ptr<double>("r");
    po.xmg = ptr<T>("xmg");
    po.ec = ptr<T>(c.part && c.p_la == 1 ? "xb1s" : "xb1");
    po.z = ptr<T>("z");
    po.part = part + part_off;
    po.nb = post_blocks();
    po.skip = 0;
    po.st = st;
    po.first = opt.first;
    const size_t smem_post = fine::post_smem_bytes<T>();
    if (opt.post) {
      launch("post", 0, fine_bytes("post", sizeof(T), 8), st_, [=](cudaStream_t q) { run_post2<T>(po, q); });
    } else {
      launch("post", 0, fine_bytes("post", sizeof(T), 8), st_, [=](cudaStream_t q) {
        fine::post<T, T><<<grid, fine::kPostThreads, smem_post, q>>>(po);
      });
    }
  }

  // Config::compatible: the live count from the dead mask (after prepare_t's or refresh_weights' prep_cells)
  void live_count(cudaStream_t q) {
    const int64_t n = cells;
    const unsigned char* dead = ptr<unsigned char>("dead");
    double* pc = part_c;
    double* out = live_n;
    const int nbi = nb_init;
    fine::live_sum<<<nbi, 256, 0, q>>>(n, nullptr, dead, pc);
    CK(cudaGetLastError());
    fine::live_fold<<<1, 256, 0, q>>>(pc, nbi, out);
    CK(cudaGetLastError());
  }

  // Config::compatible: v -= its live mean on the live cells; part_p = the partial sums of v.w (w = nullptr: v.v)
  void project(cudaStream_t st_, const char* name, double* v, const double* w) {
    const int64_t n = cells;
    const unsigned char* dead = ptr<unsigned char>("dead");
    double* pc = part_c;
    double* pp = part_p;
    const double* cnt = live_n;
    const int nbi = nb_init;
    launch(std::string(name) + "_sum", 0, 9.0 * static_cast<double>(n), st_,
           [=](cudaStream_t q) { fine::live_sum<<<nbi, 256, 0, q>>>(n, v, dead, pc); });
    launch(std::string(name) + "_shift", 0, (w ? 25.0 : 17.0) * static_cast<double>(n), st_,
           [=](cudaStream_t q) { fine::live_shift<<<nbi, 256, 0, q>>>(n, v, dead, pc, nbi, cnt, w, pp); });
  }

  template <typename T>
  void body(cudaStream_t st_, unsigned long long handle) {
    vcycle<T>(st_);
    double* pt = part;
    CgState* cs = st;
    const int nbb = nb_fold;
    const int nbp = post_blocks();
    const bool cm = c.compatible != 0;
    double* pp = part_p;
    const int nbi = nb_init;
    if (cm) {
      // z = project(M r), r.z from the projected z (fluidcraft.ref.poisson.solve_weighted, compatible); float64 cycle
      if constexpr (sizeof(T) == sizeof(double)) {
        project(st_, "proj_z", reinterpret_cast<double*>(ptr<T>("z")), ptr<double>("r"));
      } else {
        throw std::logic_error("compatible needs the float64 cycle");
      }
      launch("cg_beta", 0, 0.0, st_, [=](cudaStream_t q) { cg_beta<<<1, 256, 0, q>>>(pp, nbi, cs); });
    } else {
      launch("cg_beta", 0, 0.0, st_, [=](cudaStream_t q) { cg_beta<<<1, 256, 0, q>>>(pt, nbp, cs); });
    }
    fine::DirArgs<T> da;
    da.f = geom<double>();
    da.z = ptr<T>("z");
    da.pa = ptr<double>("pa");
    da.pb = ptr<double>("pb");
    da.st = st;
    da.part = part + part_off;
    const dim3 grid = fine_grid();
    const size_t smem_dir = fine::dir_smem_bytes<T>();
    const bool sh = c.shift != 0;
    if (generic) {  // p = z + beta p_old, then the partial sums of p.Kp into the same nb entries
      const int64_t n = cells;
      const int nbk = gen_blocks(n), nbd = nb;
      const fine::DirArgs<T> d = da;
      launch("dir_p", 0, 0.0, st_, [=](cudaStream_t q) {
        fine::fallback::dir_p<T><<<nbk, fine::fallback::kThreads, 0, q>>>(n, d.st, d.z, d.pa, d.pb);
      });
      launch("dir_pkp", 0, 0.0, st_, [=](cudaStream_t q) {
        if (sh) fine::fallback::dir_pkp<1><<<nbd, fine::fallback::kThreads, 0, q>>>(d.f, d.st, d.pa, d.pb, d.part);
        else fine::fallback::dir_pkp<0><<<nbd, fine::fallback::kThreads, 0, q>>>(d.f, d.st, d.pa, d.pb, d.part);
      });
    } else {
    launch("dir", 0, fine_bytes("dir", sizeof(T), 8), st_, [=](cudaStream_t q) {
      if (sh) fine::dir<T, 1><<<grid, fine::kCgThreads, smem_dir, q>>>(da);
      else fine::dir<T><<<grid, fine::kCgThreads, smem_dir, q>>>(da);
    });
    }
    launch("cg_alpha", 0, 0.0, st_, [=](cudaStream_t q) { cg_alpha<<<1, 256, 0, q>>>(pt, nbb, cs); });
    fine::UpdArgs ua;
    ua.f = geom<double>();
    ua.pa = ptr<double>("pa");
    ua.pb = ptr<double>("pb");
    ua.x = ptr<double>("x");
    ua.r = ptr<double>("r");
    ua.st = st;
    ua.part = part + part_off;
    ua.first = opt.first;
    launch("upd", 0, fine_bytes("upd", sizeof(T), 8), st_, [=](cudaStream_t q) {
      if (sh) fine::upd<1><<<grid, fine::kCgThreads, 0, q>>>(ua);
      else fine::upd<0><<<grid, fine::kCgThreads, 0, q>>>(ua);
    });
    int* anyp = handle ? nullptr : any;
    const int stag = guard() ? c.stag_k : 0;
    const double acc = c.accept;
    if (cm) {  // r = project(r - alpha K p), r.r from the projected r
      project(st_, "proj_r", ptr<double>("r"), nullptr);
      launch("cg_check", 0, 0.0, st_,
             [=](cudaStream_t q) { cg_check<<<1, 256, 0, q>>>(pp, nbi, cs, handle, anyp, stag, acc); });
    } else {
      launch("cg_check", 0, 0.0, st_,
             [=](cudaStream_t q) { cg_check<<<1, 256, 0, q>>>(pt, nbb, cs, handle, anyp, stag, acc); });
    }
    if (stag > 0) {  // M-CG: x to "xbest" when cg_check marked it (returns at once otherwise)
      const double* x = ptr<double>("x");
      double* xb = ptr<double>("xbest");
      const int64_t n = cells;
      launch("cg_save", 0, 0.0, st_, [=](cudaStream_t q) { cg_save<<<kCgCopyBlocks, 256, 0, q>>>(cs, x, xb, n); });
    }
  }

  // M-CG: after the loop of a solve with the iterate x: the log entry of a solve that stopped without converging, and
  // the best iterate copied back into x when it is within accept times the target
  void finish(cudaStream_t st_, double* x) {
    if (!guard()) return;
    CgState* cs = st;
    double* lg = cglog;
    unsigned long long* cn = cgcnt;
    const double acc = c.accept;
    launch("cg_finish", 0, 0.0, st_, [=](cudaStream_t q) { cg_finish<<<1, 32, 0, q>>>(cs, acc, lg, cn); });
    const double* xb = ptr<double>("xbest");
    const int64_t n = cells;
    launch("cg_restore", 0, 0.0, st_, [=](cudaStream_t q) { cg_restore<<<kCgCopyBlocks, 256, 0, q>>>(cs, xb, x, n); });
  }

  template <typename T>
  void start(cudaStream_t st_, unsigned long long handle) {
    const int64_t n = cells;
    const double* rhs = ptr<double>("rhs");
    double* x = ptr<double>("x");
    double* r = ptr<double>("r");
    T* z = ptr<T>("z");
    double* pi = part_init;
    const int nbi = nb_init;
    if (c.shift) {  // A x = rhs from the x0 in x; the scaled partial sums go to cg_start_parts
      const fine::Geom<double> f = geom<double>();
      double* pi2 = part_init2;
      // Config::part (MG3e1): the own cells (nbi_own blocks of 8192, the first own cells of the arrays), the partial
      // sums at this partition's place, the fold over all of them (without part: nbi_own = nbi_fold = nb_init)
      const int nbo = nbi_own, nbf = nbi_fold;
      double* pio = pi + init_off;
      double* pio2 = pi2 + init_off;
      launch("init", 0, fine_bytes("init", sizeof(T), 8) + 16.0 * static_cast<double>(n), st_, [=](cudaStream_t q) {
        fine::init_shift<<<nbo, 256, 0, q>>>(f, rhs, x, r, z, static_cast<int>(sizeof(T)), pio, pio2);
      });
      const double tol = c.tol;
      const int maxiter = c.maxiter, flexible = c.mg_f32;
      CgState* cs = st;
      launch("cg_start", 0, 0.0, st_, [=](cudaStream_t q) {
        cg_start_parts_any<<<1, 256, 0, q>>>(pi, pi2, nbf, tol, maxiter, flexible, cs, handle, handle ? nullptr : any);
      });
      return;
    }
    // Config::part: the own cells (the first cells_own of the arrays) and this partition's place in part_init
    const int64_t no = cells_own;
    const int nbo = nbi_own;
    double* pio = pi + init_off;
    if (opt.first) {
      launch("init", 0, 16.0 * static_cast<double>(n), st_,
             [=](cudaStream_t q) { fine::init_r<<<nbo, 256, 0, q>>>(no, rhs, r, pio); });
    } else {
      launch("init", 0, fine_bytes("init", sizeof(T), 8), st_,
             [=](cudaStream_t q) { fine::init<T><<<nbo, 256, 0, q>>>(no, rhs, x, r, z, pio); });
    }
    const double tol = c.tol;
    const int maxiter = c.maxiter, flexible = c.mg_f32;
    CgState* cs = st;
    int* anyp = handle ? nullptr : any;
    if (c.compatible) {  // r = project(b), r.r from it; b.b from the init's partial sums; x = 0
      project(st_, "proj_r0", r, nullptr);
      double* pp = part_p;
      launch("cg_start", 0, 0.0, st_, [=](cudaStream_t q) {
        cg_start2<<<1, 256, 0, q>>>(pi, nbi, pp, nbi, tol, maxiter, flexible, 1, cs, handle, anyp);
      });
      return;
    }
    const int nbf = nbi_fold;
    launch("cg_start", 0, 0.0, st_, [=](cudaStream_t q) {
      cg_start<<<1, 256, 0, q>>>(pi, nbf, tol, maxiter, flexible, cs, handle, anyp);
    });
  }

  template <typename T>
  void build_graph() {
    if (exec) {
      CK(cudaGraphExecDestroy(exec));
      exec = nullptr;
    }
    cudaGraph_t graph;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
    try {
      cudaStreamCaptureStatus cst;
      cudaGraph_t cap = nullptr;
      const cudaGraphNode_t* deps = nullptr;
      size_t nd = 0;
      CK(fluidcraft::capture_info(s, &cst, &cap, &deps, &nd));
      cudaGraphConditionalHandle h;
      CK(cudaGraphConditionalHandleCreate(&h, cap, 0, 0));
      start<T>(s, h);
      CK(fluidcraft::capture_info(s, &cst, &cap, &deps, &nd));
      cudaGraphNodeParams np{};
      np.type = cudaGraphNodeTypeConditional;
      np.conditional.handle = h;
      np.conditional.type = cudaGraphCondTypeWhile;
      np.conditional.size = 1;
      cudaGraphNode_t node;
      CK(fluidcraft::graph_add_node(&node, cap, deps, nd, &np));
      CK(fluidcraft::update_capture_dependencies(s, &node, 1, cudaStreamSetCaptureDependencies));
      cudaGraph_t bodyg = np.conditional.phGraph_out[0];
      CK(cudaStreamBeginCaptureToGraph(s2, bodyg, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed));
      body<T>(s2, h);
      CK(cudaStreamEndCapture(s2, &bodyg));
      finish(s, ptr<double>("x"));
      CK(cudaStreamEndCapture(s, &graph));
    } catch (...) {
      end_captures();
      throw;
    }
    CK(cudaGraphInstantiate(&exec, graph, 0));
    CK(cudaGraphDestroy(graph));
  }

  // leave both streams out of capture after an error inside a capture, then clear the error
  void end_captures() {
    for (cudaStream_t q : {s2, s}) {
      cudaStreamCaptureStatus st2 = cudaStreamCaptureStatusNone;
      cudaStreamIsCapturing(q, &st2);
      if (st2 != cudaStreamCaptureStatusNone) {
        cudaGraph_t junk = nullptr;
        cudaStreamEndCapture(q, &junk);
        if (junk) cudaGraphDestroy(junk);
      }
    }
    cudaGetLastError();
  }

  template <typename T>
  void set_attributes() {
    if (generic) return;  // the generic fine level needs no opt-in (its kernels use 256 bytes of static memory)
    CK(cudaFuncSetAttribute(fine::pre<T, double>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            static_cast<int>(fine::pre_smem_bytes<T>())));
    CK(cudaFuncSetAttribute(fine::pre<T, float>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            static_cast<int>(fine::pre_smem_bytes<T>())));
    CK(cudaFuncSetAttribute(fine::post<T, T>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            static_cast<int>(fine::post_smem_bytes<T>())));
    if (sizeof(T) == 4)  // the float64 cycle does not fit three staging slots
      CK(cudaFuncSetAttribute(fine::post<T, T, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(fine::post_smem_bytes<T, T, 3>())));
    CK(cudaFuncSetAttribute(fine::dir<T>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            static_cast<int>(fine::dir_smem_bytes<T>())));
    if (c.shift)
      CK(cudaFuncSetAttribute(fine::dir<T, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(fine::dir_smem_bytes<T>())));
    if (c.bounded || c.shift) {
      CK(cudaFuncSetAttribute(fine::pre<T, double, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(fine::pre_smem_bytes<T>())));
      CK(cudaFuncSetAttribute(fine::post<T, T, fine::kPostPD, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(fine::post_smem_bytes<T>())));
    }
    if (c.recip) {  // the R = 1 instances (Config::recip)
      CK(cudaFuncSetAttribute(fine::pre<T, double, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(fine::pre_smem_bytes<T>())));
      CK(cudaFuncSetAttribute(fine::post<T, T, fine::kPostPD, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(fine::post_smem_bytes<T>())));
    }
    if constexpr (sizeof(T) == 4) {
      pre2_attr<T, double, 32, 32, false>();
      pre2_attr<T, double, 32, 32, true>();
      pre2_attr<T, float, 32, 32, false>();
      pre2_attr<T, double, 64, 32, false>();
      pre2_attr<T, double, 64, 32, true>();
      pre2_attr<T, float, 64, 32, false>();
      post2_attr<T, 32, 32, false>();
      post2_attr<T, 32, 32, true>();
      pre2_attr<T, double, 32, 32, false, 2>();
      pre2_attr<T, double, 32, 32, true, 2>();
      pre2_attr<T, float, 32, 32, false, 2>();
      post2_attr<T, 32, 32, false, 2>();
      post2_attr<T, 32, 32, true, 2>();
    } else {
      pre2_attr<T, double, 32, 16, false>();
      post2_attr<T, 32, 16, false>();
      pre2_attr<T, double, 32, 16, false, 2>();
      post2_attr<T, 32, 16, false, 2>();
    }
  }

  template <typename T>
  void prepare_t() {
    set_attributes<T>();
    const double* w0 = ptr<double>("w0");
    const double* w1 = ptr<double>("w1");
    const double* w2 = ptr<double>("w2");
    fine::prep_cells<T><<<1024, 256, 0, s>>>(c.n[0], c.n[1], c.n[2], w0, w1, w2, ptr<unsigned char>("dead"),
                                             ptr<T>("v0"), ptr<T>("v1"), ptr<T>("v2"));
    CK(cudaGetLastError());
    fine::prep_flags<<<dim3(ntiles, c.n[0]), 256, 0, s>>>(c.n[0], c.n[1], c.n[2], ntx, w0, w1, w2,
                                                          ptr<unsigned char>("uflag"));
    CK(cudaGetLastError());
    if (c.shift) {
      // the caller's live cells (a cell with a zeroth-order term and no open face is live), and no
      // unit-weight shortcut: every cell carries its own diagonal
      CK(cudaMemcpyAsync(ptr("dead"), ptr("sdead"), static_cast<size_t>(cells), cudaMemcpyDeviceToDevice, s));
      CK(cudaMemsetAsync(ptr("uflag"), 0, static_cast<size_t>(c.n[0]) * ntiles, s));
      if (c.cphase) {  // the planes of one phase: uflag = 2 (the B = 1 kernels' constant cells)
        fine::prep_phase<<<dim3(ntiles, c.n[0]), 256, 0, s>>>(c.n[0], c.n[1], c.n[2], ntx, w0, w1, w2,
                                                              ptr<double>("cdiag64"), ptr<unsigned char>("dead"), c.pw,
                                                              c.pcd, ptr<unsigned char>("uflag"));
        CK(cudaGetLastError());
      }
      if (c.recip) {  // Config::recip: the reciprocals of the fine and the coarse diagonals, in the cycle precision
        fine::prep_rdiag<T><<<1024, 256, 0, s>>>(geom_cycle<T>(), ptr<T>("rdiag"));
        CK(cudaGetLastError());
        for (int k = 1; k < c.levels - 1; ++k) {
          const std::string K = std::to_string(k);
          const int64_t nd = static_cast<int64_t>(bufs.at("diag" + K).bytes / sizeof(T));
          coarse::recip<T><<<256, 256, 0, s>>>(nd, ptr<T>("diag" + K), ptr<T>("rdiag" + K));
          CK(cudaGetLastError());
        }
        recip_ready = true;
      }
    }
    if (c.compatible) live_count(s);
    CK(cudaStreamSynchronize(s));
    std::vector<unsigned char> fl(static_cast<size_t>(c.n[0]) * ntiles);
    CK(cudaMemcpy(fl.data(), ptr("uflag"), fl.size(), cudaMemcpyDeviceToHost));
    int64_t non = 0;
    for (unsigned char f : fl) non += f ? 0 : 1;
    nonuni_cells = static_cast<double>(non) * 1024.0;
    prepare_fac<T>();
    if (c.graph && !c.part) build_graph<T>();  // Config::part: the Group records the solve
  }

  // 1D factors of every coarse level (from the fine 1D operator [-1, 2, -1] / h^2 and the
  // identity), checked against the uploaded uniform stencil "uni<k>"; the factorized kernels run
  // on a level only when they match it within the rounding of T.
  template <typename T>
  void prepare_fac() {
    double a[5] = {0.0, -1.0 / (c.h * c.h), 2.0 / (c.h * c.h), -1.0 / (c.h * c.h), 0.0};
    double m[5] = {0.0, 0.0, 1.0, 0.0, 0.0};
    for (int k = 1; k < c.levels; ++k) {
      fac_ok[k] = false;
      fac_err[k] = -1.0;
      fac_lz[k] = 0;
      const bool iso = c.coarsen[k - 1][0] && c.coarsen[k - 1][1] && c.coarsen[k - 1][2];
      double a2[5], m2[5];
      galerkin1(a, a2);
      galerkin1(m, m2);
      for (int d = 0; d < 5; ++d) {
        a[d] = a2[d];
        m[d] = m2[d];
        fac[k].a[d] = a2[d];
        fac[k].m[d] = m2[d];
      }
      // stop at the first level that is not coarsened in every direction (the factors would differ by axis)
      if (!iso) {
        for (int kk = k; kk < c.levels; ++kk) fac_ok[kk] = false;
        break;
      }
      auto it = host_uni.find("uni" + std::to_string(k));
      if (it == host_uni.end() || k >= c.levels - 1) continue;
      const T* u = reinterpret_cast<const T*>(it->second.data());
      double umax = 0.0, dmax = 0.0;
      for (int o = 0; o < kStencil; ++o) {
        const int i = o / 25, j = (o / 5) % 5, l = o % 5;
        const double sv = a[i] * m[j] * m[l] + m[i] * a[j] * m[l] + m[i] * m[j] * a[l];
        umax = std::max(umax, std::fabs(static_cast<double>(u[o])));
        dmax = std::max(dmax, std::fabs(sv - static_cast<double>(u[o])));
      }
      if (umax == 0.0) continue;
      fac_err[k] = dmax / umax;
      const double tol = sizeof(T) == 4 ? 1e-6 : 1e-12;
      const int* n = c.lshape[k];
      int lz = 0;
      for (int cand : {32, 16, 8, 4})
        if (n[0] % cand == 0) {
          lz = cand;
          if (static_cast<int64_t>(n[1] / coarse::kFY) * (n[2] / coarse::kFX) * (n[0] / cand) >= 256) break;
        }
      fac_lz[k] = lz;
      fac_ok[k] = fac_err[k] <= tol && lz > 0 && coarse::fac_tiled(n[0], n[1], n[2], lz) && cells3(n) >= (1 << 20);
    }
    if (opt.coarse) {
      if constexpr (sizeof(T) == 4) {
        CK(cudaFuncSetAttribute(coarse::fac_tile<T, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(coarse::fac_smem_bytes<T>())));
        CK(cudaFuncSetAttribute(coarse::fac_tile<T, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(coarse::fac_smem_bytes<T>())));
      } else {
        CK(cudaFuncSetAttribute(coarse::fac_tile<T, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(coarse::fac_smem_bytes<T>())));
        CK(cudaFuncSetAttribute(coarse::fac_tile<T, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(coarse::fac_smem_bytes<T>())));
      }
      if (c.wdev) {
        CK(cudaFuncSetAttribute(coarse::fac_tile<T, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(coarse::fac_smem_bytes<T>())));
        CK(cudaFuncSetAttribute(coarse::fac_tile<T, 1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(coarse::fac_smem_bytes<T>())));
      }
    }
  }

  bool use_fac(int k) const { return opt.coarse && fac_ok[k] && !tile_stored(k); }

  template <typename T>
  coarse::Fac<T> fac_t(int k) const {
    coarse::Fac<T> F;
    for (int d = 0; d < 5; ++d) {
      F.a[d] = static_cast<T>(fac[k].a[d]);
      F.m[d] = static_cast<T>(fac[k].m[d]);
    }
    return F;
  }

  dim3 fac_grid(int k) const {
    const int* n = c.lshape[k];
    return dim3((n[1] / coarse::kFY) * (n[2] / coarse::kFX), n[0] / fac_lz[k]);
  }

  void prepare() {
    if (c.mg_f32) prepare_t<float>();
    else prepare_t<double>();
    prepared = true;
  }

  template <typename T>
  int solve_t() {
    if (!prepared) throw std::logic_error("prepare() first");
    if (c.graph) {
      CK(cudaGraphLaunch(exec, s));
    } else {
      start<T>(s, 0);
      for (int k = 0; k <= c.maxiter; ++k) {
        CK(cudaMemcpyAsync(any_host, any, sizeof(int), cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        if (!*any_host) break;
        body<T>(s, 0);
      }
      finish(s, ptr<double>("x"));
    }
    CK(cudaStreamSynchronize(s));
    CgState h;
    CK(cudaMemcpy(&h, st, sizeof(CgState), cudaMemcpyDeviceToHost));
    return h.k;
  }

  int solve() { return c.mg_f32 ? solve_t<float>() : solve_t<double>(); }

  double relres() const {
    CgState h;
    CK(cudaMemcpy(&h, st, sizeof(CgState), cudaMemcpyDeviceToHost));
    const double b = std::sqrt(h.bb);
    return std::sqrt(h.rr) / (b > 0.0 ? b : 1.0);
  }

  // ---------------------------------------------------------------- timing

  // ms per replay of `fn` captured `reps` times in one graph (after one warm-up launch)
  double time_graph(const std::function<void(cudaStream_t)>& fn, int reps) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
    try {
      for (int i = 0; i < reps; ++i) fn(s);
      CK(cudaStreamEndCapture(s, &g));
    } catch (...) {
      end_captures();
      throw;
    }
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

  template <typename F>
  std::vector<Rec> record(F f) {
    recs.clear();
    recording = true;
    try {
      f();
    } catch (...) {
      recording = false;
      throw;
    }
    recording = false;
    std::vector<Rec> out;
    out.swap(recs);
    return out;
  }

  template <typename T>
  std::vector<std::tuple<std::string, int, double, double>> kernel_bench_t(int reps) {
    auto it = record([&] { body<T>(s, 0); });
    std::vector<std::tuple<std::string, int, double, double>> out;
    for (auto& r : it) out.emplace_back(r.name, r.level, time_graph(r.run, reps), r.bytes);
    return out;
  }

  template <typename T>
  double bench_pre_t(int reps, int input_f64, int skip) {
    const dim3 grid = fine_grid();
    const size_t smem = fine::pre_smem_bytes<T>();
    if (input_f64) {
      fine::PreArgs<T, double> a;
      a.f = geom_cycle<T>();
      a.g = ptr<double>("r");
      a.xmg = ptr<T>("xmg");
      a.gc = ptr<T>("g1");
      a.skip = skip;
      if (opt.pre) {
        if (skip) return time_graph([=](cudaStream_t q) { run_pre2<T, double, true>(a, q); }, reps);
        return time_graph([=](cudaStream_t q) { run_pre2<T, double>(a, q); }, reps);
      }
      return time_graph([=](cudaStream_t q) { fine::pre<T, double><<<grid, fine::kPreThreads, smem, q>>>(a); },
                        reps);
    }
    if constexpr (sizeof(T) == 8) {
      throw std::logic_error("float32 input needs the float32 cycle");
    } else {
      if (skip) throw std::logic_error("timing experiments read the float64 residual");
      fine::PreArgs<T, float> a;
      a.f = geom_cycle<T>();
      a.g = ptr<float>("g32");
      a.xmg = ptr<T>("xmg");
      a.gc = ptr<T>("g1");
      a.skip = 0;
      if (opt.pre) return time_graph([=](cudaStream_t q) { run_pre2<T, float>(a, q); }, reps);
      return time_graph([=](cudaStream_t q) { fine::pre<T, float><<<grid, fine::kPreThreads, smem, q>>>(a); },
                        reps);
    }
  }

  // pre of the selected variant: float32 input g32 (input_f64 = 0, float32 cycle) or the
  // float64 residual r
  std::tuple<double, double> bench_pre(int reps, int input_f64) {
    const double ms = c.mg_f32 ? bench_pre_t<float>(reps, input_f64, 0) : bench_pre_t<double>(reps, input_f64, 0);
    return {ms, fine_bytes("pre", c.mg_f32 ? 4 : 8, input_f64 ? 8 : 4)};
  }

  std::string describe() const {
    std::ostringstream o;
    o << "grid " << c.n[0] << "x" << c.n[1] << "x" << c.n[2] << " h=" << c.h << " levels=" << c.levels
      << " cycle=" << (c.mg_f32 ? "f32" : "f64") << " tol=" << c.tol << " lz=" << lz << " tiles=" << ntiles
      << " blocks=" << nb << " explicit_coarse=1.." << explicit_last << " dense_level=" << dense_level
      << (use_tail ? " (tail)" : " (coarsest inverse)") << " nonunit_cells=" << nonuni_cells
      << " shift=" << c.shift << " fine=" << (generic ? "generic" : "streaming") << " smem_optin=" << smem_optin
      << " fine_need=" << fine_need << " opt: pre=" << opt.pre << " post=" << opt.post << " tx=" << opt.tx << " coarse=" << opt.coarse << " first=" << opt.first << " unr=" << opt.unr << "\n";
    for (int k = 1; k < c.levels; ++k)
      o << "  level " << k << ": " << c.lshape[k][0] << "x" << c.lshape[k][1] << "x" << c.lshape[k][2] << " window "
        << c.wstart[k][0] << "," << c.wstart[k][1] << "," << c.wstart[k][2] << " + " << c.wwidth[k][0] << "x"
        << c.wwidth[k][1] << "x" << c.wwidth[k][2] << " factorized=" << (use_fac(k) ? 1 : 0) << " fac_err=" << fac_err[k]
        << " fac_lz=" << fac_lz[k] << "\n";
    return o.str();
  }
};

// ---------------------------------------------------------------- public interface

Solver::Solver(const Config& c) : im(std::make_unique<Impl>(c)) {}
Solver::~Solver() = default;

void Solver::set(const std::string& name, const void* host, size_t bytes, int elem) {
  if (name == "opt") {  // kernel variants (struct Opt): float64 entries
    if (elem != 8 || bytes % 8) throw std::invalid_argument("opt: float64 entries");
    const double* v = static_cast<const double*>(host);
    const size_t n = bytes / 8;
    Opt o;
    if (n > 0) o.pre = static_cast<int>(v[0]);
    if (n > 1) o.post = static_cast<int>(v[1]);
    if (n > 2) o.tx = static_cast<int>(v[2]);
    if (n > 3) o.coarse = static_cast<int>(v[3]);
    if (n > 4) o.first = static_cast<int>(v[4]);
    if (n > 5) o.unr = static_cast<int>(v[5]);
    if (n > 6) throw std::invalid_argument("opt: at most 6 entries (pre, post, tx, coarse, first, unr)");
    if (o.unr != 6 && o.unr != 2) throw std::invalid_argument("opt: unr must be 6 or 2");
    if (o.unr == 2 && o.tx != 32) throw std::invalid_argument("opt: unr 2 needs tx 32");
    if (o.tx != 32 && o.tx != 64) throw std::invalid_argument("opt: tx must be 32 or 64");
    // the strip tiles must divide the plane (checked here, before any graph capture)
    if ((o.pre || o.post) && (im->c.n[2] % (im->c.mg_f32 ? o.tx : 32) || im->c.n[1] % 32))
      throw std::invalid_argument("opt: the strip tiles do not divide axes 1 and 2");
    im->opt = o;
    if (im->prepared) im->prepare();
    return;
  }
  if (name.rfind("uni", 0) == 0) {
    const size_t want = static_cast<size_t>(kStencil) * (im->c.mg_f32 ? 4 : 8);
    if (bytes != want) throw std::invalid_argument(name + ": expected " + std::to_string(want) + " bytes");
    const unsigned char* p = static_cast<const unsigned char*>(host);
    im->host_uni[name] = std::vector<unsigned char>(p, p + bytes);
    return;
  }
  auto it = im->bufs.find(name);
  if (it == im->bufs.end()) throw std::invalid_argument("no buffer " + name);
  if (it->second.bytes != bytes || it->second.elem != elem)
    throw std::invalid_argument(name + ": expected " + std::to_string(it->second.bytes) + " bytes of " +
                                std::to_string(it->second.elem) + "-byte elements, got " + std::to_string(bytes) +
                                " of " + std::to_string(elem));
  // On this solver's stream and waited for. A plain cudaMemcpy goes through the default stream, which is not
  // ordered with a non-blocking stream, and from pageable memory it may return before the data has reached the
  // device: a kernel launched right after it (here, or by the 3D core on its streams) could
  // start on the previous contents.
  CK(cudaMemcpyAsync(it->second.p, host, bytes, cudaMemcpyHostToDevice, im->s));
  CK(cudaStreamSynchronize(im->s));
}

void Solver::get(const std::string& name, void* host, size_t bytes) const {
  auto it = im->bufs.find(name);
  if (it == im->bufs.end()) throw std::invalid_argument("no buffer " + name);
  if (it->second.bytes != bytes) throw std::invalid_argument(name + ": size mismatch");
  CK(cudaMemcpy(host, it->second.p, bytes, cudaMemcpyDeviceToHost));
}

std::vector<std::string> Solver::names() const {
  std::vector<std::string> v;
  for (auto& kv : im->bufs) v.push_back(kv.first);
  return v;
}

size_t Solver::bytes() const {
  size_t b = 0;
  for (auto& kv : im->bufs) b += kv.second.bytes;
  return b;
}

void Solver::prepare() { im->prepare(); }
int Solver::solve() { return im->solve(); }
double Solver::relres() const { return im->relres(); }

std::vector<std::tuple<std::string, int, double, double>> Solver::kernel_bench(int reps) {
  return im->c.mg_f32 ? im->kernel_bench_t<float>(reps) : im->kernel_bench_t<double>(reps);
}

std::tuple<double, double> Solver::bench_pre(int reps, int input_f64) { return im->bench_pre(reps, input_f64); }
std::string Solver::describe() const { return im->describe(); }

// ---------------------------------------------------------------- capture interface (the 3D core's step graph)

namespace {

// Start of a solve from the caller's x and r: part_bb, part_rr hold the partial sums of b.b and
// r.r. The same scalars and test as cg_start, with r.r taken from r instead of b.b.
__global__ void cg_start_parts(const double* __restrict__ pbb, const double* __restrict__ prr, int nb, double tol,
                               int maxiter, int flexible, CgState* st, unsigned long long handle) {
  __shared__ double sh[32];
  const double bb = fold(pbb, nb, sh);
  const double rr = fold(prr, nb, sh);
  if (threadIdx.x == 0) {
    CgState s{};
    s.bb = bb;
    s.rr = rr;
    const double bnorm = sqrt(bb);
    s.target = tol * (bnorm > 0.0 ? bnorm : 1.0);
    s.k = 0;
    s.maxiter = maxiter;
    s.flexible = flexible;
    s.active = (0 < maxiter) && (sqrt(s.rr) > s.target);
    *st = s;
    if (handle) cudaGraphSetConditional(handle, s.active ? 1u : 0u);
  }
}

__global__ void cg_result(const CgState* __restrict__ st, double* dst) {
  if (threadIdx.x == 0) {
    dst[0] = static_cast<double>(st->k);
    dst[1] = st->rr;
    dst[2] = st->bb;
  }
}

}  // namespace

void* Solver::device(const std::string& name) const { return im->ptr(name); }

std::vector<double> Solver::cg_log() const {
  if (!im->guard()) return {};
  CK(cudaDeviceSynchronize());
  unsigned long long cnt[2] = {0, 0};
  CK(cudaMemcpy(cnt, im->cgcnt, sizeof(cnt), cudaMemcpyDeviceToHost));
  const size_t ne = static_cast<size_t>(std::min<unsigned long long>(cnt[1], kCgLog));
  std::vector<double> out(2 + 6 * ne);
  out[0] = static_cast<double>(cnt[0]);
  out[1] = static_cast<double>(cnt[1]);
  if (ne) CK(cudaMemcpy(out.data() + 2, im->cglog, sizeof(double) * 6 * ne, cudaMemcpyDeviceToHost));
  return out;
}

void Solver::cg_log_reset() {
  if (!im->guard()) return;
  CK(cudaDeviceSynchronize());
  CK(cudaMemset(im->cgcnt, 0, sizeof(unsigned long long) * 2));
  CK(cudaDeviceSynchronize());
}

int Solver::tiles() const { return im->ntiles; }

void Solver::record_start(void* stream, const double* part_bb, const double* part_rr, int nparts, double tol,
                          unsigned long long handle) {
  if (!im->prepared) throw std::logic_error("prepare() first");
  if (im->c.compatible) {  // the caller's r projected and r.r taken from it (the caller's r.r partials unused)
    const cudaStream_t q = static_cast<cudaStream_t>(stream);
    im->project(q, "proj_r0", im->ptr<double>("r"), nullptr);
    cg_start2<<<1, 256, 0, q>>>(part_bb, nparts, im->part_p, im->nb_init, tol, im->c.maxiter, im->c.mg_f32, 0, im->st,
                                handle, nullptr);
    CK(cudaGetLastError());
    return;
  }
  cg_start_parts<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(part_bb, part_rr, nparts, tol, im->c.maxiter,
                                                                    im->c.mg_f32, im->st, handle);
  CK(cudaGetLastError());
}

void Solver::record_body(void* stream2, unsigned long long handle, double* x) {
  if (!im->prepared) throw std::logic_error("prepare() first");
  // the body reads the iterate's pointer from the buffer table: point "x" at the caller's array
  // while the body is recorded
  Buf& b = im->bufs.at("x");
  void* keep = b.p;
  b.p = x;
  im->rec_x = x;
  try {
    if (im->c.mg_f32) im->body<float>(static_cast<cudaStream_t>(stream2), handle);
    else im->body<double>(static_cast<cudaStream_t>(stream2), handle);
  } catch (...) {
    b.p = keep;
    throw;
  }
  b.p = keep;
}

void Solver::record_result(void* stream, double* dst) {
  if (im->guard()) {
    if (!im->rec_x) throw std::logic_error("record_result: record_body first");
    im->finish(static_cast<cudaStream_t>(stream), im->rec_x);
  }
  cg_result<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(im->st, dst);
  CK(cudaGetLastError());
}

void Solver::record_start_x(void* stream, double* x, unsigned long long handle) {
  if (!im->prepared) throw std::logic_error("prepare() first");
  if (!im->c.shift) throw std::logic_error("record_start_x: shift mode only");
  im->rec_x = x;
  // the start reads the iterate's pointer from the buffer table, as record_body
  Buf& b = im->bufs.at("x");
  void* keep = b.p;
  b.p = x;
  try {
    if (im->c.mg_f32) im->start<float>(static_cast<cudaStream_t>(stream), handle);
    else im->start<double>(static_cast<cudaStream_t>(stream), handle);
  } catch (...) {
    b.p = keep;
    throw;
  }
  b.p = keep;
}

// ---------------------------------------------------------------- host-driven interface (moving bodies)

namespace {

// cg_start_parts for the host loop: the same scalars, and the flag the host reads.
__global__ void cg_start_parts_host(const double* __restrict__ pbb, const double* __restrict__ prr, int nb, double tol,
                                    int maxiter, int flexible, CgState* st, int* any) {
  __shared__ double sh[32];
  const double bb = fold(pbb, nb, sh);
  const double rr = fold(prr, nb, sh);
  if (threadIdx.x == 0) {
    CgState s{};
    s.bb = bb;
    s.rr = rr;
    const double bnorm = sqrt(bb);
    s.target = tol * (bnorm > 0.0 ? bnorm : 1.0);
    s.k = 0;
    s.maxiter = maxiter;
    s.flexible = flexible;
    s.active = (0 < maxiter) && (sqrt(s.rr) > s.target);
    *st = s;
    *any = s.active;
  }
}

}  // namespace

void Solver::set_window_start(int level, const int* start) {
  if (level < 1 || level >= im->c.levels) throw std::invalid_argument("set_window_start: bad level");
  for (int d = 0; d < 3; ++d) {
    if (start[d] < 0 || start[d] >= im->c.lshape[level][d]) throw std::invalid_argument("set_window_start: bad start");
    im->c.wstart[level][d] = start[d];
  }
  if (im->c.wdev) {
    CK(cudaMemcpyAsync(im->ptr<int>("wstart") + 3 * level, start, sizeof(int) * 3, cudaMemcpyHostToDevice, im->s));
    CK(cudaStreamSynchronize(im->s));
  }
}

void Solver::refresh_weights(void* stream) {
  if (!im->prepared) throw std::logic_error("prepare() first");
  if (im->c.graph) throw std::logic_error("refresh_weights needs graph = 0");
  const cudaStream_t q = static_cast<cudaStream_t>(stream);
  const Config& c = im->c;
  const double* w0 = im->ptr<double>("w0");
  const double* w1 = im->ptr<double>("w1");
  const double* w2 = im->ptr<double>("w2");
  if (c.mg_f32)
    fine::prep_cells<float><<<1024, 256, 0, q>>>(c.n[0], c.n[1], c.n[2], w0, w1, w2, im->ptr<unsigned char>("dead"),
                                                 im->ptr<float>("v0"), im->ptr<float>("v1"), im->ptr<float>("v2"));
  else
    fine::prep_cells<double><<<1024, 256, 0, q>>>(c.n[0], c.n[1], c.n[2], w0, w1, w2, im->ptr<unsigned char>("dead"),
                                                  im->ptr<double>("v0"), im->ptr<double>("v1"), im->ptr<double>("v2"));
  CK(cudaGetLastError());
  fine::prep_flags<<<dim3(im->ntiles, c.n[0]), 256, 0, q>>>(c.n[0], c.n[1], c.n[2], im->ntx, w0, w1, w2,
                                                            im->ptr<unsigned char>("uflag"));
  CK(cudaGetLastError());
  if (c.compatible) im->live_count(q);
}

int Solver::host_solve(void* stream, const double* part_bb, const double* part_rr, int nparts, double tol, double* x,
                       double* res3) {
  if (!im->prepared) throw std::logic_error("prepare() first");
  if (im->c.graph) throw std::logic_error("host_solve needs graph = 0");
  const cudaStream_t q = static_cast<cudaStream_t>(stream);
  if (im->c.compatible) {  // as record_start
    im->project(q, "proj_r0", im->ptr<double>("r"), nullptr);
    cg_start2<<<1, 256, 0, q>>>(part_bb, nparts, im->part_p, im->nb_init, tol, im->c.maxiter, im->c.mg_f32, 0, im->st,
                                0, im->any);
  } else {
    cg_start_parts_host<<<1, 256, 0, q>>>(part_bb, part_rr, nparts, tol, im->c.maxiter, im->c.mg_f32, im->st, im->any);
  }
  CK(cudaGetLastError());
  Buf& b = im->bufs.at("x");
  void* keep = b.p;
  b.p = x;
  try {
    for (int k = 0; k <= im->c.maxiter; ++k) {
      CK(cudaMemcpyAsync(im->any_host, im->any, sizeof(int), cudaMemcpyDeviceToHost, q));
      CK(cudaStreamSynchronize(q));
      if (!*im->any_host) break;
      if (im->c.mg_f32) im->body<float>(q, 0);
      else im->body<double>(q, 0);
    }
  } catch (...) {
    b.p = keep;
    throw;
  }
  b.p = keep;
  im->finish(q, x);
  CK(cudaStreamSynchronize(q));
  CgState h;
  CK(cudaMemcpy(&h, im->st, sizeof(CgState), cudaMemcpyDeviceToHost));
  if (res3) {
    res3[0] = static_cast<double>(h.k);
    res3[1] = h.rr;
    res3[2] = h.bb;
  }
  return h.k;
}

void Solver::host_vcycle(void* stream) {
  if (!im->prepared) throw std::logic_error("prepare() first");
  const cudaStream_t q = static_cast<cudaStream_t>(stream);
  if (im->c.mg_f32) im->vcycle<float>(q);
  else im->vcycle<double>(q);
}

int Solver::cycle_f32() const { return im->c.mg_f32; }

// ---------------------------------------------------------------- coupler interface (K-IB2)

void Solver::record_apply(void* stream, const double* x, double* y) {
  if (!im->prepared) throw std::logic_error("prepare() first");
  if (im->c.part) throw std::logic_error("record_apply: not with Config::part");
  if (x == y) throw std::invalid_argument("record_apply: x and y must be distinct");
  const cudaStream_t q = static_cast<cudaStream_t>(stream);
  const fine::Geom<double> f = im->geom<double>();
  const int nb = im->nb_init;
  if (im->c.shift) fine::apply_k<1><<<nb, 256, 0, q>>>(f, x, y);
  else fine::apply_k<0><<<nb, 256, 0, q>>>(f, x, y);
  CK(cudaGetLastError());
}

void Solver::record_vcycle(void* stream, const double* r, double* z) {
  if (!im->prepared) throw std::logic_error("prepare() first");
  if (im->c.part) throw std::logic_error("record_vcycle: not with Config::part");
  if (im->opt.first) throw std::logic_error("record_vcycle: the default kernel variants only");
  if (r == z) throw std::invalid_argument("record_vcycle: r and z must be distinct");
  const cudaStream_t q = static_cast<cudaStream_t>(stream);
  // the cycle reads "r" and writes "z" by the buffer table: point them at the caller's arrays while the
  // launches are made (record_body does the same with "x")
  Buf& br = im->bufs.at("r");
  Buf& bz = im->bufs.at("z");
  void* keep_r = br.p;
  void* keep_z = bz.p;
  br.p = const_cast<double*>(r);
  if (!im->c.mg_f32) bz.p = z;
  try {
    if (im->c.mg_f32) im->vcycle<float>(q);
    else im->vcycle<double>(q);
  } catch (...) {
    br.p = keep_r;
    bz.p = keep_z;
    throw;
  }
  br.p = keep_r;
  bz.p = keep_z;
  if (im->c.mg_f32) {
    const int64_t n = im->cells;
    const float* zs = static_cast<const float*>(keep_z);
    fine::widen_k<<<static_cast<unsigned>(std::min<int64_t>((n + 255) / 256, 65535)), 256, 0, q>>>(n, zs, z);
    CK(cudaGetLastError());
  }
}

void Solver::record_live_mean(void* stream, double* v) {
  if (!im->prepared) throw std::logic_error("prepare() first");
  if (!im->c.compatible) throw std::logic_error("record_live_mean: Config::compatible only");
  if (im->c.part) throw std::logic_error("record_live_mean: not with Config::part");
  im->project(static_cast<cudaStream_t>(stream), "live_mean", v, nullptr);
}

// ---------------------------------------------------------------- Group

namespace {

// Copies np planes of plane16 16-byte words: dst plane (dp0 + j) mod dn0 <- src plane (sp0 + j) mod sn0. A pure copy.
__global__ void copy_planes(const uint4* __restrict__ src, int sn0, int sp0, uint4* __restrict__ dst, int dn0, int dp0,
                            int64_t plane16) {
  const int j = blockIdx.y;
  const int64_t sp = ((sp0 + j) % sn0 + sn0) % sn0, dp = ((dp0 + j) % dn0 + dn0) % dn0;
  const uint4* a = src + sp * plane16;
  uint4* b = dst + dp * plane16;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < plane16;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    b[i] = a[i];
}

__global__ void copy_f64(const double* __restrict__ src, double* __restrict__ dst, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
}

// Peer (MG4a): the barrier of all partitions. Partition `me` stores, with system-scope release, its next epoch for
// each other partition q into q's flag array (flags[q][me], through a peer pointer); then waits with acquire until
// every other partition's epoch in its own flag array has arrived. The epochs live in device memory, so a recorded
// graph can be replayed. A wait that takes more than 5 s sets *err and gives up.
__global__ void bar_signal(unsigned long long* const* __restrict__ flags, unsigned long long* sent, int me, int n) {
  for (int q = 0; q < n; ++q) {
    if (q == me) continue;
    const unsigned long long e = sent[q] + 1;
    sent[q] = e;
    __threadfence_system();
    cuda::atomic_ref<unsigned long long, cuda::thread_scope_system> f(flags[q][me]);
    f.store(e, cuda::memory_order_release);
  }
}

__global__ void bar_wait(unsigned long long* flag, unsigned long long* expect, int me, int n, int* err) {
  for (int q = 0; q < n; ++q) {
    if (q == me) continue;
    const unsigned long long e = expect[q] + 1;
    cuda::atomic_ref<unsigned long long, cuda::thread_scope_system> f(flag[q]);
    unsigned long long t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    while (f.load(cuda::memory_order_acquire) < e) {
      unsigned long long t;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
      if (t - t0 > 5000000000ull) {
        *err = 1;
        break;
      }
    }
    expect[q] = e;
  }
}

}  // namespace

struct Group::GImpl {
  std::vector<std::unique_ptr<Solver>> owned;  // the partitions the Group made (empty for a group over others' solvers)
  std::vector<Solver*> parts;                  // every partition
  std::vector<int> dev;  // device of each partition
  bool peer = false;     // partitions on different devices: one graph per partition, barriers around the copies
  cudaGraphExec_t exec = nullptr;            // loopback
  std::vector<cudaGraphExec_t> execs;        // peer: one per partition
  // peer: per partition on its device, flag[n] (epochs stored by the others), sent[n], expect[n], err, and the
  // device array of every partition's flag pointer
  std::vector<unsigned long long*> flag, sent, expect;
  std::vector<int*> err;
  std::vector<unsigned long long**> flags_dev;
  std::vector<cudaStream_t> qs;  // the stream each partition records on (set while a part of the solve is played)
  bool prepared = false;

  Solver::Impl& im(int p) { return *parts[p]->im; }
  const Solver::Impl& im(int p) const { return *parts[p]->im; }

  // Devices and peer mode (both constructors).
  void setup(const std::vector<int>& devices, size_t count) {
    int cur = 0;
    CK(cudaGetDevice(&cur));
    if (!devices.empty() && devices.size() != count)
      throw std::invalid_argument("Group: one device per partition (or none: all on the current device)");
    for (size_t i = 0; i < count; ++i) dev.push_back(devices.empty() ? cur : devices[i]);
    for (int d : dev)
      if (d != dev[0]) peer = true;
    if (peer)
      for (size_t i = 0; i < count; ++i)
        for (size_t j = i + 1; j < count; ++j)
          if (dev[i] == dev[j]) throw std::invalid_argument("Group: peer mode needs one partition per device");
  }
  // Peer: peer access and the barrier state.
  void setup_peer() {
    if (!peer) return;
    const int N = n();
    for (int p = 0; p < N; ++p) {
      on(p);
      for (int q = 0; q < N; ++q) {
        if (q == p) continue;
        int can = 0;
        CK(cudaDeviceCanAccessPeer(&can, dev[p], dev[q]));
        if (!can) throw std::runtime_error("Group: no peer access between the devices");
        const cudaError_t e = cudaDeviceEnablePeerAccess(dev[q], 0);
        if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        else CK(e);
      }
      unsigned long long* mem = nullptr;
      CK(cudaMalloc(&mem, sizeof(unsigned long long) * 3 * N + 64));
      CK(cudaMemset(mem, 0, sizeof(unsigned long long) * 3 * N + 64));
      flag.push_back(mem);
      sent.push_back(mem + N);
      expect.push_back(mem + 2 * N);
      err.push_back(reinterpret_cast<int*>(mem + 3 * N));
    }
    for (int p = 0; p < N; ++p) {
      on(p);
      unsigned long long** fd = nullptr;
      CK(cudaMalloc(&fd, sizeof(unsigned long long*) * N));
      CK(cudaMemcpy(fd, flag.data(), sizeof(unsigned long long*) * N, cudaMemcpyHostToDevice));
      flags_dev.push_back(fd);
    }
  }
  static void check_parts(const std::vector<const Config*>& cs) {
    int next = 0;
    for (const Config* cp : cs) {
      const Config& c = *cp;
      const Config& c0 = *cs[0];
      if (!c.part) throw std::invalid_argument("Group: every partition needs Config::part = 1");
      if (c.p_start != next) throw std::invalid_argument("Group: partitions must follow each other along axis 0");
      if (c.mg_f32 != c0.mg_f32 || c.lz != c0.lz || c.p_n0 != c0.p_n0 || c.p_halo != c0.p_halo || c.n[1] != c0.n[1] ||
          c.n[2] != c0.n[2] || c.levels != c0.levels || c.p_la != c0.p_la || c.lz <= 0 || c.shift != c0.shift)
        throw std::invalid_argument("Group: the partitions differ in mg_f32, lz, p_n0, p_halo, p_la, n[1], n[2], "
                                    "levels or shift (or lz is automatic)");
      next += c.p_own;
    }
    if (next != cs[0]->p_n0) throw std::invalid_argument("Group: the partitions do not cover p_n0");
  }
  int n() const { return static_cast<int>(parts.size()); }
  void on(int p) const { CK(cudaSetDevice(dev[p])); }

  // np planes of plane_bytes each, with the plane indices taken modulo the arrays' plane counts; launched by
  // partition `by` (the producer) on its stream.
  void plane_copy(int by, const void* src, int sn0, int sp0, void* dst, int dn0, int dp0, int np, int64_t plane_bytes) {
    if (np <= 0) return;
    if (plane_bytes % 16) throw std::logic_error("Group: plane bytes must be a multiple of 16");
    const int64_t p16 = plane_bytes / 16;
    const unsigned bx = static_cast<unsigned>(std::min<int64_t>((p16 + 255) / 256, 64));
    on(by);
    copy_planes<<<dim3(bx, np), 256, 0, qs[by]>>>(static_cast<const uint4*>(src), sn0, sp0, static_cast<uint4*>(dst),
                                                  dn0, dp0, p16);
    CK(cudaGetLastError());
  }

  // The halo of the buffer `name` of level k (0: fine; k < p_la: a distributed coarse level) with elem bytes per
  // cell, d planes on each side, from the neighbours.
  void halo(const std::string& name, int d, int elem, int k = 0) {
    const int N = n();
    for (int p = 0; p < N; ++p) {
      Solver::Impl& a = im(p);
      const int up = (p + 1) % N, dn = (p - 1 + N) % N;
      Solver::Impl& u = im(up);
      Solver::Impl& w = im(dn);
      const int64_t pb = static_cast<int64_t>(a.c.lshape[k][1]) * a.c.lshape[k][2] * elem;
      const int an = a.c.lshape[k][0], un = u.c.lshape[k][0], wn = w.c.lshape[k][0];
      const int ao = a.c.p_own >> k, wo = w.c.p_own >> k;
      // upper halo: local planes [own, own + d) <- the upper neighbour's own planes [0, d)
      plane_copy(up, u.ptr(name), un, 0, a.ptr(name), an, ao, d, pb);
      // lower halo: local planes [n0 - d, n0) <- the lower neighbour's own planes [own - d, own)
      plane_copy(dn, w.ptr(name), wn, wo - d, a.ptr(name), an, an - d, d, pb);
    }
  }

  // Every partition's own right-hand side of level L = p_la (the staging "g<L>s", planes [0, own >> L)) into every
  // partition's global "g<L>".
  void gather_stage(int L, int elem) {
    const int N = n();
    const std::string gs = "g" + std::to_string(L) + "s", gg = "g" + std::to_string(L);
    for (int s = 0; s < N; ++s) {
      Solver::Impl& a = im(s);
      const int64_t pb = static_cast<int64_t>(a.c.n[1] >> L) * (a.c.n[2] >> L) * elem;
      for (int p = 0; p < N; ++p) {
        Solver::Impl& b = im(p);
        plane_copy(s, a.ptr(gs), a.c.n[0] >> L, 0, b.ptr(gg), b.c.p_n0 >> L, a.c.p_start >> L, a.c.p_own >> L, pb);
      }
    }
  }

  // Each partition's correction of level L = p_la from its global "xb<L>" into its local "xb<L>s": own planes and
  // both halos.
  void scatter_stage(int L, int elem) {
    for (int p = 0; p < n(); ++p) {
      Solver::Impl& a = im(p);
      const int g0 = a.c.p_n0 >> L, l0 = a.c.n[0] >> L, s0 = a.c.p_start >> L, o = a.c.p_own >> L;
      const int hc = a.c.p_halo >> L;
      const int64_t pb = static_cast<int64_t>(a.c.n[1] >> L) * (a.c.n[2] >> L) * elem;
      const void* src = a.ptr("xb" + std::to_string(L));
      void* dst = a.ptr("xb" + std::to_string(L) + "s");
      plane_copy(p, src, g0, s0, dst, l0, 0, o, pb);              // own
      plane_copy(p, src, g0, s0 + o, dst, l0, o, hc, pb);         // upper halo
      plane_copy(p, src, g0, s0 - hc, dst, l0, l0 - hc, hc, pb);  // lower halo
    }
  }

  // Each partition's own partial sums (one or two segments; the start's part_init) into every other partition's array.
  void gather_parts(bool init, int segments) {
    const int N = n();
    for (int s = 0; s < N; ++s) {
      Solver::Impl& a = im(s);
      for (int seg = 0; seg < segments; ++seg) {
        const int off = init ? a.init_off : a.part_off + seg * a.nb_fold;
        const int len = init ? a.nbi_own : a.nb;
        const double* src = (init ? a.part_init : a.part) + off;
        for (int p = 0; p < N; ++p) {
          if (p == s) continue;
          double* dst = (init ? im(p).part_init : im(p).part) + off;
          on(s);
          copy_f64<<<std::max(1, std::min(64, (len + 255) / 256)), 256, 0, qs[s]>>>(src, dst, len);
          CK(cudaGetLastError());
          if (init && a.c.shift) {  // MG3e1: the shift mode's second start sums (r.r / diag)
            copy_f64<<<std::max(1, std::min(64, (len + 255) / 256)), 256, 0, qs[s]>>>(a.part_init2 + off,
                                                                                       im(p).part_init2 + off, len);
            CK(cudaGetLastError());
          }
        }
      }
    }
  }

  // Peer: every partition signals the others and waits for them (nothing in loopback, where stream order suffices).
  void barrier() {
    if (!peer) return;
    const int N = n();
    for (int p = 0; p < N; ++p) {
      on(p);
      bar_signal<<<1, 1, 0, qs[p]>>>(flags_dev[p], sent[p], p, N);
      CK(cudaGetLastError());
    }
    for (int p = 0; p < N; ++p) {
      on(p);
      bar_wait<<<1, 1, 0, qs[p]>>>(flag[p], expect[p], p, N, err[p]);
      CK(cudaGetLastError());
    }
  }

  // Every partition's records of one part of the solve, played launch by launch, with the Group's copies between
  // (in peer mode between two barriers: the first makes sure every partition has read what the copies overwrite,
  // the second that the copies have arrived).
  template <typename T>
  void play(const std::vector<std::vector<Rec>>& recs) {
    const int N = n();
    const size_t m = recs[0].size();
    for (int p = 1; p < N; ++p)
      if (recs[p].size() != m) throw std::logic_error("Group: the partitions record different launches");
    for (size_t j = 0; j < m; ++j) {
      const std::string& nm = recs[0][j].name;
      for (int p = 1; p < N; ++p)
        if (recs[p][j].name != nm || recs[p][j].level != recs[0][j].level)
          throw std::logic_error("Group: the partitions record different launches");
      const int lev = recs[0][j].level;
      const bool fine = lev == 0;
      const int la = im(0).c.p_la;
      if (fine && nm == "post" && la == 1) scatter_stage(1, sizeof(T));      // local to each partition
      if (nm == "prolong" && la > 1 && lev == la - 1) scatter_stage(la, sizeof(T));  // MG2b, local
      for (int p = 0; p < N; ++p) {
        on(p);
        recs[p][j].run(qs[p]);
        CK(cudaGetLastError());
      }
      if (!fine) {
        // MG2b: a distributed coarse level; the buffer the launch wrote is tagged
        const std::string& tag = recs[0][j].tag;
        if (lev < la && !tag.empty()) {
          barrier();
          halo(tag, std::min(4, im(0).c.p_halo >> lev), sizeof(T), lev);
          barrier();
        } else if (la > 1 && lev == la - 1 && nm == "restrict") {
          barrier();
          gather_stage(la, sizeof(T));
          barrier();
        }
        continue;
      }
      const bool hook = nm == "init" || nm == "pre" || nm == "post" || nm == "dir" || nm == "upd";
      if (!hook) continue;
      barrier();
      if (nm == "init") {
        halo("r", 5, 8);
        gather_parts(true, 1);
      } else if (nm == "pre") {
        halo("xmg", 5, sizeof(T));
        if (im(0).c.p_la == 1) gather_stage(1, sizeof(T));
      } else if (nm == "post") {
        halo("z", 1, sizeof(T));
        gather_parts(false, 2);
      } else if (nm == "dir") {
        halo("pa", 1, 8);
        halo("pb", 1, 8);
        gather_parts(false, 1);
      } else if (nm == "upd") {
        halo("r", 5, 8);
        gather_parts(false, 1);
      }
      barrier();
    }
  }

  template <typename F>
  std::vector<std::vector<Rec>> record_all(F f) {
    std::vector<std::vector<Rec>> out;
    for (int p = 0; p < n(); ++p) {
      Solver::Impl& a = im(p);
      a.recs.clear();
      a.recording = true;
      try {
        f(a, p);
      } catch (...) {
        a.recording = false;
        throw;
      }
      a.recording = false;
      out.push_back(std::move(a.recs));
      a.recs.clear();
    }
    return out;
  }

  // Loopback: one graph on partition 0's streams. Peer: one graph per partition on its own device and streams,
  // captured side by side.
  template <typename T>
  void build() {
    const int N = n();
    const int G = peer ? N : 1;  // graphs
    std::vector<cudaGraph_t> graphs(G, nullptr), bodies(G, nullptr);
    std::vector<cudaGraphConditionalHandle> h(G);
    auto stream_of = [&](int p, bool body) { Solver::Impl& a = im(peer ? p : 0); return body ? a.s2 : a.s; };
    auto end_all = [&]() {
      for (int k = 0; k < G; ++k) {
        on(peer ? k : 0);
        im(peer ? k : 0).end_captures();
      }
    };
    try {
      for (int k = 0; k < G; ++k) {
        on(peer ? k : 0);
        cudaStream_t s = stream_of(k, false);
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
        cudaStreamCaptureStatus cst;
        cudaGraph_t cap = nullptr;
        const cudaGraphNode_t* deps = nullptr;
        size_t nd = 0;
        CK(fluidcraft::capture_info(s, &cst, &cap, &deps, &nd));
        CK(cudaGraphConditionalHandleCreate(&h[k], cap, 0, 0));
      }
      qs.assign(N, nullptr);
      for (int p = 0; p < N; ++p) qs[p] = stream_of(p, false);
      if (im(0).c.shift) {  // MG3e1: the shift mode starts from x0 (init_shift reads x's neighbours): x's halo first
        barrier();
        halo("x", 1, 8);
        barrier();
      }
      play<T>(record_all([&](Solver::Impl& a, int p) { a.template start<T>(qs[p], h[peer ? p : 0]); }));
      for (int k = 0; k < G; ++k) {
        on(peer ? k : 0);
        cudaStream_t s = stream_of(k, false), s2 = stream_of(k, true);
        cudaStreamCaptureStatus cst;
        cudaGraph_t cap = nullptr;
        const cudaGraphNode_t* deps = nullptr;
        size_t nd = 0;
        CK(fluidcraft::capture_info(s, &cst, &cap, &deps, &nd));
        cudaGraphNodeParams np{};
        np.type = cudaGraphNodeTypeConditional;
        np.conditional.handle = h[k];
        np.conditional.type = cudaGraphCondTypeWhile;
        np.conditional.size = 1;
        cudaGraphNode_t node;
        CK(fluidcraft::graph_add_node(&node, cap, deps, nd, &np));
        CK(fluidcraft::update_capture_dependencies(s, &node, 1, cudaStreamSetCaptureDependencies));
        bodies[k] = np.conditional.phGraph_out[0];
        CK(cudaStreamBeginCaptureToGraph(s2, bodies[k], nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed));
      }
      for (int p = 0; p < N; ++p) qs[p] = stream_of(p, true);
      play<T>(record_all([&](Solver::Impl& a, int p) { a.template body<T>(qs[p], h[peer ? p : 0]); }));
      for (int k = 0; k < G; ++k) {
        on(peer ? k : 0);
        CK(cudaStreamEndCapture(stream_of(k, true), &bodies[k]));
      }
      for (int p = 0; p < N; ++p) {  // M-CG: each partition's end of the solve, on its main stream
        on(peer ? p : 0);
        im(p).finish(stream_of(p, false), im(p).ptr<double>("x"));
      }
      for (int k = 0; k < G; ++k) {
        on(peer ? k : 0);
        CK(cudaStreamEndCapture(stream_of(k, false), &graphs[k]));
      }
    } catch (...) {
      end_all();
      throw;
    }
    for (int k = 0; k < G; ++k) {
      on(peer ? k : 0);
      cudaGraphExec_t e;
      CK(cudaGraphInstantiate(&e, graphs[k], 0));
      CK(cudaGraphDestroy(graphs[k]));
      if (peer) execs.push_back(e);
      else exec = e;
    }
  }

  void destroy_graphs() {
    if (exec) {
      on(0);
      cudaGraphExecDestroy(exec);
      exec = nullptr;
    }
    for (int k = 0; k < static_cast<int>(execs.size()); ++k) {
      on(k);
      cudaGraphExecDestroy(execs[k]);
    }
    execs.clear();
  }
};

Group::Group(const std::vector<Config>& cfgs, const std::vector<int>& devices) : g(std::make_unique<GImpl>()) {
  if (cfgs.empty()) throw std::invalid_argument("Group: no partitions");
  int cur = 0;
  CK(cudaGetDevice(&cur));
  g->setup(devices, cfgs.size());
  std::vector<const Config*> cs;
  for (const Config& c : cfgs) cs.push_back(&c);
  GImpl::check_parts(cs);
  for (size_t i = 0; i < cfgs.size(); ++i) {
    g->on(static_cast<int>(i));
    g->owned.push_back(std::make_unique<Solver>(cfgs[i]));
    g->parts.push_back(g->owned.back().get());
  }
  g->setup_peer();
  CK(cudaSetDevice(cur));
}

Group::Group(const std::vector<Solver*>& parts, const std::vector<int>& devices) : g(std::make_unique<GImpl>()) {
  if (parts.empty()) throw std::invalid_argument("Group: no partitions");
  int cur = 0;
  CK(cudaGetDevice(&cur));
  g->setup(devices, parts.size());
  std::vector<const Config*> cs;
  for (Solver* sv : parts) cs.push_back(&sv->im->c);
  GImpl::check_parts(cs);
  g->parts = parts;
  g->setup_peer();
  CK(cudaSetDevice(cur));
}

Group::~Group() {
  if (!g) return;
  g->destroy_graphs();
  for (int p = 0; p < static_cast<int>(g->flag.size()); ++p) {
    g->on(p);
    cudaFree(g->flag[p]);
    cudaFree(g->flags_dev[p]);
  }
  for (int p = 0; p < static_cast<int>(g->owned.size()); ++p) {  // each partition freed on its own device
    g->on(p);
    g->owned[p].reset();
  }
}

Solver& Group::part(int i) { return *g->parts.at(i); }
void Group::select(int i) const { g->on(i); }

void Group::prepare() {
  for (int p = 0; p < g->n(); ++p) {
    g->on(p);
    g->parts[p]->prepare();
    CK(cudaDeviceSynchronize());
  }
  g->destroy_graphs();
  if (g->im(0).c.mg_f32) g->build<float>();
  else g->build<double>();
  g->prepared = true;
}

int Group::solve() {
  if (!g->prepared) throw std::logic_error("Group: prepare() first");
  for (int p = 0; p < g->n(); ++p) {  // the uploads of every partition (on their own streams) are done
    g->on(p);
    CK(cudaDeviceSynchronize());
  }
  if (g->peer) {
    for (int p = 0; p < g->n(); ++p) {
      g->on(p);
      CK(cudaGraphLaunch(g->execs[p], g->im(p).s));
    }
    for (int p = 0; p < g->n(); ++p) {
      g->on(p);
      CK(cudaStreamSynchronize(g->im(p).s));
    }
    for (int p = 0; p < g->n(); ++p) {
      int e = 0;
      CK(cudaMemcpy(&e, g->err[p], sizeof(int), cudaMemcpyDeviceToHost));
      if (e) throw std::runtime_error("Group: a barrier wait timed out on partition " + std::to_string(p));
    }
  } else {
    g->on(0);
    CK(cudaGraphLaunch(g->exec, g->im(0).s));
    CK(cudaStreamSynchronize(g->im(0).s));
  }
  const std::vector<int> k = iterations();
  for (int v : k)
    if (v != k[0]) throw std::runtime_error("Group: the partitions disagree on the CG iterations");
  return k[0];
}

double Group::relres() const {
  g->on(0);
  return g->parts[0]->relres();
}

std::vector<int> Group::iterations() const {
  std::vector<int> out;
  for (int p = 0; p < g->n(); ++p) {
    g->on(p);
    CgState h;
    CK(cudaMemcpy(&h, g->parts[p]->im->st, sizeof(CgState), cudaMemcpyDeviceToHost));
    out.push_back(h.k);
  }
  return out;
}

std::vector<int> Group::devices() const { return g->dev; }

void Group::set_streams(const std::vector<void*>& streams) {
  if (static_cast<int>(streams.size()) != g->n()) throw std::invalid_argument("Group::set_streams: one per partition");
  g->qs.assign(g->n(), nullptr);
  for (int p = 0; p < g->n(); ++p) g->qs[p] = static_cast<cudaStream_t>(streams[p]);
}

void Group::record_barrier() { g->barrier(); }

void Group::record_halo(const std::vector<void*>& ptrs, const std::vector<int>& n0, const std::vector<int>& own,
                        int64_t plane_bytes, int d) {
  const int N = g->n();
  if (static_cast<int>(ptrs.size()) != N || static_cast<int>(n0.size()) != N || static_cast<int>(own.size()) != N)
    throw std::invalid_argument("Group::record_halo: one entry per partition");
  for (int p = 0; p < N; ++p) {
    const int up = (p + 1) % N, dn = (p - 1 + N) % N;
    g->plane_copy(up, ptrs[up], n0[up], 0, ptrs[p], n0[p], own[p], d, plane_bytes);
    g->plane_copy(dn, ptrs[dn], n0[dn], own[dn] - d, ptrs[p], n0[p], n0[p] - d, d, plane_bytes);
  }
}

void Group::record_gather(const std::vector<double*>& ptrs, const std::vector<int>& off, const std::vector<int>& len) {
  const int N = g->n();
  for (int s = 0; s < N; ++s)
    for (int p = 0; p < N; ++p) {
      if (p == s || len[s] <= 0) continue;
      g->on(s);
      copy_f64<<<std::max(1, std::min(64, (len[s] + 255) / 256)), 256, 0, g->qs[s]>>>(ptrs[s] + off[s], ptrs[p] + off[s],
                                                                                    len[s]);
      CK(cudaGetLastError());
    }
}

void Group::record_solve(const std::vector<void*>& q2s, const std::vector<const double*>& part_bb,
                         const std::vector<const double*>& part_rr, int nparts, double tol,
                         const std::vector<double*>& x, const std::vector<double*>& res) {
  record_cg(q2s, x, res, [&](const std::vector<unsigned long long>& h) {
    // the start on every partition: the fold of the gathered partial sums
    GImpl& G = *g;
    for (int p = 0; p < G.n(); ++p) {
      G.on(p);
      G.parts[p]->record_start(G.qs[p], part_bb[p], part_rr[p], nparts, tol, h[G.peer ? p : 0]);
    }
  });
}

void Group::record_cg(const std::vector<void*>& q2s, const std::vector<double*>& x, const std::vector<double*>& res,
                      const std::function<void(const std::vector<unsigned long long>&)>& start) {
  GImpl& G = *g;
  const int N = G.n();
  const int K = G.peer ? N : 1;  // conditional handles: one per capture graph
  auto lead = [&](int k) { return G.peer ? k : 0; };
  std::vector<cudaGraphConditionalHandle> h(K);
  for (int k = 0; k < K; ++k) {
    G.on(lead(k));
    cudaStreamCaptureStatus cst;
    cudaGraph_t cap = nullptr;
    const cudaGraphNode_t* deps = nullptr;
    size_t nd = 0;
    CK(fluidcraft::capture_info(G.qs[lead(k)], &cst, &cap, &deps, &nd));
    if (cst != cudaStreamCaptureStatusActive) throw std::logic_error("Group::record_solve: the streams must capture");
    CK(cudaGraphConditionalHandleCreate(&h[k], cap, 0, 0));
  }
  start(h);
  const std::vector<cudaStream_t> q1 = G.qs;
  for (int k = 0; k < K; ++k) {
    G.on(lead(k));
    cudaStream_t s1 = q1[lead(k)];
    cudaStreamCaptureStatus cst;
    cudaGraph_t cap = nullptr;
    const cudaGraphNode_t* deps = nullptr;
    size_t nd = 0;
    CK(fluidcraft::capture_info(s1, &cst, &cap, &deps, &nd));
    cudaGraphNodeParams np{};
    np.type = cudaGraphNodeTypeConditional;
    np.conditional.handle = h[k];
    np.conditional.type = cudaGraphCondTypeWhile;
    np.conditional.size = 1;
    cudaGraphNode_t node;
    CK(fluidcraft::graph_add_node(&node, cap, deps, nd, &np));
    CK(fluidcraft::update_capture_dependencies(s1, &node, 1, cudaStreamSetCaptureDependencies));
    cudaGraph_t bodyg = np.conditional.phGraph_out[0];
    CK(cudaStreamBeginCaptureToGraph(static_cast<cudaStream_t>(q2s[lead(k)]), bodyg, nullptr, nullptr, 0,
                                     cudaStreamCaptureModeRelaxed));
  }
  for (int p = 0; p < N; ++p) G.qs[p] = static_cast<cudaStream_t>(q2s[G.peer ? p : 0]);
  // the body with each partition's iterate as "x" (as Solver::record_body)
  std::vector<void*> keep(N);
  for (int p = 0; p < N; ++p) {
    Buf& bx = G.im(p).bufs.at("x");
    keep[p] = bx.p;
    bx.p = x[p];
  }
  try {
    auto recs = G.record_all([&](Solver::Impl& a, int p) {
      if (a.c.mg_f32) a.template body<float>(G.qs[p], h[G.peer ? p : 0]);
      else a.template body<double>(G.qs[p], h[G.peer ? p : 0]);
    });
    if (G.im(0).c.mg_f32) G.play<float>(recs);
    else G.play<double>(recs);
  } catch (...) {
    for (int p = 0; p < N; ++p) G.im(p).bufs.at("x").p = keep[p];
    G.qs = q1;
    throw;
  }
  for (int p = 0; p < N; ++p) G.im(p).bufs.at("x").p = keep[p];
  for (int k = 0; k < K; ++k) {
    G.on(lead(k));
    cudaGraph_t bodyg = nullptr;
    CK(cudaStreamEndCapture(static_cast<cudaStream_t>(q2s[lead(k)]), &bodyg));
  }
  G.qs = q1;
  for (int p = 0; p < N; ++p) {
    G.on(p);
    G.im(p).rec_x = x[p];
    G.parts[p]->record_result(G.qs[p], res[p]);
  }
}

int Group::barrier_errors() const {
  int any = 0;
  for (int p = 0; p < static_cast<int>(g->err.size()); ++p) {
    g->on(p);
    int e = 0;
    CK(cudaMemcpy(&e, g->err[p], sizeof(int), cudaMemcpyDeviceToHost));
    any |= e;
  }
  return any;
}

}  // namespace fluidcraft::poisson3d
