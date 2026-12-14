// 3D weighted Poisson solver in CUDA.
//
// Solves D(w G x) = rhs on an all-periodic grid by conjugate gradients in float64,
// preconditioned by one multigrid V-cycle with the structure of
// fluidcraft.ref.multigrid.make_vcycle: Galerkin coarse operators (radius 2, 125 coefficients
// per cell), red-black Gauss-Seidel with two sweeps before and after the coarse
// correction, live-cell masks, and the deflated dense inverse on the coarsest level. The
// V-cycle runs in float32 (flexible CG, as make_vcycle_single) or float64.
//
// The state stays on the device. A solve is one CUDA graph: the CG loop is a conditional
// WHILE node, so the convergence test never returns to the host.
//
// Fine level: 2.5D streaming kernels (cuda/poisson3d/src/fine.cuh) that march along axis 0 over
// a 32 x 32 tile with a halo; the pre-smoothing kernel does both sweeps, the residual and
// the restriction in one pass. Weights equal to 1 around a tile plane are not read.
// Coarse levels: stored coefficients only inside a window (the cells whose operator may
// differ from the uniform one, fluidcraft.ref.multigrid.galerkin_levels_window), the uniform
// stencil elsewhere.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace fluidcraft::poisson3d {

constexpr int kMaxLevels = 12;
constexpr int kStencil = 125;  // radius-2 coarse stencil, offsets in itertools.product order

struct Config {
  int n[3] = {0, 0, 0};             // fine grid, axis 0 slowest, every direction periodic
  double h = 0.0;
  int levels = 0;                   // multigrid levels, fine to coarsest
  int lshape[kMaxLevels][3] = {};   // cells of each level
  int coarsen[kMaxLevels][3] = {};  // 1 when level k -> k + 1 halves direction d
  int wstart[kMaxLevels][3] = {};   // per coarse level: first cell of the stored window (0 <= start < n)
  int wwidth[kMaxLevels][3] = {};   // per coarse level: window width (0: uniform everywhere; n: whole)
  int mg_f32 = 1;                   // 1: V-cycle in float32 and flexible CG; 0: float64
  double tol = 1e-10;               // CG stops when |r| <= tol |rhs|
  int maxiter = 500;
  int tail_level = -1;              // first level replaced by the dense tail matrix (-1: none)
  int lz = 0;                       // z chunk of the fine streaming kernels (0: automatic)
  int graph = 1;                    // 1: one CUDA graph per solve; 0: host loop (debugging)
  // For nested grids; 0 leaves every kernel and launch as it was.
  // 1: the grid is a bounded patch stored in a periodic array (its outer two layers of cells are
  // dead). The fine level adds the cell array "cdiag" (cycle precision; h^2 times an extra diagonal,
  // the lumped coarse-fine coupling of fluidcraft.ref.nested.cf_diagonal) to the diagonal, and the
  // transfers between coarse levels are those of fluidcraft.ref.multigrid with periodic = False. Only
  // the V-cycle (host_vcycle) is meant to be used; needs graph = 0 and the default kernel variants.
  int bounded = 0;
  // For the temperature; 0 leaves every kernel and
  // launch as it was. 1: the operator carries a zeroth-order term, A = s - D(w G .) on the live cells
  // (fluidcraft.ref.helmholtz): the cell arrays "cdiag" (cycle precision) and "cdiag64" (float64) hold h^2 s and
  // join the diagonal of the fine kernels (the B = 1 instances of pre and post, which read "cdiag" as in the
  // bounded mode; new B = 1 instances of dir and upd); "sdead" (uint8) is the caller's mask of cells without
  // an unknown and replaces the mask derived from the weights; the residual is measured as r.r / diag. The
  // coarse levels are uploaded with the zeroth-order term already in them (their centre coefficient and
  // diagonal), the coarsest level as a plain inverse with "null" = 0. solve() then solves A x = rhs from the
  // x0 held in "x" (not from zero). Needs the default kernel variants and no tail matrix; the transfers
  // between coarse levels stay periodic.
  int shift = 0;
  // 0 leaves every kernel and launch as it was: 1 stores the
  // coarse levels k with ctile[k] >= 0 by tiles of 4 x 8 x 32 cells instead of the box window: "tslot<k>"
  // (int32, one entry per tile, row-major over the tiles) gives each tile a slot of 1024 stored cells in
  // "coef<k>", "diag<k>", "live<k>" (ctile[k] slots), or -1 for a tile that holds the uniform stencil "uni<k>"
  // (its diagonal the centre, live 1). The caller marks a tile -1 only where every cell's 125 coefficients,
  // diagonal and live value equal those, so each cell reads the same numbers as from the whole level.
  int ctiled = 0;
  int ctile[kMaxLevels] = {};
  // shift = 1 only; 0 leaves every kernel and launch as it was:
  // 1 marks the fine tile planes whose cells all have the weight pw on every face, the extra diagonal h^2 s =
  // pcd and are live (uflag = 2, fine::prep_phase); there the B = 1 kernels take these constants instead of
  // loading them (fine::phase_cell, the same expression, so the same numbers).
  int cphase = 0;
  double pw = 0.0;
  double pcd = 0.0;
  // For the temperature on bounded grids; all 1 leaves
  // every kernel and launch as it was. periodic[d] = 0 makes the transfers between coarse
  // levels bounded in direction d (fluidcraft.ref.multigrid._interp_axis with periodic = False; new B = 2 instances of
  // restrict_res and prolong_add). The fine level's own transfers stay periodic: on a bounded direction the
  // first and the last cell of the fine level must be dead (ghost layers), so their residual is zero and their
  // prolongation is masked, and the periodic and the bounded transfers agree there. First with shift = 1 (the
  // temperature); also with shift = 0 (the pressure of a bounded flow, zero weights on the boundary and
  // ghost faces, dead ghost cells, the coarsest level's deflated
  // inverse with the live-cell null vector as for a periodic grid). Not with bounded = 1.
  int periodic[3] = {1, 1, 1};
  // 0 leaves every kernel and launch as it was: 1 makes
  // the coarse kernels read the window start of coarse level k from the device array "wstart" (int32
  // [kMaxLevels][3], entry k * 3 + d, filled from `wstart` at construction) instead of the value copied from
  // `wstart` when the launch is made. A caller that records a solve into a CUDA graph once and moves the windows
  // between launches (the swimmers) writes the array on the device; set_window_start writes both copies.
  int wdev = 0;
  // shift = 1 only; 0 leaves every kernel and launch
  // as it was: 1 makes the V-cycle multiply by stored reciprocals of the diagonals instead of dividing by the
  // diagonals: "rdiag" on the fine level (prep_rdiag, T(1) / the diagonal of load_cell<T, 1>) and "rdiag<k>" on
  // the coarse levels (T(1) / "diag<k>", 1 / the centre of "uni<k>" outside the stored cells), both computed in
  // prepare(). An arithmetic-form change: accepted by tolerance against recip = 0,
  // which keeps the earlier hashes.
  int recip = 0;
  // 0 leaves every kernel and launch as it was: 1 projects the
  // constant on the live cells out of the residual and of the preconditioned residual at every CG iteration and
  // at the start (fluidcraft.ref.poisson.solve_weighted(compatible=True)): fine::live_sum and fine::live_shift after
  // the update and after the V-cycle, the r.r and r.z partial sums taken from the projected fields (cg_check,
  // cg_beta and the start fold those). Needs the float64 cycle (mg_f32 = 0), shift = 0 and bounded = 0.
  int compatible = 0;
  // 0 leaves every kernel and launch as it was: 1 makes this
  // solver one partition of a Group (slabs along axis 0). The fine level is stored as [own planes][upper halo][lower
  // halo]: n[0] = p_own + 2 p_halo, the global planes p_start .. p_start + p_own - 1 first, then the p_halo planes above
  // and the p_halo planes below (all modulo p_n0, the global n[0]); the kernels' periodic wrap of n[0] then reaches
  // the halo planes, and the fine kernels run only over the own planes (n0 / lz chunks of the own planes). The coarse
  // levels 1 .. levels - 1 are global (lshape as for the whole grid) and solved by every partition alike; the level-1
  // right-hand side and correction of the fine kernels go through the local level-1 arrays "g1s", "xb1s" (shape n / 2,
  // the same layout), which the Group gathers and scatters. Partial sums are written at the partition's place in
  // arrays of the global size and folded over all of them. Needs graph = 1, shift = 0, bounded = 0, compatible = 0, a
  // periodic axis 0 and the default kernel variants; p_own and 2 p_halo multiples of lz, p_own * n1 * n2 a multiple
  // of 8192.
  int part = 0;
  int p_own = 0, p_start = 0, p_halo = 0, p_n0 = 0;
  // 1 leaves the MG2a layout: the first global coarse level. Levels 1 .. p_la - 1
  // are distributed like the fine level (own planes, then p_halo >> k planes above and below; lshape local, their
  // coefficient windows in local coordinates), the fine kernels use "g1", "xb1", the restriction from level
  // p_la - 1 writes the local staging "g<p_la>s" and the prolongation reads "xb<p_la>s", which the Group gathers
  // and scatters; levels p_la .. are global (lshape of the whole grid).
  int p_la = 1;
  // M-CG; the float64 cycle only, mg_f32 = 1 ignores both: the CG
  // also stops when the smallest r.r of the solve has not fallen for stag_k iterations (stagnation), and a solve that
  // stopped without converging (stagnation or maxiter) returns its best iterate when that is within accept times the
  // target (tol |b|), and is logged (cg_log). A solve that converges is unchanged bit for bit. stag_k = 0: as before.
  int stag_k = 20;
  double accept = 100.0;
};

class Solver {
 public:
  explicit Solver(const Config& c);
  ~Solver();
  Solver(const Solver&) = delete;
  Solver& operator=(const Solver&) = delete;

  // Host <-> device copies of named buffers (sizes and element sizes are checked).
  void set(const std::string& name, const void* host, size_t bytes, int elem);
  void get(const std::string& name, void* host, size_t bytes) const;
  std::vector<std::string> names() const;
  size_t bytes() const;

  // After the uploads: fp32 weights, dead cells, the per-plane unit-weight flags, graphs.
  void prepare();
  // Solve from x = 0; returns the CG iterations. relres() is |r| / |rhs| of the last solve.
  int solve();
  double relres() const;

  // Every launch of one CG iteration on its own (each replayed in a CUDA graph): name, level, ms per launch, model
  // bytes.
  std::vector<std::tuple<std::string, int, double, double>> kernel_bench(int reps);
  // Fine pre-smoothing kernel alone (float32 input g32): ms per launch, model bytes.
  std::tuple<double, double> bench_pre(int reps, int input_f64);
  std::string describe() const;

  // ---- Capture interface (for the 3D core's step graph; nothing above changed).
  // A caller that builds its own CUDA graph records the parts of a solve into it, around its own
  // start kernel. Streams are cudaStream_t passed as void* (this header stays plain C++). The
  // solver must be prepared.
  //
  // Device pointer of a named buffer ("r", "x", "w0", "dead", "uflag", ...).
  void* device(const std::string& name) const;
  // In-plane 32 x 32 tiles of the per-plane unit-weight flags "uflag" ([n0][tiles]).
  int tiles() const;
  // Records into `stream` (capturing): the fixed-order fold of the caller's partial sums of b.b
  // and r.r (`nparts` each), the CG state of a solve that starts from the caller's x and
  // r = b - K x (b = -rhs), and the value of the conditional `handle` (the loop runs while
  // |r| > tol |b|, as fluidcraft.ref.poisson.solve_weighted with x0).
  void record_start(void* stream, const double* part_bb, const double* part_rr, int nparts, double tol,
                    unsigned long long handle);
  // Records the body of the CG loop (V-cycle, beta, direction, alpha, update of x and r, the
  // convergence test that sets `handle`) into `stream2`, with `x` as the iterate.
  void record_body(void* stream2, unsigned long long handle, double* x);
  // Records a copy of (iterations, r.r, b.b) of the solve into dst[0..2] (device memory).
  void record_result(void* stream, double* dst);
  // Config::shift only; nothing above changed: records the start of a shift-mode solve of
  // A x = rhs ("rhs", written by the caller) from the x0 already in the caller's array `x` (the start of solve():
  // init_shift and the fold of its partial sums), setting `handle`. Then record_body with the same `x`.
  void record_start_x(void* stream, double* x, unsigned long long handle);

  // ---- Host-driven interface (for moving bodies; nothing above
  // changed). The caller rewrites the weights "w0..w2" and the coarse windows ("coef<k>",
  // "diag<k>", "live<k>", "inv", "null") on the device between solves and launches every kernel
  // from the host on its own stream (no graph; the solver is built with graph = 0).
  //
  // First cell of the stored window of coarse level `level` (0 <= start[d] < n); the widths stay
  // those of the Config. Takes effect at the next launch (wdev = 1: the device copy "wstart" is
  // written too, on the solver's stream and waited for).
  void set_window_start(int level, const int* start);
  // After the float64 weights changed: the cycle-precision copies, the dead cells and the
  // per-plane unit-weight flags (what prepare() does for them), launched on `stream`.
  void refresh_weights(void* stream);
  // The CG of record_start / record_body driven from the host: starts from the caller's x and
  // r = b - K x (partial sums of b.b and r.r as record_start), reads the convergence flag after
  // every iteration. Returns the iterations; res3 = (iterations, r.r, b.b) if not null.
  int host_solve(void* stream, const double* part_bb, const double* part_rr, int nparts, double tol, double* x,
                 double* res3);
  // One V-cycle z = M r of the residual in "r" (float64); z ("z") has the cycle's precision.
  void host_vcycle(void* stream);
  // 1 when the V-cycle runs in float32.
  int cycle_f32() const;

  // ---- M-CG. The log of the solves that stopped without
  // converging: {solves finished, entries written, then per entry (up to 256): solve number, stop (1 stagnation, 2
  // maxiter), best |r| / |b|, its iteration, iterations done, accepted (1: x is the best iterate)}. Waits for the
  // device. Empty when the guard is off (float32 cycle or stag_k = 0). cg_log_reset() zeroes both counters.
  std::vector<double> cg_log() const;
  void cg_log_reset();

  // ---- Coupler interface (for the marker IB; nothing above changed).
  // Launched on `stream` (capturable, like record_body); the solver must be prepared; not with Config::part.
  //
  // y = K x on the fine level, the operator of the CG (operator.cuh's apply_with; with Config::shift its
  // zeroth-order term); y = 0 on dead cells. x and y are the caller's float64 cell arrays (distinct).
  void record_apply(void* stream, const double* x, double* y);
  // z = M r: one V-cycle of the CG's preconditioner on the caller's float64 r, written to the caller's float64 z
  // (distinct). The default kernel variants only. The cycle's own r.z partial sums are written as in a CG
  // iteration (unused outside a solve).
  void record_vcycle(void* stream, const double* r, double* z);
  // v minus its mean over the live cells (the CG's projection of Config::compatible, fixed-order sums);
  // Config::compatible only.
  void record_live_mean(void* stream, double* v);

 private:
  friend class Group;
  struct Impl;
  std::unique_ptr<Impl> im;
};

// N partitions (Config::part) of one grid solved as one CG.
// Loopback (no devices given, or all the same): every partition on one device, one CUDA graph; each launch of the
// solve is recorded for every partition in turn, with the halo copies, the level-1 gather and scatter and the
// partial-sum gathers between them, so that a partition only reads what stream order has already written. Peer
// (one partition per device): one graph per device, the same launches, the copies launched by the
// producing partition through peer pointers, between two barriers of all partitions (epochs in device memory,
// system-scope release and acquire). The result equals the undivided solver's with the same lz bit for bit.
class Group {
 public:
  explicit Group(const std::vector<Config>& parts, const std::vector<int>& devices = {});
  ~Group();
  Group(const Group&) = delete;
  Group& operator=(const Group&) = delete;
  Solver& part(int i);
  // After every partition's uploads: prepares them and records the solve.
  void prepare();
  // Solve from x = 0 (each partition's "rhs"); returns the CG iterations (the same on every partition).
  int solve();
  double relres() const;
  // Iterations of each partition's last solve (all equal when the group is consistent).
  std::vector<int> iterations() const;
  // Makes partition i's device current (before uploads to it or downloads from it).
  void select(int i) const;
  std::vector<int> devices() const;

  // ---- A group over solvers owned elsewhere (the flow's partitions, cuda/step3d
  // FlowGroup). The owner captures each partition's step on its own streams and records these between its launches;
  // set_streams() names the stream each partition records on next (loopback: one stream for all). prepare() and
  // solve() are not used then.
  Group(const std::vector<Solver*>& parts, const std::vector<int>& devices);
  void set_streams(const std::vector<void*>& streams);
  // Peer: the barrier of all partitions (nothing in loopback).
  void record_barrier();
  // The halo of a per-partition fine-level buffer: ptrs[p] has n0[p] planes of plane_bytes, its own planes own[p]
  // first; d planes on each side from the neighbours (copies launched by the producer).
  void record_halo(const std::vector<void*>& ptrs, const std::vector<int>& n0, const std::vector<int>& own,
                   int64_t plane_bytes, int d);
  // Partial sums in arrays of the global size: partition p's [off[p], off[p] + len[p]) into every other partition's.
  void record_gather(const std::vector<double*>& ptrs, const std::vector<int>& off, const std::vector<int>& len);
  // A CG solve from the callers' start (each partition's r and x written, their partial sums gathered, the r halo
  // exchanged): the start on every partition, the WHILE loop (bodies captured on q2s, with the Group's exchanges),
  // the result copies. The streams of set_streams() must be capturing.
  void record_solve(const std::vector<void*>& q2s, const std::vector<const double*>& part_bb,
                    const std::vector<const double*>& part_rr, int nparts, double tol, const std::vector<double*>& x,
                    const std::vector<double*>& res);
  // 1 when a barrier wait timed out on any partition (peer).
  int barrier_errors() const;

 private:
  struct GImpl;
  std::unique_ptr<GImpl> g;
  void record_cg(const std::vector<void*>& q2s, const std::vector<double*>& x, const std::vector<double*>& res,
                 const std::function<void(const std::vector<unsigned long long>&)>& start);
};

}  // namespace fluidcraft::poisson3d
