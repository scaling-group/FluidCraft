// Moving-body device parts of the whole-step CUDA solver.
//
// Plain C++ host API: every entry point takes raw device pointers and a CUDA
// stream, only enqueues work (no synchronisation, no allocation), and returns
// the launch status, so a caller may capture it in a CUDA graph.
//
// Layout of every full-grid field: (E, n0, n1) float64, C-contiguous, the
// stored shape of fluidcraft.ref.grid.Grid with its ghost layers; face component
// d lives on the lower d-faces. The kernels write only the body's window (and
// restore the part of the previous window that the new one does not cover),
// so the caller keeps one set of buffers per body and stage and fills them once
// with the far values (fill_far_* below).
//
// Per-environment device scalars: xc (E, 2), alpha (E), t (E), q (E, 3).

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime_api.h>

namespace fluidcraft {
namespace body2d {

// fluidcraft.ref.grid.Grid, 2D.
struct Grid2 {
  int n[2];         // stored shape, ghost layers included
  int ghost[2];
  int periodic[2];  // 1 periodic, 0 bounded
  double h;
};

// The BDIM data on the faces, written in the full-grid layout. Null pointers are skipped.
struct Immersion2 {
  double* mu0[2];      // zeroth moment on the d-faces (weak-link pinning applied)
  double* mu1n[2][2];  // mu1 * n_e on the d-faces (row d, column e)
  double* body[2];     // body velocity b_d = sum_k q_k e_k + u_def (momentum-free)
  double* sigma;       // (1 - mu0) D u_def at the cell centres (deforming body)
  double* fluid_c;     // kern0(dist_c / eps) at the centres, the compatibility weight
  double* udef[2];     // momentum-free deformation velocity u_def - c . e
  // the step solver's buffers derived from these (fluidcraft.cuda.step2d.Flow2D):
  uint8_t* band[2];    // 1 where mixing is not the identity: mu0 != 1 or some mu1 n != 0
  double* w[2];        // Poisson weights mu0 * face weight (fluidcraft.ref.boundary.poisson_weights)
  double* live;        // 1.0 on live cells, 0.0 on dead ones (fluidcraft.ref.poisson.dead_cells(w))
  uint8_t* dead;       // 1 on dead cells
  const double* face_weight[2];  // input, (n0, n1) shared by all environments; null: periodic (1)
};

// ---- self-propelled swimmer (fluidcraft.ref.swimmer2d + the deforming path of fluidcraft.ref.free_body) ----

struct SwimmerDesc {
  int envs;
  int npoints;        // N midline points (head first)
  int nvert;          // M outline vertices
  int head_tip;       // ends with zero half width are single vertices
  int tail_tip;
  int win[2];         // window shape (fluidcraft.ref.swimmer2d.make_measure)
  double eps;         // BDIM half width eps_cells * h
  double weak_link;   // DeformingBody.weak_link (0: no pinning)
  int link_sweeps;    // 4 ceil(eps_cells) + 2
  int sigma;          // DeformingBody.sigma
  int full;           // 1: distance, normal and u_def exact on every window point, as the
                      //    reference; 0: exact where the step reads them (band mode)
};

// Kinematics of the type-10 eel of B5 (fluidcraft.bench.b5): midline (s, y(s, t)) with
// y = A (s/L + 0.03125) / 1.03125 sin(2 pi (s/L - t/T)) ramp(t / (R T)).
struct LateralGait {
  double amplitude;      // A
  double length;         // L
  double period;         // T
  double ramp_periods;   // R
  // 1: the inextensible midline of the same lateral displacement (fluidcraft.bench.b5.eel(h, "inextensible")):
  // tangent angle theta = asin(dy/ds) at arc length s, positions integrated from it; 0: x = s (the default)
  int inextensible = 0;
};

// Kinematics of the B16 fish (fluidcraft.bench.b16): curvature
// kappa = (A_h + (A_t - A_h) s / L) / L sin(2 pi (t/T - s/L)) ramp(t / (R T)), the midline
// integrated from it (inextensible).
struct CurvatureGait {
  double a_head;         // A_h
  double a_tail;         // A_t
  double length;         // L
  double period;         // T
  double ramp_periods;   // R
};

// Device workspace of one swimmer: carved from one allocation by swimmer_layout.
struct SwimmerWork {
  // placed swimmer, lab frame (fluidcraft.ref.swimmer2d.Placed2D), per env N or M values
  double *mx, *my, *mth, *mvx, *mvy, *mrate;
  double *ox, *oy;
  // outline edges (nearest_segment's precomputed values), per env M
  double *pax, *pay, *pex, *pey, *pinv, *pby, *pinvy;
  double* pbox;  // per env 4 * chunks(M): xmin, xmax, ymin, ymax, widened by a margin
  double* obox;  // per env 4: the union of the outline's chunk boxes
  // midline segments, per env N - 1 (start points are mx, my)
  double *sex, *sey, *sinv;
  double* sbox;
  // per env: orientation of the outline (-sign(area)), extent, valid flag of start
  double* scal;   // per env 4: orient, extent, 0, 0
  int* start;     // per env 4: start (2), previous start (2)
  int* valid;     // per env 2: previous start valid, current start valid
  // window arrays, per env W = win0 * win1 values (row-major, index 1 fastest)
  double *mu0raw[2], *mu1n[2][2], *udef[2], *dist[3], *nrm[2][2];
  double* fluidc;
  // bit planes of the pin kernel, written by the geometry kernel: per env 5 planes of
  // win0 * ceil(win1 / 32) words (32 cells of index 1 per word, bit j = cell 32 w + j):
  // face 0 mu0 >= weak_link, face 0 mu0 == 0, the same for face 1, fluid_c >= 0.5
  uint32_t* bits;
  uint32_t *pin[2], *live;  // per env win0 * ceil(win1 / 32) words
  double* lev;    // per env lever-arm tables (sums.cuh lev_size)
  int* order;     // per env the geo blocks, nearest to the outline first
  double* part;   // partial sums (momentum: 10 * P1 per env)
  double* sums;   // per env 10 window sums
  double* coef;   // per env 15: c (3), mass (9, row-major), P (3)
  size_t bytes;   // total size
};

// Workspace size and pointers (base may be null to get the size only).
SwimmerWork swimmer_layout(const SwimmerDesc& d, void* base);

// The swimmer at (xc, alpha, t) from the type-10 gait: writes the placed arrays of the
// workspace (fluidcraft.ref.swimmer2d.placed). s and width are the N midline points (device).
cudaError_t swimmer_place_lateral(const SwimmerDesc& d, const LateralGait& gait, const double* s,
                                 const double* width, const double* xc, const double* alpha,
                                 const double* t, SwimmerWork& w, cudaStream_t stream);

// Copy given placed arrays (device, (E, N) and (E, M)) into the workspace.
cudaError_t swimmer_place_given(const SwimmerDesc& d, const double* const mid[6],
                                const double* const outline[2], SwimmerWork& w,
                                cudaStream_t stream);

// Everything of DeformingBody's shape() after the placement: window, signed distance,
// normal, u_def, mu0 (pinned), mu1 n, sigma, compatibility weight, momentum-free
// correction c and mass matrix (w.coef). If q is not null the body velocity is written too.
cudaError_t swimmer_shape(const Grid2& g, const SwimmerDesc& d, const double* xc, const double* q,
                          SwimmerWork& w, const Immersion2& out, cudaStream_t stream);

// swimmer_place_lateral and swimmer_shape in one go: the kinematics is fused with the first
// kernel of shape() (one block per environment), so the placed arrays stay on chip.
cudaError_t swimmer_shape_lateral(const Grid2& g, const SwimmerDesc& d, const LateralGait& gait,
                                 const double* s, const double* width, const double* xc,
                                 const double* alpha, const double* t, const double* q,
                                 SwimmerWork& w, const Immersion2& out, cudaStream_t stream);

// The same with the curvature gait of B16.
cudaError_t swimmer_shape_curvature(const Grid2& g, const SwimmerDesc& d, const CurvatureGait& gait,
                                    const double* s, const double* width, const double* xc,
                                    const double* alpha, const double* t, const double* q,
                                    SwimmerWork& w, const Immersion2& out, cudaStream_t stream);

// Body velocity b = sum_k q_k e_k + (u_def - c . e) on the current window (stage 2).
cudaError_t swimmer_body_velocity(const Grid2& g, const SwimmerDesc& d, const double* xc,
                                  const double* q, SwimmerWork& w, double* const body[2],
                                  cudaStream_t stream);

// Far values over the whole grid: mu0 = 1, mu1 n = 0, body = 0, sigma = 0, fluid_c = 1.
cudaError_t fill_far(const Grid2& g, int envs, const Immersion2& out, cudaStream_t stream);

// Mark the workspace as having no previous window (before the first shape()).
cudaError_t swimmer_reset(const SwimmerDesc& d, SwimmerWork& w, cudaStream_t stream);

// ---- free rigid circle (fluidcraft.ref.free_body.RigidBody with walls) ----

struct CircleDesc {
  int envs;
  int win[2];
  double radius;
  double eps;
};

// Fixed walls on the full grid (E_k = 1), all null for none.
struct Walls2 {
  const double* d[2];
  const double* n[2][2];
  const double* b[2];
  const double* dc;
};

struct RigidWork {
  int* start;      // per env 4
  int* valid;      // per env 2
  uint8_t* own;    // per env W: bit 0 own on the 0-face, bit 1 on the 1-face, bit 2 own_c
  double* mu0w[2]; // per env W: mu0 on the window faces
  double* lev;     // per env lever-arm tables
  double* part;    // mass partials: 6 * P1 per env
  double* sums;    // per env 6 window sums
  double* coef;    // per env 15: (unused 3), mass (9), (unused 3)
  size_t bytes;
};

RigidWork rigid_layout(const CircleDesc& d, void* base);
cudaError_t rigid_reset(const CircleDesc& d, RigidWork& w, cudaStream_t stream);

// geometry(xc, q) of the rigid path: window, mu0, mu1 n, body velocity, own masks and
// the mass matrix (w.coef + 3). Outside the window the walls alone (or the far values).
cudaError_t rigid_shape(const Grid2& g, const CircleDesc& d, const Walls2& walls, const double* xc,
                        const double* q, RigidWork& w, const Immersion2& out, cudaStream_t stream);

// Far values of the rigid path over the whole grid: the walls' immersion (or 1, 0, 0).
cudaError_t fill_far_walls(const Grid2& g, int envs, double eps, const Walls2& walls,
                           const Immersion2& out, cudaStream_t stream);

// ---- Schur complement on the rigid modes (shared by both bodies) ----

// Which body the Schur parts serve: the window, the lever arms and the masks.
struct BodyWindow {
  int envs;
  int win[2];
  const int* start;        // per env 4 (current start, previous start)
  const int* valid;        // per env 2
  const double* xc;        // per env 2
  const double* lev;       // per env lever-arm tables of the window (SwimmerWork.lev, RigidWork.lev)
  int nearest_image;       // 1: lever arms to the nearest periodic image (deforming body)
  const uint8_t* own;      // rigid body's own masks (RigidWork.own) or null (all own)
  const uint32_t* live;    // live cells after pinning (SwimmerWork.live) or null (no masking)
  double* part;            // scratch for the window sums: schur_part_doubles(win, envs) doubles
};

BodyWindow swimmer_window(const SwimmerDesc& d, const SwimmerWork& w, const double* xc,
                          double* part);
BodyWindow rigid_window(const CircleDesc& d, const RigidWork& w, const double* xc, double* part);
size_t schur_part_doubles(const int win[2], int envs);

// Influence right-hand sides: w_k = coef mix(0, b = e_k) on the window faces and
// rhs_k = live ? D w_k : 0 at the centres, k = 0, 1, 2 (fluidcraft.ref.free_body, stage()).
cudaError_t influence(const Grid2& g, const BodyWindow& bw, const double* const mu0[2],
                      const double* const mu1n[2][2], double coef, double* const ws[3][2],
                      double* const rhs[3], cudaStream_t stream);

struct SchurFields {
  const double* mixed[2];   // stage field after mixing, before the projection
  const double* fref[2];    // the unmixed field it replaces
  const double* ws[3][2];   // influence fields of influence()
  const double* phi[4];     // potentials: pressure, then the three influence functions
  int64_t phi_stride;       // element stride of phi (1 separate arrays, 4 stacked last)
  const double* mu0[2];
};

struct SchurParams {
  double s;          // density ratio rho_s / rho_f
  double dt;
  double coef;       // stage coefficient (1 or 1/2)
  double force[3];   // generalized external force over rho_f
  int deforming;     // 1: residual with (M q_end - M_n q_n), else M (q_end - q_n)
};

// Per env device vectors of the Schur solve. Inputs: mass (9, current shape), mass_n (9,
// start of the step), q_base, v_star, q_n, q_half (3 each). Outputs: imp (3), d_imp (9,
// d_imp[j][k] = dQ_j / dv_k), dv, v_new, imp_new (3 each).
struct SchurState {
  const double *mass, *mass_n, *q_base, *v_star, *q_n, *q_half;
  double *imp, *d_imp, *dv, *v_new, *imp_new;
  int64_t mass_stride;  // elements between the environments' mass matrices (9, or 15 in w.coef + 3)
};

// Generalized impulses in fixed order (mixing part + pressure part), their response to the
// rigid modes and the 3 x 3 solve for dv on the device.
cudaError_t impulse_schur(const Grid2& g, const BodyWindow& bw, const SchurFields& f,
                          const SchurParams& p, const SchurState& st, cudaStream_t stream);

// u_d += sum_k dv_k (w_k,d - mu0_d G_d phi_k), phi += sum_k dv_k phi_k on the whole grid,
// in the reference's order of operations (the CUDA step may fuse this into its correction).
cudaError_t schur_field_update(const Grid2& g, const BodyWindow& bw, double* const u[2],
                               double* phi, const double* const ws[3][2],
                               const double* const phi_k[3], int64_t phi_stride,
                               const double* const mu0[2], const double* dv, cudaStream_t stream);

}  // namespace body2d
}  // namespace fluidcraft
