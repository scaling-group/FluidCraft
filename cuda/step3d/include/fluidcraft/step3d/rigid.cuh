// Kernels of moving rigid bodies on the bounded flow of the 3D core (valve case V1 and V3; host side src/rigid.cu). The
// arithmetic follows fluidcraft.ref.free_body.make_coupled_step
// with bc for one free rigid body (walls = None) and fluidcraft.ref.hinged.make_hinged_step for bodies hinged about fixed
// axes: the geometry of each stage (fluidcraft.ref.bdim.immersion of the nearest body's signed distance; a face belongs
// to the first body that is strictly nearest), the rigid modes masked by ownership and by the grid's face weights,
// the mixing (bdim.mix), the influence functions (mix of zero with the mode as body velocity), the impulses and the
// mass matrix, the Schur system on all bodies' degrees of freedom with the stops of hinged bodies as an active set,
// the update of the projected field and the potential. The Poisson weights of a stage are mu0 times the face
// weights, and the coarse levels are rebuilt on the device by fluidcraft.ref.multigrid.galerkin (bounded interpolation
// in the bounded directions), the coarsest by multigrid.deflated_inverse.
//
// Bodies: a free sphere (six unknowns: V, Omega about its centre), a box hinged about a fixed axis (one unknown:
// the angular velocity about the axis; the box turns with the angle about the axis through the hinge), or a fixed
// tube (no unknown, at rest; the walls of fluidcraft.ref.hinged: put first, so that it owns a face unless a body is
// strictly nearer).
//
// Device layout: the reference grid's axis order (axis 2 fastest), component d on the lower d-faces, ghost
// layers stored. Every kernel over the grid takes one thread per cell (all three faces of its lower corner);
// the sums are per block (fixed warp tree) and folded in index order, no atomics.
//
// Self-contained (flow.cuh and bounded.cuh are not included: their kernels are defined in flow.cu's
// translation unit). Compiled with --fmad=false like the rest of the core.

#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace fluidcraft::step3d::rb {

constexpr int kMaxBodies = 4;
constexpr int kK = 8;          // unknowns of all bodies at most
constexpr int kSt = 125, kStCentre = 62;
constexpr double kPi = 3.141592653589793;
constexpr int kRowsMix = 3 * kK;            // mixing impulse, per unknown and component
constexpr int kRowsFace = 2 * kK * kK * 3;  // mass matrix and the mixing part of d_imp, per component
constexpr int kRowsCell = (1 + kK) * kK;    // pressure parts of the impulse (phi) and of d_imp (phi_k)

constexpr int kSphere = 0, kBox = 1, kTube = 2;

// The grid.
struct G {
  int n[3];
  int g[3], m[3], b[3];  // ghost layers, interior cells, 1 for a bounded direction
  int64_t cells;
  double h, eps;
  // One slab of a grid split along axis 0 (FlowConfig::part).
  // n[0], m[0] are the whole grid's; the local arrays hold nl0 planes (the p_own own planes, then the halo above, then
  // the halo below); `cells` counts the own cells (the kernels that sum or update), `lcells` every local cell (the
  // weights), `boff` is the first block (256 cells) of this slab in the arrays of partial sums. Without part:
  // lcells = cells, boff = 0, and cell_of, index_of are the plain row-major maps.
  int part, p_start, p_own, nl0;
  int64_t lcells, boff;
};

// A body's constants. Sphere: radius, six unknowns about its centre. Box: half sizes hs along its axes, the axes e0
// and the centre c0 relative to the hinge at angle 0, the hinge point and unit axis, one unknown, the stops.
struct Body {
  int shape, dof, first;
  int form;            // 0: the sphere, box or tube above; 1: a curved leaflet (shape kBox), an aortic root (kTube)
  double par[20];      // form 1: fluidcraft.ref.hinged.leaflet_sdf (18 numbers) or root_sdf (16)
  double radius;
  double hs[3], c0[3], e0[3][3];
  double hinge[3], axis[3];
  double lower, upper;
  int stops;  // 1: lower and/or upper is finite
};

struct Bodies {
  int n, K;
  double eps;
  Body b[kMaxBodies];
  double ext[kK];      // generalized external force over rho_f
  double s[kK];        // density ratio of each unknown's body
};

// A body's geometry in a stage: the sphere's centre, or the box's centre and axes (rows).
struct Pose {
  double cen[3];
  double ax[3][3];
};

// The device state of the bodies and the scalars of the stage in place.
struct Dyn {
  double q[kK], q_prev[kK], t;
  int step, hn;
  double xc[kMaxBodies][3];  // sphere centres
  double theta[kMaxBodies];  // hinge angles
  Pose pose[kMaxBodies];     // the stage's geometry
  double vstar[kK], q_base[kK], q_half[kK];
  double dv[kK];
  double sv[2][kK], simp[2][kK];
  double mass2[kK * kK];
  double bound[4][kK];       // the stage's stops: q_lo, q_hi, q at the low and the high limit (+-inf: none)
  double res3[1 + kK][3];    // (iterations, r.r, b.b) of the stage's solves
  double iters[2][1 + kK], res[2][1 + kK];
  double force[kK];
  double stop[kK];
  int side[kK];
  double ctl[kK];            // the control's generalized force over rho_f (Rigid::set_control), added to ext
};

// The record of a step: t, q, the fluid's force, the stops' reactions and sides, sphere centres, hinge angles,
// iterations and residuals of both stages' solves.
__host__ __device__ constexpr int hist_width() { return 1 + 5 * kK + 3 * kMaxBodies + kMaxBodies + 4 * (1 + kK); }

struct F3 {
  const double* c0;
  const double* c1;
  const double* c2;
  __device__ __forceinline__ const double* operator[](int d) const { return d == 0 ? c0 : (d == 1 ? c1 : c2); }
};

struct W3 {
  double* c0;
  double* c1;
  double* c2;
  __device__ __forceinline__ double* operator[](int d) const { return d == 0 ? c0 : (d == 1 ? c1 : c2); }
};

struct Phis {
  const double* p[1 + kK];  // the stage's potential, then the influence functions
};

__device__ __forceinline__ int wrapn(int i, int n) { return i < 0 ? i + n : (i >= n ? i - n : i); }

__device__ __forceinline__ void cell_of(const G& g, int64_t c, int* i) {
  i[2] = static_cast<int>(c % g.n[2]);
  const int64_t q = c / g.n[2];
  i[1] = static_cast<int>(q % g.n[1]);
  i[0] = static_cast<int>(q / g.n[1]);
  if (g.part) {  // MG3f: the local plane's global index (own planes, the halo above, the halo below)
    const int hl = (g.nl0 - g.p_own) / 2;
    int z = i[0] < g.p_own + hl ? g.p_start + i[0] : g.p_start + i[0] - g.nl0;
    if (z < 0) z += g.n[0];
    if (z >= g.n[0]) z -= g.n[0];
    i[0] = z;
  }
}

__device__ __forceinline__ int64_t index_of(const G& g, const int* i) {
  int z = i[0];
  if (g.part) {  // MG3f: the global plane's local index (it lies among the own and halo planes)
    const int hl = (g.nl0 - g.p_own) / 2;
    int dd = i[0] - g.p_start;
    if (dd < 0) dd += g.n[0];
    z = dd < g.p_own + hl ? dd : g.nl0 - (g.n[0] - dd);
  }
  return (static_cast<int64_t>(z) * g.n[1] + i[1]) * g.n[2] + i[2];
}

__device__ __forceinline__ void shift(const G& g, const int* i, int e, int s, int* j) {
  j[0] = i[0];
  j[1] = i[1];
  j[2] = i[2];
  j[e] = wrapn(i[e] + s, g.n[e]);
}

__device__ __forceinline__ double block_sum(double v, double* sh) {
  const int tid = threadIdx.x, nt = blockDim.x;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  if ((tid & 31) == 0) sh[tid >> 5] = v;
  __syncthreads();
  double t = 0.0;
  if (tid < 32) {
    t = tid < (nt >> 5) ? sh[tid] : 0.0;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffffu, t, o);
  }
  __syncthreads();
  return t;
}

// ---------------------------------------------------------------- geometry

// fluidcraft.ref.grid.Grid.face_mask(d): 1 on the d-faces that carry flux.
__device__ __forceinline__ double face_w(const G& g, int d, const int* i) {
#pragma unroll
  for (int e = 0; e < 3; ++e) {
    if (!g.b[e]) continue;
    const int lo = g.g[e], hi = g.g[e] + g.m[e];
    if (e == d ? !(i[e] > lo && i[e] < hi) : !(i[e] >= lo && i[e] < hi)) return 0.0;
  }
  return 1.0;
}

__device__ __forceinline__ double cell_w(const G& g, const int* i) {
  for (int d = 0; d < 3; ++d)
    if (g.b[d] && !(i[d] >= g.g[d] && i[d] < g.g[d] + g.m[d])) return 0.0;
  return 1.0;
}

// Coordinate e of the lower d-face of cell i (Grid.faces), of the cell centre for d = -1 (Grid.centres).
__device__ __forceinline__ double coord(const G& g, int d, const int* i, int e) {
  return (static_cast<double>(i[e] - g.g[e]) + (e == d ? 0.0 : 0.5)) * g.h;
}

__device__ __forceinline__ double kern0(double x) {
  const double s = x < -1.0 ? -1.0 : (x > 1.0 ? 1.0 : x);
  const double k = 0.5 + 0.5 * s + 0.5 * sin(kPi * s) / kPi;
  return x <= -1.0 ? 0.0 : (x >= 1.0 ? 1.0 : k);
}

__device__ __forceinline__ double kern1(double x) {
  if (fabs(x) >= 1.0) return 0.0;
  const double s = x;
  return 0.25 * (1.0 - s * s) - 0.5 * (s * sin(kPi * s) + (1.0 + cos(kPi * s)) / kPi) / kPi;
}

__device__ __forceinline__ double sgn(double x) { return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0); }

// The signed distance (> 0 in the fluid) and the unit normal of body b at point x (fluidcraft.bench.v3d.sphere,
// fluidcraft.ref.hinged.box_sdf).
// fluidcraft.ref.hinged.root_sdf: the 2D box distance of (px, qr) (positive outside) and its gradient in (x, r).
__device__ __forceinline__ double box2(double px, double qr, double& gx, double& gr) {
  const double mx = px > 0.0 ? px : 0.0, mr = qr > 0.0 ? qr : 0.0;
  const double out = sqrt(mx * mx + mr * mr);
  const double safe = out > 0.0 ? out : 1.0;
  const double mm = px > qr ? px : qr;
  const double inside = mm < 0.0 ? mm : 0.0;
  gx = out > 0.0 ? mx / safe : (px >= qr ? 1.0 : 0.0);
  gr = out > 0.0 ? mr / safe : (px >= qr ? 0.0 : 1.0);
  return out + inside;
}

// The fluid side of an aortic root with a valve housing about B.axis (fluidcraft.ref.hinged.root_sdf, same expression).
__device__ __forceinline__ double root_sdf(const Body& B, const double* pt, double* nrm) {
  const double* a = B.axis;
  const double* p = B.par;
  const double xa = p[0], xb = p[1], ra = p[2], rin = p[3], rd = p[4], hs = p[5], hl = p[6], ee = p[7], rl = p[8],
               phi0 = p[9];
  const double o[3] = {p[10], p[11], p[12]}, ey[3] = {p[13], p[14], p[15]};
  const double ez[3] = {a[1] * ey[2] - a[2] * ey[1], a[2] * ey[0] - a[0] * ey[2], a[0] * ey[1] - a[1] * ey[0]};
  const double span = 2.0 * kPi / 3.0;
  const double k = ee + rl - rd;
  const double rel[3] = {pt[0] - o[0], pt[1] - o[1], pt[2] - o[2]};
  const double x = rel[0] * a[0] + rel[1] * a[1] + rel[2] * a[2];
  const double yy = rel[0] * ey[0] + rel[1] * ey[1] + rel[2] * ey[2];
  const double zz = rel[0] * ez[0] + rel[1] * ez[1] + rel[2] * ez[2];
  const double r = sqrt(yy * yy + zz * zz);
  const double rs = r > 0.0 ? r : 1.0;
  const double er[2] = {yy / rs, zz / rs}, ep[2] = {-zz / rs, yy / rs};
  double gx, gr;
  // A, the inlet tube
  const double sA = -box2(x - xa, r - ra, gx, gr);
  double v[3] = {-gx, -gr, 0.0};
  double s = sA;
  // B, the bore
  const double sB = rin - r;
  if (sB > s) {
    s = sB;
    v[0] = 0.0;
    v[1] = -1.0;
    v[2] = 0.0;
  }
  // C, the root after the housing
  const double phi = atan2(zz, yy);
  const double t = (phi - phi0) / span;
  const double delta = phi - phi0 - span * floor(t + 0.5);
  const double sd = sin(delta), cd = cos(delta);
  const double rt = sqrt(rl * rl - ee * ee * (sd * sd));
  const double lob = ee * cd + rt;
  const double cq = (lob - rd) / k;
  const double cphi = cq > 0.0 ? cq : 0.0;
  const double dcphi = cq > 0.0 ? (-ee * sd - ee * ee * sd * cd / rt) / k : 0.0;
  const double u = (x - xb) / hl;
  const bool in = (u >= 0.0) && (u <= 1.0);
  const double bx = in ? sin(kPi * u) : 0.0;
  const double dbx = in ? (kPi / hl) * cos(kPi * u) : 0.0;
  const double big_r = rd + hs * (bx * cphi);
  const double r_x = hs * (dbx * cphi);
  const double r_p = hs * (bx * dcphi) / rs;
  const double gn = sqrt(1.0 + r_x * r_x + r_p * r_p);
  const double sC = -box2(xb - x, (r - big_r) / gn, gx, gr);
  if (sC > s) {
    s = sC;
    v[0] = -(-gx + gr * (-r_x / gn));
    v[1] = -(gr / gn);
    v[2] = -(gr * (-r_p / gn));
  }
  for (int e = 0; e < 3; ++e)
    nrm[e] = v[0] * a[e] + v[1] * (er[0] * ey[e] + er[1] * ez[e]) + v[2] * (ep[0] * ey[e] + ep[1] * ez[e]);
  return s;
}

// A curved leaflet in its frame (fluidcraft.ref.hinged.leaflet_sdf, same expression): the pose is the box's.
__device__ __forceinline__ double leaflet_sdf(const Body& B, const Pose& P, const double* x, double* nrm) {
  const double* p = B.par;
  const double rc = p[0], th = p[1];
  const double r0 = x[0] - P.cen[0], r1 = x[1] - P.cen[1], r2 = x[2] - P.cen[2];
  double loc[3];
  for (int a = 0; a < 3; ++a) loc[a] = r0 * P.ax[a][0] + r1 * P.ax[a][1] + r2 * P.ax[a][2];
  // the shell
  const double w = loc[2] + rc;
  const double rho = sqrt(loc[1] * loc[1] + w * w);
  const double rs = rho > 0.0 ? rho : 1.0;
  const double sg = sgn(rho - rc);
  double d = fabs(rho - rc) - th;
  double g[3] = {0.0, sg * (loc[1] / rs), sg * (w / rs)};
  // the half spaces
  const double d1 = p[5] - (p[2] * loc[0] + p[3] * loc[1] + p[4] * loc[2]);
  if (d1 > d) {
    d = d1;
    g[0] = -p[2];
    g[1] = -p[3];
    g[2] = -p[4];
  }
  const double d2 = p[9] - (p[6] * loc[0] + p[7] * loc[1] + p[8] * loc[2]);
  if (d2 > d) {
    d = d2;
    g[0] = -p[6];
    g[1] = -p[7];
    g[2] = -p[8];
  }
  // the bore
  const double vb[3] = {loc[0] - p[10], loc[1] - p[11], loc[2] - p[12]};
  const double along = vb[0] * p[13] + vb[1] * p[14] + vb[2] * p[15];
  const double pp[3] = {vb[0] - along * p[13], vb[1] - along * p[14], vb[2] - along * p[15]};
  const double q = sqrt(pp[0] * pp[0] + pp[1] * pp[1] + pp[2] * pp[2]);
  const double qs = q > 0.0 ? q : 1.0;
  const double d3 = q - p[16];
  if (d3 > d) {
    d = d3;
    g[0] = pp[0] / qs;
    g[1] = pp[1] / qs;
    g[2] = pp[2] / qs;
  }
  // the span
  const double d4 = fabs(loc[1]) - p[17];
  if (d4 > d) {
    d = d4;
    g[0] = 0.0;
    g[1] = sgn(loc[1]);
    g[2] = 0.0;
  }
  for (int e = 0; e < 3; ++e) nrm[e] = g[0] * P.ax[0][e] + g[1] * P.ax[1][e] + g[2] * P.ax[2][e];
  return d;
}

__device__ __forceinline__ double body_sdf(const Body& B, const Pose& P, const double* x, double* nrm) {
  if (B.shape == kTube && B.form == 1) return root_sdf(B, x, nrm);
  if (B.shape == kBox && B.form == 1) return leaflet_sdf(B, P, x, nrm);
  if (B.shape == kTube) {
    // a fixed tube of radius `radius` about the line through c0 along the unit axis (fluid inside;
    // fluidcraft.ref.hinged.tube_sdf)
    const double r0 = x[0] - B.c0[0], r1 = x[1] - B.c0[1], r2 = x[2] - B.c0[2];
    const double along = r0 * B.axis[0] + r1 * B.axis[1] + r2 * B.axis[2];
    const double p0 = r0 - along * B.axis[0], p1 = r1 - along * B.axis[1], p2 = r2 - along * B.axis[2];
    const double r = sqrt(p0 * p0 + p1 * p1 + p2 * p2);
    const double rs = r > 0.0 ? r : 1.0;
    nrm[0] = -(p0 / rs);
    nrm[1] = -(p1 / rs);
    nrm[2] = -(p2 / rs);
    return B.radius - r;
  }
  if (B.shape == kSphere) {
    const double dx0 = x[0] - P.cen[0], dx1 = x[1] - P.cen[1], dx2 = x[2] - P.cen[2];
    const double q = sqrt(dx0 * dx0 + dx1 * dx1 + dx2 * dx2);
    const double qs = q > 0.0 ? q : 1.0;
    nrm[0] = dx0 / qs;
    nrm[1] = dx1 / qs;
    nrm[2] = dx2 / qs;
    return q - B.radius;
  }
  const double r0 = x[0] - P.cen[0], r1 = x[1] - P.cen[1], r2 = x[2] - P.cen[2];
  double loc[3], q[3], o[3];
  for (int a = 0; a < 3; ++a) {
    loc[a] = r0 * P.ax[a][0] + r1 * P.ax[a][1] + r2 * P.ax[a][2];
    q[a] = fabs(loc[a]) - B.hs[a];
    o[a] = q[a] > 0.0 ? q[a] : 0.0;
  }
  const double outside = sqrt(o[0] * o[0] + o[1] * o[1] + o[2] * o[2]);
  const double qm = fmax(fmax(q[0], q[1]), q[2]);
  const double d = outside + (qm < 0.0 ? qm : 0.0);
  const double safe = outside > 0.0 ? outside : 1.0;
  const int k = (q[0] >= q[1] && q[0] >= q[2]) ? 0 : (q[1] >= q[2] ? 1 : 2);
  double nl[3];
  for (int a = 0; a < 3; ++a) nl[a] = (outside > 0.0 ? o[a] / safe : (a == k ? 1.0 : 0.0)) * sgn(loc[a]);
  for (int e = 0; e < 3; ++e) nrm[e] = nl[0] * P.ax[0][e] + nl[1] * P.ax[1][e] + nl[2] * P.ax[2][e];
  return d;
}

// The nearest body at point x (the first that is strictly nearest), its distance and normal.
__device__ __forceinline__ int nearest(const Bodies& B, const Dyn* dy, const double* x, double& dist, double* nrm) {
  int owner = 0;
  dist = body_sdf(B.b[0], dy->pose[0], x, nrm);
  for (int b = 1; b < B.n; ++b) {
    double nb[3];
    const double db = body_sdf(B.b[b], dy->pose[b], x, nb);
    if (db < dist) {
      dist = db;
      owner = b;
      nrm[0] = nb[0];
      nrm[1] = nb[1];
      nrm[2] = nb[2];
    }
  }
  return owner;
}

struct FaceGeom {
  double mu0, mu1n[3];
  int owner;
};

// The immersion data on the lower d-face of cell i (d = -1: the cell centre, owner and mu0 only).
__device__ __forceinline__ FaceGeom face_geom(const G& g, const Bodies& B, const Dyn* dy, int d, const int* i) {
  double x[3] = {coord(g, d, i, 0), coord(g, d, i, 1), coord(g, d, i, 2)};
  double dist, nrm[3];
  FaceGeom f;
  f.owner = nearest(B, dy, x, dist, nrm);
  const double xx = dist / g.eps;
  f.mu0 = kern0(xx);
  const double m1 = g.eps * kern1(xx);
  f.mu1n[0] = m1 * nrm[0];
  f.mu1n[1] = m1 * nrm[1];
  f.mu1n[2] = m1 * nrm[2];
  return f;
}

__device__ __forceinline__ bool identity(const FaceGeom& f) {
  return f.mu0 == 1.0 && f.mu1n[0] == 0.0 && f.mu1n[1] == 0.0 && f.mu1n[2] == 0.0;
}

// The body of unknown k and its index in that body.
__device__ __forceinline__ int body_of(const Bodies& B, int k, int& l) {
  for (int b = B.n - 1; b >= 0; --b)
    if (B.b[b].dof > 0 && k >= B.b[b].first) {
      l = k - B.b[b].first;
      return b;
    }
  l = k;
  return 0;
}

// Component d of the unmasked rigid mode of unknown k at point x (free_body.rigid_modes; hinged.rotation_mode).
__device__ __forceinline__ double rigid_at(const Bodies& B, const Dyn* dy, int k, int d, const double* x) {
  int l;
  const int b = body_of(B, k, l);
  const Body& Bd = B.b[b];
  if (Bd.shape == kSphere) {
    if (l < 3) return l == d ? 1.0 : 0.0;
    const int a = l - 3;
    if (a == d) return 0.0;
    const int c = 3 - a - d;
    const double r = x[c] - dy->pose[b].cen[c];
    const int sg = ((d - a) * (a - c) * (c - d)) / 2;  // Levi-Civita (d, a, c)
    return sg > 0 ? r : -r;
  }
  const int e1 = (d + 1) % 3, e2 = (d + 2) % 3;
  return Bd.axis[e1] * (x[e2] - Bd.hinge[e2]) - Bd.axis[e2] * (x[e1] - Bd.hinge[e1]);
}

__device__ __forceinline__ double rigid(const G& g, const Bodies& B, const Dyn* dy, int k, int d, const int* i) {
  const double x[3] = {coord(g, d, i, 0), coord(g, d, i, 1), coord(g, d, i, 2)};
  return rigid_at(B, dy, k, d, x);
}

// The masked mode: face weight times (ownership times the rigid mode).
__device__ __forceinline__ double mode_f(const G& g, const Bodies& B, const Dyn* dy, int k, int d, const int* i,
                                         int owner) {
  int l;
  const int b = body_of(B, k, l);
  const double own = owner == b ? 1.0 : 0.0;
  return face_w(g, d, i) * (own * rigid(g, B, dy, k, d, i));
}

__device__ __forceinline__ double mode(const G& g, const Bodies& B, const Dyn* dy, int k, int d, const int* i) {
  return mode_f(g, B, dy, k, d, i, face_geom(g, B, dy, d, i).owner);
}

// The body velocity on the face: sum over bodies of own_b (sum over its unknowns of v_k e_k).
__device__ __forceinline__ double body_vel(const G& g, const Bodies& B, const Dyn* dy, int d, const int* i,
                                           const double* v) {
  const int owner = face_geom(g, B, dy, d, i).owner;
  double total = 0.0;
  for (int b = 0; b < B.n; ++b) {
    const Body& Bd = B.b[b];
    double s = 0.0;
    for (int k = Bd.first; k < Bd.first + Bd.dof; ++k) s = s + v[k] * mode_f(g, B, dy, k, d, i, owner);
    const double part = (owner == b ? 1.0 : 0.0) * s;
    total = b == 0 ? part : total + part;
  }
  return total;
}

// The influence field of unknown k on the face: coef * bdim.mix(0, imm with body e_k).
__device__ __forceinline__ double influence(const G& g, const Bodies& B, const Dyn* dy, int k, int d, const int* i,
                                            double coef) {
  const FaceGeom f = face_geom(g, B, dy, d, i);
  const double e = mode_f(g, B, dy, k, d, i, f.owner);
  if (identity(f)) return coef * (f.mu0 * 0.0 + (1.0 - f.mu0) * e);
  double ddn = 0.0;
  for (int a = 0; a < 3; ++a) {
    int jp[3], jm[3];
    shift(g, i, a, 1, jp);
    shift(g, i, a, -1, jm);
    ddn = ddn + f.mu1n[a] * ((0.0 - mode(g, B, dy, k, d, jp)) - (0.0 - mode(g, B, dy, k, d, jm)));
  }
  ddn = ddn / (2.0 * g.h);
  return coef * ((f.mu0 * 0.0 + (1.0 - f.mu0) * e) + ddn);
}

// ---------------------------------------------------------------- per stage

__global__ void __launch_bounds__(256) weights(const G g, const Bodies B, const Dyn* __restrict__ dy, W3 w) {
  const int64_t c = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (c >= g.lcells) return;
  int i[3];
  cell_of(g, c, i);
  for (int d = 0; d < 3; ++d) w[d][c] = face_geom(g, B, dy, d, i).mu0 * face_w(g, d, i);
}

// The mixing of the stage's filled candidate f into mo (bdim.mix with the body velocity v*), and the per-block
// sums of the impulse's mixing part, part[(k * 3 + d) * nb + block] = sum e_k,d (mixed - f_ref)_d, with
// mixed - f_ref = g - f (stage 1) and (u1 + g) / 2 - (u1 + f) / 2 (stage 2).
template <int Stage>
__global__ void __launch_bounds__(256) mix(const G g, const Bodies B, const Dyn* __restrict__ dy, const F3 f,
                                           const F3 u1, W3 mo, double* __restrict__ part, int nb) {
  __shared__ double sh[32];
  const int64_t c = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  const bool on = c < g.cells;
  const int K = B.K;
  double integ[3] = {0.0, 0.0, 0.0};
  int i[3] = {0, 0, 0};
  int own[3] = {0, 0, 0};
  if (on) {
    cell_of(g, c, i);
    const double* v = dy->vstar;
    for (int d = 0; d < 3; ++d) {
      const FaceGeom fg = face_geom(g, B, dy, d, i);
      own[d] = fg.owner;
      const double fv = __ldg(f[d] + c);
      double out = fv;
      if (!identity(fg)) {
        const double b = body_vel(g, B, dy, d, i, v);
        double ddn = 0.0;
        for (int a = 0; a < 3; ++a) {
          int jp[3], jm[3];
          shift(g, i, a, 1, jp);
          shift(g, i, a, -1, jm);
          const double gp = __ldg(f[d] + index_of(g, jp)) - body_vel(g, B, dy, d, jp, v);
          const double gm = __ldg(f[d] + index_of(g, jm)) - body_vel(g, B, dy, d, jm, v);
          ddn = ddn + fg.mu1n[a] * (gp - gm);
        }
        ddn = ddn / (2.0 * g.h);
        out = (fg.mu0 * fv + (1.0 - fg.mu0) * b) + ddn;
      }
      mo[d][c] = out;
      if (Stage == 1) {
        integ[d] = out - fv;
      } else {
        const double a1 = __ldg(u1[d] + c);
        integ[d] = 0.5 * (a1 + out) - 0.5 * (a1 + fv);
      }
    }
  }
  for (int k = 0; k < K; ++k)
    for (int d = 0; d < 3; ++d) {
      const double e = on ? mode_f(g, B, dy, k, d, i, own[d]) : 0.0;
      const double t = block_sum(e * integ[d], sh);
      if (threadIdx.x == 0) part[(k * 3 + d) * static_cast<int64_t>(nb) + g.boff + blockIdx.x] = t;
    }
}

// The start of influence solve k: x = 0, r = -rhs with rhs = div(influence_k) on the live cells.
__global__ void __launch_bounds__(256) inf_init(const G g, const Bodies B, const Dyn* __restrict__ dy, int k,
                                                double coef, const unsigned char* __restrict__ dead,
                                                double* __restrict__ x, double* __restrict__ r,
                                                double* __restrict__ part_bb, double* __restrict__ part_rr) {
  __shared__ double sh[32];
  const int64_t c = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  double abb = 0.0, arr = 0.0;
  if (c < g.cells) {
    int i[3];
    cell_of(g, c, i);
    double rhs = 0.0;
    if (!dead[c]) {
      double acc = 0.0;
      for (int d = 0; d < 3; ++d) {
        int jp[3];
        shift(g, i, d, 1, jp);
        acc = acc + (influence(g, B, dy, k, d, jp, coef) - influence(g, B, dy, k, d, i, coef));
      }
      rhs = acc / g.h;
    }
    const double rv = -rhs - 0.0;
    x[c] = 0.0;
    r[c] = rv;
    abb = fma(rhs, rhs, abb);
    arr = fma(rv, rv, arr);
  }
  const double tb = block_sum(abb, sh);
  const double tr = block_sum(arr, sh);
  if (threadIdx.x == 0) {
    part_bb[g.boff + blockIdx.x] = tb;
    part_rr[g.boff + blockIdx.x] = tr;
  }
}

// The face sums of the stage's Schur system, per block (K unknowns):
//   part[((j * K + k) * 3 + d) * nb + b]          = sum e_j,d ((1 - mu0_d) e_k,d)   (the mass matrix)
//   part[((K * K + j * K + k) * 3 + d) * nb + b]  = sum e_j,d w_k,d                 (the mixing part of d_imp)
__global__ void __launch_bounds__(256) face_sums(const G g, const Bodies B, const Dyn* __restrict__ dy, double coef,
                                                 double* __restrict__ part, int nb) {
  __shared__ double sh[32];
  const int64_t c = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  const bool on = c < g.cells;
  const int K = B.K;
  double e[kK][3], w[kK][3], om[3];
  for (int d = 0; d < 3; ++d) {
    om[d] = 0.0;
    for (int k = 0; k < kK; ++k) e[k][d] = w[k][d] = 0.0;
  }
  if (on) {
    int i[3];
    cell_of(g, c, i);
    for (int d = 0; d < 3; ++d) {
      const FaceGeom fg = face_geom(g, B, dy, d, i);
      om[d] = 1.0 - fg.mu0;
      for (int k = 0; k < K; ++k) {
        e[k][d] = mode_f(g, B, dy, k, d, i, fg.owner);
        w[k][d] = identity(fg) ? 0.0 : influence(g, B, dy, k, d, i, coef);
      }
    }
  }
  for (int j = 0; j < K; ++j)
    for (int k = 0; k < K; ++k)
      for (int d = 0; d < 3; ++d) {
        const double a = block_sum(e[j][d] * (om[d] * e[k][d]), sh);
        const double b = block_sum(e[j][d] * w[k][d], sh);
        if (threadIdx.x == 0) {
          part[((j * K + k) * 3 + d) * static_cast<int64_t>(nb) + g.boff + blockIdx.x] = a;
          part[((K * K + j * K + k) * 3 + d) * static_cast<int64_t>(nb) + g.boff + blockIdx.x] = b;
        }
      }
}

// The cell sums of the impulse's pressure parts, per block: part[(x * K + j) * nb + b] = sum own_j phi_x
// div(mu0 r_j), own_j the interior cells whose centre belongs to unknown j's body, phi_0 the stage's potential and
// phi_{1+k} the influence functions, r_j the unmasked rigid modes.
__global__ void __launch_bounds__(256) cell_sums(const G g, const Bodies B, const Dyn* __restrict__ dy, const Phis P,
                                                 double* __restrict__ part, int nb) {
  __shared__ double sh[32];
  const int64_t c = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  const int K = B.K;
  double dv[kK], own[kK];
  for (int j = 0; j < kK; ++j) dv[j] = own[j] = 0.0;
  if (c < g.cells) {
    int i[3];
    cell_of(g, c, i);
    const int oc = face_geom(g, B, dy, -1, i).owner;
    const double cw = cell_w(g, i);
    double mlo[3], mhi[3];
    int jp[3][3];
    for (int d = 0; d < 3; ++d) {
      shift(g, i, d, 1, jp[d]);
      mlo[d] = face_geom(g, B, dy, d, i).mu0;
      mhi[d] = face_geom(g, B, dy, d, jp[d]).mu0;
    }
    for (int j = 0; j < K; ++j) {
      int l;
      own[j] = (body_of(B, j, l) == oc ? 1.0 : 0.0) * cw;
      double acc = 0.0;
      for (int d = 0; d < 3; ++d)
        acc = acc + (mhi[d] * rigid(g, B, dy, j, d, jp[d]) - mlo[d] * rigid(g, B, dy, j, d, i));
      dv[j] = acc / g.h;
    }
  }
  for (int x = 0; x < 1 + K; ++x) {
    const double ph = c < g.cells ? __ldg(P.p[x] + c) : 0.0;
    for (int j = 0; j < K; ++j) {
      const double t = block_sum(own[j] * ph * dv[j], sh);
      if (threadIdx.x == 0) part[(x * K + j) * static_cast<int64_t>(nb) + g.boff + blockIdx.x] = t;
    }
  }
}

__global__ void __launch_bounds__(256) fold_rows(const double* __restrict__ part, int nb, int count, double* out) {
  __shared__ double sh[32];
  for (int q = 0; q < count; ++q) {
    double s = 0.0;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) s += part[static_cast<int64_t>(q) * nb + b];
    const double t = block_sum(s, sh);
    if (threadIdx.x == 0) out[q] = t;
  }
}

// u_d += sum_k dv_k (w_k,d - mu_d (G phi_k)_d), phi += sum_k dv_k phi_k.
__global__ void __launch_bounds__(256) schur_update(const G g, const Bodies B, const Dyn* __restrict__ dy, double coef,
                                                    const F3 mu, const Phis P, W3 u, double* __restrict__ phi) {
  const int64_t c = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (c >= g.cells) return;
  int i[3];
  cell_of(g, c, i);
  const int K = B.K;
  double dv[kK];
  for (int k = 0; k < K; ++k) dv[k] = dy->dv[k];
  for (int d = 0; d < 3; ++d) {
    int jm[3];
    shift(g, i, d, -1, jm);
    const int64_t cm = index_of(g, jm);
    const double md = __ldg(mu[d] + c);
    double s = 0.0;
    for (int k = 0; k < K; ++k) {
      const double gk = (__ldg(P.p[1 + k] + c) - __ldg(P.p[1 + k] + cm)) / g.h;
      s = s + dv[k] * (influence(g, B, dy, k, d, i, coef) - md * gk);
    }
    u[d][c] = u[d][c] + s;
  }
  double s = 0.0;
  for (int k = 0; k < K; ++k) s = s + dv[k] * __ldg(P.p[1 + k] + c);
  phi[c] = phi[c] + s;
}

// ---------------------------------------------------------------- the bodies (one thread)

__device__ inline void solve_small(int n, const double* a_in, const double* b_in, double* x) {
  double a[kK][kK], b[kK];
  for (int i = 0; i < n; ++i) {
    b[i] = b_in[i];
    for (int j = 0; j < n; ++j) a[i][j] = a_in[i * n + j];
  }
  for (int k = 0; k < n; ++k) {
    int piv = k;
    for (int i = k + 1; i < n; ++i)
      if (fabs(a[i][k]) > fabs(a[piv][k])) piv = i;
    if (piv != k) {
      for (int j = 0; j < n; ++j) {
        const double t = a[k][j];
        a[k][j] = a[piv][j];
        a[piv][j] = t;
      }
      const double t = b[k];
      b[k] = b[piv];
      b[piv] = t;
    }
    for (int i = k + 1; i < n; ++i) {
      const double l = a[i][k] / a[k][k];
      for (int j = k + 1; j < n; ++j) a[i][j] -= l * a[k][j];
      b[i] -= l * b[k];
    }
  }
  for (int i = n - 1; i >= 0; --i) {
    double s = b[i];
    for (int j = i + 1; j < n; ++j) s -= a[i][j] * x[j];
    x[i] = s / a[i][i];
  }
}

// Rodrigues: v turned by the angle (cosine c, sine s) about the unit axis a.
__device__ __forceinline__ void turn(const double* a, double c, double s, const double* v, double* out) {
  const double dot = a[0] * v[0] + a[1] * v[1] + a[2] * v[2];
  const double cr[3] = {a[1] * v[2] - a[2] * v[1], a[2] * v[0] - a[0] * v[2], a[0] * v[1] - a[1] * v[0]};
  for (int e = 0; e < 3; ++e) out[e] = (v[e] * c + cr[e] * s) + a[e] * (dot * (1.0 - c));
}

// The geometry of body b at its stage position: the sphere at x, the box at angle th.
__device__ inline void place(const Bodies& B, Dyn* d, int b, const double* x, double th) {
  const Body& Bd = B.b[b];
  Pose& P = d->pose[b];
  if (Bd.shape == kTube) return;
  if (Bd.shape == kSphere) {
    for (int e = 0; e < 3; ++e) P.cen[e] = x[e];
    return;
  }
  const double c = cos(th), s = sin(th);
  double r[3];
  turn(Bd.axis, c, s, Bd.c0, r);
  for (int e = 0; e < 3; ++e) P.cen[e] = Bd.hinge[e] + r[e];
  for (int a = 0; a < 3; ++a) turn(Bd.axis, c, s, Bd.e0[a], P.ax[a]);
}

__device__ inline void no_bounds(Dyn* d, int K) {
  for (int k = 0; k < K; ++k) {
    d->bound[0][k] = -INFINITY;
    d->bound[1][k] = INFINITY;
    d->bound[2][k] = 0.0;
    d->bound[3][k] = 0.0;
  }
}

// The first stage at the state: the geometry at the state, v* = q, nothing accumulated, the stops of stage 1
// (hinged.make_hinged_step: reach = (limit - angle) / dt, both as the bound and as the velocity at it).
// The poses of the stored state (xc, theta) without the step's other work (M2b: the whole rebuild after set_body).
__global__ void place_state(const Bodies B, Dyn* d) {
  if (threadIdx.x || blockIdx.x) return;
  for (int b = 0; b < B.n; ++b) place(B, d, b, d->xc[b], d->theta[b]);
}

__global__ void step_begin(const Bodies B, Dyn* d, double dt) {
  if (threadIdx.x || blockIdx.x) return;
  no_bounds(d, B.K);
  for (int b = 0; b < B.n; ++b) {
    place(B, d, b, d->xc[b], d->theta[b]);
    const Body& Bd = B.b[b];
    if (Bd.shape == kBox && Bd.stops) {
      const int k = Bd.first;
      const double lo = (Bd.lower - d->theta[b]) / dt, hi = (Bd.upper - d->theta[b]) / dt;
      d->bound[0][k] = lo;
      d->bound[1][k] = hi;
      d->bound[2][k] = lo;
      d->bound[3][k] = hi;
    }
  }
  for (int k = 0; k < B.K; ++k) {
    d->vstar[k] = d->q[k];
    d->q_base[k] = 0.0;
    d->q_half[k] = 0.0;
    d->dv[k] = 0.0;
    d->stop[k] = 0.0;
    d->side[k] = 0;
  }
}

__global__ void solved(Dyn* d, int stage, int j, const double* __restrict__ r3) {
  if (threadIdx.x || blockIdx.x) return;
  const double* s = r3 ? r3 : d->res3[j];
  d->iters[stage][j] = s[0];
  const double bn = sqrt(s[2]);
  d->res[stage][j] = sqrt(s[1]) / (bn > 0.0 ? bn : 1.0);
}

// The Schur system of the stage (free_body.make_coupled_step, hinged.make_hinged_step): sums = [mixing part (3K),
// face sums (6 K K), cell sums ((1 + K) K)]; the stops as an active set.
__global__ void schur(const Bodies B, Dyn* d, const double* __restrict__ sums, int stage, double coef, double vol,
                      double dt) {
  if (threadIdx.x || blockIdx.x) return;
  const int K = B.K;
  const double* smix = sums;
  const double* sface = sums + 3 * K;
  const double* scell = sums + 3 * K + 6 * K * K;
  double imp[kK], mass[kK * kK], dimp[kK * kK];
  for (int j = 0; j < K; ++j) {
    const double mixp = vol * (((0.0 + smix[j * 3]) + smix[j * 3 + 1]) + smix[j * 3 + 2]);
    imp[j] = mixp + vol * scell[j];
    for (int k = 0; k < K; ++k) {
      const double* a = sface + (j * K + k) * 3;
      const double* b = sface + (K * K + j * K + k) * 3;
      mass[j * K + k] = vol * (((0.0 + a[0]) + a[1]) + a[2]);
      dimp[j * K + k] = vol * (((0.0 + b[0]) + b[1]) + b[2]) + vol * scell[(1 + k) * K + j];
    }
  }
  double res[kK], nres[kK], jac[kK * kK], dv[kK];
  for (int j = 0; j < K; ++j) {
    const double sr = B.s[j] - 1.0;
    double acc = 0.0;
    for (int k = 0; k < K; ++k) {
      const double q_end = d->q_base[k] + coef * d->vstar[k];
      acc = acc + (sr * mass[j * K + k]) * (q_end - d->q[k]);
    }
    res[j] = acc / dt + (d->q_half[j] + imp[j]) / dt - (B.ext[j] + d->ctl[j]);
    nres[j] = -res[j];
    for (int k = 0; k < K; ++k) jac[j * K + k] = coef * (sr * mass[j * K + k] / dt) + dimp[j * K + k] / dt;
  }
  solve_small(K, jac, nres, dv);
  // the stops: a body past a limit gets its row replaced by the velocity that keeps it there, until no further one
  bool low[kK] = {}, high[kK] = {}, hit[kK] = {};
  bool any = false;
  for (int pass = 0; pass < K; ++pass) {
    bool more = false;
    for (int k = 0; k < K; ++k) {
      if (hit[k]) continue;
      const double q_free = d->q_base[k] + coef * (d->vstar[k] + dv[k]);
      if (q_free < d->bound[0][k]) low[k] = more = true;
      else if (q_free > d->bound[1][k]) high[k] = more = true;
      hit[k] = low[k] || high[k];
    }
    if (!more) break;
    any = true;
    double jc[kK * kK], rc[kK], ds[kK];
    for (int k = 0; k < K; ++k) {
      ds[k] = hit[k] ? ((low[k] ? d->bound[2][k] : d->bound[3][k]) - d->q_base[k]) / coef - d->vstar[k] : 0.0;
      for (int j = 0; j < K; ++j) jc[k * K + j] = hit[k] ? (j == k ? 1.0 : 0.0) : jac[k * K + j];
      rc[k] = hit[k] ? ds[k] : nres[k];
    }
    solve_small(K, jc, rc, dv);
    for (int k = 0; k < K; ++k)
      if (hit[k]) dv[k] = ds[k];
  }
  for (int j = 0; j < K; ++j) {
    double acc = 0.0;
    for (int k = 0; k < K; ++k) acc = acc + jac[j * K + k] * dv[k];
    d->stop[j] = (any && hit[j]) ? res[j] + acc : 0.0;
    d->side[j] = high[j] ? 1 : (low[j] ? -1 : 0);
  }
  for (int j = 0; j < K; ++j) {
    d->dv[j] = dv[j];
    d->sv[stage][j] = d->vstar[j] + dv[j];
    double acc = 0.0;
    for (int k = 0; k < K; ++k) acc = acc + dimp[j * K + k] * dv[k];
    d->simp[stage][j] = imp[j] + acc;
  }
  if (stage == 1)
    for (int j = 0; j < K * K; ++j) d->mass2[j] = mass[j];
}

// After stage 1: the second stage's geometry (spheres at xc + dt V, boxes at the clipped angle + dt omega), v* = 2 q1
// - q, q_base = q1 / 2, the impulse so far imp1 / 2, the stops of stage 2 (bound 2 reach - q, velocity 0 at it).
__global__ void stage1_end(const Bodies B, Dyn* d, double dt) {
  if (threadIdx.x || blockIdx.x) return;
  no_bounds(d, B.K);
  for (int b = 0; b < B.n; ++b) {
    const Body& Bd = B.b[b];
    const int k0 = Bd.first;
    if (Bd.shape == kTube) continue;
    if (Bd.shape == kSphere) {
      double x1[3];
      for (int e = 0; e < 3; ++e) x1[e] = d->xc[b][e] + dt * d->q[k0 + e];
      place(B, d, b, x1, 0.0);
    } else {
      double th1 = d->theta[b] + dt * d->q[k0];
      if (Bd.stops) {
        th1 = th1 < Bd.lower ? Bd.lower : (th1 > Bd.upper ? Bd.upper : th1);
        const double lo = (Bd.lower - d->theta[b]) / dt, hi = (Bd.upper - d->theta[b]) / dt;
        d->bound[0][k0] = 2.0 * lo - d->q[k0];
        d->bound[1][k0] = 2.0 * hi - d->q[k0];
        d->bound[2][k0] = 0.0;
        d->bound[3][k0] = 0.0;
      }
      place(B, d, b, nullptr, th1);
    }
  }
  for (int k = 0; k < B.K; ++k) {
    const double q1 = d->sv[0][k];
    d->vstar[k] = 2.0 * q1 - d->q[k];
    d->q_base[k] = 0.5 * q1;
    d->q_half[k] = 0.5 * d->simp[0][k];
    d->dv[k] = 0.0;
  }
}

// The end of the step: q_(n+1), the sphere centres (trapezoidal), the angles (trapezoidal, landing on a stop ends at
// rest on it), the fluid's force over the step and the record.
__global__ void step_end(const Bodies B, Dyn* d, double dt, double* __restrict__ hist, int cap) {
  if (threadIdx.x || blockIdx.x) return;
  const int K = B.K;
  double q2[kK], diff[kK];
  for (int k = 0; k < K; ++k) q2[k] = d->q_base[k] + 0.5 * d->sv[1][k];
  for (int b = 0; b < B.n; ++b) {
    const Body& Bd = B.b[b];
    const int k0 = Bd.first;
    if (Bd.shape == kTube) continue;
    if (Bd.shape == kSphere) {
      for (int e = 0; e < 3; ++e) d->xc[b][e] = d->xc[b][e] + 0.5 * dt * (d->q[k0 + e] + q2[k0 + e]);
    } else {
      double th = d->theta[b] + dt * (0.5 * (d->q[k0] + q2[k0]));
      if (Bd.stops) {
        const int side = d->side[k0];
        if (side != 0) {
          q2[k0] = 0.0;
          th = side < 0 ? Bd.lower : Bd.upper;
        } else {
          th = th < Bd.lower ? Bd.lower : (th > Bd.upper ? Bd.upper : th);
        }
      }
      d->theta[b] = th;
    }
  }
  for (int k = 0; k < K; ++k) diff[k] = q2[k] - d->q[k];
  for (int j = 0; j < K; ++j) {
    double acc = 0.0;
    for (int k = 0; k < K; ++k) acc = acc + d->mass2[j * K + k] * diff[k];
    d->force[j] = -(0.5 * d->simp[0][j] + d->simp[1][j]) / dt + acc / dt;
  }
  for (int k = 0; k < K; ++k) {
    d->q_prev[k] = d->q[k];
    d->q[k] = q2[k];
  }
  d->t = d->t + dt;
  d->step += 1;
  const int slot = d->hn < cap ? d->hn : cap - 1;
  double* row = hist + static_cast<int64_t>(slot) * hist_width();
  int o = 0;
  row[o++] = d->t;
  for (int k = 0; k < kK; ++k) row[o++] = k < K ? d->q[k] : 0.0;
  for (int k = 0; k < kK; ++k) row[o++] = k < K ? d->force[k] : 0.0;
  for (int k = 0; k < kK; ++k) row[o++] = k < K ? d->stop[k] : 0.0;
  for (int k = 0; k < kK; ++k) row[o++] = k < K ? static_cast<double>(d->side[k]) : 0.0;
  for (int k = 0; k < kK; ++k) row[o++] = k < K ? d->q_prev[k] : 0.0;
  for (int b = 0; b < kMaxBodies; ++b)
    for (int e = 0; e < 3; ++e) row[o++] = b < B.n ? d->xc[b][e] : 0.0;
  for (int b = 0; b < kMaxBodies; ++b) row[o++] = b < B.n ? d->theta[b] : 0.0;
  for (int s = 0; s < 2; ++s)
    for (int j = 0; j < 1 + kK; ++j) row[o++] = d->iters[s][j];
  for (int s = 0; s < 2; ++s)
    for (int j = 0; j < 1 + kK; ++j) row[o++] = d->res[s][j];
  d->hn += 1;
}

// ---------------------------------------------------------------- the coarse levels (multigrid.galerkin)
//
// _galerkin_axis along one axis: out[big][I] = sum over t = -1..2 (outer) and the input offsets s (inner,
// ascending) with tp = t + s - 2 big in {-1, 0, 1, 2} of (w[t][I] w[tp][I + big]) in[s][2 I + t], the first
// term assigned and the others added in that order; the fine index wraps (jnp.roll), and along a bounded axis
// the weights are those of _interp_weights (the first and last coarse cells copy their fine end cells) with
// w[tp][I + big] = 0 where I + big leaves the level. The passes run over the coarsened axes in order 0, 1, 2;
// the last one scales by 1 / 2^(halved axes). An axis that is not coarsened keeps its offsets (radius 1 on the
// first level), padded to radius 2 at the end (`pad`). Arrays are [offsets][cells], both row-major.

struct Pass {
  int axis;
  int ni[3], no[3];  // offsets per axis, input and output (3 or 5)
  int gi[3], go[3];  // cells per axis, input and output
  int periodic;      // along the pass axis
  int faces;         // 1: the input is the face stencil of the weights (multigrid.face_stencil)
  double scale;
  double hh;         // h * h (faces)
};

__device__ __forceinline__ double interp_w(int t, int I, int nc, int periodic) {
  double w = (t == 0 || t == 1) ? 0.75 : 0.25;
  if (!periodic) {
    if (I == 0) {
      if (t == 0) w = 0.75 + 0.25;
      if (t == -1) w = 0.0;
    }
    if (I == nc - 1) {
      if (t == 1) w = 0.75 + 0.25;
      if (t == 2) w = 0.0;
    }
  }
  return w;
}

// face_stencil at fine cell f, offset s (-1..1 per axis).
__device__ __forceinline__ double face_entry(const Pass& P, const F3& w, const int* f, const int* s) {
  const int nz = (s[0] != 0) + (s[1] != 0) + (s[2] != 0);
  if (nz > 1) return 0.0;
  const int* n = P.gi;
  auto at = [&](int d, int up) {
    int j[3] = {f[0], f[1], f[2]};
    if (up) j[d] = j[d] + 1 == n[d] ? 0 : j[d] + 1;
    return __ldg(w[d] + (static_cast<int64_t>(j[0]) * n[1] + j[1]) * n[2] + j[2]);
  };
  if (nz == 1) {
    for (int d = 0; d < 3; ++d) {
      if (s[d] == -1) return -at(d, 0) / P.hh;
      if (s[d] == 1) return -at(d, 1) / P.hh;
    }
  }
  return (((0.0 + (at(0, 0) + at(0, 1))) + (at(1, 0) + at(1, 1))) + (at(2, 0) + at(2, 1))) / P.hh;
}

// One output element of a Galerkin pass: output cell j, output offset o (the whole-level pass and the region pass of
// M2b both call this, so an element has the same bits either way).
__device__ __forceinline__ double gal_value(const Pass& P, const F3& w, const double* __restrict__ in, const int* j,
                                            const int* o) {
  const int ax = P.axis;
  const int rin = (P.ni[ax] - 1) / 2;
  const int big = o[ax] - 2;
  const int nc = P.go[ax], nf = P.gi[ax];
  const int I = j[ax];
  const int64_t gin = static_cast<int64_t>(P.gi[0]) * P.gi[1] * P.gi[2];
  int f[3] = {j[0], j[1], j[2]}, oi[3] = {o[0], o[1], o[2]};
  double acc = 0.0;
  bool first = true;
  for (int t = -1; t <= 2; ++t) {
    f[ax] = wrapn(2 * I + t, nf);
    const double wt = interp_w(t, I, nc, P.periodic);
    for (int s = -rin; s <= rin; ++s) {
      const int tp = t + s - 2 * big;
      if (tp < -1 || tp > 2) continue;
      const int I2 = I + big;
      double wtp;
      if (P.periodic) wtp = interp_w(tp, ((I2 % nc) + nc) % nc, nc, 1);
      else wtp = (I2 >= 0 && I2 < nc) ? interp_w(tp, I2, nc, 0) : 0.0;
      const double fac = wt * wtp;
      oi[ax] = s + rin;
      double v;
      if (P.faces) {
        const int so[3] = {oi[0] - 1, oi[1] - 1, oi[2] - 1};
        v = face_entry(P, w, f, so);
      } else {
        const int64_t ol = (static_cast<int64_t>(oi[0]) * P.ni[1] + oi[1]) * P.ni[2] + oi[2];
        const int64_t cl = (static_cast<int64_t>(f[0]) * P.gi[1] + f[1]) * P.gi[2] + f[2];
        v = __ldg(in + ol * gin + cl);
      }
      const double term = fac * v;
      acc = first ? term : acc + term;
      first = false;
    }
  }
  return acc * P.scale;
}

__global__ void __launch_bounds__(256) gal_pass(const Pass P, const F3 w, const double* __restrict__ in,
                                                double* __restrict__ out) {
  const int64_t gout = static_cast<int64_t>(P.go[0]) * P.go[1] * P.go[2];
  const int64_t total = static_cast<int64_t>(P.no[0]) * P.no[1] * P.no[2] * gout;
  const int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (e >= total) return;
  int64_t cell = e % gout;
  int off = static_cast<int>(e / gout);
  int j[3], o[3];
  j[2] = static_cast<int>(cell % P.go[2]);
  cell /= P.go[2];
  j[1] = static_cast<int>(cell % P.go[1]);
  j[0] = static_cast<int>(cell / P.go[1]);
  o[2] = off % P.no[2];
  off /= P.no[2];
  o[1] = off % P.no[1];
  o[0] = off / P.no[1];
  out[e] = gal_value(P, w, in, j, o);
}

// ---------------------------------------------------------------- Galerkin near the bodies (poisson-perf M2b)
//
// A coarse cell I of level k depends only on the rows
// 2I - 1 .. 2I + 2 of level k - 1 (one row of a non-coarsened direction), and the rows of level 0 (the face stencil)
// only on the face weights at f and f + 1; the weights differ from the previous rebuild's only within the moving
// bodies' bands at the previous and the present position. So each rebuild recomputes, per level, a box of fixed
// widths (set on the host) whose start the device takes from the bodies' poses (gal_regions); the elements outside
// keep the values of the previous rebuild, which equal what a whole rebuild would give. The region passes write
// the same elements as gal_pass, by the same expression (gal_value), into the same whole-level arrays.

struct RegionCfg {
  int L;
  int n[12][3];       // level shapes
  int co[12][3];      // level k - 1 -> k halves direction d
  int w[12][3];       // per level: region widths (>= n: the whole direction)
  int np[12];         // passes of level k
  int pax[12][3];     // their axes
  int pw[12][3][3];   // pass q of level k: region widths of its output (>= go: whole)
  int pg[12][3][3];   // pass q of level k: its output grid (go)
  int per[3];         // periodic directions
  int nbod;
  int use[kMaxBodies];   // 1: the body moves and has a bounding sphere about its pose centre
  double rad[kMaxBodies];
  double extra;          // eps + h
};

// level-0 rows (unwrapped) touched by body b's band about its present pose
__device__ __forceinline__ void band_rows(const G& g, const RegionCfg& C, const Dyn* d, int b, int* lo, int* hi) {
  const double R = C.rad[b] + C.extra;
  for (int e = 0; e < 3; ++e) {
    const double c = d->pose[b].cen[e];
    lo[e] = static_cast<int>(floor((c - R) / g.h)) + g.g[e] - 2;
    hi[e] = static_cast<int>(ceil((c + R) / g.h)) + g.g[e] + 3;  // exclusive
  }
}

__device__ __forceinline__ int floor_half(int a) { return a >= 0 ? a / 2 : -((-a + 1) / 2); }

// One thread. st: [0..2] previous box lo, [3..5] previous box hi, [6] error (the union of the previous and the present
// boxes is wider than the level-0 region). ls[k * 3 + e]: level k's region start; ps[(k * 3 + q) * 3 + e]: pass q's.
// init = 1 (after a whole rebuild): only the previous box is set.
__global__ void gal_regions(const RegionCfg C, const G g, const Dyn* __restrict__ d, int init, int* __restrict__ st,
                            int* __restrict__ ls, int* __restrict__ ps) {
  if (threadIdx.x || blockIdx.x) return;
  int lo[3] = {1 << 30, 1 << 30, 1 << 30}, hi[3] = {-(1 << 30), -(1 << 30), -(1 << 30)};
  for (int b = 0; b < C.nbod; ++b) {
    if (!C.use[b]) continue;
    int l[3], h[3];
    band_rows(g, C, d, b, l, h);
    for (int e = 0; e < 3; ++e) {
      lo[e] = min(lo[e], l[e]);
      hi[e] = max(hi[e], h[e]);
    }
  }
  int ul[3], uh[3];
  for (int e = 0; e < 3; ++e) {
    ul[e] = init ? lo[e] : min(lo[e], st[e]);
    uh[e] = init ? hi[e] : max(hi[e], st[3 + e]);
    st[e] = lo[e];
    st[3 + e] = hi[e];
  }
  if (init) return;
  int s[3];
  for (int e = 0; e < 3; ++e) {
    if (C.w[0][e] >= C.n[0][e]) {
      s[e] = 0;
    } else {
      if (uh[e] - ul[e] > C.w[0][e]) st[6] = 1;
      s[e] = ul[e];
    }
    ls[e] = s[e];
  }
  for (int k = 1; k < C.L; ++k) {
    for (int e = 0; e < 3; ++e) {
      int v = C.co[k][e] ? floor_half(s[e] - 2) : s[e];
      if (C.w[k][e] >= C.n[k][e]) v = 0;
      s[e] = v;
      ls[k * 3 + e] = v;
    }
    int cur[3] = {s[0], s[1], s[2]};
    for (int q = C.np[k] - 1; q >= 0; --q) {
      for (int e = 0; e < 3; ++e) ps[(k * 3 + q) * 3 + e] = C.pw[k][q][e] >= C.pg[k][q][e] ? 0 : cur[e];
      const int ax = C.pax[k][q];
      for (int e = 0; e < 3; ++e) cur[e] = ps[(k * 3 + q) * 3 + e];
      cur[ax] = 2 * cur[ax] - 1;
    }
  }
}

// cell index j[e] = start[e] + local, wrapped on a periodic direction; false when off a bounded direction
__device__ __forceinline__ bool region_cell(const int* start, const int* l, const int* n, const int* per, int* j) {
  for (int e = 0; e < 3; ++e) {
    int v = start[e] + l[e];
    if (per[e]) {
      v %= n[e];
      if (v < 0) v += n[e];
    } else if (v < 0 || v >= n[e]) {
      return false;
    }
    j[e] = v;
  }
  return true;
}

// gal_pass over the region w0 x w1 x w2 of its output starting at start[0..2] (device memory)
__global__ void __launch_bounds__(256) gal_pass_r(const Pass P, const F3 w, const double* __restrict__ in,
                                                  double* __restrict__ out, const int* __restrict__ start, int w0, int w1,
                                                  int w2, int p0, int p1, int p2) {
  const int64_t reg = static_cast<int64_t>(w0) * w1 * w2;
  const int64_t total = static_cast<int64_t>(P.no[0]) * P.no[1] * P.no[2] * reg;
  const int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (e >= total) return;
  int64_t cell = e % reg;
  int off = static_cast<int>(e / reg);
  int l[3], j[3], o[3];
  l[2] = static_cast<int>(cell % w2);
  cell /= w2;
  l[1] = static_cast<int>(cell % w1);
  l[0] = static_cast<int>(cell / w1);
  const int st[3] = {__ldg(start), __ldg(start + 1), __ldg(start + 2)};
  const int per[3] = {p0, p1, p2};
  if (!region_cell(st, l, P.go, per, j)) return;
  o[2] = off % P.no[2];
  off /= P.no[2];
  o[1] = off % P.no[1];
  o[0] = off / P.no[1];
  const int64_t gout = static_cast<int64_t>(P.go[0]) * P.go[1] * P.go[2];
  const int64_t c = (static_cast<int64_t>(j[0]) * P.go[1] + j[1]) * P.go[2] + j[2];
  const int64_t oo = (static_cast<int64_t>(o[0]) * P.no[1] + o[1]) * P.no[2] + o[2];
  out[oo * gout + c] = gal_value(P, w, in, j, o);
}

// The level's 125 coefficients from the last pass's array (offsets nl per axis, 3 or 5; a radius-1 axis padded).
__device__ __forceinline__ double pad_value(int64_t cells, int nl0, int nl1, int nl2, const double* __restrict__ in,
                                            int o, int64_t c) {
  const int o0 = o / 25, o1 = (o / 5) % 5, o2 = o % 5;
  const int nl[3] = {nl0, nl1, nl2};
  int oo[3] = {o0, o1, o2};
  for (int d = 0; d < 3; ++d) {
    if (nl[d] == 3) {
      if (oo[d] == 0 || oo[d] == 4) return 0.0;
      oo[d] -= 1;
    }
  }
  return in[((static_cast<int64_t>(oo[0]) * nl1 + oo[1]) * nl2 + oo[2]) * cells + c];
}

__global__ void __launch_bounds__(256) pad(int64_t cells, int nl0, int nl1, int nl2, const double* __restrict__ in,
                                           double* __restrict__ out) {
  const int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (e >= cells * kSt) return;
  const int o = static_cast<int>(e / cells);
  const int64_t c = e % cells;
  out[e] = pad_value(cells, nl0, nl1, nl2, in, o, c);
}

// pad over the level region w0 x w1 x w2 starting at start[0..2] (M2b)
__global__ void __launch_bounds__(256) pad_r(int64_t cells, int n0, int n1, int n2, int nl0, int nl1, int nl2,
                                             const double* __restrict__ in, double* __restrict__ out,
                                             const int* __restrict__ start, int w0, int w1, int w2, int p0, int p1,
                                             int p2) {
  const int64_t reg = static_cast<int64_t>(w0) * w1 * w2;
  const int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (e >= reg * kSt) return;
  const int o = static_cast<int>(e / reg);
  int64_t cell = e % reg;
  int l[3], j[3];
  l[2] = static_cast<int>(cell % w2);
  cell /= w2;
  l[1] = static_cast<int>(cell % w1);
  l[0] = static_cast<int>(cell / w1);
  const int st[3] = {__ldg(start), __ldg(start + 1), __ldg(start + 2)};
  const int n[3] = {n0, n1, n2}, per[3] = {p0, p1, p2};
  if (!region_cell(st, l, n, per, j)) return;
  const int64_t c = (static_cast<int64_t>(j[0]) * n1 + j[1]) * n2 + j[2];
  out[o * cells + c] = pad_value(cells, nl0, nl1, nl2, in, o, c);
}

// ---------------------------------------------------------------- coarse levels by blocks (poisson-perf M2a)
//
// Used only when the solver's Config::ctiled stores the level:
// after a level is rebuilt whole in float64 (gal_pass, pad), the level is stored in poisson3d's block layout instead of
// whole. A block is 2 x 4 x 8 cells (cuda/poisson3d/src/coarse.cuh, locate); a block whose 64 cells all have, in the
// cycle precision T and bit for bit, the 125 coefficients of the level's uniform stencil `uni` (the solver's
// "uni<k>") and are live is not stored: the solver reads `uni` there, the same numbers that level_finish would
// have written. Every other block gets the next slot in block order. The arithmetic per cell is level_finish's.

template <typename T>
__device__ __forceinline__ bool same_bits(T a, T b) {
  if constexpr (sizeof(T) == 8) return __double_as_longlong(a) == __double_as_longlong(b);
  else return __float_as_uint(a) == __float_as_uint(b);
}

// cell of thread t (0..63) of block b of a level n0 x n1 x n2 (blocks row-major; cells of a block row-major)
__device__ __forceinline__ int64_t blk_cell(int64_t b, int t, int n1, int n2) {
  const int nb1 = n1 >> 2, nb2 = n2 >> 3;
  const int b2 = static_cast<int>(b % nb2);
  const int64_t q = b / nb2;
  const int b1 = static_cast<int>(q % nb1);
  const int64_t b0 = q / nb1;
  const int a = t >> 5, bb = (t >> 3) & 3, cc = t & 7;
  return ((2 * b0 + a) * n1 + 4 * b1 + bb) * static_cast<int64_t>(n2) + 8 * b2 + cc;
}

// out[b][o] = coef[o][cell (1, 2, 4) of block b] (level_samples)
__global__ void blk_sample(int n1, int n2, int64_t cells, int64_t nblk, const double* __restrict__ coef,
                           double* __restrict__ out) {
  const int64_t b = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (b >= nblk) return;
  const int64_t c = blk_cell(b, (1 * 4 + 2) * 8 + 4, n1, n2);
  for (int o = 0; o < kSt; ++o) out[b * kSt + o] = coef[o * cells + c];
}

// flag[b] = 1 when block b differs from the uniform stencil (64 threads per block, one CUDA block per level block)
template <typename T>
__global__ void __launch_bounds__(64) blk_mark(int n1, int n2, int64_t cells, const double* __restrict__ coef,
                                               const T* __restrict__ uni, int* __restrict__ flag) {
  const int64_t b = blockIdx.x;
  const int64_t c = blk_cell(b, threadIdx.x, n1, n2);
  bool same = coef[kStCentre * cells + c] > 0.0;  // live (a dead cell stores diag 1, live 0: not the uniform cell)
  for (int o = 0; o < kSt; ++o) same = same && same_bits(static_cast<T>(coef[o * cells + c]), __ldg(uni + o));
  const int all = __syncthreads_and(same ? 1 : 0);
  if (threadIdx.x == 0) flag[b] = all ? 0 : 1;
}

// Slots in block order (an exclusive scan of flag in fixed order; one CUDA block of 1024 threads). tslot[b] = slot,
// or -1 for a uniform block; count = blocks to store; over = 1 when count exceeds the capacity cap (the blocks past
// the capacity are then not stored and the step is invalid: the host checks `over` after every advance).
__global__ void __launch_bounds__(1024) blk_scan(int64_t nblk, const int* __restrict__ flag, int* __restrict__ tslot,
                                                 int cap, int* __restrict__ count, int* __restrict__ over) {
  __shared__ int warp_sums[32];
  __shared__ int base_sh;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  if (tid == 0) base_sh = 0;
  __syncthreads();
  for (int64_t start = 0; start < nblk; start += 1024) {
    const int64_t b = start + tid;
    const int f = b < nblk ? flag[b] : 0;
    int v = f;  // inclusive scan in the warp
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, v, o);
      if (lane >= o) v += u;
    }
    if (lane == 31) warp_sums[wid] = v;
    __syncthreads();
    if (wid == 0) {
      int w = warp_sums[lane];
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, w, o);
        if (lane >= o) w += u;
      }
      warp_sums[lane] = w;  // inclusive sums of the warps
    }
    __syncthreads();
    const int base = base_sh;
    const int excl = base + (wid ? warp_sums[wid - 1] : 0) + v - f;
    if (b < nblk) {
      if (!f) {
        tslot[b] = -1;
      } else if (excl < cap) {
        tslot[b] = excl;
      } else {
        tslot[b] = -1;
        *over = 1;
      }
    }
    __syncthreads();
    if (tid == 0) base_sh = base + warp_sums[31];
    __syncthreads();
  }
  if (tid == 0) *count = base_sh;
}

// The stored blocks in the solver's layout: coefficients [125][wc], diagonal and live [wc], wc = capacity * 64;
// the expressions of level_finish.
template <typename T>
__global__ void __launch_bounds__(64) blk_gather(int n1, int n2, int64_t cells, const double* __restrict__ coef,
                                                 const int* __restrict__ tslot, int64_t wc, T* __restrict__ out,
                                                 T* __restrict__ diag, T* __restrict__ live) {
  const int64_t b = blockIdx.x;
  const int s = tslot[b];
  if (s < 0) return;
  const int64_t c = blk_cell(b, threadIdx.x, n1, n2);
  const int64_t d = static_cast<int64_t>(s) * 64 + threadIdx.x;
  for (int o = 0; o < kSt; ++o) out[o * wc + d] = static_cast<T>(coef[o * cells + c]);
  const double ce = coef[kStCentre * cells + c];
  const bool lv = ce > 0.0;
  diag[d] = static_cast<T>(lv ? ce : 1.0);
  live[d] = lv ? T(1) : T(0);
}

// M-CL (fluidcraft.ref.multigrid.coarse_live, drop_cells): a coarse cell is
// live when its Galerkin centre exceeds kCoarseLiveTau times the level's largest centre; the cells with a positive
// centre not above that are dropped, their rows and every coefficient that couples to them set to zero in the
// float64 level (which the next level's Galerkin and level_finish read). With nothing dropped no entry changes.
constexpr double kCoarseLiveTau = 1e-10;

// The level's largest centre, max(0, centres), as the bits of a non-negative double (their order is the order of the
// values): cl_max0 clears it, cl_max takes block maxima and an atomicMax. A maximum, so the result does not depend on
// the order (an earlier single-block version read the whole level in one block).
__global__ void cl_max0(unsigned long long* mx) { *mx = 0ull; }

__global__ void __launch_bounds__(256) cl_max(int64_t cells, const double* __restrict__ coef, unsigned long long* mx) {
  __shared__ double sh[256];
  double m = 0.0;
  for (int64_t c = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; c < cells;
       c += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const double v = coef[kStCentre * cells + c];
    if (v > m) m = v;  // never -0.0: m stays +0.0 unless a centre is larger
  }
  sh[threadIdx.x] = m;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s && sh[threadIdx.x + s] > sh[threadIdx.x]) sh[threadIdx.x] = sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicMax(mx, static_cast<unsigned long long>(__double_as_longlong(sh[0])));
}

// The dropped cells: 1 where 0 < centre <= tau * largest.
__global__ void __launch_bounds__(256) cl_flag(int64_t cells, const double* __restrict__ coef,
                                               const unsigned long long* __restrict__ mx, unsigned char* __restrict__ fl) {
  const int64_t c = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (c >= cells) return;
  const double ce = coef[kStCentre * cells + c];
  const double top = __longlong_as_double(static_cast<long long>(*mx));
  fl[c] = (ce > 0.0 && ce <= kCoarseLiveTau * top) ? 1 : 0;
}

// Their rows and columns removed: entry o of cell j (it multiplies x[j + o], periodic indices as apply_stencil) is
// zero when j or j + o is dropped. One thread per cell; a dropped cell c zeroes its own row and entry o of cell
// c - o for every o (the same entries as the earlier per-entry version; several threads may write the same zero).
__global__ void __launch_bounds__(256) cl_mask(int64_t cells, int n0, int n1, int n2,
                                               const unsigned char* __restrict__ fl, double* __restrict__ coef) {
  const int64_t c = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (c >= cells || !fl[c]) return;
  const int i0 = static_cast<int>(c / (static_cast<int64_t>(n1) * n2)), i1 = static_cast<int>((c / n2) % n1),
            i2 = static_cast<int>(c % n2);
  for (int o = 0; o < kSt; ++o) {
    const int o0 = o / 25 - 2, o1 = (o / 5) % 5 - 2, o2 = o % 5 - 2;
    const int j0 = ((i0 - o0) % n0 + n0) % n0, j1 = ((i1 - o1) % n1 + n1) % n1, j2 = ((i2 - o2) % n2 + n2) % n2;
    const int64_t j = (static_cast<int64_t>(j0) * n1 + j1) * n2 + j2;
    coef[o * cells + c] = 0.0;
    coef[o * cells + j] = 0.0;
  }
}

// The level in the V-cycle's precision T: coefficients, diagonal (1 on dead cells), live mask (make_vcycle).
template <typename T>
__global__ void __launch_bounds__(256) level_finish(int64_t cells, const double* __restrict__ coef, T* __restrict__ out,
                                                    T* __restrict__ diag, T* __restrict__ live) {
  const int64_t c = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (c >= cells) return;
  for (int o = 0; o < kSt; ++o) out[o * cells + c] = static_cast<T>(coef[o * cells + c]);
  const double ce = coef[kStCentre * cells + c];
  const bool lv = ce > 0.0;
  diag[c] = static_cast<T>(lv ? ce : 1.0);
  live[c] = lv ? T(1) : T(0);
}

// The coarsest level's deflated generalized inverse (multigrid.dense_matrix, deflated_inverse,
// generalized_inverse), one block; the operations of the swimmers' coarsest_dense with the reference's cell
// order (which is the device's here). coef: [125][N] of the level n0 x n1 x n2; scratch a, g, mm (N x N each),
// nr, d0, l, mk (N each).
template <typename T>
__global__ void __launch_bounds__(1024) coarsest_dense(int n0, int n1, int n2, const double* __restrict__ coef,
                                                       double* a, double* g, double* mm, double* nr, double* d0,
                                                       double* l, double* mk, T* inv, T* nul) {
  __shared__ double sp[1];
  const int N = n0 * n1 * n2;
  const int64_t NN = static_cast<int64_t>(N) * N;
  const int tid = threadIdx.x, nt = blockDim.x;
  for (int64_t e = tid; e < NN; e += nt) g[e] = 0.0;  // g holds mt first
  __syncthreads();
  // mt[j][i] += coef[o][i] with j = i + o (wrapped), the offsets in itertools.product order per column
  for (int i = tid; i < N; i += nt) {
    const int i0 = i / (n1 * n2), i1 = (i / n2) % n1, i2 = i % n2;
    for (int o0 = -2; o0 <= 2; ++o0)
      for (int o1 = -2; o1 <= 2; ++o1)
        for (int o2 = -2; o2 <= 2; ++o2) {
          const int o = ((o0 + 2) * 5 + (o1 + 2)) * 5 + (o2 + 2);
          const int j0 = ((i0 + o0) % n0 + n0) % n0, j1 = ((i1 + o1) % n1 + n1) % n1, j2 = ((i2 + o2) % n2 + n2) % n2;
          const int64_t rj = (static_cast<int64_t>(j0) * n1 + j1) * n2 + j2;
          g[rj * N + i] += coef[static_cast<int64_t>(o) * N + i];
        }
  }
  __syncthreads();
  for (int64_t e = tid; e < NN; e += nt) {
    const int64_t i = e / N, j = e % N;
    a[e] = 0.5 * (g[e] + g[j * N + i]);
  }
  __syncthreads();
  if (tid == 0) {
    double cnt = 0.0;
    for (int i = 0; i < N; ++i) {
      nr[i] = coef[static_cast<int64_t>(kStCentre) * N + i] > 0.0 ? 1.0 : 0.0;
      cnt += nr[i];
    }
    const double norm = sqrt(cnt);
    for (int i = 0; i < N; ++i) nr[i] = nr[i] / (norm > 0.0 ? norm : 1.0);
    double shift = a[0];
    for (int i = 1; i < N; ++i) shift = a[static_cast<int64_t>(i) * N + i] > shift ? a[static_cast<int64_t>(i) * N + i] : shift;
    sp[0] = shift;
  }
  __syncthreads();
  const double shift = sp[0];
  for (int64_t e = tid; e < NN; e += nt) {
    const int64_t i = e / N, j = e % N;
    a[e] += shift * (nr[i] * nr[j]);
  }
  __syncthreads();
  for (int64_t e = tid; e < NN; e += nt) {
    const int64_t i = e / N, j = e % N;
    g[e] = 0.0;
    mm[e] = i == j ? 1.0 : 0.0;
  }
  for (int i = tid; i < N; i += nt) d0[i] = a[static_cast<int64_t>(i) * N + i];
  __syncthreads();
  for (int k = 0; k < N; ++k) {
    const double p = a[static_cast<int64_t>(k) * N + k];
    if (!(p > 1e-10 * d0[k])) continue;  // the same for every thread
    for (int i = k + 1 + tid; i < N; i += nt) l[i] = a[static_cast<int64_t>(i) * N + k] / p;
    for (int j = tid; j <= k; j += nt) mk[j] = mm[static_cast<int64_t>(k) * N + j];
    __syncthreads();
    const double ip = 1.0 / p;
    const int r = N - k - 1, s = k + 1;
    for (int64_t e = tid; e < static_cast<int64_t>(r) * r; e += nt) {
      const int i = k + 1 + static_cast<int>(e / r), j = k + 1 + static_cast<int>(e % r);
      double* aij = &a[static_cast<int64_t>(i) * N + j];
      *aij -= p * (l[i] * l[j]);
    }
    for (int64_t e = tid; e < static_cast<int64_t>(s) * s; e += nt) {
      const int i = static_cast<int>(e / s), j = static_cast<int>(e % s);
      double* gij = &g[static_cast<int64_t>(i) * N + j];
      *gij += ip * (mk[i] * mk[j]);
    }
    for (int64_t e = tid; e < static_cast<int64_t>(r) * s; e += nt) {
      const int i = k + 1 + static_cast<int>(e / s), j = static_cast<int>(e % s);
      double* mij = &mm[static_cast<int64_t>(i) * N + j];
      *mij -= l[i] * mk[j];
    }
    __syncthreads();
  }
  for (int64_t e = tid; e < NN; e += nt) inv[e] = static_cast<T>(g[e]);
  for (int i = tid; i < N; i += nt) nul[i] = static_cast<T>(nr[i]);
}

}  // namespace fluidcraft::step3d::rb
