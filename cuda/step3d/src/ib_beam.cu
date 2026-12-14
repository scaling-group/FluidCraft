// The device beam (include/fluidcraft/step3d/ib_beam.h): the element internal force and tangent, assembled by
// one block of kThreads threads. Compiled with the core's flags (--fmad=false).

#include "fluidcraft/step3d/ib_beam.h"

#include <cmath>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

namespace fluidcraft::step3d {

namespace {

constexpr int kThreads = 256;

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("IbBeam: ") + what + ": " + cudaGetErrorString(e));
}

struct Par {
  int n, ne;
  double EA, GA, EI;
};

// Element internal force (6) and tangent (6 x 6) of fluidcraft.ref.structures.solid._beam_energy at qe = (x1, y1, t1, x2, y2, t2).
__device__ void beam_element(const Par& p, const double* qe, double L0, double k0, double* fe, double* Ke) {
  double dx = qe[3] - qe[0], dy = qe[4] - qe[1];
  double th = 0.5 * (qe[2] + qe[5]);
  double c = cos(th), s = sin(th);
  double g1 = (c * dx + s * dy) / L0 - 1.0;
  double g2 = (-s * dx + c * dy) / L0;
  double kap = (qe[5] - qe[2]) / L0 - k0;
  // gradients in (dx, dy, theta)
  double G1[3] = {c / L0, s / L0, g2};
  double G2[3] = {-s / L0, c / L0, -(g1 + 1.0)};
  // second derivatives in (dx, dy, theta)
  double H1[3][3] = {{0.0, 0.0, -s / L0}, {0.0, 0.0, c / L0}, {-s / L0, c / L0, -(g1 + 1.0)}};
  double H2[3][3] = {{0.0, 0.0, -c / L0}, {0.0, 0.0, -s / L0}, {-c / L0, -s / L0, -g2}};
  // (dx, dy, theta) = J qe
  const double J[3][6] = {{-1, 0, 0, 1, 0, 0}, {0, -1, 0, 0, 1, 0}, {0, 0, 0.5, 0, 0, 0.5}};
  double Gk[6] = {0, 0, -1.0 / L0, 0, 0, 1.0 / L0};
  double a[3], b[3];
  for (int i = 0; i < 3; ++i) {
    a[i] = p.EA * g1 * G1[i] + p.GA * g2 * G2[i];
  }
  for (int r = 0; r < 6; ++r) {
    double acc = 0.0;
    for (int i = 0; i < 3; ++i) acc += J[i][r] * a[i];
    fe[r] = L0 * (acc + p.EI * kap * Gk[r]);
  }
  double Hl[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      Hl[i][j] = p.EA * (G1[i] * G1[j] + g1 * H1[i][j]) + p.GA * (G2[i] * G2[j] + g2 * H2[i][j]);
  for (int r = 0; r < 6; ++r)
    for (int t = 0; t < 6; ++t) {
      double acc = 0.0;
      for (int i = 0; i < 3; ++i) {
        b[i] = 0.0;
        for (int j = 0; j < 3; ++j) b[i] += Hl[i][j] * J[j][t];
        acc += J[i][r] * b[i];
      }
      Ke[6 * r + t] = L0 * (acc + p.EI * Gk[r] * Gk[t]);
    }
}

// fint (n) and, if K != nullptr, the tangent (n x n) at x; elements in two passes (even, odd).
__device__ void assemble(const Par& p, const int* el, const double* L0, const double* k0, const double* x, double* fint,
                         double* K) {
  for (int i = threadIdx.x; i < p.n; i += kThreads) fint[i] = 0.0;
  if (K)
    for (int i = threadIdx.x; i < p.n * p.n; i += kThreads) K[i] = 0.0;
  __syncthreads();
  for (int parity = 0; parity < 2; ++parity) {
    for (int e = 2 * threadIdx.x + parity; e < p.ne; e += 2 * kThreads) {
      int dof[6];
      for (int k = 0; k < 3; ++k) {
        dof[k] = 3 * el[2 * e] + k;
        dof[3 + k] = 3 * el[2 * e + 1] + k;
      }
      double qe[6], fe[6], Ke[36];
      for (int k = 0; k < 6; ++k) qe[k] = x[dof[k]];
      beam_element(p, qe, L0[e], k0[e], fe, Ke);
      for (int r = 0; r < 6; ++r) {
        fint[dof[r]] += fe[r];
        if (K)
          for (int t = 0; t < 6; ++t) K[dof[r] * p.n + dof[t]] += Ke[6 * r + t];
      }
    }
    __syncthreads();
  }
}

__global__ void internal_kernel(Par p, const int* el, const double* L0, const double* k0, const double* x, double* fint,
                                double* K) {
  assemble(p, el, L0, k0, x, fint, K);
}

}  // namespace

struct IbBeam::Impl {
  Par p{};
  int* el = nullptr;
  double *L0 = nullptr, *k0 = nullptr, *qa = nullptr, *T = nullptr, *fint = nullptr;
};

IbBeam::IbBeam(const IbBeamConfig& c) : im(new Impl) {
  int N = static_cast<int>(c.node_theta.size());
  int E = static_cast<int>(c.elements.size() / 2);
  if (N < 2 || static_cast<int>(c.node_xy.size()) != 2 * N || static_cast<int>(c.fixed.size()) != 3 * N || E < 1)
    throw std::invalid_argument("IbBeam: inconsistent sizes");
  Par& p = im->p;
  p.n = 3 * N;
  p.ne = E;
  p.EA = c.EA;
  p.GA = c.GA;
  p.EI = c.EI;
  std::vector<double> L0(E), k0(E);
  for (int e = 0; e < E; ++e) {
    int i = c.elements[2 * e], j = c.elements[2 * e + 1];
    double dx = c.node_xy[2 * j] - c.node_xy[2 * i], dy = c.node_xy[2 * j + 1] - c.node_xy[2 * i + 1];
    L0[e] = std::sqrt(dx * dx + dy * dy);
    k0[e] = (c.node_theta[j] - c.node_theta[i]) / L0[e];
  }
  size_t nn = static_cast<size_t>(p.n) * p.n;
  check(cudaMalloc(&im->el, sizeof(int) * 2 * E), "malloc");
  check(cudaMalloc(&im->L0, sizeof(double) * E), "malloc");
  check(cudaMalloc(&im->k0, sizeof(double) * E), "malloc");
  check(cudaMalloc(&im->T, sizeof(double) * nn), "malloc");
  for (double** b : {&im->qa, &im->fint}) check(cudaMalloc(b, sizeof(double) * p.n), "malloc");
  check(cudaMemcpy(im->el, c.elements.data(), sizeof(int) * 2 * E, cudaMemcpyHostToDevice), "up");
  check(cudaMemcpy(im->L0, L0.data(), sizeof(double) * E, cudaMemcpyHostToDevice), "up");
  check(cudaMemcpy(im->k0, k0.data(), sizeof(double) * E, cudaMemcpyHostToDevice), "up");
}

IbBeam::~IbBeam() {
  for (void* b : {static_cast<void*>(im->el), static_cast<void*>(im->L0), static_cast<void*>(im->k0),
                  static_cast<void*>(im->T), static_cast<void*>(im->qa), static_cast<void*>(im->fint)})
    cudaFree(b);
}

int IbBeam::unknowns() const { return im->p.n; }

void IbBeam::internal(const std::vector<double>& x, std::vector<double>& fint, std::vector<double>& K) {
  int n = im->p.n;
  if (static_cast<int>(x.size()) != n) throw std::invalid_argument("IbBeam::internal: size");
  check(cudaMemcpy(im->qa, x.data(), sizeof(double) * n, cudaMemcpyHostToDevice), "up");
  internal_kernel<<<1, kThreads>>>(im->p, im->el, im->L0, im->k0, im->qa, im->fint, im->T);
  check(cudaGetLastError(), "launch");
  fint.resize(n);
  K.resize(static_cast<size_t>(n) * n);
  check(cudaMemcpy(fint.data(), im->fint, sizeof(double) * n, cudaMemcpyDeviceToHost), "down");
  check(cudaMemcpy(K.data(), im->T, sizeof(double) * K.size(), cudaMemcpyDeviceToHost), "down");
}

}  // namespace fluidcraft::step3d
