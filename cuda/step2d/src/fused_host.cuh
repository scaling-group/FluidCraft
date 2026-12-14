// Optimized kernels of the 2D step: host orchestration that reads the step's state.
// Included by step.cu after Flow::Impl is complete.

#pragma once

#include <cstring>
#include <stdexcept>
#include <string>

#include "cluster.cuh"
#include "fused.cuh"
#include "tile.cuh"

namespace fluidcraft::step2d::fused {

#define LAUNCHIM(kernel, grid, block, smem, stream, ...) \
  launch_kernel(#kernel, kernel, dim3(grid), dim3(block), static_cast<size_t>(smem), stream, ##__VA_ARGS__)

namespace {

// One direction of a level's tiles: the whole extent when it is small, else tiles of 32
// (16, 8) cells with a halo.
inline Axis plan_axis(int n, int halo) {
  Axis x{};
  x.n = n;
  if (n <= 64) {
    x.full = 1; x.t = n; x.h = 0; x.r = n;
    return x;
  }
  const int t = n % 32 == 0 ? 32 : (n % 16 == 0 ? 16 : (n % 8 == 0 ? 8 : 0));
  if (!t) throw std::invalid_argument("level extent " + std::to_string(n) + " has no tile of 8, 16 or 32");
  if (t + 2 * halo >= n) {
    x.full = 1; x.t = n; x.h = 0; x.r = n;
    return x;
  }
  x.full = 0; x.t = t; x.h = halo; x.r = t + 2 * halo;
  return x;
}

}  // namespace

// The cluster kernel's layout: levels ck0 .. explicit_levels - 1 and the tail level, row slabs
// of C blocks; shared memory of the vectors first, the slot indices after them, the rest of
// the budget for coefficient slots (coarsest levels first).
template <class I>
void plan_cluster(I& im) {
  Plan& P = im.plan;
  P.csize = 0;
  const int k0 = im.c.opt.cluster;
  if (k0 <= 0) return;
  try {
    const int C = 16;
    const int t = P.explicit_levels;              // the tail level
    if (!(im.c.opt.tail && im.c.tail_level > 0)) throw std::invalid_argument("the cluster needs the tail");
    if (k0 >= t) throw std::invalid_argument("no Galerkin level between the cluster start and the tail");
    if (t - k0 > CL_MAX) throw std::invalid_argument("too many cluster levels");
    for (int k = k0; k <= t; ++k) {
      if (im.lv[k].n0 % C) throw std::invalid_argument("level extent not divisible by the cluster size");
      if (k < t && im.lv[k].n0 / C < CL_H) throw std::invalid_argument("cluster slab thinner than the halo");
    }
    const size_t tb = im.mgT;
    size_t tsz = 0;
    for (int k = k0; k < t; ++k) {
      const int rows = im.lv[k].n0 / C, n1 = im.lv[k].n1;
      const int crows = im.lv[k + 1].n0 / C, cn1 = im.lv[k + 1].n1;
      int* o = P.coff[k - k0];
      o[0] = static_cast<int>(tsz); tsz += static_cast<size_t>(rows + 2 * CL_H) * n1;   // xa
      o[1] = static_cast<int>(tsz); tsz += static_cast<size_t>(rows + 2 * CL_H) * n1;   // xb
      o[2] = static_cast<int>(tsz); tsz += static_cast<size_t>(rows) * n1;              // g
      o[3] = static_cast<int>(tsz); tsz += static_cast<size_t>(rows) * n1;              // id
      o[5] = static_cast<int>(tsz); tsz += 32;                                           // us
      // the residual (after the pre-smoothing) and the coarse window (before the post-smoothing)
      // live in xb, which neither phase uses
      if (static_cast<size_t>(crows + 2) * cn1 > static_cast<size_t>(rows + 2 * CL_H) * n1)
        throw std::invalid_argument("coarse window larger than a slab buffer");
      o[4] = o[1];
      o[7] = o[1];
    }
    P.ctg = static_cast<int>(tsz); tsz += static_cast<size_t>(cells_of(im.lv[t]));
    P.cty = static_cast<int>(tsz); tsz += static_cast<size_t>(im.lv[t].n0 / C) * im.lv[t].n1;
    tsz = (tsz + 3) & ~size_t(3);
    // coefficient slots: the rest of the budget, coarsest levels first. The budget is the
    // opt-in limit per block less the kernel's static shared memory (static plus dynamic
    // must not exceed the limit, or the launch fails with an invalid argument).
    int dev = 0, optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    const void* fn = tb == 4 ? reinterpret_cast<const void*>(mg_cluster<float>)
                             : reinterpret_cast<const void*>(mg_cluster<double>);
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, fn) != cudaSuccess) cudaGetLastError();
    // the kernel's body exists only in code compiled for sm_90 or newer (a build for sm_86 run on a newer GPU as
    // compute_86 PTX has none), whatever the device
    if (fa.ptxVersion < 90)
      throw std::invalid_argument("the cluster option needs code compiled for sm_90 or newer");
    if (optin <= 0 || fa.sharedSizeBytes >= static_cast<size_t>(optin))
      throw std::invalid_argument("no shared memory limit for the cluster kernel");
    const size_t budget = static_cast<size_t>(optin) - fa.sharedSizeBytes;
    size_t ints = 0;
    for (int k = k0; k < t; ++k) ints += static_cast<size_t>(im.lv[k].n0 / C) * im.lv[k].n1;
    const size_t fixed = tsz * tb + ints * sizeof(int);
    if (fixed > budget) throw std::invalid_argument("cluster vectors exceed shared memory");
    size_t left = (budget - fixed) / (25 * tb);
    for (int k = t - 1; k >= k0; --k) {
      const size_t own = static_cast<size_t>(im.lv[k].n0 / C) * im.lv[k].n1;
      const size_t ns = std::min(own, left);
      P.cslot[k - k0] = static_cast<int>(ns);
      left -= ns;
    }
    for (int k = k0; k < t; ++k) {
      P.coff[k - k0][6] = static_cast<int>(tsz);
      tsz += 25 * static_cast<size_t>(P.cslot[k - k0]);
    }
    size_t ioff = (tsz * tb + sizeof(int) - 1) / sizeof(int);
    for (int k = k0; k < t; ++k) {
      P.cslotoff[k - k0] = static_cast<int>(ioff);
      ioff += static_cast<size_t>(im.lv[k].n0 / C) * im.lv[k].n1;
    }
    P.csmem = ioff * sizeof(int);
    if (P.csmem > budget) throw std::invalid_argument("cluster layout exceeds shared memory");
    // The device must hold one cluster of this launch configuration (C blocks of NTK threads with this shared
    // memory): asked with the configuration itself, so that a GPU that has clusters but not of this size refuses
    // here instead of at the launch. Not a stream operation: safe while capturing.
    {
      cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(P.csmem));
      cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      cudaLaunchConfig_t q{};
      q.gridDim = dim3(C, 1, 1);
      q.blockDim = dim3(NTK, 1, 1);
      q.dynamicSmemBytes = P.csmem;
      cudaLaunchAttribute at[1];
      at[0].id = cudaLaunchAttributeClusterDimension;
      at[0].val.clusterDim.x = C;
      at[0].val.clusterDim.y = 1;
      at[0].val.clusterDim.z = 1;
      q.attrs = at;
      q.numAttrs = 1;
      int ncl = 0;
      if (cudaOccupancyMaxActiveClusters(&ncl, fn, &q) != cudaSuccess || ncl < 1) {
        cudaGetLastError();
        throw std::invalid_argument("this device holds no cluster of " + std::to_string(C) + " blocks of " +
                                    std::to_string(NTK) + " threads with this shared memory");
      }
    }
    P.ck0 = k0;
    P.cnlev = t - k0;
    P.csize = C;
  } catch (const std::exception& ex) {
    P.csize = 0;
    P.cerror = ex.what();
  }
}

// Shared memory one tile block may use: 200 KB, or what the current device allows (its opt-in limit less the tile
// kernels' static shared memory) where that is less, as on GPUs with 99 KB per block. Fewer coefficient slots of
// the coarse tiles then stay on chip; a finest tile that does not fit leaves the plan off (the plain V-cycle runs).
template <typename T>
size_t tile_budget() {
  size_t budget = 200 * 1024;
  int dev = 0, optin = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || optin <= 0)
    return budget;
  size_t stat = 0;
  cudaFuncAttributes fa{};
  for (const void* fn : {reinterpret_cast<const void*>(mg_fine<T, false>), reinterpret_cast<const void*>(mg_fine<T, true>),
                         reinterpret_cast<const void*>(mg_coarse<T, false>),
                         reinterpret_cast<const void*>(mg_coarse<T, true>)})
    if (cudaFuncGetAttributes(&fa, fn) == cudaSuccess) stat = std::max(stat, fa.sharedSizeBytes);
  const size_t limit = static_cast<size_t>(optin) > stat ? static_cast<size_t>(optin) - stat : 0;
  return std::min(budget, limit);
}

template <class I>
void allocate_plan(I& im) {
  Plan& P = im.plan;
  P.ok = 0;
  try {
    const int S = im.c.sweeps;
    const int tail = (im.c.opt.tail && im.c.tail_level > 0) ? im.c.tail_level : im.L - 1;
    P.explicit_levels = tail;
    const size_t tb = im.mgT;
    const size_t budget = tb == 4 ? tile_budget<float>() : tile_budget<double>();
    for (int k = 0; k < tail; ++k) {
      const bool fine = k == 0;
      const int rad = fine ? 1 : 2;
      LevelPlan& lp = P.lv[k];
      for (int phase = 0; phase < 2; ++phase) {
        Region& rg = phase == 0 ? lp.pre : lp.post;
        const int halo = phase == 0 ? 2 * rad * S + 1 : 2 * rad * S;
        rg.fine = im.lv[k];
        rg.coarse = im.lv[k + 1];
        for (int d = 0; d < 2; ++d) {
          rg.ax[d] = plan_axis(d == 0 ? im.lv[k].n0 : im.lv[k].n1, halo);
          rg.coarsen[d] = im.c.coarsen[k][d];
          rg.periodic[d] = im.c.periodic[d];
        }
        // the two phases must share the tiles
        const Region& a = lp.pre;
        if (phase == 1 && (a.ax[0].t != rg.ax[0].t || a.ax[1].t != rg.ax[1].t))
          throw std::invalid_argument("pre and post tiles differ on level " + std::to_string(k));
        const int rc = rg.ax[0].r * rg.ax[1].r;
        // the staged coarse window of the post kernel
        int cw[2] = {0, 0};
        for (int d = 0; d < 2; ++d) {
          const Axis& x = rg.ax[d];
          const int nc = d == 0 ? im.lv[k + 1].n0 : im.lv[k + 1].n1;
          cw[d] = !rg.coarsen[d] ? x.r : (x.full ? nc : (x.r + 1) / 2 + 3);
        }
        if (phase == 1) { lp.cwin[0] = cw[0]; lp.cwin[1] = cw[1]; }
        const int cwn = phase == 1 ? cw[0] * cw[1] : 0;
        size_t smem;
        if (fine) {
          smem = (3 * static_cast<size_t>(rc) + 2 * static_cast<size_t>(rg.ax[0].r + 1) * (rg.ax[1].r + 1) + cwn) * tb;
          if (smem > budget) throw std::invalid_argument("finest tile needs too much shared memory");
        } else {
          const size_t base = (tb == 4 ? coarse_smem<float>(rc, 0, cwn) : coarse_smem<double>(rc, 0, cwn));
          if (base > budget) throw std::invalid_argument("tile of level " + std::to_string(k) + " needs too much shared memory");
          int ns = static_cast<int>((budget - base) / (25 * tb + sizeof(int)));
          ns = std::min(ns, rc);
          (phase == 0 ? lp.nslot_pre : lp.nslot_post) = ns;
          smem = tb == 4 ? coarse_smem<float>(rc, ns, cwn) : coarse_smem<double>(rc, ns, cwn);
        }
        (phase == 0 ? lp.smem_pre : lp.smem_post) = smem;
        for (int d = 0; d < 2; ++d)
          if (rg.coarsen[d] && (rg.ax[d].t % 2)) throw std::invalid_argument("odd tile on a coarsened direction");
      }
      lp.grid = dim3(im.lv[k].n0 / lp.pre.ax[0].t, im.lv[k].n1 / lp.pre.ax[1].t, im.E);
      if (k + 1 < im.L) {
        const std::string kk = std::to_string(k + 1);
        if (!im.bufs.count("mg_idiag" + kk)) im.alloc("mg_idiag" + kk, cells_of(im.lv[k + 1]) * tb, static_cast<int>(tb));
        // uniform-stencil flags (all zero: every cell reads its coefficients) and the stencil
        if (!im.bufs.count("mg_uni" + kk)) im.alloc("mg_uni" + kk, cells_of(im.lv[k + 1]), 1);
        if (!im.bufs.count("mg_ust" + kk)) im.alloc("mg_ust" + kk, 25 * tb, static_cast<int>(tb));
      }
    }
    if (tail >= 1) {
      const size_t nt = static_cast<size_t>(P.lv[0].grid.x) * P.lv[0].grid.y;
      if (!im.bufs.count("_tile_uni_pre")) im.alloc("_tile_uni_pre", nt, 1);
      if (!im.bufs.count("_tile_uni_post")) im.alloc("_tile_uni_post", nt, 1);
    }
    // the CG operator kernel: 32 x (8 RK) cells per block
    P.grid_kz = dim3((im.lv[0].n1 + 31) / 32, (im.lv[0].n0 + 8 * RK - 1) / (8 * RK), im.E);
    P.n_pap = P.grid_kz.x * P.grid_kz.y;
    P.n_post = P.lv[0].grid.x * P.lv[0].grid.y;
    P.part_pap = static_cast<double*>(im.alloc("_part_pap", static_cast<size_t>(im.E) * P.n_pap * 8, 8));
    P.part_post = static_cast<double*>(im.alloc("_part_post", static_cast<size_t>(im.E) * NPART * P.n_post * 8, 8));
    P.ok = tail >= 1;
    if (!P.ok) P.error = "no explicit multigrid level";
    plan_cluster(im);
  } catch (const std::exception& ex) {
    P.ok = 0;
    P.error = ex.what();
  }
}

template <typename T>
void set_smem_limits(size_t pre_fine, size_t post_fine, size_t pre_coarse, size_t post_coarse) {
  auto set = [](const void* fn, size_t bytes) {
    if (bytes > 48 * 1024)
      cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
  };
  set(reinterpret_cast<const void*>(mg_fine<T, false>), pre_fine);
  set(reinterpret_cast<const void*>(mg_fine<T, true>), post_fine);
  set(reinterpret_cast<const void*>(mg_coarse<T, false>), pre_coarse);
  set(reinterpret_cast<const void*>(mg_coarse<T, true>), post_coarse);
}

// Work that needs the uploaded hierarchy: 1 / diag of the Galerkin levels. Not captured.
template <class I>
void prepare(I& im) {
  Plan& P = im.plan;
  if (!P.ok || P.prepared) return;
  size_t m[4] = {0, 0, 0, 0};
  for (int k = 0; k < P.explicit_levels; ++k) {
    const LevelPlan& lp = P.lv[k];
    m[k == 0 ? 0 : 2] = std::max(m[k == 0 ? 0 : 2], lp.smem_pre);
    m[k == 0 ? 1 : 3] = std::max(m[k == 0 ? 1 : 3], lp.smem_post);
  }
  if (im.mgT == 4) set_smem_limits<float>(m[0], m[1], m[2], m[3]);
  else set_smem_limits<double>(m[0], m[1], m[2], m[3]);
  if (P.csize) {
    const void* fn = im.mgT == 4 ? reinterpret_cast<const void*>(mg_cluster<float>)
                                 : reinterpret_cast<const void*>(mg_cluster<double>);
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(P.csmem));
    cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  for (int k = 1; k < P.explicit_levels + 1 && k < im.L; ++k) {
    const std::string s = std::to_string(k);
    const int64_t n = cells_of(im.lv[k]);
    if (im.mgT == 4)
      inverse_diagonal<float><<<256, 256, 0, im.s>>>(n, im.template ptr<float>("mg_diag" + s),
                                                     im.template ptr<float>("mg_live" + s),
                                                     im.template ptr<float>("mg_idiag" + s));
    else
      inverse_diagonal<double><<<256, 256, 0, im.s>>>(n, im.template ptr<double>("mg_diag" + s),
                                                      im.template ptr<double>("mg_live" + s),
                                                      im.template ptr<double>("mg_idiag" + s));
  }
  if (P.explicit_levels >= 1) {
    const LevelPlan& lp = P.lv[0];
    const dim3 g2(lp.grid.x, lp.grid.y, 1);
    tile_uniform<<<g2, 256, 0, im.s>>>(lp.pre, im.template ptr<unsigned char>("cls"),
                                        im.template ptr<unsigned char>("_tile_uni_pre"));
    tile_uniform<<<g2, 256, 0, im.s>>>(lp.post, im.template ptr<unsigned char>("cls"),
                                        im.template ptr<unsigned char>("_tile_uni_post"));
  }
  if (cudaStreamSynchronize(im.s) != cudaSuccess) throw std::runtime_error("prepare failed");
  P.prepared = 1;
}

// The uniform stencil of Galerkin level k (copied to the host once per graph capture) and its flags.
template <typename T, class I>
void set_uniform(I& im, TileArgs2<T>& A, int k) {
  A.uni = nullptr;
  A.ust = nullptr;
  if (k == 0) return;
  const std::string kk = std::to_string(k);
  A.uni = im.template ptr<unsigned char>("mg_uni" + kk);
  A.ust = im.template ptr<T>("mg_ust" + kk);
}

template <typename T, class I>
void launch_cluster(I& im, cudaStream_t st) {
  Plan& P = im.plan;
  ClusterArgs<T> A{};
  const int k0 = P.ck0, t = P.explicit_levels, C = P.csize;
  A.nlev = P.cnlev;
  A.periodic[0] = im.c.periodic[0];
  A.periodic[1] = im.c.periodic[1];
  A.sweeps = im.c.sweeps;
  A.csize = C;
  for (int k = k0; k < t; ++k) {
    ClusterLevel<T>& L = A.L[k - k0];
    const std::string s = std::to_string(k);
    L.n0 = im.lv[k].n0;
    L.n1 = im.lv[k].n1;
    L.rows = L.n0 / C;
    L.coarsen[0] = im.c.coarsen[k][0];
    L.coarsen[1] = im.c.coarsen[k][1];
    L.coef = im.template ptr<T>("mg_coef" + s);
    L.idiag = im.template ptr<T>("mg_idiag" + s);
    L.uni = im.template ptr<unsigned char>("mg_uni" + s);
    L.ust = im.template ptr<T>("mg_ust" + s);
    L.nslot = P.cslot[k - k0];
    const int* o = P.coff[k - k0];
    L.xa = o[0]; L.xb = o[1]; L.g = o[2]; L.id = o[3]; L.res = o[4]; L.us = o[5]; L.cf = o[6]; L.e = o[7];
    L.slot = P.cslotoff[k - k0];
  }
  A.g_in = im.template ptr<T>("mg_g" + std::to_string(k0));
  A.y_out = im.template ptr<T>("mg_y" + std::to_string(k0));
  A.tn0 = im.lv[t].n0;
  A.tn1 = im.lv[t].n1;
  A.trows = A.tn0 / C;
  A.tail = im.template ptr<T>("mg_tail");
  A.tg = P.ctg;
  A.ty = P.cty;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(C, 1, im.E);
  cfg.blockDim = dim3(NTK, 1, 1);
  cfg.dynamicSmemBytes = P.csmem;
  cfg.stream = st;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = C;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  int na = 1;
  if (im.c.opt.pdl && ::fluidcraft::body2d::pdl_compiled(reinterpret_cast<const void*>(mg_cluster<T>))) {
    attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[1].val.programmaticStreamSerializationAllowed = 1;
    na = 2;
  }
  cfg.attrs = attr;
  cfg.numAttrs = na;
  if (im.recording_) {
    im.rec_.push_back({"mg_cluster", [=](cudaStream_t s_) {
                         cudaLaunchConfig_t c_ = cfg;
                         cudaLaunchAttribute a_[1] = {attr[0]};
                         c_.stream = s_;
                         c_.attrs = a_;
                         c_.numAttrs = 1;
                         cudaLaunchKernelEx(&c_, mg_cluster<T>, A);
                       }});
    return;
  }
  const cudaError_t e = cudaLaunchKernelEx(&cfg, mg_cluster<T>, A);
  if (e != cudaSuccess) {
    cudaGetLastError();   // a failed launch must not leave its error to the next solver
    throw std::runtime_error(std::string("cluster launch: ") + cudaGetErrorString(e));
  }
}

// One V-cycle with the CG updates of the finest level folded in (see fused.cuh).
template <typename T, class I>
void vcycle_cg(I& im, cudaStream_t st, double* x, int cg_update, const double* x_in,
               double* x_warm) {
  Plan& P = im.plan;
  const auto& c = im.c;
  const int ne = P.explicit_levels;
  TileArgs2<T> A{};
  A.sweeps = c.sweeps;
  A.inv_hh = static_cast<T>(1.0 / (c.h * c.h));
  A.c = static_cast<T>(4.0 / (c.h * c.h));
  A.w0 = im.template ptr<T>("mg_w0");
  A.w1 = im.template ptr<T>("mg_w1");
  A.rr = im.ptr("r");
  A.ap = im.ptr("ap");
  A.p = cg_update < 0 ? x_in : im.ptr("p");
  A.r_out = im.ptr("r");
  A.xcg = x;
  A.z = cg_update < 0 ? x_warm : im.ptr("z");
  A.part = P.part_post;
  A.part_pap = P.part_pap;
  A.n_pap = P.n_pap;
  A.st = im.cg_active;
  A.cg_update = cg_update;
  A.flexible = c.mg_f32;
  auto G = [&](int k) { return im.template ptr<T>("mg_g" + std::to_string(k)); };
  auto Xb = [&](int k) { return im.template ptr<T>("mg_x" + std::to_string(k)); };
  auto Yb = [&](int k) { return im.template ptr<T>("mg_y" + std::to_string(k)); };
  // levels below ktile run in the cluster kernel, or (option tiles) as baseline kernels
  const bool hybrid = !P.csize && c.opt.tiles > 0 && c.opt.tiles < ne;
  const int ktile = P.csize ? P.ck0 : (hybrid ? c.opt.tiles : ne);
  for (int k = 0; k < ktile; ++k) {
    const LevelPlan& lp = P.lv[k];
    A.rg = lp.pre;
    A.coef = k ? im.template ptr<T>("mg_coef" + std::to_string(k)) : nullptr;
    A.idiag = k ? im.template ptr<T>("mg_idiag" + std::to_string(k)) : nullptr;
    set_uniform(im, A, k);
    A.g = k ? G(k) : nullptr;
    A.xout = Xb(k);
    A.gout = G(k + 1);
    A.gtop = G(0);
    const std::string pre_name = "mg_pre_L" + std::to_string(k);
    A.nslot = lp.nslot_pre;
    A.tile_uni = k == 0 ? im.template ptr<unsigned char>("_tile_uni_pre") : nullptr;
    if (k == 0 && hybrid && ktile == 1) {
      A.q1 = im.template coarse<T>(1);
      A.y1 = Yb(1);
    } else {
      A.q1 = {};
      A.y1 = nullptr;
    }
    if (k == 0) im.launch_kernel(pre_name.c_str(), mg_fine<T, false>, lp.grid, dim3(NTF), lp.smem_pre, st, A);
    else im.launch_kernel(pre_name.c_str(), mg_coarse<T, false>, lp.grid, dim3(NTC), lp.smem_pre, st, A);
  }
  A.q1 = {};
  A.y1 = nullptr;
  // the levels below: the cluster kernel, baseline kernels, the precomputed tail or the dense
  // coarsest solve
  if (P.csize) {
    launch_cluster<T>(im, st);
  } else if (hybrid) {
    im.template subcycle<T>(st, ktile);
  } else if (ne < im.L - 1) {
    const int S = static_cast<int>(cells_of(im.lv[ne]));
    im.LAUNCHIM((baseline::gemv<T>), dim3((S + 7) / 8, im.E), 256, 0, st, S, im.template ptr<T>("mg_tail"), G(ne), Yb(ne));
  } else {
    const int S = static_cast<int>(cells_of(im.lv[im.L - 1]));
    int pad = 32;
    while (pad < S) pad <<= 1;
    im.LAUNCHIM((baseline::dense_solve<T>), im.E, dim3(32, 8), (pad + S) * sizeof(T), st, 
        S, pad, im.template ptr<T>("mg_inv"), im.template ptr<T>("mg_null"), G(im.L - 1), Yb(im.L - 1));
  }
  for (int k = ktile - 1; k >= 0; --k) {
    const LevelPlan& lp = P.lv[k];
    A.rg = lp.post;
    A.coef = k ? im.template ptr<T>("mg_coef" + std::to_string(k)) : nullptr;
    A.idiag = k ? im.template ptr<T>("mg_idiag" + std::to_string(k)) : nullptr;
    set_uniform(im, A, k);
    A.g = G(k);
    A.xin = Xb(k);
    A.e = (hybrid && k + 1 == ktile) ? Xb(k + 1) : Yb(k + 1);   // the baseline subcycle ends in x
    A.xout = Yb(k);
    const std::string post_name = "mg_post_L" + std::to_string(k);
    A.nslot = lp.nslot_post;
    A.cwin[0] = lp.cwin[0];
    A.cwin[1] = lp.cwin[1];
    A.tile_uni = k == 0 ? im.template ptr<unsigned char>("_tile_uni_post") : nullptr;
    if (k == 0) im.launch_kernel(post_name.c_str(), mg_fine<T, true>, lp.grid, dim3(NTF), lp.smem_post, st, A);
    else im.launch_kernel(post_name.c_str(), mg_coarse<T, true>, lp.grid, dim3(NTC), lp.smem_post, st, A);
  }
}

// One CG iteration of the fused path: direction and operator, preconditioner with the
// x and r updates, scalars and loop condition.
template <class I>
void cg_iteration(I& im, cudaStream_t st, int which, double* x, unsigned long long handle) {
  Plan& P = im.plan;
  const auto& c = im.c;
  CgState* cs = im.cg[which];
  im.cg_active = cs;
  im.LAUNCHIM((cg_kz), P.grid_kz, dim3(32, 8), 0, st, im.lv[0], im.geom, 1.0 / (c.h * c.h), 4.0 / (c.h * c.h), cs,
                                            im.ptr("z"), im.ptr("p"), im.ptr("ap"), P.part_pap);
  if (c.mg_f32) vcycle_cg<float>(im, st, x, 1);
  else vcycle_cg<double>(im, st, x, 1);
  im.LAUNCHIM((cg_cond), im.E, 256, 0, st, im.E, P.n_post, c.mg_f32, c.maxiter, 0, P.part_post, cs, handle,
                             handle ? nullptr : im.any, 0ULL, im.any_acc);
}

}  // namespace fluidcraft::step2d::fused
