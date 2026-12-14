// Fixed-order sums with the tree of fluidcraft.ref.ops.fixed_sum.
//
// ops.fixed_sum pads the summed array to a power of two 2^L with zeros and
// folds it in halves: x[i] + x[i + 2^(L-1)], then again, L times. The subtrees
// of that tree are the residue classes modulo powers of two, so the sum splits
// exactly into
//
//   1. per thread p of P = 2^m threads: the fold over its J = 2^L / P elements
//      p, p + P, p + 2P, ... (fold_class below, J a compile-time power of two);
//   2. the fold over the P partial sums (fold_block below, in shared memory).
//
// Each partial sum is the same pair of the same operands as in ops.fixed_sum,
// so with the same terms the result has the same bits as the JAX reference,
// and it never depends on the launch shape, the device or the run.

#pragma once

#include <cstdint>

namespace fluidcraft {
namespace body2d {

// Smallest power of two >= n (n >= 1).
__host__ __device__ __forceinline__ int64_t pow2_ceil(int64_t n) {
  int64_t p = 1;
  while (p < n) p <<= 1;
  return p;
}

__host__ __device__ constexpr int log2_of(int n) { return n <= 1 ? 0 : 1 + log2_of(n / 2); }

// Fold of the J terms term(j, out) (K sums at once) of one residue class,
// j = 0 .. J-1 standing for the elements p + j P. term must write 0 for padded
// elements. The first fold level pairs j with j + J/2, as ops.fixed_sum does.
template <int J, int K, typename Term>
__device__ __forceinline__ void fold_class(Term&& term, double (&out)[K]) {
  static_assert(J >= 1 && (J & (J - 1)) == 0, "J must be a power of two");
  if constexpr (J == 1) {
    term(0, out);
  } else {
    double acc[J / 2][K];
#pragma unroll
    for (int j = 0; j < J / 2; ++j) term(j, acc[j]);
#pragma unroll
    for (int j = 0; j < J / 2; ++j) {
      double t[K];
      term(j + J / 2, t);
#pragma unroll
      for (int k = 0; k < K; ++k) acc[j][k] = acc[j][k] + t[k];
    }
    // the remaining levels, with a constant trip count so that every index is static
    constexpr int kLevels = log2_of(J) - 1;
#pragma unroll
    for (int l = 0; l < kLevels; ++l) {
      const int half = (J / 2) >> (l + 1);
#pragma unroll
      for (int j = 0; j < half; ++j)
#pragma unroll
        for (int k = 0; k < K; ++k) acc[j][k] = acc[j][k] + acc[j + half][k];
    }
#pragma unroll
    for (int k = 0; k < K; ++k) out[k] = acc[0][k];
  }
}

// Fold of n = 2^l values in shared memory s[k * stride + i] (k < K sums),
// i = 0 .. n-1, by the block's threads; the result is s[k * stride]. Ends
// with __syncthreads. n must be a power of two.
template <int K>
__device__ __forceinline__ void fold_block(double* s, int stride, int n) {
  for (int half = n >> 1; half >= 1; half >>= 1) {
    for (int i = threadIdx.x; i < half * K; i += blockDim.x) {
      const int k = i / half, j = i - k * half;
      s[k * stride + j] = s[k * stride + j] + s[k * stride + j + half];
    }
    __syncthreads();
  }
}

}  // namespace body2d
}  // namespace fluidcraft
