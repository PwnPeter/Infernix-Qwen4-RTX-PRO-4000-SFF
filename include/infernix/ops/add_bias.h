#pragma once

#include "core/tensor.h"
#include "infernix/ops/gelu.h"

#include <cuda_runtime.h>

namespace infernix::ops {

/**
 * Adds one bias value to every element whose fastest-dimension index is the same:
 *
 *   ideal[d,r] = x[d,r] + bias[d],  0 <= d < D.
 *
 * Here r flattens all dimensions above ne[0]. `bias` is contiguous BF16 [D] and `x` is a
 * contiguous BF16 tensor with ne[0]=D. The oracle evaluates `ideal` in FP64 from the represented
 * inputs. The updated BF16 x is promoted and compared directly with that result; output storage
 * rounding belongs to the Op's numerical criterion, not the oracle. Private kernel arithmetic is
 * implementation-defined. `bias` must not overlap `x`. There is no workspace or other state side
 * effect.
 */
void add_bias(const Tensor& bias, Tensor& x, cudaStream_t stream);

// Same bias contract. The read-only projection y and residual x are
// disjoint contiguous BF16 views with equal width and equal flattened row
// count. Higher dimensions may group rows differently. For each element,
// x <- BF16(x + BF16(y + bias)). Neither input y nor bias is overwritten.
void add_bias_residual_add(const Tensor& bias, const Tensor& y, Tensor& x, cudaStream_t stream);

// x <- BF16(GELU_mode(BF16(x + bias))). Preserve the rounding between Ops.
void add_bias_gelu(const Tensor& bias, Tensor& x, GeluMode mode, cudaStream_t stream);

// Packed Vision QKV. Add bias [3456] to each BF16 patch column,
// rounding to BF16, then apply axial RoPE (16 heads of D72, theta 10000)
// to Q and K. V keeps only its bias. Positions are I32 [patches, 2].
// All three tensors are contiguous and disjoint. Only qkv changes.
void add_bias_vision_rope(const Tensor& bias, const Tensor& positions, Tensor& qkv, cudaStream_t stream);

} // namespace infernix::ops
