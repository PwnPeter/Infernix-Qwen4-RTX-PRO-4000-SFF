#pragma once

#include "core/weight.h"
#include "infernix/ops/rope.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops {

/**
 * Gathers one embedding row per token:
 *
 *   ideal[d,t] = dequantize(table)[ids[t],d].
 *
 * `ids` is contiguous I32 [T], `out` is contiguous BF16 [D,T], and every id is in
 * [0,vocab). `table` has logical shape [vocab,D] and is contiguous BF16, Q6_G64_FP16
 * RowSplit, Q8_G32_FP16 RowSplit, or FP8_E4M3FN_ROW_BF16 RowScale. Dense BF16 values are copied
 * bit-exactly. For quantized tables, the oracle independently decodes each code and multiplies it
 * by the exact stored scale in FP64; the BF16 output is promoted and compared directly with that
 * ideal. Final output storage rounding belongs to the quantized embedding criterion, not the
 * oracle. The registered domains are Q6 `[248320,5120]`, Q8 `[248320,2048]` or
 * `[248320,5120]`, and FP8 `[248320,5120]`. Q6/Q8 scales are FP16; FP8 has one BF16 multiplier per
 * row and requires 4-byte-aligned output storage. Q6/Q8 planes and outputs need only their element
 * alignment. `out` must not overlap `ids` or any table plane.
 * There is no workspace or persistent state side effect.
 */
void embedding(const Tensor& ids, const Weight& table, Tensor& out, cudaStream_t stream);

// Exact dense gather and hyper-connection expansion. BF16 [vocab,2048] into
// four copies per token, out[stream*2048 + d,t]. Both bases are 16-byte aligned.
// The ids and non-overlap contracts of embedding apply.
void embedding_expand4(const Tensor& ids, const Weight& table, Tensor& out, cudaStream_t stream);

// Exact prepare_masked_block + dense embedding, without intermediate IDs.
// Inputs are contiguous I32 [B] with anchors and mask in [0,vocab), 1<=valid<=W.
// For j in [0,W), column b*W+j copies BF16 row (j ? mask : anchor[b]) and
// positions[j,b] = frontiers[b] + min(j,valid[b]-1). Positions are I32 [W,B],
// out is BF16 [2048,W*B]. W=2..16, B=1..8. Disjoint contiguous outputs,
// 16-byte aligned out and table. Frontiers plus offsets must fit I32.
// A single FP32 [64,2,W,B] table stores the R128 sines, then cosines,
// for the resulting positions, shared by every layer in this proposal.
void embedding_masked_block(const Tensor& anchors, const Tensor& frontiers, const Tensor& valid,
                            std::int32_t mask_id, const Weight& table, const PreparedRope& rope,
                            Tensor& positions, Tensor& rotations, Tensor& out, cudaStream_t stream);

} // namespace infernix::ops
