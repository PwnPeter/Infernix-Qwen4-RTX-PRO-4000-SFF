#pragma once

// infernix::ops::detail - private launch prototypes for embedding variants.

#include "core/weight.h"
#include "infernix/ops/rope.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

enum class Q8EmbedRoute {
    Auto,
    Grouped,
    Row,
};

void embed_gather_masked_launch(const Tensor& anchors, const Tensor& frontiers, const Tensor& valid,
                            std::int32_t mask_id, const Weight& table, const PreparedRope& rope,
                            Tensor& positions, Tensor& rotations, Tensor& out, cudaStream_t stream);

void embed_gather_expand4_launch(const Tensor& ids, const Weight& table, Tensor& out, cudaStream_t stream);
void embed_gather_dense_launch(const Tensor& ids, const Tensor& table, Tensor& out,
                               cudaStream_t stream);
void embed_gather_q6_launch(const Tensor& ids, const Weight& table, Tensor& out,
                            cudaStream_t stream);
void embed_gather_q8_launch(const Tensor& ids, const Weight& table, Tensor& out,
                            cudaStream_t stream);
void embed_gather_fp8_launch(const Tensor& ids, const Weight& table, Tensor& out,
                             cudaStream_t stream);
void embed_gather_q8_2048_launch(const Tensor& ids, const Weight& table, Tensor& out,
                                 Q8EmbedRoute route, cudaStream_t stream);
const char* q8_embed_route_name(Q8EmbedRoute route);

} // namespace infernix::ops::detail
