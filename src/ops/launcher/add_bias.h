#pragma once

#include "core/tensor.h"
#include "infernix/ops/gelu.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void add_bias_launch(const Tensor& bias, Tensor& x, cudaStream_t stream);

void add_bias_residual_add_launch(const Tensor& bias, const Tensor& y, Tensor& x, cudaStream_t stream);
void add_bias_gelu_launch(const Tensor& bias, Tensor& x, GeluMode mode, cudaStream_t stream);

void add_bias_vision_rope_launch(const Tensor& bias, const Tensor& positions, Tensor& qkv, cudaStream_t stream);

} // namespace infernix::ops::detail
