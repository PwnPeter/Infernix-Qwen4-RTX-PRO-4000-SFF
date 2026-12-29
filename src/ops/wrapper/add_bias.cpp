#include "infernix/ops/add_bias.h"

#include "ops/launcher/add_bias.h"
#include "ops/common/vision_qkv.h"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace infernix::ops {
namespace {

std::int64_t checked_numel(const Tensor& t) {
    std::int64_t n = 1;
    for (int i = 0; i < 4; ++i) {
        if (t.ne[i] < 0) { throw std::invalid_argument("add_bias: negative dimension"); }
        if (t.ne[i] == 0) { return 0; }
        if (n > std::numeric_limits<std::int64_t>::max() / t.ne[i]) {
            throw std::overflow_error("add_bias: tensor size overflows int64");
        }
        n *= t.ne[i];
    }
    return n;
}

std::int64_t validate(const Tensor& bias, const Tensor& x) {
    if (bias.dtype != DType::BF16 || x.dtype != DType::BF16) {
        throw std::invalid_argument("add_bias: bias/x must be BF16");
    }
    const std::int64_t n = checked_numel(x);
    (void)checked_numel(bias);
    if (bias.ne[0] != x.ne[0] || bias.ne[1] != 1 || bias.ne[2] != 1 || bias.ne[3] != 1) {
        throw std::invalid_argument("add_bias: bias must have shape [x.ne[0]]");
    }
    if (n == 0) { return 0; }
    if (!bias.is_contiguous() || !x.is_contiguous()) {
        throw std::invalid_argument("add_bias: bias/x must be contiguous");
    }
    if (bias.data == nullptr || x.data == nullptr) {
        throw std::invalid_argument("add_bias: bias/x data must be non-null");
    }
    return n;
}

} // namespace

void add_bias(const Tensor& bias, Tensor& x, cudaStream_t stream) {
    if (validate(bias, x)) { detail::add_bias_launch(bias, x, stream); }
}

void add_bias_residual_add(const Tensor& bias, const Tensor& y, Tensor& x, cudaStream_t stream) {
    const auto n = validate(bias, x);
    // ne is a C array. Compare the represented rows, never descriptor addresses.
    if (y.dtype != DType::BF16 || y.ne[0] != x.ne[0] || checked_numel(y) != n) {
        throw std::invalid_argument("add_bias_residual_add: expected BF16 y with matching width and row count");
    }
    if (!n) { return; }
    if (!y.data || !y.is_contiguous()) {
        throw std::invalid_argument("add_bias_residual_add: y must have contiguous storage");
    }
    detail::add_bias_residual_add_launch(bias, y, x, stream);
}

void add_bias_gelu(const Tensor& bias, Tensor& x, GeluMode mode, cudaStream_t stream) {
    if (mode != GeluMode::Exact && mode != GeluMode::Tanh) {
        throw std::invalid_argument("add_bias_gelu: invalid GELU mode");
    }
    if (validate(bias, x)) { detail::add_bias_gelu_launch(bias, x, mode, stream); }
}

void add_bias_vision_rope(const Tensor& bias, const Tensor& positions, Tensor& qkv, cudaStream_t stream) {
    const auto n = validate(bias, qkv);
    if (qkv.ne[0] != detail::VisionQkv::width || positions.dtype != DType::I32 ||
        positions.ne[0] != n / detail::VisionQkv::width || positions.ne[1] != 2 ||
        positions.ne[2] != 1 || positions.ne[3] != 1) {
        throw std::invalid_argument("add_bias_vision_rope: expected BF16 [3456,P] and I32 [P,2]");
    }
    if (!n) { return; }
    if (!positions.data || !positions.is_contiguous()) {
        throw std::invalid_argument("add_bias_vision_rope: invalid position storage");
    }
    detail::add_bias_vision_rope_launch(bias, positions, qkv, stream);
}

} // namespace infernix::ops
