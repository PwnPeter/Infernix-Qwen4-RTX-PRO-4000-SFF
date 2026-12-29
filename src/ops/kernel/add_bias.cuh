#pragma once

// Implements: include/infernix/ops/add_bias.h
// Match: contiguous BF16 [D,C]. A row width that is a multiple of 8 with 16-byte aligned storage
// streams the whole tensor as 16-byte packs, one per thread, so a width that is not a multiple of
// the block (vision fc1's 4304 = 538 packs) leaves no mostly-idle tail block per row; other even
// widths use a BF16x2 stream, and scalar indexing covers odd or unaligned storage.

#include "ops/common/bf16_vector.cuh"
#include "ops/common/memory.cuh"
#include "core/pdl.cuh"
#include "ops/kernel/gelu.cuh"
#include "ops/kernel/rope.cuh"
#include "ops/common/vision_qkv.h"

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

inline constexpr int kAddBiasPairsPerThread = 4;

__device__ __forceinline__ __nv_bfloat162 add_bias_pair(__nv_bfloat162 value, __nv_bfloat162 bias) {
    return __floats2bfloat162_rn(__low2float(value) + __low2float(bias),
                                 __high2float(value) + __high2float(bias));
}

// total = D * C / 8 packs, fewer than 2^32; packs = D / 8 per row.
template <int Block>
__launch_bounds__(Block) __global__
    void add_bias_bf16x8_stream_kernel(const Bf16x8Pack* bias, Bf16x8Pack* x, std::uint32_t packs,
                                       std::uint32_t total) {
    pdl::enter();
    const std::uint32_t index = blockIdx.x * static_cast<std::uint32_t>(Block) + threadIdx.x;
    if (index >= total) { return; }
    const Bf16x8Pack bv = load_vec<Bf16x8Pack>(bias + index % packs);
    Bf16x8Pack value    = load_vec<Bf16x8Pack>(x + index);
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) { value.pair[pair] = add_bias_pair(value.pair[pair], bv.pair[pair]); }
    store_vec(x + index, value);
}

template <int Block>
__launch_bounds__(Block) __global__
    void add_bias_bf16x2_kernel(const __nv_bfloat162* bias, __nv_bfloat162* x, std::int32_t pairs,
                                std::int32_t rows) {
    pdl::enter();
    const std::int32_t first =
        (static_cast<std::int32_t>(blockIdx.x) * Block + static_cast<std::int32_t>(threadIdx.x)) *
        kAddBiasPairsPerThread;
    for (std::int32_t row = static_cast<std::int32_t>(blockIdx.y); row < rows;
         row += static_cast<std::int32_t>(gridDim.y)) {
        const std::int64_t base = static_cast<std::int64_t>(row) * pairs;
#pragma unroll
        for (int item = 0; item < kAddBiasPairsPerThread; ++item) {
            const std::int32_t pair = first + item;
            if (pair < pairs) { x[base + pair] = add_bias_pair(x[base + pair], bias[pair]); }
        }
    }
}

__launch_bounds__(256) __global__
void add_bias_kernel(const __nv_bfloat16* bias, __nv_bfloat16* x, std::int32_t d,
                     std::int64_t n) {
    pdl::enter();
    const std::int64_t start  = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < n; i += stride) {
        const float value = __bfloat162float(x[i]) + __bfloat162float(bias[i % d]);
        x[i]              = __float2bfloat16_rn(value);
    }
}

// Bias is applied at BF16 precision even when the intermediate never
// reaches memory. For GELU the source is x itself, with one writer per pack.
enum class BiasFinish { Residual, Tanh, Exact };

template <BiasFinish Finish>
__launch_bounds__(256) __global__
void bias_finish_vec8(const Bf16x8Pack* bias, const Bf16x8Pack* y, Bf16x8Pack* x,
                      std::uint32_t width, std::uint32_t total) {
    pdl::enter();
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) { return; }
    const auto b = load_vec<Bf16x8Pack>(bias + i % width);
    auto value = load_vec<Bf16x8Pack>(y + i);
    Bf16x8Pack residual;
    if constexpr (Finish == BiasFinish::Residual) { residual = load_vec<Bf16x8Pack>(x + i); }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const auto z = add_bias_pair(value.pair[j], b.pair[j]);
        if constexpr (Finish == BiasFinish::Residual) {
            value.pair[j] = add_bias_pair(residual.pair[j], z);
        } else {
            value.pair[j] = gelu_pair<Finish == BiasFinish::Tanh>(z);
        }
    }
    store_vec(x + i, value);
}

template <BiasFinish Finish>
__launch_bounds__(256) __global__
void bias_finish_scalar(const __nv_bfloat16* bias, const __nv_bfloat16* y, __nv_bfloat16* x,
                        int width, std::int64_t total) {
    pdl::enter();
    const auto stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
        const auto z = __float2bfloat16_rn(__bfloat162float(y[i]) + __bfloat162float(bias[i % width]));
        if constexpr (Finish == BiasFinish::Residual) {
            x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(z));
        } else {
            x[i] = __float2bfloat16_rn(gelu_one<Finish == BiasFinish::Tanh>(__bfloat162float(z)));
        }
    }
}

template <bool Aligned>
__device__ __forceinline__ RopeBf16x4 vision_load4(const __nv_bfloat16* data) {
    if constexpr (Aligned) {
        return *reinterpret_cast<const RopeBf16x4*>(data);
    } else {
        RopeBf16x4 result;
#pragma unroll
        for (int j = 0; j < 4; ++j) { result.word[j] = data[j]; }
        return result;
    }
}

template <bool Aligned>
__device__ __forceinline__ void vision_store4(__nv_bfloat16* data, RopeBf16x4 pack) {
    if constexpr (Aligned) {
        *reinterpret_cast<RopeBf16x4*>(data) = pack;
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) { data[j] = pack.word[j]; }
    }
}

template <bool Aligned>
__launch_bounds__(detail::VisionQkv::threads) __global__
void bias_vision_rope_kernel(const __nv_bfloat16* bias, const std::int32_t* positions,
                             __nv_bfloat16* qkv, int patches) {
    using Layout = detail::VisionQkv;
    pdl::enter();
    __shared__ float sine[Layout::half], cosine[Layout::half];
    const int token = blockIdx.x, tid = threadIdx.x;
    if (tid < Layout::half) {
        fixed_sincos<RopeKernelMode::Vision2D>(positions, patches, token, tid, &sine[tid], &cosine[tid]);
    }
    auto* row = qkv + static_cast<std::int64_t>(token) * Layout::width;
    const auto slice = Layout::slice(tid);
    const auto biased = [&](int offset) {
        auto pack = vision_load4<Aligned>(row + offset);
        const auto b = vision_load4<Aligned>(bias + offset);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            pack.word[j] = __float2bfloat16_rn(__bfloat162float(pack.word[j]) + __bfloat162float(b.word[j]));
        }
        return pack;
    };
    auto lo = biased(slice.first);
    auto hi = biased(slice.second);
    vision_store4<Aligned>(row + slice.value, biased(slice.value));
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float c = cosine[slice.frequency + j], s = sine[slice.frequency + j];
        const float x = __bfloat162float(lo.word[j]), y = __bfloat162float(hi.word[j]);
        lo.word[j] = __float2bfloat16_rn(x * c + y * -s);
        hi.word[j] = __float2bfloat16_rn(y * c + x * s);
    }
    vision_store4<Aligned>(row + slice.first, lo);
    vision_store4<Aligned>(row + slice.second, hi);
}

} // namespace infernix::ops
