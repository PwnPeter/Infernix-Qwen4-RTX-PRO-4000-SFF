#pragma once

#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

namespace infernix::ops {

enum class RmsEpilogue {
    Offset,
    Plain,
    Gated,        // x * inv * weight * SiLU(z)
    SigmoidGated, // x * inv * weight * sigmoid(z)
};

[[nodiscard]] __host__ __device__ constexpr bool rms_gated(RmsEpilogue epilogue) {
    return epilogue == RmsEpilogue::Gated || epilogue == RmsEpilogue::SigmoidGated;
}

template <RmsEpilogue Epilogue>
__device__ __forceinline__ float rmsnorm_epilogue(float x, float inv, float weight, float z) {
    if constexpr (Epilogue == RmsEpilogue::Offset) { weight += 1.0f; }
    float value = x * inv * weight;
    if constexpr (Epilogue == RmsEpilogue::Gated) { value *= silu(z); }
    if constexpr (Epilogue == RmsEpilogue::SigmoidGated) { value *= 1.0f / (1.0f + expf(-z)); }
    return value;
}

// A warp owns a row. The same BF16 boundary and lane order apply to
// standalone RMSNorm and to consumers staging the row in shared memory.
template <RmsEpilogue Epilogue, bool Prefetch>
__device__ __forceinline__ void rmsnorm_warp_row(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                                 const __nv_bfloat162* z, __nv_bfloat162* out,
                                                 int d, int lane, float eps, int output_pair_xor = 0) {
    constexpr int kMaxPairsPerLane = 4;
    const int pairs             = d / 2;
    __nv_bfloat162 values[kMaxPairsPerLane];
    __nv_bfloat162 weights[kMaxPairsPerLane];
    __nv_bfloat162 gates[kMaxPairsPerLane];
    float sum = 0.0f;

#pragma unroll
    for (int k = 0; k < kMaxPairsPerLane; ++k) {
        const int pair = lane + k * kWarpSize;
        if (pair < pairs) {
            values[k] = x[pair];
            if constexpr (Prefetch) {
                weights[k] = weight[pair];
                if constexpr (rms_gated(Epilogue)) { gates[k] = z[pair]; }
            }
            const float2 xf = __bfloat1622float2(values[k]);
            sum += xf.x * xf.x + xf.y * xf.y;
        }
    }

    sum       = warp_reduce_sum(sum);
    float inv = lane == 0 ? rsqrtf(sum / static_cast<float>(d) + eps) : 0.0f;
    inv       = __shfl_sync(kFullWarpMask, inv, 0);

#pragma unroll
    for (int k = 0; k < kMaxPairsPerLane; ++k) {
        const int pair = lane + k * kWarpSize;
        if (pair < pairs) {
            const float2 xf = __bfloat1622float2(values[k]);
            __nv_bfloat162 w_pair;
            __nv_bfloat162 z_pair{};
            if constexpr (Prefetch) {
                w_pair = weights[k];
                if constexpr (rms_gated(Epilogue)) { z_pair = gates[k]; }
            } else {
                w_pair = weight[pair];
                if constexpr (rms_gated(Epilogue)) { z_pair = z[pair]; }
            }
            const float2 wf = __bfloat1622float2(w_pair);
            float2 zf{0.0f, 0.0f};
            if constexpr (rms_gated(Epilogue)) { zf = __bfloat1622float2(z_pair); }
            // Optional layout change for warp-local shared staging. The normalization
            // and the epilogue still operate in the original feature order.
            out[pair ^ output_pair_xor] =
                __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(xf.x, inv, wf.x, zf.x),
                                      rmsnorm_epilogue<Epilogue>(xf.y, inv, wf.y, zf.y));
        }
    }
}

} // namespace infernix::ops
