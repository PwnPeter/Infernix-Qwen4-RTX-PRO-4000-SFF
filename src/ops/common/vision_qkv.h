#pragma once

#include <cuda_runtime.h>

namespace infernix::ops::detail {

// One patch per CTA. A thread owns both halves of four rotary pairs
// in one Q or K head, and a disjoint four-element span of V.
struct VisionQkv {
    static constexpr int head = 72;
    static constexpr int half = head / 2;
    static constexpr int plane = head * 16;
    static constexpr int width = 3 * plane;
    static constexpr int threads = plane / 4;
    int first, second, value, frequency;

    __host__ __device__ static constexpr VisionQkv slice(int tid) {
        const int d = (tid % (half / 4)) * 4;
        const int qk = (tid / (half / 4)) * head + d;
        return {qk, qk + half, 2 * plane + tid * 4, d};
    }
};
static_assert(VisionQkv::threads * 4 == VisionQkv::plane && VisionQkv::half % 4 == 0);

} // namespace infernix::ops::detail
