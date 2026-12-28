#pragma once

#include "core/device.h"

namespace infernix {

// Called by a single thread before its CTA consumes a pinned payload. Other
// threads must rendezvous at a block barrier before reading the producer's data.
__device__ __forceinline__ void wait_for_pinned_word(const std::uint32_t* ready, std::uint32_t want,
                                                     std::uint64_t* stats, const std::int32_t* row) {
    const auto* word         = reinterpret_cast<const volatile std::uint32_t*>(ready);
    if (*word != want) {
        std::uint64_t start, now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
        do {
            __nanosleep(200);
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            if (now - start > kPinnedGateTimeoutNs) { asm volatile("trap;"); }
        } while (*word != want);
        if (stats != nullptr) {
            std::uint64_t* at = stats + 2 * (row != nullptr ? *row : 0);
            atomicAdd(reinterpret_cast<unsigned long long*>(at), static_cast<unsigned long long>(now - start));
            atomicAdd(reinterpret_cast<unsigned long long*>(at + 1), 1ULL);
        }
    }
    __threadfence_system();
}

} // namespace infernix
