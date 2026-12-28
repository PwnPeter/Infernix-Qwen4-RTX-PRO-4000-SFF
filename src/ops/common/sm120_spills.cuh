#pragma once

// Shorter live ranges on SM120 only. All targets keep their original launch bounds.
// For an isolated A/B, add -DINFERNIX_RTX_W4_SPILLS to the nvcc flags.
namespace infernix::ops {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200 && !defined(INFERNIX_RTX_W4_SPILLS)
static constexpr bool kSm120SpillRelief = true;
#else
static constexpr bool kSm120SpillRelief = false;
#endif
} // namespace infernix::ops
