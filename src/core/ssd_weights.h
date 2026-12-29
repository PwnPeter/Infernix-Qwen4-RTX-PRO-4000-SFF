#pragma once

#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace infernix {
inline bool ssd_only_weights() noexcept {
    static const bool enabled = [] {
        const char* value = std::getenv("INFERNIX_SSD_ONLY_WEIGHTS");
        return value != nullptr && std::string_view(value) == "1";
    }();
    return enabled;
}

inline bool rtx_feature(const char* name, bool default_on = true) noexcept {
    if (!ssd_only_weights()) { return false; }
    const char* value = std::getenv(name);
    return value == nullptr ? default_on : std::string_view(value) == "1";
}

inline constexpr std::uint64_t kSsdPleCacheDefaultMib = 832;
inline constexpr std::uint64_t kSsdPleCacheMaxMib = 2048;

inline std::uint64_t ssd_unsigned(const char* name, std::uint64_t fallback, std::uint64_t maximum) {
    const char* value = std::getenv(name);
    if (!value || !*value) { return fallback; }
    const auto* end = value + std::string_view(value).size();
    std::uint64_t number;
    const auto result = std::from_chars(value, end, number);
    if (result.ec != std::errc{} || result.ptr != end || number > maximum) {
        throw std::invalid_argument(std::string(name) + " must be an integer from 0 to " + std::to_string(maximum));
    }
    return number;
}
inline std::uint64_t ssd_ple_cache_mib() {
    return ssd_unsigned("INFERNIX_SSD_PLE_CACHE_MIB", kSsdPleCacheDefaultMib, kSsdPleCacheMaxMib);
}
inline std::uint64_t ssd_ple_cache_bytes() { return ssd_ple_cache_mib() << 20; }
// The optional lifetime census costs one bit per table row. Keep the planner
// and directory in agreement even when no generation lanes have run yet.
inline bool rtx_ple_census() noexcept { return rtx_feature("INFERNIX_RTX_PLE_CENSUS", false); }
inline std::uint64_t ssd_gpu_ple_cache_bytes() {
    return ssd_unsigned("INFERNIX_SSD_GPU_PLE_CACHE_MIB", 768, 1024) << 20;
}
// Discrete SM 12.0 GPUs stream resident experts from GDDR7 through a larger L2:
// cap persisting L2 to 1/8 so transient decode workspace stays pinned without
// starving weight/KV cache lines. Integrated SM 12.1 (GB10 UMA) keeps 3/8.
inline std::size_t rtx_persisting_l2_target_bytes(bool integrated, int major, int minor,
                                                  std::size_t l2_bytes, std::size_t max_persist,
                                                  bool rtx_l2) noexcept {
    const bool streaming = !integrated && major == 12 && minor == 0 && rtx_l2;
    const std::size_t want = streaming ? l2_bytes / 8 : l2_bytes * 3 / 8;
    return want < max_persist ? want : max_persist;
}
// Half-wave CTA threshold for doubling 128-row NVFP4 residual TMA tiles to 64-row
// tiles while remaining inside a single SM wave (24 on 48-SM GB10, 35 on 70-SM RTX PRO 4000).
inline int rtx_tma_half_wave_ctas(int sms, bool dynamic_wave) noexcept {
    if (!dynamic_wave || sms <= 48) { return 24; }
    return sms / 2;
}
} // namespace infernix
