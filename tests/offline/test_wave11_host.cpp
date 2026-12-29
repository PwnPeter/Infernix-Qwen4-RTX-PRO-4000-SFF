// Wave 11 offline unit checks: branchless IEEE-754 E2M1 decode parity, discrete
// SM120 L2 persistence sizing, SM-aware NVFP4 TMA wave-fill, and GDN control defaults.
#include "core/ssd_weights.h"
#include "models/qwen4_exp/execution/gdn_control.h"
#include "models/qwen4_exp/program/ngram_volume.h"

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace {
void require(bool ok, const char* msg) {
    if (!ok) { throw std::runtime_error(msg); }
}

// Host copy of the exact branchless IEEE-754 E2M1 decode in mxfp4_dequant.cuh.
float e2m1_branchless(unsigned code) {
    const unsigned mag = code & 7U;
    const unsigned e   = mag >> 1U;
    const unsigned m   = mag & 1U;
    const std::uint32_t abs_bits =
        (e == 0U) ? (m ? 0x3F000000U : 0U) : (((126U + e) << 23U) | (m << 22U));
    return std::bit_cast<float>(((code & 8U) << 28U) | abs_bits);
}

void check_e2m1() {
    constexpr float kLut[16] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F,
                                -0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F};
    for (unsigned code = 0; code < 32; ++code) {
        const float got = e2m1_branchless(code);
        const float ref = kLut[code & 15U];
        require(std::bit_cast<std::uint32_t>(got) == std::bit_cast<std::uint32_t>(ref),
                "branchless E2M1 decode diverged from IEEE-754 LUT");
    }
}

void check_l2_policy() {
    constexpr std::size_t kMib = std::size_t{1} << 20;
    // Discrete SM 12.0 (RTX PRO 4000, 48 MiB L2): 1/8 = 6 MiB when INFERNIX_RTX_L2=1.
    require(infernix::rtx_persisting_l2_target_bytes(false, 12, 0, 48 * kMib, 36 * kMib, true) == 6 * kMib,
            "discrete SM120 L2 target != 1/8");
    // Opt-out restores 3/8 = 18 MiB.
    require(infernix::rtx_persisting_l2_target_bytes(false, 12, 0, 48 * kMib, 36 * kMib, false) == 18 * kMib,
            "discrete SM120 L2 opt-out != 3/8");
    // Integrated SM 12.1 (GB10 UMA, 24 MiB L2): retains 3/8 = 9 MiB.
    require(infernix::rtx_persisting_l2_target_bytes(true, 12, 1, 24 * kMib, 18 * kMib, true) == 9 * kMib,
            "GB10 UMA L2 policy changed");
    // Hardware max_persist cap is strictly respected.
    require(infernix::rtx_persisting_l2_target_bytes(false, 12, 0, 48 * kMib, 4 * kMib, true) == 4 * kMib,
            "persisting L2 exceeded hardware max");
}

void check_tma_wave() {
    require(infernix::rtx_tma_half_wave_ctas(48, true) == 24, "GB10 48-SM half-wave changed");
    require(infernix::rtx_tma_half_wave_ctas(70, true) == 35, "RTX PRO 4000 70-SM half-wave != 35");
    require(infernix::rtx_tma_half_wave_ctas(70, false) == 24, "TMA wave opt-out != 24");
    require(infernix::rtx_tma_half_wave_ctas(0, true) == 24, "invalid SM count fallback != 24");
}

void check_defaults() {
    using infernix::models::qwen4_exp::execution::GdnControlWidths;
    using Policy = infernix::models::qwen4_exp::PleIssuePolicy;
    ::unsetenv("INFERNIX_RTX_GDN_CONTROL");
    ::unsetenv("INFERNIX_RTX_GDN_CONTROL_PAIR");
    const GdnControlWidths w;
    require(w.maximum == 16 && !w.accepts(1) && w.accepts(2) && w.accepts(8) && w.accepts(16) && !w.accepts(17),
            "GDN control default width mismatch");
    for (const auto* key : {"INFERNIX_RTX_L2", "INFERNIX_RTX_TMA_WAVE", "INFERNIX_RTX_QSA_MAP",
                            "INFERNIX_RTX_COMBINE_WAVE", "INFERNIX_RTX_VISION_FUSE", "INFERNIX_RTX_QSA_BINS",
                            "INFERNIX_RTX_QSA_PROMPT", "INFERNIX_RTX_VISION_QKV"}) {
        ::unsetenv(key);
        require(infernix::rtx_feature(key), "validated RTX feature defaulted off");
        ::setenv(key, "0", 1);
        require(!infernix::rtx_feature(key), "RTX feature ignored opt-out");
        ::unsetenv(key);
    }
    using namespace std::chrono_literals;
    Policy p(Policy::Mode::Hybrid);
    const auto t = Policy::Time{} + 1s;
    Policy::Batch fast(p, 16, true, t);
    fast.finish(t + 1500us);
    Policy::Batch slow(p, 16, true, t + 2ms);
    require(slow.path() == Policy::Path::MonitoredAio && p.stats(t + 2ms).stalls == 0,
            "warm 1.5 ms AIO triggered cooldown");
    slow.finish(t + 5ms);
    require(p.stats(t + 5ms).reason == Policy::Reason::Cooldown && p.stats(t + 5ms).stalls == 1,
            "slow 3 ms AIO did not enter cooldown");
    Policy::Batch resumed(p, 1, true, t + 5ms + 10s);
    require(resumed.path() == Policy::Path::MonitoredAio && p.stats(t + 5ms + 10s).resumes == 1,
            "cooldown did not expire");
    resumed.finish(t + 6ms + 10s);
}
} // namespace

int main() {
    require(infernix::ssd_only_weights(), "INFERNIX_SSD_ONLY_WEIGHTS=1 required");
    check_e2m1();
    check_l2_policy();
    check_tma_wave();
    check_defaults();
    std::puts("PASS Wave 11 host checks: E2M1 branchless, SM120 L2, TMA wave-fill, GDN/Hybrid defaults");
}
