#pragma once

namespace infernix::ops::detail {

// A non-reducing CTA owns one contiguous slice of eight-element packs.
// Preserve the original 24-CTA limits for other shapes. A norm reduction
// must see the entire column regardless of how much grid capacity remains.
constexpr int combine_threads(int packs, int columns, int norm_threads, bool fuse_norm, int half_wave) {
    if (fuse_norm || packs <= 0 || packs % 32 != 0) { return norm_threads; }
    const int limit = packs == 256 ? half_wave : 24;
    for (int threads = 32; threads <= 128; threads *= 2) {
        if (packs % threads == 0 && columns <= limit / (256 / threads) &&
            columns <= limit / (packs / threads)) {
            return threads;
        }
    }
    return norm_threads;
}

} // namespace infernix::ops::detail
