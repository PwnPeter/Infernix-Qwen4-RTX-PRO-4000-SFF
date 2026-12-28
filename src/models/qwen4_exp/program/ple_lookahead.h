#pragma once

#include "models/qwen4_exp/frontend/ngram_hash.h"
#include "models/qwen4_exp/program/ngram_volume.h"
#include "models/qwen4_exp/program/ple_directory.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::qwen4_exp::detail {

// A queue-idle observation cannot reserve future SSD time. Prepare only
// the pure, single-column hash while verification runs. This object has no
// file, pool, staging-buffer or cache reference. The selector must confirm
// the whole trigram before any lookup or read, including across EOS.
class PleCandidate {
    const NgramHash* owner_ = nullptr;
    std::array<std::int32_t, 3> key_{};
    std::array<std::uint32_t, 16> rows_{};

public:
    void plan(const NgramHash& hash, std::span<const std::int32_t, 3> suffix,
              float correction, float following, NgramVolume::Counters& lane) noexcept {
        owner_ = nullptr;
        if (hash.multipliers().size() != 3 || hash.heads() > rows_.size() ||
            !std::isfinite(correction) || correction < .75f || !std::isfinite(following) || following < .5f ||
            (lane.candidate_plans >= 4 && 4 * lane.candidate_matches < lane.candidate_plans &&
             (lane.guarded + lane.chained) % 8 != 0)) { return; }
        try {
            std::copy(suffix.begin(), suffix.end(), key_.begin());
            hash.row_ids(key_, 1, rows_.data());
            owner_ = &hash;
            ++lane.candidate_plans;
        } catch (...) { ++lane.candidate_errors; }
    }

    // Only the confirmed first draft is guaranteed a verification column.
    // Always refilter current device coverage. Host hits and shared anchor
    // pages are then excluded by the ordinary demand reader.
    std::size_t confirm(const NgramHash& hash, const PleDirectory& directory,
                        std::span<const std::int32_t> history, std::int32_t token, std::int32_t eos,
                        std::span<std::uint32_t, 16> rows, NgramVolume::Counters& lane) {
        const bool same_hash = owner_ == &hash;
        owner_ = nullptr;
        if (history.empty() || hash.multipliers().size() != 3 || hash.heads() > rows.size()) { return 0; }
        const std::array window{history.size() > 1 ? history[history.size() - 2] : eos, history.back(), token};
        if (same_hash && window == key_) {
            std::copy_n(rows_.begin(), hash.heads(), rows.begin());
            ++lane.candidate_matches;
        } else {
            hash.row_ids(window, 1, rows.data());
        }
        return std::remove_if(rows.begin(), rows.begin() + hash.heads(),
                              [&](auto id) { return directory.covers(id); }) - rows.begin();
    }
};

// After publishing a prefill gate, the same reader owns the hash and
// volume until join. Warm only exact next-window rows. Never reserve a GPU
// slot, advance the first-touch census or reuse pinned transfer storage.
inline constexpr std::size_t kPleWarmBatch = 1024;
inline constexpr std::size_t kPleWarmColumns = 1536;

inline void warm_ple_window(const NgramHash& hash, std::span<const std::int32_t> window, std::size_t columns,
                            const PleDirectory& directory, NgramVolume& volume, std::vector<std::uint32_t>& ids,
                            std::vector<std::byte>& scratch, NgramVolume::Counters& lane,
                            std::chrono::steady_clock::duration budget) noexcept {
    using Clock = std::chrono::steady_clock;
    if (!columns || columns > kPleWarmColumns || !volume.cache_slot_count()) { return; }
    const auto start = Clock::now();
    const auto before = volume.counters();
    try {
        ids.resize(columns * hash.heads());
        hash.row_ids(window, columns, ids.data());
        // Sorted row ids also order the physical pages. Avoid warming a
        // repeated word again in later batches, even in a protected set.
        std::sort(ids.begin(), ids.end());
        auto end = std::unique(ids.begin(), ids.end());
        end = std::remove_if(ids.begin(), end, [&](auto id) { return directory.covers(id); });
        std::span<const std::uint32_t> pending(ids.begin(), end);
        const auto bytes = volume.table().row_bytes;
        scratch.resize(kPleWarmBatch * bytes);
        while (!pending.empty() && Clock::now() - start < budget) {
            auto n = std::min(pending.size(), kPleWarmBatch);
            // Do not split one physical page between batches.
            const auto group = volume.table().rows_per_block;
            while (n && n < pending.size() && pending[n - 1] / group == pending[n] / group) { --n; }
            if (!n) { break; }
            volume.read_rows(pending.first(n), {scratch.data(), n * bytes}, PleAccess::Scan);
            pending = pending.subspan(n);
        }
    } catch (...) {
        // A hint cannot fail the already released call. A true demand will
        // read again and report a persistent error through the regular gate.
        ++lane.warm_errors;
    }
    const auto& after = volume.counters();
    lane.warm_reads += after.reads - before.reads;
    lane.warm_pread += after.pread_reads - before.pread_reads;
    lane.warm_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

} // namespace infernix::models::qwen4_exp::detail
