#pragma once

// The PLE n-gram table volume written by the converter (docs/maintainer/qwen3_8-flash-next-design.md
// §12.2): a 4 KiB header, then rows of `row_bytes` FP8 codes, `rows_per_block` per 4 KiB block,
// never straddling a block. All heads of a window share one sorted miss list. On SSD the
// small groups can use one native AIO batch and cold bursts share a bounded pread pool. Only the
// gather owner publishes Clock entries after all reads succeed. Other configurations use
// native asynchronous rings. No table mapping or buffered fallback in SSD-only mode.
// SSD-only mode (INFERNIX_SSD_ONLY_WEIGHTS=1) keeps `--ngram-cache-mib 0` and sizes a bounded hot-row
// cache from INFERNIX_SSD_PLE_CACHE_MIB (default 832 MiB, 0 = every row a direct read); see effective_cache_request.

#include "core/host_memory.h"
#include "core/ssd_weights.h"
#include "core/read_only_file.h"
#include "models/qwen4_exp/config.h"
#include "models/qwen4_exp/program/ple_access.h"

#include "models/qwen4_exp/program/ple_reader.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <exception>
#include <optional>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace infernix::models::qwen4_exp {

// AIO submissions can block on filesystem metadata before they reach the
// device. A slow probe, an incomplete metadata walk or a lead reader selects
// the pool for the volume's lifetime. A slow monitored AIO group is a
// transient NVMe latency spike: it selects the pool for a bounded cooldown
// (INFERNIX_RTX_PLE_AIO_COOLDOWN_MS, default 10 s), after which warm groups
// return to AIO. A spike within two windows of the previous one doubles the
// window, at most kMaxBackoff times (a persistently slow drive, the Wave 9
// 68-stall pattern, costs one probe per 160 s); an isolated spike starts
// again from the base. Cooldown 0 restores the lifetime Stall latch. Hybrid
// sends prompt scans and groups of at least pool_min blocks to the pool
// without monitoring them, so bursts can never trip either decision.
class PleIssuePolicy {
public:
    enum class Mode { Auto, Aio, Pread, Hybrid };
    enum class Path { Aio, MonitoredAio, Pread };
    enum class Reason { None, Forced, Lead, Startup, Stall };
    struct Stats { std::uint64_t calls, blocks, stalls; Reason reason; };
    static constexpr std::size_t kHybridPoolMin = 24;           // first pool-sized decode burst
    static constexpr std::uint64_t kStallCooldownMs = 10000;    // per slow monitored AIO group
    static constexpr unsigned kMaxBackoff = 4;                    // window <= 16x the base

    explicit PleIssuePolicy(Mode mode = Mode::Aio, std::size_t pool_min = kHybridPoolMin,
                            std::uint64_t stall_us = 2000, std::uint64_t cooldown_ms = kStallCooldownMs)
        : mode_(mode), pool_min_(pool_min), stall_ns_(stall_us * 1000), cooldown_ns_(cooldown_ms * 1000000),
          feedback_(mode == Mode::Hybrid || mode == Mode::Auto ? std::make_unique<Feedback>() : nullptr) {}

    [[nodiscard]] static std::uint64_t now_ns() noexcept {
        return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    // Lifetime causes. First cause wins, including late completions from
    // other issuers. Explicit issuer controls override every selection.
    void latch(Reason cause) noexcept {
        if (!feedback_) { return; }
        auto before = Reason::None;
        feedback_->reason.compare_exchange_strong(before, cause, std::memory_order_release);
    }
    void observe_probe(std::size_t blocks, std::uint64_t ns) noexcept {
        if (blocks >= 8 && ns >= 1000000 && ns / blocks >= 60000) { latch(Reason::Startup); }
    }
    // The lifetime cause, else Stall while a cooldown is active, else None.
    [[nodiscard]] Reason reason() const noexcept { return effective([] { return now_ns(); }); }
    [[nodiscard]] Reason reason_at(std::uint64_t now) const noexcept { return effective([now] { return now; }); }
    [[nodiscard]] Path dispatch(std::size_t blocks, bool warming, bool scan = false) const noexcept {
        return route(blocks, warming, scan, [] { return now_ns(); });
    }
    [[nodiscard]] Path dispatch_at(std::uint64_t now, std::size_t blocks, bool warming, bool scan = false) const noexcept {
        return route(blocks, warming, scan, [now] { return now; });
    }
    void complete(Path path, std::size_t blocks, std::uint64_t ns) noexcept { complete_at(now_ns(), path, blocks, ns); }
    void complete_at(std::uint64_t now, Path path, std::size_t blocks, std::uint64_t ns) noexcept {
        if (!feedback_ || path != Path::MonitoredAio) { return; }
        feedback_->calls.fetch_add(1, std::memory_order_relaxed);
        feedback_->blocks.fetch_add(blocks, std::memory_order_relaxed);
        if (ns <= stall_ns_ + blocks * 40000ULL) { return; }
        feedback_->stalls.fetch_add(1, std::memory_order_relaxed);
        if (!cooldown_ns_) {
            latch(Reason::Stall);
            return;
        }
        // Late completions extend, never shorten, the window. A healthy
        // completion cannot end it early. Concurrent stalls race benignly on
        // the streak: each still opens at least the base window.
        auto last = feedback_->last_stall.load(std::memory_order_relaxed);
        auto streak = feedback_->streak.load(std::memory_order_relaxed);
        if (now >= last) {
            const bool repeat = last != 0 && now - last <= 2 * (cooldown_ns_ << streak);
            streak = repeat ? std::min(streak + 1, kMaxBackoff) : 0U;
            feedback_->streak.store(streak, std::memory_order_relaxed);
            while (last < now && !feedback_->last_stall.compare_exchange_weak(last, now, std::memory_order_relaxed)) {}
        }
        const auto until = now + (cooldown_ns_ << streak);
        auto current = feedback_->cooldown_until.load(std::memory_order_relaxed);
        while (current < until && !feedback_->cooldown_until.compare_exchange_weak(
                                      current, until, std::memory_order_release, std::memory_order_relaxed)) {}
    }
    [[nodiscard]] Stats stats() const noexcept {
        if (!feedback_) { return {0, 0, 0, reason()}; }
        return {feedback_->calls.load(std::memory_order_relaxed), feedback_->blocks.load(std::memory_order_relaxed),
                feedback_->stalls.load(std::memory_order_relaxed), reason()};
    }
    [[nodiscard]] std::size_t pool_min() const noexcept { return pool_min_; }
    [[nodiscard]] std::uint64_t cooldown_ns() const noexcept { return cooldown_ns_; }
    [[nodiscard]] static const char* pool_reason(Reason reason) noexcept {
        switch (reason) {
        case Reason::Forced:  return "forced";
        case Reason::Lead:    return "lead";
        case Reason::Startup: return "startup";
        case Reason::Stall:   return "stall";
        case Reason::None:    return "none";
        }
        return "unknown";
    }
    // Only the split-AIO control fans out a warm verify tail.
    [[nodiscard]] std::size_t tail_issuers(std::size_t blocks) const noexcept {
        if (mode_ != Mode::Auto || reason() != Reason::None || blocks < 16 || blocks >= 64) { return 1; }
        return std::clamp<std::size_t>((blocks + 15) / 16, 2, 4);
    }
private:
    struct Feedback {
        std::atomic<Reason> reason{Reason::None};
        std::atomic<std::uint64_t> calls{0}, blocks{0}, stalls{0};
        std::atomic<std::uint64_t> cooldown_until{0}; // steady-clock ns; 0: never stalled
        std::atomic<std::uint64_t> last_stall{0};     // steady-clock ns of the newest stall
        std::atomic<unsigned> streak{0};              // window = base << streak
    };
    // The clock is read only after a stall, never on the steady warm path.
    template <class Clock>
    [[nodiscard]] Reason effective(Clock&& clock) const noexcept {
        if (mode_ == Mode::Pread) { return Reason::Forced; }
        if (!feedback_) { return Reason::None; }
        const auto latched = feedback_->reason.load(std::memory_order_acquire);
        if (latched != Reason::None) { return latched; }
        const auto until = feedback_->cooldown_until.load(std::memory_order_acquire);
        return until != 0 && clock() < until ? Reason::Stall : Reason::None;
    }
    template <class Clock>
    [[nodiscard]] Path route(std::size_t blocks, bool warming, bool scan, Clock&& clock) const noexcept {
        if (!blocks || mode_ == Mode::Aio) { return Path::Aio; }
        if (warming || (mode_ == Mode::Hybrid && (scan || blocks >= pool_min_)) ||
            effective(clock) != Reason::None) {
            return Path::Pread;
        }
        // A singleton still calls io_submit. Monitor it too.
        return Path::MonitoredAio;
    }
    Mode mode_;
    std::size_t pool_min_;
    std::uint64_t stall_ns_;
    std::uint64_t cooldown_ns_;
    std::unique_ptr<Feedback> feedback_;
};

class NgramVolume {
public:
    // Validates the header against the artifact's table geometry and volume id. With `resident`,
    // the whole table is read into host memory kept in RAM for the CPU (ResidentHostBuffer: locked in
    // the working set, not page-locked for the device, since only read_rows' CPU copies read it, so it
    // stays outside Windows' limit on page-locked memory) with large unbuffered reads, and every
    // read_rows call is served from RAM; the row cache is not allocated.
    NgramVolume(const std::filesystem::path& path, const NgramTableConfig& table, bool resident = false,
                std::uint64_t requested_cache_bytes = 0);
    ~NgramVolume();
    NgramVolume(NgramVolume&&) noexcept;
    NgramVolume& operator=(NgramVolume&&) noexcept;

    // Host bytes a resident table takes: its blocks (the 4 KiB padding included).
    [[nodiscard]] static std::uint64_t resident_bytes(const NgramTableConfig& table) noexcept {
        return table.blocks * table.block_bytes;
    }
    [[nodiscard]] bool resident() const noexcept { return resident_ != nullptr; }
    // Device-accessible pointer for resident tables mapped onto unified memory (nullptr when
    // non-resident, unmapped, or if host registration fails).
    [[nodiscard]] const void* resident_device_ptr() const noexcept {
        return resident_ ? resident_->device_pointer() : nullptr;
    }
    // Sentinel bit in slot indices emitted by resolve_slots(), selecting fallback_out rather than cache_device_ptr().
    static constexpr std::uint32_t kStagingSlotBit = 0x80000000U;
    // Device-accessible pointer for the host row cache on integrated UMA (nullptr when resident or unmapped).
    [[nodiscard]] const void* cache_device_ptr() const noexcept {
        return cache_ ? cache_->device_data() : nullptr;
    }
    // Once every request and its asynchronous copy has completed.
    void clear_direct_io_buffers() noexcept;

    [[nodiscard]] std::uint32_t cache_slot_count() const noexcept {
        return static_cast<std::uint32_t>(tags_.size());
    }
    // Empty when a resident table is locked in RAM; otherwise the OS's reason (it still serves rows, but
    // Windows may page it out under memory pressure).
    [[nodiscard]] std::string resident_lock_failure() const {
        return resident_ ? resident_->lock_failure() : std::string();
    }

    // Unset selects automatic issue. Explicit 0 forces AIO, 8..16 force pread.
    [[nodiscard]] static std::size_t pread_threads();
    [[nodiscard]] const NgramTableConfig& table() const noexcept { return table_; }

    // Independent of the Clock, the adaptive issuers and the next-prompt warm.
    // A snapshot is complete once ns is nonzero. Opening never waits for I/O.
    struct MetadataStats { std::uint64_t reads = 0, ns = 0, errors = 0; };
    static constexpr std::uint64_t kMetadataStride = 4ULL << 20;
    [[nodiscard]] PleIssuePolicy::Stats aio_stats() const noexcept { return issue_.stats(); }
    [[nodiscard]] MetadataStats metadata_stats() const noexcept;
    // Stop any unfinished walks at the end of startup, before even a
    // vision-first request can reach the same drive.
    void finish_startup() noexcept;
    void join_metadata() noexcept;

    // A round owns at most two 16-head anchors. Start only cold blocks, before
    // choosing draft widths. The next read_rows must include these anchors.
    // A normal read borrows the serial ring until gather or destruction.
    // A cross-round hint uses its own bounded ring. It may overlap other
    // volume calls and must be revalidated against the next demand first.
    class AnchorRead {
        friend class NgramVolume;
        static constexpr std::size_t capacity = 32;
        std::array<std::uint64_t, capacity> offsets_;
        std::array<std::uint32_t, capacity> consumers_;
        std::exception_ptr error_;
        std::uint64_t elapsed_ = 0;
        std::size_t size_ = 0;
        std::vector<std::byte> storage_;
        std::byte* ring_ = nullptr;
        const NgramVolume* owner_ = nullptr;
        bool hinted_ = false, reused_ = false, pread_ = false;
        // Last member, so exceptions drain the worker before any input dies.
        std::optional<detail::PleReader::Round> work_;
    public:
        static constexpr std::size_t storage_bytes(std::size_t block) noexcept {
            return capacity * block + 4096;
        }
        [[nodiscard]] std::size_t blocks() const noexcept { return size_; }
        [[nodiscard]] bool pread() const noexcept { return pread_; }
        [[nodiscard]] bool reused() const noexcept { return reused_; }
        void discard() noexcept {
            work_.reset();
            size_ = 0;
            error_ = nullptr;
            hinted_ = reused_ = false;
        }
        void clear() noexcept {
            discard();
            std::fill(storage_.begin(), storage_.end(), std::byte{});
        }
        // After gather, charge each physical block to its first staged consumer.
        [[nodiscard]] std::size_t consumed(std::size_t first, std::size_t count) const noexcept {
            return std::count_if(consumers_.begin(), consumers_.begin() + size_,
                [&](auto i) { return i >= first && i - first < count; });
        }
    };
    // Only a committed next anchor can cross rounds with I/O in
    // flight. A lead is a confirmed selector row, disjoint from the anchor.
    enum class AnchorMode { Demand, Ahead, Lead };
    void reserve_lead(AnchorRead& lead);
    void reserve_anchors(AnchorRead& early) const;
    void start_anchors(AnchorRead& early, detail::PleReader& reader, std::span<const std::uint32_t> rows,
                       AnchorMode mode = AnchorMode::Demand, const AnchorRead* exclude = nullptr);

    // A gated caller owns the input IDs and staging bytes until admit().
    // Abandoning a failed round drops the ticket. The volume never retains
    // its caller's pointers or queues a second writer to Clock.
    class Admission {
        friend class NgramVolume;
        const NgramVolume* owner_ = nullptr;
        std::uint64_t generation_ = 0;
        std::span<const std::uint32_t> rows_;
        std::span<const std::byte> bytes_;
        PleAccess access_ = PleAccess::Ordinary;
    public:
        Admission() = default;
        Admission(const Admission&) = delete;
        Admission& operator=(const Admission&) = delete;
        [[nodiscard]] bool pending() const noexcept { return owner_ != nullptr; }
    };
    // Returns the CPU time to include in reader cost, outside the gate.
    std::uint64_t admit(Admission& ticket) noexcept;

    // Copies each row's codes to out[i * row_bytes, (i + 1) * row_bytes).
    void read_rows(std::span<const std::uint32_t> rows, std::span<std::byte> out,
                   PleAccess access = PleAccess::Ordinary, AnchorRead* early = nullptr, AnchorRead* lead = nullptr,
                   Admission* after_gate = nullptr);

    // Resolves each row's cache slot index into out_slots[i] without copying cache hits to fallback_out.
    // Any entry set to kStagingSlotBit (true 5-way same-call set conflict) has its row bytes copied to
    // fallback_out[i * row_bytes, (i + 1) * row_bytes). When keep_pinned is true (draft/verify split
    // staging), resolved slots keep ref_bits_ pin bit (0x02U) until the finishing resolve_slots(..., false)
    // or unpin_slots().
    void resolve_slots(std::span<const std::uint32_t> rows, std::span<std::uint32_t> out_slots,
                       std::span<std::byte> fallback_out, bool keep_pinned = false);
    void unpin_slots() noexcept;

    // Whether every row is in the host cache, so read_rows would read nothing from the volume.
    [[nodiscard]] bool cached(std::span<const std::uint32_t> rows) noexcept;

    // Times up to `reads` unbuffered reads of random blocks, in waves of up to 64.
    // Seeds automatic issue and warns on a slow drive. It stops after
    // `max_seconds`, touches neither the row cache nor the counters, and reads nothing for a
    // resident table.
    struct ReadProbe {
        std::size_t reads = 0;
        double seconds    = 0.0;
        [[nodiscard]] double reads_per_second() const noexcept { return seconds > 0.0 ? static_cast<double>(reads) / seconds : 0.0; }
    };
    [[nodiscard]] ReadProbe probe_reads(std::size_t reads = 256, double max_seconds = 2.0);

    // Row traffic since the volume was opened: rows requested, rows served by the host cache, 4 KiB
    // blocks read from the volume, and the wall time of the calls' volume reads.
    struct Counters {
        std::uint64_t admit_rows = 0, admit_ns = 0, admit_errors = 0;
        std::uint64_t rows = 0, hits = 0, reads = 0, read_ns = 0;
        std::uint64_t pread_reads = 0, anchor_reads = 0, anchor_ns = 0, anchor_join_ns = 0;
        std::uint64_t warm_reads = 0, warm_pread = 0, warm_ns = 0, warm_errors = 0;
        std::uint64_t ahead_issued = 0, ahead_used = 0;
        std::uint64_t lead_reads = 0, lead_join_ns = 0, candidate_plans = 0, candidate_matches = 0, candidate_errors = 0;
        std::uint64_t split_aio = 0;
        std::uint64_t device_hits = 0, coalesced = 0;
        std::uint64_t scan_replacements = 0, scan_bypasses = 0;
        std::uint64_t chained = 0, packed = 0, saved_columns = 0;
        std::uint64_t guarded = 0, repeated = 0, trimmed = 0, narrow = 0, wide = 0;
        std::uint64_t first_touches = 0, decode_rows = 0, decode_gpu = 0, decode_host = 0;
        std::uint64_t decode_first = 0, prime_misses = 0, decode_reads = 0, decode_ns = 0;
    };
    [[nodiscard]] const Counters& counters() const noexcept { return counters_; }

    // A subrange of the most recent read_rows. Charge a shared 4 KiB
    // read once, to its first requester in input order.
    [[nodiscard]] Counters read_traffic(std::size_t first, std::size_t count) const noexcept;

    // Power-of-two cache slot exponent (2^bits rows) and bytes of the host row cache.
    [[nodiscard]] static unsigned cache_bits(const NgramTableConfig& table,
                                             std::uint64_t requested_cache_bytes = 0) noexcept {
        if (requested_cache_bytes == 0 || table.row_bytes == 0) { return kDefaultCacheBits; }
        const std::uint64_t max_slots = requested_cache_bytes / table.row_bytes;
        unsigned bits                 = kMinCacheBits;
        while (bits < kMaxCacheBits && (std::uint64_t{1} << (bits + 1)) <= max_slots) { ++bits; }
        return bits;
    }
    // The row-cache request a volume honours. SSD-only mode keeps `--ngram-cache-mib 0` on its launch
    // line and sizes a bounded hot-row cache from INFERNIX_SSD_PLE_CACHE_MIB instead (0 = no cache);
    // a budget below the minimum cache (2^kMinCacheBits rows) keeps no cache rather than exceed it.
    [[nodiscard]] static std::uint64_t effective_cache_request(const NgramTableConfig& table,
                                                               std::uint64_t requested_cache_bytes = 0) {
        if (!ssd_only_weights() || requested_cache_bytes != 0) { return requested_cache_bytes; }
        const std::uint64_t hot = ssd_ple_cache_bytes();
        if (hot == 0 || table.row_bytes == 0) { return 0; }
        if ((std::uint64_t{1} << kMinCacheBits) * table.row_bytes > hot) { return 0; }
        return hot;
    }
    [[nodiscard]] static std::uint64_t cache_bytes(const NgramTableConfig& table,
                                                   std::uint64_t requested_cache_bytes = 0) {
        const std::uint64_t effective = effective_cache_request(table, requested_cache_bytes);
        if (ssd_only_weights()) {
            if (effective == 0 || !table.row_bytes) { return 0; }
            const auto slots = std::min<std::uint64_t>(effective / table.row_bytes, 1ULL << kMaxCacheBits);
            return slots / kCacheWays * kCacheWays * table.row_bytes;
        }
        return (std::uint64_t{1} << cache_bits(table, effective)) * table.row_bytes;
    }

    [[nodiscard]] static std::uint64_t host_bytes(const NgramTableConfig& table, std::uint64_t requested = 0) {
        const std::uint64_t payload = cache_bytes(table, requested);
        if (!ssd_only_weights() || !payload) { return payload; }
        const auto slots = payload / table.row_bytes;
        const auto mapping = pack_clock() ? slots * sizeof(std::uint16_t) + slab_count(slots) * sizeof(Slab) : 0;
        return payload + slots * (sizeof(std::uint16_t) + sizeof(std::uint8_t)) + slots / kCacheWays + mapping;
    }

private:
    static constexpr unsigned kDefaultCacheBits    = 20;  // default host row cache slots (2^20 = 1M rows)
    static constexpr unsigned kMinCacheBits        = 16;  // minimum host row cache slots (2^16 = 64K rows)
    static constexpr unsigned kMaxCacheBits        = 28;  // maximum host row cache slots (2^28 = 268M rows)
    static constexpr unsigned kCacheWayBits        = 2;   // 4-way set-associative (4 ways per set)
    static constexpr std::size_t kCacheWays        = std::size_t{1} << kCacheWayBits;
    static constexpr std::size_t kInFlight         = 64;  // blocks read at once (one thread)
    static constexpr std::size_t kReadThreads      = 8;   // threads of a large call
    static constexpr std::size_t kParallelInFlight = 16;  // blocks in flight per thread of a large call
    static constexpr std::size_t kParallelBlocks   = 64;  // distinct blocks that fan out across reader threads
    struct ReaderPool;
    // INFERNIX_TMP_NGRAM_PARALLEL_GATHER (candidates §8.3 GX-08): a call of at least this many
    // rows gathers them on kReadThreads threads (the same bytes), not one.
    static constexpr std::size_t kParallelGatherRows = 2048;
    bool parallel_gather_ = false;
    std::size_t pread_threads_ = 0;
    PleIssuePolicy issue_;
    [[nodiscard]] PleIssuePolicy::Path dispatch(std::size_t blocks, bool scan = false) noexcept;
    bool defer_admit_ = false;
    std::uint64_t generation_ = 0;
    void insert_misses(std::span<const std::uint32_t> rows, std::span<const std::byte> out, PleAccess access);
    void read_parallel(std::span<const std::uint64_t> offsets, std::byte* ring,
                       const std::function<void(std::size_t, std::span<const std::byte>)>& consume);
    bool protect_decode_ = false;
    bool sparse_clock_ = false;
    // First admissions into random sets otherwise fault a nearly full
    // way of payload pages even for a sparse working set. Pack valid rows
    // into the front of each slab. A logical slot keeps its position on
    // eviction. Slabs are disjoint, including a partial final slab.
    static constexpr std::size_t kSlabRows = 8192;
    static_assert(kSlabRows <= UINT16_MAX && kSlabRows % kCacheWays == 0);
    struct alignas(64) Slab { std::uint16_t used = 0; };
    static constexpr std::size_t slab_count(std::size_t slots) noexcept {
        return (slots + kSlabRows - 1) / kSlabRows;
    }
    static bool pack_clock() noexcept {
        return rtx_feature("INFERNIX_RTX_PLE_SPARSE_CLOCK") && rtx_feature("INFERNIX_RTX_PLE_PACK_CLOCK");
    }
    std::vector<std::uint16_t> positions_;
    std::vector<Slab> slabs_;
    // Both parallel admission routes give every set and its slab cursor
    // one writer. Misses within a set retain the serial Clock order.
    [[nodiscard]] std::size_t fill_partition(std::uint32_t row) const noexcept {
        return set_of(row) / (positions_.empty() ? 64 : kSlabRows / kCacheWays);
    }
    [[nodiscard]] std::byte* cache_row(std::size_t slot, std::size_t bytes) const noexcept {
        if (!positions_.empty()) {
            return cache_->data() + (slot / kSlabRows * kSlabRows + positions_[slot]) * bytes;
        }
        // Mapped consumers always use linear slots. Legacy sparse backing
        // places corresponding ways of consecutive sets next to each other.
        const auto physical = sparse_clock_ ? (slot % kCacheWays) * hand_.size() + slot / kCacheWays : slot;
        return cache_->data() + physical * bytes;
    }
    static constexpr std::uint8_t kDemandBit = 4U;
    // INFERNIX_TMP_NGRAM_SCATTER (candidates BX-04, Basalt edbdde8): a large call's threads read its
    // blocks in a scattered order (a stride permutation over the sorted blocks) instead of each sweeping
    // one contiguous range. The rows read and the cache fill are the same.
    bool scatter_ = false, split_aio_ = false;
    // A set contains at most ceil(2^32 / 2^14) consecutive hash
    // values. Its index plus the low 18 bits therefore identifies the
    // row exactly, even with a non-power-of-two budget. Multiplication
    // by an odd number permutes both 32-bit and 16-bit integers. Store
    // the low 16 bits of the original row, with the two remaining hash
    // bits and validity in unused Clock flags.
    static_assert(kMinCacheBits - kCacheWayBits >= 14);
    static constexpr std::uint8_t kTagMask = 0x38U;
    static constexpr std::uint8_t kValidBit = 0x20U;
    static constexpr std::uint32_t hash_row(std::uint32_t row) noexcept { return row * 2654435761U; }
    static constexpr std::uint8_t tag_flags(std::uint32_t row) noexcept {
        return kValidBit | ((hash_row(row) >> 13U) & 0x18U);
    }
    // Multiply-high also covers non-power-of-two budgets, and is the old
    // high-bit selection when the number of sets is a power of two.
    [[nodiscard]] std::size_t set_of(std::uint32_t row) const noexcept {
        return (std::uint64_t(hash_row(row)) * hand_.size()) >> 32;
    }
    [[nodiscard]] std::size_t find_slot(std::uint32_t row, std::uint8_t set_bits = 1U) noexcept;
    void insert_cache(std::uint32_t row, const std::byte* data, std::size_t row_bytes, PleAccess access) noexcept;
    [[nodiscard]] std::uint32_t insert_cache_slot(std::uint32_t row, const std::byte* data, std::size_t row_bytes,
                                                  bool pin, PleAccess access = PleAccess::Ordinary) noexcept;

    ReadOnlyFile file_;
    NgramTableConfig table_;
    std::unique_ptr<ResidentHostBuffer> resident_; // the whole table's blocks (RAM mode)
    std::unique_ptr<ReaderPool> pool_;     // persistent worker threads for multi-issuer volume reads
    std::vector<std::byte> ring_storage_; // kInFlight blocks, 4 KiB-aligned at ring_
    std::byte* ring_ = nullptr;
    std::vector<std::byte> parallel_storage_; // kReadThreads rings of kParallelInFlight blocks
    std::byte* parallel_ring_ = nullptr;
    std::vector<std::uint16_t> tags_; // low row bits, see tag_flags
    std::vector<std::uint8_t> ref_bits_; // Clock ref, active-round pin, demand protection, tag flags
    std::vector<std::uint8_t> hand_;  // next way to inspect per cache set
    std::unique_ptr<RegisteredHostBuffer> cache_; // row codes per slot (mapped for device when integrated UMA)
    std::vector<std::uint32_t> pinned_slots_;     // cache slots pinned across draft/verify split staging
    // One call's misses as (block << 32 | output index), sorted so each block's rows are adjacent;
    // the distinct blocks' offsets and where each block's misses begin.
    std::vector<std::uint64_t> misses_;
    std::vector<std::uint64_t> offsets_;
    std::vector<std::size_t> first_miss_;
    // INFERNIX_TMP_NGRAM_SCATTER: the blocks' offsets in reading order, and each one's sorted index.
    std::vector<std::uint64_t> scattered_offsets_;
    std::vector<std::size_t> scattered_blocks_;
    Counters counters_;
    struct MetadataWarm;
    std::unique_ptr<MetadataWarm> metadata_;
};

// The volume beside the artifact: `<artifact>.ngram`.
[[nodiscard]] std::filesystem::path default_ngram_volume(const std::filesystem::path& artifact);

// The table a volume holds for this model, from its header: the artifact's own table when the volume
// is its own (its format and volume id), else the volume's table, in any of the four formats (the
// header's format tag, or for a volume written before the tag, its row size), which any
// Qwen3.8-Flash-Next artifact of this geometry accepts in place of its own. Such an FP8 volume needs its
// per-tensor scale (NgramTableConfig::fp8_scale): the BF16 word after the header's fixed fields, which
// volumes written since record, or for a volume published before, the scale known for its volume id;
// an NVFP4 volume its FP32 multiplier (NgramTableConfig::nvfp4_scale), which its header records.
// Throws std::runtime_error for another geometry, an unknown row size or format, or an FP8 or NVFP4
// volume whose scale is unknown.
[[nodiscard]] NgramTableConfig resolve_ngram_volume(const std::filesystem::path& path, const PleConfig& ple);

} // namespace infernix::models::qwen4_exp
