#include "models/qwen4_exp/program/ngram_volume.h"

#include "core/temporary_switches.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>

namespace infernix::models::qwen4_exp {
namespace {

constexpr char kMagic[8]          = {'N', 'I', 'N', 'F', 'E', 'R', 'N', 'G'};
constexpr std::uint32_t kVersion  = 1;
constexpr std::size_t kHeaderSize = 8 + 4 + 4 + 8 + 4 + 4 + 4 + 8 + 16;
// An FP8 table's per-tensor scale (BF16 bits) after the fixed fields; 0 when not recorded.
constexpr std::size_t kScaleOffset = kHeaderSize;
// The row format (1 FP8, 2 IQ4_NL, 3 BF16, 4 NVFP4; 0 in volumes written before 2026-10-19, whose
// row size tells their format) and an NVFP4 table's FP32 multiplier (bits).
constexpr std::size_t kFormatOffset      = kScaleOffset + 2;
constexpr std::size_t kNvfp4ScaleOffset  = kFormatOffset + 2;
constexpr std::size_t kHeaderFieldsBytes = kNvfp4ScaleOffset + 4;
static_assert(kHeaderFieldsBytes <= 4096);

template <class T>
T read_le(const std::byte* p) {
    T value{};
    std::memcpy(&value, p, sizeof(T));
    return value;
}

// A recorded scale is a positive, finite, normal BF16 value.
bool valid_fp8_scale(std::uint16_t bits) noexcept {
    const unsigned exponent = (bits >> 7U) & 0xFFU;
    return (bits & 0x8000U) == 0 && exponent != 0 && exponent != 0xFFU;
}

// A recorded NVFP4 multiplier is a positive, finite, normal FP32 value.
bool valid_nvfp4_scale(std::uint32_t bits) noexcept {
    const unsigned exponent = (bits >> 23U) & 0xFFU;
    return (bits & 0x80000000U) == 0 && exponent != 0 && exponent != 0xFFU;
}

// FP8 volumes published before volumes recorded their scale, by volume id (16 random bytes the
// converter drew, so an id names one file): their scale is the artifacts' ngram_scale. Published
// files stay unchanged.
struct KnownFp8Volume {
    std::array<std::uint8_t, 16> id;
    std::uint16_t scale;
};
constexpr KnownFp8Volume kKnownFp8Volumes[] = {
    // NVIDIA's table (Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix.ngram, 52,429,058,048 bytes, in the
    // NVIDIA NVFP4 and Dense8 repositories): 0x3951 = 1.9931793e-4.
    {{0x59, 0xE5, 0xD7, 0x7E, 0x80, 0x2A, 0xC9, 0x5D, 0x8F, 0xAF, 0x0A, 0x80, 0x0B, 0x8F, 0x23, 0x01}, 0x3951},
};

struct KnownNvfp4Volume {
    std::array<std::uint8_t, 16> id;
    std::uint32_t scale;
};
constexpr KnownNvfp4Volume kKnownNvfp4Volumes[] = {
    // Local NVFP4 table (Qwen3.8-Flash-Next-Local-NVFP4.ngram, 29,127,258,112 bytes): 0x380B6DB7 = 3.3242362e-5.
    {{0x22, 0xDF, 0x29, 0x67, 0x43, 0x6F, 0xB7, 0x72, 0xBD, 0xB5, 0xB7, 0xE8, 0x67, 0xBE, 0xAD, 0xB6}, 0x380B6DB7U},
};

} // namespace

// The anchor producer can still be waiting for its last page when the
// selector releases the rest of the window. Queue *groups* of logical shards,
// never one allocation or wakeup per block. Workers that finish an anchor
// shard can immediately claim demand. A caller owns its group until all its
// callbacks have retired, even if a different group or a shard fails.
struct NgramVolume::ReaderPool {
    using Work = std::function<void(std::size_t, std::size_t)>;
    struct Group {
        const Work& fn;
        std::size_t count, claimed = 0, finished = 0;
        Group* next = nullptr;
        std::exception_ptr error;
        std::condition_variable done;

        Group(const Work& work, std::size_t n) : fn(work), count(n) {}
    };

    std::mutex mutex;
    std::condition_variable ready;
    Group* first = nullptr;
    Group* last = nullptr;
    std::vector<std::thread> workers;
    bool stop = false;

    explicit ReaderPool(std::size_t threads) {
        workers.reserve(threads);
        try {
            for (std::size_t i = 0; i < threads; ++i) {
                workers.emplace_back([this] {
                    std::unique_lock lock(mutex);
                    for (;;) {
                        ready.wait(lock, [&] { return first || stop; });
                        if (stop) { return; }
                        Group* group = first;
                        const auto shard = group->claimed++;
                        if (group->claimed == group->count) {
                            first = group->next;
                            if (!first) { last = nullptr; }
                        }
                        lock.unlock();
                        std::exception_ptr error;
                        try { group->fn(shard, group->count); }
                        catch (...) { error = std::current_exception(); }
                        lock.lock();
                        if (error && !group->error) { group->error = error; }
                        if (++group->finished == group->count) { group->done.notify_one(); }
                    }
                });
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }

    void shutdown() noexcept {
        {
            std::lock_guard lock(mutex);
            stop = true;
        }
        ready.notify_all();
        for (auto& worker : workers) { worker.join(); }
    }

    ~ReaderPool() { shutdown(); }

    void run(std::size_t threads, const Work& fn, bool caller_helps = true) {
        if (threads == 1 && caller_helps) { fn(0, 1); return; }
        Group group(fn, threads);
        // Keep the caller as the first AIO issuer. For pread, all shards
        // run on pool threads so two overlapping submitters share one cap.
        group.claimed = caller_helps ? 1 : 0;
        const auto wake = threads - group.claimed;
        std::unique_lock lock(mutex);
        if (last) { last->next = &group; }
        else { first = &group; }
        last = &group;
        if (wake == workers.size()) { ready.notify_all(); }
        else {
            for (std::size_t t = 0; t < wake; ++t) { ready.notify_one(); }
        }
        if (caller_helps) {
            lock.unlock();
            std::exception_ptr error;
            try { fn(0, threads); }
            catch (...) { error = std::current_exception(); }
            lock.lock();
            if (error) { group.error = error; }
            ++group.finished;
        }
        group.done.wait(lock, [&] { return group.finished == threads; });
        if (group.error) { std::rethrow_exception(group.error); }
    }
};

// Opus W7's sparse pass. An O_DIRECT data read can still wait for a cold
// btrfs extent/checksum leaf *inside* io_submit. Interleave eight independent
// walks, retaining neither data nor a pointer into the movable volume.
struct NgramVolume::MetadataWarm {
    static constexpr unsigned workers = 8;
    ReadOnlyFile file;
    std::atomic<unsigned> running{workers};
    std::atomic<std::uint64_t> reads{0}, ns{0}, errors{0};
    std::array<std::jthread, workers> threads;

    MetadataWarm(const std::filesystem::path& path, const NgramTableConfig& table)
        : file(path, FileMapping::None) {
        const auto start = std::chrono::steady_clock::now();
        const auto header = table.header_bytes;
        const auto bytes = table.file_bytes - header;
        for (unsigned t = 0; t < workers; ++t) {
            threads[t] = std::jthread([this, t, start, header, bytes](std::stop_token stop) {
                alignas(4096) std::array<std::byte, 4096> page;
                std::uint64_t done = 0;
                try {
                    for (auto off = t * kMetadataStride; off < bytes && !stop.stop_requested();
                         off += workers * kMetadataStride) {
                        if (file.read_direct(header + off, page) != page.size()) { ++errors; break; }
                        ++done;
                    }
                } catch (...) { ++errors; } // The real demand remains authoritative.
                reads += done;
                if (--running == 0) {
                    ns = std::max<std::int64_t>(1, std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - start).count());
                }
            });
        }
    }
    ~MetadataWarm() {
        for (auto& thread : threads) { thread.request_stop(); }
        // jthread joins before file or counters are destroyed, including
        // partial construction if a later thread could not be created.
    }
};

NgramVolume::MetadataStats NgramVolume::metadata_stats() const noexcept {
    if (!metadata_) { return {}; }
    const auto ns = metadata_->ns.load();
    return {metadata_->reads.load(), ns, metadata_->errors.load()};
}

PleIssuePolicy::Path NgramVolume::dispatch(std::size_t blocks, bool scan) noexcept {
    const bool warming = metadata_ && (!metadata_->ns.load(std::memory_order_acquire) ||
                                       metadata_->errors.load(std::memory_order_relaxed) != 0);
    return issue_.dispatch(blocks, warming, scan);
}

void NgramVolume::finish_startup() noexcept {
    if (!metadata_) {
        // Without a completed metadata pre-warm walk, keep automatic hybrid reads on the pool.
        issue_.latch(PleIssuePolicy::Reason::Startup);
        return;
    }
    if (!metadata_->ns.load(std::memory_order_acquire) || metadata_->errors.load(std::memory_order_relaxed)) {
        issue_.latch(PleIssuePolicy::Reason::Startup);
        for (auto& thread : metadata_->threads) { thread.request_stop(); }
    }
    join_metadata();
}

void NgramVolume::join_metadata() noexcept {
    if (metadata_) {
        for (auto& thread : metadata_->threads) { if (thread.joinable()) { thread.join(); } }
    }
}

std::size_t NgramVolume::pread_threads() {
    if (!ssd_only_weights()) { return 0; }
    constexpr std::size_t limit = 16;
    static_assert(limit <= kReadThreads * kParallelInFlight); // one page per streaming shard
    const auto n = ssd_unsigned("INFERNIX_RTX_PLE_PREAD_THREADS", limit, limit);
    if (n && n < 8) { throw std::invalid_argument("INFERNIX_RTX_PLE_PREAD_THREADS requires 0 or 8..16"); }
    return n;
}

void NgramVolume::read_parallel(
    std::span<const std::uint64_t> offsets, std::byte* ring,
    const std::function<void(std::size_t, std::span<const std::byte>)>& consume) {
    if (offsets.empty()) { return; }
    // A streaming shard owns one aligned page. A retained read owns its
    // indexed page until the verification gather, independent of finish order.
    const std::size_t bytes = table_.block_bytes;
    const auto shards = std::min(pread_threads_, offsets.size());
    std::atomic<std::size_t> next{shards};
    pool_->run(shards, [&](std::size_t t, std::size_t) {
        for (auto b = t; b < offsets.size(); b = next.fetch_add(1, std::memory_order_relaxed)) {
            const std::span page(ring + (consume ? t : b) * bytes, bytes);
            if (file_.read_direct(offsets[b], page) != bytes) {
                throw std::runtime_error("short parallel n-gram read");
            }
            if (consume) { consume(b, page); }
        }
    }, /*caller_helps=*/false);
}

void NgramVolume::clear_direct_io_buffers() noexcept {
    std::fill(ring_storage_.begin(), ring_storage_.end(), std::byte{});
    std::fill(parallel_storage_.begin(), parallel_storage_.end(), std::byte{});
}

NgramVolume::~NgramVolume()                                = default;
NgramVolume::NgramVolume(NgramVolume&&) noexcept            = default;
NgramVolume& NgramVolume::operator=(NgramVolume&&) noexcept = default;

NgramVolume::NgramVolume(const std::filesystem::path& path, const NgramTableConfig& table, bool resident,
                         std::uint64_t requested_cache_bytes)
    : file_(path, FileMapping::None), table_(table) {
    pread_threads_ = pread_threads();
    if (pread_threads_) {
        const auto* forced = std::getenv("INFERNIX_RTX_PLE_PREAD_THREADS");
        if (forced && *forced) {
            issue_ = PleIssuePolicy(PleIssuePolicy::Mode::Pread);
        } else {
            const bool hybrid = rtx_feature("INFERNIX_RTX_PLE_HYBRID");
            // Wave 12: decode bursts of 24+ blocks use the pool; 1..23 stay on monitored AIO.
            const auto pool_min = hybrid ? ssd_unsigned("INFERNIX_RTX_PLE_POOL_MIN", PleIssuePolicy::kHybridPoolMin,
                                                        kInFlight)
                                         : kInFlight;
            const auto stall_us = ssd_unsigned("INFERNIX_RTX_PLE_AIO_STALL_US", 2000, 100000000);
            // 0 restores the Wave 11 lifetime Stall latch.
            const auto cooldown_ms = ssd_unsigned("INFERNIX_RTX_PLE_AIO_COOLDOWN_MS",
                                                  PleIssuePolicy::kStallCooldownMs, 3600000);
            if (pool_min < 2 || stall_us < 50) {
                throw std::invalid_argument("PLE readers require POOL_MIN >= 2 and AIO_STALL_US >= 50");
            }
            issue_ = PleIssuePolicy(hybrid ? PleIssuePolicy::Mode::Hybrid : PleIssuePolicy::Mode::Auto,
                                    pool_min, stall_us, cooldown_ms);
        }
    }
    defer_admit_ = rtx_feature("INFERNIX_RTX_PLE_DEFER_ADMIT");
    split_aio_ = rtx_feature("INFERNIX_RTX_PLE_SPLIT_AIO");
    protect_decode_ = rtx_feature("INFERNIX_RTX_PLE_HOST_PROTECT");
    parallel_gather_ = !temporary_switches::value("INFERNIX_TMP_NGRAM_PARALLEL_GATHER").has_value() ||
                       temporary_switches::flag("INFERNIX_TMP_NGRAM_PARALLEL_GATHER");
    scatter_ = !temporary_switches::value("INFERNIX_TMP_NGRAM_SCATTER").has_value() ||
               temporary_switches::flag("INFERNIX_TMP_NGRAM_SCATTER");
    if (ssd_only_weights() && (resident || requested_cache_bytes != 0)) {
        throw std::invalid_argument(
            "SSD-only n-gram volume requires nonresident rows and --ngram-cache-mib 0 (INFERNIX_SSD_PLE_CACHE_MIB sizes its hot-row cache)");
    }
    if (const auto payload = cache_bytes(table, requested_cache_bytes); !resident && payload) {
        const auto slots = payload / table.row_bytes;
        tags_.assign(slots, 0);
        ref_bits_.assign(slots, 0);
        hand_.assign(slots / kCacheWays, 0);
        sparse_clock_ = rtx_feature("INFERNIX_RTX_PLE_SPARSE_CLOCK");
        if (pack_clock()) {
            positions_.resize(slots);
            slabs_.resize(slab_count(slots));
        }
        using Backing = RegisteredHostBuffer::Backing;
        cache_ = std::make_unique<RegisteredHostBuffer>(payload, sparse_clock_ ? Backing::Sparse : Backing::Dense);
    }
    if (table.block_bytes < 4096 || table.block_bytes % 4096 != 0 || table.header_bytes % 4096 != 0) {
        throw std::runtime_error(path.string() + ": n-gram blocks and header must be whole 4 KiB pages");
    }
    ring_storage_.assign(kInFlight * table.block_bytes + 4096, std::byte{0});
    const auto base = reinterpret_cast<std::uintptr_t>(ring_storage_.data());
    ring_           = ring_storage_.data() + ((4096 - base % 4096) % 4096);
    pool_           = std::make_unique<ReaderPool>(std::max(kReadThreads - 1, pread_threads_));
    if (cache_ && !sparse_clock_) {
        const std::size_t total_bytes = cache_->size();
        const std::size_t pages       = (total_bytes + 4095) / 4096;
        pool_->run(kReadThreads, [&](std::size_t t, std::size_t n_threads) {
            const std::size_t lo = std::min(total_bytes, (pages * t / n_threads) * 4096);
            const std::size_t hi = std::min(total_bytes, (pages * (t + 1) / n_threads) * 4096);
            if (lo < hi) { cache_->prefault(lo, hi); }
        });
        if (!ssd_only_weights()) { (void)cache_->try_pin_if_integrated_uma(); }
    }
    if (!resident) {
        const std::size_t ring_bytes = kParallelInFlight * table.block_bytes;
        parallel_storage_.assign(kReadThreads * ring_bytes + 4096, std::byte{0});
        const auto pbase = reinterpret_cast<std::uintptr_t>(parallel_storage_.data());
        parallel_ring_   = parallel_storage_.data() + ((4096 - pbase % 4096) % 4096);
    }
    if (file_.current_bytes() != table.file_bytes) {
        throw std::runtime_error(path.string() + ": n-gram volume size differs from the artifact's table");
    }
    std::span<std::byte> header(ring_, 4096);
    if (file_.read_direct(0, header) != 4096) {
        throw std::runtime_error(path.string() + ": short n-gram volume header");
    }
    const std::byte* p = header.data();
    if (std::memcmp(p, kMagic, 8) != 0 || read_le<std::uint32_t>(p + 8) != kVersion ||
        read_le<std::uint32_t>(p + 12) != table.header_bytes || read_le<std::uint64_t>(p + 16) != table.rows ||
        read_le<std::uint32_t>(p + 24) != table.row_bytes ||
        read_le<std::uint32_t>(p + 28) != table.rows_per_block ||
        read_le<std::uint32_t>(p + 32) != table.block_bytes || read_le<std::uint64_t>(p + 36) != table.blocks ||
        std::memcmp(p + 44, table.volume_id.data(), 16) != 0) {
        throw std::runtime_error(path.string() + ": n-gram volume does not belong to this artifact");
    }
    static_assert(kHeaderSize == 60);
    if (resident) {
        // The whole table in RAM: unbuffered reads across kReadThreads threads straight into the
        // block, which is then page-locked and mapped in one call.
        const auto start = std::chrono::steady_clock::now();
        resident_        = std::make_unique<ResidentHostBuffer>(resident_bytes(table));
        constexpr std::size_t kPiece = std::size_t{1} << 30;
        const std::size_t total_blocks = static_cast<std::size_t>(table.blocks);
        if (total_blocks >= kReadThreads) {
            std::vector<std::exception_ptr> errors(kReadThreads);
            std::vector<std::thread> threads;
            threads.reserve(kReadThreads);
            for (std::size_t t = 0; t < kReadThreads; ++t) {
                const std::size_t b_lo = total_blocks * t / kReadThreads;
                const std::size_t b_hi = total_blocks * (t + 1) / kReadThreads;
                threads.emplace_back([&, t, b_lo, b_hi] {
                    try {
                        const std::size_t start_off = b_lo * table.block_bytes;
                        const std::size_t end_off   = b_hi * table.block_bytes;
                        for (std::size_t at = start_off; at < end_off; at += kPiece) {
                            const std::size_t bytes = std::min(kPiece, end_off - at);
                            if (file_.read_direct(table.header_bytes + at,
                                                  std::span<std::byte>(resident_->data() + at, bytes)) != bytes) {
                                throw std::runtime_error(path.string() + ": short n-gram volume read");
                            }
                        }
                    } catch (...) { errors[t] = std::current_exception(); }
                });
            }
            for (auto& thread : threads) { thread.join(); }
            for (const auto& error : errors) {
                if (error) { std::rethrow_exception(error); }
            }
        } else {
            for (std::size_t at = 0; at < resident_->size(); at += kPiece) {
                const std::size_t bytes = std::min(kPiece, resident_->size() - at);
                if (file_.read_direct(table.header_bytes + at, std::span<std::byte>(resident_->data() + at, bytes)) != bytes) {
                    throw std::runtime_error(path.string() + ": short n-gram volume read");
                }
            }
        }
        counters_.reads   = table.blocks;
        counters_.read_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
        if (table.format == NgramRowFormat::Nvfp4) { (void)resident_->map_for_device(); }
    } else if (rtx_feature("INFERNIX_RTX_PLE_WARM")) {
        try { metadata_ = std::make_unique<MetadataWarm>(path, table); }
        // A failed warm is recoverable, but it gives us no reason to
        // expect metadata to be hot on the first foreground submission.
        catch (...) { issue_.latch(PleIssuePolicy::Reason::Startup); }
    }
}

std::size_t NgramVolume::find_slot(std::uint32_t row, std::uint8_t set_bits) noexcept {
    const std::size_t base = set_of(row) * kCacheWays;
    for (std::size_t w = 0; w < kCacheWays; ++w) {
        if (tags_[base + w] == static_cast<std::uint16_t>(row)) {
            const auto flags = __atomic_load_n(&ref_bits_[base + w], __ATOMIC_RELAXED);
            if ((flags & kTagMask) != tag_flags(row)) { continue; }
            if ((flags & set_bits) != set_bits) {
                __atomic_fetch_or(&ref_bits_[base + w], set_bits, __ATOMIC_RELAXED);
            }
            return base + w;
        }
    }
    return std::numeric_limits<std::size_t>::max();
}

std::uint32_t NgramVolume::insert_cache_slot(std::uint32_t row, const std::byte* data, std::size_t row_bytes,
                                             bool pin, PleAccess access) noexcept {
    constexpr std::uint8_t kRefBit = 0x01U;
    constexpr std::uint8_t kPinBit = 0x02U;
    const std::size_t set          = set_of(row);
    const std::size_t base         = set * kCacheWays;
    const std::uint8_t mark        = kRefBit | (pin ? kPinBit : 0U) | (access == PleAccess::Decode ? kDemandBit : 0U);
    for (std::size_t w = 0; w < kCacheWays; ++w) {
        if (tags_[base + w] == static_cast<std::uint16_t>(row) &&
            (ref_bits_[base + w] & kTagMask) == tag_flags(row)) {
            ref_bits_[base + w] |= mark;
            return static_cast<std::uint32_t>(base + w);
        }
    }
    // A fully protected set bypasses a scan. The caller has already
    // gathered its immutable bytes. Only demand may rotate a demand way.
    const std::uint8_t skip = kPinBit | (access == PleAccess::Scan ? kDemandBit : 0U);
    std::size_t victim = std::numeric_limits<std::size_t>::max();
    std::size_t way    = hand_[set] & (kCacheWays - 1);
    for (std::size_t step = 0; step < kCacheWays; ++step) {
        if ((ref_bits_[base + way] & skip) == 0U) {
            if ((ref_bits_[base + way] & kValidBit) == 0U || (ref_bits_[base + way] & kRefBit) == 0U) {
                victim = way;
                break;
            }
            ref_bits_[base + way] &= static_cast<std::uint8_t>(~kRefBit);
        }
        way = (way + 1) & (kCacheWays - 1);
    }
    if (victim == std::numeric_limits<std::size_t>::max()) {
        for (std::size_t step = 0; step < kCacheWays; ++step) {
            if ((ref_bits_[base + way] & skip) == 0U) {
                victim = way;
                break;
            }
            way = (way + 1) & (kCacheWays - 1);
        }
    }
    if (victim == std::numeric_limits<std::size_t>::max()) { return kStagingSlotBit; }
    if (!positions_.empty() && !(ref_bits_[base + victim] & kValidBit)) {
        const auto slot = base + victim;
        positions_[slot] = slabs_[slot / kSlabRows].used++;
    }
    hand_[set]               = static_cast<std::uint8_t>((victim + 1) & (kCacheWays - 1));
    tags_[base + victim]     = static_cast<std::uint16_t>(row);
    ref_bits_[base + victim] = mark | tag_flags(row);
    std::memcpy(cache_row(base + victim, row_bytes), data, row_bytes);
    return static_cast<std::uint32_t>(base + victim);
}

void NgramVolume::insert_cache(std::uint32_t row, const std::byte* data, std::size_t row_bytes, PleAccess access) noexcept {
    (void)insert_cache_slot(row, data, row_bytes, /*pin=*/false, access);
}

void NgramVolume::unpin_slots() noexcept {
    constexpr std::uint8_t kUnpinMask = static_cast<std::uint8_t>(~0x02U);
    for (const std::uint32_t slot : pinned_slots_) {
        if (slot < ref_bits_.size()) { ref_bits_[slot] &= kUnpinMask; }
    }
    pinned_slots_.clear();
}

NgramVolume::Counters NgramVolume::read_traffic(std::size_t first, std::size_t count) const noexcept {
    Counters result{.rows = count, .hits = count};
    if (resident_ || !count) { return result; }
    // read_rows sorts by (block, input index) before issuing reads.
    std::uint64_t previous = UINT64_MAX;
    for (const auto miss : misses_) {
        const auto index = static_cast<std::uint32_t>(miss);
        const auto block = miss >> 32;
        if (index >= first && index - first < count) {
            --result.hits;
            result.reads += block != previous;
        }
        previous = block;
    }
    return result;
}

void NgramVolume::reserve_lead(AnchorRead& lead) {
    reserve_anchors(lead);
    // Warm-safe Hybrid: confirmed leads use monitored AIO once MetadataWarm succeeds. A slow
    // group selects ReaderPool for the bounded stall cooldown. Opt-in =1 restores W10 pool-only.
    if (rtx_feature("INFERNIX_RTX_PLE_LEAD_POOL", false)) { issue_.latch(PleIssuePolicy::Reason::Lead); }
}

void NgramVolume::reserve_anchors(AnchorRead& early) const {
    early.discard();
    early.storage_.resize(AnchorRead::storage_bytes(table_.block_bytes));
    const auto base = reinterpret_cast<std::uintptr_t>(early.storage_.data());
    early.ring_ = early.storage_.data() + (4096 - base % 4096) % 4096;
    early.owner_ = this;
}

void NgramVolume::start_anchors(AnchorRead& early, detail::PleReader& reader, std::span<const std::uint32_t> rows,
                                AnchorMode mode, const AnchorRead* exclude) {
    if (early.work_ && !early.hinted_) { throw std::logic_error("anchor read already in flight"); }
    const bool hint = mode == AnchorMode::Ahead;
    if (mode == AnchorMode::Lead && early.hinted_) { throw std::logic_error("anchor ring used for a lead"); }
    if (exclude && (exclude == &early || (exclude->size_ && exclude->owner_ != this))) {
        throw std::logic_error("invalid excluded PLE group");
    }
    if ((hint && early.storage_.empty()) || (!early.storage_.empty() && early.owner_ != this)) {
        throw std::logic_error("ahead read needs this volume's independent ring");
    }
    if (resident_ || rows.size() > early.capacity) { early.discard(); return; }
    // Read-only cache probes. Neither the hint nor its completion publishes
    // rows. The caller has removed resident GPU tags on both occasions.
    std::array<std::uint64_t, AnchorRead::capacity> cold;
    std::array<std::uint8_t, AnchorRead::capacity> requesters;
    std::size_t n = 0;
    const auto offset = [&](std::uint32_t row) {
        return table_.header_bytes + std::uint64_t(row / table_.rows_per_block) * table_.block_bytes;
    };
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto row = rows[i];
        if (row >= table_.rows) { throw std::out_of_range("n-gram anchor outside the table"); }
        if (exclude && std::binary_search(exclude->offsets_.begin(), exclude->offsets_.begin() + exclude->size_,
                                          offset(row))) { continue; }
        if (!cache_ || find_slot(row, 0) == std::numeric_limits<std::size_t>::max()) {
            requesters[n] = static_cast<std::uint8_t>(i);
            cold[n++] = offset(row);
        }
    }
    const auto requests = n;
    std::sort(cold.begin(), cold.begin() + n);
    n = std::unique(cold.begin(), cold.begin() + n) - cold.begin();
    if (!hint && early.hinted_ && early.work_ && early.size_ == n &&
        std::equal(cold.begin(), cold.begin() + n, early.offsets_.begin())) {
        // Match physical blocks, never a speculative lane, row or token.
        // Another row from this same immutable 4 KiB block is also valid.
        early.hinted_ = false;
        early.reused_ = true;
        return;
    }
    early.discard(); // Drain a displaced hint before changing any worker input.
    if (!n) { return; }
    std::copy_n(cold.begin(), n, early.offsets_.begin());
    early.size_ = n;
    early.hinted_ = hint;
    if (hint) {
        // Count each submitted block once, to its first cold requester.
        for (auto r = requests; r-- > 0;) {
            const auto i = requesters[r];
            const auto a = std::lower_bound(cold.begin(), cold.begin() + n, offset(rows[i])) - cold.begin();
            early.consumers_[a] = static_cast<std::uint32_t>(i);
        }
        counters_.ahead_issued += n;
    }
    static_assert(AnchorRead::capacity <= kInFlight);
    if (early.storage_.empty()) { early.ring_ = ring_; early.owner_ = this; }
    const auto path = dispatch(n);
    early.pread_ = path == PleIssuePolicy::Path::Pread;
    early.work_.emplace(reader);
    early.work_->run([this, &early, path] {
        try {
            const auto start = std::chrono::steady_clock::now();
            const auto bytes = table_.block_bytes;
            // One destination per offset. The ring survives through the
            // join, including for previously unknown rows in the same block.
            const std::span offsets(early.offsets_.data(), early.size_);
            if (early.pread_) { read_parallel(offsets, early.ring_, {}); }
            else { file_.read_direct_blocks(offsets, bytes, {early.ring_, early.capacity * bytes}, {}); }
            early.elapsed_ = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count();
            issue_.complete(path, early.size_, early.elapsed_);
        } catch (...) { early.error_ = std::current_exception(); }
    });
}

void NgramVolume::read_rows(std::span<const std::uint32_t> rows, std::span<std::byte> out, PleAccess access,
                            AnchorRead* early, AnchorRead* lead, Admission* after_gate) {
    ++generation_;
    if (after_gate) { after_gate->owner_ = nullptr; }
    const bool has_anchor = early && early->work_, has_lead = lead && lead->work_;
    const bool split = has_anchor || has_lead;
    if ((has_anchor && (early->hinted_ || early->owner_ != this)) ||
        (has_lead && (lead == early || lead->hinted_ || lead->owner_ != this))) {
        throw std::logic_error("early PLE read must match a validated demand on the same volume");
    }
    const bool split_tail = split_aio_ && access == PleAccess::Decode;
    // Prompt scans are bursts even when GPU filtering leaves few misses: pool, never monitored AIO.
    const bool scan = access == PleAccess::Scan;
    if (!protect_decode_) { access = PleAccess::Ordinary; }
    const std::uint8_t hit_bits = access == PleAccess::Decode ? 1U | kDemandBit : 1U;
    if (out.size() != rows.size() * table_.row_bytes) {
        throw std::invalid_argument("n-gram rows: output size differs from the row count");
    }
    const std::size_t row_bytes = table_.row_bytes;
    constexpr std::size_t kPrefetchDist = 8;
    if (resident_) {
        const std::byte* blocks = resident_->data();
        const auto row_offset   = [&](std::uint32_t row) noexcept -> std::uint64_t {
            return static_cast<std::uint64_t>(row / table_.rows_per_block) * table_.block_bytes +
                   static_cast<std::uint64_t>(row % table_.rows_per_block) * row_bytes;
        };
        const auto copy_range = [&](std::size_t lo, std::size_t hi) {
            for (std::size_t i = lo; i < hi; ++i) {
                if (i + kPrefetchDist < hi && rows[i + kPrefetchDist] < table_.rows) {
                    const std::uint64_t next_at = row_offset(rows[i + kPrefetchDist]);
                    __builtin_prefetch(blocks + next_at, 0, 0);
                    if (row_bytes > 64) { __builtin_prefetch(blocks + next_at + 64, 0, 0); }
                }
                if (rows[i] >= table_.rows) { throw std::out_of_range("n-gram row id outside the table"); }
                const std::uint64_t at = row_offset(rows[i]);
                std::memcpy(out.data() + i * row_bytes, blocks + at, row_bytes);
            }
        };
        if (parallel_gather_ && rows.size() >= kParallelGatherRows) {
            pool_->run(kReadThreads, [&](std::size_t t, std::size_t n_threads) {
                const std::size_t lo = rows.size() * t / n_threads;
                const std::size_t hi = rows.size() * (t + 1) / n_threads;
                copy_range(lo, hi);
            });
        } else {
            copy_range(0, rows.size());
        }
        counters_.rows += rows.size();
        counters_.hits += rows.size();
        return;
    }
    misses_.clear();
    if (!cache_) {
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if (rows[i] >= table_.rows) { throw std::out_of_range("n-gram row id outside the table"); }
            misses_.push_back((static_cast<std::uint64_t>(rows[i] / table_.rows_per_block) << 32U) | i);
        }
    } else if (parallel_gather_ && rows.size() >= kParallelGatherRows) {
        std::array<std::vector<std::uint64_t>, kReadThreads> local_misses;
        std::array<std::uint64_t, kReadThreads> local_hits{};
        pool_->run(kReadThreads, [&](std::size_t t, std::size_t n_threads) {
            const std::size_t lo = rows.size() * t / n_threads;
            const std::size_t hi = rows.size() * (t + 1) / n_threads;
            auto& my_misses      = local_misses[t];
            std::uint64_t hits   = 0;
            for (std::size_t i = lo; i < hi; ++i) {
                if (i + kPrefetchDist < hi && rows[i + kPrefetchDist] < table_.rows) {
                    __builtin_prefetch(tags_.data() + set_of(rows[i + kPrefetchDist]) * kCacheWays, 0, 1);
                }
                if (rows[i] >= table_.rows) { throw std::out_of_range("n-gram row id outside the table"); }
                const std::size_t slot = find_slot(rows[i], hit_bits);
                if (slot != std::numeric_limits<std::size_t>::max()) {
                    std::memcpy(out.data() + i * row_bytes, cache_row(slot, row_bytes), row_bytes);
                    ++hits;
                } else {
                    my_misses.push_back((static_cast<std::uint64_t>(rows[i] / table_.rows_per_block) << 32U) | i);
                }
            }
            local_hits[t] = hits;
        });
        std::size_t total_misses = 0;
        for (std::size_t t = 0; t < kReadThreads; ++t) {
            counters_.hits += local_hits[t];
            total_misses += local_misses[t].size();
        }
        misses_.reserve(total_misses);
        for (std::size_t t = 0; t < kReadThreads; ++t) {
            misses_.insert(misses_.end(), local_misses[t].begin(), local_misses[t].end());
        }
    } else {
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if (i + kPrefetchDist < rows.size() && rows[i + kPrefetchDist] < table_.rows) {
                __builtin_prefetch(tags_.data() + set_of(rows[i + kPrefetchDist]) * kCacheWays, 0, 1);
            }
            if (rows[i] >= table_.rows) { throw std::out_of_range("n-gram row id outside the table"); }
            const std::size_t slot = find_slot(rows[i], hit_bits);
            if (slot != std::numeric_limits<std::size_t>::max()) {
                std::memcpy(out.data() + i * row_bytes, cache_row(slot, row_bytes), row_bytes);
                ++counters_.hits;
            } else {
                misses_.push_back((static_cast<std::uint64_t>(rows[i] / table_.rows_per_block) << 32U) | i);
            }
        }
    }
    counters_.rows += rows.size();
    if (misses_.empty() && !split) { return; }
    const auto start = std::chrono::steady_clock::now();
    // One read per distinct block: a block serves every missing row it holds, however often each
    // appears in the call.
    std::sort(misses_.begin(), misses_.end());
    offsets_.clear();
    first_miss_.clear();
    for (std::size_t m = 0; m < misses_.size(); ++m) {
        const std::uint64_t block = misses_[m] >> 32U;
        if (m == 0 || block != (misses_[m - 1] >> 32U)) {
            offsets_.push_back(table_.header_bytes + block * table_.block_bytes);
            first_miss_.push_back(m);
        }
    }
    first_miss_.push_back(misses_.size());
    const std::size_t blocks = offsets_.size();
    const auto gather = [&](std::size_t b, std::span<const std::byte> block) {
        for (std::size_t m = first_miss_[b]; m < first_miss_[b + 1]; ++m) {
            const auto i = static_cast<std::uint32_t>(misses_[m]);
            std::memcpy(out.data() + i * row_bytes,
                        block.data() + (rows[i] % table_.rows_per_block) * row_bytes, row_bytes);
        }
    };
    // Merge sorted physical offsets, independently of the final lane
    // permutation. A draft can share an anchor block even across lanes.
    std::array<std::size_t, AnchorRead::capacity> anchor_blocks, lead_blocks;
    std::span<const std::uint64_t> pending = offsets_;
    if (split) {
        scattered_offsets_.clear();
        scattered_blocks_.clear();
        std::size_t a = 0, l = 0;
        for (std::size_t b = 0; b < blocks; ++b) {
            if (has_anchor && a < early->size_ && early->offsets_[a] == offsets_[b]) {
                anchor_blocks[a++] = b;
            } else if (has_lead && l < lead->size_ && lead->offsets_[l] == offsets_[b]) {
                lead_blocks[l++] = b;
            } else {
                scattered_offsets_.push_back(offsets_[b]);
                scattered_blocks_.push_back(b);
            }
        }
        if ((has_anchor && a != early->size_) || (has_lead && l != lead->size_)) {
            throw std::logic_error("selected PLE rows lost an early block");
        }
        pending = scattered_offsets_;
    }
    const auto count = pending.size();
    const auto path = dispatch(count, scan);
    const bool pread = path == PleIssuePolicy::Path::Pread;
    const auto issuers = split_tail ? issue_.tail_issuers(count) : 1;
    const auto issue_start = std::chrono::steady_clock::now();
    if (pread) {
        read_parallel(pending, parallel_ring_, [&](std::size_t b, std::span<const std::byte> block) {
            gather(split ? scattered_blocks_[b] : b, block);
        });
    } else if (count >= kParallelBlocks || issuers > 1) {
        if (issuers > 1) { counters_.split_aio += count; }
        const std::size_t ring_bytes = kParallelInFlight * table_.block_bytes;
        if (scatter_ && !split) {
            std::size_t stride = 97;
            while (std::gcd(stride, count) != 1) { stride += 2; }
            scattered_offsets_.resize(count);
            scattered_blocks_.resize(count);
            for (std::size_t k = 0; k < count; ++k) {
                const std::size_t b = (k * stride) % count;
                scattered_offsets_[k] = offsets_[b];
                scattered_blocks_[k] = b;
            }
            pending = scattered_offsets_;
        }
        pool_->run(issuers > 1 ? issuers : kReadThreads, [&](std::size_t t, std::size_t n_threads) {
            const std::size_t lo = count * t / n_threads, hi = count * (t + 1) / n_threads;
            file_.read_direct_blocks(pending.subspan(lo, hi - lo), table_.block_bytes,
                {parallel_ring_ + t * ring_bytes, ring_bytes},
                [&](std::size_t b, std::span<const std::byte> block) {
                    gather(split || scatter_ ? scattered_blocks_[lo + b] : lo + b, block);
                });
        });
    } else if (count) {
        static_assert(kReadThreads * kParallelInFlight >= kInFlight);
        file_.read_direct_blocks(pending, table_.block_bytes, {parallel_ring_, kInFlight * table_.block_bytes},
            [&](std::size_t b, std::span<const std::byte> block) { gather(split ? scattered_blocks_[b] : b, block); });
    }
    const auto issue_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - issue_start).count();
    issue_.complete(path, count, issue_ns);
    const auto join_group = [&](AnchorRead& group, const auto& indices, bool first_draft) {
        const auto join = std::chrono::steady_clock::now();
        group.work_.reset();
        if (group.error_) { std::rethrow_exception(group.error_); }
        if (group.pread_) { counters_.pread_reads += group.size_; }
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - join).count();
        if (first_draft) {
            counters_.lead_reads += group.size_;
            counters_.lead_join_ns += ns;
        } else {
            counters_.anchor_reads += group.size_;
            if (group.reused_) { counters_.ahead_used += group.size_; }
            counters_.anchor_ns += group.elapsed_;
            counters_.anchor_join_ns += ns;
        }
        for (std::size_t a = 0; a < group.size_; ++a) {
            group.consumers_[a] = static_cast<std::uint32_t>(misses_[first_miss_[indices[a]]]);
            gather(indices[a], {group.ring_ + a * table_.block_bytes, table_.block_bytes});
        }
    };
    if (has_anchor) { join_group(*early, anchor_blocks, false); }
    if (has_lead) { join_group(*lead, lead_blocks, true); }
    if (pread) { counters_.pread_reads += count; }
    if (cache_ && !misses_.empty()) {
        if (after_gate && defer_admit_) {
            after_gate->rows_ = rows;
            after_gate->bytes_ = out;
            after_gate->access_ = access;
            after_gate->generation_ = generation_;
            after_gate->owner_ = this;
        } else {
            insert_misses(rows, out, access);
        }
    }
    counters_.reads += blocks;
    counters_.read_ns += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
}

std::uint64_t NgramVolume::admit(Admission& ticket) noexcept {
    if (ticket.owner_ != this) { return 0; }
    ticket.owner_ = nullptr;
    if (ticket.generation_ != generation_) {
        ++counters_.admit_errors;
        return 0;
    }
    const auto begin = std::chrono::steady_clock::now();
    try {
        insert_misses(ticket.rows_, ticket.bytes_, ticket.access_);
        counters_.admit_rows += misses_.size();
    } catch (...) {
        // Publication already succeeded. Cache insertion is optional and
        // every set written so far contains valid immutable row bytes.
        ++counters_.admit_errors;
    }
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - begin).count();
    counters_.admit_ns += ns;
    counters_.read_ns += ns;
    return ns;
}

void NgramVolume::insert_misses(std::span<const std::uint32_t> rows, std::span<const std::byte> out,
                                PleAccess access) {
    const std::size_t row_bytes = table_.row_bytes;
    // Exactly one owner fills Clock, after all groups completed successfully.
    if (parallel_gather_ && misses_.size() >= kParallelGatherRows) {
        pool_->run(kReadThreads, [&](std::size_t t, std::size_t n_threads) {
            for (const std::uint64_t miss : misses_) {
                const auto i          = static_cast<std::size_t>(miss & 0xFFFFFFFFULL);
                const std::uint32_t r = rows[i];
                if (fill_partition(r) % n_threads == t) {
                    insert_cache(r, out.data() + i * row_bytes, row_bytes, access);
                }
            }
        });
    } else {
        for (const std::uint64_t miss : misses_) {
            const auto i = static_cast<std::size_t>(miss & 0xFFFFFFFFULL);
            insert_cache(rows[i], out.data() + i * row_bytes, row_bytes, access);
        }
    }
}

void NgramVolume::resolve_slots(std::span<const std::uint32_t> rows, std::span<std::uint32_t> out_slots,
                                std::span<std::byte> fallback_out, bool keep_pinned) {
    ++generation_;
    if (resident_) {
        throw std::logic_error("n-gram slots: resident volume uses direct table hashing");
    }
    if (out_slots.size() != rows.size()) {
        throw std::invalid_argument("n-gram slots: slot span differs from the row count");
    }
    const std::size_t row_bytes = table_.row_bytes;
    if (fallback_out.size() != rows.size() * row_bytes) {
        throw std::invalid_argument("n-gram slots: fallback buffer size differs from the row count");
    }
    if (!cache_) {
        read_rows(rows, fallback_out);
        std::fill(out_slots.begin(), out_slots.end(), kStagingSlotBit);
        return;
    }
    if (rows.empty()) {
        if (!keep_pinned && !pinned_slots_.empty()) { unpin_slots(); }
        return;
    }

    constexpr std::uint8_t kRefBit      = 0x01U;
    constexpr std::uint8_t kPinBit      = 0x02U;
    constexpr std::size_t kPrefetchDist = 8;

    misses_.clear();
    if (parallel_gather_ && rows.size() >= kParallelGatherRows) {
        std::array<std::vector<std::uint64_t>, kReadThreads> local_misses;
        std::array<std::uint64_t, kReadThreads> local_hits{};
        pool_->run(kReadThreads, [&](std::size_t t, std::size_t n_threads) {
            const std::size_t lo = rows.size() * t / n_threads;
            const std::size_t hi = rows.size() * (t + 1) / n_threads;
            auto& my_misses      = local_misses[t];
            std::uint64_t hits   = 0;
            for (std::size_t i = lo; i < hi; ++i) {
                if (i + kPrefetchDist < hi && rows[i + kPrefetchDist] < table_.rows) {
                    __builtin_prefetch(tags_.data() + set_of(rows[i + kPrefetchDist]) * kCacheWays, 0, 1);
                }
                if (rows[i] >= table_.rows) { throw std::out_of_range("n-gram row id outside the table"); }
                const std::size_t slot = find_slot(rows[i], kRefBit);
                if (slot != std::numeric_limits<std::size_t>::max()) {
                    out_slots[i] = static_cast<std::uint32_t>(slot);
                    ++hits;
                } else {
                    out_slots[i] = kStagingSlotBit;
                    my_misses.push_back((static_cast<std::uint64_t>(rows[i] / table_.rows_per_block) << 32U) | i);
                }
            }
            local_hits[t] = hits;
        });
        std::size_t total_misses = 0;
        for (std::size_t t = 0; t < kReadThreads; ++t) {
            counters_.hits += local_hits[t];
            total_misses += local_misses[t].size();
        }
        misses_.reserve(total_misses);
        for (std::size_t t = 0; t < kReadThreads; ++t) {
            misses_.insert(misses_.end(), local_misses[t].begin(), local_misses[t].end());
        }
    } else {
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if (i + kPrefetchDist < rows.size() && rows[i + kPrefetchDist] < table_.rows) {
                __builtin_prefetch(tags_.data() + set_of(rows[i + kPrefetchDist]) * kCacheWays, 0, 1);
            }
            if (rows[i] >= table_.rows) { throw std::out_of_range("n-gram row id outside the table"); }
            const std::size_t slot = find_slot(rows[i], kRefBit);
            if (slot != std::numeric_limits<std::size_t>::max()) {
                out_slots[i] = static_cast<std::uint32_t>(slot);
                ++counters_.hits;
            } else {
                out_slots[i] = kStagingSlotBit;
                misses_.push_back((static_cast<std::uint64_t>(rows[i] / table_.rows_per_block) << 32U) | i);
            }
        }
    }
    counters_.rows += rows.size();

    if (misses_.empty()) {
        if (keep_pinned) {
            for (const std::uint32_t s : out_slots) {
                if (s < kStagingSlotBit) {
                    ref_bits_[s] |= kPinBit;
                    pinned_slots_.push_back(s);
                }
            }
        } else if (!pinned_slots_.empty()) {
            unpin_slots();
        }
        return;
    }

    const auto pin_hit_range = [&](std::size_t lo, std::size_t hi, bool atomic) {
        for (std::size_t i = lo; i < hi; ++i) {
            if (i + kPrefetchDist < hi && out_slots[i + kPrefetchDist] < kStagingSlotBit) {
                __builtin_prefetch(ref_bits_.data() + out_slots[i + kPrefetchDist], 1, 1);
            }
            const std::uint32_t s = out_slots[i];
            if (s < kStagingSlotBit) {
                if (atomic) {
                    if ((__atomic_load_n(&ref_bits_[s], __ATOMIC_RELAXED) & kPinBit) == 0U) {
                        __atomic_fetch_or(&ref_bits_[s], kPinBit, __ATOMIC_RELAXED);
                    }
                } else {
                    ref_bits_[s] |= kPinBit;
                }
            }
        }
    };
    if (parallel_gather_ && out_slots.size() >= kParallelGatherRows) {
        pool_->run(kReadThreads, [&](std::size_t t, std::size_t n_threads) {
            pin_hit_range(out_slots.size() * t / n_threads, out_slots.size() * (t + 1) / n_threads, /*atomic=*/true);
        });
    } else {
        pin_hit_range(0, out_slots.size(), /*atomic=*/false);
    }

    const auto start = std::chrono::steady_clock::now();
    std::sort(misses_.begin(), misses_.end());
    offsets_.clear();
    first_miss_.clear();
    for (std::size_t m = 0; m < misses_.size(); ++m) {
        const std::uint64_t block = misses_[m] >> 32U;
        if (m == 0 || block != (misses_[m - 1] >> 32U)) {
            offsets_.push_back(table_.header_bytes + block * table_.block_bytes);
            first_miss_.push_back(m);
        }
    }
    first_miss_.push_back(misses_.size());
    const std::size_t blocks = offsets_.size();
    if (blocks >= kParallelBlocks) {
        const std::size_t ring_bytes      = kParallelInFlight * table_.block_bytes;
        const std::uint64_t* read_offsets = offsets_.data();
        if (scatter_) {
            std::size_t stride = 97;
            while (std::gcd(stride, blocks) != 1) { stride += 2; }
            scattered_offsets_.resize(blocks);
            scattered_blocks_.resize(blocks);
            for (std::size_t k = 0; k < blocks; ++k) {
                const std::size_t b   = (k * stride) % blocks;
                scattered_offsets_[k] = offsets_[b];
                scattered_blocks_[k]  = b;
            }
            read_offsets = scattered_offsets_.data();
        }
        const std::size_t active_threads = std::min<std::size_t>(kReadThreads, std::max<std::size_t>(2, blocks / 2));
        pool_->run(active_threads, [&](std::size_t t, std::size_t n_threads) {
            const std::size_t lo = blocks * t / n_threads, hi = blocks * (t + 1) / n_threads;
            file_.read_direct_blocks(
                std::span<const std::uint64_t>(read_offsets + lo, hi - lo), table_.block_bytes,
                std::span<std::byte>(parallel_ring_ + t * ring_bytes, ring_bytes),
                [&](std::size_t b, std::span<const std::byte> block) {
                    const std::size_t idx = scatter_ ? scattered_blocks_[lo + b] : lo + b;
                    for (std::size_t m = first_miss_[idx]; m < first_miss_[idx + 1]; ++m) {
                        const auto i = static_cast<std::size_t>(misses_[m] & 0xFFFFFFFFULL);
                        std::memcpy(fallback_out.data() + i * row_bytes,
                                    block.data() + (rows[i] % table_.rows_per_block) * row_bytes, row_bytes);
                    }
                });
        });
        if (parallel_gather_ && misses_.size() >= kParallelGatherRows) {
            pool_->run(kReadThreads, [&](std::size_t t, std::size_t n_threads) {
                for (const std::uint64_t miss : misses_) {
                    const auto i          = static_cast<std::size_t>(miss & 0xFFFFFFFFULL);
                    const std::uint32_t r = rows[i];
                    if (fill_partition(r) % n_threads == t) {
                        out_slots[i] =
                            insert_cache_slot(r, fallback_out.data() + i * row_bytes, row_bytes, /*pin=*/true);
                    }
                }
            });
        } else {
            for (const std::uint64_t miss : misses_) {
                const auto i = static_cast<std::size_t>(miss & 0xFFFFFFFFULL);
                out_slots[i] =
                    insert_cache_slot(rows[i], fallback_out.data() + i * row_bytes, row_bytes, /*pin=*/true);
            }
        }
        counters_.reads += blocks;
    } else {
        file_.read_direct_blocks(
            offsets_, table_.block_bytes, std::span<std::byte>(ring_, kInFlight * table_.block_bytes),
            [&](std::size_t b, std::span<const std::byte> block) {
                for (std::size_t m = first_miss_[b]; m < first_miss_[b + 1]; ++m) {
                    const auto i             = static_cast<std::size_t>(misses_[m] & 0xFFFFFFFFULL);
                    const std::byte* row     = block.data() + (rows[i] % table_.rows_per_block) * row_bytes;
                    const std::uint32_t slot = insert_cache_slot(rows[i], row, row_bytes, /*pin=*/true);
                    out_slots[i]             = slot;
                    if (slot == kStagingSlotBit) { std::memcpy(fallback_out.data() + i * row_bytes, row, row_bytes); }
                }
            });
        counters_.reads += offsets_.size();
    }
    counters_.read_ns += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());

    if (keep_pinned) {
        for (const std::uint32_t s : out_slots) {
            if (s < kStagingSlotBit) { pinned_slots_.push_back(s); }
        }
    } else {
        constexpr std::uint8_t kUnpinMask = static_cast<std::uint8_t>(~kPinBit);
        const auto unpin_out_range        = [&](std::size_t lo, std::size_t hi, bool atomic) {
            for (std::size_t i = lo; i < hi; ++i) {
                if (i + kPrefetchDist < hi && out_slots[i + kPrefetchDist] < kStagingSlotBit) {
                    __builtin_prefetch(ref_bits_.data() + out_slots[i + kPrefetchDist], 1, 1);
                }
                const std::uint32_t s = out_slots[i];
                if (s < kStagingSlotBit) {
                    if (atomic) {
                        if ((__atomic_load_n(&ref_bits_[s], __ATOMIC_RELAXED) & kPinBit) != 0U) {
                            __atomic_fetch_and(&ref_bits_[s], kUnpinMask, __ATOMIC_RELAXED);
                        }
                    } else {
                        ref_bits_[s] &= kUnpinMask;
                    }
                }
            }
        };
        if (parallel_gather_ && out_slots.size() >= kParallelGatherRows) {
            pool_->run(kReadThreads, [&](std::size_t t, std::size_t n_threads) {
                unpin_out_range(out_slots.size() * t / n_threads, out_slots.size() * (t + 1) / n_threads,
                                /*atomic=*/true);
            });
        } else {
            unpin_out_range(0, out_slots.size(), /*atomic=*/false);
        }
        if (!pinned_slots_.empty()) { unpin_slots(); }
    }
}

bool NgramVolume::cached(std::span<const std::uint32_t> rows) noexcept {
    if (!cache_ && !resident_) { return rows.empty(); }
    if (resident_) {
        for (const std::uint32_t row : rows) {
            if (row >= table_.rows) { return false; }
        }
        return true;
    }
    for (const std::uint32_t row : rows) {
        if (row >= table_.rows || find_slot(row) == std::numeric_limits<std::size_t>::max()) { return false; }
    }
    return true;
}

NgramVolume::ReadProbe NgramVolume::probe_reads(std::size_t reads, double max_seconds) {
    ReadProbe probe;
    if (resident_ || table_.blocks == 0 || reads == 0) { return probe; }
    // A different set of blocks each start, so the drive's own cache cannot answer the same ones.
    // Respect ongoing warming and the selected issuer from the very
    // first wave. The diagnostic never samples a latched volume with AIO.
    std::uint64_t state = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) | 1U;
    std::array<std::uint64_t, kInFlight> batch_offsets{};
    const auto start = std::chrono::steady_clock::now();
    while (probe.reads < reads) {
        const std::size_t batch = std::min<std::size_t>(kInFlight, reads - probe.reads);
        for (std::size_t i = 0; i < batch; ++i) {
            state            = state * 6364136223846793005ULL + 1442695040888963407ULL;
            batch_offsets[i] = table_.header_bytes + (state >> 33U) % table_.blocks * table_.block_bytes;
        }
        const std::span offsets(batch_offsets.data(), batch);
        const bool warming = metadata_ && !metadata_->ns.load(std::memory_order_acquire);
        const auto wave_start = std::chrono::steady_clock::now();
        if (issue_.dispatch(batch, warming) == PleIssuePolicy::Path::Pread) {
            read_parallel(offsets, ring_, {});
        } else {
            file_.read_direct_blocks(offsets, table_.block_bytes, {ring_, batch * table_.block_bytes}, {});
        }
        const auto wave_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - wave_start).count();
        // Do not latch Startup against pre-warmed btrfs metadata while MetadataWarm is still walking.
        if (!warming) { issue_.observe_probe(batch, wave_ns); }
        probe.reads += batch;
        probe.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (probe.seconds >= max_seconds) { break; }
    }
    return probe;
}

std::filesystem::path default_ngram_volume(const std::filesystem::path& artifact) {
    return std::filesystem::path(artifact.string() + ".ngram");
}

NgramTableConfig resolve_ngram_volume(const std::filesystem::path& path, const PleConfig& ple) {
    const auto fail = [&](const std::string& why) { throw std::runtime_error(path.string() + ": " + why); };
    // The header's first page, read unbuffered like every later read of the volume: once a process has
    // read a file through the cache, Windows completes its unbuffered reads about one at a time (~12K
    // reads/s; F9, Basalt #57).
    std::array<std::byte, kHeaderFieldsBytes> header{};
    {
        std::unique_ptr<ReadOnlyFile> file;
        try {
            file = std::make_unique<ReadOnlyFile>(path, FileMapping::None);
        } catch (const std::exception&) { fail("cannot open the n-gram volume"); }
        std::vector<std::byte> page(2 * 4096);
        const auto base = reinterpret_cast<std::uintptr_t>(page.data());
        const std::span<std::byte> aligned(page.data() + (4096 - base % 4096) % 4096, 4096);
        if (file->read_direct(0, aligned) < header.size()) { fail("short n-gram volume header"); }
        std::memcpy(header.data(), aligned.data(), header.size());
    }
    const std::byte* p = header.data();
    if (std::memcmp(p, kMagic, 8) != 0 || read_le<std::uint32_t>(p + 8) != kVersion) {
        fail("not an n-gram volume (v1)");
    }
    NgramTableConfig out;
    out.header_bytes   = read_le<std::uint32_t>(p + 12);
    out.rows           = read_le<std::uint64_t>(p + 16);
    out.row_bytes      = read_le<std::uint32_t>(p + 24);
    out.rows_per_block = read_le<std::uint32_t>(p + 28);
    out.block_bytes    = read_le<std::uint32_t>(p + 32);
    out.blocks         = read_le<std::uint64_t>(p + 36);
    std::memcpy(out.volume_id.data(), p + 44, 16);
    // A corrupt header's empty rows would match a format this head width cannot hold (row_bytes_of's 0).
    if (out.row_bytes == 0) { fail("the n-gram volume header records rows of 0 bytes"); }
    // The row format: the header's tag, or for a volume written before the tag, the row size: head_width
    // FP8 codes, IQ4_NL blocks of 32 (18 bytes each) or head_width BF16 values. NVFP4 rows (head_width / 2
    // code bytes and head_width / 16 scales) have IQ4_NL's size, so they carry the tag or match a known
    // pre-tag NVFP4 volume id.
    const std::uint32_t width = ple.head_width();
    const auto row_bytes_of = [&](NgramRowFormat format) -> std::uint32_t {
        switch (format) {
        case NgramRowFormat::Fp8E4m3: return width;
        case NgramRowFormat::Iq4Nl: return width % 32 == 0 ? width / 32 * 18 : 0;
        case NgramRowFormat::Bf16: return 2 * width;
        case NgramRowFormat::Nvfp4: return width % 16 == 0 ? width / 2 + width / 16 : 0;
        }
        return 0;
    };
    bool known_untagged_nvfp4 = false;
    for (const KnownNvfp4Volume& known : kKnownNvfp4Volumes) {
        if (known.id == out.volume_id) { known_untagged_nvfp4 = true; }
    }
    const std::uint16_t tag = read_le<std::uint16_t>(p + kFormatOffset);
    if (tag != 0) {
        if (tag > 4) { fail("unknown n-gram row format tag " + std::to_string(tag)); }
        constexpr NgramRowFormat kTagged[] = {NgramRowFormat::Fp8E4m3, NgramRowFormat::Iq4Nl, NgramRowFormat::Bf16,
                                              NgramRowFormat::Nvfp4};
        out.format = kTagged[tag - 1];
        if (out.row_bytes != row_bytes_of(out.format)) {
            fail("n-gram rows of " + std::to_string(out.row_bytes) + " bytes differ from its format's");
        }
    } else if (out.row_bytes == row_bytes_of(NgramRowFormat::Bf16)) {
        out.format = NgramRowFormat::Bf16;
    } else if (out.row_bytes == row_bytes_of(NgramRowFormat::Fp8E4m3)) {
        out.format = NgramRowFormat::Fp8E4m3;
    } else if ((ple.table.format == NgramRowFormat::Nvfp4 && out.volume_id == ple.table.volume_id &&
                out.row_bytes == row_bytes_of(NgramRowFormat::Nvfp4)) ||
               (known_untagged_nvfp4 && out.row_bytes == row_bytes_of(NgramRowFormat::Nvfp4))) {
        out.format = NgramRowFormat::Nvfp4;
    } else if (out.row_bytes == row_bytes_of(NgramRowFormat::Iq4Nl)) {
        out.format = NgramRowFormat::Iq4Nl;
    } else {
        fail("n-gram rows of " + std::to_string(out.row_bytes) + " bytes fit no table of this model");
    }
    // Its own volume (the artifact's format and volume id): the artifact's table and, for FP8 and
    // NVFP4, its scale.
    if (out.format == ple.table.format && out.volume_id == ple.table.volume_id) { return ple.table; }
    // Another table of this model, in any of the four formats: its own geometry and id, and an FP8
    // table's scale or an NVFP4 table's multiplier from its header (a quantization's scale is a
    // property of the volume, not of the artifact).
    out.file_bytes = static_cast<std::uint64_t>(out.header_bytes) + out.blocks * out.block_bytes;
    if (out.rows != ple.table.rows || out.block_bytes != 4096 || out.header_bytes != 4096 ||
        out.rows_per_block != out.block_bytes / out.row_bytes ||
        out.blocks != (out.rows + out.rows_per_block - 1) / out.rows_per_block) {
        fail("the n-gram volume's geometry differs from this model's table");
    }
    if (out.format == NgramRowFormat::Fp8E4m3) {
        // Its header's scale, or a published volume's known one.
        std::uint16_t scale = read_le<std::uint16_t>(p + kScaleOffset);
        for (const KnownFp8Volume& known : kKnownFp8Volumes) {
            if (scale == 0 && known.id == out.volume_id) { scale = known.scale; }
        }
        if (!valid_fp8_scale(scale)) {
            fail("this FP8 n-gram volume records no scale, so it can only serve the artifact it was written for; "
                 "use the BF16 or IQ4_NL volume, or NVIDIA's published FP8 volume");
        }
        out.fp8_scale = scale;
    }
    if (out.format == NgramRowFormat::Nvfp4) {
        std::uint32_t scale = read_le<std::uint32_t>(p + kNvfp4ScaleOffset);
        for (const KnownNvfp4Volume& known : kKnownNvfp4Volumes) {
            if (scale == 0 && known.id == out.volume_id) { scale = known.scale; }
        }
        if (!valid_nvfp4_scale(scale)) { fail("this NVFP4 n-gram volume records no valid multiplier"); }
        out.nvfp4_scale = scale;
    }
    return out;
}

} // namespace infernix::models::qwen4_exp
