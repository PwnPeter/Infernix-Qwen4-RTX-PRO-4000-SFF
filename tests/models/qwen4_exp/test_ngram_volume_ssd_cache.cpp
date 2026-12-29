// NgramVolume in SSD-only mode (INFERNIX_SSD_ONLY_WEIGHTS=1, the RTX PRO 4000 production launch with
// `--ngram-cache-mib 0`): the bounded hot-row cache INFERNIX_SSD_PLE_CACHE_MIB sizes. The oracle is the
// closed-form row contents f(r, k), never the volume. Checked: the env parser (default, bounds,
// malformed values), the cache budget never exceeds the requested MiB (and keeps no cache below the
// minimum cache), INFERNIX_SSD_PLE_CACHE_MIB=0 restores the uncached behaviour (every call reads, one
// read per distinct block, cached() false), a cached volume serves repeated rows without volume reads
// for decode-sized and prefill-sized (multi-threaded) calls, and the launch contract still refuses a
// resident table or a nonzero --ngram-cache-mib. The volume lives in the working directory (ctest's
// build tree) because SSD-only mode refuses the buffered fallback when O_DIRECT is unavailable.

#include "core/ssd_weights.h"
#include "models/qwen4_exp/program/ngram_volume.h"
#include "models/qwen4_exp/program/ple_lookahead.h"
#include "models/qwen4_exp/program/pair_width.h"

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <sys/resource.h>
#include <unistd.h>
#include <fstream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef ASTRA_WRAP_PREAD
#include <atomic>
#include <condition_variable>
#include <mutex>

namespace depth {
std::atomic<unsigned> target{0};
unsigned arrived = 0;
std::mutex mutex;
std::condition_variable cv;
std::atomic<bool> hold_warm{false};
std::atomic<off_t> held_offset{0};
std::atomic<bool> fail_first_page{false};
bool timed_out = false;
std::set<off_t> strides;
}
extern "C" ssize_t __real_pread(int, void*, size_t, off_t);
extern "C" ssize_t __wrap_pread(int fd, void* data, size_t size, off_t offset) {
    if (offset == 4096 && size == 4096 && depth::fail_first_page.exchange(false)) {
        errno = EIO;
        return -1;
    }
    if (depth::hold_warm && offset >= 4096 && size == 4096 &&
        (!depth::held_offset || depth::held_offset == offset)) {
        std::unique_lock lock(depth::mutex);
        if (depth::hold_warm) {
            depth::strides.insert(offset);
            depth::cv.notify_all();
            if (!depth::cv.wait_for(lock, std::chrono::seconds(5), [] { return !depth::hold_warm; })) {
                depth::timed_out = true;
            }
        }
    }
    if (depth::target.load() && size == 4096) {
        std::unique_lock lock(depth::mutex);
        if (depth::target.load()) {
            if (++depth::arrived == depth::target.load()) {
                depth::target = 0;
                depth::cv.notify_all();
            } else if (!depth::cv.wait_for(lock, std::chrono::seconds(3), [] { return !depth::target.load(); })) {
                depth::target = 0;
                depth::cv.notify_all();
            }
        }
    }
    return __real_pread(fd, data, size, offset);
}
#endif

namespace q4 = infernix::models::qwen4_exp;

namespace {

constexpr std::uint32_t kRowBytes     = 128;
constexpr std::uint32_t kBlockBytes   = 4096;
constexpr std::uint32_t kRowsPerBlock = kBlockBytes / kRowBytes;
constexpr std::uint64_t kRows         = 1ULL << 18;

// Integer mixing gives each represented byte an independent closed-form
// oracle and avoids artificially compressible extents on the Btrfs store.
std::uint8_t f(std::uint64_t row, std::size_t k) {
    auto x = static_cast<std::uint32_t>(row * kRowBytes + k);
    x = (x ^ (x >> 16)) * 0x7feb352dU;
    x = (x ^ (x >> 15)) * 0x846ca68bU;
    return static_cast<std::uint8_t>(x ^ (x >> 16));
}

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

void set_cache_env(const char* value) {
    if (value == nullptr) {
        ::unsetenv("INFERNIX_SSD_PLE_CACHE_MIB");
    } else {
        ::setenv("INFERNIX_SSD_PLE_CACHE_MIB", value, 1);
    }
}

template <class T>
void put(std::vector<std::byte>& header, std::size_t at, T value) {
    std::memcpy(header.data() + at, &value, sizeof(T));
}

q4::NgramTableConfig table_of(std::uint64_t rows, std::uint32_t row_bytes) {
    q4::NgramTableConfig table;
    table.rows           = rows;
    table.row_bytes      = row_bytes;
    table.rows_per_block = kBlockBytes / row_bytes;
    table.block_bytes    = kBlockBytes;
    table.header_bytes   = 4096;
    table.blocks         = (rows + table.rows_per_block - 1) / table.rows_per_block;
    table.file_bytes     = table.header_bytes + table.blocks * kBlockBytes;
    for (std::size_t i = 0; i < table.volume_id.size(); ++i) { table.volume_id[i] = static_cast<std::uint8_t>(i * 23 + 5); }
    return table;
}

q4::NgramTableConfig make_volume(const std::filesystem::path& path, std::uint32_t bytes = kRowBytes) {
    const q4::NgramTableConfig table = table_of(kRows, bytes);
    std::vector<std::byte> header(4096);
    std::memcpy(header.data(), "NINFERNG", 8);
    put<std::uint32_t>(header, 8, 1);
    put<std::uint32_t>(header, 12, table.header_bytes);
    put<std::uint64_t>(header, 16, table.rows);
    put<std::uint32_t>(header, 24, table.row_bytes);
    put<std::uint32_t>(header, 28, table.rows_per_block);
    put<std::uint32_t>(header, 32, table.block_bytes);
    put<std::uint64_t>(header, 36, table.blocks);
    std::memcpy(header.data() + 44, table.volume_id.data(), 16);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
    std::vector<std::uint8_t> block(kBlockBytes);
    for (std::uint64_t b = 0; b < table.blocks; ++b) {
        for (std::uint32_t r = 0; r < table.rows_per_block; ++r) {
            for (std::uint32_t k = 0; k < bytes; ++k) { block[r * bytes + k] = f(b * table.rows_per_block + r, k); }
        }
        out.write(reinterpret_cast<const char*>(block.data()), static_cast<std::streamsize>(block.size()));
    }
    out.close();
    if (!out) { throw std::runtime_error("could not write the synthetic volume " + path.string()); }
    return table;
}

bool rows_match(const std::vector<std::uint32_t>& rows, const std::vector<std::byte>& out,
                std::uint32_t bytes = kRowBytes) {
    for (std::size_t i = 0; i < rows.size(); ++i) {
        for (std::uint32_t k = 0; k < bytes; ++k) {
            if (static_cast<std::uint8_t>(out[i * bytes + k]) != f(rows[i], k)) { return false; }
        }
    }
    return true;
}

std::vector<std::byte> read(q4::NgramVolume& volume, const std::vector<std::uint32_t>& rows,
                            q4::PleAccess access = q4::PleAccess::Ordinary, std::size_t lanes = 1) {
    std::vector<std::byte> out(rows.size() * volume.table().row_bytes);
    volume.read_rows(rows, out, access, {lanes});
    return out;
}

std::uint64_t distinct_blocks(const std::vector<std::uint32_t>& rows) {
    std::set<std::uint32_t> blocks;
    for (const auto r : rows) { blocks.insert(r / kRowsPerBlock); }
    return blocks.size();
}

template <class E, class F>
bool throws(F&& fn) {
    try {
        fn();
    } catch (const E&) { return true; } catch (...) {
        return false;
    }
    return false;
}

void test_env_parser() {
    set_cache_env(nullptr);
    check(infernix::ssd_ple_cache_mib() == infernix::kSsdPleCacheDefaultMib, "unset INFERNIX_SSD_PLE_CACHE_MIB is the default");
    set_cache_env("");
    check(infernix::ssd_ple_cache_mib() == infernix::kSsdPleCacheDefaultMib, "empty INFERNIX_SSD_PLE_CACHE_MIB is the default");
    set_cache_env("0");
    check(infernix::ssd_ple_cache_mib() == 0 && infernix::ssd_ple_cache_bytes() == 0, "0 disables the cache");
    set_cache_env("64");
    check(infernix::ssd_ple_cache_bytes() == (64ULL << 20), "64 MiB parses to bytes");
    set_cache_env("2048");
    check(infernix::ssd_ple_cache_mib() == infernix::kSsdPleCacheMaxMib, "the maximum parses");
    for (const char* bad : {"2049", "-1", "12a", " 64", "1e3", "99999999999999999999999"}) {
        set_cache_env(bad);
        check(throws<std::invalid_argument>([] { (void)infernix::ssd_ple_cache_mib(); }),
              std::string("malformed INFERNIX_SSD_PLE_CACHE_MIB='") + bad + "' throws invalid_argument");
    }
    set_cache_env(nullptr);
}

void test_budget() {
    const q4::NgramTableConfig small = table_of(kRows, 16);   // minimum cache: 2^16 rows = 1 MiB
    const q4::NgramTableConfig wide  = table_of(kRows, 4096); // minimum cache: 2^16 rows = 256 MiB
    set_cache_env(nullptr);
    const auto production = table_of(160003584, 128);
    check(q4::NgramVolume::cache_bytes(production, 0) == (832ULL << 20), "default 832 MiB Clock payload");
    check(q4::NgramVolume::host_bytes(production, 0) == (6825ULL << 17) + (13ULL << 20) + 832 * 64,
          "packed Clock plan must include physical positions and slab cursors");
    ::setenv("INFERNIX_RTX_PLE_PACK_CLOCK", "0", 1);
    check(q4::NgramVolume::host_bytes(production, 0) == (6825ULL << 17), "853.125 MiB way-major control");
    ::unsetenv("INFERNIX_RTX_PLE_CENSUS");
    check(!infernix::rtx_ple_census(), "census enabled by default");
    ::setenv("INFERNIX_RTX_PLE_CENSUS", "1", 1);
    check(infernix::rtx_ple_census(), "census could not be enabled");
    ::unsetenv("INFERNIX_RTX_PLE_CENSUS");
    set_cache_env("640");
    check(q4::NgramVolume::host_bytes(production, 0) == (2625ULL << 18), "656.25 MiB compact Clock");
    set_cache_env("1024");
    check(q4::NgramVolume::cache_bytes(production, 0) == (1024ULL << 20), "full 1024 MiB Clock payload");
    check(q4::NgramVolume::host_bytes(production, 0) == (1050ULL << 20), "Clock tags, hands and references");
    set_cache_env("768");
    check(q4::NgramVolume::host_bytes(production, 0) == (1575ULL << 19), "payload, tags, references and hands");
    check(q4::NgramVolume::cache_bytes(production, 0) == (768ULL << 20), "full 768 MiB Clock payload");
    set_cache_env("0");
    check(q4::NgramVolume::host_bytes(production, 0) == 0, "disabled cache charged metadata");
    ::unsetenv("INFERNIX_RTX_PLE_PACK_CLOCK");
    check(q4::NgramVolume::cache_bytes(small, 0) == 0, "INFERNIX_SSD_PLE_CACHE_MIB=0 keeps no cache");
    set_cache_env(nullptr);
    check(q4::NgramVolume::cache_bytes(small, 0) == (infernix::kSsdPleCacheDefaultMib << 20),
          "the entire default budget is used");
    for (const char* mib : {"1", "3", "5", "100", "256", "300", "1000", "2048"}) {
        set_cache_env(mib);
        const std::uint64_t budget = std::strtoull(mib, nullptr, 10) << 20;
        for (const auto& table : {small, wide}) {
            const std::uint64_t bytes = q4::NgramVolume::cache_bytes(table, 0);
            check(bytes <= budget, std::string("the hot cache never exceeds INFERNIX_SSD_PLE_CACHE_MIB=") + mib +
                                       " (row bytes " + std::to_string(table.row_bytes) + ")");
            check(bytes == 0 || bytes * 2 > budget,
                  std::string("the hot cache uses more than half of INFERNIX_SSD_PLE_CACHE_MIB=") + mib);
        }
    }
    set_cache_env("128");
    check(q4::NgramVolume::cache_bytes(wide, 0) == 0, "a budget below the minimum cache keeps no cache");
    set_cache_env("256");
    check(q4::NgramVolume::cache_bytes(wide, 0) == (256ULL << 20), "a budget of the minimum cache keeps it");
    set_cache_env(nullptr);
}

void test_uncached(const std::filesystem::path& path, const q4::NgramTableConfig& table) {
    set_cache_env("0");
    q4::NgramVolume volume(path, table);
    check(volume.cache_slot_count() == 0, "INFERNIX_SSD_PLE_CACHE_MIB=0: no row cache");
    std::mt19937 rng(20261226);
    std::vector<std::uint32_t> rows(300);
    for (auto& r : rows) { r = static_cast<std::uint32_t>(rng() % kRows); }
    auto before = volume.counters();
    check(rows_match(rows, read(volume, rows)), "uncached rows equal the oracle");
    check(volume.counters().reads - before.reads == distinct_blocks(rows), "uncached: one read per distinct block");
    before = volume.counters();
    check(rows_match(rows, read(volume, rows)), "uncached rows equal the oracle again");
    check(volume.counters().reads - before.reads == distinct_blocks(rows) && volume.counters().hits == before.hits,
          "uncached: a repeated call reads its blocks again");
    check(!volume.cached(rows), "uncached: cached() is false for rows");
    check(volume.cached(std::vector<std::uint32_t>{}), "uncached: cached() is true for no rows");
    for (unsigned count : {7, 8, 16, 31, 63, 64}) {
        std::vector<std::uint32_t> burst;
        for (unsigned j = 0; j < count; ++j) {
            burst.push_back((count - j) * kRowsPerBlock + 5);
            burst.push_back((count - j) * kRowsPerBlock + 7);
            burst.push_back(burst.back());
        }
        before = volume.counters();
        check(rows_match(burst, read(volume, burst, q4::PleAccess::Decode)), "parallel decode scatter order");
        check(volume.counters().reads - before.reads == count, "reader fanout read a block twice");
    }
    const std::vector<std::uint32_t> shared = {5, 5, 5, 6, kRowsPerBlock + 1, kRowsPerBlock + 1};
    before = volume.counters();
    check(rows_match(shared, read(volume, shared)), "uncached duplicates equal the oracle");
    check(volume.read_traffic(0, 2).reads == 1 && volume.read_traffic(2, 4).reads == 1 &&
          !volume.read_traffic(2, 4).hits, "shared blocks charged to first lane, no invented hits");
    check(volume.counters().reads - before.reads == 2, "uncached duplicates coalesce into one read per block");
    check(throws<std::out_of_range>([&] { (void)read(volume, {static_cast<std::uint32_t>(kRows)}); }),
          "uncached: a row past the table throws out_of_range");
    set_cache_env(nullptr);
}

void test_overlapping_anchors(const std::filesystem::path& path, const q4::NgramTableConfig& table) {
    q4::detail::PleReader reader;
    for (bool cached : {false, true}) {
        set_cache_env(cached ? "8" : "0");
        q4::NgramVolume volume(path, table);
        // Both sides of the parallel issue cutoff, an anchor-only round,
        // duplicate IDs and a selected peer using another row of the same block.
        unsigned base = 0;
        for (unsigned late : {0, 7, 63, 64, 129}) {
            base += 256;
            std::vector<std::uint32_t> anchors;
            for (unsigned j = 0; j < 32; ++j) { anchors.push_back((base + j) * kRowsPerBlock + 1); }
            if (late == 7) { anchors[31] = anchors[0]; }
            std::vector<std::uint32_t> rows{anchors[0] + 1, anchors[0] + 1};
            for (unsigned j = 0; j < late; ++j) { rows.push_back((base + 32 + j) * kRowsPerBlock + 3); }
            rows.insert(rows.end(), anchors.rbegin(), anchors.rend());
            q4::NgramVolume::AnchorRead early;
            const auto before = volume.counters();
            volume.start_anchors(early, reader, anchors, {2});
            check(early.blocks() == distinct_blocks(anchors), "anchor block deduplication");
            std::vector<std::byte> out(rows.size() * kRowBytes);
            volume.read_rows(rows, out, q4::PleAccess::Decode, {2}, &early);
            const auto after = volume.counters();
            check(rows_match(rows, out), "overlap reordered or corrupted selected rows");
            check(after.reads - before.reads == distinct_blocks(rows) &&
                  after.anchor_reads - before.anchor_reads == early.blocks() &&
                  after.rows - before.rows == rows.size() && after.hits == before.hits,
                  "overlap duplicated a block or invented a host hit");
            check(early.consumed(0, 2) == 1 && early.consumed(2, rows.size() - 2) == early.blocks() - 1,
                  "shared early block was not charged to first physical consumer");
            if (cached) {
                volume.start_anchors(early, reader, anchors, {2});
                check(early.blocks() == 0, "host hits caused a new anchor read");
                volume.read_rows(rows, out, q4::PleAccess::Decode, {2}, &early);
                check(rows_match(rows, out) && volume.counters().reads == after.reads, "overlap lost Clock fills");
            }
        }
        const std::vector<std::uint32_t> cold{77, 78, 79};
        {
            q4::NgramVolume::AnchorRead aborted;
            volume.start_anchors(aborted, reader, cold, {2});
            check(throws<std::logic_error>([&] { volume.start_anchors(aborted, reader, cold, {2}); }),
                  "second submission reused an occupied ring");
        }
        check(!volume.cached(cold) && rows_match(cold, read(volume, cold)), "aborted read published stale cache state");
    }
    set_cache_env(nullptr);
}

void test_cross_round(const std::filesystem::path& path, const q4::NgramTableConfig& table) {
    using Mode = q4::NgramVolume::AnchorMode;
    for (bool cached : {false, true}) {
        set_cache_env(cached ? "8" : "0");
        q4::NgramVolume volume(path, table);
        q4::detail::PleReader reader;
        q4::NgramVolume::AnchorRead pending;
        const std::vector<std::uint32_t> next{1, 1, 33, 2, 65};
        check(throws<std::logic_error>([&] { volume.start_anchors(pending, reader, next, {2}, Mode::Ahead); }),
              "hint borrowed a shared ring");
        volume.reserve_anchors(pending);
        volume.start_anchors(pending, reader, next, {2}, Mode::Ahead);
        check(pending.blocks() == 3 && pending.consumed(0, 3) == 2 && pending.consumed(3, 2) == 1,
              "hint submission attribution");
        const std::vector<std::uint32_t> other{4000, 4001, 8000};
        check(rows_match(other, read(volume, other, q4::PleAccess::Scan)) && !volume.cached(next),
              "interleaved scan saw a hint or corrupted its ring");
        std::vector<std::uint32_t> rows{66, 34, 3};
        std::vector<std::byte> out(rows.size() * kRowBytes);
        check(throws<std::logic_error>([&] { volume.read_rows(rows, out, q4::PleAccess::Decode, {2}, &pending); }),
              "unvalidated hint bypassed recheck");
        const auto before = volume.counters();
        volume.start_anchors(pending, reader, rows, {2});
        check(pending.reused(), "lane permutation or row within a block defeated reuse");
        volume.read_rows(rows, out, q4::PleAccess::Decode, {2}, &pending);
        check(rows_match(rows, out) && volume.counters().ahead_used == 3 && volume.counters().ahead_issued == 3 &&
              volume.counters().reads - before.reads == 3 && volume.counters().hits == before.hits,
              "hint bytes, duplicate submission or false host credit");
        // Partial cancellation, and then a host fill while the hint is outstanding.
        volume.start_anchors(pending, reader, next, {2}, Mode::Ahead);
        rows = {1, 33};
        volume.start_anchors(pending, reader, rows, {2});
        check(!pending.reused() && pending.blocks() == 2, "stale pair after partial cancellation");
        out.resize(rows.size() * kRowBytes);
        volume.read_rows(rows, out, q4::PleAccess::Decode, {2}, &pending);
        check(rows_match(rows, out), "partial cancellation bytes");
        rows = {17000, 17500};
        volume.start_anchors(pending, reader, rows, {2}, Mode::Ahead);
        check(rows_match(rows, read(volume, rows)), "intervening demand bytes");
        volume.start_anchors(pending, reader, rows, {2});
        check(pending.reused() == !cached && pending.blocks() == (cached ? 0U : 2U), "stale Clock recheck");
        volume.read_rows(rows, out, q4::PleAccess::Decode, {2}, &pending);
        check(rows_match(rows, out), "intervening demand corrupted hint");
        volume.start_anchors(pending, reader, next, {2}, Mode::Ahead);
        pending.clear();
        check(!pending.blocks() && !pending.reused(), "idle release left hint live");
        volume.start_anchors(pending, reader, next, {2}, Mode::Ahead); // destructor drains
    }
    set_cache_env(nullptr);
}

void test_lead(const std::filesystem::path& path, const q4::NgramTableConfig& table) {
    using Mode = q4::NgramVolume::AnchorMode;
    ::setenv("INFERNIX_RTX_PLE_AIO_STALL_US", "100000000", 1);
    ::setenv("INFERNIX_RTX_PLE_WARM", "1", 1);
    {
        set_cache_env("0");
        q4::NgramVolume volume(path, table);
        volume.join_metadata();
        for (unsigned n : {15, 16, 23, 24, 32, 33, 49, 63, 64}) {
            std::vector<std::uint32_t> rows;
            for (unsigned j = 0; j < n; ++j) { rows.push_back(j * kRowsPerBlock); }
            const auto prior = volume.counters();
            check(rows_match(rows, read(volume, rows, q4::PleAccess::Decode)) &&
                  volume.counters().split_aio - prior.split_aio == (n >= 16 && n < 24 ? n : 0) &&
                  volume.counters().pread_reads - prior.pread_reads == (n >= 24 ? n : 0),
                  "split control must respect admission and burst boundaries");
        }
    }
    ::setenv("INFERNIX_RTX_PLE_WARM", "0", 1);
    // Cold automatic readers and the explicit lead override use the pool.
    for (bool proactive : {true, false}) {
        ::setenv("INFERNIX_RTX_PLE_LEAD_POOL", proactive ? "1" : "0", 1);
        for (const char* mode : {"", "0", "8"}) {
            ::setenv("INFERNIX_RTX_PLE_PREAD_THREADS", mode, 1);
            for (auto cache : {"0", "8"}) {
                set_cache_env(cache);
                q4::NgramVolume volume(path, table);
                q4::detail::PleReader anchor_reader, lead_reader;
                q4::NgramVolume::AnchorRead anchor, lead;
                volume.reserve_lead(lead);
                std::vector<std::uint32_t> rows{2, 1, 68, 34, 37, 2};
                volume.start_anchors(anchor, anchor_reader, {rows.data(), 2}, {1});
                volume.start_anchors(lead, lead_reader, {rows.data() + 2, 4}, {1}, Mode::Lead, &anchor);
                check(lead.blocks() == 2, "wrong offset match or anchor duplicate");
                for (unsigned j = 0; j < 31; ++j) { rows.push_back(1000 + j * 32); }
                std::vector<std::byte> out(rows.size() * kRowBytes);
                volume.read_rows(rows, out, q4::PleAccess::Decode, {1}, &anchor, &lead);
                const auto stats = volume.counters();
                const bool pool = *mode != '0';
                check(rows_match(rows, out) && stats.lead_reads == 2 && stats.anchor_reads == 1 &&
                      stats.reads == 34 && stats.split_aio == 0 &&
                      stats.pread_reads == (pool ? 34U : 0U), "three-group reassembly, split AIO or accounting");
            }
        }
    }
    ::unsetenv("INFERNIX_RTX_PLE_LEAD_POOL");
    ::unsetenv("INFERNIX_RTX_PLE_AIO_STALL_US");
    ::unsetenv("INFERNIX_RTX_PLE_PREAD_THREADS");
    set_cache_env(nullptr);
}

void test_candidate() {
    q4::NgramHash hash({.vocab_size = 10000, .eos_token_id = 1, .ngram_size = 3,
                        .heads_per_ngram = 8, .ngram_vocab_size_base = 16000}, 0);
    q4::detail::PleCandidate hint;
    q4::detail::PleDirectory dir;
    dir.initialize(4096, 16);
    const std::array<std::int32_t, 3> key{57, 73, 99};
    std::array<std::uint32_t, 16> rows, expected;
    // The full key, not just the predicted token, has to agree. Even a
    // matching guess must use today's GPU coverage and can be consumed once.
    for (int changed : {-1, 0, 1, 2}) {
        auto actual = key;
        if (changed >= 0) { actual[changed] = 1; }
        q4::NgramVolume::Counters lane;
        hint.plan(hash, key, .75f, .5f, lane);
        hash.row_ids(actual, 1, expected.data());
        const auto n = hint.confirm(hash, dir, std::span(actual).first(2), actual[2], 1, rows, lane);
        check(n == 16 && rows == expected && lane.candidate_matches == (changed < 0) &&
              lane.candidate_plans == 1 && !lane.candidate_errors, "confirmed trigram or EOS mismatch");
        hint.confirm(hash, dir, std::span(key).first(2), key[2], 1, rows, lane);
        check(lane.candidate_matches == (changed < 0), "consumed the same prediction twice");
    }
    q4::NgramVolume::Counters lane;
    hint.plan(hash, key, .74f, 1.f, lane);
    hint.plan(hash, key, 1.f, .49f, lane);
    hint.plan(hash, key, 1.f, std::numeric_limits<float>::quiet_NaN(), lane);
    check(!lane.candidate_plans, "low confidence entered the planner");
    auto bad = key;
    bad[2] = -1;
    hint.plan(hash, bad, 1.f, 1.f, lane);
    hash.row_ids(key, 1, expected.data());
    check(hint.confirm(hash, dir, std::span(key).first(2), key[2], 1, rows, lane) == 16 &&
          rows == expected && lane.candidate_errors == 1 && !lane.candidate_matches,
          "invalid prediction contaminated a valid demand");
    lane.candidate_plans = 4;
    lane.guarded = 7;
    hint.plan(hash, key, 1.f, 1.f, lane);
    check(lane.candidate_plans == 4, "unproductive prediction did not back off");
    ++lane.guarded;
    hint.plan(hash, key, 1.f, 1.f, lane);
    check(lane.candidate_plans == 5, "missing candidate recovery probe");
}

void test_lookahead(const std::filesystem::path& path, const q4::NgramTableConfig& table) {
    using namespace std::chrono_literals;
    set_cache_env("8");
    q4::NgramVolume volume(path, table);
    q4::NgramHash hash({.vocab_size = 10000, .eos_token_id = 1, .ngram_size = 3,
                        .heads_per_ngram = 8, .ngram_vocab_size_base = 16000}, 0);
    constexpr std::size_t columns = 243;
    std::vector<std::int32_t> window(columns + 2);
    for (unsigned j = 0; j < window.size(); ++j) { window[j] = j % 19 ? 11 + (j * 337) % 5003 : 1; }
    std::vector<std::uint32_t> rows(columns * hash.heads()), ids;
    hash.row_ids(window, columns, rows.data());
    q4::detail::PleDirectory dir;
    dir.initialize(4096, rows.size(), table.rows);
    std::array<infernix::ops::PleRowTransfer, 1> cmd{};
    q4::detail::PleCandidate hint;
    q4::NgramVolume::Counters lane;
    hint.plan(hash, std::span<const std::int32_t, 3>(window.data(), 3), 1.f, 1.f, lane);
    dir.prepare({&rows[0], 1}, cmd);
    dir.finish(true);
    dir.prepare({&rows[1], 1}, cmd);
    std::array<std::uint32_t, 16> leading;
    const auto n = hint.confirm(hash, dir, {window.data(), 2}, window[2], 1, leading, lane);
    check(lane.candidate_matches == 1 && !volume.counters().reads && !volume.aio_stats().calls,
          "CPU-only candidate performed storage work");
    check(n == 14 && std::equal(leading.begin(), leading.begin() + n, rows.begin() + 2),
          "first draft ignored committed or pending device coverage");
    check(dir.covers(rows[0]) && dir.covers(rows[1]) && !dir.contains(rows[1]), "writer became a hit");
    std::vector<std::byte> scratch;
    q4::detail::warm_ple_window(hash, window, columns, dir, volume, ids, scratch, lane, 0ns);
    check(!lane.warm_reads && !lane.warm_errors, "expired prefetch issued work");
    q4::detail::warm_ple_window(hash, window, columns, dir, volume, ids, scratch, lane, 30s);
    const auto covered = [&](auto r) { return r == rows[0] || r == rows[1]; };
    auto cold = rows;
    cold.erase(std::remove_if(cold.begin(), cold.end(), covered), cold.end());
    check(lane.warm_reads == distinct_blocks(cold) && !lane.warm_errors, "lookahead read duplicate or GPU blocks");
    check(!volume.cached({rows.data(), 1}) && !volume.cached({rows.data() + 1, 1}), "lookahead read covered rows");
    check(dir.first_touches(0, 1) == 1, "lookahead changed the census");
    dir.finish(false);
    check(!dir.contains(rows[1]), "aborted writer published after warming");
    const auto before = volume.counters().reads;
    check(rows_match(cold, read(volume, cold)) && volume.counters().reads == before,
          "warm demand did not return every represented byte from Clock");
    check(rows_match(rows, read(volume, rows)), "aborted writer not recoverable by demand");
    q4::detail::warm_ple_window(hash, {}, columns, dir, volume, ids, scratch, lane, 1s);
    check(lane.warm_errors == 1 && rows_match(rows, read(volume, rows)), "hint error affected ordinary demand");
    set_cache_env(nullptr);
}

void test_metadata(const std::filesystem::path& path, const q4::NgramTableConfig& table) {
    set_cache_env("8");
    ::unsetenv("INFERNIX_RTX_PLE_WARM");
    ::setenv("INFERNIX_RTX_PLE_PREAD_THREADS", "0", 1);
#ifdef ASTRA_WRAP_PREAD
    depth::hold_warm = true;
#endif
    q4::NgramVolume opened(path, table);
    auto volume = std::move(opened);
#ifdef ASTRA_WRAP_PREAD
    {
        std::unique_lock lock(depth::mutex);
        const auto all = depth::cv.wait_for(lock, std::chrono::seconds(3), [] { return depth::strides.size() == 8; });
        check(all && !depth::timed_out && !volume.metadata_stats().ns, "open waited for the metadata pass");
        depth::hold_warm = false;
        depth::cv.notify_all();
        for (off_t i = 0; i < 8; ++i) {
            check(depth::strides.contains(4096 + i * 4194304), "wrong metadata offset or missing worker");
        }
    }
#endif
    volume.join_metadata();
    const auto warm = volume.metadata_stats();
    const std::vector<std::uint32_t> rows{0, 1, kRows - 1};
    check(warm.reads == 8 && warm.ns && !warm.errors && !volume.counters().reads && !volume.cached(rows),
          "metadata warming polluted the Clock or demand counters");
    check(rows_match(rows, read(volume, rows)) && volume.counters().reads == 2, "wrong demand after warming");
    ::unsetenv("INFERNIX_RTX_PLE_PREAD_THREADS");
#ifdef ASTRA_WRAP_PREAD
    depth::fail_first_page = true;
    q4::NgramVolume failed(path, table);
    failed.join_metadata();
    failed.finish_startup();
    check(failed.metadata_stats().errors == 1 && failed.metadata_stats().ns &&
          failed.aio_stats().reason == q4::PleIssuePolicy::Reason::Startup &&
          rows_match(rows, read(failed, rows, q4::PleAccess::Decode)) && failed.counters().pread_reads == 2,
          "failed metadata walk did not leave cold demand on the pool");
#endif
    ::setenv("INFERNIX_RTX_PLE_WARM", "0", 1);
    q4::NgramVolume off(path, table);
    off.join_metadata();
    check(!off.metadata_stats().ns && !off.metadata_stats().reads, "disabled warm read the volume");
    set_cache_env(nullptr);
}

void test_hybrid(const std::filesystem::path& path, const q4::NgramTableConfig& table) {
    using Policy = q4::PleIssuePolicy;
    using Path = Policy::Path;
    using Volume = q4::NgramVolume;
    using namespace std::chrono_literals;
    const auto t = Policy::Time{} + 1s;
    for (const auto mode : {Policy::Mode::Hybrid, Policy::Mode::Split}) {
        Policy sizes(mode);
        for (unsigned n = 0; n <= 65; ++n) {
            for (bool warm : {false, true}) {
                Policy::Batch batch(sizes, n, warm, t);
                const auto expected = !n ? Path::Aio : warm && n < 24 ? Path::MonitoredAio : Path::Pread;
                check(batch.path() == expected, "warm and cold size boundary");
                batch.finish(t + 1ns);
            }
        }
        check(sizes.stats(t).calls == 23 && sizes.stats(t).blocks == 276, "wrong monitored volume");
        auto settings = Policy::defaults;
        settings.rounds = 0; // isolate wall-clock expiry under unbounded foreground churn
        Policy policy(mode, 24, 2000, settings);
        const auto issue = [&](unsigned n, Policy::Time start, auto duration, Path expected) {
            Policy::Batch group(policy, n, true, start);
            check(group.path() == expected, "wrong route during stall and recovery");
            group.finish(start + duration);
        };
        issue(2, t, 2080000ns, Path::MonitoredAio);
        issue(16, t + 3ms, 2640001ns, Path::MonitoredAio);
        const auto end = t + 3ms + 2640001ns;
        const auto deadline = end + 10s;
        const auto stats = policy.stats(end);
        check(stats.reason == Policy::Reason::Cooldown && stats.stalls == 1 &&
              stats.blocks == 18 && stats.calls == 2, "threshold equality or spike miscounted");
        for (int i = 0; i < 8192; ++i) {
            issue(1 + i % 65, end + i * 1us, 1ns, Path::Pread);
        }
        issue(1, deadline - 1ns, 1ns, Path::Pread);
        issue(24, deadline, 1s, Path::Pread);
        check(policy.stats(deadline).resumes == 0 && policy.stats(deadline).cooled > 0,
              "burst claimed recovery or cooldown was bypassed");
        issue(1, deadline + 1s, 2040001ns, Path::MonitoredAio);
        const auto again = deadline + 1s + 2040001ns + 20s;
        issue(1, again - 1ns, 1ns, Path::Pread);
        issue(23, again, 1ns, Path::MonitoredAio);
        const auto recovered = policy.stats(again + 1ns);
        check(recovered.calls == 4 && recovered.stalls == 2 && recovered.resumes == 2 &&
              recovered.reason == Policy::Reason::None, "cooldown failed to rearm or release at equality");
        Policy::Batch owner(policy, 1, true, again + 2ns);
        Policy::Batch contender(policy, 1, true, again + 3ns);
        check(owner.path() == Path::MonitoredAio && contender.path() == Path::Pread,
              "concurrent groups shared the AIO permit");
        owner.finish(again + 4ns);
        issue(1, again + 5ns, 1ns, Path::Pread);
        contender.finish(again + 7ns);
        issue(1, again + 8ns, 1ns, Path::MonitoredAio);
        check(policy.stats(again + 9ns).busy == 2, "lost active pool group");
        policy.disable(Policy::Reason::Startup);
        issue(1, again + 1h, 1ns, Path::Pread);
        check(policy.stats(again + 1h).reason == Policy::Reason::Startup, "incomplete startup aged out");
    }
    Policy tight(Policy::Mode::Hybrid, 24, 300);
    Policy::Batch first_group(tight, 2, true, t);
    first_group.finish(t + 380000ns);
    Policy::Batch second_group(tight, 16, true, t + 1ms);
    second_group.finish(t + 1ms + 940001ns);
    check(tight.stats(t + 2ms).stalls == 1 && tight.stats(t + 2ms).calls == 2, "custom threshold ignored");
    Policy failed(Policy::Mode::Hybrid);
    { Policy::Batch abandoned(failed, 1, true); }
    check(failed.stats().errors == 1 && failed.stats().calls == 0 &&
          failed.stats().reason == Policy::Reason::Cooldown, "failed AIO leaked a permit or credited a read");
    const auto later = Policy::Clock::now() + 11s;
    Policy::Batch retry(failed, 1, true, later);
    check(retry.path() == Path::MonitoredAio, "exception permanently closed AIO");
    retry.finish(later + 1ns);

    set_cache_env("8");
    ::unsetenv("INFERNIX_RTX_PLE_PREAD_THREADS");
    ::unsetenv("INFERNIX_RTX_PLE_HYBRID");
    ::unsetenv("INFERNIX_RTX_PLE_WARM");
    constexpr auto cutoff = "INFERNIX_RTX_PLE_POOL_MIN", base = "INFERNIX_RTX_PLE_AIO_STALL_US";
    for (const char* bad : {"1", "25", "65", "x"}) {
        ::setenv(cutoff, bad, 1);
        check(throws<std::invalid_argument>([&] { Volume bad_open(path, table); }), "invalid pool cutoff");
    }
    ::unsetenv(cutoff);
    for (const char* key : {"INFERNIX_RTX_PLE_AIO_COOLDOWN_MS", "INFERNIX_RTX_PLE_AIO_COOLDOWN_ROUNDS",
                            "INFERNIX_RTX_PLE_LONG_POOL_FROM"}) {
        ::setenv(key, "2147483648", 1);
        check(throws<std::invalid_argument>([&] { Volume bad_open(path, table); }), "out-of-range PLE policy");
        ::unsetenv(key);
    }
    ::setenv(base, "49", 1);
    check(throws<std::invalid_argument>([&] { Volume bad_open(path, table); }), "invalid stall threshold");
    // Make route tests independent of filesystem latency. Exact threshold
    // and stall recovery were exercised with injected durations above.
    ::setenv(base, "100000000", 1);
#ifdef ASTRA_WRAP_PREAD
    depth::held_offset = 4096;
    depth::hold_warm = true;
#endif
    Volume volume(path, table);
#ifdef ASTRA_WRAP_PREAD
    const std::vector<std::uint32_t> cold{32, 64};
    check(rows_match(cold, read(volume, cold, q4::PleAccess::Decode)) && volume.counters().pread_reads == 2 &&
          !volume.metadata_stats().ns, "cold demand waited for metadata or bypassed pool");
    {
        std::lock_guard lock(depth::mutex);
        depth::hold_warm = false;
    }
    depth::cv.notify_all();
#endif
    volume.join_metadata();
#ifdef ASTRA_WRAP_PREAD
    depth::held_offset = 0;
    check(!depth::timed_out, "metadata hold expired");
#endif
    const auto prior = volume.counters();
    q4::detail::PleReader first, second;
    Volume::AnchorRead anchor, lead;
    ::setenv("INFERNIX_RTX_PLE_LEAD_POOL", "0", 1);
    volume.reserve_lead(lead);
    ::unsetenv("INFERNIX_RTX_PLE_LEAD_POOL");
    std::vector<std::uint32_t> rows;
    for (unsigned b = 0; b < 67; ++b) {
        rows.push_back((100 + b) * kRowsPerBlock);
        rows.push_back(rows.back() + 1);
    }
    volume.start_anchors(anchor, first, std::span(rows).first(4), {1});
    volume.start_anchors(lead, second, std::span(rows).first(8), {1}, Volume::AnchorMode::Lead, &anchor);
    Volume::Admission ticket;
    std::vector<std::byte> out(rows.size() * kRowBytes);
    volume.read_rows(rows, out, q4::PleAccess::Decode, {1}, &anchor, &lead, &ticket);
    const auto aio = volume.aio_stats();
    check(rows_match(rows, out) && lead.blocks() == 2 && volume.counters().reads - prior.reads == 67 &&
          volume.counters().pread_reads - prior.pread_reads + aio.blocks == 67 && !volume.counters().split_aio &&
          aio.calls <= 1 && aio.blocks == 2 * aio.calls && !aio.stalls, "lead or 63-block tail entered AIO");
    check(ticket.pending() && !volume.cached(rows), "gather published Clock before gate");
    const auto before = volume.counters().read_ns;
    const auto ns = volume.admit(ticket);
    check(!ticket.pending() && volume.admit(ticket) == 0 && volume.cached(rows) &&
          volume.counters().admit_rows == rows.size() && volume.counters().admit_ns == ns &&
          volume.counters().read_ns == before + ns, "deferred cost or duplicate admission");
    volume.read_rows(rows, out, q4::PleAccess::Decode, {1}, nullptr, nullptr, &ticket);
    check(!ticket.pending() && rows_match(rows, out) && volume.aio_stats().calls == aio.calls, "hot rows reissued");
    const auto before_burst = volume.counters().pread_reads;
    rows.resize(64);
    for (unsigned i = 0; i < rows.size(); ++i) { rows[i] = (200 + i) * kRowsPerBlock; }
    check(rows_match(rows, read(volume, rows, q4::PleAccess::Decode)) && volume.counters().pread_reads - before_burst == 64,
          "64 distinct cold blocks did not reach pool");
    ::setenv(cutoff, "3", 1);
    Volume tuned(path, table);
    tuned.join_metadata();
    check(rows_match({0, 32}, read(tuned, {0, 32}, q4::PleAccess::Decode)) &&
          rows_match({64, 96, 128}, read(tuned, {64, 96, 128}, q4::PleAccess::Decode)) &&
          tuned.aio_stats().blocks == 2 && tuned.counters().pread_reads == 3, "custom cutoff ignored");
    ::unsetenv(cutoff);
    ::unsetenv(base);
    ::setenv("INFERNIX_RTX_PLE_WARM", "0", 1);
    set_cache_env(nullptr);
}

void test_warm_routes(const std::filesystem::path& path, const q4::NgramTableConfig& table) {
    using Volume = q4::NgramVolume;
    using Access = q4::PleAccess;
    using Mode = Volume::AnchorMode;
    set_cache_env("0");
    ::unsetenv("INFERNIX_RTX_PLE_WARM");
    ::setenv("INFERNIX_RTX_PLE_HOST_PROTECT", "0", 1);
    ::setenv("INFERNIX_RTX_PLE_AIO_STALL_US", "100000000", 1);
    Volume volume(path, table);
    volume.join_metadata();
    volume.finish_startup();
    check(volume.probe_reads(8).reads == 8 && volume.aio_stats().calls == 0 &&
          !volume.counters().reads, "startup probe was charged as decode");
    const auto gather = [&](unsigned blocks, Access access, unsigned lanes, bool aio) {
        std::vector<std::uint32_t> rows;
        for (unsigned j = 0; j < blocks; ++j) {
            rows.push_back((100 + j) * kRowsPerBlock);
            rows.push_back(rows.back() + 1);
        }
        const auto before = volume.aio_stats();
        const auto pooled = volume.counters().pread_reads;
        check(rows_match(rows, read(volume, rows, access, lanes)), "coalesced route permuted rows");
        const auto after = volume.aio_stats();
        check(after.calls - before.calls == unsigned(aio) && after.blocks - before.blocks == (aio ? blocks : 0) &&
              volume.counters().pread_reads - pooled == (aio ? 0 : blocks) && !after.errors && !after.stalls,
              "wrong reader for access, original lanes or distinct block count");
    };
    for (unsigned n : {1, 16, 23, 24, 32, 63, 64}) {
        gather(n, Access::Decode, 1, n < 24);
        gather(n, Access::Decode, 2, false);
        gather(n, Access::Scan, 1, false);
        gather(n, Access::Ordinary, 1, false);
    }
    const std::vector<std::uint32_t> rows{0, 1};
    std::vector<std::byte> out(rows.size() * kRowBytes);
    q4::detail::PleReader reader;
    Volume::AnchorRead anchor;
    volume.reserve_anchors(anchor);
    for (unsigned lanes : {1, 2}) {
        const auto before = volume.aio_stats();
        volume.start_anchors(anchor, reader, rows, {lanes}, Mode::Ahead);
        volume.start_anchors(anchor, reader, rows, {lanes});
        volume.read_rows(rows, out, Access::Decode, {lanes}, &anchor);
        check(rows_match(rows, out) && anchor.reused() &&
              volume.aio_stats().blocks - before.blocks == (lanes == 1 ? 1U : 0U),
              "thin paired anchor entered AIO or warm singleton lost eligibility");
    }
    const auto check_history = [&](Volume& v, unsigned history, bool pooled) {
        const auto before = v.aio_stats();
        const auto reads = v.counters().pread_reads;
        v.read_rows(rows, out, Access::Decode, {1, history});
        check(rows_match(rows, out), "history-dependent demand changed bytes");
        Volume::AnchorRead early;
        v.reserve_anchors(early);
        v.start_anchors(early, reader, rows, {1, history}, Mode::Ahead);
        v.start_anchors(early, reader, rows, {1, history});
        v.read_rows(rows, out, Access::Decode, {1, history}, &early);
        const auto after = v.aio_stats();
        check(rows_match(rows, out) && early.reused() && after.calls - before.calls == (pooled ? 0U : 2U) &&
              after.long_pool - before.long_pool == (pooled ? 2U : 0U) &&
              v.counters().pread_reads - reads == (pooled ? 2U : 0U), "history cutoff or retained anchor");
    };
    check_history(volume, 65535, false);
    check_history(volume, 65536, true);
    check_history(volume, 100000, true);
    check_history(volume, 1, false);
    {
        ::setenv("INFERNIX_RTX_PLE_LONG_POOL_FROM", "0", 1);
        Volume unbounded(path, table);
        ::unsetenv("INFERNIX_RTX_PLE_LONG_POOL_FROM");
        unbounded.finish_startup();
        check_history(unbounded, 100000, false);
    }
#ifdef ASTRA_WRAP_PREAD
    // Keep a real pool worker inside pread. A separate single-lane miss
    // must use another worker and complete before the lead can be released.
    Volume::AnchorRead lead;
    volume.reserve_lead(lead);
    {
        std::lock_guard lock(depth::mutex);
        depth::strides.clear();
        depth::held_offset = table.header_bytes;
        depth::hold_warm = true;
    }
    const auto busy = volume.aio_stats().busy;
    volume.start_anchors(lead, reader, rows, {1}, Mode::Lead);
    {
        std::unique_lock lock(depth::mutex);
        check(depth::cv.wait_for(lock, std::chrono::seconds(3), [] { return depth::strides.size() == 1; }),
              "lead did not reach pool");
    }
    gather(1, Access::Decode, 1, false);
    {
        std::lock_guard lock(depth::mutex);
        check(!depth::timed_out && volume.aio_stats().busy == busy + 1, "contender waited or bypassed pool");
        depth::hold_warm = false;
    }
    depth::cv.notify_all();
    volume.read_rows(rows, out, Access::Decode, {1}, nullptr, &lead);
    depth::held_offset = 0;
    check(rows_match(rows, out), "overlapping lead failed to join");
    gather(1, Access::Decode, 1, true);
#endif
    ::unsetenv("INFERNIX_RTX_PLE_HOST_PROTECT");
    ::unsetenv("INFERNIX_RTX_PLE_AIO_STALL_US");
    ::setenv("INFERNIX_RTX_PLE_WARM", "0", 1);
    set_cache_env(nullptr);
}

// A retained warm anchor may run before the lead. Once the full demand is
// known, a single leftover block from a wide gather still belongs to the pool.
void test_warm_hybrid_lead(const std::filesystem::path& path, const q4::NgramTableConfig& table) {
    using Volume = q4::NgramVolume;
    using Mode = Volume::AnchorMode;
    using Reason = q4::PleIssuePolicy::Reason;
    set_cache_env("8");
    ::unsetenv("INFERNIX_RTX_PLE_PREAD_THREADS");
    ::unsetenv("INFERNIX_RTX_PLE_HYBRID");
    ::unsetenv("INFERNIX_RTX_PLE_LEAD_POOL");
    ::unsetenv("INFERNIX_RTX_PLE_WARM");
    ::setenv("INFERNIX_RTX_PLE_AIO_STALL_US", "100000000", 1);
    {
        Volume volume(path, table);
        q4::detail::PleReader first, second;
        Volume::AnchorRead anchor, lead;
        volume.reserve_anchors(anchor);
        volume.reserve_lead(lead);
        volume.join_metadata();
        volume.finish_startup();
        check(volume.aio_stats().reason == Reason::None && volume.metadata_stats().ns > 0 &&
              !volume.metadata_stats().errors, "warmed volume unexpectedly latched pool");
        std::vector<std::uint32_t> rows(32);
        for (unsigned j = 0; j < rows.size(); ++j) { rows[j] = (600 + j) * kRowsPerBlock; }
        const auto group = std::span(rows).first(16);
        volume.start_anchors(anchor, first, group, {1}, Mode::Ahead);
        volume.start_anchors(anchor, first, group, {1});
        volume.start_anchors(lead, second, std::span(rows).subspan(15, 16), {1}, Mode::Lead, &anchor);
        Volume::Admission ticket;
        std::vector<std::byte> out(rows.size() * kRowBytes);
        volume.read_rows(rows, out, q4::PleAccess::Decode, {1}, &anchor, &lead, &ticket);
        check(rows_match(rows, out) && anchor.reused() && lead.blocks() == 15 && ticket.pending(),
              "warm hybrid lead gather mismatch");
        (void)volume.admit(ticket);
        const auto aio = volume.aio_stats();
        check(aio.reason == Reason::None && aio.calls <= 1 && aio.blocks == 16 * aio.calls && !aio.stalls &&
              volume.counters().pread_reads + aio.blocks == 32, "lead or singleton burst tail bypassed pool");
        const auto before_burst = volume.counters().pread_reads;
        std::vector<std::uint32_t> burst(64);
        for (unsigned j = 0; j < burst.size(); ++j) { burst[j] = (800 + j) * kRowsPerBlock; }
        check(rows_match(burst, read(volume, burst, q4::PleAccess::Decode)) &&
              volume.counters().pread_reads - before_burst == 64,
              "64-block cold burst bypassed pool under warm hybrid");
    }
    // Disabled PLE_WARM + finish_startup() must conservatively latch Startup.
    ::setenv("INFERNIX_RTX_PLE_WARM", "0", 1);
    {
        Volume unwarmed(path, table);
        q4::NgramVolume::AnchorRead lead;
        unwarmed.reserve_lead(lead);
        unwarmed.finish_startup();
        const std::vector<std::uint32_t> rows{0, kRowsPerBlock};
        check(unwarmed.aio_stats().reason == Reason::Startup && rows_match(rows, read(unwarmed, rows, q4::PleAccess::Decode)) &&
              unwarmed.counters().pread_reads == 2 && unwarmed.aio_stats().calls == 0,
              "unwarmed volume entered AIO after finish_startup");
    }
    ::setenv("INFERNIX_RTX_PLE_WARM", "0", 1);
    ::unsetenv("INFERNIX_RTX_PLE_AIO_STALL_US");
    set_cache_env(nullptr);
}

// Explicit INFERNIX_RTX_PLE_LEAD_POOL=1 check across both old expiry
// boundaries using real file reads and alternate singleton and wider tails.
void test_lead_pool(const std::filesystem::path& path, const q4::NgramTableConfig& table) {
    using Volume = q4::NgramVolume;
    using Mode = Volume::AnchorMode;
    set_cache_env("8");
    ::setenv("INFERNIX_RTX_PLE_LEAD_POOL", "1", 1);
    Volume volume(path, table);
    q4::detail::PleReader first, second;
    Volume::AnchorRead anchor, lead;
    volume.reserve_anchors(anchor);
    volume.reserve_lead(lead);
    volume.finish_startup();
    std::uint64_t total = 0;
    constexpr unsigned rounds = 130;
    for (unsigned r = 0; r < rounds; ++r) {
        if (r == 64) { volume.clear_direct_io_buffers(); }
        std::vector<std::uint32_t> rows(r % 2 ? 47 : 32);
        for (unsigned j = 0; j < rows.size(); ++j) { rows[j] = (48 * r + j) * kRowsPerBlock; }
        const auto group = std::span(rows).first(16);
#ifdef ASTRA_WRAP_PREAD
        if (!r) {
            std::lock_guard lock(depth::mutex);
            depth::strides.clear();
            depth::hold_warm = true;
        }
#endif
        volume.start_anchors(anchor, first, group, {1}, Mode::Ahead);
#ifdef ASTRA_WRAP_PREAD
        if (!r) {
            // Hold all 16 preads. Planning and rejecting predictions
            // cannot acquire a reader, issue I/O or wait for these pages.
            std::unique_lock lock(depth::mutex);
            check(depth::cv.wait_for(lock, std::chrono::seconds(3), [] { return depth::strides.size() == 16; }),
                  "default lead pool did not issue 16 simultaneous reads");
            lock.unlock();
            test_candidate();
            lock.lock();
            check(!depth::timed_out && depth::strides.size() == 16, "candidate depended on a blocked reader");
            depth::hold_warm = false;
            depth::cv.notify_all();
        }
#endif
        volume.start_anchors(anchor, first, group, {1});
        volume.start_anchors(lead, second, std::span(rows).subspan(15, 16), {1}, Mode::Lead, &anchor);
        Volume::Admission ticket;
        std::vector<std::byte> out(rows.size() * kRowBytes);
        volume.read_rows(rows, out, q4::PleAccess::Decode, {1}, &anchor, &lead, &ticket);
        total += rows.size();
        check(rows_match(rows, out) && anchor.reused() && lead.blocks() == 15 &&
              ticket.pending() && !volume.cached(rows), "early admission or anchor/lead gather mismatch");
        (void)volume.admit(ticket);
        check(volume.cached(rows), "deferred Clock admission lost confirmed rows");
    }
    const auto stats = volume.counters();
    const auto aio = volume.aio_stats();
    check(stats.reads == total && stats.pread_reads == total && stats.ahead_used == rounds * 16 &&
          stats.lead_reads == rounds * 15 && !stats.split_aio && !aio.stalls && !aio.calls && !aio.blocks &&
          aio.reason == q4::PleIssuePolicy::Reason::Lead, "lead pool retried AIO or double-counted reads");
    ::unsetenv("INFERNIX_RTX_PLE_LEAD_POOL");
    set_cache_env(nullptr);
}

void test_admission(const std::filesystem::path& path, const q4::NgramTableConfig& table) {
    using Volume = q4::NgramVolume;
    constexpr auto defer = "INFERNIX_RTX_PLE_DEFER_ADMIT";
    for (bool enabled : {false, true}) {
        ::setenv(defer, enabled ? "1" : "0", 1);
        for (auto cache : {"8", "0"}) {
            set_cache_env(cache);
            Volume volume(path, table);
            Volume::Admission ticket;
            std::vector<std::uint32_t> rows(3072);
            for (unsigned i = 0; i < rows.size(); ++i) { rows[i] = i / 2 + 41; }
            std::vector<std::byte> out(rows.size() * kRowBytes);
            volume.read_rows(rows, out, q4::PleAccess::Scan, {1}, nullptr, nullptr, &ticket);
            const bool cached = *cache != '0';
            check(rows_match(rows, out) && ticket.pending() == (cached && enabled) &&
                  volume.cached(rows) == (cached && !enabled), "scan bytes or pre-gate visibility");
            const auto reads = volume.counters().reads;
            volume.admit(ticket);
            check(!volume.counters().admit_errors && rows_match(rows, read(volume, rows)) &&
                  volume.counters().reads == (cached ? reads : 2 * reads), "parallel fill lost a row");
        }
    }
    ::unsetenv(defer);
    set_cache_env("8");
    Volume volume(path, table);
    Volume::Admission ticket;
    const std::vector<std::uint32_t> rows{101, 555};
    std::vector<std::byte> out(rows.size() * kRowBytes);
    volume.read_rows(rows, out, q4::PleAccess::Decode, {1}, nullptr, nullptr, &ticket);
    check(ticket.pending(), "default deferred route absent");
    (void)read(volume, {808, 809, 810});
    std::fill(out.begin(), out.end(), std::byte{0xff});
    check(volume.admit(ticket) == 0 && volume.counters().admit_errors == 1 && !volume.cached(rows) &&
          rows_match(rows, read(volume, rows)), "stale ticket used another gather's miss indices");
    set_cache_env(nullptr);
}

// Alternate full prompt chunks through one hash worker pool, one directory
// and one SSD Clock. Check every source against the lane's own logical tokens,
// including EOS, shared prefixes, 64-token page edges and unequal final rows.
void test_long_pair(const std::filesystem::path& path, const q4::NgramTableConfig& table) {
    using namespace q4::detail;
    using infernix::ops::kPleCacheStagingBit;
    constexpr int heads = 16, chunk = 1536, slots = 1 << 18;
    set_cache_env("8");
    q4::NgramVolume volume(path, table);
    q4::NgramHash hash({.vocab_size = 10000, .eos_token_id = 1, .ngram_size = 3,
                        .heads_per_ngram = 8, .ngram_vocab_size_base = 16000}, 0);
    PleDirectory dir;
    dir.initialize(slots, chunk * heads, table.rows);
    std::vector<std::uint32_t> payload(slots, UINT32_MAX);
    std::array<std::vector<std::int32_t>, 2> history;
    for (int b = 0; b < 2; ++b) {
        auto& h = history[b];
        h = {1, 1};
        for (int p = 0; p < 75008; ++p) {
            const bool shared = p < 4096 || (p % 1024 < 7 && p < 72928);
            h.push_back(p % 4093 == 3 ? 1 : 7 + (p * 73) % 257 + (shared ? 0 : b * 4000));
        }
    }
    const auto run = [&](int start, int a, int b, bool flip, q4::PleAccess access) {
        const auto shape = VerifyShape::order(a, b);
        std::vector<std::uint32_t> ids(shape.columns() * heads);
        std::vector<std::uint32_t> expected;
        for (int row = 0; row < shape.batch(); ++row) {
            const auto& h = history[shape.row(row) ^ int(flip)];
            const auto count = shape.size(row);
            hash.row_ids(std::span(h).subspan(start, count + 2), count, ids.data() + row * shape.width * heads);
            for (int p = start; p < start + count; ++p) {
                const auto m = hash.multipliers();
                const auto bigram = h[p + 2] * m[0] ^ h[p + 1] * m[1];
                const auto trigram = bigram ^ (h[p + 1] == 1 ? 1 : h[p]) * m[2];
                for (int j = 0; j < heads; ++j) {
                    const auto code = j < 8 ? bigram : trigram;
                    expected.push_back(static_cast<std::uint32_t>(code % hash.sizes()[j] + hash.offsets()[j]));
                }
            }
        }
        check(ids == expected, "cross-lane or stale token in long-window hash");
        std::vector<infernix::ops::PleRowTransfer> commands(ids.size());
        dir.prepare(ids, commands, access);
        const auto misses = dir.misses();
        std::vector<std::byte> stage(misses.size() * kRowBytes);
        q4::NgramVolume::Admission ticket;
        volume.read_rows(misses, stage, access, {static_cast<std::size_t>(shape.batch())}, nullptr, nullptr, &ticket);
        // Consume in reverse CTA order, before host admission. A slot can
        // stand for its exact row ID once all bytes of its fill were checked.
        for (auto i = ids.size(); i-- > 0;) {
            const auto [source, fill] = commands[i];
            if (source & kPleCacheStagingBit) {
                const auto off = std::size_t(source & ~kPleCacheStagingBit) * kRowBytes;
                for (std::size_t k = 0; k < kRowBytes; ++k) {
                    if (stage.at(off + k) != std::byte(f(expected[i], k))) {
                        throw std::runtime_error("wrong long-pair staging byte");
                    }
                }
                if (fill != UINT32_MAX) { payload.at(fill) = expected[i]; }
            } else if (payload.at(source) != expected[i] || fill != UINT32_MAX) {
                throw std::runtime_error("wrong long-pair cached row");
            }
        }
        volume.admit(ticket);
        dir.finish(true);
    };
    int begin = 0;
    for (int end : {72929, 75000}) {
        while (begin < end) {
            const int count = std::min(chunk, end - begin);
            for (bool lane : {false, true}) { run(begin, count, 0, lane, q4::PleAccess::Scan); }
            begin += count;
        }
        for (int a = 2; a <= 8; ++a) {
            for (int b = 1; b <= 8; ++b) {
                for (bool flip : {false, true}) { run(end, a, b, flip, q4::PleAccess::Decode); }
            }
        }
    }
    check(!volume.counters().admit_errors && volume.counters().admit_rows && dir.hits(),
          "long pair did not exercise both staging and reuse");
    set_cache_env(nullptr);
}

void test_issue(const std::filesystem::path& path, const q4::NgramTableConfig& table) {
    constexpr auto name = "INFERNIX_RTX_PLE_PREAD_THREADS";
    for (auto bad : {"1", "7", "17", "-1", "8x"}) {
        ::setenv(name, bad, 1);
        check(throws<std::invalid_argument>([] { (void)q4::NgramVolume::pread_threads(); }),
              "invalid pread worker count accepted");
    }
    set_cache_env("8");
    for (unsigned n : {0, 8, 16}) {
        ::setenv(name, std::to_string(n).c_str(), 1);
        q4::NgramVolume volume(path, table);
        std::vector<std::uint32_t> rows;
        for (unsigned b = 0; b < 257; ++b) {
            rows.push_back(13 * b * kRowsPerBlock + 1);
            rows.push_back(rows.back() + 2);
        }
#ifdef ASTRA_WRAP_PREAD
        depth::arrived = 0;
        depth::target = n;
#endif
        check(rows_match(rows, read(volume, rows)), "worker gather lost or permuted a row");
#ifdef ASTRA_WRAP_PREAD
        check(depth::arrived == n, "forced pool could not sustain simultaneous pread calls");
#endif
        check(volume.counters().reads == 257 && volume.counters().pread_reads == (n ? 257 : 0),
              "forced path, coalescing or read accounting");
        check(volume.cached(rows), "successful read failed to publish");
#ifdef ASTRA_WRAP_PREAD
        if (n) {
            // Neither group can satisfy the rendezvous alone. Serialization
            // of the two submitters would expire the condition and fail.
            std::vector<std::uint32_t> batch;
            for (unsigned j = 0; j < n; ++j) { batch.push_back((5000 + j) * kRowsPerBlock); }
            std::vector<std::byte> out(batch.size() * kRowBytes);
            q4::detail::PleReader reader;
            q4::NgramVolume::AnchorRead early;
            depth::arrived = 0;
            depth::target = n;
            volume.start_anchors(early, reader, std::span(batch).first(n / 4), {1});
            volume.read_rows(batch, out, q4::PleAccess::Decode, {1}, &early);
            check(depth::arrived == n && rows_match(batch, out), "overlapping anchor and demand issue");
            check(volume.counters().pread_reads == 257 + n && volume.counters().anchor_reads == n / 4,
                  "overlap charged a block twice");
        }
#endif
    }
    ::unsetenv(name);
    set_cache_env(nullptr);
}

// Truncate only the synthetic file, after a complete successful walk. An
// actual short AIO must fail the gather, put the next miss on the pool, and
// leave both rows uncached. The injected-clock test covers the later retry.
void test_monitored_error(const std::filesystem::path& path, const q4::NgramTableConfig& table) {
    set_cache_env("8");
    ::unsetenv("INFERNIX_RTX_PLE_WARM");
    q4::NgramVolume volume(path, table);
    volume.join_metadata();
    volume.finish_startup();
    std::filesystem::resize_file(path, table.file_bytes - kBlockBytes);
    const std::vector<std::uint32_t> rows{13, kRows - 1};
    check(throws<std::runtime_error>([&] { (void)read(volume, rows, q4::PleAccess::Decode); }),
          "short monitored AIO did not propagate");
    const auto stats = volume.aio_stats();
    check(stats.errors == 1 && stats.reason == q4::PleIssuePolicy::Reason::Cooldown &&
          !stats.calls && !stats.stalls && !volume.cached({rows.data(), 1}) &&
          !volume.cached({rows.data() + 1, 1}), "failed AIO published rows or reported a successful group");
    check(rows_match({13}, read(volume, {13}, q4::PleAccess::Decode)) &&
          volume.counters().pread_reads == 1 && volume.aio_stats().cooled == 1,
          "failed AIO did not recover through the pool");
    std::filesystem::resize_file(path, table.file_bytes);
    ::setenv("INFERNIX_RTX_PLE_WARM", "0", 1);
    set_cache_env(nullptr);
}

// Run last. The short read must reach the consumer, without publishing any
// successfully landed late rows or poisoning the next call on the same ring.
void test_anchor_error(const std::filesystem::path& path, const q4::NgramTableConfig& table) {
    set_cache_env("8");
    q4::NgramVolume volume(path, table);
    q4::detail::PleReader reader;
    std::filesystem::resize_file(path, table.file_bytes - kBlockBytes);
    const std::vector<std::uint32_t> rows{1, kRows - 1};
    std::vector<std::byte> out(rows.size() * kRowBytes);
    q4::NgramVolume::AnchorRead early;
    volume.reserve_anchors(early);
    volume.start_anchors(early, reader, {rows.data() + 1, 1}, {1}, q4::NgramVolume::AnchorMode::Ahead);
    volume.start_anchors(early, reader, {rows.data() + 1, 1}, {1});
    check(early.reused(), "short hint was silently reissued");
    q4::NgramVolume::Admission ticket;
    check(throws<std::runtime_error>([&] {
        volume.read_rows(rows, out, q4::PleAccess::Decode, {1}, &early, nullptr, &ticket);
    }) && !ticket.pending(), "short early read lost or failed gather armed admission");
    check(!volume.cached({rows.data(), 1}), "failed join published late rows");
    volume.start_anchors(early, reader, {rows.data() + 1, 1}, {1}, q4::NgramVolume::AnchorMode::Lead);
    check(throws<std::runtime_error>([&] {
        volume.read_rows(rows, out, q4::PleAccess::Decode, {1}, nullptr, &early, &ticket);
    }) && !ticket.pending() && !volume.cached({rows.data(), 1}), "failed confirmed lead published or was ignored");
    const std::vector<std::uint32_t> good{1, 8, 77};
    volume.start_anchors(early, reader, {good.data(), 1}, {1});
    out.resize(good.size() * kRowBytes);
    volume.read_rows(good, out, q4::PleAccess::Decode, {1}, &early);
    check(rows_match(good, out), "fresh round after a failed anchor read");
    std::vector<std::uint32_t> trunc;
    for (unsigned j = 0; j < 31; ++j) { trunc.push_back((100 + j) * kRowsPerBlock); }
    trunc.push_back(kRows - 1);
    check(throws<std::runtime_error>([&] { (void)read(volume, trunc); }), "short demand read was lost");
    check(!volume.cached({trunc.data(), 1}), "failed demand published a successful shard");
    trunc.pop_back();
    check(rows_match(trunc, read(volume, trunc)), "pool not reusable after a failed shard");
    std::filesystem::resize_file(path, table.file_bytes);
    set_cache_env(nullptr);
}

// A CPU-only stress case for a delayed anchor. Both inputs are available
// back to back, without a synthetic delay or GPU. Time the entire reader
// round, including wakeups, scatter, Clock and the join. Keep both arms
// physically cold in Clock, with the same offsets in alternating order.
void anchor_samples(const std::filesystem::path& path, const q4::NgramTableConfig& table) {
    set_cache_env("32");
    const int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) { throw std::runtime_error("opening anchor input"); }
    const bool ready = ::fdatasync(fd) == 0 && ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) == 0;
    ::close(fd);
    if (!ready) { throw std::runtime_error("flushing anchor input"); }
    q4::NgramVolume base(path, table), split(path, table);
    q4::detail::PleReader selected, anchors;
    std::mt19937 rng(400061);
    std::set<unsigned> used;
    std::puts("anchors,late,pair,serial_ns,split_ns,join_ns");
    for (int pair = -4; pair < 48; ++pair) {
        for (auto [a, late] : {std::pair{4U, 8U}, {8U, 16U}, {16U, 32U}, {16U, 64U}, {32U, 96U}, {32U, 192U}}) {
            std::vector<std::uint32_t> rows;
            std::set<unsigned> blocks;
            while (rows.size() < a + late) {
                const auto row = rng() % kRows;
                if (!used.contains(row) && blocks.insert(row / kRowsPerBlock).second) {
                    used.insert(row);
                    rows.push_back(row);
                }
            }
            const auto heads = std::span(rows).first(a);
            std::vector<std::byte> out(rows.size() * kRowBytes);
            auto sample = [&](q4::NgramVolume& volume, bool overlap) {
                std::fill(out.begin(), out.end(), std::byte{0xa5});
                const auto before = volume.counters();
                std::exception_ptr error;
                q4::NgramVolume::AnchorRead early;
                q4::detail::PleReader::Round reads(selected);
                const auto start = std::chrono::steady_clock::now();
                if (overlap) {
                    volume.start_anchors(early, anchors, heads, {1});
                } else {
                    reads.run([&] {
                        try { volume.read_rows(heads, std::span(out).first(a * kRowBytes), q4::PleAccess::Decode); }
                        catch (...) { error = std::current_exception(); }
                    });
                }
                reads.run([&] {
                    try {
                        if (!error) { volume.read_rows(rows, out, q4::PleAccess::Decode, {1}, &early); }
                    } catch (...) { error = std::current_exception(); }
                });
                reads.wait();
                const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - start).count();
                if (error) { std::rethrow_exception(error); }
                if (!rows_match(rows, out) || volume.counters().reads - before.reads != rows.size() ||
                    volume.counters().anchor_reads - before.anchor_reads != (overlap ? a : 0U)) {
                    throw std::runtime_error("anchor A/B work or payload mismatch");
                }
                return ns;
            };
            const auto start_join = split.counters().anchor_join_ns;
            const auto first = (pair & 1) ? sample(split, true) : sample(base, false);
            const auto second = (pair & 1) ? sample(base, false) : sample(split, true);
            if (pair >= 0) {
                std::printf("%u,%u,%d,%lld,%lld,%llu\n", a, late, pair,
                            static_cast<long long>((pair & 1) ? second : first),
                            static_cast<long long>((pair & 1) ? first : second),
                            static_cast<unsigned long long>(split.counters().anchor_join_ns - start_join));
            }
        }
    }
}

// An explicit diagnostic, kept out of the pass/fail timing contract.
// Both readers use the production counter and O_DIRECT. One shuffled row
// from each distinct block, identical payload and physical work per pair.
void reader_samples(const std::filesystem::path& path, const q4::NgramTableConfig& table) {
    set_cache_env("0");
    const int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) { throw std::runtime_error("opening synthetic input"); }
    const bool ready = ::fdatasync(fd) == 0 && ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) == 0;
    ::close(fd);
    if (!ready) { throw std::runtime_error("flushing synthetic input"); }
    ::setenv("INFERNIX_RTX_PLE_PREAD_THREADS", "0", 1);
    q4::NgramVolume base(path, table);
    ::setenv("INFERNIX_RTX_PLE_PREAD_THREADS", "16", 1);
    q4::NgramVolume pool(path, table);
    std::mt19937 rng(400060);
    std::puts("blocks,pair,aio_ns,pread_ns");
    for (int pair = -4; pair < 32; ++pair) {
        for (const unsigned n : {8, 16, 24, 32, 48, 63, 64}) {
            std::vector<std::uint32_t> ids;
            std::set<unsigned> used;
            while (ids.size() < n) {
                const auto row = rng() % kRows;
                if (used.insert(row / kRowsPerBlock).second) { ids.push_back(row); }
            }
            const auto sample = [&](q4::NgramVolume& vol) {
                const auto was = vol.counters();
                const auto rows = read(vol, ids, q4::PleAccess::Decode);
                const auto now = vol.counters();
                if (now.reads - was.reads != n || !rows_match(ids, rows)) {
                    throw std::runtime_error("different physical work or payload");
                }
                return now.read_ns - was.read_ns;
            };
            const auto a = sample((pair & 1) ? pool : base);
            const auto b = sample((pair & 1) ? base : pool);
            if (pair >= 0) {
                std::printf("%u,%d,%llu,%llu\n", n, pair, static_cast<unsigned long long>((pair & 1) ? b : a),
                            static_cast<unsigned long long>((pair & 1) ? a : b));
            }
        }
    }
}

void test_scan(const std::filesystem::path& path, const q4::NgramTableConfig& table) {
    // Three cache capacities of one-use rows. Include hits promoted after a
    // scan fill, demand fills and multi-threaded prefill probes.
    set_cache_env("8");
    for (bool protect : {false, true}) {
        ::setenv("INFERNIX_RTX_PLE_HOST_PROTECT", protect ? "1" : "0", 1);
        q4::NgramVolume volume(path, table);
        const std::vector<std::uint32_t> hot{0, 1, 2, 3, 4, 5, 6, 7};
        (void)read(volume, {0, 2, 4, 6}, q4::PleAccess::Scan);
        check(rows_match(hot, read(volume, hot, q4::PleAccess::Decode)), "demand promotion");
        std::vector<std::uint32_t> scan(2048);
        for (std::uint32_t first = 65536; first < kRows; first += scan.size()) {
            for (std::size_t j = 0; j < scan.size(); ++j) { scan[j] = first + j; }
            check(rows_match(scan, read(volume, scan, q4::PleAccess::Scan)), "competing scan changed bytes");
        }
        check(volume.cached(hot) == protect, "Clock scan protection did not distinguish demand from scan");
        const auto before = volume.counters();
        check(rows_match(hot, read(volume, hot, q4::PleAccess::Decode)), "post-scan payload");
        check(volume.counters().reads - before.reads == (protect ? 0U : 1U), "post-scan physical blocks");
    }
    ::unsetenv("INFERNIX_RTX_PLE_HOST_PROTECT");
    set_cache_env(nullptr);
}

// Fill every way with demand, then scan two capacities of disjoint rows.
// Every resident row must still be readable without a physical transfer.
void test_full_clock(const std::filesystem::path& path, const q4::NgramTableConfig& table) {
    set_cache_env("8");
    for (int layout : {0, 1, 2}) {
        ::setenv("INFERNIX_RTX_PLE_SPARSE_CLOCK", layout ? "1" : "0", 1);
        ::setenv("INFERNIX_RTX_PLE_PACK_CLOCK", layout == 1 ? "0" : "1", 1);
        q4::NgramVolume volume(path, table);
        std::vector<std::uint32_t> batch(4096);
        for (std::uint32_t first = 0; first < kRows / 2; first += batch.size()) {
            for (std::size_t j = 0; j < batch.size(); ++j) { batch[j] = first + j; }
            check(rows_match(batch, read(volume, batch, q4::PleAccess::Decode)), "full Clock demand bytes");
        }
        std::vector<std::uint32_t> hot;
        for (std::uint32_t i = 0; i < kRows / 2; ++i) {
            if (volume.cached({&i, 1})) { hot.push_back(i); }
        }
        check(hot.size() == volume.cache_slot_count(), "demand did not fill every host way");
        for (std::uint32_t first = kRows / 2; first < kRows; first += batch.size()) {
            for (std::size_t j = 0; j < batch.size(); ++j) { batch[j] = first + j; }
            check(rows_match(batch, read(volume, batch, q4::PleAccess::Scan)), "full Clock bypass bytes");
        }
        const auto before = volume.counters();
        check(rows_match(hot, read(volume, hot, q4::PleAccess::Decode)) &&
              volume.counters().reads == before.reads, "full Clock lost a protected way");
        check(rows_match(batch, read(volume, batch, q4::PleAccess::Decode)) && !volume.cached(hot),
              "saturated Clock cannot admit fresh demand");
    }
    ::unsetenv("INFERNIX_RTX_PLE_SPARSE_CLOCK");
    ::unsetenv("INFERNIX_RTX_PLE_PACK_CLOCK");
    set_cache_env(nullptr);
}

// A row size that divides neither a page nor a MiB leaves a partial slab.
// Fill past capacity, then read every surviving logical slot from Clock.
void test_partial_slab(const std::filesystem::path& path) {
    set_cache_env("6");
    const auto table = make_volume(path, 80);
    q4::NgramVolume volume(path, table);
    std::vector<std::uint32_t> batch(4096), hot;
    for (std::uint32_t first = 0; first < kRows; first += batch.size()) {
        for (std::size_t j = 0; j < batch.size(); ++j) { batch[j] = first + j; }
        check(rows_match(batch, read(volume, batch), table.row_bytes), "partial slab demand bytes");
    }
    for (std::uint32_t i = 0; i < kRows; ++i) {
        if (volume.cached({&i, 1})) { hot.push_back(i); }
    }
    const auto reads = volume.counters().reads;
    check(hot.size() == (6U << 20) / (4 * table.row_bytes) * 4 &&
          rows_match(hot, read(volume, hot), table.row_bytes) && volume.counters().reads == reads,
          "partial slab lost a way or reused a physical row");
    set_cache_env(nullptr);
}

void test_cached(const std::filesystem::path& path, const q4::NgramTableConfig& table) {
    set_cache_env("32"); // 32 MiB of 128-byte rows: 2^18 slots
    q4::NgramVolume volume(path, table);
    check(volume.cache_slot_count() == (1U << 18), "INFERNIX_SSD_PLE_CACHE_MIB=32 keeps 2^18 row slots");
    std::mt19937 rng(20261227);
    // A decode/verify-sized call: cold reads, then all hits.
    std::vector<std::uint32_t> rows(400);
    for (auto& r : rows) { r = static_cast<std::uint32_t>(rng() % kRows); }
    check(!volume.cached(rows), "cached() is false before the rows were read");
    auto before = volume.counters();
    check(rows_match(rows, read(volume, rows)), "cold rows equal the oracle");
    check(volume.counters().reads - before.reads == distinct_blocks(rows), "cold: one read per distinct block");
    check(volume.cached(rows), "cached() is true once the rows were read");
    before = volume.counters();
    check(rows_match(rows, read(volume, rows)), "hot rows equal the oracle");
    check(volume.counters().reads == before.reads && volume.counters().hits - before.hits == rows.size(),
          "hot: a repeated call reads nothing from the volume");
    // A prefill-sized call (>= 2048 rows: the multi-threaded gather) with repeats.
    std::vector<std::uint32_t> large(6000);
    for (auto& r : large) { r = static_cast<std::uint32_t>(rng() % kRows); }
    for (std::size_t i = 0; i < 1500; ++i) { large[rng() % large.size()] = large[rng() % large.size()]; }
    before = volume.counters();
    check(rows_match(large, read(volume, large)), "a cold prefill-sized call equals the oracle");
    check(volume.counters().reads - before.reads <= distinct_blocks(large), "a cold prefill-sized call reads each block at most once");
    before = volume.counters();
    check(rows_match(large, read(volume, large)), "a hot prefill-sized call equals the oracle");
    check(volume.counters().reads == before.reads, "a hot prefill-sized call reads nothing from the volume");
    check(throws<std::out_of_range>([&] { (void)read(volume, {static_cast<std::uint32_t>(kRows)}); }),
          "cached: a row past the table throws out_of_range");
    set_cache_env(nullptr);
}

} // namespace

int main(int argc, char** argv) {
    ::setenv("INFERNIX_SSD_ONLY_WEIGHTS", "1", 1); // before the first ssd_only_weights() latches it
    check(infernix::ssd_only_weights(), "INFERNIX_SSD_ONLY_WEIGHTS=1 selects SSD-only mode");
    const char* dir = std::getenv("INFERNIX_TEST_DIRECT_IO_DIR");
    const std::filesystem::path path =
        (dir != nullptr && *dir != '\0' ? std::filesystem::path(dir) : std::filesystem::current_path()) /
        "infernix_ngram_volume_ssd_cache_test.ngram";
    try {
        // A separate fresh process per size so the page high-water mark
        // belongs only to this fixture and the selected Clock backing.
        if (argc == 2 && std::strcmp(argv[1], "--cache-footprint") == 0) {
            const auto table = make_volume(path);
            q4::NgramVolume volume(path, table);
            const std::vector<std::uint32_t> rows{0, 1, 64, 4097, kRows - 1};
            const auto payload = q4::NgramVolume::cache_bytes(table);
            if (!payload || volume.cache_slot_count() * std::uint64_t{kRowBytes} != payload ||
                !rows_match(rows, read(volume, rows)) || !volume.cached(rows) ||
                !rows_match(rows, read(volume, rows)) || volume.counters().hits != rows.size()) {
                throw std::runtime_error("Clock footprint check failed");
            }
            std::vector<std::uint32_t> batch(4096);
            for (std::uint32_t first = 0; first < kRows; first += batch.size()) {
                for (std::size_t j = 0; j < batch.size(); ++j) { batch[j] = first + j; }
                if (!rows_match(batch, read(volume, batch))) { throw std::runtime_error("Clock footprint bytes"); }
            }
            rusage usage{};
            if (::getrusage(RUSAGE_SELF, &usage)) { throw std::runtime_error("reading Clock peak RSS"); }
            std::printf("slots=%u rows=%llu reads=%llu peak_rss_kib=%ld\n", volume.cache_slot_count(),
                        static_cast<unsigned long long>(volume.counters().rows),
                        static_cast<unsigned long long>(volume.counters().reads), usage.ru_maxrss);
            std::filesystem::remove(path);
            return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--anchor-samples") == 0) {
            anchor_samples(path, make_volume(path));
            std::filesystem::remove(path);
            return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--reader-samples") == 0) {
            reader_samples(path, make_volume(path));
            std::filesystem::remove(path);
            return 0;
        }
        test_env_parser();
        test_budget();
        const q4::NgramTableConfig table = make_volume(path);
        test_metadata(path, table);
        test_issue(path, table);
        test_hybrid(path, table);
        test_warm_routes(path, table);
        test_warm_hybrid_lead(path, table);
        test_lead_pool(path, table);
        test_admission(path, table);
        test_long_pair(path, table);
        ::setenv("INFERNIX_RTX_PLE_HYBRID", "0", 1);
        test_lead(path, table);
        ::unsetenv("INFERNIX_RTX_PLE_HYBRID");
#ifndef ASTRA_WRAP_PREAD
        test_candidate();
#endif
        test_lookahead(path, table);
        test_uncached(path, table);
        test_cached(path, table);
        test_scan(path, table);
        test_full_clock(path, table);
        test_overlapping_anchors(path, table);
        test_cross_round(path, table);
        set_cache_env("12");
        {
            q4::NgramVolume volume(path, table);
            check(volume.cache_slot_count() == 98304, "12 MiB preserves the whole payload");
            (void)read(volume, {0, 1});
            const std::vector<std::uint32_t> pair{2, 3, 0, 1, 0, kRowsPerBlock};
            check(rows_match(pair, read(volume, pair)), "unequal heat between lanes");
            const auto a = volume.read_traffic(0, 2), b = volume.read_traffic(2, 4);
            check(a.hits == 0 && b.hits == 3 && a.reads == 1 && b.reads == 1, "actual per-lane host hits");
        }
        set_cache_env("4");
        check(throws<std::invalid_argument>([&] { const q4::NgramVolume v(path, table, /*resident=*/true); }),
              "SSD-only mode still refuses a resident table");
        check(throws<std::invalid_argument>([&] { const q4::NgramVolume v(path, table, false, 64ULL << 20); }),
              "SSD-only mode still refuses a nonzero --ngram-cache-mib");
        set_cache_env("abc");
        check(throws<std::invalid_argument>([&] { const q4::NgramVolume v(path, table); }),
              "a malformed INFERNIX_SSD_PLE_CACHE_MIB fails at open");
        for (auto workers : {"0", "16"}) {
            ::setenv("INFERNIX_RTX_PLE_PREAD_THREADS", workers, 1);
            test_overlapping_anchors(path, table);
            test_cross_round(path, table);
        }
        test_anchor_error(path, table);
        ::setenv("INFERNIX_RTX_PLE_PREAD_THREADS", "0", 1);
        test_anchor_error(path, table);
        ::unsetenv("INFERNIX_RTX_PLE_PREAD_THREADS");
        test_monitored_error(path, table);
        test_partial_slab(path);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        ++failures;
    }
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    std::printf(failures == 0 ? "ngram volume SSD hot-cache checks passed\n" : "FAIL: %d checks failed\n", failures);
    return failures == 0 ? 0 : 1;
}
