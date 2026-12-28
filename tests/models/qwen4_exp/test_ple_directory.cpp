#include "core/ssd_weights.h"
#include "models/qwen4_exp/program/ple_directory.h"
#include "models/qwen4_exp/program/ple_reader.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <latch>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace infernix;
using models::qwen4_exp::detail::PleDirectory;
using models::qwen4_exp::PleAccess;
using Row = std::array<std::uint8_t, 128>;
constexpr auto host = ops::kPleCacheStagingBit;

void require(bool ok, const char* detail) {
    if (!ok) { throw std::runtime_error(detail); }
}

Row payload(std::uint32_t id) {
    Row row;
    for (std::uint32_t i = 0; i < row.size(); ++i) {
        row[i] = static_cast<std::uint8_t>((id >> (8 * (i % 4))) ^ (i * 13U));
    }
    return row;
}

void exercise(std::uint32_t slots) {
    std::mt19937 rng(9273 + slots);
    PleDirectory dir;
    dir.initialize(slots, 1536 * 32);
    std::vector<Row> device(slots);
    auto run = [&](const std::vector<std::uint32_t>& ids, bool success = true, PleAccess access = PleAccess::Ordinary) {
        std::vector<ops::PleRowTransfer> commands(ids.size());
        dir.prepare(ids, commands, access);
        std::vector<Row> staging;
        for (auto id : dir.misses()) { staging.push_back(payload(id)); }
        std::vector<std::uint32_t> reads(slots), writes(slots);
        std::vector<std::size_t> order(ids.size());
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        for (auto i : order) {
            const auto [source, fill] = commands[i];
            const bool cold = source & host;
            const auto& row = cold ? staging.at(source & ~host) : device.at(source);
            require(row == payload(ids[i]), "wrong selected PLE row");
            if (!cold) { ++reads.at(source); }
            if (fill != UINT32_MAX) {
                require(cold && ++writes.at(fill) == 1, "multiple writers or copied a hit");
                // Even a failed producer may already have clobbered its slot.
                device.at(fill) = success ? row : payload(UINT32_MAX);
            }
        }
        for (std::uint32_t i = 0; i < slots; ++i) {
            require(!reads[i] || !writes[i], "cache read/write race");
        }
        require(dir.hits() == std::accumulate(reads.begin(), reads.end(), std::uint64_t(0)), "hit accounting");
        dir.finish(success);
        return staging.size();
    };
    require(run({0, 0, 0}) == 1 && run({0, 0, 0}) == 0, "duplicate miss or hot read");
    if (slots == 2) {
        require(run({0, 1, 0, 1}) == 1 && dir.contains(0) && dir.contains(1), "two colliding rows must coexist");
        require(run({1, 0}) == 0 && run({2}) == 1 && dir.contains(0) && !dir.contains(1), "evict the cold way");
        require(run({2, 0, 3}) == 1 && dir.contains(2) && dir.contains(0), "both readers must survive");
        run({2, 3}, false);
        require(dir.contains(2) && !dir.contains(3) && !dir.contains(0), "abort exposed a stale way");
        std::array<ops::PleRowTransfer, 6> transfers{};
        dir.prepare(std::array{2U, 2U, 4U, 4U, 2U, 5U}, transfers);
        auto a = dir.traffic(0, 3, 0), b = dir.traffic(3, 3, a.staged);
        require(a.hits == 2 && a.staged == 1 && b.hits == 1 && b.duplicates == 1 && b.staged == 1,
                "per-lane coalescing accounting");
        dir.finish(false);

        dir.initialize(2, 1536 * 32);
        // While a writer stores compact index zero the next consumer
        // asking for actual row ID zero must never read that writer.
        require(run({90, 0, 90, 0}, true, PleAccess::Scan) == 2, "staging index used as tag");
        // A duplicate in the same scan earns protection, even while
        // the first copy is still a writer. One-use traffic may churn way 1.
        require(dir.contains(90) && dir.contains(0), "scan fill");
        require(run({1, 2, 1, 2}, true, PleAccess::Scan) == 2 &&
                dir.bypasses() == 2 && dir.replacements() == 0 &&
                dir.contains(90) && dir.contains(0), "protected duplicate evicted or staged twice");
        dir.initialize(2, 1536 * 32);
        run({1, 2}, true, PleAccess::Scan);
        run({2}, true, PleAccess::Decode); // fast all-hit promotion in the second way
        for (unsigned row = 3; row < 1000; ++row) {
            run({row, row + 1}, true, PleAccess::Scan);
            require(dir.contains(2) && dir.contains(row), "scan evicted protected way or blocked admission");
        }
        run({999}, true, PleAccess::Scan); // second touch in another call
        run({1000}, true, PleAccess::Scan);
        require(dir.contains(999) && dir.contains(2), "scan displaced a promoted or decoded row");
        run({999, 1001}, false, PleAccess::Scan);
        require(dir.contains(999) && dir.contains(2) && !dir.contains(1001), "aborted bypass damaged a reader");
        run({1002}, true, PleAccess::Decode);
        run({1003}, true, PleAccess::Scan);
        require(dir.contains(1002) && dir.contains(999), "demand did not rotate the protected LRU");
        run({1004}, false, PleAccess::Decode);
        run({1005}, true, PleAccess::Scan);
        require(dir.contains(1005) && dir.contains(1002) && !dir.contains(1004), "abort leaked demand protection");
        dir.initialize(2, 1536 * 32, 129);
        require(dir.directory_bytes(2, 49152, 129) - dir.directory_bytes(2, 49152) == 24, "census budget rounding");
        dir.prepare(std::array{0U, 0U, 63U, 64U, 64U, 128U}, transfers, PleAccess::Decode);
        const auto part = dir.traffic(0, 3, 0);
        require(dir.first_touches(0, part.staged) == 2 &&
                dir.first_touches(part.staged, dir.misses().size() - part.staged) == 2,
                "same-call or bypass duplicates inflated first touches");
        dir.finish(true);
        dir.prepare(std::array{63U, 64U, 128U, 0U, 65U, 65U}, transfers, PleAccess::Scan);
        require(dir.first_touches(0, dir.misses().size()) == 1, "eviction mistaken for first touch");
        dir.finish(true);
        dir.initialize(2, 1536 * 32);
    }
    if (slots == 1) {
        require(run({0, 1, 2, 0}) == 2 && dir.contains(0), "collision evicted a concurrent reader");
        run({1, 0, 1}, false);
        require(!dir.contains(0) && !dir.contains(1), "failed transaction exposed data");
        require(run({1, 0, 1}) == 2 && dir.contains(1), "writer-first collision");
    }
    run({0x80000000U, 0xfffffffeU, 0, 0x80000000U});
    for (auto n : {32, 256, 512, 1536 * 32}) {
        std::vector<std::uint32_t> ids(n);
        for (auto& id : ids) { id = rng() % (slots + 103); }
        run(ids);
        std::reverse(ids.begin(), ids.end());
        run(ids, false);
        run(ids);
        run(ids);
    }
    for (unsigned i = 0; i < 250; ++i) {
        std::vector<std::uint32_t> ids(1 + rng() % 192);
        for (auto& id : ids) { id = rng() % (slots + 31); }
        run(ids, i % 11 != 0, (i % 3) ? PleAccess::Scan : PleAccess::Decode);
    }
    std::array<ops::PleRowTransfer, 2> cmd;
    bool refused = false;
    try { dir.prepare(std::array{1U, UINT32_MAX}, cmd); }
    catch (const std::out_of_range&) { refused = true; }
    require(refused, "invalid tag accepted");
    run({1, 2});
}

// Adversarial post-prefill workload. Saturate every set with actual
// demand writers, then issue the full Wave 5 scan in 1,536-token chunks.
// The control uses the same IDs and capacity with protection disabled.
void post_scan(bool protect) {
    constexpr unsigned slots = 4096, chunk = 1536 * 16;
    PleDirectory dir;
    dir.initialize(slots, chunk);
    std::vector<std::uint32_t> warm(slots * 4);
    std::iota(warm.begin(), warm.end(), 0);
    std::vector<ops::PleRowTransfer> commands(chunk);
    auto run = [&](const auto& rows, PleAccess access) {
        dir.prepare(rows, {commands.data(), rows.size()}, protect ? access : PleAccess::Ordinary);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto cmd = commands[i];
            if (cmd.source & host) {
                require(dir.misses()[cmd.source & ~host] == rows[i], "bypass aliased another row");
            }
        }
        dir.finish(true);
    };
    run(warm, PleAccess::Decode);
    std::erase_if(warm, [&](auto id) { return !dir.contains(id); });
    require(warm.size() == slots, "test demand did not fill both ways of every set");
    const auto decoded = warm;
    std::vector<std::uint32_t> scan(chunk);
    for (unsigned first = 0; first < 796816; first += chunk) {
        scan.resize(std::min(chunk, 796816U - first));
        std::iota(scan.begin(), scan.end(), 70000U + first);
        run(scan, PleAccess::Scan);
        if (protect) {
            require(!dir.replacements() && dir.bypasses() == scan.size(), "bulk scan took a demand slot");
        }
    }
    run(decoded, PleAccess::Decode);
    require(dir.hits() == (protect ? slots : 0U), "post-51K scan residency control");
    std::printf("scan=796816 protected=%d hits=%llu/%u\n", protect, static_cast<unsigned long long>(dir.hits()), slots);
}

// Full 768 MiB directory, without allocating a GPU payload. Distinguish a
// disjoint scan from a scan with the Wave 5 aggregate hit fraction. Neither
// synthetic distribution is a reconstruction of private request contents.
void production_scan(bool protect, bool warm_scan, bool scattered) {
    constexpr unsigned slots = 6291456, chunk = 1536 * 16;
    constexpr unsigned total = 796816, hot_rows = 8192, fresh = 398;
    PleDirectory dir;
    dir.initialize(slots, chunk);
    std::vector<ops::PleRowTransfer> commands(chunk);
    auto run = [&](const auto& rows, PleAccess access) {
        dir.prepare(rows, {commands.data(), rows.size()}, protect ? access : PleAccess::Ordinary);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto cmd = commands[i];
            if (cmd.source & host) {
                require(dir.misses()[cmd.source & ~host] == rows[i], "full-size scan staged the wrong row");
            }
        }
        dir.finish(true);
    };
    std::vector<std::uint32_t> demand(hot_rows), promoted(hot_rows), prior(hot_rows);
    std::iota(demand.begin(), demand.end(), 0U);
    std::iota(promoted.begin(), promoted.end(), 20000U);
    std::iota(prior.begin(), prior.end(), 40000U);
    if (warm_scan) { run(prior, PleAccess::Scan); }
    run(demand, PleAccess::Decode);
    run(promoted, PleAccess::Scan);
    run(promoted, PleAccess::Scan);
    const auto count = [&](const auto& ids) {
        return std::count_if(ids.begin(), ids.end(), [&](auto id) { return dir.contains(id); });
    };
    const auto a = count(demand), b = count(promoted);
    require(a && b, "empty full-size resident population");
    std::uint64_t hits = 0, replacements = 0;
    std::vector<std::uint32_t> scan(chunk);
    for (unsigned first = 0; first < total; first += chunk) {
        scan.resize(std::min(chunk, total - first));
        for (unsigned j = 0; j < scan.size(); ++j) {
            const auto i = j + first;
            // The coprime stride samples disjoint row IDs across a
            // 158-million-row span. Also keep a consecutive-ID control.
            static_assert(std::gcd(104729U, 158000000U) == 1);
            const auto cold = scattered ? 1000000U + (104729ULL * i) % 158000000U : 70000U + i;
            scan[j] = warm_scan && i >= fresh ? prior[i % prior.size()] : static_cast<unsigned>(cold);
        }
        run(scan, PleAccess::Scan);
        hits += dir.hits();
        replacements += dir.replacements();
    }
    const auto left_a = count(demand), left_b = count(promoted);
    require(!protect || (left_a == a && left_b == b), "production scan lost demand or multi-hit rows");
    require(warm_scan ? hits >= total - 500 && hits <= total - fresh : hits == 0, "unexpected scan distribution");
    std::printf("slots=%u scan=%u strided=%d warm=%d protected=%d hits=%llu replaced=%llu decode=%td/%td repeat=%td/%td\n",
                slots, total, scattered, warm_scan, protect, static_cast<unsigned long long>(hits),
                static_cast<unsigned long long>(replacements), left_a, a, left_b, b);
}

void reader_order() {
    using models::qwen4_exp::detail::PleReader;
    PleReader reader;
    // Force verification to be posted while the anchor read is still
    // blocked. The second post must return before we can release it.
    for (int i = 0; i < 128; ++i) {
        int value = 0;
        std::latch started(1), release(1);
        PleReader::Round reads(reader);
        reads.run([&] {
            started.count_down();
            release.wait();
            value = i + 1;
        });
        started.wait();
        reads.run([&] { value = value * 3; });
        release.count_down();
        reads.wait();
        require(value == (i + 1) * 3, "anchor and verification did not share ordered scratch");
        // A failed proposal abandons the second task. Stack unwind must
        // still drain the reader before another lane can reuse the scratch.
        try {
            PleReader::Round early(reader);
            early.run([&] { value = -1; });
            throw i;
        } catch (int) {}
        require(value == -1, "failed proposal returned before its anchor read");
        PleReader::Round next(reader);
        next.run([&] { value += 5; });
        next.run([&] { value *= 2; });
        next.wait();
        require(value == 8, "successive reader tasks were lost or reordered");
    }
}

int main() {
    reader_order();
    post_scan(false);
    post_scan(true);
    for (bool protect : {false, true}) {
        for (bool warm : {false, true}) {
            for (bool scattered : {false, true}) { production_scan(protect, warm, scattered); }
        }
    }
    const char* name = "INFERNIX_SSD_GPU_PLE_CACHE_MIB";
    unsetenv(name);
    require(PleDirectory::directory_bytes(6291456, 24576) == (15ULL << 20), "packed directory host charge");
    require(PleDirectory::directory_bytes(6291456, 65536) == (27ULL << 20), "wide staging index charge");
    require(ssd_gpu_ple_cache_bytes() == (768ULL << 20), "default GPU payload");
    setenv(name, "0", 1);
    require(!ssd_gpu_ple_cache_bytes(), "GPU disable");
    setenv(name, "1024", 1);
    require(ssd_gpu_ple_cache_bytes() == (1ULL << 30), "GPU upper bound");
    for (auto bad : {"-1", "1.5", "1025", "3 MiB", "+5"}) {
        setenv(name, bad, 1);
        bool refused = false;
        try { (void)ssd_gpu_ple_cache_bytes(); }
        catch (const std::invalid_argument&) { refused = true; }
        require(refused, "invalid GPU cache size accepted");
    }
    for (auto slots : {1U, 2U, 3U, 64U, 4099U, 262143U, 262151U}) { exercise(slots); }
    std::puts("PASS PLE row oracle, mixed hits, duplicates, collisions, abort, C2 and full prefill");
}
