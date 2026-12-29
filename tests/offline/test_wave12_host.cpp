// Wave 12 offline unit checks: the two-tile QSA launch descriptor and work map
// (INFERNIX_RTX_QSA_MAP) against the general descriptor and binary search, and
// the burst-safe hybrid PLE issue policy with a bounded stall cooldown.
#include "core/ssd_weights.h"
#include "models/qwen4_exp/program/ngram_volume.h"
#include "ops/qsa/score_map.cuh"
#include "ops/offloaded_sparse_moe/cuda/combine_plan.h"

#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace {
using namespace infernix::ops::detail;

void require(bool ok, const char* msg) {
    if (!ok) { throw std::runtime_error(msg); }
}

// Every compact group: the 8-byte pair reproduces the general tiles exactly,
// covers the group contiguously and fits the kernel's 2 * Tile shared columns.
void check_pair_descriptor() {
    int compact = 0;
    for (int width : {1, 2, 3, 4, 5, 8, 16, 17, 31, 32, 33, 64, 65, 100, 128, 129}) {
        for (int n = 1; n <= kQsaSelectGroupColumns; ++n) {
            for (int begin : {0, 1, 3, 7, 31, 63, 64, 127, 128, 255}) {
                const int eff  = width < n ? width : n;
                const int tile = eff <= 4 ? 4 : eff <= 8 ? 8 : eff <= 16 ? 16 : eff <= 32 ? 32 : eff <= 64 ? 64 : 128;
                const int cols = tile < 64 ? tile : 64; // template Tile of the launch
                const ScoreTiles tiles = score_tiles(begin, n, width, cols);
                int seen = 0;
                for (int i = 0; i < tiles.count; ++i) {
                    require(tiles.start(i) == seen && tiles.size(i) >= 1 && tiles.size(i) <= cols,
                            "general tiles not contiguous or over the template Tile");
                    seen += tiles.size(i);
                }
                require(seen == n, "general tiles lost a column");
                if (tiles.count > 2) { continue; }
                ++compact;
                const ScorePair pair = tiles.pair();
                require(pair.left + pair.right == n && (pair.right != 0) == (tiles.count == 2),
                        "pair descriptor lost a column or a tile");
                require(n <= 2 * cols, "compact group exceeds the kernel's 2 * Tile shared columns");
                for (int i = 0; i < tiles.count; ++i) {
                    require(pair.start(i) == tiles.start(i) && pair.size(i) == tiles.size(i),
                            "pair descriptor diverged from the general tiles");
                }
            }
        }
    }
    require(compact > 1000, "pair descriptor coverage too small");
}

// Enumerate row/key pairs directly. Dense rows contribute no jobs, even when
// they precede a sparse row and share its zero prefix.
void check_work_map() {
    constexpr int top = 128;
    for (int a : {0, 1, 128, 129, 191, 192, 193, 10240}) {
        for (int b : {0, 128, 129, 191, 192, 193, 20480}) {
            MmaWorkMap<2> map{};
            MmaWorkMap<kMmaMaxTiles> general{};
            const int count = b ? 2 : 1;
            map.compact(count, a, b, top);
            general.compact(count, a, b, top);
            int next = 0;
            for (int row = 0; row < count; ++row) {
                const int blocks = row ? b : a;
                require(map.length[row] == blocks && map.prefix[row] == next, "compact map length or prefix");
                if (blocks <= top) { continue; }
                for (int key = 0; key < blocks; key += kMmaKeyTile, ++next) {
                    require(map.group_for(next) == row && general.group_for(next) == row,
                            "two-entry map selected the wrong row");
                    require((next - map.prefix[row]) * kMmaKeyTile == key, "job key offset");
                }
            }
            require(map.prefix[2] == next && general.prefix[2] == next, "job total");
        }
    }
}

void check_combine() {
    for (int t = 1; t <= 128; ++t) {
        for (int budget : {24, 35}) {
            const int threads = combine_threads(256, t, 256, false, budget);
            const int expected = budget == 35 ? (t <= 4 ? 32 : t <= 8 ? 64 : t <= 17 ? 128 : 256)
                                               : (t <= 3 ? 32 : t <= 6 ? 64 : t <= 12 ? 128 : 256);
            require(threads == expected && 256 % threads == 0, "combine coverage or half-wave cutoff");
            require(combine_threads(256, t, 256, true, budget) == 256, "split a norm reduction");
            require(combine_threads(192, t, 192, false, budget) == (t <= 3 ? 32 : t <= 6 ? 64 : 192),
                    "changed non-Qwen4 combine shape");
        }
    }
}

void check_ple_policy() {
    using namespace std::chrono_literals;
    using Policy = infernix::models::qwen4_exp::PleIssuePolicy;
    using Path = Policy::Path;
    Policy p(Policy::Mode::Hybrid);
    auto now = Policy::Time{} + 1s;
    const auto issue = [&](int blocks, bool warm, int history, Path want, auto duration) {
        Policy::Batch batch(p, blocks, warm, now, history);
        require(batch.path() == want, "unexpected issue path");
        now += duration;
        batch.finish(now);
    };
    issue(24, true, 0, Path::Pread, 9ms);
    issue(1, false, 0, Path::Pread, 9ms);
    issue(23, true, 65535, Path::MonitoredAio, 2920us);
    require(!p.stats(now).stalls, "pool or exact threshold tripped AIO");
    for (int rounds : {64, 128, 256, 256, 64}) {
        issue(8, true, 0, Path::MonitoredAio, 2321us);
        require(p.stats(now).reason == Policy::Reason::Cooldown, "stall did not close admission");
        issue(1, false, 0, Path::Pread, 1us);
        issue(1, true, 65536, Path::Pread, 1us);
        {
            Policy::Batch lead(p, 1, false, now);
            issue(1, true, 0, Path::Pread, 1us);
            lead.finish(now);
        }
        for (int i = 0; i < rounds; ++i) { issue(1, true, 0, Path::Pread, 1us); }
        if (p.stats(now).stalls == 4) { issue(1, true, 0, Path::MonitoredAio, 1us); }
    }
    issue(1, true, 0, Path::MonitoredAio, 1us);
    const auto stats = p.stats(now);
    require(stats.resumes == 5 && stats.cooled == 768 && stats.busy == 5 && stats.long_pool == 5 &&
            stats.stalls == 5 && stats.reason == Policy::Reason::None, "cooldown credits or clean retry reset");
}
} // namespace

int main() {
    require(infernix::ssd_only_weights(), "INFERNIX_SSD_ONLY_WEIGHTS=1 required");
    check_pair_descriptor();
    check_work_map();
    check_combine();
    check_ple_policy();
    std::puts("PASS combine and host checks: two-tile QSA descriptor/work map, burst-safe PLE AIO cooldown");
}
