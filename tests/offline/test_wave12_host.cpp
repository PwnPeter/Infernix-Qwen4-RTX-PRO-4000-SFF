// Wave 12 offline unit checks: the two-tile QSA launch descriptor and work map
// (INFERNIX_RTX_QSA_MAP) against the general descriptor and binary search, and
// the burst-safe hybrid PLE issue policy with a bounded stall cooldown.
#include "core/ssd_weights.h"
#include "models/qwen4_exp/program/ngram_volume.h"
#include "ops/qsa/score_map.cuh"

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

void check_ple_policy() {
    using Policy = infernix::models::qwen4_exp::PleIssuePolicy;
    using Path   = Policy::Path;
    constexpr std::uint64_t t0 = 9000000000ULL, cool = Policy::kStallCooldownMs * 1000000ULL;
    Policy p(Policy::Mode::Hybrid);
    // Small warm decode groups use monitored AIO; bursts and prompt scans use the pool unmonitored.
    require(p.dispatch_at(t0, 23, false) == Path::MonitoredAio && p.dispatch_at(t0, 24, false) == Path::Pread &&
            p.dispatch_at(t0, 1, false, true) == Path::Pread, "burst or scan routing");
    for (int i = 0; i < 64; ++i) { p.complete_at(t0, Path::Pread, 64, 500000000); } // pool latency never trips
    require(p.reason_at(t0) == Policy::Reason::None && p.stats().stalls == 0 && p.stats().calls == 0,
            "pool burst tripped the AIO stall decision");
    p.complete_at(t0, Path::MonitoredAio, 8, 9000000); // a transient NVMe spike
    require(p.dispatch_at(t0 + cool / 2, 8, false) == Path::Pread && p.reason_at(t0 + cool / 2) == Policy::Reason::Stall,
            "spike did not start the cooldown");
    require(p.dispatch_at(t0 + cool, 8, false) == Path::MonitoredAio && p.stats().stalls == 1,
            "cooldown did not end after its bound");
}
} // namespace

int main() {
    require(infernix::ssd_only_weights(), "INFERNIX_SSD_ONLY_WEIGHTS=1 required");
    check_pair_descriptor();
    check_work_map();
    check_ple_policy();
    std::puts("PASS Wave 12 host checks: two-tile QSA descriptor/work map, burst-safe PLE AIO cooldown");
}
