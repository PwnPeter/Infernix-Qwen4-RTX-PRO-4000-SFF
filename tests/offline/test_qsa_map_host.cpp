#include "core/ssd_weights.h"
#include "ops/qsa/score_map.cuh"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using namespace infernix::ops::detail;
void require(bool ok) {
    if (!ok) { throw std::runtime_error("QSA tile coverage"); }
}

// Enumerate row/key pairs directly. Dense rows contribute no jobs, even
// when they precede a sparse row and share its zero prefix.
void jobs() {
    constexpr int top = 512;
    for (int a : {0, 1, 512, 513, 575, 576, 577, 18750, 40960}) {
        for (int b : {0, 512, 513, 575, 576, 577, 18232, 40960}) {
            MmaWorkMap<2> map{};
            MmaWorkMap<kMmaMaxTiles> general{};
            const int count = b ? 2 : 1;
            map.compact(count, a, b, top);
            general.compact(count, a, b, top);
            int next = 0;
            for (int row = 0; row < count; ++row) {
                const int blocks = row ? b : a;
                require(map.length[row] == blocks && map.prefix[row] == next);
                if (blocks <= top) { continue; }
                for (int key = 0; key < blocks; key += 64, ++next) {
                    require(map.group_for(next) == row && general.group_for(next) == row);
                    require((next - map.prefix[row]) * 64 == key);
                }
            }
            require(map.groups == count && next == map.prefix[map.groups]);
        }
    }
}

// Model a fixed captured grid replayed at every length through 160 Ki tokens
// at ratio 4. Every live score is visited exactly once, including partial
// float4 tails. The final arrival must belong to a participating slice.
void slices() {
    for (int capacity = 1; capacity <= 8; ++capacity) {
        for (int n = 1; n <= 40961; ++n) {
            const int live = live_slices(n, capacity);
            require(live > 0 && live <= capacity);
            require((live == 1) == (n <= 4096 || capacity == 1));
            require((live - 1) * 4096 < n && (live == capacity || live * 4096 >= n));
            int next = 0;
            for (int j = 0; j < live; ++j) {
                const int begin = slice_begin(n, j, live), end = slice_begin(n, j + 1, live);
                require(begin == next && begin % 4 == 0 && end > begin && end <= n);
                next = end;
            }
            require(next == n);
        }
    }
}

void partitions(bool ssd) {
    unsetenv("INFERNIX_RTX_QSA_MAP");
    const bool enabled = infernix::rtx_feature("INFERNIX_RTX_QSA_MAP");
    require(enabled == ssd);
    for (int width : {4, 5, 8, 16, 31, 32, 63, 64, 65, 96, 128, 1536}) {
        for (int begin : {0, 128, 256, 1536}) {
            for (int n = 1; n <= 128; ++n) {
                const int limit = std::min({n, width, 64});
                const auto tiles = score_tiles(begin, n, width, limit, enabled);
                int seen = 0;
                for (int i = 0; i < tiles.count; ++i) {
                    require(tiles.first[i] == seen && tiles.columns[i] > 0 && tiles.columns[i] <= 64);
                    const int row = (begin + seen) / width;
                    seen += tiles.columns[i];
                    require((begin + seen - 1) / width == row);
                }
                require(seen == n && tiles.compact_map == (ssd && tiles.count <= 2));
                if (tiles.compact_map) {
                    const auto packed = tiles.pair();
                    require(packed.left + packed.right == n && (packed.right != 0) == (tiles.count == 2));
                    for (int i = 0; i < tiles.count; ++i) {
                        require(packed.start(i) == tiles.first[i] && packed.size(i) == tiles.columns[i]);
                    }
                }
            }
        }
    }
    setenv("INFERNIX_RTX_QSA_MAP", "0", 1);
    require(!score_tiles(0, 128, 1536, 64, infernix::rtx_feature("INFERNIX_RTX_QSA_MAP")).compact_map);
}
void prompt_groups() {
    // At ratio 4 a final incomplete block stays dense, as in the
    // device predicate. A context capacity is never proof of live length.
    for (int ratio : {4, 16}) {
        for (int keys = 0; keys <= 8192; ++keys) {
            require(dense_prompt(1, 1536, keys, 163840, ratio, 2048) ==
                    (keys >= 1536 && keys < 2048 + ratio));
        }
    }
    require(!dense_prompt(2, 128, 256, 163840, 4, 2048));
    require(!dense_prompt(1, 128, 1024, 512, 4, 2048));
    for (int width : {1, 8, 127, 128, 129, 255, 256, 257, 512, 1024, 1535, 1536, 2048, 4096}) {
        require(!prompt_pairs(2, width));
        const int planes = prompt_pairs(1, width) ? 2 : 1;
        require((planes == 2) == (width % 256 == 0));
        std::vector<int> seen(width);
        for (int begin = 0; begin < width; begin += 128 * planes) {
            const int count = std::min(128, width - begin);
            for (int bins : {kCompactScoreBins, kFullScoreBins}) {
                const MmaScorePass pass{nullptr, planes * std::min(width, 128), bins, planes};
                require(pass.clear_words(count) == pass.width + bins * std::min(planes * 128, width - begin));
                if (planes == 2) { require(pass.clear_words(count) / 256 - 1 == bins); }
            }
            const auto descriptor = score_tiles(begin, count, width, 64, true);
            require(descriptor.compact_map);
            const auto pair = descriptor.pair();
            for (int plane = 0; plane < planes; ++plane) {
                for (int tile = 0; tile < descriptor.count; ++tile) {
                    for (int j = 0; j < pair.size(tile); ++j) {
                        const int first = MmaScorePass::offset(plane);
                        const int col = first + pair.start(tile) + j;
                        require(col >= 128 * plane && col < 128 * (plane + 1));
                        ++seen.at(begin + col);
                    }
                }
            }
        }
        require(std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }));
    }
}

void histogram() {
    int previous = 0;
    for (unsigned prefix = 0; prefix < 2048; ++prefix) {
        for (unsigned low : {0U, 0xfffffU}) {
            const unsigned bits = (prefix << 20) | low | 0x80000000U;
            const int bin = histogram_bin<kCompactScoreBins>(bits);
            require(histogram_bin<kFullScoreBins>(bits) == static_cast<int>(prefix));
            require(previous <= bin && bin < kCompactScoreBins && bin - previous <= 1);
            previous = bin;
        }
    }
    require(previous == kCompactScoreBins - 1);

    // Independent descending score / ascending ID sort. Exercise one
    // oversubscribed bin, ordinary distributions, ties and all zeros.
    for (float scale : {0.f, 0x1p-50f, 1.f, 0x1p50f}) {
        constexpr int count = 18750, top = 512;
        std::vector<float> scores(count);
        std::vector<int> direct(count), chosen, tied;
        std::array<int, kCompactScoreBins> hist{};
        const auto bucket = [&](int id) {
            return histogram_bin<kCompactScoreBins>(std::bit_cast<std::uint32_t>(scores[id]) | 0x80000000U);
        };
        std::iota(direct.begin(), direct.end(), 0);
        for (const int id : direct) {
            scores[id] = scale * static_cast<float>((id * 217 + 5) % 127);
            ++hist[bucket(id)];
        }
        const auto better = [&](int a, int b) {
            return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
        };
        int bin = kCompactScoreBins - 1, needed = top;
        while (needed > hist[bin]) { needed -= hist[bin--]; }
        for (const int id : direct) {
            if (bucket(id) > bin) { chosen.push_back(id); }
            if (bucket(id) == bin) { tied.push_back(id); }
        }
        require(scale == 1.f || tied.size() > 4096);
        std::partial_sort(tied.begin(), tied.begin() + needed, tied.end(), better);
        chosen.insert(chosen.end(), tied.begin(), tied.begin() + needed);
        std::partial_sort(direct.begin(), direct.begin() + top, direct.end(), better);
        direct.resize(top);
        std::sort(direct.begin(), direct.end());
        std::sort(chosen.begin(), chosen.end());
        require(chosen == direct);
    }
}
} // namespace

int main(int argc, char**) {
    partitions(argc == 1);
    jobs();
    slices();
    histogram();
    prompt_groups();
}
