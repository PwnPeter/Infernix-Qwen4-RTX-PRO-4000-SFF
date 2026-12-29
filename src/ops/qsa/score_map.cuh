#pragma once

// QSA score tile descriptors and the MMA scorer's persistent work map
// (qsa_select.cu). Host-callable so the offline suite can enumerate jobs
// without a device.

#include "ops/qsa/qsa_select.h"

#include <algorithm>
#include <cstdint>

namespace infernix::ops::detail {

constexpr int kScoreTileColumns = 16; // columns of one row scored from one key read
constexpr int kMmaKeyTile       = 64;
constexpr int kMmaMaxTiles      = 64; // at width >= 4, a 128-column pass has at most 34 row tiles

// The MMA launch descriptor for at most two contiguous row tiles fits in eight bytes:
// tile 0 starts at the group's first column and tile 1 starts right after it. It holds
// no positions; the kernel reads them afresh on every (graph) replay.
struct ScorePair {
    int left, right; // right == 0: one tile
    __host__ __device__ int start(int i) const { return i ? left : 0; }
    __host__ __device__ int size(int i) const { return i ? right : left; }
};

struct ScoreTiles {
    bool compact_map = false;
    std::int32_t count = 0;
    std::uint8_t first[kQsaSelectGroupColumns];   // first column, counted from the group's first
    std::uint8_t columns[kQsaSelectGroupColumns]; // 1..max_tile_cols, all of one row

    __host__ __device__ int start(int i) const { return first[i]; }
    __host__ __device__ int size(int i) const { return columns[i]; }
    [[nodiscard]] ScorePair pair() const { return {columns[0], count == 2 ? columns[1] : 0}; }
};
static_assert(kQsaSelectGroupColumns <= 256, "ScoreTiles stores group-relative columns in bytes");
static_assert(sizeof(ScorePair) == 8, "two-tile descriptor must stay eight bytes");

// Row tiles of a column group: contiguous, never straddling a row of `width` columns.
inline ScoreTiles score_tiles(std::int32_t begin, std::int32_t columns, std::int32_t width,
                              std::int32_t max_tile_cols = kScoreTileColumns) {
    ScoreTiles tiles;
    for (std::int32_t c = 0; c < columns;) {
        const std::int32_t t       = begin + c;
        const std::int32_t row_end = (t / width + 1) * width;
        const std::int32_t n       = std::min({max_tile_cols, columns - c, row_end - t});
        tiles.first[tiles.count]   = static_cast<std::uint8_t>(c);
        tiles.columns[tiles.count] = static_cast<std::uint8_t>(n);
        ++tiles.count;
        c += n;
    }
    return tiles;
}

template <int Capacity>
struct MmaWorkMap {
    static_assert(Capacity == 2 || Capacity % 32 == 0);
    int length[Capacity];
    int prefix[Capacity + 1];
    int groups;

    __host__ __device__ static constexpr int tasks(int blocks, int top) {
        return blocks > top ? (blocks + kMmaKeyTile - 1) / kMmaKeyTile : 0;
    }

    // One or two rows with live lengths a and b. Dense rows (<= top) contribute no jobs.
    __host__ __device__ __forceinline__ void compact(int count, int a, int b, int top) {
        groups    = count;
        length[0] = a;
        length[1] = b;
        prefix[0] = 0;
        prefix[1] = tasks(a, top);
        prefix[2] = prefix[1] + tasks(b, top);
    }

    __host__ __device__ __forceinline__ int group_for(int job) const {
        // Two rows: an empty first row has prefix[1] == 0. For a single row prefix[1]
        // is the job bound, so no valid job selects row one.
        if constexpr (Capacity == 2) { return job >= prefix[1]; }
        int lo = 0, hi = groups;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (prefix[mid] <= job) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return lo;
    }
};

} // namespace infernix::ops::detail
