#pragma once

#include "ops/qsa/qsa_select.h"

#include <algorithm>
#include <cstdint>

namespace infernix::ops::detail {

constexpr int kFullScoreBins = 2048;
constexpr int kCompactScoreBins = 512;

// For nonnegative ordered scores the high bit is constant. Keep the
// exponent and three significand bits in the middle, coalescing both tails
// monotonically. Every key in the threshold bin still goes to full radix
// selection, including ties and the unbuffered large-bin case.
template <int Bins>
__host__ __device__ __forceinline__ int histogram_bin(std::uint32_t ordered) {
    static_assert(Bins == kFullScoreBins || Bins == kCompactScoreBins);
    const int prefix = static_cast<int>((ordered >> 20) & (kFullScoreBins - 1));
    if constexpr (Bins == kFullScoreBins) { return prefix; }
    const int centered = prefix - (kFullScoreBins - Bins) / 2;
    return centered < 0 ? 0 : centered >= Bins ? Bins - 1 : centered;
}

// Two complete 128-column groups may share a launch. Each y-plane
// keeps its own pair of 64-column tiles and independently reads positions.
// Never infer a bound from an address, allocation size or captured value.
constexpr bool prompt_pairs(int batch, int width) {
    return batch == 1 && width >= 2 * kQsaSelectGroupColumns && width % (2 * kQsaSelectGroupColumns) == 0;
}

constexpr bool dense_prompt(int batch, int width, int keys, int max_context, int ratio, int budget) {
    return batch == 1 && width > 1 && keys >= width && keys <= max_context && keys / ratio <= budget / ratio;
}

struct MmaScorePass {
    std::uint32_t* state;
    int width; // arrival counters in the launch, followed by width * bins words
    int bins;
    int planes;

    [[nodiscard]] constexpr int clear_words(int n) const { return width + planes * n * bins; }
    __host__ __device__ static constexpr int offset(int plane) { return plane * kQsaSelectGroupColumns; }
};

constexpr int kScoreTileColumns = 16; // columns of one row scored from one key read
constexpr int kMmaKeyTile  = 64;
constexpr int kMmaMaxTiles = 64; // at width >= 4, a 128-column pass has at most 34 row tiles

// Keep the maximum grid fixed for graph replay. Each live column
// independently elects a prefix of that grid using its actual length.
constexpr int kSliceBlocks = 4096;
__host__ __device__ __forceinline__ int live_slices(int blocks, int capacity) {
    const int needed = 1 + (blocks - 1) / kSliceBlocks; // called only for sparse, nonempty columns
    return needed < capacity ? needed : capacity;
}

// First block of slice s of S over n blocks; multiples of 4 so float4 loads stay aligned.
__host__ __device__ __forceinline__ int slice_begin(int n, int s, int slices) {
    if (s >= slices) { return n; }
    return static_cast<int>((static_cast<std::int64_t>(n) * s / slices) & ~std::int64_t{3});
}

// The launch descriptor for at most two tiles fits in eight bytes. No
// positions are captured here. The kernel reads them afresh on replay.
struct ScorePair {
    int left, right;
    __host__ __device__ int start(int i) const { return i ? left : 0; }
    __host__ __device__ int size(int i) const { return i ? right : left; }
};

static_assert(sizeof(ScorePair) == 8);

struct ScoreTiles {
    std::int32_t count = 0;
    bool compact_map = false;
    std::uint8_t first[kQsaSelectGroupColumns];   // first column, counted from the group's first
    std::uint8_t columns[kQsaSelectGroupColumns]; // at most 64 for MMA, always within one row

    __host__ __device__ int start(int i) const { return first[i]; }
    __host__ __device__ int size(int i) const { return columns[i]; }
    [[nodiscard]] ScorePair pair() const { return {columns[0], count == 2 ? columns[1] : 0}; }
};
static_assert(kQsaSelectGroupColumns <= 256, "ScoreTiles stores group-relative columns in bytes");

inline ScoreTiles score_tiles(std::int32_t begin, std::int32_t columns, std::int32_t width,
                              std::int32_t max_tile_cols = kScoreTileColumns, bool compact = false) {
    ScoreTiles tiles{};
    for (std::int32_t c = 0; c < columns;) {
        const std::int32_t t       = begin + c;
        const std::int32_t row_end = (t / width + 1) * width;
        const std::int32_t n       = std::min({max_tile_cols, columns - c, row_end - t});
        tiles.first[tiles.count]   = static_cast<std::uint8_t>(c);
        tiles.columns[tiles.count] = static_cast<std::uint8_t>(n);
        ++tiles.count;
        c += n;
    }
    tiles.compact_map = compact && tiles.count <= 2 && max_tile_cols <= 64;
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

    __host__ __device__ __forceinline__ void compact(int count, int a, int b, int top) {
        groups = count;
        length[0] = a;
        length[1] = b;
        prefix[0] = 0;
        prefix[1] = tasks(a, top);
        prefix[2] = prefix[1] + tasks(b, top);
    }

    __host__ __device__ __forceinline__ int group_for(int job) const {
        // A dense first row has prefix[1] == 0. For a single row,
        // prefix[1] is the job bound, so no valid job selects row one.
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
