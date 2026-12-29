// Production SIMT and MMA selection over a captured pass with changing device positions.
// A one-hot BF16 query picks one positive integer coordinate. Sorting these
// exact scores (all share the same scale) gives independent block IDs and ties.
#include "core/device.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"
#include "ops/qsa/qsa_select.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <vector>

using namespace infernix;
using namespace infernix::test;

INFERNIX_OP_TEST(qsa_map) {
    constexpr ops::QsaGeometry geometry{.heads = 16, .kv_heads = 2, .head_dim = 256,
        .index_heads = 4, .index_head_dim = 128, .rotary_dim = 64, .budget = 2048, .ratio = 4,
        .theta = 1.e7f, .eps = 1.e-6f};
    constexpr int context = 163840, pages = context / 64, blocks = context / 4, top = 512;
    const auto value = [](int row, int block, int feature) {
        const int score = 1 + (block * 13 + 19 * row) % 127;
        return feature ? 128 - score : score;
    };
    // Two disjoint interleaved page leases, looked up in reverse row order.
    std::vector<int> tables(2 * pages);
    std::vector<std::uint16_t> pooled(2 * blocks * 128);
    for (int r = 0; r < 2; ++r) {
        for (int p = 0; p < pages; ++p) { tables[r * pages + p] = 2 * p + r; }
        for (int b = 0; b < blocks; ++b) {
            const int offset = ((b / 16 * 2 + r) * 16 + b % 16) * 128;
            for (int d : {0, 1}) { pooled[offset + d] = f32_to_bf16(float(value(r, b, d))); }
        }
    }
    auto dt = to_device(tables), dk = to_device(pooled), dr = to_device(std::vector<int>{1, 0});
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    int failures = 0;
    struct Case { int width, last; bool mma; bool extra = false; };
    for (const auto [width, last, mma, extra] : std::array{
             Case{1, 1, false}, Case{3, 2, false}, Case{8, 1, true}, Case{64, 63, true},
             Case{64, 64, true}, Case{65, 64, true}, Case{128, 128, true}, Case{96, 65, false},
             Case{256, 0, true}, Case{256, 0, true, true}, Case{512, 0, true, true}, Case{1536, 0, true, true}}) {
        const int n = width + last;
        std::vector<std::uint16_t> queries(n * 4 * 128);
        // Preserve the exact order while forcing the low and high tail
        // bins past 4096 candidates on long rows, alongside ordinary rows.
        for (int c = 0; c < n; ++c) {
            const float scale = c % 3 == 0 ? 0x1p-50f : c % 3 == 1 ? 0x1p50f : 1.f;
            queries[c * 4 * 128 + (c & 1)] = f32_to_bf16(scale);
        }
        auto dq = to_device(queries);
        DeviceBuffer pos(n * 4), ids(n * top * 4), counts(n * 4);
        ops::QsaBatch batch{.block_tables = Tensor(dt.p, DType::I32, {pages, 2}),
            .table_rows = Tensor(dr.p, DType::I32, {last ? 2 : 1}), .positions = Tensor(pos.p, DType::I32, {n}),
            .batch = last ? 2 : 1, .width = width, .update_tails = !last, .tail_width = last == width ? 0 : last};
        const auto bytes = ops::detail::qsa_select_scratch_bytes(geometry, n, context) +
                           (extra ? ops::qsa_prompt_extra_bytes(geometry, batch, context) : 0);
        GuardedDeviceBuffer scratch(bytes);
        const auto select = [&] {
            ops::detail::qsa_select(Tensor(dq.p, DType::BF16, {128, 4, n}),
                Tensor(dk.p, DType::BF16, {32, 64, 1, 2 * pages}), batch, geometry, context,
                scratch.data(), scratch.bytes(), {static_cast<int*>(ids.p), static_cast<int*>(counts.p)},
                stream, {}, mma);
        };
        std::vector<int> positions(n, 0);
        pos.fill(0, stream);
        if (!last) {
            std::iota(positions.begin(), positions.end(), 2051 - n);
            pos.copy_from_host(positions.data(), pos.bytes, 0, stream);
            counts.fill(0x55, stream);
            batch.eager_keys = 2051;
            select();
            batch.eager_keys = 0;
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (from_device<int>(counts, n) != std::vector<int>(n, -1)) { ++failures; }
        }
        select(); // set kernel attributes before capturing
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaGraph_t graph;
        cudaGraphExec_t executable;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        select();
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        for (auto [a, b] : {std::pair{0, 64}, {0, 75000}, {72929, 0}, {2049, 2047},
                            {1923, 0}, {16259, 0}, {16383, 16387}, {32767, 8191}, {75000, 72929}, {131075, 16383}}) {
            CUDA_CHECK(cudaMemsetAsync(scratch.data(), 0xff, scratch.bytes(), stream));
            for (int c = 0; c < n; ++c) { positions[c] = c < width ? a + c : b + c - width; }
            pos.copy_from_host(positions.data(), pos.bytes, 0, stream);
            counts.fill(0x55, stream);
            ids.fill(0xff, stream);
            CUDA_CHECK(cudaGraphLaunch(executable, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto used = from_device<int>(counts, n), got = from_device<int>(ids, n * top);
            for (int c = 0; c < n; ++c) {
                const int length = (positions[c] + 1) / 4;
                if (length <= top) {
                    if (used[c] != -1) { ++failures; }
                    continue;
                }
                std::vector<int> expected(length);
                std::iota(expected.begin(), expected.end(), 0);
                std::partial_sort(expected.begin(), expected.begin() + top, expected.end(), [&](int i, int j) {
                    const int x = value(c < width, i, c & 1), y = value(c < width, j, c & 1);
                    return x == y ? i < j : x > y;
                });
                expected.resize(top);
                std::sort(expected.begin(), expected.end());
                if (used[c] != top || !std::equal(expected.begin(), expected.end(), got.begin() + c * top)) {
                    ++failures;
                }
            }
        }
        failures += scratch.verify_guards("QSA selection scratch");
        CUDA_CHECK(cudaGraphExecDestroy(executable));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    if (failures) { std::cerr << "QSA map counts or selected blocks differed in " << failures << " columns\n"; }
    return failures;
}
