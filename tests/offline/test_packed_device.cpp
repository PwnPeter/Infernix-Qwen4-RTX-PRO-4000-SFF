#include "infernix/ops/embedding.h"
#include "infernix/ops/rmsnorm_rope.h"
#include "core/device.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"
#include "infernix/ops/speculative_round.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace infernix;
using namespace infernix::test;

// Independent concatenation, including the last-token-only second lane.
// Poison both sides of the short row's unused suffix and replay a captured
// shape with changed ids to detect constants captured by value.
INFERNIX_OP_TEST(packed_verify) {
    constexpr int P = 7;
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (int w = 2; w <= P + 1; ++w) {
        for (int last = 0; last <= w; ++last) {
            const int batch = 1 + (last != 0), n = w + last;
            std::vector<int> anchors{105, 208}, start{163831, 32767}, proposals(2 * P);
            DeviceBuffer da = to_device(anchors), dp = to_device(start), dx = to_device(proposals);
            DeviceBuffer di(n * 4), dt(n * 4), dd((w - 1) * batch * 4), reverse(4);
            const Tensor order = batch == 2 ? Tensor(reverse.p, DType::I32, {1}) : Tensor{};
            Tensor ids(di.p, DType::I32, {n}), pos(dt.p, DType::I32, {n});
            Tensor drafts(dd.p, DType::I32, {w - 1, batch});
            cudaGraph_t graph;
            cudaGraphExec_t executable;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            ops::speculative_pack_verify(Tensor(da.p, DType::I32, {batch}), Tensor(dx.p, DType::I32, {P, batch}),
                                         Tensor(dp.p, DType::I32, {batch}), ids, pos, drafts, stream, order);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
            for (int run = 1; run <= 3; ++run) {
                const int reversed = batch == 2 && run == 2;
                CUDA_CHECK(cudaMemcpyAsync(reverse.p, &reversed, 4, cudaMemcpyHostToDevice, stream));
                for (int i = 0; i < 2 * P; ++i) { proposals[i] = 1000 * run + i; }
                if (run == 2) {
                    std::swap(anchors[0], anchors[1]);
                    start = {75013, 75001};
                    CUDA_CHECK(cudaMemcpyAsync(da.p, anchors.data(), da.bytes, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(dp.p, start.data(), dp.bytes, cudaMemcpyHostToDevice, stream));
                }
                CUDA_CHECK(cudaMemcpyAsync(dx.p, proposals.data(), dx.bytes, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemsetAsync(dd.p, 0xff, dd.bytes, stream));
                CUDA_CHECK(cudaGraphLaunch(executable, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<int> expected_ids, expected_pos, expected_drafts((w - 1) * batch, -1);
                for (int b = 0; b < batch; ++b) {
                    const int length = b ? last : w;
                    expected_ids.push_back(anchors[b]);
                    expected_pos.push_back(start[b]);
                    for (int i = 1; i < length; ++i) {
                        expected_pos.push_back(start[b] + i);
                        expected_ids.push_back(proposals[(b ^ reversed) * P + i - 1]);
                        expected_drafts[b * (w - 1) + i - 1] = expected_ids.back();
                    }
                }
                if (proposals != from_device<int>(dx, proposals.size()) || expected_ids != from_device<int>(di, n) || expected_pos != from_device<int>(dt, n) ||
                    expected_drafts != from_device<int>(dd, expected_drafts.size())) {
                    std::cerr << "incorrect device bridge for widths " << w << " and " << last << '\n';
                    return 1;
                }
            }
            CUDA_CHECK(cudaGraphExecDestroy(executable));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}

INFERNIX_OP_TEST(embedding_expand4) {
    constexpr int rows = 97, hidden = 2048;
    std::vector<std::uint16_t> table(rows * hidden);
    for (std::size_t i = 0; i < table.size(); ++i) { table[i] = static_cast<std::uint16_t>(i * 2917 + i / 1024); }
    DeviceBuffer storage = to_device(table);
    Weight weight{};
    weight.qtype = QType::BF16;
    weight.layout = QuantLayout::Contiguous;
    weight.payload = weight.qdata = storage.p;
    weight.payload_bytes = storage.bytes;
    weight.ndim = 2;
    weight.n = weight.shape[0] = weight.padded_shape[0] = rows;
    weight.k = weight.shape[1] = weight.padded_shape[1] = hidden;
    for (int n : {1, 2, 3, 5, 11, 16, 1536}) {
        std::vector<int> ids(n);
        for (int t = 0; t < n; ++t) { ids[t] = (rows - 1 + 11 * t) % rows; }
        DeviceBuffer id_buffer = to_device(ids);
        GuardedDeviceBuffer result(2ULL * hidden * 4 * n);
        Tensor out(result.data(), DType::BF16, {hidden * 4, n});
        ops::embedding_expand4(Tensor(id_buffer.p, DType::I32, {n}), weight, out, nullptr);
        std::vector<std::uint16_t> got(hidden * 4 * n);
        CUDA_CHECK(cudaMemcpy(got.data(), result.data(), result.bytes(), cudaMemcpyDeviceToHost));
        if (result.verify_guards("expanded embeddings")) { return 1; }
        for (int t = 0; t < n; ++t) {
            for (int s = 0; s < 4; ++s) {
                if (!std::equal(table.begin() + ids[t] * hidden, table.begin() + (ids[t] + 1) * hidden,
                                got.begin() + (t * 4 + s) * hidden)) { return 1; }
            }
        }
    }
    return 0;
}

// Independent D128 FP64 oracle, using the same pair-relative and L2
// limits as the full RMSNorm/RoPE qualification. Also require exact BF16
// identity with the composed graph after changing each lane's positions.
static bool check_rotated(const std::vector<std::uint16_t>& input, const std::vector<std::uint16_t>& weight,
                          const std::vector<std::uint16_t>& result, int heads,
                          const std::vector<int>& positions, double theta) {
    double squared_error = 0, power = 0;
    for (std::size_t base = 0; base < input.size(); base += 128) {
        double sum = 0;
        for (int j = 0; j < 128; ++j) {
            const double x = bf16_to_f32(input[base + j]);
            sum += x * x;
        }
        const double inv = 1.0 / std::sqrt(sum / 128 + 1.e-6);
        for (int j = 0; j < 64; ++j) {
            const double angle = positions[base / (128 * heads)] * std::pow(theta, -j / 64.);
            const double x = bf16_to_f32(input[base + j]) * inv * bf16_to_f32(weight[j]);
            const double y = bf16_to_f32(input[base + j + 64]) * inv * bf16_to_f32(weight[j + 64]);
            const double a = x * std::cos(angle) - y * std::sin(angle);
            const double b = y * std::cos(angle) + x * std::sin(angle);
            const double da = bf16_to_f32(result[base + j]) - a, db = bf16_to_f32(result[base + j + 64]) - b;
            if (std::max(std::abs(da), std::abs(db)) > 6.9e-3 * std::hypot(x, y)) { return false; }
            squared_error += da * da + db * db;
            power += a * a + b * b;
        }
    }
    return std::sqrt(squared_error / power) <= 1.85e-3;
}

INFERNIX_OP_TEST(embedding_masked_block) {
    constexpr int vocab = 17, hidden = 2048, mask = vocab - 1;
    std::vector<std::uint16_t> table(vocab * hidden);
    for (std::size_t i = 0; i < table.size(); ++i) { table[i] = static_cast<std::uint16_t>(i * 331 + i / hidden); }
    DeviceBuffer storage = to_device(table);
    Weight weight{};
    weight.qtype = QType::BF16;
    weight.layout = QuantLayout::Contiguous;
    weight.payload = weight.qdata = storage.p;
    weight.payload_bytes = storage.bytes;
    weight.ndim = 2;
    weight.n = weight.shape[0] = weight.padded_shape[0] = vocab;
    weight.k = weight.shape[1] = weight.padded_shape[1] = hidden;
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (int b : {1, 2, 8}) {
        for (int w : {2, 7, 8, 16}) {
            std::vector<int> anchors(b), frontiers(b), valid(b);
            DeviceBuffer da(b * 4), df(b * 4), dv(b * 4), dp(b * w * 4), dx(b * w * hidden * 2);
            Tensor a(da.p, DType::I32, {b}), f(df.p, DType::I32, {b}), v(dv.p, DType::I32, {b});
            Tensor pos(dp.p, DType::I32, {w, b}), out(dx.p, DType::BF16, {hidden, w * b});
            const auto prepared = ops::prepare_rope(128, w % 2 ? 1.e4F : 1.e7F);
            const auto pattern = [](int n, int seed) {
                std::vector<std::uint16_t> data(n);
                for (int j = 0; j < n; ++j) {
                    data[j] = f32_to_bf16(((seed * j + 3) % 521 - 260) / 128.0F);
                }
                return data;
            };
            const auto q = pattern(w * b * 2048, 41), k = pattern(w * b * 256, 83);
            const auto qw = pattern(128, 31), kw = pattern(128, 49);
            auto dqw = to_device(qw), dkw = to_device(kw);
            DeviceBuffer dr(128 * 4 * w * b), dq(2 * q.size()), dk(2 * k.size());
            Tensor rotations(dr.p, DType::FP32, {64, 2, w, b});
            Tensor qt(dq.p, DType::BF16, {128, 16, w, b}), kt(dk.p, DType::BF16, {128, 2, w, b});
            Tensor qwt(dqw.p, DType::BF16, {128}), kwt(dkw.p, DType::BF16, {128});
            try {
                ops::embedding_masked_block(a, f, v, vocab, weight, prepared, pos, rotations, out, stream);
                return 1;
            } catch (const std::invalid_argument&) {}
            cudaGraph_t graph;
            cudaGraphExec_t executable;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            ops::embedding_masked_block(a, f, v, mask, weight, prepared, pos, rotations, out, stream);
            ops::rmsnorm_rope_cached(rotations, qwt, kwt, qt, kt, stream);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
            for (int run = 0; run < 2; ++run) {
                std::vector<int> expected;
                std::vector<std::uint16_t> words;
                for (int i = 0; i < b; ++i) {
                    const int lane = run ? b - 1 - i : i;
                    anchors[i] = lane + 8 * run;
                    frontiers[i] = 163820 - 997 * lane + run;
                    valid[i] = lane % 2 ? 1 : w - run;
                    for (int j = 0; j < w; ++j) {
                        expected.push_back(frontiers[i] + std::min(j, valid[i] - 1));
                        const auto row = table.begin() + (j ? mask : anchors[i]) * hidden;
                        words.insert(words.end(), row, row + hidden);
                    }
                }
                CUDA_CHECK(cudaMemcpyAsync(da.p, anchors.data(), da.bytes, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(df.p, frontiers.data(), df.bytes, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(dv.p, valid.data(), dv.bytes, cudaMemcpyHostToDevice, stream));
                const auto reset = [&] {
                    CUDA_CHECK(cudaMemcpyAsync(dq.p, q.data(), dq.bytes, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(dk.p, k.data(), dk.bytes, cudaMemcpyHostToDevice, stream));
                };
                reset();
                CUDA_CHECK(cudaGraphLaunch(executable, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                if (expected != from_device<int>(dp, expected.size()) ||
                    words != from_device<std::uint16_t>(dx, words.size())) { return 1; }
                const auto actual_q = from_device<std::uint16_t>(dq, q.size());
                const auto actual_k = from_device<std::uint16_t>(dk, k.size());
                if (!check_rotated(q, qw, actual_q, 16, expected, prepared.theta) ||
                    !check_rotated(k, kw, actual_k, 2, expected, prepared.theta)) { return 1; }
                reset();
                ops::rmsnorm_rope(pos, qwt, kwt, prepared, qt, kt, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                if (actual_q != from_device<std::uint16_t>(dq, q.size()) ||
                    actual_k != from_device<std::uint16_t>(dk, k.size())) { return 1; }
            }
            CUDA_CHECK(cudaGraphExecDestroy(executable));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
