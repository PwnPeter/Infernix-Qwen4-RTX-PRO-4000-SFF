#include "core/arena.h"
#include "core/device.h"
#include "core/weight.h"
#include "infernix/ops/gated_rmsnorm.h"
#include "infernix/ops/gdn_input_proj.h"
#include "infernix/ops/linear_swiglu.h"
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/silu_mul.h"
#include "ops/linear/linear_test_common.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

using namespace infernix;
using namespace infernix::test;

// The signed RHT16 is absorbed into the independent logical weight oracle. Small
// dyadic controls also have an exact FP64 dot and BF16 result for both reductions.
INFERNIX_OP_TEST(gdn_control) {
    constexpr int k = 2048, q = 8192, z = 4096, n = 64, cap = 16;
    constexpr auto a16 = ops::LinearPolicy::A16Only;
    constexpr std::array<int, 12> rows{0, 1, 127, 2047, 2048, 4095, 4096, q - 1, q, q + 1, q + 127, q + z - 1};
    const auto packed = linear::make_nvfp4_rht16_weight(q + z, k, 811U);
    const auto logical = quantized_weight::materialize_rows_fp32(packed, rows);
    auto dw = to_device(packed.payload);
    const Weight parent = packed.device_weight(dw.p);
    std::mt19937 gen(40811);
    std::vector<std::uint16_t> x(k * cap), controls(k * n);
    for (auto& v : x) { v = f32_to_bf16((int(gen() % 17) - 8) * 0.125F); }
    for (auto& v : controls) { v = f32_to_bf16((int(gen() % 33) - 16) / 128.F); }
    auto dx = to_device(x), dc = to_device(controls);
    const Weight control = linear::make_bf16_weight(n, k, 817U).device_weight(dc.p);
    DeviceBuffer a(q * cap * 2), b(z * cap * 2), c(n * cap * 2);
    DeviceBuffer ra(a.bytes), rb(b.bytes), rc(c.bytes);
    DeviceBuffer scratch(k * cap * 2), raw(dx.bytes);
    DeviceArena arena(DeviceSpan{scratch.p, scratch.bytes});
    auto dw_norm = to_device(std::vector<std::uint16_t>(k, f32_to_bf16(1.f)));
    Tensor norm(dw_norm.p, DType::BF16, {k});
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    int failures = 0;
    for (int t = 2; t <= cap; ++t) {
        Tensor input(dx.p, DType::BF16, {k, t});
        Tensor qkv(a.p, DType::BF16, {q, t}), gate(b.p, DType::BF16, {z, t}), ab(c.p, DType::BF16, {n, t});
        Tensor q0(ra.p, DType::BF16, {q, t}), z0(rb.p, DType::BF16, {z, t}), ab0(rc.p, DType::BF16, {n, t});
        const auto verify = [&](const std::vector<std::uint16_t>& represented, int replay) {
            ops::gdn_input_proj(input, parent, q0, z0, a16, arena, nullptr);
            ops::linear(input, control, ab0, nullptr);
            cuda_synchronize();
            const auto qa = from_device<std::uint16_t>(a, t * q), za = from_device<std::uint16_t>(b, t * z);
            const auto actual = from_device<std::uint16_t>(c, t * n);
            const auto finite = [](auto v) { return std::isfinite(bf16_to_f32(v)); };
            if (!std::all_of(qa.begin(), qa.end(), finite) || !std::all_of(za.begin(), za.end(), finite) ||
                !std::all_of(actual.begin(), actual.end(), finite) ||
                qa != from_device<std::uint16_t>(ra, t * q) || za != from_device<std::uint16_t>(rb, t * z) ||
                actual != from_device<std::uint16_t>(rc, t * n)) {
                std::cerr << "GDN control changed a replay, gate or control bit at T=" << t << " replay=" << replay << '\n';
                ++failures;
            }
            std::vector<double> got, expected;
            for (int col = 0; col < t; ++col) {
                for (int r = 0; r < n; ++r) {
                    double acc = 0;
                    for (int i = 0; i < k; ++i) {
                        acc += double(bf16_to_f32(represented[k * col + i])) * bf16_to_f32(controls[r * k + i]);
                    }
                    if (f32_to_bf16(float(acc)) != actual[col * n + r]) { ++failures; }
                }
                for (std::size_t r = 0; r < rows.size(); ++r) {
                    double acc = 0;
                    for (int i = 0; i < k; ++i) { acc += double(bf16_to_f32(represented[k * col + i])) * logical[k * r + i]; }
                    expected.push_back(acc);
                    got.push_back(bf16_to_f32(rows[r] < q ? qa[col * q + rows[r]] : za[col * z + rows[r] - q]));
                }
            }
            failures += verify_reduction("GDN control parent", got, expected, {1. / 256, 1. / 256, 2. / 256});
        };
        dx.copy_from_host(x.data(), dx.bytes);
        ops::gdn_input_proj_control(input, parent, control, qkv, gate, ab, arena, nullptr);
        verify(x, 0);

        // A real producer in the captured stream exercises the programmatic
        // edge into the joint grid. Unit-magnitude input with unit gain and
        // epsilon 1e-6 rounds back to the same BF16 signs after RMSNorm.
        Tensor source(raw.p, DType::BF16, {k, t});
        cudaGraph_t graph;
        cudaGraphExec_t executable;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        ops::rmsnorm(source, norm, 1.e-6f, false, input, stream);
        ops::gdn_input_proj_control(input, parent, control, qkv, gate, ab, arena, stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        std::vector<std::uint16_t> signs(t * k);
        for (int run = 1; run <= 3; ++run) {
            for (auto& v : signs) { v = f32_to_bf16((gen() & 1) ? 1.f : -1.f); }
            raw.copy_from_host(signs.data(), signs.size() * sizeof(signs[0]), 0, stream);
            for (DeviceBuffer* buffer : {&dx, &scratch, &a, &b, &c}) { buffer->fill(0xff, stream); }
            CUDA_CHECK(cudaGraphLaunch(executable, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (from_device<std::uint16_t>(dx, t * k) != signs) { ++failures; }
            verify(signs, run);
        }
        CUDA_CHECK(cudaGraphExecDestroy(executable));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    return failures;
}

// Run with INFERNIX_SSD_ONLY_WEIGHTS=1. The primary oracle reads the represented
// BF16 operands and independently decoded weights. Also require exact agreement
// with the unmodified two-launch composition at every output, including tails.
INFERNIX_OP_TEST(gdn_pair) {
    constexpr int n = 2048, k = 4096, d = 128, capacity = 1536;
    constexpr auto policy = ops::LinearPolicy::A16Only;
    constexpr auto route = ops::LinearRoutes::Nvfp4A4Pair;
    constexpr float eps = 1.e-6f;
    DeviceContext device;
    auto packed = linear::make_nvfp4_weight(n, k, 709U);
    constexpr std::array<int, 12> rows{0, 1, 63, 64, 127, 128, 511, 512, 973, 1024, 1927, n - 1};
    const auto weight = quantized_weight::materialize_rows_fp32(packed, rows);
    auto storage = to_device(packed.payload);
    const Weight w = packed.device_weight(storage.p);
    std::mt19937 gen(400060);
    std::vector<std::uint16_t> x(k * capacity), z(x.size()), norm(d);
    for (auto& v : norm) { v = f32_to_bf16(0.5f + (gen() % 256) / 256.f); }
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = f32_to_bf16(i < k ? 0.f : (int(gen() % 385) - 192) / 128.f);
        z[i] = f32_to_bf16((int(gen() % 513) - 256) / 64.f);
    }
    auto dx = to_device(x), dz = to_device(z), dn = to_device(norm);
    Tensor scale(dn.p, DType::BF16, {d});
    DeviceBuffer temp(2 * k * capacity), fused(2 * n * capacity), composed(2 * n * capacity);
    DeviceArena arena(ops::linear_workspace_capacity_bytes(w.qtype, n, k, policy, 52, capacity));
    int failures = 0;
    for (int t : {52, 127, 128, 129, 255, 256, 257, capacity}) {
        if (!ops::linear_gated_rmsnorm_supported(w, scale, d, policy, route, t)) { return 1; }
        Tensor input(dx.p, DType::BF16, {k, t}), gate(dz.p, DType::BF16, {k, t});
        Tensor mid(temp.p, DType::BF16, {d, k / d * t});
        Tensor out(fused.p, DType::BF16, {n, t}), ref(composed.p, DType::BF16, {n, t});
        for (auto kind : {ops::RmsGate::Silu, ops::RmsGate::Sigmoid}) {
            ops::linear_gated_rmsnorm(input, gate, scale, d, kind, eps, w, out, policy, arena, nullptr, route);
            ops::gated_rmsnorm(input.view({d, k / d * t}), scale, gate.view({d, k / d * t}),
                               kind, eps, mid, device.execution_view().on_stream(nullptr));
            ops::linear(mid.view({k, t}), w, ref, policy, arena, nullptr, route);
            cuda_synchronize();
            const auto bits = from_device<std::uint16_t>(fused, n * t);
            if (bits != from_device<std::uint16_t>(composed, n * t)) {
                std::cerr << "GDN pair differed from the composed route at T=" << t << '\n';
                ++failures;
            }
            std::vector<double> actual, expected;
            for (int col : {0, 1, 63, 64, 127, 128, 255, t - 1}) {
                if (col >= t) { continue; }
                std::vector<double> u(k);
                for (int h = 0; h < k; h += d) {
                    const int base = k * col + h;
                    double sum = 0;
                    for (int j = 0; j < d; ++j) {
                        const double v = bf16_to_f32(x[base + j]);
                        sum += v * v;
                    }
                    const double inv = 1. / std::sqrt(sum / d + eps);
                    for (int j = 0; j < d; ++j) {
                        const double g = bf16_to_f32(z[base + j]);
                        const double act = (kind == ops::RmsGate::Silu ? g : 1.) / (1. + std::exp(-g));
                        const double y = bf16_to_f32(x[base + j]) * inv * bf16_to_f32(norm[j]) * act;
                        u[h + j] = bf16_to_f32(f32_to_bf16(static_cast<float>(y)));
                    }
                }
                for (std::size_t i = 0; i < rows.size(); ++i) {
                    double dot = 0;
                    for (int j = 0; j < k; ++j) { dot += weight[i * k + j] * u[j]; }
                    expected.push_back(dot);
                    actual.push_back(bf16_to_f32(bits[n * col + rows[i]]));
                }
            }
            // Same A4 criterion as linear_test_common.cpp.
            failures += verify_reduction("GDN output pair", actual, expected, {0.16, 1. / 256., 0.16});
        }
    }
    return failures;
}

INFERNIX_OP_TEST(shared_down_pair) {
    constexpr int n = 2048, k = 512, capacity = 1536;
    constexpr auto policy = ops::LinearPolicy::A16Only;
    constexpr auto route = ops::LinearRoutes::Nvfp4A4Pair;
    auto packed = linear::make_nvfp4_weight(n, k, 791U);
    constexpr std::array<int, 12> rows{0, 1, 63, 64, 127, 128, 511, 512, 973, 1024, 1927, n - 1};
    const auto weight = quantized_weight::materialize_rows_fp32(packed, rows);
    auto storage = to_device(packed.payload);
    const Weight w = packed.device_weight(storage.p);
    std::mt19937 gen(400061);
    std::vector<std::uint16_t> gate_up(2 * k * capacity);
    for (std::size_t i = 2 * k; i < gate_up.size(); ++i) {
        gate_up[i] = f32_to_bf16((int(gen() % 513) - 256) / 128.f);
    }
    auto pair = to_device(gate_up);
    DeviceBuffer temp(2 * k * capacity), fused(2 * n * capacity), composed(2 * n * capacity);
    DeviceArena arena(ops::linear_workspace_capacity_bytes(w.qtype, n, k, policy, 52, capacity));
    int failures = 0;
    for (int t : {52, 127, 128, 129, 255, 256, 257, capacity}) {
        if (!ops::linear_swiglu_down_supported(w, policy, route, t)) { return 1; }
        Tensor input(pair.p, DType::BF16, {2 * k, t}), mid(temp.p, DType::BF16, {k, t});
        Tensor out(fused.p, DType::BF16, {n, t}), ref(composed.p, DType::BF16, {n, t});
        ops::linear_swiglu_down(input, w, out, policy, arena, nullptr, route);
        ops::silu_mul(input.slice(0, 0, k), input.slice(0, k, k), mid, nullptr);
        ops::linear(mid, w, ref, policy, arena, nullptr, route);
        cuda_synchronize();
        const auto bits = from_device<std::uint16_t>(fused, n * t);
        if (bits != from_device<std::uint16_t>(composed, n * t)) {
            std::cerr << "Shared down pair differed from the composed route at T=" << t << '\n';
            ++failures;
        }
        std::vector<double> actual, expected;
        for (int col : {0, 1, 63, 64, 127, 128, 255, t - 1}) {
            if (col >= t) { continue; }
            std::array<double, k> product{};
            for (int j = 0; j < k; ++j) {
                const int base = 2 * k * col + j;
                const double g = bf16_to_f32(gate_up[base]);
                const double v = g / (1. + std::exp(-g)) * bf16_to_f32(gate_up[base + k]);
                product[j] = bf16_to_f32(f32_to_bf16(static_cast<float>(v)));
            }
            for (std::size_t i = 0; i < rows.size(); ++i) {
                double dot = 0;
                for (int j = 0; j < k; ++j) { dot += weight[i * k + j] * product[j]; }
                expected.push_back(dot);
                actual.push_back(bf16_to_f32(bits[n * col + rows[i]]));
            }
        }
        failures += verify_reduction("shared down pair", actual, expected, {0.16, 1. / 256., 0.16});
    }
    return failures;
}
