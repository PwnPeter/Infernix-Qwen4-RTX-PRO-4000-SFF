#include "core/device.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

using namespace infernix;
using namespace infernix::test;

// Eight routed contributions or the single represented atomic result, then
// the shared expert, BF16 combine, BF16 injection and the two reductions.
// Dyadic operands keep every pre-cast dot exact. The inverse uses a naive
// double sum independently of the production warp tree.
INFERNIX_OP_TEST(tap_inv_rms) {
    constexpr int H = 2048, S = 4, K = 8;
    constexpr float eps = 1.e-6f;
    std::mt19937 gen(72963);
    for (const bool combined : {false, true}) {
        for (const int T : {256, 257, 1536}) {
            const int first = T == 256 ? 0 : T == 257 ? 256 : 513;
            const int experts = combined ? 1 : K;
            auto bf = [&](std::size_t n) {
                std::vector<std::uint16_t> v(n);
                for (auto& f : v) { f = f32_to_bf16((int(gen() % 129) - 64) / 32.f); }
                return v;
            };
            const auto routed = bf(H * T * experts), shared = bf(H * T), initial = bf(H * T * S);
            std::vector<float> weights(T * K), gates(T), inject(T * S);
            for (auto& w : weights) { w = (gen() % 17) / 32.f; }
            for (auto& g : gates) { g = (gen() % 17) / 16.f; }
            for (auto& i : inject) { i = (int(gen() % 17) - 8) / 8.f; }
            auto r = to_device(routed), sh = to_device(shared), res = to_device(initial);
            auto w = to_device(weights), g = to_device(gates), inj = to_device(inject);
            std::vector<std::uint16_t> sentinel(2 * H * (T - first), 0x7fc1U);
            auto mean = to_device(sentinel);
            DeviceBuffer inv(S * T * sizeof(float));
            Tensor streams(res.p, DType::BF16, {S * H, T}), rms(inv.p, DType::FP32, {S, T});
            Tensor tap = Tensor(mean.p, DType::BF16, {2 * H, T - first}).slice(0, H, H);
            ops::MoeRouting route{Tensor{}, Tensor(w.p, DType::FP32, {K, T}), Tensor(g.p, DType::FP32, {T})};
            ops::moe_combine_inject(Tensor(r.p, DType::BF16, {H, T * experts}), route,
                                    Tensor(sh.p, DType::BF16, {H, T}), Tensor(inj.p, DType::FP32, {S, T}),
                                    streams, nullptr, &tap, first, nullptr, &rms, eps);
            const auto actual = from_device<std::uint16_t>(res, initial.size());
            const auto rs = from_device<float>(inv, S * T);
            for (int t = 0; t < T; ++t) {
                std::array<double, S> sq{};
                for (int d = 0; d < H; ++d) {
                    double y = 0;
                    for (int k = 0; k < experts; ++k) {
                        const double x = bf16_to_f32(routed[(t * experts + k) * H + d]);
                        y += combined ? x : x * weights[t * K + k];
                    }
                    y += double(gates[t]) * bf16_to_f32(shared[t * H + d]);
                    const double v = bf16_to_f32(f32_to_bf16(static_cast<float>(y)));
                    double sum = 0;
                    for (int s = 0; s < S; ++s) {
                        const auto i = (t * S + s) * H + d;
                        const auto bits = f32_to_bf16(static_cast<float>(bf16_to_f32(initial[i]) + inject[t * S + s] * v));
                        if (bits != actual[i]) { std::cerr << "tap residual at " << i << '\n'; return 1; }
                        const double h = bf16_to_f32(bits);
                        sum += h;
                        sq[s] += h * h;
                    }
                    if (t >= first) { sentinel[(t - first) * 2 * H + H + d] = f32_to_bf16(float(sum / S)); }
                }
                for (int s = 0; s < S; ++s) {
                    const double ref = 1 / std::sqrt(sq[s] / H + eps);
                    if (!(std::abs(rs[t * S + s] - ref) <= 2.e-6 * ref)) {
                        std::cerr << "tap inverse RMS at " << t << ", " << s << '\n';
                        return 1;
                    }
                }
            }
            if (sentinel != from_device<std::uint16_t>(mean, sentinel.size())) {
                std::cerr << "tap window, pitch or rounded stream mean\n";
                return 1;
            }
        }
    }
    return 0;
}
