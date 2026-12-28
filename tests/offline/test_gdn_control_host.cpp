// Host model of the two experimental 35B control grids. The dyadic products
// sum exactly in FP32, even with a different MMA reduction tree. This tests
// addresses, masking and arithmetic, not hardware scheduling or graph replay.
#include "models/qwen4_exp/execution/gdn_control.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using infernix::models::qwen4_exp::execution::GdnControlWidths;
constexpr int K = 2048, N = 64;
constexpr float poison = std::numeric_limits<float>::quiet_NaN();

void require(bool ok, const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}

float bf16(float x) {
    require(std::isfinite(x), "non-finite operand");
    auto bits = std::bit_cast<std::uint32_t>(x);
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return std::bit_cast<float>(bits & 0xffff0000U);
}

void routes() {
    constexpr auto main = "INFERNIX_RTX_GDN_CONTROL", pair = "INFERNIX_RTX_GDN_CONTROL_PAIR";
    for (const char* enabled : {"", "0", "1"}) {
        for (const char* extended : {"", "0", "1"}) {
            if (*enabled) { setenv(main, enabled, 1); } else { unsetenv(main); }
            if (*extended) { setenv(pair, extended, 1); } else { unsetenv(pair); }
            const GdnControlWidths policy;
            for (int t = 0; t <= 17; ++t) {
                const bool expected = *enabled == '1' && t >= 2 && (t <= 8 || (*extended == '1' && t <= 16));
                require(policy.accepts(t) == expected, "GDN control width escaped opt-in");
            }
        }
    }
}

using Data = std::vector<float>;

void store(Data& out, int i, float value) {
    require(std::isnan(out.at(i)), "duplicate write");
    out[i] = bf16(value);
}

void rotation(const Data& x, int tokens) {
    Data out(x.size(), poison);
    const int first = tokens <= 8 ? 32 : 8, threads = tokens <= 8 ? 64 : 32;
    const int end = first + tokens * (tokens <= 8 ? 2 : 4);
    for (int block = first; block < end; ++block) {
        for (int tid = 0; tid < threads; ++tid) {
            const int base = ((block - first) * threads + tid) * 16;
            float v[16];
            for (int i = 0; i < 16; ++i) { v[i] = ((0xB4D2 >> i) & 1) ? -x.at(base + i) : x.at(base + i); }
            for (int d = 1; d < 16; d *= 2) {
                for (int i = 0; i < 16; ++i) {
                    if (i & d) { continue; }
                    const float a = v[i], b = v[i + d];
                    v[i] = a + b;
                    v[i + d] = a - b;
                }
            }
            for (int i = 0; i < 16; ++i) { store(out, base + i, v[i] * .25f); }
        }
    }
    // Independent signed Walsh matrix, in input order.
    constexpr int signs[] = {1,-1,1,1,-1,1,-1,-1,1,1,-1,1,-1,-1,1,-1};
    for (int i = 0; i < tokens * K; ++i) {
        double dot = 0;
        for (unsigned j = 0; j < 16; ++j) {
            dot += signs[j] * double(x[(i & ~15) + j]) * (std::popcount(i & j) % 2 ? -1 : 1);
        }
        require(out[i] == bf16(float(dot / 4)), "RHT16 sign, coverage or rounding");
    }
}

void skinny(const Data& x, const Data& w, Data& ab, int tokens) {
    for (int block = 0; block < 32; ++block) {
        for (int warp = 0; warp < 2; ++warp) {
            const int row = block * 2 + warp;
            for (int t = 0; t < tokens; ++t) {
                std::array<float, 32> acc{};
                for (int lane = 0; lane < 32; ++lane) {
                    for (int i = 0; i < 8; ++i) {
                        for (int j = 0; j < 8; ++j) {
                            const int k = (lane + 32 * i) * 8 + j;
                            acc[lane] = std::fma(w.at(row * K + k), x.at(t * K + k), acc[lane]);
                        }
                    }
                }
                for (int step = 16; step; step >>= 1) {
                    const auto prev = acc;
                    for (int l = 0; l < 32; ++l) { acc[l] += prev[l ^ step]; }
                }
                store(ab, t * N + row, acc[0]);
            }
        }
    }
}

void mma(const Data& x, const Data& w, Data& ab, int tokens) {
    constexpr int bk = 128, tiles = K / bk;
    for (int block = 0; block < 8; ++block) {
        const int m = (block >> 1) * 16, t = (block & 1) * 8;
        std::array<float, 24 * bk> buf[3];
        int ready[3]{-1,-1,-1};
        const auto stage = [&](int slot, int tile) {
            require(ready[slot] == -1, "premature stage reuse");
            ready[slot] = tile;
            buf[slot].fill(poison);
            for (int lane = 0; lane < 32; ++lane) {
                for (int r = lane >> 4; r < 24; r += 2) {
                    const int col = (lane & 15) * 8, token = t + r - 16;
                    for (int j = 0; j < 8; ++j) {
                        const int k = tile * bk + col + j;
                        auto& v = buf[slot].at(r * bk + (col ^ ((r & 7) << 3)) + j);
                        require(std::isnan(v), "aliased shared write");
                        v = r < 16 ? w.at((m + r) * K + k) : token < tokens ? x.at(token * K + k) : 0;
                    }
                }
            }
        };
        for (int s = 0; s < 3; ++s) { stage(s, s); }
        float acc[32][4]{};
        for (int tile = 0; tile < tiles; ++tile) {
            const int slot = tile % 3;
            require(ready[slot] == tile, "stale shared tile");
            const auto load = [&](int r, int k) {
                return buf[slot].at(r * bk + (k & ~63) + ((((k >> 3) & 7) ^ (r & 7)) << 3) + (k & 7));
            };
            for (int lane = 0; lane < 32; ++lane) {
                for (int j = 0; j < 4; ++j) {
                    const int row = lane / 4 + (j / 2) * 8, col = (lane % 4) * 2 + (j & 1);
                    for (int k = 0; k < bk; ++k) {
                        acc[lane][j] += load(row, k) * load(16 + col, k);
                    }
                }
            }
            ready[slot] = -1;
            if (tile + 3 < tiles) { stage(slot, tile + 3); }
        }
        for (int lane = 0; lane < 32; ++lane) {
            for (int j = 0; j < 4; ++j) {
                const int row = m + (lane >> 2) + (j >> 1) * 8;
                const int token = t + (lane & 3) * 2 + (j & 1);
                if (token < tokens) { store(ab, token * N + row, acc[lane][j]); }
                else { require(acc[lane][j] == 0, "tail was not zero filled"); }
            }
        }
    }
}

void gates(float a, float b, float bias, float log_a) {
    const float u = a + bias;
    const float g = -std::exp(log_a) * (u > 20.f ? u : std::log1p(std::exp(u)));
    const float beta = 1.f / (1.f + std::exp(-b));
    const double v = double(a) + bias;
    const double exact = -std::exp(double(log_a)) * (std::max(v, 0.) + std::log1p(std::exp(-std::abs(v))));
    const double expected = .5 * (1. + std::tanh(.5 * b));
    require(std::isfinite(g) && std::abs(g - exact) <= 5.e-7 * (1 + std::abs(exact)), "gate decay");
    require(std::isfinite(beta) && std::abs(beta - expected) < 2.e-7, "gate update");
}
} // namespace

int main() {
    routes();
    std::mt19937 rng(40811);
    Data w(N * K);
    for (float& v : w) { v = bf16((int(rng() % 33) - 16) / 128.f); }
    for (int t = 1; t <= 16; ++t) {
        Data x(K * t), ab(N * t, poison);
        for (float& v : x) { v = bf16((int(rng() % 129) - 64) / 8.f); }
        rotation(x, t);
        if (t <= 8) { skinny(x, w, ab, t); } // T=1 is a composed arithmetic control.
        else { mma(x, w, ab, t); }
        for (int c = 0; c < t; ++c) {
            for (int r = 0; r < N; ++r) {
                double ref = 0;
                for (int k = 0; k < K; ++k) { ref += double(x[c * K + k]) * w[r * K + k]; }
                require(ab[c * N + r] == bf16(float(ref)), "BF16 control disagrees with FP64 dot");
            }
            for (int h = 0; h < 32; ++h) {
                gates(ab[c * N + h], ab[c * N + 32 + h], (h - 16) * .5f, (h - 16) * .25f);
            }
        }
    }
    for (float u : {-128.f, -20.f, 0.f, 19.875f, 20.f, 20.125f, 128.f}) { gates(u, -u, 0, 1); }
    std::cout << "GDN opt-in, T=1..16 BF16 control, rotation, masked fragments and gates passed\n";
}
