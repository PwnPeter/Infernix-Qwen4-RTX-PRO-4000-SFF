// Exercise the production wrappers with real Tensor descriptors. Replace only
// the CUDA launch boundary so no driver, device or VisionTower weights are needed.
#include "infernix/ops/add_bias.h"
#include "ops/launcher/add_bias.h"
#include "ops/common/vision_qkv.h"

#include <array>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace infernix;

int residuals = 0, tanh_calls = 0, exact_calls = 0, rotary_calls = 0;
const void* source = nullptr;
void* destination = nullptr;

void require(bool ok) {
    if (!ok) { throw std::runtime_error("VisionTower bias dispatch"); }
}

template <class Error = std::invalid_argument, class F>
void rejects(F fn) {
    try { fn(); }
    catch (const Error&) { return; }
    throw std::runtime_error("accepted invalid VisionTower bias operands");
}
} // namespace

namespace infernix::ops::detail {
void add_bias_launch(const Tensor&, Tensor&, cudaStream_t) { throw std::runtime_error("unexpected split launch"); }
void add_bias_residual_add_launch(const Tensor&, const Tensor& y, Tensor& x, cudaStream_t) {
    require(y.data == source && x.data == destination);
    ++residuals;
}
void add_bias_gelu_launch(const Tensor&, Tensor& x, GeluMode mode, cudaStream_t) {
    require(x.data == destination);
    ++(mode == GeluMode::Tanh ? tanh_calls : exact_calls);
}
void add_bias_vision_rope_launch(const Tensor&, const Tensor&, Tensor& qkv, cudaStream_t) {
    require(qkv.data == destination);
    ++rotary_calls;
}
} // namespace infernix::ops::detail

int main() {
    constexpr int h = 1152, patches = 256;
    std::vector<std::uint16_t> bias(4608), proj(h * patches), state(4304 * patches);
    source = proj.data();
    destination = state.data();
    Tensor b(bias.data(), DType::BF16, {h});
    Tensor y(proj.data(), DType::BF16, {h, patches});
    Tensor x(state.data(), DType::BF16, {h, patches});
    // [S,H] and [1,S,H] in the model are [H,S] and [H,S,1] in Tensor.
    // Separate descriptors with identical extents crashed before any launch.
    ops::add_bias_residual_add(b, y, x, nullptr);
    auto batch = x.view({h, patches, 1});
    ops::add_bias_residual_add(b, y, batch, nullptr);
    auto tiled = x.view({h, 8, 8, 4});
    ops::add_bias_residual_add(b, y.view({h, 16, 16}), tiled, nullptr);
    ops::add_bias_residual_add(b, y.view({h, patches, 1}), x, nullptr);
    auto reject = [&](const Tensor& other) { rejects([&] { ops::add_bias_residual_add(b, other, x, nullptr); }); };
    reject(y.view({576, 512})); // equal count with a different bias period
    reject(y.slice(1, 0, patches - 1));
    auto bad = y;
    bad.nb[1] += 2;
    reject(bad);
    bad = y;
    bad.data = nullptr;
    reject(bad);
    bad = y;
    bad.dtype = DType::FP32;
    reject(bad);
    bad = y;
    bad.ne[2] = -1;
    reject(bad);
    bad.ne[2] = bad.ne[3] = std::numeric_limits<std::int32_t>::max();
    rejects<std::overflow_error>([&] { ops::add_bias_residual_add(b, bad, x, nullptr); });
    rejects([&] { ops::add_bias_residual_add(b.view({576, 2}), y, x, nullptr); });
    auto empty_x = x, empty_y = y;
    empty_x.ne[1] = empty_y.ne[1] = 0;
    ops::add_bias_residual_add(b, empty_y, empty_x, nullptr);
    Tensor up(state.data(), DType::BF16, {4304, patches});
    Tensor hidden(state.data(), DType::BF16, {4608, patches / 4});
    ops::add_bias_gelu(Tensor(bias.data(), DType::BF16, {4304}), up, ops::GeluMode::Tanh, nullptr);
    ops::add_bias_gelu(Tensor(bias.data(), DType::BF16, {4608}), hidden, ops::GeluMode::Exact, nullptr);
    rejects([&] { ops::add_bias_gelu(b, up, ops::GeluMode::Tanh, nullptr); });
    rejects([&] { ops::add_bias_gelu(b, x, static_cast<ops::GeluMode>(42), nullptr); });
    Tensor qkv(state.data(), DType::BF16, {3456, patches});
    Tensor qb(bias.data(), DType::BF16, {3456});
    std::vector<std::int32_t> coords(2 * patches);
    Tensor positions(coords.data(), DType::I32, {patches, 2});
    ops::add_bias_vision_rope(qb, positions, qkv, nullptr);
    rejects([&] { ops::add_bias_vision_rope(qb, positions.view({2, patches}), qkv, nullptr); });
    rejects([&] { ops::add_bias_vision_rope(qb, positions.slice(1, 0, 1), qkv, nullptr); });
    rejects([&] { ops::add_bias_vision_rope(b, positions, x, nullptr); });
    positions.nb[1] += 4;
    rejects([&] { ops::add_bias_vision_rope(qb, positions, qkv, nullptr); });
    require(rotary_calls == 1);

    // Every output is owned exactly once, across the two axial frequency
    // ranges, both halves of all heads and the unrotated V plane.
    std::array<int, 3456> owners{};
    for (int tid = 0; tid < ops::detail::VisionQkv::threads; ++tid) {
        const auto lane = ops::detail::VisionQkv::slice(tid);
        require(lane.first / 72 == lane.second / 72 && lane.second - lane.first == 36);
        require(lane.first % 72 == lane.frequency && lane.frequency + 3 < 36);
        require(lane.second < 2304 && lane.value >= 2304);
        for (int first : {lane.first, lane.second, lane.value}) {
            require(first % 4 == 0);
            for (int j = 0; j < 4; ++j) { ++owners.at(first + j); }
        }
    }
    for (int count : owners) { require(count == 1); }
    require(residuals == 4 && tanh_calls == 1 && exact_calls == 1);
}
