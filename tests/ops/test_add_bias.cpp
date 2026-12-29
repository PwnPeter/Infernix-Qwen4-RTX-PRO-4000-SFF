#include "infernix/ops/add_bias.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

constexpr PointwiseCriterion add_bias_bf16_criterion() {
    return {/*absolute*/ 0.0, /*relative*/ 3.95e-3};
}

std::vector<std::uint16_t> encode_bf16(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t index = 0; index < values.size(); ++index) {
        bits[index] = f32_to_bf16(values[index]);
    }
    return bits;
}

std::vector<double> add_bias_oracle(const std::vector<float>& bias,
                                    const std::vector<float>& input) {
    std::vector<double> expected(input.size());
    for (std::size_t index = 0; index < input.size(); ++index) {
        expected[index] =
            static_cast<double>(input[index]) + static_cast<double>(bias[index % bias.size()]);
    }
    return expected;
}

int run_case(const char* label, std::int32_t rows, std::int32_t columns, std::uint32_t seed) {
    const std::size_t count = static_cast<std::size_t>(rows) * columns;
    std::vector<float> bias(rows), input(count);
    fill_uniform(bias, seed, -2.0f, 2.0f);
    fill_uniform(input, seed + 1, -8.0f, 8.0f);
    round_to_bf16(bias);
    round_to_bf16(input);

    const auto expected   = add_bias_oracle(bias, input);
    const auto bias_bits  = encode_bf16(bias);
    const auto input_bits = encode_bf16(input);
    GuardedDeviceBuffer device_bias(bias_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_input(input_bits.size() * sizeof(std::uint16_t));
    device_bias.copy_from_host(bias_bits.data(), device_bias.bytes());
    device_input.copy_from_host(input_bits.data(), device_input.bytes());

    Tensor bias_tensor(device_bias.data(), DType::BF16, {rows});
    Tensor input_tensor(device_input.data(), DType::BF16, {rows, columns});
    ops::add_bias(bias_tensor, input_tensor, nullptr);
    cuda_synchronize();

    int failures = verify_pointwise(label, from_device_bf16(device_input.data(), count), expected,
                                    add_bias_bf16_criterion());
    failures +=
        verify_exact("add_bias bias unchanged",
                     from_device<std::uint16_t>(device_bias.data(), bias_bits.size()), bias_bits);
    failures += device_bias.verify_guards("add_bias bias");
    failures += device_input.verify_guards("add_bias input");
    return failures;
}

int fused_case(int width, int rows, bool residual, ops::GeluMode mode) {
    const std::size_t count = static_cast<std::size_t>(width) * rows;
    std::vector<float> b(width), y(count), x(count);
    fill_uniform(b, 401, -2.f, 2.f);
    fill_uniform(y, 402, -8.f, 8.f);
    fill_uniform(x, 403, -4.f, 4.f);
    round_to_bf16(b);
    round_to_bf16(y);
    round_to_bf16(x);
    auto expected = add_bias_oracle(b, y);
    std::vector<std::uint16_t> exact(count);
    for (std::size_t i = 0; i < count; ++i) {
        const double z = bf16_to_f32(f32_to_bf16(static_cast<float>(expected[i])));
        if (residual) {
            expected[i] = x[i] + z;
            exact[i] = f32_to_bf16(static_cast<float>(expected[i]));
        } else {
            const double nonlinear = mode == ops::GeluMode::Exact ? std::erf(z / std::sqrt(2.0))
                : std::tanh(0.79788456080286535588 * (z + 0.044715 * z * z * z));
            expected[i] = 0.5 * z * (1.0 + nonlinear);
        }
    }
    const auto bias = encode_bf16(b), projection = encode_bf16(y), input = encode_bf16(residual ? x : y);
    GuardedDeviceBuffer db(bias.size() * 2), dy(count * 2), dx(count * 2);
    db.copy_from_host(bias.data(), db.bytes());
    dy.copy_from_host(projection.data(), dy.bytes());
    dx.copy_from_host(input.data(), dx.bytes());
    Tensor bt(db.data(), DType::BF16, {width}), yt(dy.data(), DType::BF16, {width, rows});
    Tensor xt(dx.data(), DType::BF16, {width, 2, rows / 2});
    if (residual) { ops::add_bias_residual_add(bt, yt, xt, nullptr); }
    else { ops::add_bias_gelu(bt, xt, mode, nullptr); }
    cuda_synchronize();
    int failures = verify_pointwise("fused bias", from_device_bf16(dx.data(), count), expected,
                                    residual ? add_bias_bf16_criterion() : PointwiseCriterion{2.e-6, 4.05e-3});
    if (residual) {
        failures += verify_exact("residual bits", from_device<std::uint16_t>(dx.data(), count), exact);
        failures += verify_exact("projection unchanged", from_device<std::uint16_t>(dy.data(), count), projection);
    }
    failures += verify_exact("bias unchanged", from_device<std::uint16_t>(db.data(), width), bias);
    return failures + db.verify_guards("bias") + dy.verify_guards("projection") + dx.verify_guards("output");
}

} // namespace

INFERNIX_OP_TEST(add_bias) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    failures += run_case("add_bias [1152,1]", 1152, 1, 101u);
    failures += run_case("add_bias [3456,64]", 3456, 64, 201u);
    failures += run_case("add_bias [4304,257]", 4304, 257, 301u);
    // The BF16x2 route (an even width that is not a multiple of 8) and the scalar route (odd).
    failures += run_case("add_bias [1154,33]", 1154, 33, 401u);
    failures += run_case("add_bias [1151,7]", 1151, 7, 501u);
    for (int w : {1152, 1151}) { failures += fused_case(w, 256, true, ops::GeluMode::Exact); }
    for (int w : {4304, 4303}) { failures += fused_case(w, 256, false, ops::GeluMode::Tanh); }
    for (int w : {4608, 4607}) { failures += fused_case(w, 64, false, ops::GeluMode::Exact); }
    std::cout << (failures ? "FAIL" : "OK") << " add_bias\n";
    return failures ? 1 : 0;
}
