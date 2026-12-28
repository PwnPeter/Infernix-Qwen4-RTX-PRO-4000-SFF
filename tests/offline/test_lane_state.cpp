// Host-only binding and addressing. No device, stream, page allocator or
// CUDA copies. Back the actual table, state and replay views with CPU bytes.
#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"
#include "core/paged_kv_cache.h"
#include "models/qwen4_exp/program/pair_width.h"
#include "ops/kernel/paged_kv_address.cuh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace {
using namespace infernix;
using models::qwen4_exp::detail::VerifyShape;

void require(bool ok, const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}

void table_rows() {
    constexpr int capacity = 163840 / kPagedKVPageSize;
    LayoutBuilder layout;
    const auto tables = plan_kv_execution_tables(layout, {capacity, 2});
    alignas(256) std::array<std::int32_t, 2 * capacity> storage;
    const auto matrix = tables.block_tables.bind({storage.data(), sizeof(storage)});
    // Deliberately noncontiguous synthetic leases. Both lanes use precisely
    // the same logical positions, on even and odd physical pages.
    for (int lane = 0; lane < 2; ++lane) {
        auto* row = static_cast<std::int32_t*>(matrix.slice(1, lane, 1).data);
        for (int p = 0; p < capacity; ++p) { row[p] = p * 2 + lane; }
    }
    for (int lane = 0; lane < 2; ++lane) {
        const auto* row = storage.data() + lane * matrix.ne[0];
        for (int p = 0; p < 75008; ++p) {
            const int physical = 2 * (p / 64) + lane;
            require(ops::paged_kv_physical_page(row, p) == physical, "cross-lane KV page");
            for (int h : {0, 1}) {
                const auto token = (physical * 2 + h) * 64 + p % 64;
                require(ops::paged_kv_element_offset<128, 2>(row, h, p, 127) == 128 * token + 127 &&
                        ops::paged_kv_element_offset<16, 2>(row, h, p, 15) == 16 * token + 15,
                        "NVFP4 K/V code or scale escaped its row");
            }
        }
    }
}

void replay(DType dtype) {
    constexpr int layers = 3;
    LayoutBuilder layout;
    const auto states = plan_linear_attention_state_pool(layout, {
        .layers = layers, .conv_channels = 8192, .conv_width = 3, .value_heads = 32,
        .value_head_dim = 128, .key_head_dim = 128, .slot_count = 2, .recurrent_dtype = dtype});
    const auto plan = plan_gdn_replay_records(layout, {layers, 2, 8, 8192, 16, 32, 128, 128});
    const auto bytes = layout.finish(256);
    std::unique_ptr<void, decltype(&std::free)> host(std::aligned_alloc(256, bytes), std::free);
    if (!host) { throw std::bad_alloc(); }
    const DeviceSpan span{host.get(), bytes};
    LinearAttentionStatePool live(span, states);
    GdnReplayRecords records(span, plan);
    for (int layer = 0; layer < layers; ++layer) {
        for (int lane = 0; lane < 2; ++lane) {
            const auto code = 1 + layer * 2 + lane;
            for (auto v : {live.conv_slot(layer, lane), live.recurrent_slot(layer, lane)}) {
                std::memset(v.data, code, v.bytes());
            }
        }
    }
    for (int a = 2; a <= 8; ++a) {
        for (int b = 1; b <= 8; ++b) {
            const auto shape = VerifyShape::order(a, b);
            const auto view = records.narrowed(shape.width);
            for (int l = 0; l < layers; ++l) {
                const auto v = view.layer(l, 2);
                for (auto plane : {v.conv, v.key, v.value, v.gate}) {
                    const auto column = plane.bytes() / (2 * shape.width);
                    std::memset(plane.data, 0xff, plane.bytes());
                    for (int row = 0; row < 2; ++row) {
                        auto* start = static_cast<std::byte*>(plane.data) + row * shape.width * column;
                        std::memset(start, 1 + 2 * l + shape.row(row), shape.size(row) * column);
                    }
                }
            }
            // Read back through the independent all-layer record view. A
            // shorter second row must retain poison after its valid prefix.
            for (auto plane : {view.conv, view.key, view.value, view.gate}) {
                const int outer = plane.ne[3] == 1 ? 2 : 3;
                for (int l = 0; l < layers; ++l) {
                    for (int lane = 0; lane < 2; ++lane) {
                        const int row = a < b ? 1 - lane : lane;
                        const auto slice = plane.slice(outer, 2 * l + row, 1);
                        const auto used = slice.bytes() / shape.width * (lane ? b : a);
                        const auto* p = static_cast<const unsigned char*>(slice.data);
                        require(std::all_of(p, p + used, [=](int v) { return v == 1 + 2 * l + lane; }) &&
                                std::all_of(p + used, p + slice.bytes(), [](int v) { return v == 255; }),
                                "GDN record crossed a layer, lane or masked column");
                    }
                }
            }
        }
    }
    for (int l = 0; l < layers; ++l) {
        const auto v = live.layer_view(l);
        for (auto plane : {v.conv, v.recurrent}) {
            const auto* p = static_cast<const unsigned char*>(plane.data);
            for (std::size_t i = 0; i < plane.bytes(); ++i) {
                require(p[i] == 1 + 2 * l + int(i >= plane.bytes() / 2), "live GDN slot aliased");
            }
        }
    }
}
} // namespace

int main() {
    table_rows();
    replay(infernix::DType::FP16);
    replay(infernix::DType::FP32);
    std::cout << "KV addressing and packed GDN host views passed\n";
}
