#include "artifact/fixture.h"
#include "artifact/formats.h"
#include "artifact/reader.h"
#include "artifact/views.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/weight_input.h"
#include "models/qwen3_5/execution/vision_weight_stream.h"
#include "models/qwen3_5/load/vision_file.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <string_view>

using namespace infernix;
namespace vision = infernix::models::qwen3_5;
namespace vx = vision::execution;
using infernix::test::artifact_fixture::require;

int main(int argc, char** argv) {
    const bool file_only = argc == 2 && std::string_view(argv[1]) == "--file";
    require(argc == 1 || file_only, "usage: astra_vision_file [--file]");
    // A real v3 split artifact. Its unaligned first split intersects a small parent,
    // the second intersects an RG16 matrix larger than both upload slots together.
    test::artifact_fixture::Fixture f;
    const std::vector<std::uint64_t> shape{2048, 4608};
    const auto g = weight_geometry(QType::NVFP4_MUL, QuantLayout::Rg16, shape);
    constexpr std::size_t at = 4096;
    f.payload.resize(at + g.bytes);
    for (std::size_t k = 0; k < g.bytes; ++k) { f.payload[at + k] = std::byte((k * 17 + k / 4096) % 251); }
    test::artifact_fixture::put_word(f.payload, at + g.divisor_offset, 0x3f800000, 4);
    f.root["objects"].push_back({{"id", "tower"}, {"kind", "tensor"}, {"shape", shape},
                                  {"format", artifact::format_name(QType::NVFP4_MUL)},
                                  {"layout", artifact::layout_name(QuantLayout::Rg16)},
                                  {"offset", at}, {"bytes", g.bytes}});
    f.root["bindings"]["tower"] = {{"object", "tower"}};
    f.root["files"][1]["payload_bytes"] = 8701;
    f.root["files"][2]["payload_bytes"] = f.payload.size() - 9201;
    f.write();

    vision::VisionOverlayAssets assets;
    vx::VisionParameters host;
    {
        artifact::Reader reader(f.entry);
        artifact::Binder binder(reader);
        const auto matrix = reader.find("q5"), small = reader.find("divisors"), tower = reader.find("tower");
        binder.require_pinned(matrix);
        binder.require_pinned(small);
        const auto ref = binder.parameter("tower", shape, artifact::Residency::HostPinned);
        auto plan = std::move(binder).finish();
        assets.layout = vision::make_vision_overlay_layout(plan, {matrix}, {{tower}, {small}, {matrix}, {tower}},
                                                           {small});
        auto incomplete = assets.layout;
        incomplete.layers.clear();
        bool refused = false;
        try { (void)vision::detach_vision_file(plan, incomplete); } catch (const std::invalid_argument&) {
            refused = true;
        }
        require(refused, "an unrelated pinned object entered the direct overlay");
        assets.file = std::make_shared<vision::VisionFile>(reader, vision::detach_vision_file(plan, assets.layout));
        require(plan.pinned_objects.empty() && !plan.pinned_capacity_bytes, "permanent pinned allocation");
        assets.pinned_block = assets.file->base;
        assets.pinned_bytes = assets.file->bytes;
        const auto& weights = assets.file->geometry;
        const auto view = artifact::bind_view(ref, weights);
        const auto native = ops::prepare_linear_weight(ops::WeightInput{view});
        require(native.weight.weight_multiplier == 1.0F, "NVFP4 multiplier was lost");
        host.layers.resize(4);
        host.patch_embedding.weight.payload = weights.pinned_parent(matrix).data;
        host.layers[0].fc1.weight = native.weight;
        host.layers[1].fc1.weight.payload = weights.pinned_parent(small).data;
        host.layers[2].fc1.weight.payload = weights.pinned_parent(matrix).data;
        host.layers[3].fc1.weight = native.weight;
        host.merger_fc2.weight.payload = weights.pinned_parent(small).data;
    }
    // Check the physical bytes of every segment against the original fixture,
    // including the unaligned final page, with no CUDA context or model.
    const auto verify_file = [&](const void* ptr, std::size_t start, std::size_t bytes) {
        const auto offset = static_cast<const std::byte*>(ptr) - assets.file->base;
        std::size_t done = 0;
        alignas(4096) std::array<std::byte, 4096> page;
        for (const auto& seg : assets.file->objects.at(offset)) {
            require(seg.at == done && seg.bytes <= bytes - done, "gapped or overlapping segment");
            for (std::size_t used = 0; used < seg.bytes;) {
                const auto at = seg.offset + used;
                const auto prefix = at % page.size();
                const auto take = std::min(seg.bytes - used, page.size() - prefix);
                require(seg.file->read_direct(at - prefix, page) >= prefix + take, "short vision segment");
                require(std::equal(page.begin() + prefix, page.begin() + prefix + take, f.payload.begin() + start + done),
                        "wrong direct vision bytes");
                used += take;
                done += take;
            }
        }
        require(done == bytes, "incomplete vision tensor");
    };
    verify_file(host.patch_embedding.weight.payload, 256, 528);
    verify_file(host.layers[0].fc1.weight.payload, at, g.bytes);
    verify_file(host.merger_fc2.weight.payload, 1024, 8);
    if (file_only) {
        std::filesystem::resize_file(f.directory / "optional.bin", 4096);
        bool failed = false;
        try { verify_file(host.layers[0].fc1.weight.payload, at, g.bytes); }
        catch (const std::runtime_error&) { failed = true; }
        require(failed, "truncated vision segment was accepted");
        std::puts("PASS direct SSD vision bytes, split v3 binding, RG16 scale, EOF and truncation");
        return 0;
    }
    DeviceContext device;
    DeviceBuffer storage(assets.layout.staging_bytes);
    const auto check = [&](const void* ptr, std::size_t start, std::size_t bytes) {
        std::vector<std::byte> got(bytes);
        CUDA_CHECK(cudaMemcpyAsync(got.data(), ptr, bytes, cudaMemcpyDeviceToHost, device.stream));
        device.synchronize();
        require(std::equal(got.begin(), got.end(), f.payload.begin() + start), "bad streamed tower bytes");
    };
    for (int pass = 0; pass < 2; ++pass) {
        vx::VisionWeightStream stream(device, assets, static_cast<std::byte*>(storage.p));
        auto active = stream.window_weights(host);
        stream.prelude_ready(device.stream);
        check(active.patch_embedding.weight.payload, 256, 528);
        for (unsigned l = 0; l < 4; ++l) {
            stream.arrive(l, device.stream);
            check(active.layers[l].fc1.weight.payload, l == 1 ? 1024 : l == 2 ? 256 : at,
                  l == 1 ? 8 : l == 2 ? 528 : g.bytes);
        }
        stream.merger_ready(device.stream);
        check(active.merger_fc2.weight.payload, 1024, 8);
        stream.finish(device.stream);
        device.synchronize();
    }
    std::filesystem::resize_file(f.directory / "optional.bin", 4096);
    bool failed = false;
    try {
        vx::VisionWeightStream stream(device, assets, static_cast<std::byte*>(storage.p));
    } catch (const std::runtime_error&) { failed = true; }
    require(failed, "truncated vision segment was accepted");
    device.synchronize();
    std::puts("PASS SSD vision, split files, RG16 scale, slot reuse, two passes, truncation");
}
