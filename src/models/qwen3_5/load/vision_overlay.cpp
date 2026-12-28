#include "models/qwen3_5/load/vision_overlay.h"

#include "models/qwen3_5/load/bindings.h"
#include "models/qwen3_5/load/vision_file.h"
#include "artifact/reader.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace infernix::models::qwen3_5 {
namespace {

// Pinned byte placement (offset, size) for each object, from the materialization plan.
struct PinnedRangeIndex {
    std::unordered_map<std::size_t, std::pair<std::size_t, std::size_t>> by_object;

    explicit PinnedRangeIndex(const artifact::MaterializationPlan& plan) {
        by_object.reserve(plan.pinned_objects.size());
        for (const artifact::PinnedPlacement& placement : plan.pinned_objects) {
            by_object.emplace(placement.object.index,
                              std::make_pair(static_cast<std::size_t>(placement.offset),
                                             static_cast<std::size_t>(placement.bytes)));
        }
    }

    std::pair<std::size_t, std::size_t> lookup(artifact::ObjectHandle handle) const {
        const auto it = by_object.find(handle.index);
        if (it == by_object.end()) {
            throw std::logic_error("vision overlay group tensor is not pinned");
        }
        return it->second;
    }
};

constexpr std::size_t kStagingAlignment = 256;
// Every staged object starts 16-byte aligned, as its kernels' vector loads and bulk copies require.
// Most objects are whole multiples of 16 bytes, so they pack unpadded; an nvfp4_rg16_v1 matrix (the
// FP4-Local vision MLP and merger) ends 4 bytes past its unit plane's 256-byte boundary.
constexpr std::size_t kObjectAlignment = 16;

std::size_t staging_align(std::size_t bytes) {
    return (bytes + kStagingAlignment - 1) / kStagingAlignment * kStagingAlignment;
}

std::vector<artifact::ObjectHandle>
objects_for(const std::vector<loading::PendingWeight>& pending, WeightId id) {
    std::vector<artifact::ObjectHandle> out;
    for (const auto& part : pending.at(id.index).reference.binding.parts) { out.push_back(part.object); }
    return out;
}

// Stage a group's distinct objects in the order listed, recording each object's pinned and
// staged offsets. Objects shared by several bindings (for example a fused qkv) are staged once.
VisionOverlayGroup build_group(const PinnedRangeIndex& index,
                               const std::vector<artifact::ObjectHandle>& handles) {
    VisionOverlayGroup group;
    std::vector<std::size_t> seen;
    seen.reserve(handles.size());
    std::size_t staging = 0;
    for (const artifact::ObjectHandle handle : handles) {
        if (std::find(seen.begin(), seen.end(), handle.index) != seen.end()) { continue; }
        seen.push_back(handle.index);
        const auto [pinned, bytes] = index.lookup(handle);
        staging = (staging + kObjectAlignment - 1) / kObjectAlignment * kObjectAlignment;
        group.segments.push_back(VisionOverlaySegment{pinned, staging, bytes});
        staging += bytes;
    }
    group.bytes = staging;
    return group;
}

} // namespace

artifact::MaterializationPlan detach_vision_file(artifact::MaterializationPlan& main,
                                                   const VisionOverlayLayout& layout) {
    std::unordered_map<std::size_t, std::size_t> segments;
    const auto visit = [&](const VisionOverlayGroup& group) {
        for (const auto& segment : group.segments) {
            const auto [it, inserted] = segments.emplace(segment.pinned_offset, segment.bytes);
            if (!inserted && it->second != segment.bytes) { throw std::logic_error("inconsistent vision segment"); }
        }
    };
    visit(layout.prelude);
    visit(layout.merger);
    for (const auto& layer : layout.layers) { visit(layer); }
    if (segments.empty() || segments.size() != main.pinned_objects.size()) {
        throw std::invalid_argument("SSD vision requires exactly the tower's host placements");
    }
    for (const auto& object : main.pinned_objects) {
        const auto it = segments.find(object.offset);
        if (it == segments.end() || it->second != object.bytes || object.offset > main.pinned_capacity_bytes ||
            object.bytes > main.pinned_capacity_bytes - object.offset) {
            throw std::invalid_argument("SSD vision placement differs from its tower segment");
        }
        segments.erase(it);
    }
    artifact::MaterializationPlan file;
    file.source = main.source;
    file.object_count = main.object_count;
    file.pinned_capacity_bytes = std::exchange(main.pinned_capacity_bytes, 0);
    file.pinned_objects.swap(main.pinned_objects);
    return file;
}

VisionFile::VisionFile(const artifact::Reader& reader, artifact::MaterializationPlan&& plan) {
    bytes = plan.pinned_capacity_bytes;
    if (plan.pinned_objects.empty() || !bytes) { throw std::invalid_argument("empty direct tower"); }
    const auto first = plan.pinned_objects.front();
    files.resize(reader.directory().files.size());
    for (const auto& placement : plan.pinned_objects) {
        const auto& tensor = reader.directory().tensor(placement.object);
        auto& extents = objects[placement.offset];
        for (const auto& seg : reader.segments(tensor.offset, placement.bytes)) {
            auto& file = files.at(seg.file_index);
            if (!file) { file = std::make_unique<ReadOnlyFile>(reader.file_path(seg.file_index), FileMapping::None); }
            extents.push_back({file.get(), seg.file_offset, seg.destination_offset, seg.bytes});
        }
    }
    // Normal geometry binding validates each object and reads any NVFP4 divisor.
    geometry = artifact::materialize_geometry(reader, std::move(plan));
    base = geometry.pinned_parent(first.object).data - first.offset;
}

VisionOverlayLayout make_vision_overlay_layout(const artifact::MaterializationPlan& plan,
                                               const std::vector<artifact::ObjectHandle>& prelude,
                                               const std::vector<std::vector<artifact::ObjectHandle>>& layers,
                                               const std::vector<artifact::ObjectHandle>& merger) {
    const PinnedRangeIndex index(plan);
    VisionOverlayLayout out;
    out.prelude = build_group(index, prelude);
    out.layers.reserve(layers.size());
    for (const auto& handles : layers) {
        VisionOverlayGroup group = build_group(index, handles);
        out.slot_bytes           = std::max(out.slot_bytes, group.bytes);
        out.layers.push_back(std::move(group));
    }
    out.merger        = build_group(index, merger);
    out.staging_bytes = staging_align(out.prelude.bytes) + staging_align(out.merger.bytes) +
                        2 * staging_align(out.slot_bytes);
    return out;
}

VisionOverlayLayout compute_vision_overlay_layout(const ModelWeights& weights,
                                                  const std::vector<loading::PendingWeight>& pending,
                                                  const artifact::MaterializationPlan& plan) {
    if (!weights.vision) { throw std::logic_error("vision overlay layout requires vision weights"); }
    const VisionWeights& vision = *weights.vision;
    const auto handles = [&](std::initializer_list<WeightId> ids) {
        std::vector<artifact::ObjectHandle> out;
        for (const WeightId id : ids) {
            auto part = objects_for(pending, id);
            out.insert(out.end(), part.begin(), part.end());
        }
        return out;
    };
    std::vector<std::vector<artifact::ObjectHandle>> layers;
    layers.reserve(vision.layers.size());
    for (const VisionBlockWeights& s : vision.layers) {
        layers.push_back(handles({s.norm1.weight, s.norm1.bias, s.norm2.weight, s.norm2.bias, s.query, s.key, s.value,
                                  s.query_bias, s.key_bias, s.value_bias, s.output, s.output_bias, s.fc1, s.fc1_bias,
                                  s.fc2, s.fc2_bias}));
    }
    return make_vision_overlay_layout(
        plan, handles({vision.patch_embedding, vision.patch_embedding_bias, vision.position_embedding}), layers,
        handles({vision.merger_norm.weight, vision.merger_norm.bias, vision.merger_fc1, vision.merger_fc1_bias,
                 vision.merger_fc2, vision.merger_fc2_bias}));
}

} // namespace infernix::models::qwen3_5
