#pragma once

#include "artifact/materializer.h"
#include "core/read_only_file.h"

#include <cstddef>
#include <memory>
#include <unordered_map>
#include <vector>

namespace infernix::models::qwen3_5 {

struct VisionOverlayLayout;

// The existing overlay rebases prepared weight views by offset. A direct overlay
// reserves an address range for this arithmetic, with no mapped weight pages. Only
// the layer stream may resolve the range, using the validated file extents below.
struct VisionFile {
    struct Extent {
        const ReadOnlyFile* file;
        std::uint64_t offset, at, bytes;
    };
    artifact::MaterializedArtifact geometry;
    const std::byte* base = nullptr;
    std::size_t bytes = 0;
    std::vector<std::unique_ptr<ReadOnlyFile>> files;
    std::unordered_map<std::size_t, std::vector<Extent>> objects;

    VisionFile(const artifact::Reader& reader, artifact::MaterializationPlan&& plan);
};

// Partition only the pinned objects accounted for by the tower. If any other
// pinned object appears, leave it to the SSD loader's normal refusal.
[[nodiscard]] artifact::MaterializationPlan detach_vision_file(
    artifact::MaterializationPlan& main, const VisionOverlayLayout& layout);

} // namespace infernix::models::qwen3_5
