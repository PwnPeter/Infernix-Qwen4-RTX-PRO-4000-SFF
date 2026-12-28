#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/read_only_file.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace infernix {

// Bounded transfer for occasional large immutable objects. A page-aligned slot is
// reused only after its H2D operation has completed. Prefix and suffix padding from
// O_DIRECT never reaches the destination, including the last partial page of a file.
class DirectUpload {
    static constexpr std::size_t kPage = 4096;
    static constexpr std::size_t kChunk = 2U << 20;
    struct Slot {
        PinnedHostBuffer storage{kChunk + kPage};
        CudaCompletionEvent copied;
        bool active = false;
        explicit Slot(const DeviceContext& device) : copied(device) {}
        ~Slot() {
            // Callers propagate failures at the normal stream boundary. The owner
            // also drains the copy stream during exception unwinding.
            if (active) {
                try { copied.synchronize(); } catch (...) {}
            }
        }
        std::byte* acquire() {
            if (active) {
                copied.synchronize();
                active = false;
            }
            const auto address = reinterpret_cast<std::uintptr_t>(storage.data());
            return static_cast<std::byte*>(storage.data()) + (kPage - address % kPage) % kPage;
        }
    };
    Slot slots_[2];
    unsigned next_ = 0;

public:
    static constexpr std::size_t kPinnedBytes = 2 * (kChunk + kPage);
    explicit DirectUpload(const DeviceContext& device) : slots_{Slot(device), Slot(device)} {}

    void copy(const ReadOnlyFile& file, std::uint64_t offset, std::byte* destination,
              std::size_t bytes, cudaStream_t stream) {
        while (bytes) {
            Slot& slot = slots_[next_++ % 2];
            std::byte* page = slot.acquire();
            const auto skip = static_cast<std::size_t>(offset % kPage);
            const auto n = std::min(bytes, kChunk - skip);
            const auto aligned = ((skip + n + kPage - 1) / kPage) * kPage;
            if (file.read_direct(offset - skip, {page, aligned}) < skip + n) {
                throw std::runtime_error("short direct weight upload");
            }
            CUDA_CHECK(cudaMemcpyAsync(destination, page + skip, n, cudaMemcpyHostToDevice, stream));
            slot.copied.record(stream);
            slot.active = true;
            offset += n;
            destination += n;
            bytes -= n;
        }
    }
};

} // namespace infernix
