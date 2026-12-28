// The serial fallback in ReadOnlyFile always gives the consumer the first
// buffer. Require multi-buffer completion from the production direct reader
// under the default Podman policy, including reuse of its Linux AIO context.
#include "core/read_only_file.h"
#include "core/ssd_weights.h"
#include "test_temp_path.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <set>
#include <stdexcept>

namespace {
constexpr std::size_t page = 4096;
constexpr std::size_t blocks = 64;
struct Fixture {
    std::filesystem::path path = infernix::test::unique_temp_path("astra-aio.bin");
    ~Fixture() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};
std::byte value(std::size_t block, std::size_t i) {
    return std::byte((block * 37 + i * 19 + (i >> 8)) & 255U);
}
} // namespace

int main() try {
    if (!infernix::ssd_only_weights()) { throw std::runtime_error("direct-only mode required"); }
    Fixture input;
    std::ofstream out(input.path, std::ios::binary);
    for (std::size_t b = 0; b < blocks; ++b) {
        std::array<std::byte, page> bytes;
        for (std::size_t i = 0; i < page; ++i) { bytes[i] = value(b, i); }
        out.write(reinterpret_cast<const char*>(bytes.data()), page);
    }
    out.close();
    if (!out) { throw std::runtime_error("could not write AIO fixture"); }
    infernix::ReadOnlyFile file(input.path, infernix::FileMapping::None);
    alignas(page) std::array<std::byte, 16 * page> ring;
    std::array<std::uint64_t, blocks> offsets;
    for (std::size_t b = 0; b < blocks; ++b) { offsets[b] = (b * 17 % blocks) * page; }
    for (int pass = 0; pass < 2; ++pass) {
        std::array<bool, blocks> seen{};
        std::set<const std::byte*> buffers;
        file.read_direct_blocks(offsets, page, ring, [&](std::size_t index, std::span<const std::byte> bytes) {
            if (seen.at(index) || bytes.size() != page) { throw std::runtime_error("invalid completion"); }
            seen[index] = true;
            buffers.insert(bytes.data());
            for (std::size_t i = 0; i < bytes.size(); ++i) {
                if (bytes[i] != value(offsets[index] / page, i)) { throw std::runtime_error("wrong page data"); }
            }
        });
        if (std::find(seen.begin(), seen.end(), false) != seen.end()) { throw std::runtime_error("missing page"); }
        if (buffers.size() < 2) { throw std::runtime_error("serial direct I/O fallback under stock seccomp"); }
        std::printf("PASS Linux AIO direct read, %zu blocks over %zu ring buffers\n", blocks, buffers.size());
        // The same kernel AIO lease also serves retained anchor batches.
        // Duplicated and out-of-order offsets must land at their input index.
        for (auto n : {1U, 7U, 16U}) {
            auto batch = offsets;
            batch[n - 1] = batch[0];
            ring.fill(std::byte{0xa5});
            file.read_direct_blocks(std::span(batch).first(n), page, ring, {});
            for (std::size_t j = 0; j < n; ++j) {
                for (std::size_t i = 0; i < page; ++i) {
                    if (ring[j * page + i] != value(batch[j] / page, i)) {
                        throw std::runtime_error("incorrect retained AIO block");
                    }
                }
            }
        }
        bool refused = false;
        try { file.read_direct_blocks(offsets, page, ring, {}); }
        catch (const std::invalid_argument&) { refused = true; }
        if (!refused) { throw std::runtime_error("retained batch overran its ring"); }
        std::reverse(offsets.begin(), offsets.end());
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
