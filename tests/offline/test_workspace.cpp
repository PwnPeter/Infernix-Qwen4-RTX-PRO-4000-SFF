#include "models/qwen4_exp/execution/forward.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

using namespace infernix;
namespace q4 = infernix::models::qwen4_exp;
using q4::execution::Forward;

int main() {
    // Synthetic H=2048, NVFP4 GDN/QSA, W4A4, top-8. Exercise the real resource queries
    // including the device's SM count. This is the forward arena, not total process VRAM.
    q4::TextConfig c;
    c.hidden_size = 2048;
    c.gdn = {.key_heads = 16, .key_head_dim = 128, .value_heads = 32, .value_head_dim = 128, .conv_kernel = 4};
    c.attention = {.heads = 16, .kv_heads = 2, .head_dim = 256};
    c.moe = {.experts = 256, .top_k = 8, .intermediate = 512, .shared_intermediate = 512};
    c.hc = {.streams = 4, .rank = 256};
    c.qsa = {.index_heads = 4, .index_head_dim = 128, .budget = 2048, .compress_ratio = 4};
    c.rope.theta = 1e6F;
    c.rope.rotary_dim = 64;
    c.rms_norm_eps = 1.e-6F;
    c.ple.embed_dim = 4096;
    const auto geometry = q4::execution::qsa_geometry(c);
    constexpr auto storage = KvCacheStorage::Nvfp4Group16;
    constexpr int context = 163840;
    const auto capacity = Forward::workspace_bytes(c, 1536, context, storage);
    for (int columns : {1, 2, 4, 6, 8, 9, 12, 16, 17, 128, 512, 1024, 1535, 1536}) {
        const auto qsa = ops::qsa_attention_workspace_bytes(geometry, columns, context, storage);
        const auto moe = Forward::moe_workspace_bytes(c, columns, ops::offloaded_moe::WideA16::kExact);
        const auto size = Forward::workspace_bytes(c, columns, context, storage);
        if (size < std::max(moe, qsa) || size > capacity) {
            throw std::runtime_error("forward capacity does not cover the call");
        }
    }
    std::printf("%zu\n", capacity);
}
