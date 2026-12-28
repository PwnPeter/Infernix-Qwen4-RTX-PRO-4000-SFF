#include "core/ssd_weights.h"
#include "infernix/ops/linear_swiglu.h"
#include "models/load_options.h"
#include "models/qwen4_exp/config.h"
#include "models/qwen4_exp/program/fast_paths.h"
#include "runtime/engine/model_instance.h"
#include "serve/serve_options.h"

#include <cstdio>
#include <stdexcept>

using namespace infernix;
namespace q4 = infernix::models::qwen4_exp;

void require(bool ok, const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}

int main(int argc, char** argv) {
    const auto server = serve::parse_serve_options(argc, argv);
    const auto arch = models::Architecture::Qwen4Exp;
    const auto opts = runtime::normalize_engine_options(serve::to_engine_options(server), arch);
    require(server.host == "127.0.0.1" && server.port == 18017 && server.model_id_override == "qwen4-35b-a3b", "server binding");
    require(opts.max_concurrency == 2 && opts.max_context == 163840 && opts.kv_capacity.explicit_tokens == 163840 &&
            opts.kv_cache == KvCacheStorage::Nvfp4Group16 && opts.prefill_chunk == 1536, "shared context or KV codec");
    require(opts.enable_vision && opts.expert_a4_activations && !opts.expert_tail_skip &&
            opts.ngram_residency == NgramResidency::Volume && !opts.ngram_cache_bytes && opts.expert_state_off &&
            opts.context_cache.enabled && opts.context_cache.host_capacity_bytes == (4096ULL << 20), "SSD load options");
    require(opts.speculative.backend == SpeculativeBackend::DFlash2 && opts.speculative.draft_tokens_auto &&
            opts.speculative.draft_tokens == 7 && !opts.speculative.ngram_draft_tokens &&
            opts.speculative.proposal_head == ProposalHead::Optimized && opts.use_cuda_graph, "DFlash2 contract");

    q4::TextConfig text{};
    text.hidden_size = 2048;
    text.moe.intermediate = 512;
    auto load = models::load_options(opts, arch);
    load.device_experts = true;
    const q4::FastPathConfiguration cfg{q4::DenseKernels::Nvfp4, true, opts.kv_cache, 2048};
    const auto paths = q4::select_fast_paths(cfg, text, load, false, opts);
    require(paths.selected(FastPath::DFlash2Pairs), "FastQ NVFP4 pair verification disabled");
    require(paths.selected(FastPath::ExpertA4OmmaNarrow), "resident W4A4 narrow route disabled");
    require(paths.selected(FastPath::Nvfp4A4Pair), "two-term dense prefill disabled");

    require(paths.selected(FastPath::BlockVerification) && paths.selected(FastPath::QsaPrepareFused) &&
            !paths.selected(FastPath::ScreenedLmHead) && !opts.speculative.draft_min_p.value_or(0.0F),
            "chained verification prerequisites");
    require(!rtx_ple_census() && ssd_ple_cache_bytes() == (832ULL << 20) && ssd_gpu_ple_cache_bytes() == (768ULL << 20),
            "two-tier SSD payload defaults");

    alignas(16) std::uint16_t stub[128]{};
    Tensor norm(stub, DType::BF16, {128});
    Weight projection{};
    projection.qtype = QType::NVFP4;
    projection.n = 2048;
    projection.k = 4096;
    projection.qdata = projection.scales = stub;
    projection.layout = QuantLayout::BlockScaleK16M128x4;
    projection.input_scale_divisor = 1.f;
    constexpr auto pair = ops::LinearRoutes::Nvfp4A4Pair, exact = ops::LinearRoutes::Exact;
    constexpr auto ordinary = ops::LinearPolicy::A16Only, invariant = ops::LinearPolicy::A16ColumnInvariant;
    for (bool shared : {false, true}) {
        projection.k = shared ? 512 : 4096;
        const auto supported = [&](int t, ops::LinearPolicy policy, ops::LinearRoutes routes) {
            return shared ? ops::linear_swiglu_down_supported(projection, policy, routes, t)
                          : ops::linear_gated_rmsnorm_supported(projection, norm, 128, policy, routes, t);
        };
        require(!supported(51, ordinary, pair) && supported(52, ordinary, pair) &&
                supported(128, ordinary, pair) && supported(129, ordinary, pair) &&
                supported(255, ordinary, pair) && supported(256, ordinary, pair) &&
                supported(1536, ordinary, pair) && !supported(1536, invariant, pair) &&
                !supported(1536, ordinary, exact), "NVFP4 fused pair boundaries");
        projection.layout = QuantLayout::BlockScaleK16M128x4Rht16;
        require(!supported(256, ordinary, pair), "ordinary pair fusion admitted a rotated weight");
        projection.layout = QuantLayout::BlockScaleK16M128x4;
    }

    EngineOptions scoring;
    scoring.purpose = EnginePurpose::CausalScoring;
    scoring.ngram_volume_path = opts.ngram_volume_path;
    const auto normalized = runtime::normalize_engine_options(scoring, arch);
    require(normalized.ngram_residency == NgramResidency::Volume && !normalized.context_cache.enabled &&
            !normalized.use_cuda_graph && normalized.max_concurrency == 1, "SSD scoring resolved to RAM");
    scoring.ngram_residency = NgramResidency::Ram;
    require(runtime::normalize_engine_options(scoring, arch).ngram_residency == NgramResidency::Ram,
            "explicit residency silently overwritten");
    std::puts("PASS fixed serve profile, automatic DFlash2 pairing and SSD causal scoring");
}
