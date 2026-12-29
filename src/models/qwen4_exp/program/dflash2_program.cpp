// The DFlash2 drafter in Qwen4Exp's Program (docs/maintainer/dflash.md, Qwen3.8-Flash-Next): every
// lane keeps a context ring of the drafter's K/V for its last `window` positions, projected from the
// target's features (the stream mean of the tapped layers' completed residuals). A speculating round
// proposes once (execution::DFlash2::propose, one graph per batch size); its drafts and their laws
// are verified by sparse rejection sampling; the commit then writes the committed columns' context
// into the ring (one graph per batch size and width). Prefill calls, forced tokens and layer walks
// write their last window's context eagerly. The ring rides in prefix snapshots (the state image's
// drafter group); its contents only steer drafts, which verification accepts or rejects, so a stale
// ring costs acceptance, never output.

#include "models/qwen4_exp/program/program_impl.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::models::qwen4_exp::detail {

void ProgramImpl::allocate_dflash2(std::int32_t lanes, std::uint64_t& allocated) {
    dflash_io_ = plan_.dflash_io;
    allocate(dflash_features_, plan_.dflash_features, allocated);
    // A zero ring: every slot a proposal may read before its context lands holds finite values.
    allocate(dflash_ring_backing_, plan_.dflash_ring, allocated);
    dflash_ring_backing_.fill(0);
    dflash_ring_ = std::make_unique<CyclicKVCache>(DeviceSpan{dflash_ring_backing_.p, dflash_ring_backing_.bytes},
                                                   plan_.dflash_ring_layout);
    allocate(dflash_device_, 4ULL * dflash_io_.words, allocated);
    dflash_device_.fill(0);
    dflash_host_ = PinnedHostBuffer(4ULL * dflash_io_.words);
    proposal_configs_ = PinnedHostBuffer(sizeof(ops::SamplingConfig) * lanes);
    if (chain_enabled()) {
        proposal_ready_.emplace(device_);
        if (prime_anchors_ && rtx_feature("INFERNIX_RTX_PLE_OVERLAP") && c_.ple.heads() <= 16) {
            anchor_reader_.emplace();
            ahead_anchors_ = rtx_feature("INFERNIX_RTX_PLE_AHEAD");
            if (ahead_anchors_) { volume_.reserve_anchors(anchors_); }
            if (rtx_feature("INFERNIX_RTX_PLE_LEAD") && c_.ple.ngram.ngram_size == 3 && !volume_.resident()) {
                lead_reader_.emplace();
                volume_.reserve_lead(lead_);
                candidate_ = rtx_feature("INFERNIX_RTX_PLE_CANDIDATE");
            }
        }
        chain_graphs_.resize(VerifyShape::slots);
        packed_greedy_.resize(max_width_);
        packed_commits_.resize(VerifyShape::slots);
    }
    for (auto& drafts : dflash_drafts_) { drafts.assign(static_cast<std::size_t>(dflash_k_), 0); }
    dflash_propose_graphs_.resize(static_cast<std::size_t>(lanes));
    dflash_context_graphs_.resize(static_cast<std::size_t>(lanes) * max_width_);
}

void ProgramImpl::create_dflash2_drafter() {
    std::vector<CyclicKVCacheLayerView> ring;
    for (std::uint32_t l = 0; l < dflash_ring_->layer_count(); ++l) { ring.push_back(dflash_ring_->layer_view(l)); }
    // --lm-head-draft binds the proposal head; the drafts then read it instead of the text head.
    const ProposalHead head = parameters_.draft_head.rows ? ProposalHead::Optimized : ProposalHead::Full;
    drafter_ = std::make_unique<execution::DFlash2>(
        parameters_, *parameters_.model.config().dflash2, head, device_, *work_, std::move(ring),
        options_.max_context, static_cast<ops::ScreenedHeadCounters*>(screened_counters_.p),
        static_cast<float*>(screened_audit_logits_.p));
}

execution::DFlash2ProposalCall ProgramImpl::dflash2_proposal_call(std::int32_t batch) {
    const std::int32_t K = dflash_k_, W = K + 1;
    constexpr std::int32_t C = ops::kSparseSpeculativeCandidates;
    return {.anchors       = Tensor(dflash_device(dflash_io_.anchors), DType::I32, {batch}),
            .frontiers     = Tensor(dflash_device(dflash_io_.frontiers), DType::I32, {batch}),
            .valid_columns = Tensor(dflash_device(dflash_io_.valid), DType::I32, {batch}),
            .slots         = Tensor(dflash_device(dflash_io_.slots), DType::I32, {batch}),
            .configs       = static_cast<const ops::SamplingConfig*>(configs_.p),
            .batch         = batch,
            .width         = W,
            .ids           = Tensor(dflash_device(dflash_io_.ids), DType::I32, {W, batch}),
            .positions     = Tensor(dflash_device(dflash_io_.positions), DType::I32, {W, batch}),
            .drafts        = Tensor(dflash_device(dflash_io_.drafts), DType::I32, {K, batch}),
            .candidates    = Tensor(dflash_device(dflash_io_.candidates), DType::I32, {C, K, batch}),
            .proposal_q    = Tensor(dflash_device(dflash_io_.q), DType::FP32, {C, K, batch}),
            .confidence    = Tensor(dflash_device(dflash_io_.confidence), DType::FP32, {K, batch, guide_proposal(batch) ? 2 : 1})};
}

void ProgramImpl::dflash2_upload(std::int32_t batch) {
    upload_pinned(dflash_device_.p, dflash_host_.data(), 4ULL * dflash_io_.ids, device_.stream);
    upload_pinned(configs_.p, proposal_configs_.data(), sizeof(ops::SamplingConfig) * batch, device_.stream);
}

void ProgramImpl::dflash2_download(std::int32_t batch) {
    const auto s = device_.stream;
    const auto K = dflash_k_;
    const int planes = guide_proposal(batch) ? 2 : 1;
    // The drafts and their probabilities (adjacent regions) in one copy, plus candidates & q when
    // sampled root-fork trees are enabled.
    CUDA_CHECK(cudaMemcpyAsync(dflash_host(dflash_io_.drafts), dflash_device(dflash_io_.drafts),
                               4ULL * (dflash_io_.confidence - dflash_io_.drafts + static_cast<std::size_t>(K) * batch * planes),
                               cudaMemcpyDeviceToHost, s));
    if (sampled_dflash_drafts_ && options_.univer_trees) {
        constexpr std::int32_t C = ops::kSparseSpeculativeCandidates;
        const std::size_t law_bytes = 4ULL * C * static_cast<std::size_t>(K) * static_cast<std::size_t>(batch);
        CUDA_CHECK(cudaMemcpyAsync(dflash_host(dflash_io_.candidates), dflash_device(dflash_io_.candidates), law_bytes,
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(dflash_host(dflash_io_.q), dflash_device(dflash_io_.q), law_bytes,
                                   cudaMemcpyDeviceToHost, s));
    }
}

void ProgramImpl::dflash2_proposal_body(std::int32_t batch) {
    if (round_graph()) { dflash2_upload(batch); }
    drafter_->propose(dflash2_proposal_call(batch));
    if (round_graph()) { dflash2_download(batch); }
}

void ProgramImpl::launch_proposal(std::span<const std::uint32_t> lanes) {
    const auto batch = static_cast<std::int32_t>(lanes.size());
    const std::int32_t K = dflash_k_, W = K + 1;
    // Each row's block starts at its unprocessed anchor; the ring holds every earlier position. The
    // selector draws a sampled row's drafts with its seed (verify uploads the configs again, with
    // grammar masks, from a distinct pinned buffer).
    auto* configs = static_cast<ops::SamplingConfig*>(proposal_configs_.data());
    for (std::int32_t b = 0; b < batch; ++b) {
        const Lane& lane                     = lanes_[lanes[b]];
        dflash_host(dflash_io_.anchors)[b]   = lane.history.back();
        dflash_host(dflash_io_.frontiers)[b] = static_cast<std::int32_t>(lane.state_tokens);
        dflash_host(dflash_io_.valid)[b]     = W;
        dflash_host(dflash_io_.slots)[b]     = static_cast<std::int32_t>(lanes[b]);
        configs[b]                           = lane.sampling;
        if (!sampled_dflash_drafts_) {
            configs[b].temperature = 0.0F;
        }
        configs[b].mask                      = {};
        configs[b].nonfinite                 = nullptr; // a draft's selection never fails the request
    }
    if (!round_graph()) { dflash2_upload(batch); }
    replay(dflash_propose_graphs_[static_cast<std::size_t>(batch - 1)], [&] { dflash2_proposal_body(batch); });
    if (!round_graph()) { dflash2_download(batch); }
}

void ProgramImpl::dflash2_propose(std::span<const std::uint32_t> lanes, const std::function<void()>& while_drafting) {
    launch_proposal(lanes);
    if (while_drafting) {
        device_.flush();
        while_drafting();
    }
    device_.synchronize();
    collect_proposal(static_cast<std::int32_t>(lanes.size()));
}

void ProgramImpl::collect_proposal(std::int32_t batch) {
    const int K = dflash_k_;
    const bool guide = guide_proposal(batch);
    const auto* confidence = reinterpret_cast<const float*>(dflash_host(dflash_io_.confidence));
    for (std::int32_t b = 0; b < batch; ++b) {
        dflash_confident_[b] = K;
        for (std::int32_t j = 0; j < K; ++j) {
            dflash_drafts_[b][static_cast<std::size_t>(j)] = dflash_host(dflash_io_.drafts)[b * K + j];
            dflash_confidence_[b][static_cast<std::size_t>(j)] = confidence[b * K + j];
            if (guide) { greedy_confidence_[b][j] = confidence[(batch + b) * K + j]; }
            if (dflash_confident_[b] == K && static_cast<double>(confidence[b * K + j]) < options_.draft_min_p) {
                dflash_confident_[b] = j;
            }
        }
    }
}

bool ProgramImpl::chain_enabled() const noexcept {
    const auto& g = c_.gdn;
    return chain_requested_ && c_.hidden_size == 2048 && dflash_k_ <= 7 && round_graph() && dflash2_ && !mtp_ && ple_device_.p &&
           options_.auto_draft_length && !options_.ngram_draft_tokens && !options_.univer_trees &&
           !options_.draft_min_p && !frozen_round_cost() && !screened_head_ &&
           options_.kv_cache == KvCacheStorage::Nvfp4Group16 &&
           g.key_heads == 16 && (g.value_heads == 32 || g.value_heads == 48) &&
           g.key_head_dim == 128 && g.value_head_dim == 128;
}

bool ProgramImpl::can_chain(std::span<const std::uint32_t> active) const {
    if (!chain_enabled() || active.size() > 2 || (active.size() == 2 && !adaptive_pair(active))) { return false; }
    for (std::size_t b = 0; b < active.size(); ++b) {
        const auto& lane = lanes_[active[b]];
        if (lane.replay || lane.constraint || runtime::dry_active(lane.sampling) || from_ngram_[b] ||
            (grammar_ && (grammar_->constrained(b) || grammar_->branch_tool_token(b) >= 0))) { return false; }
    }
    return true;
}

void ProgramImpl::chain_body(VerifyShape shape) {
    const int B = shape.batch(), W = shape.width, T = shape.columns();
    const auto s = device_.stream;
    auto* io = static_cast<std::byte*>(io_device_.p);
    // Proposal ids never pass through the CPU on the path into the target.
    // Upload only the controls following the ids/positions, up to the gate.
    const auto first = io_layout_.rope;
    upload_pinned(io + first, host_io() + first, io_layout_.ple_windows - first, s);
    upload_pinned(spec_device(spec_layout_.extents), spec_host(spec_layout_.extents),
                  4ULL * (spec_layout_.tree_rows - spec_layout_.extents), s);
    Tensor ids(io + io_layout_.ids, DType::I32, {T});
    Tensor positions(io + io_layout_.positions, DType::I32, {T});
    Tensor drafts(spec_device(spec_layout_.drafts), DType::I32, {W - 1, B});
    ops::speculative_pack_verify(Tensor(spec_device(spec_layout_.anchors), DType::I32, {B}),
                                 Tensor(dflash_device(dflash_io_.drafts), DType::I32, {dflash_k_, B}),
                                 Tensor(spec_device(spec_layout_.lengths), DType::I32, {B}),
                                 ids, positions, drafts, s,
                                 B == 2 && pair_order_
                                     ? Tensor(spec_device(spec_layout_.pair_reversed), DType::I32, {1}) : Tensor{});
    auto gate = row_gate();
    gate.device_cache = {ple_device_.p, static_cast<const ops::PleRowTransfer*>(ple_prefill_commands_.data()),
                         options_.ple_device_slots, true};
    auto view = verify_view(B, W);
    view.tail_width = shape.packed() ? shape.second : 0;
    view.valid_columns = nullptr;
    view.identity_logits = true;
    forward_call(B, W, T, &view, nullptr, nullptr, &gate, false, true, false);
}

void ProgramImpl::post_next_anchors(std::span<const std::uint32_t> active) {
    std::array<int, 2> positions{};
    for (std::size_t b = 0; b < active.size(); ++b) {
        const auto& lane = lanes_[active[b]];
        if (lane.history.size() != std::size_t(lane.state_tokens) + 1) { return; }
        positions[b] = static_cast<int>(lane.state_tokens);
    }
    prepare_decode_ngram_rows(active, positions);
    const auto heads = hash_.heads();
    std::array<std::size_t, 3> cuts{};
    for (std::size_t b = 0; b < active.size(); ++b) {
        auto end = cuts[b];
        for (std::size_t j = 0; j < heads; ++j) {
            const auto id = row_ids_[b * heads + j];
            if (!ple_directory_.contains(id)) { row_ids_[end++] = id; }
        }
        cuts[b + 1] = end;
    }
    volume_.start_anchors(anchors_, *anchor_reader_, {row_ids_.data(), cuts[active.size()]},
                          ple_context(active), NgramVolume::AnchorMode::Ahead);
    for (std::size_t b = 0; b < active.size(); ++b) {
        lanes_[active[b]].ngram.ahead_issued += anchors_.consumed(cuts[b], cuts[b + 1] - cuts[b]);
    }
}

PendingBatch ProgramImpl::chained_verify(std::span<const SequenceHandle> sequences,
                                         std::span<const std::uint32_t> active,
                                         std::span<const std::int32_t> extents, Clock::time_point start) {
    const int B = static_cast<int>(active.size());
    const bool solo = B == 1 && !volume_.resident();
    const bool tail = solo && draft_tail_;
    const bool stable_io = solo && stable_io_ && hash_.heads() == 16;
    const double column_cost = B == 2 ? kDFlashPairDraftCost : kDFlashDraftCost;
    const double proposal_cost = B == 2 ? kDFlashPairProposalCost : kDFlashProposalCost;
    std::array<NgramVolume::Counters, 2> baseline{};
    std::array<int, 2> positions{}, widths{}, zero{};
    bool guarded = false;
    std::array<int, 2> repeat{};
    for (int b = 0; b < B; ++b) {
        const Lane& lane = lanes_[active[b]];
        baseline[b] = lane.ngram;
        positions[b] = static_cast<int>(lane.state_tokens);
        const auto& price = lane.pair_acceptance.prices[B - 1];
        if (draft_guard_ && extents[b] > 1 && !price.pipeline(tail)) {
            if (B == 2 && repeat_depth_) { repeat[b] = price.repeat(extents[b]); }
            guarded |= !repeat[b];
        }
    }
    std::exception_ptr failure;
    auto& early = anchors_;
    struct Drain {
        NgramVolume::AnchorRead& read;
        ~Drain() { read.discard(); }
    } drain{early}, drain_lead{lead_};
    auto* const lead = B == 1 && lead_reader_ ? &lead_ : nullptr;
    const auto start_lead = [&] {
        if (!lead) { return; }
        auto& lane = lanes_[active[0]];
        std::array<std::uint32_t, 16> ids;
        const auto n = lane.candidate.confirm(hash_, ple_directory_, lane.history, dflash_drafts_[0][0],
                                              c_.eos_token_id, ids, lane.ngram);
        volume_.start_anchors(*lead, *lead_reader_, {ids.data(), n}, ple_context(active),
                              NgramVolume::AnchorMode::Lead, &early);
    };
    PleReader::Round reads(ple_reader_); // drains before early on every exception
    const auto start_anchors = [&](std::span<const std::uint32_t> order) {
        prepare_decode_ngram_rows(order, positions);
        const auto end = std::remove_if(row_ids_.begin(), row_ids_.end(),
                                        [&](auto id) { return ple_directory_.contains(id); });
        volume_.start_anchors(early, *anchor_reader_, {row_ids_.begin(), end}, ple_context(order));
    };
    if (guarded) {
        launch_proposal(active);
        if (anchor_reader_) {
            device_.flush();
            start_anchors(active);
        } else if (prime_anchors_ && volume_.cache_slot_count()) {
            // The producer can run past selector completion without delaying
            // target submission. Its only inputs are the original frontiers
            // and histories. The next task on this worker sees its Clock fills.
            device_.flush();
            reads.run([this, active, positions, &failure] {
                try {
                    constexpr std::array<int, 2> anchors{1, 1};
                    prepare_decode_ngram_rows(active, positions);
                    prefetch_ple_anchors(active, anchors);
                } catch (...) { failure = std::current_exception(); }
            });
        }
        device_.synchronize();
        collect_proposal(B);
        start_lead();
    }
    const auto width = [&](int b) {
        const auto& history = lanes_[active[b]].pair_acceptance;
        if (!draft_guard_) { return 1 + history.forecast(extents[b], B == 2, column_cost, proposal_cost); }
        // If either lane needs this selector, both lanes can use fresh
        // confidence at no extra rendezvous. A repeated cut lasts one round.
        if (!guarded) { return 1 + (repeat[b] ? repeat[b] : extents[b]); }
        if (history.prices[B - 1].pipeline(tail)) { return 1 + extents[b]; }
        return 1 + history.prices[B - 1].choose(
            {greedy_confidence_[b].data(), static_cast<std::size_t>(extents[b])}, column_cost, proposal_cost,
            price_ple_, tail, stable_io);
    };
    const VerifyShape shape = VerifyShape::order(width(0), B == 2 ? width(1) : 0);
    // Guarded proposals are already in selector order. Uninterrupted
    // proposals below are launched directly on the ordered physical lanes.
    *spec_host(spec_layout_.pair_reversed) = pair_order_ && guarded && shape.swapped;
    if (guarded && shape.swapped) {
        // Normally both device consumers read the same order word. The
        // control moves the complete proposal before either consumer runs.
        if (!pair_order_) {
            exchange_selector_pair(dflash_device(dflash_io_.drafts), dflash_device(dflash_io_.candidates),
                                   dflash_device(dflash_io_.q), dflash_device(dflash_io_.verify_candidates),
                                   dflash_k_, ops::kSparseSpeculativeCandidates,
                                   [&](auto* dst, const auto* src, std::size_t words) {
                                       CUDA_CHECK(cudaMemcpyAsync(dst, src, words * sizeof(*dst),
                                                                  cudaMemcpyDeviceToDevice, device_.stream));
                                   });
        }
        std::swap(dflash_drafts_[0], dflash_drafts_[1]);
        std::swap(dflash_confidence_[0], dflash_confidence_[1]);
        std::swap(greedy_confidence_[0], greedy_confidence_[1]);
    }
    const int W = shape.width, T = shape.columns();
    std::array<std::uint32_t, 2> physical{};
    const std::span<const std::uint32_t> lanes(physical.data(), B);
    auto* configs = static_cast<ops::SamplingConfig*>(host_configs_.data());
    bool sampled = false, greedy = false;
    row_is_tree_.fill(false);
    row_is_dual_chain_.fill(false);
    tree_side_count_.fill(0);
    verify_dry_prestaged_ = false;
    for (int b = 0; b < B; ++b) {
        const int logical = shape.row(b), n = shape.size(b);
        physical[b] = active[logical];
        const Lane& lane = lanes_[physical[b]];
        const int p = static_cast<int>(lane.state_tokens);
        positions[b] = p;
        widths[b] = n;
    }
    if (B == 1) {
        last_round_verify_k_ = W - 1;
        last_round_draft_exec_ = 0;
        last_round_bucket_ = cost_context_bucket(lanes_[lanes[0]].state_tokens);
    }
    const auto word = next_gate_word();
    const auto s = device_.stream;
    if (!guarded) {
        launch_proposal(lanes);
        proposal_ready_->record(s);
        if (anchor_reader_) { start_anchors(lanes); }
    }
    // With known widths the Program pipelines all three graphs. The reader alone waits
    // for the selector in that case. A guarded round already has its IDs.
    auto* commands = static_cast<ops::PleRowTransfer*>(ple_prefill_commands_.data());
    reads.run([&] {
        PleAdmission admission;
        try {
            if (failure) { std::rethrow_exception(failure); }
            if (!guarded) {
                proposal_ready_->synchronize();
                collect_proposal(B);
                start_lead();
            }
            for (int b = 0; b < B; ++b) {
                drafts_[b].assign(dflash_drafts_[b].begin(), dflash_drafts_[b].begin() + widths[b] - 1);
            }
            prepare_verify_ngram_batch(lanes, positions, W, zero, widths);
            ple_directory_.prepare(row_ids_, {commands, row_ids_.size()},
                                   protect_gpu_ ? PleAccess::Decode : PleAccess::Ordinary);
            std::array<NgramVolume::Counters, 2> before{};
            for (int b = 0; b < B; ++b) { before[b] = lanes_[lanes[b]].ngram; }
            read_ple_misses(lanes, widths, PleAccess::Decode, &early, lead, &admission);
            for (int b = 0; b < B; ++b) {
                auto& lane = lanes_[lanes[b]];
                lane.ngram.chained += !guarded;
                lane.ngram.guarded += guarded;
                lane.ngram.repeated += !guarded && repeat[shape.row(b)] != 0;
                lane.ngram.trimmed += 1 + extents[shape.row(b)] - widths[b];
                lane.ngram.narrow += widths[b] == 2 || widths[b] == 3;
                lane.ngram.wide += widths[b] >= 7;
                lane.ngram.packed += shape.packed();
                lane.ngram.saved_columns += W - widths[b];
                ++lane.gate.rounds;
                lane.gate.reads += lane.ngram.reads - before[b].reads;
                lane.gate.read_ns += lane.ngram.read_ns - before[b].read_ns;
            }
        } catch (...) {
            failure = std::current_exception();
            std::fill_n(commands, T * hash_.heads(), ops::PleRowTransfer{ops::kPleCacheStagingBit, UINT32_MAX});
            std::memset(host_io() + io_layout_.ngram, 0, ngram_table().row_bytes);
        }
        publish_pinned_word(gate_ready(), word);
        if (!failure) { finish_ple_admission(admission, lanes, PleAccess::Decode); }
        // A fully accepted prefix would leave draft[W-1] as the
        // correction and draft[W] as a possible next first draft. No SSD
        // operation or reader task may outlive this round for that guess.
        if (!failure && candidate_ && B == 1 && W >= 2 && W < dflash_k_) {
            auto& lane = lanes_[lanes[0]];
            lane.candidate.plan(hash_, std::span<const std::int32_t, 3>(dflash_drafts_[0].data() + W - 2, 3),
                                dflash_confidence_[0][W - 1], dflash_confidence_[0][W], lane.ngram);
        }
    });
    try {
        // Hash and submit the selected PLE rows while the owner prepares
        // the disjoint pinned RoPE, grammar and acceptance controls.
        for (int b = 0; b < B; ++b) {
            const int logical = shape.row(b), n = widths[b], p = positions[b];
            const Lane& lane = lanes_[physical[b]];
            host_lanes_[b] = static_cast<int>(physical[b]);
            io_words(io_layout_.slots, B)[b] = host_lanes_[b];
            io_words(io_layout_.rows, B)[b] = host_lanes_[b];
            stage_call_rope(lane, p, n, T, b * W, B, b);
            spec_host(spec_layout_.extents)[b] = n - 1;
            spec_host(spec_layout_.lengths)[b] = p;
            spec_host(spec_layout_.anchors)[b] = lane.history.back();
            configs[b] = lane.sampling;
            configs[b].mask = grammar_mask(logical, {});
            if (grammar_) {
                const auto ft = grammar_->forbidden_token(logical);
                configs[b].forbidden_token = ft.token;
                configs[b].forbidden_until_token = ft.until_token;
            }
            sampled |= sampled_dflash_drafts_ && lane.sampling.temperature > 0.0F;
            greedy |= lane.sampling.temperature <= 0.0F;
        }
        replay(chain_graphs_[shape.index()], [&] { chain_body(shape); });
        // Sparse mixed pairs need the greedy targets too. Limit argmax to live logits.
        const bool precompute = sampled ? greedy : shape.packed();
        if (precompute) {
            Tensor target(spec_device(spec_layout_.target), DType::I32, {T});
            ops::argmax(read_logits(T), target, token_domain_, s);
        }
        auto& accept = !sampled && shape.packed() ? packed_greedy_[W - 1] : accept_graph(B, W, sampled);
        replay(accept, [&] { dflash2_accept_body(B, W, sampled, precompute); });
        device_.synchronize(); // Engine needs the licensed prefix for stop/cancel/partial commit.
    } catch (...) {
        reads.wait();
        ple_directory_.finish(false);
        throw;
    }
    reads.wait();
    ple_directory_.finish(!failure);
    if (failure) { std::rethrow_exception(failure); }
    check_expert_error();
    auto pending = finish_verification(sequences, lanes, W, false, sampled, false, false, start, shape.swapped, T);
    round_chained_ = true;
    for (int b = 0; draft_guard_ && b < B; ++b) {
        auto& lane = lanes_[lanes[b]];
        const auto& before = baseline[shape.row(b)];
        const auto& now = lane.ngram;
        const auto misses = (now.rows - before.rows) - (now.hits - before.hits) -
                            (now.device_hits - before.device_hits) - (now.coalesced - before.coalesced);
        const auto taken = static_cast<unsigned>(spec_host(spec_layout_.accepted)[b]);
        if (solo && census_) {
            lane.pair_acceptance.solo_census.observe(
                lane.pair_acceptance.prices[0], {greedy_confidence_[b].data(), static_cast<std::size_t>(extents[b])},
                widths[b] - 1, taken, column_cost, proposal_cost, price_ple_, stable_io);
        }
        lane.pair_acceptance.prices[B - 1].observe(
            {greedy_confidence_[b].data(), static_cast<std::size_t>(widths[b] - 1)},
            taken,
            static_cast<double>(misses) / (widths[b] * hash_.heads()),
            static_cast<double>(now.read_ns - before.read_ns) / widths[b],
            guarded && extents[shape.row(b)] > 1 && !lane.pair_acceptance.prices[B - 1].pipeline(tail), tail);
    }
    return pending;
}

// The proposal always emits all K_max ranks. Pack only the prefixes of
// the two sampled distributions into the verifier's shorter rectangular stride.
std::pair<std::size_t, std::size_t> ProgramImpl::dflash2_neural_planes(std::int32_t batch, std::int32_t K) {
    if (batch == 1 || K == dflash_k_) { return {dflash_io_.candidates, dflash_io_.q}; }
    constexpr std::int32_t C = ops::kSparseSpeculativeCandidates;
    for (const auto& [from, to] : {std::pair{dflash_io_.candidates, dflash_io_.verify_candidates},
                                   std::pair{dflash_io_.q, dflash_io_.verify_q}}) {
        CUDA_CHECK(cudaMemcpy2DAsync(dflash_device(to), 4ULL * C * K, dflash_device(from), 4ULL * C * dflash_k_,
                                     4ULL * C * K, static_cast<std::size_t>(batch), cudaMemcpyDeviceToDevice, device_.stream));
    }
    return {dflash_io_.verify_candidates, dflash_io_.verify_q};
}

// Only shape and sampling mode are captured. Configuration pointers, ids,
// extents and entropy inputs are read from this round's staged controls.
void ProgramImpl::dflash2_accept_body(std::int32_t batch, std::int32_t W, bool sampled, bool has_target) {
    const auto s = device_.stream;
    const auto K = W - 1;
    Tensor logits = read_logits(batch * W);
    Tensor target(spec_device(spec_layout_.target), DType::I32, {batch * W});
    if (!sampled && !has_target) { ops::argmax(logits, target, token_domain_, s); }
    upload_pinned(configs_.p, host_configs_.data(), sizeof(ops::SamplingConfig) * batch, s);
    const auto* configs = static_cast<const ops::SamplingConfig*>(configs_.p);
    Tensor drafts(spec_device(spec_layout_.drafts), DType::I32, {K, batch});
    Tensor extents(spec_device(spec_layout_.extents), DType::I32, {batch});
    Tensor lengths(spec_device(spec_layout_.lengths), DType::I32, {batch});
    Tensor anchors(spec_device(spec_layout_.anchors), DType::I32, {batch});
    Tensor licensed(spec_device(spec_layout_.licensed), DType::I32, {W, batch});
    Tensor counts(spec_device(spec_layout_.counts), DType::I32, {batch});
    Tensor accepted(spec_device(spec_layout_.accepted), DType::I32, {batch});
    auto scope = work_->scope();
    if (sampled) {
        constexpr std::int32_t C = ops::kSparseSpeculativeCandidates;
        static const bool direct = rtx_feature("INFERNIX_RTX_DIRECT_LAW");
        const int ranks = direct ? dflash_k_ : K;
        const auto [at_candidates, at_q] = dflash2_neural_planes(batch, ranks);
        Tensor candidates(dflash_device(at_candidates), DType::I32, {C, ranks, batch});
        Tensor q(dflash_device(at_q), DType::FP32, {C, ranks, batch});
        ops::speculative_accept_sparse_drafts(
            target.view({W, batch}), logits.view({vocab_, W, batch}), drafts, candidates, q, extents,
            lengths, anchors, licensed, counts, accepted, token_domain_, configs,
            ops::SpeculativeAcceptExecutionEnvelope{.block_verification = options_.block_verification}, *work_, s,
            batch == 2 && pair_order_ ? Tensor(spec_device(spec_layout_.pair_reversed), DType::I32, {1}) : Tensor{});
    } else {
        ops::speculative_accept_greedy_drafts(target.view({W, batch}), logits.view({vocab_, W, batch}), drafts,
                                              extents, lengths, anchors, licensed, counts, accepted,
                                              token_domain_, configs, *work_, s);
    }
    download_accepted();
}

std::pair<std::size_t, std::size_t> ProgramImpl::dflash2_verify_planes(std::int32_t batch, std::int32_t K,
                                                                        bool tree_round) {
    const cudaStream_t s     = device_.stream;
    constexpr std::int32_t C = ops::kSparseSpeculativeCandidates;
    bool copies              = false;
    bool stitched            = false;
    for (std::int32_t b = 0; b < batch; ++b) {
        copies   = copies || (from_ngram_[b] && !drafts_[b].empty());
        stitched = stitched || (!from_ngram_[b] && stitched_ngram_[b] && !drafts_[b].empty());
    }
    if (!tree_round && !copies && !stitched) { return dflash2_neural_planes(batch, K); }
    std::int32_t* host_candidates = dflash_host(dflash_io_.verify_candidates);
    auto* host_q                  = reinterpret_cast<float*>(dflash_host(dflash_io_.verify_q));
    for (std::int32_t b = 0; b < batch; ++b) {
        const auto n       = static_cast<std::int32_t>(drafts_[b].size());
        const auto side_n  = (tree_round && row_is_tree_[b] && row_is_dual_chain_[b]) ? tree_side_count_[b] : 0;
        const auto total_n = n + side_n;
        if (total_n == 0) { continue; }
        const std::size_t row = static_cast<std::size_t>(b) * K * C;
        const std::int32_t neural_n =
            from_ngram_[b] ? 0 : (stitched_ngram_[b] ? neural_draft_count_[b] : n);
        if (neural_n > 0) {
            const std::size_t from = static_cast<std::size_t>(b) * dflash_k_ * C;
            CUDA_CHECK(cudaMemcpyAsync(dflash_device(dflash_io_.verify_candidates + row),
                                       dflash_device(dflash_io_.candidates + from), 4ULL * C * neural_n,
                                       cudaMemcpyDeviceToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(dflash_device(dflash_io_.verify_q + row),
                                       dflash_device(dflash_io_.q + from), 4ULL * C * neural_n,
                                       cudaMemcpyDeviceToDevice, s));
            if (tree_round && row_is_tree_[b] && !row_is_dual_chain_[b] && n < K) {
                const std::int32_t sides = std::min(tree_side_count_[b], K - n);
                for (std::int32_t s_i = 0; s_i < sides; ++s_i) {
                    const std::int32_t parent =
                        std::clamp<std::int32_t>(tree_side_parents_[b][static_cast<std::size_t>(s_i)], 0,
                                                 std::max<std::int32_t>(0, neural_n - 1));
                    CUDA_CHECK(cudaMemcpyAsync(
                        dflash_device(dflash_io_.verify_candidates + row + static_cast<std::size_t>(n + s_i) * C),
                        dflash_device(dflash_io_.candidates + from + static_cast<std::size_t>(parent) * C), 4ULL * C,
                        cudaMemcpyDeviceToDevice, s));
                    CUDA_CHECK(cudaMemcpyAsync(
                        dflash_device(dflash_io_.verify_q + row + static_cast<std::size_t>(n + s_i) * C),
                        dflash_device(dflash_io_.q + from + static_cast<std::size_t>(parent) * C), 4ULL * C,
                        cudaMemcpyDeviceToDevice, s));
                }
            }
        }
        if (neural_n < total_n) {
            for (std::int32_t j = neural_n; j < total_n; ++j) {
                const std::int32_t token = j < n ? drafts_[b][static_cast<std::size_t>(j)]
                                                 : tree_side_tokens_[b][static_cast<std::size_t>(j - n)];
                if (j == 0 && tree_round && row_is_tree_[b] && from_ngram_[b] && tree_side_tokens_[b][0] != token) {
                    const float q0           = ngram_alt_q0_[b];
                    host_candidates[row + 0] = token;
                    host_q[row + 0]          = q0;
                    host_candidates[row + 1] = tree_side_tokens_[b][0];
                    host_q[row + 1]          = 1.0F - q0;
                    std::int32_t filler      = (token + 1) % token_domain_;
                    for (std::int32_t c = 2; c < C; ++c) {
                        while (filler == token || filler == tree_side_tokens_[b][0]) {
                            filler = (filler + 1) % token_domain_;
                        }
                        host_candidates[row + c] = filler;
                        host_q[row + c]          = 0.0F;
                        filler                   = (filler + 1) % token_domain_;
                    }
                    continue;
                }
                for (std::int32_t c = 0; c < C; ++c) {
                    host_candidates[row + j * C + c] = (token + c) % token_domain_;
                    host_q[row + j * C + c]          = c == 0 ? 1.0F : 0.0F;
                }
            }
            const std::size_t offset = row + static_cast<std::size_t>(neural_n) * C;
            const std::size_t bytes  = 4ULL * C * static_cast<std::size_t>(total_n - neural_n);
            upload_pinned(dflash_device(dflash_io_.verify_candidates + offset), host_candidates + offset, bytes, s);
            upload_pinned(dflash_device(dflash_io_.verify_q + offset), host_q + offset, bytes, s);
        }
    }
    return {dflash_io_.verify_candidates, dflash_io_.verify_q};
}

execution::DFlash2ContextCall ProgramImpl::dflash2_context_call(std::int32_t batch, std::int32_t W) {
    auto* io = static_cast<std::byte*>(io_device_.p);
    // The round's features [F, W, batch] (column b * W + j), its positions [W, batch] and lanes, and
    // each row's committed column count; the launch covers every count 0..W.
    return {.features  = dflash_feature_columns(0, W * batch).view({dflash_feature_rows(), W, batch}),
            .positions = Tensor(io + io_layout_.positions, DType::I32, {W, batch}),
            .counts    = Tensor(spec_device(spec_layout_.commit), DType::I32, {batch}),
            .slots     = Tensor(io + io_layout_.slots, DType::I32, {batch}),
            .min_count = 0,
            .max_count = static_cast<std::uint32_t>(W)};
}

void ProgramImpl::dflash2_settle_frontiers(std::span<const SequenceHandle> rows, const std::int32_t* commit,
                                           bool swapped) {
    for (std::size_t b = 0; b < rows.size(); ++b) {
        Lane& lane = lanes_[ContractAccess::lane(rows[b])];
        if (commit[swapped ? 1 - b : b] > 0) { lane.dflash_frontier = lane.state_tokens; }
    }
}

void ProgramImpl::dflash2_catch_up(std::span<const SequenceHandle> rows, std::int32_t W, const std::int32_t* commit) {
    const auto batch                          = static_cast<std::int32_t>(rows.size());
    const execution::DFlash2ContextCall call = dflash2_context_call(batch, W);
    replay(dflash_context_graphs_[static_cast<std::size_t>(batch - 1) * max_width_ + (W - 1)],
           [&] { drafter_->materialize(call); });
    dflash2_settle_frontiers(rows, commit);
}

void ProgramImpl::dflash2_wait_copies(const Lane& lane) {
    // The drafter group's events are the last of a restore's and a copy-out's (layer order).
    for (const std::span<const cudaEvent_t> events : prefix_waits(lane)) {
        if (!events.empty()) { CUDA_CHECK(cudaStreamWaitEvent(device_.stream, events.back(), 0)); }
    }
}

void ProgramImpl::dflash2_context(std::int32_t column, std::int32_t n, std::int32_t first, std::int32_t slot) {
    if (n <= 0) { return; }
    const cudaStream_t s    = device_.stream;
    std::int32_t* positions = dflash_host(dflash_io_.context_positions);
    for (std::int32_t i = 0; i < n; ++i) { positions[i] = first + i; }
    *dflash_host(dflash_io_.context_count) = n;
    *dflash_host(dflash_io_.context_slot)  = slot;
    upload_pinned(dflash_device(dflash_io_.context_positions), positions,
                  4ULL * (dflash_io_.context_slot + 1 - dflash_io_.context_positions), s);
    const execution::DFlash2ContextCall call{
        .features  = dflash_feature_columns(column, n).view({dflash_feature_rows(), n, 1}),
        .positions = Tensor(dflash_device(dflash_io_.context_positions), DType::I32, {n, 1}),
        .counts    = Tensor(dflash_device(dflash_io_.context_count), DType::I32, {1}),
        .slots     = Tensor(dflash_device(dflash_io_.context_slot), DType::I32, {1}),
        .min_count = static_cast<std::uint32_t>(n),
        .max_count = static_cast<std::uint32_t>(n)};
    drafter_->materialize(call);
}

void ProgramImpl::dflash2_call_context(std::int32_t batch, std::int32_t width) {
    if (batch != 1) { throw std::logic_error("Qwen4Exp DFlash2: a prefill call or forced tokens of several rows"); }
    // The call's staged positions (sequential) and lane, as forward_call left its features.
    const auto* positions  = reinterpret_cast<const std::int32_t*>(host_io() + io_layout_.positions);
    const auto* slots      = reinterpret_cast<const std::int32_t*>(host_io() + io_layout_.slots);
    const auto [column, n] = dflash_call_region(width);
    if (n <= 0) { return; }
    // A restore into the lane's ring or a copy-out of it (a tap after its previous call) lands first.
    dflash2_wait_copies(lanes_.at(static_cast<std::size_t>(slots[0])));
    dflash2_context(column, n, positions[width - n], slots[0]);
}

void ProgramImpl::dflash2_walk_features(std::size_t first, std::size_t end, std::uint32_t layer, const Tensor& residual) {
    // The span's last window [from, T) lands in the call region; this group holds columns [lo, hi).
    const std::int32_t T    = walk_.offsets.back() + walk_.widths.back();
    const std::int32_t from = T - std::min(T, dim(plan_.dflash2_config->window));
    const std::int32_t lo = walk_.offsets[first], hi = walk_.offsets[end - 1] + walk_.widths[end - 1];
    const std::int32_t a = std::max(lo, from);
    if (a >= hi) { return; }
    forward_->capture_draft_features(layer, residual.slice(1, a - lo, hi - a),
                                     dflash_feature_columns(plan_.dflash_round_columns + (a - from), hi - a));
}

void ProgramImpl::dflash2_walk_context(Lane& lane, std::uint32_t index) {
    const std::int32_t T = walk_.offsets.back() + walk_.widths.back();
    const std::int32_t n = std::min(T, dim(plan_.dflash2_config->window));
    // Copies of the ring land first: a restore or copy-out still in flight, and the span's inner taps
    // (each copied the ring during the span).
    dflash2_wait_copies(lane);
    for (const LayerWalk::Tap& tap : walk_.taps) {
        if (tap.staged == 0) { continue; }
        if (const auto events = prefix_->staged_events(tap.staged); !events.empty()) {
            CUDA_CHECK(cudaStreamWaitEvent(device_.stream, events.back(), 0));
        }
    }
    dflash2_context(plan_.dflash_round_columns, n, walk_.begins.front() + T - n, static_cast<std::int32_t>(index));
    lane.dflash_frontier = lane.state_tokens;
}

} // namespace infernix::models::qwen4_exp::detail
