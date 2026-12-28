#pragma once

#include "runtime/speculative/draft_length.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace infernix::models::qwen4_exp::detail {

// One request, one concurrency. The signal is the selector's independent
// greedy walk, never a function of the random draw being accepted. All I/O
// samples are deltas for completed verification rounds (including anchors).
struct PleDraftPrice {
    runtime::speculative::DraftCalibration calibration{};
    double accepted = 0, offered = 0, miss_fraction = 0, read_ns_per_column = 0;
    std::uint64_t rounds = 0;
    unsigned wide_streak = 0;
    // Conditional error of the pooled decile predictor at each rank. Only
    // solo SSD verification observes these fields. A new lane starts neutral.
    std::array<double, 7> overprediction{};
    [[nodiscard]] double penalty(unsigned rank) const noexcept {
        return rank < overprediction.size() ? std::max(0., overprediction[rank] - .25) : 0.;
    }
    unsigned priced_depth = 0, same_depth = 0;

    // Two equal, completely accepted selector cuts can fund one C2
    // round without a selector rendezvous. Never extrapolate the suffix.
    [[nodiscard]] int repeat(int available) const noexcept {
        return available > 0 && same_depth >= 2 && priced_depth <= static_cast<unsigned>(available)
                   ? static_cast<int>(priced_depth) : 0;
    }

    PleDraftPrice() { calibration.reset(); }

    // Only skip the selector rendezvous after sustained useful wide blocks.
    // A single short acceptance immediately puts this lane back on the cut.
    [[nodiscard]] bool pipeline(bool tail = false) const noexcept {
        // Accepting six and consistently losing the seventh must not
        // authorize blind full-width chains forever.
        return wide_streak >= 2 && accepted >= 0.80 * offered && (!tail || !penalty(6));
    }

    [[nodiscard]] bool expensive() const noexcept {
        return miss_fraction >= 0.40 || read_ns_per_column >= 250000.0;
    }

    [[nodiscard]] int choose(std::span<const float> greedy, double column_cost,
                             double proposal_cost, bool price_io = true,
                             bool tail = false, bool stable_io = false) const noexcept {
        const auto available = static_cast<int>(greedy.size());
        if (available < 2) { return available; }
        // Normalized to an 8 ms reference step. Bound the premium so one
        // outlying I/O cannot disable speculation indefinitely.
        // On the 16-head SSD route, use a fixed 20 us service budget per
        // missed row. Join jitter and speculative completions must not set K.
        const double ns = stable_io ? 320000.0 * miss_fraction : read_ns_per_column;
        const double io = price_io ? std::min(0.18, ns / 8000000.0) : 0.0;
        const bool weak = rounds >= 3 && accepted < 0.50 * offered;
        const int cap = weak && price_io && (stable_io ? miss_fraction >= .40 : expensive()) ? 2 : available;
        const double slope = column_cost * (weak ? 1.20 : 1.0) + io;
        // A non-finite tail must never turn into a probability-bin index.
        int valid = 0;
        while (valid < cap && std::isfinite(greedy[valid])) { ++valid; }
        // A pooled confidence bin conflates reliable leading tokens and
        // unreliable tails. Discount persistent overconfidence. When
        // a tail is discounted, restore up to .10 of the acceptance
        // underestimated at earlier ranks in the same pooled model.
        // Leave the first two ranks alone and probe without the correction
        // every eighth round so a cut cannot freeze its own evidence.
        if (tail && valid > 2 && valid <= static_cast<int>(overprediction.size()) && (rounds + 1) % 8 &&
            std::any_of(overprediction.begin() + 2, overprediction.begin() + valid,
                        [](double error) { return error > .25; })) {
            double reach = 1., progress = 1., best_score = 0.;
            int best = 1;
            for (int j = 0; j < valid; ++j) {
                const double pooled = calibration.accept[calibration.bin(greedy[j])];
                const double credit = std::clamp(-overprediction[j] - .05, 0., .10);
                reach *= std::clamp(pooled + credit - penalty(j), 0., 1.);
                progress += reach;
                const double score = progress / (1. + proposal_cost + slope * (j + 1));
                if (score > best_score) { best_score = score; best = j + 1; }
            }
            return best;
        }
        const int best = runtime::speculative::calibrated_draft_length(
            calibration, greedy, valid, slope, proposal_cost);
        return std::max(1, best);
    }

    void observe(std::span<const float> greedy, unsigned taken, double fraction, double ns_per_column,
                 bool priced = true, bool tail = false) noexcept {
        const auto n = static_cast<unsigned>(greedy.size());
        unsigned valid = 0;
        while (valid < n && std::isfinite(greedy[valid])) { ++valid; }
        if (priced && n && n == taken && valid == n) {
            same_depth = n == priced_depth ? std::min(2U, same_depth + 1U) : 1U;
            priced_depth = n;
        } else {
            same_depth = 0;
        }
        if (!n) { return; }
        const double gain = rounds++ ? 0.20 : 1.0;
        miss_fraction += gain * (std::clamp(fraction, 0.0, 1.0) - miss_fraction);
        read_ns_per_column += gain * (std::clamp(ns_per_column, 0.0, 2000000.0) - read_ns_per_column);
        accepted = 0.8 * accepted + std::min(n, taken);
        offered = 0.8 * offered + n;
        wide_streak = valid >= 6 && taken >= 6 ? wide_streak + 1 : 0;
        // Observe through the first rejection only. Later ranks are censored.
        if (tail) {
            for (unsigned j = 2; j < valid && j <= taken && j < overprediction.size(); ++j) {
                const double predicted = calibration.accept[calibration.bin(greedy[j])];
                overprediction[j] += .20 * (predicted - (j < taken) - overprediction[j]);
            }
        }
        calibration.observe(greedy.first(valid), n, taken, 0.10);
    }
};

// Optional request census. Use the same pre-update state and the same selector
// for all three cuts. These local alternatives say nothing about later rounds
// on a different token trajectory. Count the first failed comparison only.
struct SoloDraftCensus {
    std::array<std::uint32_t, 7> offered_depth{}, reached{}, first_rejection{};
    std::uint32_t io_saved = 0, io_added = 0, rank_saved = 0, rank_added = 0;

    void observe(const PleDraftPrice& price, std::span<const float> greedy,
                 unsigned offered, unsigned taken, double column_cost, double proposal_cost,
                 bool price_io, bool stable_io) noexcept {
        if (!offered || offered > greedy.size() || greedy.size() > offered_depth.size()) { return; }
        ++offered_depth[offered - 1];
        for (unsigned j = 0; j < offered && j <= taken; ++j) { ++reached[j]; }
        if (taken < offered) { ++first_rejection[taken]; }
        const auto cut = [&](bool stable) -> unsigned {
            return price.pipeline() ? greedy.size() :
                price.choose(greedy, column_cost, proposal_cost, price_io, false, stable);
        };
        const unsigned prior = cut(false), fixed = stable_io ? cut(true) : prior;
        if (fixed < prior) { io_saved += prior - fixed; }
        else { io_added += fixed - prior; }
        if (offered < fixed) { rank_saved += fixed - offered; }
        else { rank_added += offered - fixed; }
    }
};

// Request state. Count useful drafts per verified draft, not per selector
// observation (the selector only learns up through the first rejection).
struct PairAcceptance {
    double accepted = 0.0;
    double verified = 0.0;
    std::uint64_t rounds = 0;
    bool short_lane = false;
    bool paired = false;
    std::array<PleDraftPrice, 2> prices; // C1 and C2 never share evidence
    SoloDraftCensus solo_census;
    // The rank conditional is updated only if the verifier reached that draft.
    // These estimates price the next call before its selector has run.
    std::array<double, 8> survival{.9, .9, .9, .9, .9, .9, .9, .9};
    std::uint64_t observations = 0;

    void learn(std::uint32_t count, std::uint32_t taken) noexcept {
        if (!count) { return; }
        ++observations;
        for (std::size_t j = 0; j < survival.size() && j < count && j <= taken; ++j) {
            survival[j] += 0.18 * ((j < taken ? 1.0 : 0.0) - survival[j]);
        }
    }

    // A survivor gets one full block immediately. Pair history never limits a solo call.
    [[nodiscard]] int forecast(int available, bool pair, double column_cost, double proposal_cost) const noexcept {
        if (available < 2 || (!pair && paired) || observations < 3) { return available; }
        if (pair && short_lane) { return limit(available); }
        const int cap = std::min<int>(available, survival.size());
        int best = 1;
        double reach = 1.0, progress = 1.0, best_score = 0.0;
        for (int j = 1; j <= cap; ++j) {
            reach *= survival[j - 1];
            progress += reach;
            const double score = progress / (1.0 + proposal_cost + j * column_cost);
            if (score > best_score) { best_score = score; best = j; }
        }
        // Keep probing ranks after a spell of early rejections.
        if ((observations + 1) % 8 == 0) { ++best; }
        return std::min(cap, std::max(pair ? 2 : 1, best));
    }

    void observe(std::uint32_t count, std::uint32_t taken) noexcept {
        if (count == 0) { return; }
        accepted = 0.8 * accepted + std::min(count, taken);
        verified = 0.8 * verified + count;
        if (++rounds >= 4) {
            if (accepted < 0.35 * verified) { short_lane = true; }
            if (accepted >= 0.50 * verified) { short_lane = false; }
        }
    }

    [[nodiscard]] std::int32_t limit(std::int32_t available) const noexcept {
        if (!short_lane) { return available; }
        // Probe one more position every eighth observed pair, never crossing
        // the lane's context, selector or user limit.
        return std::min(available, (rounds + 1) % 8 == 0 ? 3 : 2);
    }
};

// Only the last row can be short. Its live prefix starts at the usual record
// stride, so commit kernels never need indirect token addresses. A permutation
// of two rows is its own inverse, including for cancellation and partial commit.
struct VerifyShape {
    int width, second; // including anchors, second == 0 denotes a single row
    bool swapped = false;

    static constexpr VerifyShape order(int a, int b) noexcept {
        return a < b ? VerifyShape{b, a, true} : VerifyShape{a, b};
    }
    constexpr int row(int i) const noexcept { return swapped ? 1 - i : i; }
    constexpr int columns() const noexcept { return width + second; }
    constexpr bool packed() const noexcept { return second && second < width; }
    constexpr int batch() const noexcept { return second ? 2 : 1; }
    constexpr int size(int i) const noexcept { return i ? second : width; }
    constexpr int index() const noexcept { return (width - 2) * 9 + second; }
    static constexpr int slots = 7 * 9; // at most seven drafts and an anchor
    static constexpr int graphs(int max_width, bool pairs) noexcept {
        return max_width - 1 + (pairs ? max_width * (max_width + 1) / 2 - 1 : 0);
    }
};

// Control for the replay-time permutation. Exchange the draw and *both*
// planes of its law at the original selector pitch, before width trimming.
// The verifier's unused candidate workspace holds one full row. Copies
// must be ordered on the verification stream. q is copied as opaque words.
template <class Copy>
void exchange_selector_pair(std::int32_t* drafts, std::int32_t* ids, std::int32_t* q,
                            std::int32_t* scratch, std::size_t ranks, std::size_t candidates, Copy copy) {
    const auto exchange = [&](std::int32_t* rows, std::size_t words) {
        copy(scratch, rows, words);
        copy(rows, rows + words, words);
        copy(rows + words, scratch, words);
    };
    exchange(drafts, ranks);
    exchange(ids, ranks * candidates);
    exchange(q, ranks * candidates);
}

// One cumulative pass over the calibrated prefix probabilities of both lanes.
// A rectangular forward pays for the *larger* extent. With a struggling lane,
// use harmonic mean progress to penalize increasing the time between its tokens.
// Equal lanes and warm-up use the sum-of-expected-tokens objective of D-Cut.
template <class Cost>
[[nodiscard]] inline std::int32_t pair_verify_cap(
    std::array<std::int32_t, 2> extents, const std::array<double, 8>& first,
    const std::array<double, 8>& second, bool balance, Cost cost, double padding_slope = -1.0) noexcept {
    for (auto& n : extents) { n = std::clamp(n, 0, 8); }
    const auto widest = std::max(extents[0], extents[1]);
    if (widest <= 1) { return widest; }
    // A measured width override replaces only the marginal cost of extending
    // a padded pair. With no override, charge upstream's entire physical width.
    const auto common = std::min(extents[0], extents[1]);
    const auto price = [&](std::int32_t width) {
        return padding_slope >= 0.0 && width > common
                   ? cost(common) + (width - common) * padding_slope
                   : cost(width);
    };
    double a = 1.0, b = 1.0, p = 1.0, q = 1.0;
    double best = 2.0 / std::max(cost(0), 1e-6);
    std::int32_t cap = 0;
    for (std::int32_t j = 0; j < widest; ++j) {
        if (j < extents[0]) { a += (p *= first[j]); }
        if (j < extents[1]) { b += (q *= second[j]); }
        const double progress = balance ? 4.0 * a * b / (a + b) : a + b;
        const double score = progress / std::max(price(j + 1), 1e-6);
        if (score > best) {
            best = score;
            cap = j + 1;
        }
    }
    return cap;
}

} // namespace infernix::models::qwen4_exp::detail
