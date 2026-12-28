#include "models/qwen4_exp/program/pair_width.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace infernix::models::qwen4_exp::detail;
using Rates = std::array<double, 8>;

void require(bool ok, const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}

// Enumerate outcomes by the first rejection, including the all-accepted tail.
double progress(const Rates& rates, int count) {
    double mass = 1.0, sum = 0.0;
    for (int j = 0; j < count; ++j) {
        sum += (1 + j) * mass * (1.0 - rates[j]);
        mass *= rates[j];
    }
    return sum + mass * (1 + count);
}

void pair_order_control() {
    // Distinct values for each lane, rank, candidate and probability bit
    // pattern. Check the first swap and reuse of the same workspace.
    constexpr std::size_t candidates = 16;
    for (std::size_t k = 1; k <= 7; ++k) {
        const auto law = k * candidates;
        std::vector<std::int32_t> draws(2 * k + 1), ids(2 * law + 1), q(2 * law + 1), scratch(law + 1, -1);
        for (std::size_t i = 0; i < draws.size(); ++i) { draws[i] = 100 + i; }
        for (std::size_t i = 0; i < ids.size(); ++i) {
            ids[i] = 200 + i;
            q[i] = 0x3e000000 + i;
        }
        for (bool reverse : {true, false}) {
            exchange_selector_pair(draws.data(), ids.data(), q.data(), scratch.data(), k, candidates,
                                   [](auto* dst, const auto* src, std::size_t n) { std::copy_n(src, n, dst); });
            for (std::size_t r = 0; r < 2 * k; ++r) {
                const auto source = reverse ? (r + k) % (2 * k) : r;
                require(draws[r] == static_cast<int>(100 + source), "selector draw crossed lanes");
                for (std::size_t c = 0; c < candidates; ++c) {
                    const auto from = static_cast<int>(source * candidates + c);
                    require(ids[r * candidates + c] == 200 + from && q[r * candidates + c] == 0x3e000000 + from,
                            "selector law separated from its draw");
                }
            }
            require(draws.back() == static_cast<int>(100 + 2 * k) && ids.back() == static_cast<int>(200 + 2 * law) &&
                    q.back() == static_cast<int>(0x3e000000 + 2 * law) && scratch.back() == -1, "row copy overflow");
        }
    }
}

void packed_rounds() {
    std::array<int, VerifyShape::slots> visits{};
    for (int first = 1; first <= 8; ++first) {
        for (int second = 0; second <= 8; ++second) {
            if (std::max(first, second) == 1) { continue; }
            const auto shape = VerifyShape::order(first, second);
            require(shape.columns() == first + second && shape.batch() == 1 + (second > 0),
                    "phantom or missing target columns");
            require(shape.packed() == (second && first != second), "incorrect packing decision");
            require(shape.size(shape.row(0)) == first && shape.size(shape.row(1)) == second,
                    "row extents crossed requests");
            require(shape.index() >= 0 && shape.index() < VerifyShape::slots, "graph key outside storage");
            auto& key = visits[shape.index()];
            const int descriptor = 100 * std::max(first, second) + std::min(first, second);
            require(!key || key == descriptor, "different layouts shared a graph");
            key = descriptor;
            // Each possible partial prefix (zero represents cancellation) must
            // select just its request's consecutive records in the commit fold.
            for (int a = 0; a <= first; ++a) {
                for (int b = 0; b <= second; ++b) {
                    const std::array<int, 2> counts{a, b};
                    std::array<int, 2> restored{};
                    for (int row = 0; row < shape.batch(); ++row) {
                        for (int j = 0; j < counts[shape.row(row)]; ++j) {
                            const int col = row * shape.width + j;
                            require(col < shape.columns(), "commit outside packed records");
                            ++restored[shape.row(col / shape.width)];
                        }
                    }
                    require(restored == counts, "partial commit or cancellation crossed lanes");
                }
            }
        }
    }
    const auto graphs = std::count_if(visits.begin(), visits.end(), [](int key) { return key != 0; });
    require(graphs == VerifyShape::graphs(8, true) && graphs == 42, "graph reservation mismatch");

    PairAcceptance prose, code;
    for (int i = 0; i < 12; ++i) {
        prose.observe(7, 0);
        prose.learn(7, 0);
        code.observe(7, 7);
        code.learn(7, 7);
    }
    require(prose.survival[1] == 0.9, "censored ranks were trained as rejections");
    require(prose.forecast(7, true, .12, .08) == 2 && code.forecast(7, true, .12, .08) == 7,
            "a weak lane constrained its peer");
    prose.paired = true;
    for (int budget = 0; budget <= 7; ++budget) {
        require(prose.forecast(budget, false, .15, .1) == budget, "survivor did not promote immediately");
    }
    prose.paired = false;
    require(prose.forecast(7, false, .15, .1) < 7, "solo adaptation never resumed");
}

void solo_tail() {
    // All seven selector probabilities alias to one decile. The prefix
    // always succeeds. Its last comparison always fails.
    std::array<float, 7> p;
    p.fill(.97f);
    PleDraftPrice weak, strong, censored;
    for (unsigned r = 0; r < 20; ++r) {
        weak.observe(p, 6, .2, 0, true, true);
        strong.observe(p, 7, .2, 0, true, true);
        censored.observe(p, 1, .2, 0, true, true);
    }
    const auto choose = [&](const PleDraftPrice& price) { return price.choose(p, .15, .10, true, true); };
    require(weak.pipeline() && !weak.pipeline(true) && choose(weak) == 6,
            "repeated final rejection hidden by strong leading ranks");
    SoloDraftCensus census;
    census.observe(weak, p, 6, 6, .15, .10, true, true);
    census.observe(weak, p, 7, 2, .15, .10, true, false);
    census.observe(weak, std::span(p).first(1), 1, 0, .15, .10, true, true);
    require(census.offered_depth == std::array<std::uint32_t, 7>{1, 0, 0, 0, 0, 1, 1} &&
            census.reached == std::array<std::uint32_t, 7>{3, 2, 2, 1, 1, 1, 0} &&
            census.first_rejection == std::array<std::uint32_t, 7>{1, 0, 1, 0, 0, 0, 0} &&
            census.rank_saved == 1 && !census.rank_added && !census.io_saved && !census.io_added,
            "solo census counted a censored rejection, changed a cut, or lost its counterfactual");
    require(strong.pipeline(true) && choose(strong) == 7, "lost sustained wide blocks");
    require(censored.overprediction == std::array<double, 7>{}, "trained an unreached suffix");
    for (int i = 0; i < 3; ++i) { weak.observe(std::span(p).first(6), 6, .2, 0, true, true); }
    require(choose(weak) == 7, "missing recovery probe");
    for (int i = 0; i < 12; ++i) { weak.observe(p, 7, .2, 0, true, true); }
    require(weak.pipeline(true) && choose(weak) == 7, "failed to relearn a strong tail");
    p[3] = std::numeric_limits<float>::quiet_NaN();
    require(choose(weak) == 3, "priced a non-finite tail");
    p.fill(.72f);
    PleDraftPrice quick, delayed;
    quick.observe(p, 2, .60, 0);
    delayed.observe(p, 2, .60, 2000000.);
    require(quick.choose(p, .15, .10, true, true, true) == delayed.choose(p, .15, .10, true, true, true),
            "identical demand changed width with wall time");
}

void demand_pricing() {
    std::array<float, 7> strong, weak;
    strong.fill(.99f);
    weak.fill(.04f);
    PairAcceptance prose, code;
    auto& cold = prose.prices[1];
    auto& hot = code.prices[1];
    require(cold.choose(weak, .12, .08) == 1 && hot.choose(strong, .12, .08) == 7,
            "first round ignored current selector confidence");
    const auto old = prose.forecast(7, true, .12, .08);
    require(old == 7, "unexpected forecast on an unobserved request");
    for (int i = 0; i < 3; ++i) {
        cold.observe(weak, 0, .86, 450000);
        hot.observe(strong, 7, .05, 0);
        require(!cold.pipeline() && hot.pipeline() == (i >= 1), "premature or missing chaining");
    }
    require(cold.choose(strong, .12, .08) == 2 && cold.choose(strong, .12, .08, false) == 7,
            "cold struggling lane ignored SSD price or its ablation");
    require(prose.prices[0].choose(strong, .15, .10) == 7 && !code.prices[0].pipeline(),
            "old pair contaminated survivor");
    auto pause = prose;
    for (int i = 0; i < 24; ++i) {
        int n = cold.choose(strong, .12, .08);
        cold.observe(std::span(strong).first(n), n, .03, 0);
    }
    require(cold.pipeline() && !pause.prices[1].pipeline(), "no recovery or history shared across checkpoints");
    hot.observe(strong, 1, .6, 500000);
    require(!hot.pipeline(), "a rejection did not stop blind full-width chaining");
    PleDraftPrice fresh;
    fresh.calibration.reset_sampled();
    const auto prior = fresh.calibration;
    std::array<float, 4> ranks{.09f, .67f, .98f, .22f};
    fresh.observe(ranks, 1, .4, 150000);
    require(fresh.calibration.accept[0] > prior.accept[0] && fresh.calibration.accept[6] < prior.accept[6] &&
            fresh.calibration.accept[9] == prior.accept[9] && fresh.calibration.accept[2] == prior.accept[2],
            "calibration used an unreached suffix");
    ranks[1] = std::numeric_limits<float>::quiet_NaN();
    require(fresh.choose(ranks, .12, .08) == 1, "invalid confidence consumed");
    fresh.observe(ranks, 4, .1, 0);
    require(fresh.calibration.accept[9] == prior.accept[9], "trained past invalid confidence");
    fresh.observe(ranks, 4, .1, 0);
    require(!fresh.repeat(7), "invalid confidence funded a repeat");
    require(!fresh.choose({}, .12, .08) && fresh.choose(std::span(ranks).first(1), .12, .08) == 1,
            "widened the remaining context");

    PleDraftPrice stable;
    const auto three = std::span(strong).first(3);
    stable.observe(three, 3, 0, 0);
    require(!stable.repeat(7), "one observation bypassed the selector");
    stable.observe(three, 3, 0, 0);
    require(stable.repeat(7) == 3 && stable.repeat(3) == 3 && !stable.repeat(2), "repeat exceeded budget");
    auto rejected = stable;
    rejected.observe(three, 2, 0, 0);
    require(!rejected.repeat(7), "rejection did not cancel a repeat");
    stable.observe(three, 3, 0, 0, false);
    require(!stable.repeat(7), "predicted round self-reinforced");
    stable.observe(three, 3, 0, 0);
    stable.observe(std::span(strong).first(2), 2, 0, 0);
    require(!stable.repeat(7), "mixed depths funded a repeat");

    // A weak lane can repeatedly reach a rejection at the last draft.
    // Reaching that comparison cannot pay for bypassing a new selector.
    for (unsigned depth : {1U, 2U}) {
        PleDraftPrice short_lane;
        const auto cut = std::span(weak).first(depth);
        for (int step = 0; step < 260; ++step) {
            short_lane.observe(cut, depth - 1, .95, 450000);
            require(!short_lane.pipeline() && !short_lane.repeat(7),
                    "reaching a rejected draft funded a blind chain");
        }
        short_lane.observe(cut, depth, .95, 450000);
        require(!short_lane.repeat(7), "one full acceptance funded a repeat after rejections");
        short_lane.observe(cut, depth, .95, 450000);
        require(short_lane.repeat(7) == static_cast<int>(depth), "fully accepted C2 cuts lost recovery");
    }

    // Independent first-rejection enumeration, for both profiles and every
    // suffix length. Zero drafts is not a valid single-row chain graph.
    std::mt19937 rng(49061);
    for (int trial = 0; trial < 2000; ++trial) {
        PleDraftPrice lane;
        const double fixed = trial % 2 ? .10 : .08, column = trial % 2 ? .15 : .12;
        lane.read_ns_per_column = rng() % 1600000;
        for (auto& rate : lane.calibration.accept) { rate = (1 + rng() % 999) * .001; }
        std::array<float, 7> p{};
        Rates rates{};
        for (int j = 0; j < 7; ++j) {
            const int bin = rng() % 10;
            p[j] = .05f + .1f * bin;
            rates[j] = lane.calibration.accept[bin];
        }
        const int n = 1 + rng() % 7;
        const int k = lane.choose(std::span(p).first(n), column, fixed);
        require(1 <= k && k <= n, "draft budget exceeded");
        const auto score = [&](int depth) {
            const double price = std::min(1440000., lane.read_ns_per_column) / 8000000.;
            return progress(rates, depth) / (1 + fixed + depth * (column + price));
        };
        for (int j = 1; j <= n; ++j) {
            require(score(k) + 1e-12 >= score(j), "nonoptimal draft given current deciles and I/O price");
        }
    }
}

int main() {
    pair_order_control();
    demand_pricing();
    solo_tail();
    packed_rounds();
    PairAcceptance slow, fast;
    slow.observe(0, 0);
    for (int i = 0; i < 4; ++i) {
        require(slow.limit(7) == 7, "premature downshift");
        slow.observe(7, 2);
        fast.observe(7, 6);
    }
    require(slow.limit(7) == 2 && fast.limit(7) == 7, "pair lanes did not separate");
    require(slow.limit(0) == 0 && slow.limit(1) == 1, "context limit widened");
    const auto paused = slow;
    for (int i = 0; i < 3; ++i) { slow.observe(2, 0); }
    require(slow.limit(7) == 3 && paused.limit(7) == 2, "probe state crossed lanes");
    for (int i = 0; i < 10; ++i) { slow.observe(2, 2); }
    require(slow.limit(7) == 7, "acceptance recovery failed");

    Rates perfect, poor;
    perfect.fill(1.0);
    poor.fill(0.0);
    auto flat = [](int) { return 1.0; };
    require(pair_verify_cap({2, 7}, poor, perfect, true, flat) == 7, "wide lane lost on cheap verify");
    require(pair_verify_cap({2, 7}, poor, perfect, true, [](int k) { return 1.0 + 2.0 * k; }) == 0,
            "expensive verification ignored");
    require(pair_verify_cap({2, 7}, perfect, perfect, true, flat, 3.0) == 2, "padded suffix was free");
    require(pair_verify_cap({7, 7}, perfect, perfect, true, flat, 3.0) == 7, "charged unpadded width");
    require(pair_verify_cap({0, 0}, perfect, perfect, false, flat) == 0, "empty pair");
    require(pair_verify_cap({1, 0}, perfect, perfect, false, flat) == 1, "last draft");
    require(pair_verify_cap({8, 8}, poor, poor, false, flat) == 0, "tie widened");

    std::mt19937 rng(1701);
    for (int t = 0; t < 2000; ++t) {
        Rates a, b;
        for (auto& r : a) { r = (rng() % 999 + 1) / 1000.0; }
        for (auto& r : b) { r = (rng() % 999 + 1) / 1000.0; }
        const int x = rng() % 9, y = rng() % 9;
        if (std::max(x, y) <= 1) { continue; }
        const auto cost = [slope = (rng() % 200 + 1) / 1000.0](int k) {
            return 1.08 + std::min(0.10, slope) * std::min(k, 3) + slope * std::max(k - 3, 0);
        };
        for (bool balanced : {false, true}) {
            const auto chosen = pair_verify_cap({x, y}, a, b, balanced, cost);
            require(chosen >= 0 && chosen <= std::max(x, y), "invalid cap");
            require(chosen == pair_verify_cap({y, x}, b, a, balanced, cost), "row-order dependence");
            const auto score = [&](int k) {
                const auto u = progress(a, std::min(x, k)), v = progress(b, std::min(y, k));
                return (balanced ? 4.0 / (1.0 / u + 1.0 / v) : u + v) / cost(k);
            };
            for (int k = 0; k <= std::max(x, y); ++k) {
                require(score(chosen) + 1e-12 >= score(k), "nonoptimal cap for padded round cost");
            }
        }
    }
    std::puts("PASS independent pair acceptance, probes, recovery, cost and first-rejection oracle");
}
