#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace infernix::models::qwen4_exp {

// Snapshot at the call site, before hits, coalescing or a pair permutation.
// History includes the committed anchor, never the draft or the KV capacity.
struct PleReadContext {
    std::size_t lanes = 1;
    std::size_t history = 0;
};

// Per-volume admission at the point of I/O. A worker never waits for a
// permit. Count pool groups too, so a warm singleton cannot start io_submit
// behind a still-active burst. Clock admission and row order are independent.
class PleIssuePolicy {
public:
    using Clock = std::chrono::steady_clock;
    using Time = Clock::time_point;
    struct Settings {
        std::chrono::milliseconds cooldown;
        unsigned rounds;
        std::size_t long_pool_from;
    };
    static constexpr Settings defaults{std::chrono::milliseconds{10000}, 64, 65536};
    static constexpr std::size_t kBurst = 24;
    enum class Mode { Aio, Pread, Hybrid, Split };
    enum class Path { Aio, MonitoredAio, Pread };
    enum class Reason { None, Forced, Lead, Startup, Cooldown };
    struct Stats {
        std::uint64_t calls = 0, blocks = 0, stalls = 0, errors = 0, busy = 0, cooled = 0, resumes = 0;
        std::uint64_t long_pool = 0;
        Reason reason;
    };

private:
    struct Feedback {
        std::atomic<Reason> permanent{Reason::None};
        std::atomic<Time> until{Time::min()};
        std::atomic<unsigned> active{0};
        std::atomic<std::uint64_t> long_pool{0};
        // Only the group that saw active transition from 0 to 1 touches
        // these fields. Its release publishes them to the next such group.
        unsigned remaining = 0;
        unsigned backoff = 1;
        Settings settings{};

        void cool(Time end) noexcept {
            remaining = settings.rounds * backoff;
            until.store(end + settings.cooldown * backoff, std::memory_order_release);
            if (backoff < 4) { backoff *= 2; }
        }
        std::atomic<std::uint64_t> calls{0}, blocks{0}, stalls{0}, errors{0}, busy{0}, cooled{0}, resumes{0};
    };
    Mode mode_;
    std::size_t pool_min_;
    std::uint64_t stall_ns_;
    std::unique_ptr<Feedback> feedback_;

public:
    explicit PleIssuePolicy(Mode mode = Mode::Aio, std::size_t pool_min = kBurst, std::uint64_t stall_us = 2000,
                            Settings settings = defaults)
        : mode_(mode), pool_min_(pool_min), stall_ns_(stall_us * 1000),
          feedback_(mode == Mode::Hybrid || mode == Mode::Split ? std::make_unique<Feedback>() : nullptr) {
        if (feedback_) { feedback_->settings = settings; }
    }

    [[nodiscard]] bool burst(std::size_t blocks) const noexcept { return blocks >= pool_min_; }

    // Only an absent/incomplete walk and an explicit pool control can
    // permanently close automatic admission. Latency never sets this flag.
    void disable(Reason cause) noexcept {
        if (!feedback_) { return; }
        auto before = Reason::None;
        feedback_->permanent.compare_exchange_strong(before, cause, std::memory_order_release);
    }

    class Batch {
        Feedback* owner_ = nullptr;
        Path path_ = Path::Aio;
        std::size_t blocks_;
        std::uint64_t budget_;
        Time start_;

        void release() noexcept {
            if (owner_) {
                owner_->active.fetch_sub(1, std::memory_order_release);
                owner_ = nullptr;
            }
        }

    public:
        Batch(PleIssuePolicy& policy, std::size_t blocks, bool warm_solo_decode, Time start = Clock::now(),
              std::size_t history = 0) noexcept
            : blocks_(blocks), budget_(policy.stall_ns_ + blocks * 40000ULL), start_(start) {
            if (!blocks || policy.mode_ == Mode::Aio) { return; }
            path_ = Path::Pread;
            owner_ = policy.feedback_.get();
            if (!owner_) { return; } // forced positional reader
            const auto prior = owner_->active.fetch_add(1, std::memory_order_acq_rel);
            if (!warm_solo_decode || policy.burst(blocks) ||
                owner_->permanent.load(std::memory_order_acquire) != Reason::None) { return; }
            if (owner_->settings.long_pool_from && history >= owner_->settings.long_pool_from) {
                owner_->long_pool.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            if (prior) {
                owner_->busy.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            // Only the first live group can claim or retire a deadline.
            const auto until = owner_->until.load(std::memory_order_acquire);
            // Only a group that could actually use AIO spends a retry
            // credit. A scan, pair or long request cannot exhaust a cooldown.
            if (start < until && (!owner_->settings.rounds || owner_->remaining)) {
                if (owner_->remaining) { --owner_->remaining; }
                owner_->cooled.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            if (until != Time::min()) {
                owner_->until.store(Time::min(), std::memory_order_release);
                owner_->resumes.fetch_add(1, std::memory_order_relaxed);
            }
            path_ = Path::MonitoredAio;
        }
        Batch(const Batch&) = delete;
        Batch& operator=(const Batch&) = delete;
        [[nodiscard]] Path path() const noexcept { return path_; }

        std::uint64_t finish(Time end = Clock::now()) noexcept {
            const auto ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(end - start_).count());
            if (owner_ && path_ == Path::MonitoredAio) {
                owner_->calls.fetch_add(1, std::memory_order_relaxed);
                owner_->blocks.fetch_add(blocks_, std::memory_order_relaxed);
                if (ns > budget_) {
                    owner_->cool(end);
                    owner_->stalls.fetch_add(1, std::memory_order_relaxed);
                } else {
                    owner_->backoff = 1;
                }
            }
            release();
            return ns;
        }

        ~Batch() {
            // An exception is still propagated to the gather owner. Never
            // retry in place, count partial reads as completed, or leak a slot.
            if (owner_ && path_ == Path::MonitoredAio) {
                owner_->cool(Clock::now());
                owner_->errors.fetch_add(1, std::memory_order_relaxed);
            }
            release();
        }
    };

    [[nodiscard]] Stats stats(Time now = Clock::now()) const noexcept {
        if (!feedback_) { return {.reason = mode_ == Mode::Pread ? Reason::Forced : Reason::None}; }
        const auto& f = *feedback_;
        auto reason = f.permanent.load(std::memory_order_acquire);
        if (reason == Reason::None && now < f.until.load(std::memory_order_acquire)) { reason = Reason::Cooldown; }
        return {f.calls.load(std::memory_order_relaxed), f.blocks.load(std::memory_order_relaxed),
                f.stalls.load(std::memory_order_relaxed), f.errors.load(std::memory_order_relaxed),
                f.busy.load(std::memory_order_relaxed), f.cooled.load(std::memory_order_relaxed),
                f.resumes.load(std::memory_order_relaxed), f.long_pool.load(std::memory_order_relaxed), reason};
    }
    [[nodiscard]] static const char* pool_reason(Reason reason) noexcept {
        switch (reason) {
        case Reason::Forced:   return "forced";
        case Reason::Lead:     return "lead";
        case Reason::Startup:  return "startup";
        case Reason::Cooldown: return "cooldown";
        case Reason::None:     return "none";
        }
        return "unknown";
    }
    // The opt-in split control still obeys the same burst and contention gates.
    [[nodiscard]] std::size_t tail_issuers(Path path, std::size_t blocks) const noexcept {
        return mode_ == Mode::Split && path == Path::MonitoredAio && blocks >= 16 ? 2 : 1;
    }
};

} // namespace infernix::models::qwen4_exp
