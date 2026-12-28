#pragma once

#include "infernix/ops/ple.h"
#include "models/qwen4_exp/program/ple_access.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace infernix::models::qwen4_exp::detail {

// Stream-ordered CPU shadow of immutable GPU payloads. Both ways of a set
// may be read, or each may have a single writer. A reader never aliases a
// writer, even if the corresponding GPU CTAs run in reverse order.
class PleDirectory {
    static constexpr std::uint32_t empty = UINT32_MAX;
    // Stable slots contain an exact tag. A writer temporarily stores
    // its staging index there. Readers retain their tag.
    // These disjoint in-flight states live only until finish(), in the
    // same byte as LRU and two independent protected bits. A scan may
    // replace a one-touch row, never a decoded row or a second reference.
    static constexpr unsigned hot(std::uint32_t slot) { return 0x02U << (slot & 1U); }
    static constexpr unsigned reader(std::uint32_t slot) { return 0x08U << (slot & 1U); }
    static constexpr unsigned writer(std::uint32_t slot) { return 0x20U << (slot & 1U); }
    std::uint32_t slots_ = 0;
    std::vector<std::uint16_t> compact_;
    std::vector<std::uint32_t> wide_;
    std::vector<std::uint8_t> victim_;
    std::vector<std::uint64_t> seen_;
    std::vector<std::uint32_t> touched_, misses_;
    std::span<ops::PleRowTransfer> commands_;
    std::size_t maximum_rows_ = 0;
    std::uint64_t hits_ = 0, replacements_ = 0, bypasses_ = 0;
    // A fully protected set can bypass the same row many times in one
    // chunk. Reuse an earlier source only on an exact current-call match.
    std::array<std::uint32_t, 256> bypass_source_{};

    // The XOR shift and odd product form a permutation. A multiply-high
    // bucket with at least 2^17 sets spans at most 2^15 consecutive hash
    // values. Its low 15 bits are unique within that set. While writing,
    // a source index may use all 16 bits except the empty sentinel.
    static constexpr bool compact(std::uint32_t slots, std::size_t maximum_rows) noexcept {
        return (std::uint64_t(slots) + 1) / 2 >= (1U << 17) && maximum_rows <= UINT16_MAX;
    }
    static constexpr std::uint32_t hash(std::uint32_t row) noexcept {
        return (row ^ (row >> 16)) * 0x85ebca6bU;
    }
    [[nodiscard]] std::uint32_t base(std::uint32_t row) const noexcept {
        return 2U * static_cast<std::uint32_t>((std::uint64_t(hash(row)) * victim_.size()) >> 32);
    }
    [[nodiscard]] std::uint32_t tag(std::uint32_t row) const noexcept {
        return compact_.empty() ? row : hash(row) & 0x7fffU;
    }
    [[nodiscard]] std::uint32_t read(std::uint32_t slot) const noexcept {
        if (compact_.empty()) { return wide_[slot]; }
        return compact_[slot] == UINT16_MAX ? empty : compact_[slot];
    }
    void write(std::uint32_t slot, std::uint32_t value) noexcept {
        if (compact_.empty()) { wide_[slot] = value; }
        else { compact_[slot] = static_cast<std::uint16_t>(value); }
    }
    [[nodiscard]] std::uint32_t lookup(std::uint32_t row, std::uint32_t start) const noexcept {
        const auto state = victim_[start / 2];
        const auto key = tag(row);
        if (read(start) == key && !(state & writer(start))) { return start; }
        if (start + 1 < slots_ && read(start + 1) == key && !(state & writer(start + 1))) { return start + 1; }
        return empty;
    }
    void touch(std::uint32_t slot, PleAccess access, bool fill = false) noexcept {
        auto& state = victim_[slot / 2];
        const unsigned way = slot & 1U;
        if (fill) { state &= ~hot(slot); }
        if (access == PleAccess::Decode || (!fill && access == PleAccess::Scan)) { state |= hot(slot); }
        state = static_cast<std::uint8_t>((state & ~1U) | (way ^ 1U));
    }

public:
    static constexpr std::uint64_t directory_bytes(std::uint32_t slots, std::size_t maximum_rows,
                                                    std::uint64_t rows = 0) noexcept {
        const auto bytes = compact(slots, maximum_rows) ? sizeof(std::uint16_t) : sizeof(std::uint32_t);
        return bytes * std::uint64_t(slots) + (std::uint64_t(slots) + 1) / 2 + 8 * ((rows + 63) / 64);
    }
    void initialize(std::uint32_t slots, std::size_t maximum_rows, std::uint64_t rows = 0) {
        if (slots == 0 || slots >= ops::kPleCacheStagingBit || maximum_rows >= ops::kPleCacheStagingBit) {
            throw std::invalid_argument("invalid PLE directory dimensions");
        }
        finish(false);
        maximum_rows_ = maximum_rows;
        slots_ = slots;
        if (compact(slots, maximum_rows)) {
            wide_ = {};
            compact_.assign(slots, UINT16_MAX);
        } else {
            compact_ = {};
            wide_.assign(slots, empty);
        }
        victim_.assign((slots + 1) / 2, 0);
        seen_.assign((rows + 63) / 64, 0);
        touched_.reserve(maximum_rows);
        misses_.reserve(maximum_rows);
    }
    [[nodiscard]] bool contains(std::uint32_t row) const noexcept {
        return slots_ != 0 && row != empty && lookup(row, base(row)) != empty;
    }
    // A pending writer only suppresses a speculative host read. It must
    // never count as a committed hit for demand (contains).
    [[nodiscard]] bool covers(std::uint32_t row) const noexcept {
        if (!slots_ || row == empty) { return false; }
        const auto start = base(row);
        if (lookup(row, start) != empty) { return true; }
        for (auto way = start; way < std::min(start + 2U, slots_); ++way) {
            if ((victim_[start / 2] & writer(way)) && misses_[read(way)] == row) { return true; }
        }
        return false;
    }
    [[nodiscard]] std::span<const std::uint32_t> misses() const noexcept { return misses_; }
    [[nodiscard]] std::uint64_t hits() const noexcept { return hits_; }

    [[nodiscard]] std::uint64_t replacements() const noexcept { return replacements_; }
    [[nodiscard]] std::uint64_t bypasses() const noexcept { return bypasses_; }

    // Called in physical input order after successful volume reads. Every
    // first directory lookup is staged. Repeated staged rows (including
    // bypasses) count only once, regardless of earlier anchor prefetch.
    [[nodiscard]] std::uint64_t first_touches(std::size_t first, std::size_t count) {
        if (seen_.empty()) { return 0; }
        std::uint64_t fresh = 0;
        for (auto id : misses().subspan(first, count)) {
            auto& word = seen_.at(id / 64);
            const auto mask = std::uint64_t{1} << (id % 64);
            fresh += !(word & mask);
            word |= mask;
        }
        return fresh;
    }

    struct Traffic {
        std::size_t hits = 0, staged = 0, duplicates = 0;
    };
    // Visit the input ranges in order. New compact sources are allocated
    // monotonically. A repeated source is charged only to its first consumer.
    [[nodiscard]] Traffic traffic(std::size_t first, std::size_t count, std::size_t source) const {
        if (first > commands_.size() || count > commands_.size() - first) {
            throw std::out_of_range("invalid PLE traffic range");
        }
        Traffic result;
        for (const auto& cmd : commands_.subspan(first, count)) {
            if (!(cmd.source & ops::kPleCacheStagingBit)) { ++result.hits; }
            else if ((cmd.source & ~ops::kPleCacheStagingBit) == source) { ++result.staged; ++source; }
            else { ++result.duplicates; }
        }
        return result;
    }

    void prepare(std::span<const std::uint32_t> rows, std::span<ops::PleRowTransfer> out,
                 PleAccess access = PleAccess::Ordinary) {
        finish(false);
        if (!slots_ || rows.size() != out.size() || rows.size() > maximum_rows_) {
            throw std::invalid_argument("invalid PLE transfer extent");
        }
        commands_ = out;
        misses_.clear();
        hits_ = replacements_ = bypasses_ = 0;
        // A fully hot small round never reserves slots or walks a cleanup list.
        if (rows.size() <= 1024) {
            std::size_t i = 0;
            for (; i < rows.size(); ++i) {
                const auto row = rows[i], slot = lookup(row, base(row));
                if (row == empty || slot == empty) { break; }
                touch(slot, access);
                out[i] = {slot, empty};
            }
            if (i == rows.size()) { hits_ = i; return; }
        }
        for (std::uint32_t i = 0; i < rows.size(); ++i) {
            if (i + 12 < rows.size()) {
                const auto next = base(rows[i + 12]);
                if (compact_.empty()) { __builtin_prefetch(wide_.data() + next, 1, 1); }
                else { __builtin_prefetch(compact_.data() + next, 1, 1); }
            }
            const auto row = rows[i];
            if (row == empty) { throw std::out_of_range("invalid PLE row"); }
            const auto start = base(row);
            const auto end = std::min(start + 2U, slots_);
            auto slot = lookup(row, start);
            if (slot != empty) {
                auto& state = victim_[start / 2];
                if (!(state & reader(slot))) {
                    state |= reader(slot);
                    touched_.push_back(slot);
                }
                out[i] = {slot, empty};
                touch(slot, access);
                ++hits_;
                continue;
            }
            // A cold duplicate must use the original pinned source. A third
            // distinct conflict bypasses the set if both ways are in flight.
            std::uint32_t duplicate = empty;
            auto& state = victim_[start / 2];
            for (auto way = start; way < end; ++way) {
                if (state & writer(way)) {
                    if (misses_[read(way)] == row) { duplicate = way; break; }
                    continue;
                }
                if (state & reader(way)) { continue; }
                const bool protected_way = state & hot(way);
                if (access == PleAccess::Scan && protected_way) { continue; }
                if (slot == empty || read(way) == empty) { slot = way; continue; }
                if (read(slot) == empty) { continue; }
                const bool protected_slot = state & hot(slot);
                // Demand takes an unprotected way before comparing recency.
                if (protected_slot != protected_way ? protected_slot : way - start == (state & 1U)) {
                    slot = way;
                }
            }
            if (duplicate != empty) {
                out[i] = {ops::kPleCacheStagingBit | read(duplicate), empty};
                touch(duplicate, access);
                continue;
            }
            const auto source = static_cast<std::uint32_t>(misses_.size());
            if (slot == empty) {
                auto& prior = bypass_source_[(row ^ (row >> 16)) & 255U];
                if (prior < source && misses_[prior] == row) {
                    out[i] = {ops::kPleCacheStagingBit | prior, empty};
                    continue;
                }
                prior = source;
                ++bypasses_;
            }
            out[i] = {ops::kPleCacheStagingBit | source, slot};
            misses_.push_back(row);
            if (slot != empty) {
                replacements_ += read(slot) != empty;
                write(slot, source);
                state |= writer(slot);
                touched_.push_back(slot);
                touch(slot, access, true);
            }
        }
    }

    // Reservations are invalid until payload production and launch both
    // succeed. An aborted writer may already have clobbered its old payload.
    void finish(bool submitted) noexcept {
        for (const auto slot : touched_) {
            auto& state = victim_[slot / 2];
            if (state & writer(slot)) {
                write(slot, submitted ? tag(misses_[read(slot)]) : empty);
                if (!submitted) { state &= ~hot(slot); }
            }
            state &= ~(reader(slot) | writer(slot));
        }
        touched_.clear();
        commands_ = {};
    }
};

} // namespace infernix::models::qwen4_exp::detail
