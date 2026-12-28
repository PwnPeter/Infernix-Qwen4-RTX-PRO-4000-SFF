#pragma once

#include <array>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace infernix::models::qwen4_exp::detail {

// One persistent owner of the Program's PLE row scratch and volume. A round
// may queue its exact verify read while its known anchors are still on disk.
// Both tasks run on the same thread, in order. Never block submission on I/O.
class PleReader {
    using Task = std::function<void()>;
    std::mutex mutex_;
    std::condition_variable start_, done_;
    std::array<Task, 2> work_;
    unsigned first_ = 0, pending_ = 0; // includes a task currently executing
    bool stop_ = false;
    std::thread worker_;

    void loop() {
        for (;;) {
            Task current;
            {
                std::unique_lock lock(mutex_);
                start_.wait(lock, [&] { return stop_ || pending_; });
                if (!pending_) { return; }
                current = std::move(work_[first_]);
            }
            // Producers catch errors and publish safe gate data on failure.
            current();
            {
                std::lock_guard lock(mutex_);
                first_ ^= 1U;
                if (--pending_ == 0) { done_.notify_one(); }
            }
        }
    }

    void post(Task task) {
        {
            std::lock_guard lock(mutex_);
            if (pending_ == work_.size()) { throw std::logic_error("too many PLE reads in one round"); }
            work_[(first_ + pending_) & 1U] = std::move(task);
            ++pending_;
        }
        start_.notify_one();
    }

    void join() {
        std::unique_lock lock(mutex_);
        done_.wait(lock, [&] { return pending_ == 0; });
    }

public:
    PleReader() : worker_([this] { loop(); }) {}
    ~PleReader() {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        start_.notify_one();
        worker_.join();
    }

    // Also joins a lone anchor read if proposal collection or ordering
    // throws before the verification task can be submitted.
    class Round {
        PleReader& reader_;
        bool posted_ = false;
    public:
        explicit Round(PleReader& reader) : reader_(reader) {}
        Round(const Round&) = delete;
        Round& operator=(const Round&) = delete;
        ~Round() { wait(); }
        void run(Task task) {
            reader_.post(std::move(task));
            posted_ = true;
        }
        void wait() {
            if (posted_) { reader_.join(); posted_ = false; }
        }
    };
};

} // namespace infernix::models::qwen4_exp::detail
