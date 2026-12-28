#pragma once

namespace infernix::models::qwen4_exp {

// Classify the original call, never the number of misses remaining after
// GPU filtering. Even a single miss can belong to a long prompt scan.
enum class PleAccess { Ordinary, Decode, Scan };

} // namespace infernix::models::qwen4_exp
