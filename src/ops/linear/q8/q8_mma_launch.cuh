#pragma once
#include "ops/common/math.h"
#include "ops/common/token_slices.h"
#include "ops/linear/q8/q8_a16_mma.cuh"

namespace infernix::ops::detail {
template <class Schedule, class RowPolicy = Q8MmaIdentityRows<Schedule>, int FixedRows = 0,
          int ExactK = 0, class Output, class Epilogue>
void launch_q8_a16_mma(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                       cudaStream_t stream, RowPolicy row_policy = {}) {
    validate_q8_operands(operands);
    if constexpr (FixedRows > 0) {
        if (operands.rows != FixedRows) throw std::invalid_argument("Q8 MMA row count mismatch");
    }
    if constexpr (ExactK > 0) {
        static_assert(ExactK % Schedule::kBlockK == 0);
        if (operands.k != ExactK || operands.padded_k != ExactK)
            throw std::invalid_argument("Q8 MMA requires the exact unpadded K extent");
    }
    if constexpr (Schedule::kStaticK > 0) {
        if (operands.k != Schedule::kStaticK || operands.padded_k != Schedule::kStaticK)
            throw std::invalid_argument("Q8 MMA static K requires matching, padding-free operands");
    }
    if (operands.k % 8 != 0 || operands.padded_k % Schedule::kBlockK != 0)
        throw std::invalid_argument("Q8 MMA requires K aligned to 8 and complete padded K tiles");
    static_assert(Schedule::kBlockRows % RowPolicy::kOutputRowsPerCta == 0);
    constexpr int row_ratio = Schedule::kBlockRows / RowPolicy::kOutputRowsPerCta;
    if (operands.rows % row_ratio != 0)
        throw std::invalid_argument("Q8 MMA row mapping requires complete row pairs");
    for_each_token_slice(operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const dim3 grid(div_up(operands.rows / row_ratio, RowPolicy::kOutputRowsPerCta),
                        div_up(count, Schedule::kBlockTokens));
        const auto launch = [&]<bool Full, bool FullK>() {
            constexpr auto kernel =
                q8_a16_mma_kernel<Schedule, Full, FullK, Output, Epilogue, RowPolicy>;
            const int shared = q8_prepare_shared<q8_mma_shared_bytes<Schedule, Epilogue>, kernel>();
            kernel<<<grid, Schedule::kThreads, shared, stream>>>(operands, output, epilogue,
                                                                 row_policy, offset, count);
            CUDA_CHECK(cudaGetLastError());
        };
        constexpr bool kPaddedFullK = Schedule::kBlockRows != 96;
        const bool full_k =
            kPaddedFullK ? (operands.k % Schedule::kBlockK == 0) : (operands.k == operands.padded_k);
        // A segmented projection can have a permanent row tail. Do not
        // instantiate a full-tile kernel that its launch can never reach.
        if constexpr (!Schedule::kPredicated && FixedRows % Schedule::kBlockRows == 0) {
            if (operands.rows % Schedule::kBlockRows == 0 && count % Schedule::kBlockTokens == 0 &&
                full_k && operands.padded_k % 256 == 0) {
                launch.template operator()<true, true>();
                return;
            }
        }
        if constexpr (ExactK == 0) {
            if (!full_k) {
                launch.template operator()<false, false>();
                return;
            }
        }
        launch.template operator()<false, true>();
    });
}
} // namespace infernix::ops::detail
