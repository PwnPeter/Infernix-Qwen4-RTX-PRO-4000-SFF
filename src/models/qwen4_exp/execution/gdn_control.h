#pragma once

#include "core/ssd_weights.h"

namespace infernix::models::qwen4_exp::execution {

// The failed RTX warmup enabled both grids. Neither width class is cleared
// independently. PAIR only extends an explicitly enabled diagnostic run.
struct GdnControlWidths {
    int maximum = !rtx_feature("INFERNIX_RTX_GDN_CONTROL", false) ? 0
                : rtx_feature("INFERNIX_RTX_GDN_CONTROL_PAIR", false) ? 16 : 8;

    [[nodiscard]] bool accepts(int columns) const noexcept {
        return columns >= 2 && columns <= maximum;
    }
};

} // namespace infernix::models::qwen4_exp::execution
