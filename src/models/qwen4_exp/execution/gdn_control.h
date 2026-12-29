#pragma once

#include "core/ssd_weights.h"

namespace infernix::models::qwen4_exp::execution {

// Both T=2..8 (skinny, coherent __ldca) and T=9..16 (MMA, top-level ACQBULK)
// grids are SASS-verified to keep all activation loads strictly after the PDL
// dependency wait with zero read-only constant loads and zero spills.
struct GdnControlWidths {
    int maximum = !rtx_feature("INFERNIX_RTX_GDN_CONTROL", true) ? 0
                : rtx_feature("INFERNIX_RTX_GDN_CONTROL_PAIR", true) ? 16 : 8;

    [[nodiscard]] bool accepts(int columns) const noexcept {
        return columns >= 2 && columns <= maximum;
    }
};

} // namespace infernix::models::qwen4_exp::execution
