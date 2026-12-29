# Fail-closed sm_120a SASS gate for gdn_control_rotate_mma (T=9..16).
# Both the rotation CTAs (block >= 8) and the MMA control CTAs (block < 8)
# must execute ACQBULK unconditionally before ANY global/generic load or
# LDGSTS, with zero read-only constant loads and zero local spills.
/Function :/ { functions++ }
$2 == "ACQBULK" {
    if (rot_loads || ldgsts || early) pre_wait_violation++
    acquired = 1
    waits++
}
/[[:space:]](LDL|STL)[.[:space:]]/ { spill++ }
/[[:space:]]LDGSTS[.]/ {
    if (!acquired) early++
    if (/[.]CONSTANT /) readonly_x++
    ldgsts++
    next
}
/[[:space:]]LDG?[.]E[.]/ {
    if (!acquired) early++
    if (/[.]CONSTANT /) readonly_x++
    rot_loads++
    next
}
/[[:space:]]HMMA[.]/ { hmma++ }
END {
    if (functions != 1 || waits < 1 || pre_wait_violation || early || readonly_x ||
        spill || rot_loads != 2 || ldgsts < 24 || hmma < 8) {
        printf "GDN MMA functions=%d waits=%d pre_wait=%d early=%d read-only=%d spills=%d rot_loads=%d ldgsts=%d hmma=%d\n",
            functions, waits, pre_wait_violation, early, readonly_x, spill, rot_loads, ldgsts, hmma > "/dev/stderr"
        exit 1
    }
}
