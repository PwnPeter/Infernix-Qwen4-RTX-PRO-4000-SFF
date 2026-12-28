# The pinned sm_120a compiler emits two straight-line paths. A uniform
# branch skips the rotation CTA's wait AND exit. Do not credit its wait
# to the control CTA. Fail closed if a new compiler changes this layout.
/Function :/ { functions++ }
$2 == "BRA.U" {
    target = $4
    sub(/^0x0*/, "", target)
    branches++
}
/^[[:space:]]*\/\*[[:xdigit:]]+\*\// {
    pc = $1
    sub(/^\/\*0*/, "", pc)
    sub(/\*\/$/, "", pc)
    if (target != "" && pc == target) {
        control = 1
        acquired = 0
    }
}
$2 == "ACQBULK" { acquired = 1; waits++ }
$2 == "EXIT" { acquired = 0 }
/[[:space:]](LDL|STL)[.[:space:]]/ { spill++ }
/[[:space:]]LDG[.]E[.]EF[.]128 / { weights++; next }
/[[:space:]]LDG?[.]E[.]/ {
    if (!acquired) early++
    if (/[.]CONSTANT /) readonly_x++
    if (control) x++
    else rotation++
}
END {
    if (functions != 1 || branches != 1 || waits != 2 || weights != 8 ||
        rotation != 2 || x != 8 * t || early || readonly_x || spill) {
        printf "GDN T=%d functions=%d branches=%d waits=%d weights=%d rotation=%d x=%d early=%d read-only=%d spills=%d\n",
            t, functions, branches, waits, weights, rotation, x, early, readonly_x, spill > "/dev/stderr"
        exit 1
    }
}
