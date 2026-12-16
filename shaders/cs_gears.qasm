# Coordinate shader (binning pass): position -> clip + screen coordinates.
# One instance shades 16 vertices, one per SIMD element.
#
# VPM in : row 0..2 = position x, y, z
# VPM out: Xc, Yc, Zc, Wc, Ys|Xs (12.4 fixed), Zs, 1/Wc       (Fig. 11)
# Uniforms: MVP as 4 rows of 4 (row-major), xscale, yscale, zscale, zoffset
#           (xscale/yscale in 1/16 pixel per NDC unit)

    ldi vr_setup, 0x00301a00            # read 3 rows, horizontal 32-bit
    ldi vw_setup, 0x00001a00            # write from row 0
    nop
    nop                                 # VPM read latency
    mov ra0, vpm
    mov ra1, vpm
    mov ra2, vpm

    fmul r0, ra0, unif                  # Xc = row0 . (p, 1)
    fmul r1, ra1, unif
    fadd r0, r0, r1 ; fmul r1, ra2, unif
    fadd r0, r0, r1 ; mov r1, unif
    fadd rb4, r0, r1

    fmul r0, ra0, unif                  # Yc
    fmul r1, ra1, unif
    fadd r0, r0, r1 ; fmul r1, ra2, unif
    fadd r0, r0, r1 ; mov r1, unif
    fadd rb5, r0, r1

    fmul r0, ra0, unif                  # Zc
    fmul r1, ra1, unif
    fadd r0, r0, r1 ; fmul r1, ra2, unif
    fadd r0, r0, r1 ; mov r1, unif
    fadd rb6, r0, r1

    fmul r0, ra0, unif                  # Wc
    fmul r1, ra1, unif
    fadd r0, r0, r1 ; fmul r1, ra2, unif
    fadd r0, r0, r1 ; mov r1, unif
    fadd r0, r0, r1
    mov ra7, r0 ; mov sfu_recip, r0     # 1/Wc estimate -> r4
    nop
    nop
    fmul r1, r4, r0                     # Newton-Raphson: r = r * (2 - w*r)
    fsub r1, 2.0, r1
    fmul ra8, r4, r1                    # ra8 = 1/Wc
    nop                                 # regfile write -> read hazard

    fmul r0, rb4, ra8                   # Xs = Xc/Wc * xscale
    fmul r0, r0, unif
    fmul r1, rb5, ra8                   # Ys
    fmul r1, r1, unif
    ftoi ra9.16a, r0
    ftoi ra9.16b, r1
    fmul r2, rb6, ra8                   # Zs = Zc/Wc * zscale + zoffset
    fmul r2, r2, unif
    fadd r2, r2, unif

    mov vpm, rb4
    mov vpm, rb5
    mov vpm, rb6
    mov vpm, ra7
    mov vpm, ra9
    mov vpm, r2
    mov vpm, ra8
    nop ; nop ; thrend
    nop
    nop
