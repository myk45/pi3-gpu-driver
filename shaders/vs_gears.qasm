# Vertex shader (rendering pass) for gears, same maths as es2gears:
#   N = normalize(NormalMatrix3 * normal); diffuse = max(dot(N, L), 0)
#   Color = diffuse * MaterialColor;   gl_Position = MVP * (position, 1)
#
# VPM in : rows 0..5 = position xyz, normal xyz
# VPM out: Ys|Xs, Zs, 1/Wc, r, g, b                           (Fig. 10)
# Uniforms: MVP 4x4 row-major, NormalMatrix 3x3 row-major, L (normalised),
#           material rgb, xscale, yscale, zscale, zoffset

    ldi vr_setup, 0x00601a00            # read 6 rows
    ldi vw_setup, 0x00001a00
    nop
    nop
    mov ra0, vpm                        # position
    mov ra1, vpm
    mov ra2, vpm
    mov ra3, vpm                        # normal
    mov ra10, vpm
    mov ra11, vpm

    fmul r0, ra0, unif                  # Xc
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
    mov ra7, r0 ; mov sfu_recip, r0
    nop
    nop
    fmul r1, r4, r0
    fsub r1, 2.0, r1
    fmul ra8, r4, r1                    # ra8 = 1/Wc

    fmul r0, ra3, unif                  # N = NormalMatrix * n
    fmul r1, ra10, unif
    fadd r0, r0, r1 ; fmul r1, ra11, unif
    fadd rb12, r0, r1
    fmul r0, ra3, unif
    fmul r1, ra10, unif
    fadd r0, r0, r1 ; fmul r1, ra11, unif
    fadd rb13, r0, r1
    fmul r0, ra3, unif
    fmul r1, ra10, unif
    fadd r0, r0, r1 ; fmul r1, ra11, unif
    fadd rb14, r0, r1

    fmul r0, rb12, rb12                 # 1/|N|
    fmul r1, rb13, rb13
    fadd r0, r0, r1 ; fmul r1, rb14, rb14
    fadd r0, r0, r1
    mov sfu_rsqrt, r0
    fmul r0, rb12, unif                 # N . L (unnormalised), fills SFU latency
    fmul r1, rb13, unif
    fadd r0, r0, r1 ; fmul r1, rb14, unif
    fadd r0, r0, r1 ; mov r3, r4
    fmul r0, r0, r3                     # diffuse
    fmax r0, r0, 0                      # max(., 0.0)
    fmul ra13, r0, unif                 # colour = diffuse * material
    fmul ra14, r0, unif
    fmul ra15, r0, unif

    fmul r0, rb4, ra8                   # Xs, Ys, Zs as in the coordinate shader
    fmul r0, r0, unif
    fmul r1, rb5, ra8
    fmul r1, r1, unif
    ftoi ra9.16a, r0
    ftoi ra9.16b, r1
    fmul r2, rb6, ra8
    fmul r2, r2, unif
    fadd r2, r2, unif

    mov vpm, ra9
    mov vpm, r2
    mov vpm, ra8
    mov vpm, ra13
    mov vpm, ra14
    mov vpm, ra15
    nop ; nop ; thrend
    nop
    nop
