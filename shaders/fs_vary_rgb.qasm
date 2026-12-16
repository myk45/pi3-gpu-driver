# Fragment shader: colour = interpolated varyings (r, g, b), alpha = 1.
# Each varying: value = VARYING_READ * W + C, where W arrives in ra15 and the
# C coefficient lands in r5 as the varying is read.
# Tile buffer word is 0xAARRGGBB: B -> byte a, G -> b, R -> c, A -> d.

    fmul r0, vary, ra15
    fadd r0, r0, r5
    fmul r1, vary, ra15
    fadd r1, r1, r5
    fmul r2, vary, ra15
    fadd r2, r2, r5
    fmul.pack8c r3, r0, 1.0             # red
    fmul.pack8b r3, r1, 1.0             # green
    fmul.pack8a r3, r2, 1.0             # blue
    fmul.pack8d r3, 1.0, 1.0            # alpha
    mov tlb_c, r3                       # implicit scoreboard wait
    nop ; nop ; sbdone
    nop ; nop ; thrend
    nop
    nop
