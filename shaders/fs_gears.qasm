# Fragment shader for gears: depth test + interpolated colour.

    fmul r0, vary, ra15                 # r = VP*W + C
    fadd r0, r0, r5
    fmul r1, vary, ra15                 # g
    fadd r1, r1, r5
    fmul r2, vary, ra15                 # b
    fadd r2, r2, r5
    mov tlb_z, rb15                     # Z test/update (waits on scoreboard)
    fmul.pack8c r3, r0, 1.0
    fmul.pack8b r3, r1, 1.0
    fmul.pack8a r3, r2, 1.0
    fmul.pack8d r3, 1.0, 1.0
    mov tlb_c, r3
    nop ; nop ; sbdone
    nop ; nop ; thrend
    nop
    nop
