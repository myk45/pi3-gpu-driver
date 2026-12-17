# Texture probe (user program): samples 16 texels of one row through TMU0
# and DMAs the raw 32-bit results to memory.
# Uniforms: dst, s0, ds, t, then texture config P0, P1 (read by the TMU
# itself when tmu0_t and tmu0_s are written).
# Lane i samples (s0 + i*ds, t).

    mov ra0, unif                       # dst
    mov ra1, unif                       # s0
    mov ra2, unif                       # ds
    mov ra3, unif                       # t
    mov r0, elem_num
    itof r0, r0
    fmul r0, r0, ra2
    fadd r0, r0, ra1
    mov tmu0_t, ra3                     # TMU reads P0
    mov tmu0_s, r0                      # TMU reads P1, starts the lookup
    nop ; nop ; ldtmu0
    mov r1, r4
    ldi r2, 0x1a00                      # VPM write: horizontal, 32-bit, row 0
    mov -, mutex
    mov vw_setup, r2
    mov vpm, r1
    ldi vw_setup, 0x80904000            # VDW: 1 row of 16 words from VPM row 0
    mov vw_addr, ra0
    mov -, vw_wait
    mov mutex_release, r0
    nop ; nop ; thrend
    nop
    nop
