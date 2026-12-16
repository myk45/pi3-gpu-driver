# Milestone 2: a QPU "user program" (compute job).
# Uniforms: [0] destination bus address, [1] job index.
# Writes one 16-wide row: value = index<<16 | qpu_num<<8 | element_number,
# through the VPM and a VDW DMA store to dst + index*64.

    mov ra0, unif                       # dst
    mov ra1, unif                       # index
    mov r1, elem_num ; mov r2, qpu_num
    shl r2, r2, 8
    shl r3, ra1, 8
    shl r3, r3, 8
    add r1, r1, r2
    add r1, r1, r3                      # value
    ldi r2, 0x1a00                      # VPM write: horizontal, 32-bit, stride 1
    mov -, mutex                        # serialise VPM/VDW use between QPUs
    or vw_setup, ra1, r2                # ... row Y = index
    mov vpm, r1
    ldi r2, 0x80904000                  # VDW: 1 row of 16 words, horizontal
    shl r3, ra1, 7                      # VPMBASE = {Y, X=0} at bits 13:3
    or vw_setup, r2, r3
    shl r3, ra1, 6                      # 64 bytes per row in memory
    add vw_addr, ra0, r3                # starts the DMA
    mov -, vw_wait                      # wait for it to land
    mov mutex_release, r0
    nop ; nop ; thrend
    nop
    nop
