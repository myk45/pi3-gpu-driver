# Fragment shader for gears: depth test + interpolated colour.
# 11 instructions (was 16): each varying's "+ C" add is paired with the next
# varying's multiply, the Z write rides along with the last add, the colour
# write carries the thread-end signal and the scoreboard unlock goes on the
# final delay slot.
#
# Varyings: value = VARYING_READ * W + C. Reading VARYING_READ loads that
# varying's C into r5 for the *next* instruction, so an add that consumes r5
# may share an instruction with the next varying read: it still sees the
# previous C, the new one arrives after.

    fmul r0, vary, ra15                     # r
    fadd r0, r0, r5 ; fmul r1, vary, ra15   # g
    fadd r1, r1, r5 ; fmul r2, vary, ra15   # b
    fadd r2, r2, r5 ; mov tlb_z, rb15       # Z test/update (scoreboard wait)
    fmul.pack8c r3, r0, 1.0                 # tile word 0xAARRGGBB
    fmul.pack8b r3, r1, 1.0
    fmul.pack8a r3, r2, 1.0
    fmul.pack8d r3, 1.0, 1.0                # alpha = 1
    mov tlb_c, r3 ; nop ; thrend
    nop
    nop ; nop ; sbdone
