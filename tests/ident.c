/* Milestone 1: power the V3D up, read its identity, allocate GPU memory. */
#include "../src/v3d.h"
#include "../src/mbox.h"
#include <stdio.h>

int main(void)
{
    struct v3d v;
    if (v3d_open(&v))
        return 1;

    uint32_t id0 = v3d_read(&v, V3D_IDENT0);
    uint32_t id1 = v3d_read(&v, V3D_IDENT1);
    uint32_t id2 = v3d_read(&v, V3D_IDENT2);
    printf("firmware rev : %u\n", mbox_firmware_rev(v.mbfd));
    printf("IDENT0 %08x : '%c%c%c' tech version %u\n", id0,
           id0 & 0xff, (id0 >> 8) & 0xff, (id0 >> 16) & 0xff, id0 >> 24);
    printf("IDENT1 %08x : revision %u, %u slices, %u QPUs/slice, %u TMUs/slice,"
           " VPM %u KB, HDR %u\n", id1,
           id1 & 0xf, (id1 >> 4) & 0xf, (id1 >> 8) & 0xf, (id1 >> 12) & 0xf,
           (id1 >> 28) ? (id1 >> 28) : 16, (id1 >> 24) & 0xf);
    printf("IDENT2 %08x : VRI memory %u, TLB %u, TLB depth %u\n", id2,
           id2 & 0xf, (id2 >> 4) & 0xf, (id2 >> 8) & 0xf);

    v3d_write(&v, V3D_SCRATCH, 0xdeadbeef);
    printf("scratch write/read: %08x\n", v3d_read(&v, V3D_SCRATCH));

    struct v3d_bo bo;
    if (v3d_bo_alloc(&v, &bo, 1 << 20, 4096) == 0) {
        v3d_bo_fill32(&bo, 0, 0x12345678, 64);
        uint32_t w;
        v3d_bo_read(&bo, 60, &w, 4);
        printf("1 MB BO at bus 0x%08x, cpu readback %08x\n", bo.bus, w);
        v3d_bo_free(&v, &bo);
    }
    v3d_dump_status(&v, "idle");
    v3d_close(&v);
    return 0;
}
