/* Direct V3D (VideoCore IV 3D) hardware access from user space.
 *
 * Register offsets and fields from the "VideoCore IV 3D Architecture
 * Reference Guide" (Broadcom, 2013), Section 10. */
#ifndef V3D_H
#define V3D_H

#include <stddef.h>
#include <stdint.h>

/* BCM2837 (Pi 3): peripherals at 0x3F000000, V3D block at +0xC00000. */
#define V3D_PHYS_BASE   0x3FC00000u
#define V3D_REG_SIZE    0x1000u

/* Registers (byte offsets). */
#define V3D_IDENT0   0x000
#define V3D_IDENT1   0x004
#define V3D_IDENT2   0x008
#define V3D_SCRATCH  0x010
#define V3D_L2CACTL  0x020
#define V3D_SLCACTL  0x024
#define V3D_INTCTL   0x030
#define V3D_INTENA   0x034
#define V3D_INTDIS   0x038
#define V3D_CT0CS    0x100
#define V3D_CT1CS    0x104
#define V3D_CT0EA    0x108
#define V3D_CT1EA    0x10c
#define V3D_CT0CA    0x110
#define V3D_CT1CA    0x114
#define V3D_CT0LC    0x120
#define V3D_CT1LC    0x124
#define V3D_CT0PC    0x128
#define V3D_CT1PC    0x12c
#define V3D_PCS      0x130
#define V3D_BFC      0x134
#define V3D_RFC      0x138
#define V3D_BPCA     0x300
#define V3D_BPCS     0x304
#define V3D_BPOA     0x308
#define V3D_BPOS     0x30c
#define V3D_SQRSV0   0x410
#define V3D_SQRSV1   0x414
#define V3D_SQCNTL   0x418
#define V3D_SRQPC    0x430
#define V3D_SRQUA    0x434
#define V3D_SRQUL    0x438
#define V3D_SRQCS    0x43c
#define V3D_VPACNTL  0x500
#define V3D_VPMBASE  0x504
#define V3D_PCTRC    0x670
#define V3D_PCTRE    0x674
#define V3D_PCTR(n)  (0x680 + 8 * (n))
#define V3D_PCTRS(n) (0x684 + 8 * (n))
#define V3D_DBGE     0xf00
#define V3D_FDBGO    0xf04
#define V3D_FDBGB    0xf08
#define V3D_FDBGR    0xf0c
#define V3D_FDBGS    0xf10
#define V3D_ERRSTAT  0xf20

#define V3D_CTnCS_CTRSTA (1u << 15)
#define V3D_CTnCS_CTRUN  (1u << 5)
#define V3D_CTnCS_CTERR  (1u << 3)

/* A buffer object: GPU memory from the firmware heap, mapped for the CPU.
 * The CPU mapping is uncached device memory: only do naturally aligned
 * 32-bit (or smaller) accesses through it. */
struct v3d_bo {
    uint32_t handle;      /* firmware handle */
    uint32_t bus;         /* GPU (bus) address */
    uint32_t size;
    volatile void *map;   /* CPU mapping */
};

struct v3d {
    int memfd;
    int mbfd;
    volatile uint32_t *regs;
    /* Kernel vc4 state saved at open and restored at close, so Mesa keeps
     * working after this driver exits. */
    uint32_t saved_intena, saved_bpoa, saved_bpos, saved_vpmbase;
};

int  v3d_open(struct v3d *v);
void v3d_close(struct v3d *v);

static inline uint32_t v3d_read(struct v3d *v, uint32_t off)
{
    return v->regs[off / 4];
}

static inline void v3d_write(struct v3d *v, uint32_t off, uint32_t val)
{
    v->regs[off / 4] = val;
}

/* Flush V3D L2 and slice caches (instruction, uniforms, TMU). */
void v3d_flush_caches(struct v3d *v);
void v3d_dump_status(struct v3d *v, const char *when);

int  v3d_bo_alloc(struct v3d *v, struct v3d_bo *bo, uint32_t size, uint32_t align);
void v3d_bo_free(struct v3d *v, struct v3d_bo *bo);

/* Safe copies into/out of device-mapped BOs (32-bit aligned word copies). */
void v3d_bo_write(struct v3d_bo *bo, uint32_t offset, const void *src, size_t len);
void v3d_bo_read(struct v3d_bo *bo, uint32_t offset, void *dst, size_t len);
void v3d_bo_fill32(struct v3d_bo *bo, uint32_t offset, uint32_t val, size_t len);

double v3d_now(void);

/* ---- job submission (src/v3d.c) ---- */

/* Start a control list on CLE thread 0 (binning) or 1 (rendering). */
void v3d_submit_cl(struct v3d *v, int thread, uint32_t start, uint32_t end);
/* Wait until the binning flush count (thread 0) or rendering frame count
 * (thread 1) reaches `target` (mod 256). Returns 0, or -1 on timeout. */
int  v3d_wait_count(struct v3d *v, int thread, uint8_t target, double timeout_s);
uint8_t v3d_count(struct v3d *v, int thread);

#endif
