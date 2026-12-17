#include "v3d.h"
#include "mbox.h"

#include <fcntl.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

double v3d_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static volatile void *map_phys(int memfd, uint32_t phys, uint32_t size)
{
    uint32_t page = phys & ~0xfffu, delta = phys - page;
    void *p = mmap(NULL, size + delta, PROT_READ | PROT_WRITE, MAP_SHARED,
                   memfd, page);
    if (p == MAP_FAILED) {
        perror("mmap /dev/mem");
        return NULL;
    }
    return (volatile char *)p + delta;
}

int v3d_open(struct v3d *v)
{
    memset(v, 0, sizeof(*v));
    /* A launcher running as root may open /dev/mem, drop privileges and
     * pass the descriptor down (quake2/run.sh does this for Quake II, which
     * refuses to run as root). */
    const char *inherited = getenv("V3D_MEMFD");
    if (inherited) {
        v->memfd = dup(atoi(inherited));
        if (v->memfd >= 0)
            fcntl(v->memfd, F_SETFD, FD_CLOEXEC);
    } else {
        v->memfd = open("/dev/mem", O_RDWR | O_SYNC);
    }
    if (v->memfd < 0) {
        perror("open /dev/mem (run as root)");
        return -1;
    }
    v->mbfd = mbox_open();
    if (v->mbfd < 0)
        return -1;

    /* Power: on the Pi 3 the V3D power island belongs to the kernel's
     * bcm2835-power driver, so scripts/v3d-hold-power.sh pins it on. The
     * clock is left at whatever the firmware chose (same as for Mesa). */

    v->regs = map_phys(v->memfd, V3D_PHYS_BASE, V3D_REG_SIZE);
    if (!v->regs)
        return -1;

    uint32_t ident = v3d_read(v, V3D_IDENT0);
    if ((ident & 0x00ffffff) != 0x00443356) {   /* "V3D" */
        fprintf(stderr, "v3d: bad IDENT0 0x%08x: V3D not powered, run scripts/v3d-hold-power.sh\n", ident);
        return -1;
    }

    /* We poll instead of taking interrupts, so mask them while we own the
     * GPU (otherwise the idle kernel driver would see our job completions).
     * Save what the kernel had, to hand the GPU back intact on close. */
    v->saved_intena = v3d_read(v, V3D_INTENA);
    v->saved_bpoa = v3d_read(v, V3D_BPOA);
    v->saved_bpos = v3d_read(v, V3D_BPOS);
    v->saved_vpmbase = v3d_read(v, V3D_VPMBASE);
    v3d_write(v, V3D_INTDIS, 0xffffffff);
    v3d_write(v, V3D_INTCTL, 0xffffffff);
    return 0;
}

void v3d_close(struct v3d *v)
{
    if (v->regs) {
        /* Our overspill memory is about to be freed: never leave it with the
         * binner. Restore the kernel's block, its interrupts and VPM split. */
        v3d_write(v, V3D_BPOA, v->saved_bpoa);
        v3d_write(v, V3D_BPOS, v->saved_bpos);
        v3d_write(v, V3D_VPMBASE, v->saved_vpmbase);
        v3d_write(v, V3D_INTCTL, 0xffffffff);
        v3d_write(v, V3D_INTENA, v->saved_intena);
    }
    if (v->regs)
        munmap((void *)((uintptr_t)v->regs & ~0xfffu), V3D_REG_SIZE);
    if (v->mbfd >= 0)
        mbox_close(v->mbfd);
    if (v->memfd >= 0)
        close(v->memfd);
}

void v3d_flush_caches(struct v3d *v)
{
    v3d_write(v, V3D_L2CACTL, 1u << 2);        /* L2CCLR */
    v3d_write(v, V3D_SLCACTL, 0x0f0f0f0f);     /* TMU0/1, uniforms, icache */
}

void v3d_dump_status(struct v3d *v, const char *when)
{
    fprintf(stderr,
            "[%s] CT0CS=%08x CT0CA=%08x CT0EA=%08x | CT1CS=%08x CT1CA=%08x CT1EA=%08x\n"
            "      PCS=%08x BFC=%u RFC=%u BPCA=%08x BPCS=%08x BPOS=%08x\n"
            "      ERRSTAT=%08x DBGE=%08x FDBGO=%08x FDBGB=%08x FDBGR=%08x FDBGS=%08x\n",
            when,
            v3d_read(v, V3D_CT0CS), v3d_read(v, V3D_CT0CA), v3d_read(v, V3D_CT0EA),
            v3d_read(v, V3D_CT1CS), v3d_read(v, V3D_CT1CA), v3d_read(v, V3D_CT1EA),
            v3d_read(v, V3D_PCS), v3d_read(v, V3D_BFC) & 0xff,
            v3d_read(v, V3D_RFC) & 0xff, v3d_read(v, V3D_BPCA),
            v3d_read(v, V3D_BPCS), v3d_read(v, V3D_BPOS),
            v3d_read(v, V3D_ERRSTAT), v3d_read(v, V3D_DBGE),
            v3d_read(v, V3D_FDBGO), v3d_read(v, V3D_FDBGB),
            v3d_read(v, V3D_FDBGR), v3d_read(v, V3D_FDBGS));
}

int v3d_bo_alloc(struct v3d *v, struct v3d_bo *bo, uint32_t size, uint32_t align)
{
    memset(bo, 0, sizeof(*bo));
    size = (size + 4095) & ~4095u;
    bo->handle = mbox_mem_alloc(v->mbfd, size, align < 4096 ? 4096 : align,
                                MEM_FLAG_DIRECT | MEM_FLAG_ZERO);
    if (!bo->handle) {
        fprintf(stderr, "v3d: mem_alloc(%u) failed\n", size);
        return -1;
    }
    bo->bus = mbox_mem_lock(v->mbfd, bo->handle);
    if (!bo->bus) {
        mbox_mem_free(v->mbfd, bo->handle);
        return -1;
    }
    bo->size = size;
    /* Bus 0xC0000000 alias = uncached view of SDRAM at the same offset. */
    bo->map = map_phys(v->memfd, bo->bus & ~0xc0000000u, size);
    if (!bo->map) {
        v3d_bo_free(v, bo);
        return -1;
    }
    return 0;
}

void v3d_bo_free(struct v3d *v, struct v3d_bo *bo)
{
    if (bo->map)
        munmap((void *)((uintptr_t)bo->map & ~0xfffu), bo->size);
    if (bo->handle) {
        mbox_mem_unlock(v->mbfd, bo->handle);
        mbox_mem_free(v->mbfd, bo->handle);
    }
    memset(bo, 0, sizeof(*bo));
}

/* Device memory faults on unaligned access and memcpy may use unaligned or
 * DC ZVA tricks, so copy word by word through volatile pointers. */
/* Bulk copies to and from the device mapping use aligned 128-bit NEON
 * accesses where possible: each access is one bus transaction on uncached
 * memory, so 16-byte accesses move data ~4x faster than 32-bit ones. */
#ifdef __aarch64__
#include <arm_neon.h>
static size_t copy_out_16(volatile void *dst, const uint8_t *src, size_t len)
{
    if (((uintptr_t)dst & 15) || len < 16)
        return 0;
    size_t n = len & ~(size_t)15;
    uint32_t *d = (uint32_t *)dst;
    for (size_t i = 0; i < n; i += 16) {
        uint32x4_t v = vreinterpretq_u32_u8(vld1q_u8(src + i));
        __asm__ volatile("str %q0, [%1]" :: "w"(v), "r"((char *)d + i) : "memory");
    }
    return n;
}
static size_t copy_in_16(uint8_t *dst, volatile const void *src, size_t len)
{
    if (((uintptr_t)src & 15) || len < 16)
        return 0;
    size_t n = len & ~(size_t)15;
    for (size_t i = 0; i < n; i += 16) {
        uint32x4_t v;
        __asm__ volatile("ldr %q0, [%1]" : "=w"(v) : "r"((const char *)src + i) : "memory");
        vst1q_u8(dst + i, vreinterpretq_u8_u32(v));
    }
    return n;
}
#else
static size_t copy_out_16(volatile void *d, const uint8_t *s, size_t l) { (void)d; (void)s; (void)l; return 0; }
static size_t copy_in_16(uint8_t *d, volatile const void *s, size_t l) { (void)d; (void)s; (void)l; return 0; }
#endif

void v3d_bo_write(struct v3d_bo *bo, uint32_t offset, const void *src, size_t len)
{
    size_t done = copy_out_16((volatile char *)bo->map + offset, src, len);
    offset += done;
    src = (const uint8_t *)src + done;
    len -= done;
    volatile uint32_t *d = (volatile uint32_t *)((volatile char *)bo->map + offset);
    const uint8_t *s = src;
    size_t words = len / 4;
    for (size_t i = 0; i < words; i++) {
        uint32_t w;
        memcpy(&w, s + 4 * i, 4);
        d[i] = w;
    }
    if (len & 3) {
        uint32_t w = d[words];
        memcpy(&w, s + 4 * words, len & 3);
        d[words] = w;
    }
}

void v3d_bo_read(struct v3d_bo *bo, uint32_t offset, void *dst, size_t len)
{
    size_t done = copy_in_16(dst, (volatile char *)bo->map + offset, len);
    offset += done;
    dst = (uint8_t *)dst + done;
    len -= done;
    volatile const uint32_t *s =
        (volatile const uint32_t *)((volatile char *)bo->map + offset);
    uint8_t *d = dst;
    size_t words = len / 4;
    for (size_t i = 0; i < words; i++) {
        uint32_t w = s[i];
        memcpy(d + 4 * i, &w, 4);
    }
    if (len & 3) {
        uint32_t w = s[words];
        memcpy(d + 4 * words, &w, len & 3);
    }
}

void v3d_bo_fill32(struct v3d_bo *bo, uint32_t offset, uint32_t val, size_t len)
{
    volatile uint32_t *d = (volatile uint32_t *)((volatile char *)bo->map + offset);
    for (size_t i = 0; i < len / 4; i++)
        d[i] = val;
}

void v3d_submit_cl(struct v3d *v, int thread, uint32_t start, uint32_t end)
{
    __sync_synchronize();                 /* CPU writes land before the GPU reads */
    v3d_write(v, thread ? V3D_CT1CA : V3D_CT0CA, start);
    v3d_write(v, thread ? V3D_CT1EA : V3D_CT0EA, end);
}

uint8_t v3d_count(struct v3d *v, int thread)
{
    return v3d_read(v, thread ? V3D_RFC : V3D_BFC) & 0xff;
}

int v3d_wait_count(struct v3d *v, int thread, uint8_t target, double timeout_s)
{
    double t0 = v3d_now();
    unsigned spins = 0;
    while (v3d_count(v, thread) != target) {
        if ((++spins & 1023) == 0 && v3d_now() - t0 > timeout_s)
            return -1;
    }
    __sync_synchronize();
    return 0;
}
