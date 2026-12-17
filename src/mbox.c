#include "mbox.h"

#include <fcntl.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#define IOCTL_MBOX_PROPERTY _IOWR(100, 0, char *)

#define TAG_GET_FIRMWARE_REV  0x00000001
#define TAG_GET_CLOCK_STATE   0x00030001
#define TAG_SET_CLOCK_STATE   0x00038001
#define TAG_GET_CLOCK_RATE    0x00030002
#define TAG_SET_CLOCK_RATE    0x00038002
#define TAG_GET_MAX_CLOCK_RATE 0x00030004
#define TAG_ALLOCATE_MEMORY   0x0003000c
#define TAG_LOCK_MEMORY       0x0003000d
#define TAG_UNLOCK_MEMORY     0x0003000e
#define TAG_RELEASE_MEMORY    0x0003000f
#define TAG_SET_ENABLE_QPU    0x00030012
#define TAG_GET_DOMAIN_STATE  0x00030030
#define TAG_SET_DOMAIN_STATE  0x00038030

int mbox_open(void)
{
    /* inherited from a privileged launcher, like V3D_MEMFD (see v3d_open) */
    const char *inherited = getenv("V3D_MBOXFD");
    int fd = inherited ? dup(atoi(inherited)) : open("/dev/vcio", 0);
    if (fd < 0)
        perror("open /dev/vcio");
    return fd;
}

void mbox_close(int fd)
{
    if (fd >= 0)
        close(fd);
}

int mbox_property(int fd, uint32_t tag, uint32_t *buf,
                  unsigned in_words, unsigned buf_words)
{
    uint32_t msg[32] __attribute__((aligned(16)));
    unsigned i = 0;

    if (buf_words > 24)
        return -1;
    msg[i++] = 0;                 /* total size, filled below */
    msg[i++] = 0;                 /* request code */
    msg[i++] = tag;
    msg[i++] = buf_words * 4;     /* value buffer size */
    msg[i++] = in_words * 4;      /* request length */
    for (unsigned w = 0; w < buf_words; w++)
        msg[i++] = w < in_words ? buf[w] : 0;
    msg[i++] = 0;                 /* end tag */
    msg[0] = i * 4;

    if (ioctl(fd, IOCTL_MBOX_PROPERTY, msg) < 0) {
        perror("mbox ioctl");
        return -1;
    }
    if (msg[1] != 0x80000000) {
        fprintf(stderr, "mbox: tag 0x%08x failed (0x%08x)\n", tag, msg[1]);
        return -1;
    }
    for (unsigned w = 0; w < buf_words; w++)
        buf[w] = msg[5 + w];
    return 0;
}

int mbox_qpu_enable(int fd, int enable)
{
    uint32_t b[1] = { enable ? 1u : 0u };
    if (mbox_property(fd, TAG_SET_ENABLE_QPU, b, 1, 1))
        return -1;
    return b[0] == 0 ? 0 : -1;
}

int mbox_set_domain(int fd, uint32_t domain, int on)
{
    uint32_t b[2] = { domain, on ? 1u : 0u };
    return mbox_property(fd, TAG_SET_DOMAIN_STATE, b, 2, 2);
}

int mbox_get_domain(int fd, uint32_t domain)
{
    uint32_t b[2] = { domain, 0 };
    if (mbox_property(fd, TAG_GET_DOMAIN_STATE, b, 1, 2))
        return -1;
    return (int)b[1];
}

uint32_t mbox_mem_alloc(int fd, uint32_t size, uint32_t align, uint32_t flags)
{
    uint32_t b[3] = { size, align, flags };
    if (mbox_property(fd, TAG_ALLOCATE_MEMORY, b, 3, 3))
        return 0;
    return b[0];
}

uint32_t mbox_mem_lock(int fd, uint32_t handle)
{
    uint32_t b[1] = { handle };
    if (mbox_property(fd, TAG_LOCK_MEMORY, b, 1, 1))
        return 0;
    return b[0];
}

int mbox_mem_unlock(int fd, uint32_t handle)
{
    uint32_t b[1] = { handle };
    return mbox_property(fd, TAG_UNLOCK_MEMORY, b, 1, 1);
}

int mbox_mem_free(int fd, uint32_t handle)
{
    uint32_t b[1] = { handle };
    return mbox_property(fd, TAG_RELEASE_MEMORY, b, 1, 1);
}

uint32_t mbox_firmware_rev(int fd)
{
    uint32_t b[1] = { 0 };
    if (mbox_property(fd, TAG_GET_FIRMWARE_REV, b, 0, 1))
        return 0;
    return b[0];
}

int mbox_set_clock_state(int fd, uint32_t clk, int on)
{
    uint32_t b[2] = { clk, on ? 1u : 0u };
    return mbox_property(fd, TAG_SET_CLOCK_STATE, b, 2, 2);
}

int mbox_get_clock_state(int fd, uint32_t clk)
{
    uint32_t b[2] = { clk, 0 };
    if (mbox_property(fd, TAG_GET_CLOCK_STATE, b, 1, 2))
        return -1;
    return (int)b[1];
}

uint32_t mbox_get_clock_rate(int fd, uint32_t clk)
{
    uint32_t b[2] = { clk, 0 };
    if (mbox_property(fd, TAG_GET_CLOCK_RATE, b, 1, 2))
        return 0;
    return b[1];
}

uint32_t mbox_get_max_clock_rate(int fd, uint32_t clk)
{
    uint32_t b[2] = { clk, 0 };
    if (mbox_property(fd, TAG_GET_MAX_CLOCK_RATE, b, 1, 2))
        return 0;
    return b[1];
}

uint32_t mbox_set_clock_rate(int fd, uint32_t clk, uint32_t hz)
{
    uint32_t b[3] = { clk, hz, 0 };
    if (mbox_property(fd, TAG_SET_CLOCK_RATE, b, 3, 2))
        return 0;
    return b[1];
}
