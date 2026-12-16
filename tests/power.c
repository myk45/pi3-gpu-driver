/* Probe what the firmware needs to bring V3D up without the kernel driver. */
#include "../src/mbox.h"
#include "../src/v3d.h"
#include <fcntl.h>
#include <stdio.h>
#include <sys/mman.h>
#include <unistd.h>

static uint32_t ident(int memfd)
{
    volatile uint32_t *r = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED,
                                memfd, V3D_PHYS_BASE);
    uint32_t v = r[0];
    munmap((void *)r, 4096);
    return v;
}

int main(void)
{
    int fd = mbox_open(), memfd = open("/dev/mem", O_RDWR | O_SYNC);
    printf("domain V3D state=%d clock state=%d rate=%u max=%u ident=%08x\n",
           mbox_get_domain(fd, RPI_POWER_DOMAIN_V3D),
           mbox_get_clock_state(fd, RPI_CLK_V3D),
           mbox_get_clock_rate(fd, RPI_CLK_V3D),
           mbox_get_max_clock_rate(fd, RPI_CLK_V3D), ident(memfd));
    printf("set_domain on -> %d\n", mbox_set_domain(fd, RPI_POWER_DOMAIN_V3D, 1));
    printf("  ident=%08x\n", ident(memfd));
    printf("set_clock_state on -> %d\n", mbox_set_clock_state(fd, RPI_CLK_V3D, 1));
    printf("  ident=%08x\n", ident(memfd));
    uint32_t max = mbox_get_max_clock_rate(fd, RPI_CLK_V3D);
    printf("set_clock_rate %u -> %u\n", max, mbox_set_clock_rate(fd, RPI_CLK_V3D, max));
    printf("domain=%d clock=%d rate=%u ident=%08x\n",
           mbox_get_domain(fd, RPI_POWER_DOMAIN_V3D),
           mbox_get_clock_state(fd, RPI_CLK_V3D),
           mbox_get_clock_rate(fd, RPI_CLK_V3D), ident(memfd));
    return 0;
}
