/* Firmware mailbox property interface (/dev/vcio).
 *
 * The VideoCore firmware owns GPU power and the GPU memory heap; we ask it
 * for both through the property mailbox. Everything else is done by poking
 * the V3D hardware directly. */
#ifndef MBOX_H
#define MBOX_H

#include <stdint.h>

/* Memory allocation flags (firmware ABI). */
#define MEM_FLAG_DISCARDABLE    (1 << 0)
#define MEM_FLAG_NORMAL         (0 << 2) /* 0x4xxxxxxx alias: L1+L2 cached */
#define MEM_FLAG_DIRECT         (1 << 2) /* 0xCxxxxxxx alias: uncached */
#define MEM_FLAG_COHERENT       (2 << 2) /* 0x8xxxxxxx alias: L2 only */
#define MEM_FLAG_ZERO           (1 << 4)
#define MEM_FLAG_HINT_PERMALOCK (1 << 6)

/* Power domain ids (firmware ABI, see raspberrypi-power.h). */
#define RPI_POWER_DOMAIN_V3D    10

int      mbox_open(void);
void     mbox_close(int fd);

/* Generic single-tag property call. `buf` holds `in_words` request words and
 * receives up to `buf_words` response words. Returns 0 on success. */
int      mbox_property(int fd, uint32_t tag, uint32_t *buf,
                       unsigned in_words, unsigned buf_words);

int      mbox_qpu_enable(int fd, int enable);
int      mbox_set_domain(int fd, uint32_t domain, int on);
int      mbox_get_domain(int fd, uint32_t domain);
uint32_t mbox_mem_alloc(int fd, uint32_t size, uint32_t align, uint32_t flags);
uint32_t mbox_mem_lock(int fd, uint32_t handle);   /* returns bus address */
int      mbox_mem_unlock(int fd, uint32_t handle);
int      mbox_mem_free(int fd, uint32_t handle);
uint32_t mbox_firmware_rev(int fd);

/* Firmware clocks (see raspberrypi-firmware clock ids). */
#define RPI_CLK_V3D 5
int      mbox_set_clock_state(int fd, uint32_t clk, int on);
int      mbox_get_clock_state(int fd, uint32_t clk);
uint32_t mbox_get_clock_rate(int fd, uint32_t clk);
uint32_t mbox_get_max_clock_rate(int fd, uint32_t clk);
uint32_t mbox_set_clock_rate(int fd, uint32_t clk, uint32_t hz);

#endif
