/* Checks v3d_bo_write / v3d_bo_read (uncached GPU memory) for exactness at
 * odd offsets and lengths, and measures their throughput. */
#include "../src/v3d.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void)
{
    struct v3d v;
    struct v3d_bo bo;
    const size_t size = 4 << 20;
    if (v3d_open(&v) || v3d_bo_alloc(&v, &bo, size, 4096))
        return 1;
    uint8_t *src = malloc(size), *dst = malloc(size), *ref = malloc(size);
    srand(1);
    for (size_t i = 0; i < size; i++)
        src[i] = rand();
    int bad = 0;
    /* exactness: random offsets/lengths, compare against a shadow copy */
    memset(ref, 0, size);
    v3d_bo_write(&bo, 0, ref, size);
    for (int it = 0; it < 2000 && !bad; it++) {
        uint32_t off = (rand() % (size / 4 - 1024)) * 4;      /* bo offsets are word aligned */
        size_t len = rand() % 3000;
        size_t soff = rand() % 64;
        v3d_bo_write(&bo, off, src + soff, len);
        memcpy(ref + off, src + soff, len);
        uint32_t roff = (rand() % (size / 4 - 1024)) * 4;
        size_t rlen = rand() % 3000, doff = rand() % 64;
        v3d_bo_read(&bo, roff, dst + doff, rlen);
        if (memcmp(dst + doff, ref + roff, rlen)) {
            printf("mismatch: read %zu bytes at %u (iteration %d)\n", rlen, roff, it);
            bad = 1;
        }
    }
    v3d_bo_read(&bo, 0, dst, size);
    if (memcmp(dst, ref, size)) {
        printf("full readback mismatch\n");
        bad = 1;
    }
    double t0 = v3d_now();
    for (int i = 0; i < 4; i++)
        v3d_bo_write(&bo, 0, src, size);
    double t1 = v3d_now();
    for (int i = 0; i < 4; i++)
        v3d_bo_read(&bo, 0, dst, size);
    double t2 = v3d_now();
    printf("bo_copy: %s; write %.0f MB/s, read %.0f MB/s\n", bad ? "FAIL" : "PASS",
           4 * size / (t1 - t0) / 1e6, 4 * size / (t2 - t1) / 1e6);
    v3d_bo_free(&v, &bo);
    v3d_close(&v);
    return bad;
}
