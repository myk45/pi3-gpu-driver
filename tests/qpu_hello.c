/* Milestone 2: run a hand-assembled program on every QPU as user programs. */
#include "../src/v3d.h"
#include "../build/shaders.h"
#include <stdio.h>

#define JOBS 12

int main(void)
{
    struct v3d v;
    if (v3d_open(&v))
        return 1;

    struct v3d_bo code, unif, dst;
    if (v3d_bo_alloc(&v, &code, 4096, 4096) || v3d_bo_alloc(&v, &unif, 4096, 4096) ||
        v3d_bo_alloc(&v, &dst, 4096, 4096))
        return 1;
    v3d_bo_write(&code, 0, qpu_hello_compute, sizeof(qpu_hello_compute));
    v3d_bo_fill32(&dst, 0, 0xcccccccc, JOBS * 64);
    for (uint32_t i = 0; i < JOBS; i++) {
        uint32_t u[2] = { dst.bus, i };
        v3d_bo_write(&unif, i * 8, u, sizeof(u));
    }

    v3d_write(&v, V3D_VPMBASE, 16);                 /* 4 KB of VPM for user programs */
    v3d_flush_caches(&v);
    v3d_write(&v, V3D_SRQCS, (1 << 16) | (1 << 8) | (1 << 7) | 1); /* reset counters */
    __sync_synchronize();

    double t0 = v3d_now();
    for (uint32_t i = 0; i < JOBS; i++) {
        v3d_write(&v, V3D_SRQUA, unif.bus + i * 8);
        v3d_write(&v, V3D_SRQUL, 2);
        v3d_write(&v, V3D_SRQPC, code.bus);
    }
    uint32_t done = 0;
    while (v3d_now() - t0 < 1.0) {
        done = (v3d_read(&v, V3D_SRQCS) >> 16) & 0xff;
        if (done == JOBS)
            break;
    }
    double t1 = v3d_now();
    printf("%u/%u jobs completed in %.1f us (SRQCS=%08x)\n", done, JOBS,
           (t1 - t0) * 1e6, v3d_read(&v, V3D_SRQCS));

    int bad = 0, used[16] = {0};
    for (uint32_t i = 0; i < JOBS; i++) {
        uint32_t row[16];
        v3d_bo_read(&dst, i * 64, row, sizeof(row));
        uint32_t qpu = (row[0] >> 8) & 0xff;
        used[qpu & 15] = 1;
        printf("job %2u ran on QPU %2u:", i, qpu);
        for (int e = 0; e < 16; e++) {
            if (row[e] != ((i << 16) | (qpu << 8) | e))
                bad++;
            printf(" %x", row[e] & 0xff);
        }
        printf("\n");
    }
    int nq = 0;
    for (int q = 0; q < 16; q++)
        nq += used[q];
    printf("%s: %d bad words, %d distinct QPUs used\n", bad ? "FAIL" : "PASS", bad, nq);
    v3d_write(&v, V3D_VPMBASE, 0);
    v3d_bo_free(&v, &code);
    v3d_bo_free(&v, &unif);
    v3d_bo_free(&v, &dst);
    v3d_close(&v);
    return bad != 0 || done != JOBS;
}
