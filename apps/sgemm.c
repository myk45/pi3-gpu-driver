/*
 * SGEMM benchmark on our driver: C = alpha * A.B + beta * C, single precision.
 *
 * The default size matches py-videocore's published sgemm record
 * (96x363 times 363x3072, alpha = beta = 1, 12 threads split 2 x 6) and
 * GFLOPS are computed with its formula, (2pqr + 3pr) / seconds.
 *
 * Each of the 12 QPU jobs computes 48 rows x (r/6) columns; see
 * tools/gen_sgemm.py for the kernel. A is passed to the kernel as a
 * uniform stream, packed k-major per 48-row block (pack time is reported
 * separately). Timing covers cache flush, job launch and completion.
 *
 * --pyvc FILE runs py-videocore's sgemm kernel instead (FILE = the binary
 * its assembler produces for examples/sgemm.py; not part of this repo),
 * with the same inputs, memory layout and uniforms as its example script,
 * so both kernels are timed by the same launcher on the same Pi.
 */
#include "../src/v3d.h"
#include "../build/shaders.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define ROWS 48
#define UNIF_PER_JOB 9

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static float randn(void)
{
    double u1 = (rand() + 1.0) / (RAND_MAX + 2.0), u2 = (rand() + 1.0) / (RAND_MAX + 2.0);
    return (float)(sqrt(-2 * log(u1)) * cos(2 * M_PI * u2));
}

int main(int argc, char **argv)
{
    int p = 96, q = 363, r = 3072, r_div = 6, runs = 20;
    const char *pyvc = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-n") && i + 1 < argc)
            runs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pyvc") && i + 1 < argc)
            pyvc = argv[++i];
        else if (!strcmp(argv[i], "-s") && i + 3 < argc) {
            p = atoi(argv[++i]);
            q = atoi(argv[++i]);
            r = atoi(argv[++i]);
        } else {
            fprintf(stderr, "usage: %s [-n runs] [-s p q r] [--pyvc kernel.bin]\n", argv[0]);
            return 2;
        }
    }
    int p_div = p / ROWS, jobs = p_div * r_div;
    if (p % ROWS || r % (16 * r_div) || q < 1 || jobs > 16) {
        fprintf(stderr, "need p %% 48 == 0, r %% %d == 0, at most 16 jobs\n", 16 * r_div);
        return 2;
    }
    int cols = r / r_div;
    float alpha = 1.0f, beta = 1.0f;

    float *A = malloc(sizeof(float) * p * q), *Bm = calloc((size_t)(q + 2) * r, sizeof(float));
    float *C0 = malloc(sizeof(float) * p * r), *C = malloc(sizeof(float) * p * r);
    float *Apack = malloc(sizeof(float) * p * q);
    srand(0);
    for (int i = 0; i < p * q; i++)
        A[i] = randn();
    for (int i = 0; i < q * r; i++)
        Bm[i] = randn();
    for (int i = 0; i < p * r; i++)
        C0[i] = randn();

    double tp0 = v3d_now();
    for (int b = 0; b < p_div; b++)
        for (int k = 0; k < q; k++)
            for (int i = 0; i < ROWS; i++)
                Apack[(size_t)b * ROWS * q + k * ROWS + i] = A[(size_t)(b * ROWS + i) * q + k];
    double pack_s = v3d_now() - tp0;

    const void *kernel = qpu_sgemm;
    size_t kernel_len = sizeof(qpu_sgemm);
    int unif_per_job = UNIF_PER_JOB;
    if (pyvc) {
        FILE *f = fopen(pyvc, "rb");
        static uint8_t buf[65536];
        if (!f || !(kernel_len = fread(buf, 1, sizeof(buf), f))) {
            perror(pyvc);
            return 1;
        }
        fclose(f);
        kernel = buf;
        unif_per_job = 14;
    }

    struct v3d v;
    if (v3d_open(&v))
        return 1;
    struct v3d_bo code, unif, abo, bbo, cbo;
    if (v3d_bo_alloc(&v, &code, kernel_len, 4096) ||
        v3d_bo_alloc(&v, &unif, 4096, 4096) ||
        v3d_bo_alloc(&v, &abo, sizeof(float) * p * q, 4096) ||
        v3d_bo_alloc(&v, &bbo, sizeof(float) * (q + 2) * r, 4096) ||
        v3d_bo_alloc(&v, &cbo, sizeof(float) * p * r, 4096)) {
        fprintf(stderr, "GPU memory allocation failed\n");
        return 1;
    }
    v3d_bo_write(&code, 0, kernel, kernel_len);
    v3d_bo_write(&abo, 0, pyvc ? A : Apack, sizeof(float) * p * q);
    v3d_bo_write(&bbo, 0, Bm, sizeof(float) * (q + 2) * r);

    int j = 0;
    if (pyvc) {
        /* py-videocore examples/sgemm.py uniform layout, 14 words a thread */
        int pd = p_div, h = (p + 16 * pd - 1) / (16 * pd), w = (r + 64 * r_div - 1) / (64 * r_div);
        for (int i = 0; i < pd; i++)
            for (int c = 0; c < r_div; c++, j++) {
                uint32_t u[14];
                u[0] = unif.bus + j * sizeof(u);
                u[1] = i != pd - 1 ? h : (p - i * h * 16) / 16;
                u[2] = q;
                u[3] = c != r_div - 1 ? w : (r - c * w * 64) / 64;
                u[4] = abo.bus + sizeof(float) * i * 16 * h * q;
                u[5] = bbo.bus + sizeof(float) * c * 64 * w;
                u[6] = cbo.bus + sizeof(float) * ((size_t)i * 16 * h * r + c * 64 * w);
                u[7] = sizeof(float) * q;
                u[8] = sizeof(float) * r;
                u[9] = sizeof(float) * r;
                memcpy(&u[10], &alpha, 4);
                memcpy(&u[11], &beta, 4);
                u[12] = j;
                u[13] = jobs;
                v3d_bo_write(&unif, j * sizeof(u), u, sizeof(u));
            }
    }
    for (int b = 0; b < p_div && !pyvc; b++)
        for (int c = 0; c < r_div; c++, j++) {
            uint32_t u[UNIF_PER_JOB];
            u[0] = abo.bus + sizeof(float) * b * ROWS * q;
            u[1] = bbo.bus + sizeof(float) * c * cols;
            u[2] = cbo.bus + sizeof(float) * ((size_t)b * ROWS * r + c * cols);
            u[3] = q;
            u[4] = cols / 16;
            u[5] = sizeof(float) * r;
            u[6] = sizeof(float) * r;
            memcpy(&u[7], &alpha, 4);
            memcpy(&u[8], &beta, 4);
            v3d_bo_write(&unif, j * sizeof(u), u, sizeof(u));
        }

    v3d_write(&v, V3D_VPMBASE, 16);         /* VPM rows for user programs */
    double *times = calloc(runs, sizeof(double));
    int fail = 0;
    for (int run = 0; run < runs; run++) {
        v3d_bo_write(&cbo, 0, C0, sizeof(float) * p * r);
        double t0 = v3d_now();
        v3d_flush_caches(&v);
        v3d_write(&v, V3D_SRQCS, (1 << 16) | (1 << 8) | (1 << 7) | 1);
        __sync_synchronize();
        for (int i = 0; i < jobs; i++) {
            v3d_write(&v, V3D_SRQUA, unif.bus + i * unif_per_job * 4);
            v3d_write(&v, V3D_SRQUL, unif_per_job);
            v3d_write(&v, V3D_SRQPC, code.bus);
        }
        uint32_t done = 0;
        while (v3d_now() - t0 < 2.0) {
            done = (v3d_read(&v, V3D_SRQCS) >> 16) & 0xff;
            if (done == (uint32_t)jobs)
                break;
        }
        times[run] = v3d_now() - t0;
        if (done != (uint32_t)jobs) {
            fprintf(stderr, "timeout: %u/%d jobs done, SRQCS=%08x\n", done, jobs,
                    v3d_read(&v, V3D_SRQCS));
            v3d_dump_status(&v, "sgemm timeout");
            fail = 1;
            runs = run + 1;
            break;
        }
    }
    v3d_bo_read(&cbo, 0, C, sizeof(float) * p * r);
    v3d_write(&v, V3D_VPMBASE, 0);

    /* reference in double precision */
    double max_err = 0, max_ref = 0;
    for (int i = 0; i < p; i++)
        for (int c = 0; c < r; c++) {
            double s = 0;
            for (int k = 0; k < q; k++)
                s += (double)A[(size_t)i * q + k] * Bm[(size_t)k * r + c];
            double ref = alpha * s + beta * C0[(size_t)i * r + c];
            double e = fabs(ref - C[(size_t)i * r + c]);
            if (!(e <= max_err))
                max_err = e;
            if (fabs(ref) > max_ref)
                max_ref = fabs(ref);
        }

    /* plain single-thread CPU float for context (naive i-k-j loop) */
    double tc0 = v3d_now();
    for (int i = 0; i < p; i++) {
        float *ci = C + (size_t)i * r;
        for (int c = 0; c < r; c++)
            ci[c] = beta * C0[(size_t)i * r + c];
        for (int k = 0; k < q; k++) {
            float a = alpha * A[(size_t)i * q + k];
            const float *bk = Bm + (size_t)k * r;
            for (int c = 0; c < r; c++)
                ci[c] += a * bk[c];
        }
    }
    double cpu_s = v3d_now() - tc0;

    double flops = 2.0 * p * q * r + 3.0 * p * r;
    qsort(times, runs, sizeof(double), cmp_double);
    double best = times[0], med = times[runs / 2];
    printf("==== sgemm %dx%d times %dx%d, %d jobs, %d runs ====\n", p, q, q, r, jobs, runs);
    printf("GPU (%s): best %.4f s = %.2f GFLOPS, median %.4f s = %.2f GFLOPS\n",
           pyvc ? "py-videocore kernel" : "ours", best, flops / best * 1e-9, med, flops / med * 1e-9);
    printf("run times: p10 %.4f  p90 %.4f  worst %.4f s\n", times[runs / 10],
           times[runs * 9 / 10], times[runs - 1]);
    printf("A repack (CPU, not in GPU time): %.4f s\n", pack_s);
    printf("CPU naive 1-thread float: %.4f s = %.2f GFLOPS\n", cpu_s, flops / cpu_s * 1e-9);
    printf("max abs error vs double reference: %.3e (max |C| %.1f)\n", max_err, max_ref);
    int bad = fail || !(max_err < 1e-3 * (max_ref > 1 ? max_ref : 1));
    printf("%s\n", bad ? "FAIL" : "PASS");

    v3d_bo_free(&v, &code);
    v3d_bo_free(&v, &unif);
    v3d_bo_free(&v, &abo);
    v3d_bo_free(&v, &bbo);
    v3d_bo_free(&v, &cbo);
    v3d_close(&v);
    return bad;
}
