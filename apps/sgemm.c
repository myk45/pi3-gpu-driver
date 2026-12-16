/*
 * SGEMM benchmark on our driver: C = alpha * A.B + beta * C, single precision.
 *
 * The default size matches py-videocore's published sgemm record
 * (96x363 times 363x3072, alpha = beta = 1, 12 threads) and GFLOPS are
 * computed with its formula, (2pqr + 3pr) / seconds.
 *
 * Each QPU job computes 24 rows x (r / r_div) columns, 12 jobs for the
 * default size; see tools/gen_sgemm.py for the kernel. A is passed to the
 * kernel as a uniform stream, packed per 24-row block (pack time is
 * reported separately). Timing covers cache flush, job launch and
 * completion.
 *
 * Verification (outside the timed region): after every run the whole of C
 * is read back and every element is checked against a double-precision
 * reference, within the float32 forward error bound of its own dot
 * product,
 *     |C - ref| <= (q + 3) * 2^-23 * (|alpha| sum_k |A_ik B_kj| + |beta C_ij|)
 * (2^-23 rather than 2^-24 so the bound holds for truncating rounding too).
 * Every run must also be bit-identical to the first.
 *
 * --pyvc FILE runs py-videocore's sgemm kernel instead (FILE = the binary
 * its assembler produces for examples/sgemm.py; not part of this repo),
 * with the same inputs, memory layout and uniforms as its example script,
 * so both kernels are timed by the same launcher on the same Pi.
 * --bin FILE runs a raw binary of our kernel (for experiments).
 */
#include "../src/v3d.h"
#include "../build/shaders.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define ROWS 24             /* rows of C per job */
#define COLS 32             /* columns of C per inner block */
#define MAX_JOBS 12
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
    int p = 96, q = 363, r = 3072, runs = 20;
    float alpha = 1.0f, beta = 1.0f;
    const char *pyvc = NULL, *binfile = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-n") && i + 1 < argc)
            runs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-a") && i + 1 < argc)
            alpha = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "-b") && i + 1 < argc)
            beta = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "--pyvc") && i + 1 < argc)
            pyvc = argv[++i];
        else if (!strcmp(argv[i], "--bin") && i + 1 < argc)
            binfile = argv[++i];
        else if (!strcmp(argv[i], "-s") && i + 3 < argc) {
            p = atoi(argv[++i]);
            q = atoi(argv[++i]);
            r = atoi(argv[++i]);
        } else {
            fprintf(stderr, "usage: %s [-n runs] [-s p q r] [-a alpha] [-b beta]\n"
                    "          [--pyvc kernel.bin] [--bin our_kernel.bin]\n", argv[0]);
            return 2;
        }
    }
    if (runs < 1)
        runs = 1;

    /* job grid */
    int p_div, r_div;
    if (pyvc) {
        p_div = 2;
        r_div = 6;
        if (p % 32 || r % 384 || q < 2) {
            fprintf(stderr, "--pyvc needs p %% 32 == 0, r %% 384 == 0\n");
            return 2;
        }
    } else {
        p_div = p / ROWS;
        r_div = p_div > 0 && p_div <= MAX_JOBS ? MAX_JOBS / p_div : 0;
        while (r_div > 1 && r % (COLS * r_div))
            r_div--;
        if (p % ROWS || !p_div || p_div > MAX_JOBS || r % (COLS * r_div) || q < 1) {
            fprintf(stderr, "need p %% %d == 0 with p <= %d, r %% %d == 0, q >= 1\n",
                    ROWS, ROWS * MAX_JOBS, COLS);
            return 2;
        }
    }
    int jobs = p_div * r_div, cols = r / r_div;
    size_t pq = (size_t)p * q, pr = (size_t)p * r;

    float *A = malloc(sizeof(float) * pq), *Bm = calloc((size_t)(q + 2) * r, sizeof(float));
    float *C0 = malloc(sizeof(float) * pr), *C = malloc(sizeof(float) * pr);
    float *first = malloc(sizeof(float) * pr), *Apack = malloc(sizeof(float) * pq);
    double *ref = malloc(sizeof(double) * pr), *bound = malloc(sizeof(double) * pr);
    srand(0);
    for (size_t i = 0; i < pq; i++)
        A[i] = randn();
    for (size_t i = 0; i < (size_t)q * r; i++)
        Bm[i] = randn();
    for (size_t i = 0; i < pr; i++)
        C0[i] = randn();

    /* A stream: per 24-row block, k-major, rows in the kernel's pair order */
    double tp0 = v3d_now();
    for (int b = 0; b < p_div && !pyvc; b++)
        for (int k = 0; k < q; k++)
            for (int m = 0; m < ROWS / 2; m++)
                for (int h = 0; h < 2; h++)
                    Apack[(size_t)b * ROWS * q + (size_t)k * ROWS + 2 * m + h] =
                        A[(size_t)(b * ROWS + m + h * ROWS / 2) * q + k];
    double pack_s = v3d_now() - tp0;

    /* double-precision reference and per-element error bound */
    const double u = ldexp(1.0, -23);
    for (int i = 0; i < p; i++)
        for (int c = 0; c < r; c++) {
            double s = 0, sa = 0;
            for (int k = 0; k < q; k++) {
                double t = (double)A[(size_t)i * q + k] * Bm[(size_t)k * r + c];
                s += t;
                sa += fabs(t);
            }
            size_t e = (size_t)i * r + c;
            ref[e] = alpha * s + beta * (double)C0[e];
            bound[e] = (q + 3) * u * (fabs(alpha) * sa + fabs(beta * (double)C0[e])) + 1e-30;
        }

    const void *kernel = qpu_sgemm;
    size_t kernel_len = sizeof(qpu_sgemm);
    int unif_per_job = UNIF_PER_JOB;
    if (pyvc || binfile) {
        const char *path = pyvc ? pyvc : binfile;
        FILE *f = fopen(path, "rb");
        static uint8_t buf[65536];
        if (!f || !(kernel_len = fread(buf, 1, sizeof(buf), f))) {
            perror(path);
            return 1;
        }
        fclose(f);
        kernel = buf;
        if (pyvc)
            unif_per_job = 14;
    }

    struct v3d v;
    if (v3d_open(&v))
        return 1;
    struct v3d_bo code, unif, abo, bbo, cbo;
    if (v3d_bo_alloc(&v, &code, kernel_len, 4096) ||
        v3d_bo_alloc(&v, &unif, 4096, 4096) ||
        v3d_bo_alloc(&v, &abo, sizeof(float) * pq, 4096) ||
        v3d_bo_alloc(&v, &bbo, sizeof(float) * (q + 2) * r, 4096) ||
        v3d_bo_alloc(&v, &cbo, sizeof(float) * pr, 4096)) {
        fprintf(stderr, "GPU memory allocation failed\n");
        return 1;
    }
    v3d_bo_write(&code, 0, kernel, kernel_len);
    v3d_bo_write(&abo, 0, pyvc ? A : Apack, sizeof(float) * pq);
    v3d_bo_write(&bbo, 0, Bm, sizeof(float) * (q + 2) * r);

    int j = 0;
    if (pyvc) {
        /* py-videocore examples/sgemm.py uniform layout, 14 words a thread */
        int pd = p_div, h = (p + 16 * pd - 1) / (16 * pd), w = (r + 64 * r_div - 1) / (64 * r_div);
        for (int i = 0; i < pd; i++)
            for (int c = 0; c < r_div; c++, j++) {
                uint32_t uu[14];
                uu[0] = unif.bus + j * sizeof(uu);
                uu[1] = i != pd - 1 ? h : (p - i * h * 16) / 16;
                uu[2] = q;
                uu[3] = c != r_div - 1 ? w : (r - c * w * 64) / 64;
                uu[4] = abo.bus + sizeof(float) * i * 16 * h * q;
                uu[5] = bbo.bus + sizeof(float) * c * 64 * w;
                uu[6] = cbo.bus + sizeof(float) * ((size_t)i * 16 * h * r + c * 64 * w);
                uu[7] = sizeof(float) * q;
                uu[8] = sizeof(float) * r;
                uu[9] = sizeof(float) * r;
                memcpy(&uu[10], &alpha, 4);
                memcpy(&uu[11], &beta, 4);
                uu[12] = j;
                uu[13] = jobs;
                v3d_bo_write(&unif, j * sizeof(uu), uu, sizeof(uu));
            }
    }
    for (int b = 0; b < p_div && !pyvc; b++)
        for (int c = 0; c < r_div; c++, j++) {
            uint32_t uu[UNIF_PER_JOB];
            uu[0] = abo.bus + sizeof(float) * b * ROWS * q;
            uu[1] = bbo.bus + sizeof(float) * c * cols;
            uu[2] = cbo.bus + sizeof(float) * ((size_t)b * ROWS * r + c * cols);
            uu[3] = q;
            uu[4] = cols / COLS;
            uu[5] = sizeof(float) * r;
            uu[6] = sizeof(float) * r;
            memcpy(&uu[7], &alpha, 4);
            memcpy(&uu[8], &beta, 4);
            v3d_bo_write(&unif, j * sizeof(uu), uu, sizeof(uu));
        }

    v3d_write(&v, V3D_VPMBASE, 16);         /* VPM rows for user programs */
    double *times = calloc(runs, sizeof(double));
    int fail = 0;
    long over_bound = 0, nonfinite = 0, nondeterministic = 0;
    double worst_ratio = 0, max_err = 0;
    for (int run = 0; run < runs; run++) {
        v3d_bo_write(&cbo, 0, C0, sizeof(float) * pr);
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

        /* verify this run, every element (not timed) */
        v3d_bo_read(&cbo, 0, C, sizeof(float) * pr);
        for (size_t e = 0; e < pr; e++) {
            double err = fabs((double)C[e] - ref[e]);
            if (!isfinite(C[e]) || !isfinite(err)) {
                nonfinite++;
                continue;
            }
            if (err > bound[e]) {
                if (over_bound < 8 && run == 0)
                    fprintf(stderr, "  mismatch C[%zu][%zu] = %g, expected %g\n",
                            e / r, e % r, C[e], ref[e]);
                over_bound++;
            }
            if (err / bound[e] > worst_ratio)
                worst_ratio = err / bound[e];
            if (err > max_err)
                max_err = err;
        }
        if (run == 0 && getenv("SGEMM_DUMP")) {     /* debugging aid: raw A, B, C0, C */
            FILE *f = fopen(getenv("SGEMM_DUMP"), "wb");
            if (f) {
                fwrite(A, sizeof(float), pq, f);
                fwrite(Bm, sizeof(float), (size_t)q * r, f);
                fwrite(C0, sizeof(float), pr, f);
                fwrite(C, sizeof(float), pr, f);
                fclose(f);
            }
        }
        if (run == 0)
            memcpy(first, C, sizeof(float) * pr);
        else if (memcmp(first, C, sizeof(float) * pr))
            nondeterministic++;
    }
    v3d_write(&v, V3D_VPMBASE, 0);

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
    printf("==== sgemm %dx%d times %dx%d, alpha %g beta %g, %d jobs, %d runs ====\n",
           p, q, q, r, alpha, beta, jobs, runs);
    printf("GPU (%s): best %.4f s = %.2f GFLOPS, median %.4f s = %.2f GFLOPS\n",
           pyvc ? "py-videocore kernel" : "ours", best, flops / best * 1e-9, med, flops / med * 1e-9);
    printf("run times: p10 %.4f  p90 %.4f  worst %.4f s\n", times[runs / 10],
           times[runs * 9 / 10], times[runs - 1]);
    if (!pyvc)
        printf("A repack (CPU, not in GPU time): %.4f s\n", pack_s);
    printf("CPU naive 1-thread float: %.4f s = %.2f GFLOPS\n", cpu_s, flops / cpu_s * 1e-9);
    printf("verified %d runs x %zu elements: max abs error %.3e, worst error/bound %.3f,\n"
           "  %ld over bound, %ld non-finite, %ld runs not bit-identical to run 1\n",
           runs, pr, max_err, worst_ratio, over_bound, nonfinite, nondeterministic);
    int bad = fail || over_bound || nonfinite || nondeterministic;
    printf("%s\n", bad ? "FAIL" : "PASS");

    v3d_bo_free(&v, &code);
    v3d_bo_free(&v, &unif);
    v3d_bo_free(&v, &abo);
    v3d_bo_free(&v, &bbo);
    v3d_bo_free(&v, &cbo);
    v3d_close(&v);
    return bad;
}
