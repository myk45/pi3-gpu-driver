/* Texture probe: sample every texel of test textures through TMU0 at texel
 * centres (nearest filtering) and check what comes back.
 * Usage: texture [type]   type 16 = RGBA32R raster (default), 0 = RGBA8888 T-format */
#include "../src/v3d.h"
#include "../src/tex.h"
#include "../build/shaders.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t texel(int x, int y) { return 0xc35a0000u | (y & 255) << 8 | (x & 255); }

static struct v3d v;
static struct v3d_bo code, unif, dst, tex;

/* sample 16 texels of row t starting at s0 */
static int probe(float s0, float ds, float t, uint32_t p0, uint32_t p1, uint32_t got[16])
{
    uint32_t u[6] = { dst.bus, 0, 0, 0, p0, p1 };
    memcpy(&u[1], &s0, 4); memcpy(&u[2], &ds, 4); memcpy(&u[3], &t, 4);
    v3d_bo_write(&unif, 0, u, sizeof(u));
    v3d_flush_caches(&v);
    v3d_write(&v, V3D_SRQCS, (1 << 16) | (1 << 8) | (1 << 7) | 1);
    v3d_write(&v, V3D_SRQUA, unif.bus);
    v3d_write(&v, V3D_SRQUL, 6);
    v3d_write(&v, V3D_SRQPC, code.bus);
    double t0 = v3d_now();
    while (((v3d_read(&v, V3D_SRQCS) >> 16) & 0xff) < 1)
        if (v3d_now() - t0 > 0.5) { fprintf(stderr, "timeout\n"); return -1; }
    v3d_bo_read(&dst, 0, got, 64);
    return 0;
}

int main(int argc, char **argv)
{
    int type = argc > 1 ? atoi(argv[1]) : 16;
    int map = argc > 1 && !strcmp(argv[1], "map");
    static const int sizes[][2] = { {64, 64}, {16, 16}, {128, 32}, {32, 128}, {256, 256},
                                    {8, 8}, {512, 64}, {2048, 4}, {4, 2048}, {256, 200} };
    if (v3d_open(&v))
        return 1;
    if (v3d_bo_alloc(&v, &code, 4096, 4096) || v3d_bo_alloc(&v, &unif, 65536, 4096) ||
        v3d_bo_alloc(&v, &dst, 65536, 4096) || v3d_bo_alloc(&v, &tex, 1 << 20, 4096))
        return 1;
    v3d_bo_write(&code, 0, qpu_tex_probe, sizeof(qpu_tex_probe));
    v3d_write(&v, V3D_VPMBASE, 16);
    if (map) {
        /* "map W H TYPE": memory word i holds i; print the word index each
         * texel (x, y) is read from */
        int w = atoi(argv[2]), h = atoi(argv[3]), ty = atoi(argv[4]);
        uint32_t words = (1 << 20) / 4;
        for (uint32_t i = 0; i < words; i += 1024) {
            uint32_t blk[1024];
            for (int j = 0; j < 1024; j++) blk[j] = i + j;
            v3d_bo_write(&tex, i * 4, blk, sizeof(blk));
        }
        uint32_t p0 = tex_p0(tex.bus, ty), p1 = tex_p1(ty, w, h, 1, 1, 1, 1);
        for (int y = 0; y < h; y++)
            for (int x0 = 0; x0 < w; x0 += 16) {
                uint32_t got[16];
                if (probe((x0 + 0.5f) / w, 1.0f / w, (y + 0.5f) / h, p0, p1, got)) return 1;
                for (int i = 0; i < 16 && x0 + i < w; i++)
                    printf("%d %d %u\n", x0 + i, y, got[i]);
            }
        v3d_write(&v, V3D_VPMBASE, 0);
        v3d_close(&v);
        return 0;
    }
    int total_bad = 0;
    for (unsigned si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        int w = sizes[si][0], h = sizes[si][1];
        uint32_t *img = malloc(4 * w * h);
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                img[y * w + x] = texel(x, y);          /* row 0 first in memory */
        size_t tex_bytes = tex_layout_size(type, w, h);
        uint32_t *mem = calloc(1, tex_bytes);
        tex_store(type, w, h, img, mem);
        v3d_bo_write(&tex, 0, mem, tex_bytes);
        uint32_t p0 = tex_p0(tex.bus, type), p1 = tex_p1(type, w, h, 1, 1, 1, 1);

        int bad = 0, shown = 0, rows_flipped = 0, rows_ok = 0;
        for (int y = 0; y < h; y++)
            for (int x0 = 0; x0 < w; x0 += 16) {
                uint32_t got[16];
                if (probe((x0 + 0.5f) / w, 1.0f / w, (y + 0.5f) / h, p0, p1, got))
                    return 1;
                for (int i = 0; i < 16 && x0 + i < w; i++) {
                    uint32_t want = texel(x0 + i, y);
                    if (got[i] == want) { rows_ok++; continue; }
                    if (got[i] == texel(x0 + i, h - 1 - y)) rows_flipped++;
                    if (shown++ < 4)
                        printf("  %dx%d texel (%d,%d): got %08x want %08x\n", w, h, x0 + i, y, got[i], want);
                    bad++;
                }
            }
        printf("type %d %3dx%-3d: %s (%d of %d texels wrong%s)\n", type, w, h, bad ? "FAIL" : "PASS",
               bad, w * h, rows_flipped == bad && bad ? ", all match a Y-flipped image" : "");
        total_bad += bad;
        free(img);
        free(mem);
    }
    v3d_write(&v, V3D_VPMBASE, 0);
    v3d_bo_free(&v, &code); v3d_bo_free(&v, &unif); v3d_bo_free(&v, &dst); v3d_bo_free(&v, &tex);
    v3d_close(&v);
    return total_bad != 0;
}
