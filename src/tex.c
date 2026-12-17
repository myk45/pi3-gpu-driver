/* Texture memory layouts (Broadcom VideoCore IV 3D guide, "Texture Memory
 * Formats") and TMU config parameters (Tables 15 and 16). */
#include "tex.h"

static int align(int v, int a) { return (v + a - 1) / a * a; }
static int pow2(int v) { int p = 1; while (p < v) p <<= 1; return p; }

/* word offset of texel (x, y) in raster RGBA32R. Measured with
 * tests/texture.c: rows are a power of two apart. Widths that are not a
 * power of two give an inconsistent layout above 256 (rows in groups of 4
 * with overlapping strides), so callers must use power-of-two widths. */
static uint32_t raster_offset(int w, int x, int y) { return (uint32_t)y * pow2(w) + x; }

uint32_t tex_word_offset(int type, int w, int h, int x, int y)
{
    (void)h;
    switch (type) {
    case TEX_RGBA32R:
    default:
        return raster_offset(w, x, y);
    }
}

size_t tex_layout_size(int type, int w, int h)
{
    switch (type) {
    case TEX_RGBA32R:
    default:
        return (size_t)pow2(w) * align(h, 4) * 4;
    }
}

void tex_store(int type, int w, int h, const uint32_t *img, uint32_t *mem)
{
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            mem[tex_word_offset(type, w, h, x, y)] = img[y * w + x];
}

uint32_t tex_p0(uint32_t bus, int type)
{
    return (bus & ~0xfffu) | (type & 15) << 4;           /* no mipmaps */
}

uint32_t tex_p1(int type, int w, int h, int mag_nearest, int min_nearest, int wrap_s, int wrap_t)
{
    return (uint32_t)(type >> 4 & 1) << 31 | (uint32_t)(h & 2047) << 20 | (uint32_t)(w & 2047) << 8 |
           (mag_nearest ? 1u : 0u) << 7 | (min_nearest ? 1u : 0u) << 4 |
           (uint32_t)(wrap_t & 3) << 2 | (uint32_t)(wrap_s & 3);
}
