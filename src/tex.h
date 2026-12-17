/* Texture setup for the TMUs: memory layouts and config parameters.
 * Images passed in are RGBA8888 words, row 0 first (OpenGL order: row 0 is
 * t = 0). */
#pragma once
#include <stdint.h>
#include <stddef.h>

enum { TEX_RGBA8888 = 0, TEX_RGBA32R = 16 };

size_t   tex_layout_size(int type, int w, int h);
void     tex_store(int type, int w, int h, const uint32_t *img, uint32_t *mem);
uint32_t tex_word_offset(int type, int w, int h, int x, int y);
uint32_t tex_p0(uint32_t bus, int type);
uint32_t tex_p1(int type, int w, int h, int mag_nearest, int min_nearest, int wrap_s, int wrap_t);
