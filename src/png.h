#ifndef PNG_H
#define PNG_H
#include <stdint.h>
/* Write an RGBA8 image (bytes R,G,B,A per pixel) as an uncompressed PNG. */
int png_write_rgba(const char *path, const uint8_t *rgba, int w, int h);
#endif
