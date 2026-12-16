/* Frame rendering: binning + tile rendering passes.
 *
 * Per frame the caller:
 *   frame_begin(f)          -> starts the binning control list with the
 *                              frame-wide state (tile binning config, clip
 *                              window, viewport, depth config)
 *   ...appends shader state + primitives to f->bin...
 *   frame_end(f)            -> closes the binning list, builds the rendering
 *                              list, runs both passes and waits.
 */
#ifndef RENDER_H
#define RENDER_H

#include "cl.h"
#include "v3d.h"

struct frame {
    struct v3d *v;
    int width, height, tiles_x, tiles_y;
    uint32_t clear_color;      /* 0xAARRGGBB */
    uint32_t clear_z;          /* 24-bit */
    uint32_t config_bits;      /* Configuration Bits record */
    int16_t vp_x16, vp_y16;    /* viewport centre in 1/16 pixel (GL mode) */

    struct v3d_bo fb;          /* colour buffer, linear RGBA8888 (BGRA bytes) */
    struct v3d_bo tile_alloc;  /* binner output: per-tile lists */
    struct v3d_bo tsda;        /* tile state data array */
    struct v3d_bo overspill;   /* extra binner memory */
    struct v3d_bo bcl_bo, rcl_bo;
    struct cl bin, rend;

    /* stats of the last frame */
    double bin_us, render_us;
};

int  frame_init(struct frame *f, struct v3d *v, int width, int height);
void frame_fini(struct frame *f);
void frame_begin(struct frame *f);
/* Returns 0 on success, -1 on GPU timeout (state is dumped to stderr). */
int  frame_end(struct frame *f);
/* Copy the framebuffer out as RGBA8 bytes and write a PNG. */
int  frame_save_png(struct frame *f, const char *path);

#endif
