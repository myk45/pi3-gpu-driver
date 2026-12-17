/* Frame rendering: binning + tile rendering passes, optionally pipelined.
 *
 * Per frame the caller:
 *   frame_begin(f)          -> picks a slot and starts its binning control
 *                              list with the frame-wide state
 *   ...appends shader state + primitives to f->bin (and writes any per-frame
 *   data into buffers indexed by frame_slot(f))...
 *   frame_end(f)            -> runs binning + rendering and waits (synchronous)
 * or
 *   frame_submit(f)         -> runs binning, starts rendering, returns without
 *                              waiting for the render; the next frame's
 *                              binning overlaps this frame's rendering
 *   frame_finish(f)         -> waits for the last submitted render
 *
 * Two slots each own their binning list, tile lists and rendering list. When
 * frame_submit() returns, the slot used two frames ago is free again, so the
 * caller can safely rewrite per-slot data for the next frame.
 */
#ifndef RENDER_H
#define RENDER_H

#include "cl.h"
#include "v3d.h"

#define FRAME_SLOTS 2

struct frame_slot {
    struct v3d_bo tile_alloc;  /* binner output: per-tile lists */
    struct v3d_bo tsda;        /* tile state data array */
    struct v3d_bo overspill;   /* extra binner memory */
    struct v3d_bo bcl_bo, rcl_bo;
    struct v3d_bo fb;          /* own colour buffer (fb_per_slot only) */
};

/* Buffer sizes; frame_init() uses frame_default_opts. */
struct frame_opts {
    uint32_t cl_size;          /* binning / rendering control list buffers */
    uint32_t tile_alloc_size;  /* binner tile list memory */
    uint32_t overspill_size;
    int fb_per_slot;           /* each slot renders into its own buffer, so a
                                  finished frame can be read while the next
                                  one renders */
};
extern const struct frame_opts frame_default_opts;

struct frame {
    struct v3d *v;
    int width, height, tiles_x, tiles_y;
    uint32_t clear_color;      /* 0xAARRGGBB */
    uint32_t clear_z;          /* 24-bit */
    uint32_t config_bits;      /* Configuration Bits record */
    int16_t vp_x16, vp_y16;    /* viewport centre in 1/16 pixel (GL mode) */

    struct v3d_bo fb;          /* colour buffer, linear RGBA8888 (BGRA bytes) */
    struct frame_slot slot[FRAME_SLOTS];
    struct frame_opts opts;
    int cur;                   /* slot being built */
    int render_pending;        /* a submitted render has not been waited for */
    uint8_t render_target;     /* RFC value that marks it done */
    struct cl bin, rend;

    /* called just before the GPU starts rendering into frame_fb(f, slot) */
    void (*before_render)(void *ctx, int slot);
    void *before_render_ctx;

    /* synchronous mode stats of the last frame */
    double bin_us, render_us;
};

int  frame_init(struct frame *f, struct v3d *v, int width, int height);
int  frame_init_opts(struct frame *f, struct v3d *v, int width, int height,
                     const struct frame_opts *o);
/* Colour buffer the given slot renders into. */
static inline struct v3d_bo *frame_fb(struct frame *f, int slot)
{
    return f->opts.fb_per_slot ? &f->slot[slot].fb : &f->fb;
}
/* Slot of the most recently submitted frame. */
static inline int frame_prev_slot(const struct frame *f)
{
    return (f->cur + FRAME_SLOTS - 1) % FRAME_SLOTS;
}
void frame_fini(struct frame *f);
void frame_begin(struct frame *f);
static inline int frame_slot(const struct frame *f) { return f->cur; }
/* All return 0 on success, -1 on GPU timeout (state is dumped to stderr). */
int  frame_submit(struct frame *f);
int  frame_finish(struct frame *f);
int  frame_end(struct frame *f);
/* Copy the framebuffer out as RGBA8 bytes and write a PNG. */
int  frame_save_png(struct frame *f, const char *path);

#endif
