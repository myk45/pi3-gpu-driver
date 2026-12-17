#include "render.h"
#include "png.h"

#include <stdio.h>
#include <stdlib.h>

const struct frame_opts frame_default_opts = {
    .cl_size = 256u << 10, .tile_alloc_size = 2u << 20, .overspill_size = 1u << 20,
};

int frame_init(struct frame *f, struct v3d *v, int width, int height)
{
    return frame_init_opts(f, v, width, height, &frame_default_opts);
}

int frame_init_opts(struct frame *f, struct v3d *v, int width, int height,
                    const struct frame_opts *o)
{
    memset(f, 0, sizeof(*f));
    f->opts = *o;
    f->v = v;
    f->width = width;
    f->height = height;
    f->tiles_x = (width + 63) / 64;
    f->tiles_y = (height + 63) / 64;
    f->clear_color = 0xff000000;
    f->clear_z = 0xffffff;
    f->config_bits = CFG_ENABLE_FORWARD_FACING | CFG_ENABLE_REVERSE_FACING |
                     CFG_DEPTH_FUNC(DEPTH_ALWAYS);
    if (!o->fb_per_slot && v3d_bo_alloc(v, &f->fb, width * height * 4, 4096))
        return -1;
    for (int i = 0; i < FRAME_SLOTS; i++) {
        struct frame_slot *s = &f->slot[i];
        if (v3d_bo_alloc(v, &s->tile_alloc, o->tile_alloc_size, 4096) ||
            v3d_bo_alloc(v, &s->tsda, 48 * f->tiles_x * f->tiles_y, 4096) ||
            v3d_bo_alloc(v, &s->overspill, o->overspill_size, 4096) ||
            v3d_bo_alloc(v, &s->bcl_bo, o->cl_size, 4096) ||
            v3d_bo_alloc(v, &s->rcl_bo, o->cl_size, 4096))
            return -1;
        if (o->fb_per_slot && v3d_bo_alloc(v, &s->fb, width * height * 4, 4096))
            return -1;
    }
    cl_init(&f->bin, 16384);
    cl_init(&f->rend, 16384);
    return 0;
}

void frame_fini(struct frame *f)
{
    frame_finish(f);
    if (f->fb.handle)
        v3d_bo_free(f->v, &f->fb);
    for (int i = 0; i < FRAME_SLOTS; i++) {
        struct frame_slot *s = &f->slot[i];
        struct v3d_bo *bos[] = { &s->tile_alloc, &s->tsda, &s->overspill,
                                 &s->bcl_bo, &s->rcl_bo, &s->fb };
        for (unsigned k = 0; k < sizeof(bos) / sizeof(bos[0]); k++)
            if (bos[k]->handle)
                v3d_bo_free(f->v, bos[k]);
    }
    cl_free(&f->bin);
    cl_free(&f->rend);
}

void frame_begin(struct frame *f)
{
    struct frame_slot *s = &f->slot[f->cur];
    struct cl *c = &f->bin;
    cl_reset(c);
    cl_tile_binning_mode_config(c, s->tile_alloc.bus, s->tile_alloc.size,
                                s->tsda.bus, f->tiles_x, f->tiles_y,
                                BIN_AUTO_INIT_TSDA);
    cl_u8(c, CL_START_TILE_BINNING);
    cl_u8(c, CL_PRIMITIVE_LIST_FORMAT);
    cl_u8(c, 0x12);                          /* 16-bit indices, triangles */
    cl_clip_window(c, 0, 0, f->width, f->height);
    cl_configuration_bits(c, f->config_bits);
    cl_viewport_offset(c, f->vp_x16, f->vp_y16);
    cl_z_clipping(c, 0.0f, 1.0f);
    cl_clipper_xy_scaling(c, f->width * 16.0f / 2, f->height * 16.0f / 2);
    cl_clipper_z_scaling(c, 0.5f, 0.5f);
}

static void build_render_list(struct frame *f, struct frame_slot *s)
{
    struct cl *c = &f->rend;
    cl_reset(c);
    cl_clear_colors(c, f->clear_color, f->clear_z, 0, 0);
    cl_tile_rendering_mode_config(c, frame_fb(f, f->cur)->bus, f->width, f->height,
                                  RENDER_FMT_RGBA8888 | RENDER_MEM_LINEAR);
    /* The first tile store of a frame needs a preceding dummy store. */
    cl_tile_coordinates(c, 0, 0);
    cl_store_tile_buffer_general(c, 0, 0);
    for (int y = 0; y < f->tiles_y; y++)
        for (int x = 0; x < f->tiles_x; x++) {
            cl_tile_coordinates(c, x, y);
            /* With a 32-byte initial block size each tile's list starts at
             * tile_alloc + tile_index * 32. */
            cl_branch_to_sublist(c, s->tile_alloc.bus +
                                    (y * f->tiles_x + x) * 32);
            cl_store_ms(c, x == f->tiles_x - 1 && y == f->tiles_y - 1);
        }
}

int frame_finish(struct frame *f)
{
    if (!f->render_pending)
        return 0;
    f->render_pending = 0;
    if (v3d_wait_count(f->v, 1, f->render_target, 1.0)) {
        v3d_dump_status(f->v, "render timeout");
        return -1;
    }
    return 0;
}

int frame_submit(struct frame *f)
{
    struct v3d *v = f->v;
    struct frame_slot *s = &f->slot[f->cur];

    cl_u8(&f->bin, CL_FLUSH);
    build_render_list(f, s);
    if (f->bin.len > f->opts.cl_size || f->rend.len > f->opts.cl_size) {
        fprintf(stderr, "frame: control list too large\n");
        return -1;
    }
    /* This slot's previous render finished before frame_submit() of the
     * frame after it returned, so its lists are free to overwrite. */
    v3d_bo_write(&s->bcl_bo, 0, f->bin.data, f->bin.len);
    v3d_bo_write(&s->rcl_bo, 0, f->rend.data, f->rend.len);

    /* Binning of this frame overlaps rendering of the previous one. The
     * binner is idle here (we waited for its last flush), so it is safe to
     * hand it this slot's overspill block. */
    v3d_flush_caches(v);
    v3d_write(v, V3D_BPOA, s->overspill.bus);
    v3d_write(v, V3D_BPOS, s->overspill.size);
    double t0 = v3d_now();
    uint8_t bin_target = v3d_count(v, 0) + 1;
    v3d_submit_cl(v, 0, s->bcl_bo.bus, s->bcl_bo.bus + f->bin.len);
    if (v3d_wait_count(v, 0, bin_target, 1.0)) {
        v3d_dump_status(v, "binning timeout");
        return -1;
    }
    double t1 = v3d_now();
    if (frame_finish(f))                 /* render thread must be idle */
        return -1;
    double t2 = v3d_now();
    if (f->before_render)
        f->before_render(f->before_render_ctx, f->cur);
    f->render_target = v3d_count(v, 1) + 1;
    v3d_submit_cl(v, 1, s->rcl_bo.bus, s->rcl_bo.bus + f->rend.len);
    f->render_pending = 1;
    f->bin_us = (t1 - t0) * 1e6;
    f->render_us = (t2 - t1) * 1e6;      /* pipelined: time still waiting
                                            for the previous render */
    f->cur = (f->cur + 1) % FRAME_SLOTS;
    return 0;
}

int frame_end(struct frame *f)
{
    if (frame_finish(f))
        return -1;
    if (frame_submit(f))
        return -1;
    double t0 = v3d_now();
    if (frame_finish(f))
        return -1;
    f->render_us = (v3d_now() - t0) * 1e6;
    return 0;
}

int frame_save_png(struct frame *f, const char *path)
{
    if (frame_finish(f))
        return -1;
    int n = f->width * f->height;
    uint32_t *px = malloc(n * 4);
    uint8_t *rgba = malloc(n * 4);
    v3d_bo_read(frame_fb(f, frame_prev_slot(f)), 0, px, n * 4);
    for (int i = 0; i < n; i++) {             /* word = 0xAARRGGBB */
        rgba[i * 4 + 0] = px[i] >> 16;
        rgba[i * 4 + 1] = px[i] >> 8;
        rgba[i * 4 + 2] = px[i];
        rgba[i * 4 + 3] = 255;
    }
    int r = png_write_rgba(path, rgba, f->width, f->height);
    free(px);
    free(rgba);
    return r;
}
