/* Milestone 3: clear a 640x480 frame with the tile renderer, read it back. */
#include "../src/v3d.h"
#include "../src/cl.h"
#include "../src/png.h"
#include <stdio.h>
#include <stdlib.h>

#define W 640
#define H 480

int main(int argc, char **argv)
{
    uint32_t clear = argc > 1 ? strtoul(argv[1], NULL, 0) : 0xff2080ffu;
    struct v3d v;
    if (v3d_open(&v))
        return 1;
    struct v3d_bo fb, rcl;
    if (v3d_bo_alloc(&v, &fb, W * H * 4, 4096) || v3d_bo_alloc(&v, &rcl, 65536, 4096))
        return 1;
    v3d_bo_fill32(&fb, 0, 0x55555555, W * H * 4);

    int tw = (W + 63) / 64, th = (H + 63) / 64;
    struct cl c;
    cl_init(&c, 4096);
    cl_clear_colors(&c, clear, 0xffffff, 0, 0);
    cl_tile_rendering_mode_config(&c, fb.bus, W, H,
                                  RENDER_FMT_RGBA8888 | RENDER_MEM_LINEAR);
    /* The first tile store of a frame needs a preceding dummy store. */
    cl_tile_coordinates(&c, 0, 0);
    cl_store_tile_buffer_general(&c, 0, 0);
    for (int y = 0; y < th; y++)
        for (int x = 0; x < tw; x++) {
            cl_tile_coordinates(&c, x, y);
            cl_store_ms(&c, x == tw - 1 && y == th - 1);
        }
    v3d_bo_write(&rcl, 0, c.data, c.len);

    v3d_flush_caches(&v);
    uint8_t target = v3d_count(&v, 1) + 1;
    double t0 = v3d_now();
    v3d_submit_cl(&v, 1, rcl.bus, rcl.bus + c.len);
    int r = v3d_wait_count(&v, 1, target, 1.0);
    double t1 = v3d_now();
    if (r) {
        v3d_dump_status(&v, "render timeout");
        return 1;
    }
    printf("cleared %dx%d (%d tiles, %u-byte control list) in %.1f us\n",
           W, H, tw * th, c.len, (t1 - t0) * 1e6);

    uint32_t *px = malloc(W * H * 4);
    v3d_bo_read(&fb, 0, px, W * H * 4);
    int bad = 0;
    for (int i = 0; i < W * H; i++)
        bad += px[i] != px[0];
    printf("clear value 0x%08x -> memory word 0x%08x, %d pixels differ\n",
           clear, px[0], bad);
    /* Hardware "rgba8888" stores bytes B,G,R,A: swizzle for the PNG. */
    uint8_t *rgba = malloc(W * H * 4);
    for (int i = 0; i < W * H; i++) {
        rgba[i * 4 + 0] = px[i] >> 16;
        rgba[i * 4 + 1] = px[i] >> 8;
        rgba[i * 4 + 2] = px[i];
        rgba[i * 4 + 3] = 255;
    }
    png_write_rgba("clear.png", rgba, W, H);
    v3d_bo_free(&v, &fb);
    v3d_bo_free(&v, &rcl);
    v3d_close(&v);
    return bad != 0;
}
