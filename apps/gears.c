/* gears on the from-scratch V3D driver.
 *
 * Geometry, camera, lighting and draw structure follow Mesa demos'
 * es2gears: three gears built from 7 triangle strips per tooth (280 draws
 * per frame), per-vertex diffuse lighting in the vertex shader, depth test
 * and back-face culling, glxgears' frustum camera, gears turning at 70 deg/s.
 *
 * Everything below the app layer is this project: control lists, shader
 * records, QPU vertex/coordinate/fragment shaders, job submission.
 *
 * usage: gears [-s WxH] [-t seconds] [-n frames] [-o out.png] [--no-cull] [--sync]
 *   --angle A  freeze the rotation at A degrees (for image comparisons)
 *   --sync  wait for every frame (default: bin frame N+1 while N renders)
 */
#include "../src/render.h"
#include "../src/mbox.h"
#include "../build/shaders.h"
#include "gears_scene.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------ GPU state */

#define W_DEFAULT 640
#define H_DEFAULT 480

enum { UNIF_VS = 0, UNIF_CS = 160, UNIF_FS = 256, REC = 288, PER_GEAR = 512 };

struct gpu_gears {
    struct v3d_bo code, vbo, state;
    uint32_t cs, vs, fs;
};

/* Per-gear state lives in one block per (frame slot, gear): uniforms the
 * GPU reads while binning/rendering frame N must not be overwritten while
 * the CPU prepares frame N+1. */
#define GEAR_BLOCK(slot, gi) (((slot) * 3 + (gi)) * PER_GEAR)

static void put_record(struct gpu_gears *G, int slot, int gi, struct gear *g)
{
    uint32_t base = GEAR_BLOCK(slot, gi), rec_addr = G->state.bus + base + REC;
    uint8_t r[52] = { 0 };
    uint32_t w;
    r[0] = 1 | 4;                         /* single-threaded FS, clipping on */
    r[3] = 3;                             /* varyings: r, g, b */
    w = G->fs;                         memcpy(r + 4, &w, 4);
    w = G->state.bus + base + UNIF_FS; memcpy(r + 8, &w, 4);
    r[14] = 0x3;                          /* VS reads arrays 0 and 1 */
    r[15] = 24;                           /* VS attribute bytes */
    w = G->vs;                         memcpy(r + 16, &w, 4);
    w = G->state.bus + base + UNIF_VS; memcpy(r + 20, &w, 4);
    r[26] = 0x1;                          /* CS reads array 0 */
    r[27] = 12;
    w = G->cs;                         memcpy(r + 28, &w, 4);
    w = G->state.bus + base + UNIF_CS; memcpy(r + 32, &w, 4);
    /* array 0: position, array 1: normal (interleaved, stride 24) */
    w = G->vbo.bus + g->vbo_offset;      memcpy(r + 36, &w, 4);
    r[40] = 12 - 1; r[41] = 24; r[42] = 0; r[43] = 0;
    w = G->vbo.bus + g->vbo_offset + 12; memcpy(r + 44, &w, 4);
    r[48] = 12 - 1; r[49] = 24; r[50] = 12; r[51] = 0;
    v3d_bo_write(&G->state, base + REC, r, sizeof(r));
    (void)rec_addr;
}

static void put_uniforms(struct gpu_gears *G, int slot, int gi, const float *mvp,
                         const float *mv, const float *light, const float *color,
                         float xscale, float yscale)
{
    float vs[35], cs[20];
    int n = 0;
    for (int row = 0; row < 4; row++)
        for (int col = 0; col < 4; col++)
            vs[n++] = mvp[col * 4 + row];
    for (int row = 0; row < 3; row++)    /* normal matrix = upper 3x3 of MV */
        for (int col = 0; col < 3; col++)
            vs[n++] = mv[col * 4 + row];
    for (int k = 0; k < 3; k++) vs[n++] = light[k];
    for (int k = 0; k < 3; k++) vs[n++] = color[k];
    vs[n++] = xscale; vs[n++] = yscale; vs[n++] = 0.5f; vs[n++] = 0.5f;
    memcpy(cs, vs, 16 * sizeof(float));
    cs[16] = xscale; cs[17] = yscale; cs[18] = 0.5f; cs[19] = 0.5f;
    v3d_bo_write(&G->state, GEAR_BLOCK(slot, gi) + UNIF_VS, vs, sizeof(vs));
    v3d_bo_write(&G->state, GEAR_BLOCK(slot, gi) + UNIF_CS, cs, sizeof(cs));
}

/* ------------------------------------------------------------------ main */

int main(int argc, char **argv)
{
    int width = W_DEFAULT, height = H_DEFAULT, cull = 1, max_frames = 0, sync = 0;
    double fixed_angle = -1;
    double seconds = 0;
    const char *png = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-s") && i + 1 < argc)
            sscanf(argv[++i], "%dx%d", &width, &height);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc)
            seconds = atof(argv[++i]);
        else if (!strcmp(argv[i], "-n") && i + 1 < argc)
            max_frames = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-o") && i + 1 < argc)
            png = argv[++i];
        else if (!strcmp(argv[i], "--no-cull"))
            cull = 0;
        else if (!strcmp(argv[i], "--sync"))
            sync = 1;
        else if (!strcmp(argv[i], "--angle") && i + 1 < argc)
            fixed_angle = atof(argv[++i]);
        else {
            fprintf(stderr, "usage: %s [-s WxH] [-t sec] [-n frames] [-o out.png] [--no-cull] [--sync]\n", argv[0]);
            return 2;
        }
    }
    if (!seconds && !max_frames)
        max_frames = 1;

    struct v3d v;
    struct frame f;
    if (v3d_open(&v) || frame_init(&f, &v, width, height))
        return 1;
    f.clear_color = 0x00000000;
    /* GL front faces are counter-clockwise; the Y flip into our top-down
     * framebuffer makes them clockwise on screen. */
    f.config_bits = CFG_CLOCKWISE |
                    (cull ? CFG_ENABLE_FORWARD_FACING
                          : CFG_ENABLE_FORWARD_FACING | CFG_ENABLE_REVERSE_FACING) |
                    CFG_DEPTH_FUNC(DEPTH_LT) | CFG_Z_UPDATES |
                    CFG_EARLY_Z | CFG_EARLY_Z_UPDATES;

    struct gear gears[3];
    make_gears(gears);

    struct gpu_gears G;
    uint32_t vbytes = 0;
    for (int i = 0; i < 3; i++) {
        gears[i].vbo_offset = vbytes;
        vbytes += gears[i].nverts * 24;
    }
    if (v3d_bo_alloc(&v, &G.code, 4096, 4096) || v3d_bo_alloc(&v, &G.vbo, vbytes, 4096) ||
        v3d_bo_alloc(&v, &G.state, FRAME_SLOTS * 3 * PER_GEAR, 4096))
        return 1;
    G.cs = G.code.bus;
    G.vs = G.cs + sizeof(qpu_cs_gears);
    G.fs = G.vs + sizeof(qpu_vs_gears);
    v3d_bo_write(&G.code, 0, qpu_cs_gears, sizeof(qpu_cs_gears));
    v3d_bo_write(&G.code, G.vs - G.code.bus, qpu_vs_gears, sizeof(qpu_vs_gears));
    v3d_bo_write(&G.code, G.fs - G.code.bus, qpu_fs_gears, sizeof(qpu_fs_gears));
    for (int i = 0; i < 3; i++) {
        v3d_bo_write(&G.vbo, gears[i].vbo_offset, gears[i].verts, gears[i].nverts * 24);
        for (int sl = 0; sl < FRAME_SLOTS; sl++)
            put_record(&G, sl, i, &gears[i]);
    }
    int ntris = 0, ndraws = 0;
    for (int i = 0; i < 3; i++)
        for (int s = 0; s < gears[i].nstrips; s++) {
            ntris += gears[i].strips[s].count - 2;
            ndraws++;
        }
    printf("gears: %dx%d, %d draws, %d triangles per frame, culling %s, V3D clock %u MHz\n",
           width, height, ndraws, ntris, cull ? "on" : "off",
           mbox_get_clock_rate(v.mbfd, RPI_CLK_V3D) / 1000000);

    float light[3];
    scene_light(light);
    /* GL's window y points up, our framebuffer's y points down: flip Ys. */
    float xscale = width * 16.0f / 2, yscale = -height * 16.0f / 2;
    f.vp_x16 = width * 16 / 2;
    f.vp_y16 = height * 16 / 2;

    double t_start = v3d_now(), t_window = t_start, angle = 0, last = t_start;
    int frames = 0, window_frames = 0;
    double bin_us = 0, render_us = 0;
    for (;;) {
        double now = v3d_now();
        angle += 70.0 * (now - last);    /* 70 degrees per second */
        last = now;
        if (angle > 3600)
            angle -= 3600;
        if (fixed_angle >= 0)
            angle = fixed_angle;      /* deterministic frames for image tests */

        float mv[3][16], mvp[3][16];
        scene_matrices(angle, width, height, mv, mvp);
        for (int i = 0; i < 3; i++)
            put_uniforms(&G, frame_slot(&f), i, mvp[i], mv[i], light, gear_colors[i],
                         xscale, yscale);

        frame_begin(&f);
        for (int i = 0; i < 3; i++) {
            cl_gl_shader_state(&f.bin, G.state.bus + GEAR_BLOCK(frame_slot(&f), i) + REC, 2);
            for (int s = 0; s < gears[i].nstrips; s++)
                cl_vertex_array_primitives(&f.bin, PRIM_TRIANGLE_STRIP,
                                           gears[i].strips[s].count,
                                           gears[i].strips[s].first);
        }
        if (sync ? frame_end(&f) : frame_submit(&f))
            return 1;
        bin_us += f.bin_us;
        render_us += f.render_us;
        frames++;
        window_frames++;

        now = v3d_now();
        if (now - t_window >= 5.0) {
            printf("%d frames in %.1f seconds = %.3f FPS  (bin %.0f us, render wait %.0f us per frame)\n",
                   window_frames, now - t_window, window_frames / (now - t_window),
                   bin_us / window_frames, render_us / window_frames);
            fflush(stdout);
            t_window = now;
            window_frames = 0;
            bin_us = render_us = 0;
        }
        if ((max_frames && frames >= max_frames) || (seconds && now - t_start >= seconds))
            break;
    }
    double total = v3d_now() - t_start;
    printf("total: %d frames in %.2f s = %.1f FPS\n", frames, total, frames / total);
    if (png)
        frame_save_png(&f, png);
    frame_fini(&f);
    v3d_close(&v);
    return 0;
}
