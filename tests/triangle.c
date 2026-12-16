/* Milestone 4: one shaded triangle in NV mode (pre-shaded vertices in memory,
 * our fragment shader on the QPUs). */
#include "../src/render.h"
#include "../build/shaders.h"
#include <stdio.h>

#define W 640
#define H 480

struct nv_vertex {          /* NV shaded vertex, no clip header, 3 varyings */
    int16_t xs, ys;         /* 12.4 fixed point pixels */
    float zs, inv_wc;
    float r, g, b;
};

int main(void)
{
    struct v3d v;
    struct frame f;
    if (v3d_open(&v) || frame_init(&f, &v, W, H))
        return 1;
    f.clear_color = 0xff202020;

    struct v3d_bo code, data;
    if (v3d_bo_alloc(&v, &code, 4096, 4096) || v3d_bo_alloc(&v, &data, 4096, 4096))
        return 1;
    v3d_bo_write(&code, 0, qpu_fs_vary_rgb, sizeof(qpu_fs_vary_rgb));

    struct nv_vertex vtx[3] = {
        { 320 * 16,  40 * 16, 0.5f, 1.0f, 1, 0, 0 },
        { 580 * 16, 440 * 16, 0.5f, 1.0f, 0, 1, 0 },
        {  60 * 16, 440 * 16, 0.5f, 1.0f, 0, 0, 1 },
    };
    /* NV shader state record at 0 (16-byte aligned), vertices at 64. */
    uint8_t rec[16] = { 0 };
    rec[0] = 1;                                    /* single-threaded FS */
    rec[1] = sizeof(struct nv_vertex);             /* vertex stride */
    rec[3] = 3;                                    /* varyings */
    uint32_t fs = code.bus, unif = data.bus + 1024, verts = data.bus + 64;
    memcpy(rec + 4, &fs, 4);
    memcpy(rec + 8, &unif, 4);
    memcpy(rec + 12, &verts, 4);
    v3d_bo_write(&data, 0, rec, sizeof(rec));
    v3d_bo_write(&data, 64, vtx, sizeof(vtx));

    frame_begin(&f);
    cl_nv_shader_state(&f.bin, data.bus);
    cl_vertex_array_primitives(&f.bin, PRIM_TRIANGLES, 3, 0);
    if (frame_end(&f))
        return 1;
    printf("triangle: binning %.1f us, rendering %.1f us\n", f.bin_us, f.render_us);
    frame_save_png(&f, "triangle.png");
    frame_fini(&f);
    v3d_bo_free(&v, &code);
    v3d_bo_free(&v, &data);
    v3d_close(&v);
    return 0;
}
