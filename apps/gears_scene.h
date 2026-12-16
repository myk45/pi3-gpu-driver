/* The gears scene shared by apps/gears.c (this driver) and
 * apps/mesa_gears.c (stock Mesa, for comparison): geometry, camera and
 * animation follow Mesa demos' es2gears / glxgears.
 *
 * Derived from es2gears.c / glxgears.c (Mesa demos), Copyright (C) 1999-2001
 * Brian Paul, MIT licence: see THIRD_PARTY_NOTICES.md.
 */
#ifndef GEARS_SCENE_H
#define GEARS_SCENE_H

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ math */

static inline void mat_identity(float *m)
{
    memset(m, 0, 16 * sizeof(float));
    m[0] = m[5] = m[10] = m[15] = 1;
}

static inline void mat_multiply(float *m, const float *n)       /* m = m * n */
{
    float t[16];
    for (int i = 0; i < 16; i++) {
        int row = i % 4, col = i / 4;
        t[i] = 0;
        for (int k = 0; k < 4; k++)
            t[i] += m[k * 4 + row] * n[col * 4 + k];
    }
    memcpy(m, t, sizeof(t));
}

static inline void mat_rotate(float *m, float angle, float x, float y, float z)
{
    float s = sinf(angle), c = cosf(angle);
    float r[16] = {
        x * x * (1 - c) + c,     y * x * (1 - c) + z * s, x * z * (1 - c) - y * s, 0,
        x * y * (1 - c) - z * s, y * y * (1 - c) + c,     y * z * (1 - c) + x * s, 0,
        x * z * (1 - c) + y * s, y * z * (1 - c) - x * s, z * z * (1 - c) + c,     0,
        0, 0, 0, 1,
    };
    mat_multiply(m, r);
}

static inline void mat_translate(float *m, float x, float y, float z)
{
    float t[16];
    mat_identity(t);
    t[12] = x; t[13] = y; t[14] = z;
    mat_multiply(m, t);
}

static inline void mat_frustum(float *m, float l, float r, float b, float t, float n, float f)
{
    mat_identity(m);
    m[0] = 2 * n / (r - l);
    m[5] = 2 * n / (t - b);
    m[8] = (r + l) / (r - l);
    m[9] = (t + b) / (t - b);
    m[10] = -(f + n) / (f - n);
    m[11] = -1;
    m[14] = -2 * f * n / (f - n);
    m[15] = 0;
}

/* -------------------------------------------------------------- geometry */

struct strip { int first, count; };

struct gear {
    float *verts;            /* x y z nx ny nz */
    int nverts;
    struct strip *strips;
    int nstrips;
    uint32_t vbo_offset;     /* byte offset in the shared vertex buffer */
};

#define VERTICES_PER_TOOTH 34

static inline struct gear create_gear(float inner, float outer, float width, int teeth,
                               float tooth_depth)
{
    struct gear g = { 0 };
    float r0 = inner, r1 = outer - tooth_depth / 2, r2 = outer + tooth_depth / 2;
    float da = 2 * (float)M_PI / teeth / 4;
    g.verts = calloc(VERTICES_PER_TOOTH * teeth * 6, sizeof(float));
    g.strips = calloc(7 * teeth, sizeof(struct strip));
    float *v = g.verts;
    float nx = 0, ny = 0, nz = 0;
    int cur = 0;

#define VERT(P, SIGN) do { v[0] = p[P][0]; v[1] = p[P][1]; v[2] = (SIGN) * width * 0.5f; \
        v[3] = nx; v[4] = ny; v[5] = nz; v += 6; cur++; } while (0)
#define START() (g.strips[g.nstrips].first = cur)
#define END()   (g.strips[g.nstrips].count = cur - g.strips[g.nstrips].first, g.nstrips++)
#define QUAD(P1, P2) do { nx = p[P1][1] - p[P2][1]; ny = -(p[P1][0] - p[P2][0]); nz = 0; \
        VERT(P1, -1); VERT(P1, 1); VERT(P2, -1); VERT(P2, 1); } while (0)

    for (int i = 0; i < teeth; i++) {
        float s[5], c[5];
        for (int j = 0; j < 5; j++) {
            s[j] = sinf(i * 2 * (float)M_PI / teeth + da * j);
            c[j] = cosf(i * 2 * (float)M_PI / teeth + da * j);
        }
        float p[7][2] = {
            { r2 * c[1], r2 * s[1] }, { r2 * c[2], r2 * s[2] },
            { r1 * c[0], r1 * s[0] }, { r1 * c[3], r1 * s[3] },
            { r0 * c[0], r0 * s[0] }, { r1 * c[4], r1 * s[4] },
            { r0 * c[4], r0 * s[4] },
        };
        START(); nx = 0; ny = 0; nz = 1;                 /* front face */
        for (int k = 0; k < 7; k++) VERT(k, 1);
        END();
        START(); QUAD(4, 6); END();                       /* inner face */
        START(); nx = 0; ny = 0; nz = -1;                /* back face */
        for (int k = 6; k >= 0; k--) VERT(k, -1);
        END();
        START(); QUAD(0, 2); END();                       /* outer faces */
        START(); QUAD(1, 0); END();
        START(); QUAD(3, 1); END();
        START(); QUAD(5, 3); END();
    }
    g.nverts = cur;
    return g;
}

/* -------------------------------------------------------------- scene */

static const float gear_colors[3][4] = {
    { 0.8f, 0.1f, 0.0f, 1 }, { 0.0f, 0.8f, 0.2f, 1 }, { 0.2f, 0.2f, 1.0f, 1 } };

static inline void make_gears(struct gear g[3])
{
    g[0] = create_gear(1.0f, 4.0f, 1.0f, 20, 0.7f);
    g[1] = create_gear(0.5f, 2.0f, 2.0f, 10, 0.7f);
    g[2] = create_gear(1.3f, 2.0f, 0.5f, 10, 0.7f);
}

/* Per-gear model-view and model-view-projection for rotation `angle`
 * (degrees). Camera: glFrustum(-1, 1, -h, h, 5, 60), scene 40 units away,
 * view rotated 20 deg about x and 30 deg about y. */
static inline void scene_matrices(double angle, int width, int height,
                                  float mv[3][16], float mvp[3][16])
{
    static const float pos[3][3] = {
        { -3.0f, -2.0f, 0 }, { 3.1f, -2.0f, -9.0f }, { -3.1f, 4.2f, -25.0f } };
    static const float angle_mul[3] = { 1, -2, -2 };
    float proj[16], transform[16], h = (float)height / width;
    mat_frustum(proj, -1, 1, -h, h, 5.0f, 60.0f);
    mat_identity(transform);
    mat_translate(transform, 0, 0, -40);
    mat_rotate(transform, 2 * (float)M_PI * 20 / 360, 1, 0, 0);
    mat_rotate(transform, 2 * (float)M_PI * 30 / 360, 0, 1, 0);
    for (int i = 0; i < 3; i++) {
        memcpy(mv[i], transform, sizeof(transform));
        mat_translate(mv[i], pos[i][0], pos[i][1], 0);
        mat_rotate(mv[i], 2 * (float)M_PI * (angle_mul[i] * (float)angle + pos[i][2]) / 360,
                   0, 0, 1);
        memcpy(mvp[i], proj, sizeof(proj));
        mat_multiply(mvp[i], mv[i]);
    }
}

/* Light direction (5, 5, 10), normalised as the es2gears shader does. */
static inline void scene_light(float l[3])
{
    float n = sqrtf(5 * 5 + 5 * 5 + 10 * 10);
    l[0] = 5 / n; l[1] = 5 / n; l[2] = 10 / n;
}

#endif
