/* Tests for the GL 1 layer (gl/v3dgl.c): each case draws a scene through
 * the GL API on the GPU and checks pixels against values computed here. */
#include <GL/gl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../gl/v3dgl.h"

#define W 256
#define H 256
static uint32_t px[W * H];
static int fails, checks;

static void frame(void)
{
    /* the frame just drawn is readable after the next swap */
    v3dgl_swap();
    v3dgl_swap();
    v3dgl_read_last_frame(px);
}

/* pixel at GL window coordinates (x, y), y up */
static uint32_t at(int x, int y) { return px[(H - 1 - y) * W + x]; }

static void expect(const char *what, int x, int y, int r, int g, int b, int tol)
{
    uint32_t p = at(x, y);
    int pr = p >> 16 & 255, pg = p >> 8 & 255, pb = p & 255;
    checks++;
    if (abs(pr - r) > tol || abs(pg - g) > tol || abs(pb - b) > tol) {
        printf("FAIL %-28s (%3d,%3d): got %3d %3d %3d want %3d %3d %3d\n", what, x, y, pr, pg, pb, r, g, b);
        fails++;
    }
}

static void ortho(void)
{
    glViewport(0, 0, W, H);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, W, 0, H, -1, 1);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
}

static void reset_state(void)
{
    glDisable(GL_TEXTURE_2D);
    glDisable(GL_BLEND);
    glDisable(GL_ALPHA_TEST);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    glDepthMask(GL_TRUE);
    glDepthRange(0, 1);
    glColor4f(1, 1, 1, 1);
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
    glDisableClientState(GL_COLOR_ARRAY);
    glDisableClientState(GL_TEXTURE_COORD_ARRAY);
    glEnableClientState(GL_VERTEX_ARRAY);
    ortho();
}

/* axis-aligned quad in window pixels, counter-clockwise; larger z is nearer */
static void quad(float x0, float y0, float x1, float y1, float z)
{
    float v[12] = { x0, y0, z, x1, y0, z, x1, y1, z, x0, y1, z };  /* z_ndc = -z */
    static const float tc[8] = { 0, 0, 1, 0, 1, 1, 0, 1 };
    glVertexPointer(3, GL_FLOAT, 0, v);
    glTexCoordPointer(2, GL_FLOAT, 0, tc);
    glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
}

static void clear(float r, float g, float b)
{
    glClearColor(r, g, b, 1);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
}

/* 4x4 texture, texel (x, y) = R 40x+20, G 40y+20, B 200, A from alpha() */
static int alpha_of(int x, int y) { (void)y; return x < 2 ? 255 : 100; }
static void make_tex(GLuint name)
{
    uint8_t d[4 * 4 * 4];
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++) {
            uint8_t *p = d + (y * 4 + x) * 4;
            p[0] = 40 * x + 20; p[1] = 40 * y + 20; p[2] = 200; p[3] = alpha_of(x, y);
        }
    glBindTexture(GL_TEXTURE_2D, name);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, d);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
}

static int mul8(int a, int b) { return (a * b + 127) / 255; }

int main(void)
{
    if (v3dgl_init(W, H)) {
        fprintf(stderr, "v3dgl_init failed\n");
        return 1;
    }

    /* 1. clear */
    reset_state();
    clear(0.2f, 0.4f, 0.6f);
    frame();
    expect("clear", 10, 10, 51, 102, 153, 1);
    expect("clear corner", 255, 255, 51, 102, 153, 1);

    /* 2. flat colour, untextured */
    reset_state();
    clear(0, 0, 0);
    glColor4f(1, 0.5f, 0.25f, 1);
    quad(64, 64, 192, 192, 0);
    frame();
    expect("colour quad inside", 128, 128, 255, 128, 64, 1);
    expect("colour quad outside", 32, 32, 0, 0, 0, 0);
    expect("colour quad edge in", 64, 64, 255, 128, 64, 1);
    expect("colour quad edge out", 63, 128, 0, 0, 0, 0);

    /* 3. texture, GL_REPLACE: every texel lands where it should */
    reset_state();
    clear(0, 0, 0);
    make_tex(1);
    glEnable(GL_TEXTURE_2D);
    glEnableClientState(GL_TEXTURE_COORD_ARRAY);
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    glColor4f(0.1f, 0.1f, 0.1f, 1);                /* ignored by REPLACE */
    quad(0, 0, 128, 128, 0);
    frame();
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++)
            expect("replace texel", 16 + 32 * x, 16 + 32 * y, 40 * x + 20, 40 * y + 20, 200, 0);

    /* 4. GL_MODULATE with a constant colour */
    reset_state();
    clear(0, 0, 0);
    glEnable(GL_TEXTURE_2D);
    glEnableClientState(GL_TEXTURE_COORD_ARRAY);
    glColor4f(0.5f, 1, 0.25f, 1);
    quad(0, 0, 128, 128, 0);
    frame();
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++)
            expect("modulate", 16 + 32 * x, 16 + 32 * y, mul8(40 * x + 20, 128),
                   40 * y + 20, mul8(200, 64), 2);

    /* 5. per-vertex colour array (ubyte), untextured: corners and centre */
    reset_state();
    clear(0, 0, 0);
    {
        static const uint8_t col[16] = { 255, 0, 0, 255, 255, 0, 0, 255, 0, 0, 255, 255, 0, 0, 255, 255 };
        glEnableClientState(GL_COLOR_ARRAY);
        glColorPointer(4, GL_UNSIGNED_BYTE, 0, col);
        quad(0, 0, 256, 256, 0);       /* red at the bottom, blue at the top */
    }
    frame();
    expect("colour array bottom", 128, 0, 255, 0, 0, 3);
    expect("colour array top", 128, 255, 0, 0, 255, 3);
    expect("colour array middle", 128, 128, 127, 0, 128, 3);

    /* 6. alpha test: right half of the texture has alpha 100, discarded */
    reset_state();
    clear(0, 1, 0);
    glEnable(GL_TEXTURE_2D);
    glEnableClientState(GL_TEXTURE_COORD_ARRAY);
    glEnable(GL_ALPHA_TEST);
    glAlphaFunc(GL_GREATER, 0.666f);
    glBindTexture(GL_TEXTURE_2D, 1);
    quad(0, 0, 128, 128, 0);
    frame();
    expect("alpha test kept", 16, 16, 20, 20, 200, 0);
    expect("alpha test kept", 48, 80, 60, 100, 200, 0);
    expect("alpha test discarded", 80, 16, 0, 255, 0, 0);
    expect("alpha test discarded", 112, 112, 0, 255, 0, 0);

    /* 7. alpha blend: src*a + dst*(1-a) */
    reset_state();
    clear(1, 0, 0);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glColor4f(0, 0, 1, 0.5f);
    quad(0, 0, 128, 128, 0);
    frame();
    expect("alpha blend", 64, 64, mul8(255, 127), 0, mul8(255, 128), 2);
    expect("alpha blend outside", 200, 200, 255, 0, 0, 0);

    /* 8. additive blend with a texture (alpha from the texture ignored) */
    reset_state();
    clear(0.5f, 0.5f, 0.5f);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    glEnable(GL_TEXTURE_2D);
    glEnableClientState(GL_TEXTURE_COORD_ARRAY);
    glBindTexture(GL_TEXTURE_2D, 1);
    quad(0, 0, 128, 128, 0);
    frame();
    expect("add blend", 16, 16, 128 + 20, 128 + 20, 255, 1);
    expect("add blend saturates", 112, 112, 128 + 140 > 255 ? 255 : 268, 255, 255, 1);

    /* 9. multiplicative blend (lightmaps): dst * src */
    reset_state();
    clear(0.5f, 1, 0.25f);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ZERO, GL_SRC_COLOR);
    glColor4f(0.5f, 0.5f, 1, 1);
    quad(0, 0, 128, 128, 0);
    frame();
    expect("mul blend", 64, 64, mul8(128, 128), mul8(255, 128), 64, 2);

    /* 10. depth test: near green drawn first, far red behind it */
    reset_state();
    clear(0, 0, 0);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glColor4f(0, 1, 0, 1);
    quad(0, 0, 128, 128, 0.5f);           /* z_ndc = -0.5: nearer */
    glColor4f(1, 0, 0, 1);
    quad(64, 64, 192, 192, -0.5f);
    frame();
    expect("depth near wins", 100, 100, 0, 255, 0, 0);
    expect("depth far visible", 160, 160, 255, 0, 0, 0);
    /* glDepthMask(false): far quad drawn first does not block */
    reset_state();
    clear(0, 0, 0);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glDepthMask(GL_FALSE);
    glColor4f(1, 0, 0, 1);
    quad(0, 0, 128, 128, 0.5f);
    glDepthMask(GL_TRUE);
    glColor4f(0, 0, 1, 1);
    quad(0, 0, 128, 128, -0.5f);
    frame();
    expect("depth mask off", 64, 64, 0, 0, 255, 0);

    /* 11. mid-frame depth clear: the far quad then draws over the near one */
    reset_state();
    clear(0, 0, 0);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glColor4f(0, 1, 0, 1);
    quad(0, 0, 128, 128, 0.5f);
    glClear(GL_DEPTH_BUFFER_BIT);
    glColor4f(1, 0, 1, 1);
    quad(64, 64, 192, 192, -0.5f);
    frame();
    expect("mid clear keeps colour", 32, 32, 0, 255, 0, 0);
    expect("mid clear depth reset", 100, 100, 255, 0, 255, 0);

    /* 12. culling: the clockwise quad is dropped */
    reset_state();
    clear(0, 0, 0);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);
    glColor4f(1, 1, 1, 1);
    quad(0, 0, 128, 128, 0);              /* CCW: front */
    quad(192, 128, 128, 192, 0);          /* x reversed: CW, back */
    frame();
    expect("cull front kept", 64, 64, 255, 255, 255, 0);
    expect("cull back dropped", 160, 160, 0, 0, 0, 0);

    /* 13. perspective + near-plane clipping: a floor running from behind the
     * camera into the distance covers the bottom half of the screen */
    reset_state();
    clear(0, 0, 0);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glFrustum(-1, 1, -1, 1, 1, 100);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    {
        float v[12] = { -50, -1, 10, 50, -1, 10, 50, -1, -90, -50, -1, -90 };
        glColor4f(1, 1, 0, 1);
        glVertexPointer(3, GL_FLOAT, 0, v);
        glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
    }
    frame();
    expect("clipped floor bottom", 128, 5, 255, 255, 0, 0);
    expect("clipped floor near horizon", 128, 120, 255, 255, 0, 0);
    expect("above horizon empty", 128, 140, 0, 0, 0, 0);
    expect("bottom left corner", 1, 1, 255, 255, 0, 0);

    /* 14. texture changed mid-frame: earlier draws keep the old contents */
    reset_state();
    clear(0, 0, 0);
    {
        uint8_t red[4 * 4 * 4], blue[4 * 4 * 4];
        for (int i = 0; i < 16; i++) {
            memcpy(red + 4 * i, "\xff\x00\x00\xff", 4);
            memcpy(blue + 4 * i, "\x00\x00\xff\xff", 4);
        }
        glBindTexture(GL_TEXTURE_2D, 2);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, red);
        glEnable(GL_TEXTURE_2D);
        glEnableClientState(GL_TEXTURE_COORD_ARRAY);
        quad(0, 0, 64, 64, 0);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE, blue);
        quad(128, 0, 192, 64, 0);
    }
    frame();
    expect("old texture contents", 32, 32, 255, 0, 0, 0);
    expect("new texture contents", 160, 32, 0, 0, 255, 0);

    /* 15. GL_RGB texture, bilinear filtering between two texels */
    reset_state();
    clear(0, 0, 0);
    {
        uint8_t d[2 * 3 + 2] = { 0, 0, 0, 200, 100, 50 };
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glBindTexture(GL_TEXTURE_2D, 3);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, 2, 1, 0, GL_RGB, GL_UNSIGNED_BYTE, d);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glEnable(GL_TEXTURE_2D);
        glEnableClientState(GL_TEXTURE_COORD_ARRAY);
        quad(0, 0, 256, 16, 0);
    }
    frame();
    expect("linear left texel", 10, 8, 0, 0, 0, 2);
    expect("linear midpoint", 128, 8, 100, 50, 25, 4);
    expect("linear right texel", 250, 8, 200, 100, 50, 2);

    /* 16. multitexture: unit 0 REPLACE, unit 1 (lightmap) MODULATE, separate
     * texture coordinates per unit */
    reset_state();
    clear(0, 0, 0);
    {
        uint8_t lm[2 * 2 * 4];
        for (int i = 0; i < 4; i++) {
            lm[4 * i] = i & 1 ? 255 : 128;  lm[4 * i + 1] = 255; lm[4 * i + 2] = 64; lm[4 * i + 3] = 255;
        }
        static const float tc1[8] = { 0, 0, 0.5f, 0, 0.5f, 0.5f, 0, 0.5f };  /* lightmap texel (0,0) only */
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, 4);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, lm);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glEnable(GL_TEXTURE_2D);
        glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
        glClientActiveTexture(GL_TEXTURE1);
        glEnableClientState(GL_TEXTURE_COORD_ARRAY);
        glTexCoordPointer(2, GL_FLOAT, 0, tc1);
        glActiveTexture(GL_TEXTURE0);
        glClientActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, 1);
        glEnable(GL_TEXTURE_2D);
        glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
        glEnableClientState(GL_TEXTURE_COORD_ARRAY);
        quad(0, 0, 128, 128, 0);             /* quad() sets unit 0's coords */
        glActiveTexture(GL_TEXTURE1);
        glDisable(GL_TEXTURE_2D);
        glClientActiveTexture(GL_TEXTURE1);
        glDisableClientState(GL_TEXTURE_COORD_ARRAY);
        glActiveTexture(GL_TEXTURE0);
        glClientActiveTexture(GL_TEXTURE0);
        quad(128, 128, 256, 256, 0);         /* unit 1 off again: plain texture */
    }
    frame();
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++)
            expect("multitexture", 16 + 32 * x, 16 + 32 * y, mul8(40 * x + 20, 128),
                   40 * y + 20, mul8(200, 64), 2);
    expect("unit 1 disabled again", 144, 144, 20, 20, 200, 0);

    /* 17. Quake-style lightmapping: 128x128 gradient on unit 1, linear
     * filtering, unit 0 a white texture; each pixel hits a texel centre */
    for (int unit1 = 0; unit1 < 2; unit1++) {
        reset_state();
        clear(0, 0, 0);
        static uint8_t lm[128 * 128 * 4];
        for (int y = 0; y < 128; y++)
            for (int x = 0; x < 128; x++) {
                uint8_t *p = lm + 4 * (y * 128 + x);
                p[0] = 2 * x; p[1] = 2 * y; p[2] = 0x80; p[3] = 255;
            }
        static const uint8_t white[4] = { 255, 255, 255, 255 };
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, 5);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 128, 128, 0, GL_RGBA, GL_UNSIGNED_BYTE, lm);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, 6);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, white);
        static const float tc[8] = { 0, 0, 1, 0, 1, 1, 0, 1 };
        if (unit1) {
            glActiveTexture(GL_TEXTURE1);
            glEnable(GL_TEXTURE_2D);
            glClientActiveTexture(GL_TEXTURE1);
            glEnableClientState(GL_TEXTURE_COORD_ARRAY);
            glTexCoordPointer(2, GL_FLOAT, 0, tc);
            glActiveTexture(GL_TEXTURE0);
            glClientActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, 6);
            glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
        } else {
            glBindTexture(GL_TEXTURE_2D, 5);       /* same data through unit 0 */
        }
        glEnable(GL_TEXTURE_2D);
        glEnableClientState(GL_TEXTURE_COORD_ARRAY);
        quad(0, 0, 128, 128, 0);
        glActiveTexture(GL_TEXTURE1);
        glDisable(GL_TEXTURE_2D);
        glClientActiveTexture(GL_TEXTURE1);
        glDisableClientState(GL_TEXTURE_COORD_ARRAY);
        glActiveTexture(GL_TEXTURE0);
        glClientActiveTexture(GL_TEXTURE0);
        frame();
        int bad_before = fails;
        /* column 0 is left out: at the quad's left edge the hardware's
         * interpolated s lands a hair inside texel 1's filter footprint on
         * both units alike (2 instead of 0) */
        for (int y = 0; y < 128; y += 9)
            for (int x = 1; x < 128; x += 7)
                expect(unit1 ? "lightmap via unit 1" : "lightmap via unit 0", x, y, 2 * x, 2 * y, 0x80, 1);
        if (fails - bad_before > 3)
            printf("  (%d mismatches)\n", fails - bad_before);
    }

    /* 18. glTexSubImage2D with GL_UNPACK_ROW_LENGTH (Quake's lightmap
     * updates copy a sub-rectangle out of a wider buffer) */
    reset_state();
    clear(0, 0, 0);
    {
        static uint8_t big[16 * 16 * 4], img[4 * 4 * 4];
        for (int y = 0; y < 16; y++)
            for (int x = 0; x < 16; x++) {
                uint8_t *p = big + 4 * (y * 16 + x);
                p[0] = 16 * x; p[1] = 16 * y; p[2] = 7; p[3] = 255;
            }
        memset(img, 0, sizeof(img));
        glBindTexture(GL_TEXTURE_2D, 7);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, img);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        /* texels (1..2, 1..2) <- big (5..6, 9..10) */
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 16);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 1, 1, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, big + 4 * (9 * 16 + 5));
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        glEnable(GL_TEXTURE_2D);
        glEnableClientState(GL_TEXTURE_COORD_ARRAY);
        glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
        quad(0, 0, 128, 128, 0);
    }
    frame();
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++) {
            int in = x >= 1 && x <= 2 && y >= 1 && y <= 2;
            expect("unpack row length", 16 + 32 * x, 16 + 32 * y,
                   in ? 16 * (x + 4) : 0, in ? 16 * (y + 8) : 0, in ? 7 : 0, 0);
        }

    struct v3dgl_stats st;
    v3dgl_get_stats(&st);
    v3dgl_shutdown();
    printf("gl_test: %d of %d checks passed (%u frames, %u batches, %u triangles)\n",
           checks - fails, checks, st.frames, st.batches, st.tris);
    return fails != 0;
}
