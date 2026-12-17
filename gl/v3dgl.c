/* v3dgl: an OpenGL 1.x subset on the from-scratch V3D driver.
 * See v3dgl.h for the design. */
#define _GNU_SOURCE
#include <GL/gl.h>
#include <GL/glext.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "v3dgl.h"
#include "../src/render.h"
#include "../src/tex.h"
#include "fs_fixed.h"
#include "vs_fixed.h"

/* GPU memory is scarce (the firmware heap is ~54 MB with gpu_mem=76), so
 * per-frame buffers are sized for Quake II at 640x480 with headroom. */
#define VBUF_SIZE        (3u << 20)      /* shaded vertices per frame */
#define SBUF_SIZE        (256u << 10)    /* shader records + uniforms per frame */
#define IBUF_SIZE        (512u << 10)    /* 16-bit indices per frame */
#define MAX_BATCH_VERTS  65532           /* primitive indices are 16-bit */
/* Triangles are clipped to the viewport plus this margin. The vertex format
 * holds +-2048 px, but the rasterizer drops triangles with coordinates near
 * +-1300 px (measured with tests/gl_test.c: +-1200 draws, +-1300 does not),
 * so the guard band is kept small. */
#define GUARD_MARGIN_PX  256
#define MAX_POLY         16              /* triangle clipped by 6 planes: <= 9 verts */

#define WARN_ONCE(...) do { static int w_; if (!w_++) fprintf(stderr, "v3dgl: " __VA_ARGS__); } while (0)

/* ---------------------------------------------------------------- state */

typedef struct { float m[16]; } mat4;             /* column-major, as in GL */

struct texobj {
    int defined;
    int w, h, rgb_only;
    uint32_t *pix;              /* CPU copy, 0xAARRGGBB, row 0 = t 0 */
    int dirty;
    struct v3d_bo bo;
    int has_bo;
    uint32_t last_serial;       /* last frame that sampled the current bo */
    GLenum min_filter, mag_filter, wrap_s, wrap_t;
};

struct array { int enabled, size; GLenum type; int stride; const void *ptr; };

struct batch_key {
    int fs;
    uint32_t p0, p1, p0b, p1b;      /* TMU0 and TMU1 config */
    uint32_t cfg;
    int16_t clip[4];
    /* GL mode (vertices transformed on the QPUs) */
    int gl;
    int16_t vpoff[2];               /* viewport centre, 1/16 pixel */
    float u[VS_UNIFORMS];           /* MVP rows, xscale, yscale, zscale, zoffset */
};

struct pooled_bo { struct v3d_bo bo; uint32_t free_at; };   /* reusable from serial free_at */

static struct {
    int up, trace, no_early_z;
    int early_z_ok;             /* depth has only moved nearer this frame */
    struct v3d v;
    struct frame fr;
    int w, h;
    struct v3d_bo code;
    uint32_t fs_addr[FS_VARIANTS];
    uint32_t cs_addr, vs_addr[9];
    int cpu_verts;              /* V3DGL_CPU_VERTS: transform on the CPU (NV mode) */
    struct v3d_bo vbo[FRAME_SLOTS], sbo[FRAME_SLOTS];
    uint8_t *vstage;
    uint32_t vlen;
    uint8_t *sstage;
    uint32_t slen;
    struct v3d_bo ibo[FRAME_SLOTS];
    uint16_t *istage;
    uint32_t ilen;              /* indices this frame */
    int in_frame;
    uint32_t serial;            /* frame being built */
    unsigned submitted;
    unsigned frame_batches;
    uint32_t last_cfg;
    int16_t last_clip[4];
    int16_t last_vpoff[2];
    float last_cxy[2], last_cz[2];

    /* open batch */
    int batch_open;
    struct batch_key key;
    uint32_t batch_verts, batch_ifirst, batch_id;
    int stride;

    /* GL state */
    mat4 mv[32], proj[8];
    int mv_top, proj_top;
    GLenum matrix_mode;
    int tex2d[2], blend, atest, depth_test, cull, scissor;
    GLenum blend_src, blend_dst, depth_func, cull_mode, atest_func, texenv[2];
    float atest_ref;
    int depth_mask, color_mask;
    float dr_near, dr_far;
    int vp[4], sc[4];
    float color[4], clear_color[4];
    GLuint bound[2];
    int unit, client_unit;      /* glActiveTexture / glClientActiveTexture */
    struct array va, ta[2], ca;
    int unpack_align, unpack_row_length, unpack_skip_rows, unpack_skip_pixels;

    struct texobj *tex;
    unsigned ntex;
    struct pooled_bo *pool;
    unsigned npool, cap_pool;

    struct v3dgl_stats stats;
} g;

/* ---------------------------------------------------------------- matrices */

static void mat_identity(mat4 *m)
{
    memset(m, 0, sizeof(*m));
    m->m[0] = m->m[5] = m->m[10] = m->m[15] = 1;
}

static void mat_mul(mat4 *r, const mat4 *a, const mat4 *b)
{
    mat4 t;
    for (int c = 0; c < 4; c++)
        for (int i = 0; i < 4; i++)
            t.m[c * 4 + i] = a->m[0 * 4 + i] * b->m[c * 4 + 0] + a->m[1 * 4 + i] * b->m[c * 4 + 1] +
                             a->m[2 * 4 + i] * b->m[c * 4 + 2] + a->m[3 * 4 + i] * b->m[c * 4 + 3];
    *r = t;
}

static mat4 *cur_mat(void)
{
    return g.matrix_mode == GL_PROJECTION ? &g.proj[g.proj_top] : &g.mv[g.mv_top];
}

static void mult_cur(const mat4 *m)
{
    mat4 *c = cur_mat();
    mat_mul(c, c, m);
}

void glMatrixMode(GLenum mode) { g.matrix_mode = mode; }
void glLoadIdentity(void) { mat_identity(cur_mat()); }
void glLoadMatrixf(const GLfloat *m) { memcpy(cur_mat()->m, m, 64); }

void glPushMatrix(void)
{
    if (g.matrix_mode == GL_PROJECTION) {
        if (g.proj_top < 7) { g.proj[g.proj_top + 1] = g.proj[g.proj_top]; g.proj_top++; }
    } else if (g.mv_top < 31) {
        g.mv[g.mv_top + 1] = g.mv[g.mv_top];
        g.mv_top++;
    }
}

void glPopMatrix(void)
{
    if (g.matrix_mode == GL_PROJECTION) {
        if (g.proj_top > 0) g.proj_top--;
    } else if (g.mv_top > 0) {
        g.mv_top--;
    }
}

void glTranslatef(GLfloat x, GLfloat y, GLfloat z)
{
    mat4 m;
    mat_identity(&m);
    m.m[12] = x; m.m[13] = y; m.m[14] = z;
    mult_cur(&m);
}

void glScalef(GLfloat x, GLfloat y, GLfloat z)
{
    mat4 m;
    mat_identity(&m);
    m.m[0] = x; m.m[5] = y; m.m[10] = z;
    mult_cur(&m);
}

void glRotatef(GLfloat angle, GLfloat x, GLfloat y, GLfloat z)
{
    float len = sqrtf(x * x + y * y + z * z);
    if (len == 0)
        return;
    x /= len; y /= len; z /= len;
    float a = angle * (float)M_PI / 180.0f, c = cosf(a), s = sinf(a), t = 1 - c;
    mat4 m;
    mat_identity(&m);
    m.m[0] = x * x * t + c;     m.m[4] = x * y * t - z * s; m.m[8] = x * z * t + y * s;
    m.m[1] = y * x * t + z * s; m.m[5] = y * y * t + c;     m.m[9] = y * z * t - x * s;
    m.m[2] = z * x * t - y * s; m.m[6] = z * y * t + x * s; m.m[10] = z * z * t + c;
    mult_cur(&m);
}

void glFrustum(GLdouble l, GLdouble r, GLdouble b, GLdouble t, GLdouble n, GLdouble f)
{
    mat4 m;
    memset(&m, 0, sizeof(m));
    m.m[0] = 2 * n / (r - l);
    m.m[5] = 2 * n / (t - b);
    m.m[8] = (r + l) / (r - l);
    m.m[9] = (t + b) / (t - b);
    m.m[10] = -(f + n) / (f - n);
    m.m[11] = -1;
    m.m[14] = -2 * f * n / (f - n);
    mult_cur(&m);
}

void glOrtho(GLdouble l, GLdouble r, GLdouble b, GLdouble t, GLdouble n, GLdouble f)
{
    mat4 m;
    mat_identity(&m);
    m.m[0] = 2 / (r - l);
    m.m[5] = 2 / (t - b);
    m.m[10] = -2 / (f - n);
    m.m[12] = -(r + l) / (r - l);
    m.m[13] = -(t + b) / (t - b);
    m.m[14] = -(f + n) / (f - n);
    mult_cur(&m);
}

void glGetFloatv(GLenum pname, GLfloat *p)
{
    switch (pname) {
    case GL_MODELVIEW_MATRIX: memcpy(p, g.mv[g.mv_top].m, 64); break;
    case GL_PROJECTION_MATRIX: memcpy(p, g.proj[g.proj_top].m, 64); break;
    default: p[0] = 0; WARN_ONCE("glGetFloatv(0x%x) unsupported\n", pname);
    }
}

/* ---------------------------------------------------------------- simple state */

static int *cap_flag(GLenum cap)
{
    switch (cap) {
    case GL_TEXTURE_2D: return &g.tex2d[g.unit];
    case GL_BLEND: return &g.blend;
    case GL_ALPHA_TEST: return &g.atest;
    case GL_DEPTH_TEST: return &g.depth_test;
    case GL_CULL_FACE: return &g.cull;
    case GL_SCISSOR_TEST: return &g.scissor;
    default: return NULL;
    }
}

void glEnable(GLenum cap) { int *f = cap_flag(cap); if (f) *f = 1; }
void glDisable(GLenum cap) { int *f = cap_flag(cap); if (f) *f = 0; }
void glBlendFunc(GLenum s, GLenum d) { g.blend_src = s; g.blend_dst = d; }
void glAlphaFunc(GLenum f, GLclampf ref) { g.atest_func = f; g.atest_ref = ref; }
void glDepthFunc(GLenum f) { g.depth_func = f; }
void glDepthMask(GLboolean m) { g.depth_mask = m; }
void glDepthRange(GLclampd n, GLclampd f) { g.dr_near = n; g.dr_far = f; }
void glCullFace(GLenum m) { g.cull_mode = m; }
void glColorMask(GLboolean r, GLboolean gr, GLboolean b, GLboolean a) { g.color_mask = r || gr || b || a; }
void glViewport(GLint x, GLint y, GLsizei w, GLsizei h) { g.vp[0] = x; g.vp[1] = y; g.vp[2] = w; g.vp[3] = h; }
void glScissor(GLint x, GLint y, GLsizei w, GLsizei h) { g.sc[0] = x; g.sc[1] = y; g.sc[2] = w; g.sc[3] = h; }
void glClearColor(GLclampf r, GLclampf gr, GLclampf b, GLclampf a)
{
    g.clear_color[0] = r; g.clear_color[1] = gr; g.clear_color[2] = b; g.clear_color[3] = a;
}
void glColor4f(GLfloat r, GLfloat gr, GLfloat b, GLfloat a)
{
    g.color[0] = r; g.color[1] = gr; g.color[2] = b; g.color[3] = a;
}
void glColor4ub(GLubyte r, GLubyte gr, GLubyte b, GLubyte a)
{
    glColor4f(r / 255.0f, gr / 255.0f, b / 255.0f, a / 255.0f);
}
void glTexEnvi(GLenum target, GLenum pname, GLint param)
{
    if (target == GL_TEXTURE_ENV && pname == GL_TEXTURE_ENV_MODE)
        g.texenv[g.unit] = param;
}
void glPixelStorei(GLenum pname, GLint param)
{
    switch (pname) {
    case GL_UNPACK_ALIGNMENT: g.unpack_align = param; break;
    case GL_UNPACK_ROW_LENGTH: g.unpack_row_length = param; break;
    case GL_UNPACK_SKIP_ROWS: g.unpack_skip_rows = param; break;
    case GL_UNPACK_SKIP_PIXELS: g.unpack_skip_pixels = param; break;
    }
}

/* accepted and ignored */
void glShadeModel(GLenum m) { (void)m; }
void glHint(GLenum t, GLenum m) { (void)t; (void)m; }
void glDrawBuffer(GLenum m) { (void)m; }
void glPolygonMode(GLenum f, GLenum m) { (void)f; (void)m; }
void glPolygonOffset(GLfloat f, GLfloat u) { (void)f; (void)u; }
void glPointSize(GLfloat s) { (void)s; }
void glFinish(void) {}
void glClearStencil(GLint s) { (void)s; }
void glStencilFunc(GLenum f, GLint r, GLuint m) { (void)f; (void)r; (void)m; }
void glStencilMask(GLuint m) { (void)m; }
void glStencilOp(GLenum a, GLenum b, GLenum c) { (void)a; (void)b; (void)c; }
void glActiveTexture(GLenum t) { if (t == GL_TEXTURE0 || t == GL_TEXTURE1) g.unit = t - GL_TEXTURE0; }
void glClientActiveTexture(GLenum t) { if (t == GL_TEXTURE0 || t == GL_TEXTURE1) g.client_unit = t - GL_TEXTURE0; }

const GLubyte *glGetString(GLenum name)
{
    switch (name) {
    case GL_VENDOR: return (const GLubyte *)"pi3-gpu-driver";
    case GL_RENDERER: return (const GLubyte *)"v3dgl on VideoCore IV (user-space driver)";
    case GL_VERSION: return (const GLubyte *)"1.4 v3dgl";
    case GL_EXTENSIONS: return (const GLubyte *)"GL_ARB_multitexture";
    default: return (const GLubyte *)"";
    }
}

/* ---------------------------------------------------------------- arrays */

static void set_array(struct array *a, GLint size, GLenum type, GLsizei stride, const void *p)
{
    a->size = size; a->type = type; a->stride = stride; a->ptr = p;
}
void glVertexPointer(GLint s, GLenum t, GLsizei st, const void *p) { set_array(&g.va, s, t, st, p); }
void glTexCoordPointer(GLint s, GLenum t, GLsizei st, const void *p) { set_array(&g.ta[g.client_unit], s, t, st, p); }
void glColorPointer(GLint s, GLenum t, GLsizei st, const void *p) { set_array(&g.ca, s, t, st, p); }

static struct array *client_array(GLenum a)
{
    switch (a) {
    case GL_VERTEX_ARRAY: return &g.va;
    case GL_TEXTURE_COORD_ARRAY: return &g.ta[g.client_unit];
    case GL_COLOR_ARRAY: return &g.ca;
    default: return NULL;
    }
}
void glEnableClientState(GLenum a) { struct array *x = client_array(a); if (x) x->enabled = 1; }
void glDisableClientState(GLenum a) { struct array *x = client_array(a); if (x) x->enabled = 0; }

static int type_size(GLenum t)
{
    switch (t) {
    case GL_UNSIGNED_BYTE: case GL_BYTE: return 1;
    case GL_SHORT: case GL_UNSIGNED_SHORT: return 2;
    case GL_DOUBLE: return 8;
    default: return 4;
    }
}

/* Element i of an array as floats (n components, missing ones from def). */
static inline void fetch(const struct array *a, int i, float *out, int n, const float *def, int normalize)
{
    int stride = a->stride ? a->stride : a->size * type_size(a->type);
    const uint8_t *p = (const uint8_t *)a->ptr + (size_t)i * stride;
    if (a->type == GL_FLOAT && a->size >= n) {
        memcpy(out, p, 4 * n);
        return;
    }
    if (a->type == GL_FLOAT) {
        memcpy(out, p, 4 * a->size);
        for (int k = a->size; k < n; k++)
            out[k] = def[k];
        return;
    }
    for (int k = 0; k < n; k++) {
        if (k >= a->size) { out[k] = def[k]; continue; }
        switch (a->type) {
        case GL_FLOAT: out[k] = ((const float *)p)[k]; break;
        case GL_DOUBLE: out[k] = ((const double *)p)[k]; break;
        case GL_SHORT: out[k] = ((const int16_t *)p)[k]; break;
        case GL_INT: out[k] = ((const int32_t *)p)[k]; break;
        case GL_UNSIGNED_BYTE: out[k] = normalize ? p[k] / 255.0f : p[k]; break;
        default: out[k] = def[k]; WARN_ONCE("array type 0x%x unsupported\n", a->type);
        }
    }
}

/* ---------------------------------------------------------------- GPU memory */

static int pool_get(uint32_t size, struct v3d_bo *bo)
{
    for (unsigned i = 0; i < g.npool; i++)
        if (g.pool[i].bo.size == size && g.pool[i].free_at <= g.serial) {
            *bo = g.pool[i].bo;
            g.pool[i] = g.pool[--g.npool];
            return 0;
        }
    g.stats.gpu_bytes += size;
    if (v3d_bo_alloc(&g.v, bo, size, 4096)) {
        /* out of GPU memory: release everything idle and retry */
        for (unsigned i = 0; i < g.npool;)
            if (g.pool[i].free_at <= g.serial) {
                g.stats.gpu_bytes -= g.pool[i].bo.size;
                v3d_bo_free(&g.v, &g.pool[i].bo);
                g.pool[i] = g.pool[--g.npool];
            } else {
                i++;
            }
        if (v3d_bo_alloc(&g.v, bo, size, 4096)) {
            g.stats.gpu_bytes -= size;
            return -1;
        }
    }
    return 0;
}

/* Give a bo back; the GPU may read it until frame `last_used` has rendered. */
static void pool_put(struct v3d_bo *bo, uint32_t last_used)
{
    if (g.npool == g.cap_pool) {
        g.cap_pool = g.cap_pool ? 2 * g.cap_pool : 64;
        g.pool = realloc(g.pool, g.cap_pool * sizeof(*g.pool));
    }
    g.pool[g.npool].bo = *bo;
    g.pool[g.npool].free_at = last_used + frame_lag(&g.fr);
    g.npool++;
}

/* ---------------------------------------------------------------- textures */

static struct texobj *tex_obj(GLuint name)
{
    if (name >= g.ntex) {
        unsigned n = g.ntex ? g.ntex : 256;
        while (n <= name)
            n *= 2;
        g.tex = realloc(g.tex, n * sizeof(*g.tex));
        memset(g.tex + g.ntex, 0, (n - g.ntex) * sizeof(*g.tex));
        g.ntex = n;
    }
    struct texobj *t = &g.tex[name];
    if (!t->min_filter) {
        t->min_filter = GL_NEAREST_MIPMAP_LINEAR;
        t->mag_filter = GL_LINEAR;
        t->wrap_s = t->wrap_t = GL_REPEAT;
    }
    return t;
}

void glBindTexture(GLenum target, GLuint name) { (void)target; g.bound[g.unit] = name; tex_obj(name); }

void glTexParameteri(GLenum target, GLenum pname, GLint param)
{
    (void)target;
    struct texobj *t = tex_obj(g.bound[g.unit]);
    switch (pname) {
    case GL_TEXTURE_MIN_FILTER: t->min_filter = param; break;
    case GL_TEXTURE_MAG_FILTER: t->mag_filter = param; break;
    case GL_TEXTURE_WRAP_S: t->wrap_s = param; break;
    case GL_TEXTURE_WRAP_T: t->wrap_t = param; break;
    }
}

static int is_rgb_format(GLint f)
{
    return f == 3 || f == GL_RGB || f == GL_RGB8 || f == GL_RGB5 || f == GL_R3_G3_B2 ||
           f == GL_RGB4 || f == GL_RGB10 || f == GL_RGB12 || f == GL_RGB16;
}

/* Convert w x h pixels of `format` into 0xAARRGGBB words. */
static void convert(uint32_t *dst, int dst_stride, int w, int h, GLenum format,
                    const void *src, int force_opaque)
{
    int bpp = format == GL_RGB ? 3 : format == GL_LUMINANCE ? 1 : 4;
    /* source rows are GL_UNPACK_ROW_LENGTH pixels apart if set */
    int row = (g.unpack_row_length > 0 ? g.unpack_row_length : w) * bpp;
    int align = g.unpack_align ? g.unpack_align : 4;
    row = (row + align - 1) / align * align;
    src = (const uint8_t *)src + (size_t)g.unpack_skip_rows * row + (size_t)g.unpack_skip_pixels * bpp;
    for (int y = 0; y < h; y++) {
        const uint8_t *s = (const uint8_t *)src + (size_t)y * row;
        uint32_t *d = dst + (size_t)y * dst_stride;
        for (int x = 0; x < w; x++, s += bpp) {
            uint32_t r, gr, b, a;
            if (bpp == 1) { r = gr = b = s[0]; a = 255; }
            else { r = s[0]; gr = s[1]; b = s[2]; a = bpp == 4 ? s[3] : 255; }
            if (force_opaque)
                a = 255;
            d[x] = a << 24 | r << 16 | gr << 8 | b;
        }
    }
}

void glTexImage2D(GLenum target, GLint level, GLint ifmt, GLsizei w, GLsizei h,
                  GLint border, GLenum format, GLenum type, const void *pixels)
{
    (void)target; (void)border;
    if (level != 0)
        return;                         /* no mipmaps (raster textures) */
    if (type != GL_UNSIGNED_BYTE) {
        WARN_ONCE("glTexImage2D type 0x%x unsupported\n", type);
        return;
    }
    struct texobj *t = tex_obj(g.bound[g.unit]);
    if (!t->pix || t->w != w || t->h != h) {
        free(t->pix);
        t->pix = calloc((size_t)w * h, 4);
    }
    t->w = w;
    t->h = h;
    t->rgb_only = is_rgb_format(ifmt);
    if (pixels)
        convert(t->pix, w, w, h, format, pixels, t->rgb_only);
    else
        memset(t->pix, 0, (size_t)w * h * 4);
    if (w & (w - 1) && w > 256)
        WARN_ONCE("texture width %d: not a power of two, TMU raster layout breaks\n", w);
    t->defined = 1;
    t->dirty = 1;
}

void glTexSubImage2D(GLenum target, GLint level, GLint x, GLint y, GLsizei w, GLsizei h,
                     GLenum format, GLenum type, const void *pixels)
{
    (void)target;
    struct texobj *t = tex_obj(g.bound[g.unit]);
    if (level != 0 || !t->defined || type != GL_UNSIGNED_BYTE)
        return;
    if (x < 0 || y < 0 || x + w > t->w || y + h > t->h)
        return;
    convert(t->pix + (size_t)y * t->w + x, t->w, w, h, format, pixels, t->rgb_only);
    t->dirty = 1;
}

void glDeleteTextures(GLsizei n, const GLuint *names)
{
    for (int i = 0; i < n; i++) {
        if (names[i] >= g.ntex)
            continue;
        struct texobj *t = &g.tex[names[i]];
        free(t->pix);
        if (t->has_bo)
            pool_put(&t->bo, t->last_serial);
        memset(t, 0, sizeof(*t));
    }
}

static int pow2(int v) { int p = 1; while (p < v) p <<= 1; return p; }

/* Make the GPU copy current. A bo the GPU may still read (this frame or the
 * one rendering now) is never written: the texture moves to a fresh one. */
static int tex_validate(struct texobj *t)
{
    if (!t->dirty && t->has_bo)
        return 0;
    uint32_t size = tex_layout_size(TEX_RGBA32R, t->w, t->h);
    if (t->has_bo && (t->bo.size != size || t->last_serial + frame_lag(&g.fr) > g.serial)) {
        pool_put(&t->bo, t->last_serial);
        t->has_bo = 0;
    }
    if (!t->has_bo) {
        if (pool_get(size, &t->bo)) {
            WARN_ONCE("out of GPU memory for textures (%u KB in use)\n", g.stats.gpu_bytes >> 10);
            return -1;
        }
        t->has_bo = 1;
    }
    double t0 = v3d_now();
    g.stats.uploads++;
    int stride = pow2(t->w);
    if (stride == t->w) {
        v3d_bo_write(&t->bo, 0, t->pix, (size_t)t->w * t->h * 4);
    } else {
        for (int y = 0; y < t->h; y++)
            v3d_bo_write(&t->bo, (uint32_t)y * stride * 4, t->pix + (size_t)y * t->w, t->w * 4);
    }
    t->dirty = 0;
    g.stats.upload_us += (v3d_now() - t0) * 1e6;
    return 0;
}

static int gl_wrap(GLenum w) { return w == GL_REPEAT ? 0 : w == GL_MIRRORED_REPEAT ? 2 : 1; }

/* ---------------------------------------------------------------- frames and batches */

static void ensure_frame(void)
{
    if (g.in_frame)
        return;
    g.fr.clear_color = 0xff000000;
    g.fr.clear_z = 0xffffff;
    frame_begin(&g.fr);
    g.last_cfg = g.fr.config_bits;
    g.last_clip[0] = 0; g.last_clip[1] = 0; g.last_clip[2] = g.w; g.last_clip[3] = g.h;
    /* as frame_begin() leaves them */
    g.last_vpoff[0] = g.fr.vp_x16; g.last_vpoff[1] = g.fr.vp_y16;
    g.last_cxy[0] = g.w * 8.0f; g.last_cxy[1] = g.h * 8.0f;
    g.last_cz[0] = 0.5f; g.last_cz[1] = 0.5f;
    g.vlen = 0;
    g.slen = 0;
    g.ilen = 0;
    g.early_z_ok = 1;
    g.frame_batches = 0;
    g.in_frame = 1;

}

static void close_batch(void)
{
    if (!g.batch_open)
        return;
    uint32_t n = g.ilen - g.batch_ifirst;
    if (n)
        cl_indexed_primitive_list(&g.fr.bin, PRIM_TRIANGLES, 1, n,
                                  g.ibo[frame_slot(&g.fr)].bus + 2 * g.batch_ifirst,
                                  g.batch_verts - 1);
    g.batch_open = 0;
}

static int nvary_of(int fs)
{
    return (fs & FS_TEX ? 2 : 0) + (fs & FS_TEX2 ? 2 : 0) + (fs & FS_COL ? 4 : 0);
}

/* Make sure a batch with this key is open and has room for nv new vertices
 * and ni indices. Starting a new batch bumps g.batch_id. */
static int open_batch(const struct batch_key *k, int nv, int ni)
{
    int stride = 12 + 4 * nvary_of(k->fs);
    if (g.vlen + (uint32_t)stride * nv > VBUF_SIZE || g.ilen + (uint32_t)ni > IBUF_SIZE / 2) {
        WARN_ONCE("vertex/index buffer full, dropping geometry\n");
        return -1;
    }
    if (g.batch_open && !memcmp(&g.key, k, sizeof(*k)) && g.batch_verts + nv <= MAX_BATCH_VERTS)
        return 0;
    close_batch();
    if (g.slen + 32 > SBUF_SIZE) {
        WARN_ONCE("state buffer full, dropping geometry\n");
        return -1;
    }
    int slot = frame_slot(&g.fr);
    struct cl *c = &g.fr.bin;
    if (k->cfg != g.last_cfg) {
        cl_configuration_bits(c, k->cfg);
        g.last_cfg = k->cfg;
    }
    if (memcmp(k->clip, g.last_clip, sizeof(k->clip))) {
        cl_clip_window(c, k->clip[0], k->clip[1], k->clip[2], k->clip[3]);
        memcpy(g.last_clip, k->clip, sizeof(k->clip));
    }
    /* NV-mode vertices carry absolute screen positions: no viewport offset */
    if (memcmp(k->vpoff, g.last_vpoff, sizeof(k->vpoff))) {
        cl_viewport_offset(c, k->vpoff[0], k->vpoff[1]);
        memcpy(g.last_vpoff, k->vpoff, sizeof(k->vpoff));
    }
    if (k->gl) {
        /* the clipper recomputes Xs, Ys, Zs of the vertices it creates */
        if (k->u[16] != g.last_cxy[0] || k->u[17] != g.last_cxy[1]) {
            cl_clipper_xy_scaling(c, k->u[16], k->u[17]);
            g.last_cxy[0] = k->u[16]; g.last_cxy[1] = k->u[17];
        }
        if (k->u[18] != g.last_cz[0] || k->u[19] != g.last_cz[1]) {
            cl_clipper_z_scaling(c, k->u[18], k->u[19]);
            g.last_cz[0] = k->u[18]; g.last_cz[1] = k->u[19];
        }
        if (g.slen + 160 > SBUF_SIZE) {
            WARN_ONCE("state buffer full, dropping geometry\n");
            return -1;
        }
        /* GL shader state record (16-byte aligned, 2 attribute arrays),
         * then FS uniforms, then the VS/CS uniform block */
        int nvary = nvary_of(k->fs);
        uint8_t *rec = g.sstage + g.slen;
        uint32_t rec_bus = g.sbo[slot].bus + g.slen;
        uint32_t fsu = rec_bus + 64, vsu = fsu + 16, vtx = g.vbo[slot].bus + g.vlen, w;
        memset(rec, 0, 64);
        rec[0] = 1 | 4;                     /* single-threaded FS, clipping on */
        rec[3] = nvary;
        memcpy(rec + 4, &g.fs_addr[k->fs], 4);
        memcpy(rec + 8, &fsu, 4);
        rec[14] = 0x3;                      /* VS reads arrays 0 and 1 */
        rec[15] = stride;
        memcpy(rec + 16, &g.vs_addr[nvary], 4);
        memcpy(rec + 20, &vsu, 4);
        rec[26] = 0x1;                      /* CS reads array 0 */
        rec[27] = 12;
        memcpy(rec + 28, &g.cs_addr, 4);
        memcpy(rec + 32, &vsu, 4);
        memcpy(rec + 36, &vtx, 4);          /* array 0: x, y, z */
        rec[40] = 12 - 1; rec[41] = stride; rec[42] = 0; rec[43] = 0;
        w = vtx + 12;                       /* array 1: the varyings */
        memcpy(rec + 44, &w, 4);
        rec[48] = 4 * nvary - 1; rec[49] = stride; rec[50] = 12; rec[51] = 0;
        memcpy(rec + 64, &k->p0, 4);
        memcpy(rec + 68, &k->p1, 4);
        memcpy(rec + 72, &k->p0b, 4);
        memcpy(rec + 76, &k->p1b, 4);
        memcpy(rec + 80, k->u, sizeof(k->u));
        g.slen += 160;
        cl_gl_shader_state(c, rec_bus, 2);
        goto opened;
    }
    /* NV shader state record (16-byte aligned) followed by the uniforms */
    uint8_t *rec = g.sstage + g.slen;
    uint32_t rec_bus = g.sbo[slot].bus + g.slen;
    uint32_t unif_bus = rec_bus + 16, vtx_bus = g.vbo[slot].bus + g.vlen;
    memset(rec, 0, 16);
    rec[0] = 1;                         /* single-threaded fragment shader */
    rec[1] = stride;
    rec[3] = nvary_of(k->fs);
    memcpy(rec + 4, &g.fs_addr[k->fs], 4);
    memcpy(rec + 8, &unif_bus, 4);
    memcpy(rec + 12, &vtx_bus, 4);
    memcpy(rec + 16, &k->p0, 4);    /* TMU0 reads P0, P1; TMU1 the next two */
    memcpy(rec + 20, &k->p1, 4);
    memcpy(rec + 24, &k->p0b, 4);
    memcpy(rec + 28, &k->p1b, 4);
    g.slen += 32;
    cl_nv_shader_state(c, rec_bus);
opened:
    g.key = *k;
    g.batch_open = 1;
    g.batch_verts = 0;
    g.batch_ifirst = g.ilen;
    g.batch_id++;
    g.stride = stride;
    g.frame_batches++;
    g.stats.batches++;
    return 0;
}

/* A vertex after transform: clip-space position, varyings and, once
 * projected, window position (x, y with y up, z for the depth buffer, 1/w). */
struct cv { float p[4]; float v[8]; float win[4]; };

static float vp_scale[2], vp_off[2], guard[2];

static inline void project(struct cv *c)
{
    float iw = 1.0f / c->p[3];
    c->win[0] = vp_off[0] + c->p[0] * iw * vp_scale[0];
    c->win[1] = vp_off[1] + c->p[1] * iw * vp_scale[1];
    c->win[2] = g.dr_near + (g.dr_far - g.dr_near) * (c->p[2] * iw * 0.5f + 0.5f);
    c->win[3] = iw;
}

/* Append a projected vertex to the open batch; returns its batch index. */
static inline uint16_t emit_vertex(const struct cv *c, int nv)
{
    int16_t xs = (int16_t)(int)floorf(c->win[0] * 16.0f + 0.5f);
    int16_t ys = (int16_t)(int)floorf((g.h - c->win[1]) * 16.0f + 0.5f);
    uint8_t *o = g.vstage + g.vlen;
    memcpy(o, &xs, 2);
    memcpy(o + 2, &ys, 2);
    memcpy(o + 4, &c->win[2], 8);
    memcpy(o + 12, c->v, 4 * nv);
    g.vlen += 12 + 4 * nv;
    if (g.trace)
        fprintf(stderr, "vtx %7.2f %7.2f z %.4f 1/w %.4f\n", xs / 16.0, ys / 16.0, c->win[2], c->win[3]);
    return g.batch_verts++;
}

static inline void emit_index(uint16_t i) { g.istage[g.ilen++] = i; }

/* Window-space signed area * 2 (GL orientation): > 0 is counter-clockwise. */
static inline float tri_area(const struct cv *a, const struct cv *b, const struct cv *c)
{
    return (b->win[0] - a->win[0]) * (c->win[1] - a->win[1]) -
           (c->win[0] - a->win[0]) * (b->win[1] - a->win[1]);
}

static inline int culled(float area)
{
    if (!g.cull)
        return 0;
    int front = area > 0;
    return g.cull_mode == GL_FRONT_AND_BACK || (g.cull_mode == GL_BACK) != front;
}

static unsigned outcode(const struct cv *c)
{
    const float *p = c->p;
    unsigned o = 0;
    if (p[2] > p[3]) o |= 1;                 /* far */
    if (p[2] < -p[3]) o |= 2;                /* near */
    if (p[0] > guard[0] * p[3]) o |= 4;
    if (p[0] < -guard[0] * p[3]) o |= 8;
    if (p[1] > guard[1] * p[3]) o |= 16;
    if (p[1] < -guard[1] * p[3]) o |= 32;
    return o;
}

static float plane_dist(const struct cv *c, int plane)
{
    const float *p = c->p;
    switch (plane) {
    case 0: return p[3] - p[2];
    case 1: return p[3] + p[2];
    case 2: return guard[0] * p[3] - p[0];
    case 3: return guard[0] * p[3] + p[0];
    case 4: return guard[1] * p[3] - p[1];
    default: return guard[1] * p[3] + p[1];
    }
}

static int clip_poly(struct cv *poly, int n, unsigned planes, int nv)
{
    struct cv tmp[MAX_POLY];
    for (int plane = 0; plane < 6; plane++) {
        if (!(planes & (1u << plane)))
            continue;
        int m = 0;
        for (int i = 0; i < n; i++) {
            const struct cv *a = &poly[i], *b = &poly[(i + 1) % n];
            float da = plane_dist(a, plane), db = plane_dist(b, plane);
            if (da >= 0)
                tmp[m++] = *a;
            if ((da >= 0) != (db >= 0) && m < MAX_POLY) {
                float t = da / (da - db);
                struct cv *o = &tmp[m++];
                for (int k = 0; k < 4; k++) o->p[k] = a->p[k] + t * (b->p[k] - a->p[k]);
                for (int k = 0; k < nv; k++) o->v[k] = a->v[k] + t * (b->v[k] - a->v[k]);
            }
            if (m >= MAX_POLY - 1)
                break;
        }
        n = m;
        memcpy(poly, tmp, n * sizeof(*poly));
        if (n < 3)
            return 0;
    }
    return n;
}

/* Room in the open batch for nv more vertices and ni indices? Within one
 * draw call the key cannot change, so this replaces open_batch() on the
 * per-triangle path. */
static inline int batch_has_room(int nv, int ni)
{
    return g.batch_open && g.batch_verts + nv <= MAX_BATCH_VERTS &&
           g.vlen + (uint32_t)g.stride * nv <= VBUF_SIZE && g.ilen + (uint32_t)ni <= IBUF_SIZE / 2;
}

/* Per-draw state: transformed vertices, their outcodes, and where each one
 * was emitted in the current batch (-1: not yet). */
static struct cv *xf;
static unsigned *xf_code;
static int *xf_slot;
static int xf_cap, xf_n;
static uint32_t xf_batch;

static void draw_tri(int ia, int ib, int ic, const struct batch_key *k, int nv)
{
    unsigned oa = xf_code[ia], ob = xf_code[ib], oc = xf_code[ic];
    if (oa & ob & oc)
        return;                               /* all outside one plane */
    if (oa | ob | oc) {
        struct cv poly[MAX_POLY];
        poly[0] = xf[ia]; poly[1] = xf[ib]; poly[2] = xf[ic];
        int n = clip_poly(poly, 3, oa | ob | oc, nv);
        g.stats.clipped++;
        if (n < 3)
            return;
        for (int i = 0; i < n; i++)
            project(&poly[i]);
        float area = tri_area(&poly[0], &poly[1], &poly[2]);
        for (int i = 3; i < n && area == 0; i++)
            area = tri_area(&poly[0], &poly[i - 1], &poly[i]);
        if (culled(area)) {
            g.stats.culled++;
            return;
        }
        if (!batch_has_room(n, 3 * (n - 2)) && open_batch(k, n, 3 * (n - 2)))
            return;
        uint16_t first = 0, prev = 0;
        for (int i = 0; i < n; i++) {
            uint16_t ix = emit_vertex(&poly[i], nv);
            if (i == 0)
                first = ix;
            else if (i >= 2) {
                emit_index(first);
                emit_index(prev);
                emit_index(ix);
                g.stats.tris++;
            }
            prev = ix;
        }
        return;
    }
    if (culled(tri_area(&xf[ia], &xf[ib], &xf[ic]))) {
        g.stats.culled++;
        return;
    }
    if (!batch_has_room(3, 3) && open_batch(k, 3, 3))
        return;
    if (xf_batch != g.batch_id) {             /* new batch: earlier indices are stale */
        memset(xf_slot, 0xff, xf_n * sizeof(*xf_slot));
        xf_batch = g.batch_id;
    }
    int v[3] = { ia, ib, ic };
    for (int i = 0; i < 3; i++) {
        if (xf_slot[v[i]] < 0)
            xf_slot[v[i]] = emit_vertex(&xf[v[i]], nv);
        emit_index(xf_slot[v[i]]);
    }
    g.stats.tris++;
}

static uint32_t blend_bits(void)
{
    if (!g.blend)
        return 0;
    if (g.blend_src == GL_SRC_ALPHA && g.blend_dst == GL_ONE_MINUS_SRC_ALPHA) return 1;
    if (g.blend_src == GL_ONE && g.blend_dst == GL_ONE) return 2;
    if ((g.blend_src == GL_ZERO && g.blend_dst == GL_SRC_COLOR) ||
        (g.blend_src == GL_DST_COLOR && g.blend_dst == GL_ZERO)) return 3;
    if (g.blend_src == GL_ONE && g.blend_dst == GL_ZERO) return 0;
    WARN_ONCE("blend func 0x%x 0x%x unsupported, using alpha blending\n", g.blend_src, g.blend_dst);
    return 1;
}

static void setup_viewport(void)
{
    int vx = g.vp[0], vy = g.vp[1], vw = g.vp[2] > 0 ? g.vp[2] : 1, vh = g.vp[3] > 0 ? g.vp[3] : 1;
    vp_scale[0] = vw * 0.5f;
    vp_scale[1] = vh * 0.5f;
    vp_off[0] = vx + vw * 0.5f;
    vp_off[1] = vy + vh * 0.5f;
    guard[0] = 1.0f + GUARD_MARGIN_PX / vp_scale[0];
    guard[1] = 1.0f + GUARD_MARGIN_PX / vp_scale[1];
}

/* The texture bound and enabled on a unit, uploaded; NULL if none. */
static struct texobj *unit_tex(int unit)
{
    GLuint name = g.bound[unit];
    if (!g.tex2d[unit] || name >= g.ntex)
        return NULL;
    struct texobj *t = &g.tex[name];
    if (!t->defined || tex_validate(t))
        return NULL;
    t->last_serial = g.serial;
    return t;
}

static void tex_params(const struct texobj *t, uint32_t *p0, uint32_t *p1)
{
    *p0 = tex_p0(t->bo.bus, TEX_RGBA32R);
    int min_nearest = t->min_filter == GL_NEAREST || t->min_filter == GL_NEAREST_MIPMAP_NEAREST ||
                      t->min_filter == GL_NEAREST_MIPMAP_LINEAR;
    *p1 = tex_p1(TEX_RGBA32R, t->w, t->h, t->mag_filter == GL_NEAREST, min_nearest,
                 gl_wrap(t->wrap_s), gl_wrap(t->wrap_t));
}

static void make_key(struct batch_key *k, int *nv_out)
{
    memset(k, 0, sizeof(*k));
    int fs = 0;
    struct texobj *t = unit_tex(0);
    if (t) {
        fs |= FS_TEX;
        tex_params(t, &k->p0, &k->p1);
        int white = g.color[0] == 1 && g.color[1] == 1 && g.color[2] == 1 && g.color[3] == 1;
        if (g.texenv[0] != GL_REPLACE && (g.ca.enabled || !white))
            fs |= FS_COL;
        struct texobj *t1 = unit_tex(1);       /* multitexture: unit 1 modulates */
        if (t1) {
            fs |= FS_TEX2;
            tex_params(t1, &k->p0b, &k->p1b);
        }
    } else {
        fs |= FS_COL;
    }
    if (g.atest && g.atest_func == GL_GREATER) {
        fs |= FS_ATEST;
        if (fabsf(g.atest_ref - 0.666f) > 0.01f)
            WARN_ONCE("alpha ref %f approximated as 0.666\n", g.atest_ref);
    }
    fs |= blend_bits() << FS_BLEND_SHIFT;
    k->fs = fs;
    uint32_t cfg = CFG_ENABLE_FORWARD_FACING | CFG_ENABLE_REVERSE_FACING;
    if (g.depth_test) {
        cfg |= CFG_DEPTH_FUNC(g.depth_func - GL_NEVER) | (g.depth_mask ? CFG_Z_UPDATES : 0);
        /* Early-Z rejects fragments before shading against a coarse copy of
         * the depth buffer that only ever moves nearer (LT/LE direction).
         * Once a draw could move depth farther, it stays off for the frame. */
        int lt = g.depth_func == GL_LESS || g.depth_func == GL_LEQUAL;
        if (!lt && g.depth_mask)
            g.early_z_ok = 0;
        if (lt && g.early_z_ok && !(fs & FS_ATEST) && !g.no_early_z)
            cfg |= CFG_EARLY_Z | (g.depth_mask ? CFG_EARLY_Z_UPDATES : 0);
    } else {
        cfg |= CFG_DEPTH_FUNC(DEPTH_ALWAYS);
    }
    k->cfg = cfg;
    if (g.scissor) {
        int x0 = g.sc[0] < 0 ? 0 : g.sc[0], x1 = g.sc[0] + g.sc[2];
        int top = g.h - (g.sc[1] + g.sc[3]), bot = g.h - g.sc[1];
        if (x1 > g.w) x1 = g.w;
        if (top < 0) top = 0;
        if (bot > g.h) bot = g.h;
        k->clip[0] = x0; k->clip[1] = top;
        k->clip[2] = x1 > x0 ? x1 - x0 : 0; k->clip[3] = bot > top ? bot - top : 0;
    } else {
        k->clip[2] = g.w; k->clip[3] = g.h;
    }
    *nv_out = nvary_of(fs);
}

/* Read index i of a draw (or first + i without an index array). */
static inline int draw_index(const void *indices, GLenum itype, int first, int i)
{
    if (!indices)
        return first + i;
    return itype == GL_UNSIGNED_SHORT ? ((const uint16_t *)indices)[i] :
           itype == GL_UNSIGNED_BYTE ? ((const uint8_t *)indices)[i] :
           (int)((const uint32_t *)indices)[i];
}

static inline const float *array_f32(const struct array *a, int i, int size)
{
    if (a->type != GL_FLOAT || a->size != size)
        return NULL;
    return (const float *)((const uint8_t *)a->ptr + (size_t)i * (a->stride ? a->stride : 4 * size));
}

/* GL mode: hand the GPU the untransformed vertices lo..hi of the draw; the
 * coordinate and vertex shaders transform them and the hardware clips,
 * culls and applies the viewport. */
static void draw_gpu(GLenum mode, int count, const void *indices, GLenum itype, int first,
                     struct batch_key *k, int lo, int n)
{
    /* culling in hardware: GL front faces are counter-clockwise, which the
     * y flip into the top-down framebuffer makes clockwise */
    k->cfg &= ~(CFG_ENABLE_FORWARD_FACING | CFG_ENABLE_REVERSE_FACING);
    k->cfg |= CFG_CLOCKWISE;
    if (!g.cull)
        k->cfg |= CFG_ENABLE_FORWARD_FACING | CFG_ENABLE_REVERSE_FACING;
    else if (g.cull_mode == GL_BACK)
        k->cfg |= CFG_ENABLE_FORWARD_FACING;
    else if (g.cull_mode == GL_FRONT)
        k->cfg |= CFG_ENABLE_REVERSE_FACING;
    else
        return;                               /* GL_FRONT_AND_BACK */
    k->gl = 1;
    mat4 mvp;
    mat_mul(&mvp, &g.proj[g.proj_top], &g.mv[g.mv_top]);
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++)
            k->u[r * 4 + c] = mvp.m[c * 4 + r];
    int vw = g.vp[2] > 0 ? g.vp[2] : 1, vh = g.vp[3] > 0 ? g.vp[3] : 1;
    k->u[16] = vw * 8.0f;                     /* half width in 1/16 pixel */
    k->u[17] = -vh * 8.0f;                    /* y down */
    k->u[18] = (g.dr_far - g.dr_near) * 0.5f;
    k->u[19] = (g.dr_far + g.dr_near) * 0.5f;
    k->vpoff[0] = (int16_t)lrintf((g.vp[0] + vw * 0.5f) * 16);
    k->vpoff[1] = (int16_t)lrintf((g.h - g.vp[1] - vh * 0.5f) * 16);
    /* GL clips to the viewport; the hardware clips to the clip window */
    int x0 = k->clip[0], y0 = k->clip[1], x1 = x0 + k->clip[2], y1 = y0 + k->clip[3];
    int vx0 = g.vp[0], vy0 = g.h - g.vp[1] - vh;
    if (vx0 > x0) x0 = vx0;
    if (vy0 > y0) y0 = vy0;
    if (vx0 + vw < x1) x1 = vx0 + vw;
    if (vy0 + vh < y1) y1 = vy0 + vh;
    if (x1 <= x0 || y1 <= y0)
        return;
    k->clip[0] = x0; k->clip[1] = y0; k->clip[2] = x1 - x0; k->clip[3] = y1 - y0;

    int ni;
    switch (mode) {
    case GL_TRIANGLES: ni = count / 3 * 3; break;
    case GL_QUADS: ni = count / 4 * 6; break;
    default: ni = count >= 3 ? 3 * (count - 2) : 0;
    }
    if (!ni)
        return;
    frame_poll(&g.fr);                        /* start the last frame's render if the GPU is free */
    if (open_batch(k, n, ni))
        return;
    g.stats.xf_verts += n;
    g.stats.draws++;
    g.stats.tris += ni / 3;

    /* vertices: x, y, z, then the varyings in the fragment shader's order */
    int nv = nvary_of(k->fs);
    uint32_t base = g.batch_verts;
    float *o = (float *)(g.vstage + g.vlen);
    static const float def_pos[4] = { 0, 0, 0, 1 }, def_tc[2] = { 0, 0 };
    int ftex = !!(k->fs & FS_TEX), ftex2 = !!(k->fs & FS_TEX2), fcol = !!(k->fs & FS_COL);
    for (int i = 0; i < n; i++) {
        int ix = lo + i;
        const float *f = array_f32(&g.va, ix, 3);
        if (f) {
            o[0] = f[0]; o[1] = f[1]; o[2] = f[2];
        } else if (g.va.size == 4) {              /* homogeneous: w folded in */
            float p[4];
            fetch(&g.va, ix, p, 4, def_pos, 0);
            float iw = p[3] ? 1.0f / p[3] : 1.0f;
            o[0] = p[0] * iw; o[1] = p[1] * iw; o[2] = p[2] * iw;
        } else {
            fetch(&g.va, ix, o, 3, def_pos, 0);
        }
        o += 3;
        if (ftex) {
            if (!g.ta[0].enabled) o[0] = o[1] = 0;
            else if ((f = array_f32(&g.ta[0], ix, 2))) { o[0] = f[0]; o[1] = f[1]; }
            else fetch(&g.ta[0], ix, o, 2, def_tc, 0);
            o += 2;
        }
        if (ftex2) {
            if (!g.ta[1].enabled) o[0] = o[1] = 0;
            else if ((f = array_f32(&g.ta[1], ix, 2))) { o[0] = f[0]; o[1] = f[1]; }
            else fetch(&g.ta[1], ix, o, 2, def_tc, 0);
            o += 2;
        }
        if (fcol) {
            if (g.ca.enabled) fetch(&g.ca, ix, o, 4, g.color, 1);
            else memcpy(o, g.color, 16);
            o += 4;
        }
    }
    g.vlen += (uint32_t)(12 + 4 * nv) * n;
    g.batch_verts += n;

    /* indices as a triangle list; strips keep their alternating winding */
    uint16_t *d = g.istage + g.ilen;
    int b = (int)base - lo;
#define I(i) (uint16_t)(draw_index(indices, itype, first, i) + b)
    switch (mode) {
    case GL_TRIANGLES:
        if (indices && itype == GL_UNSIGNED_SHORT) {
            const uint16_t *src = indices;
            for (int i = 0; i < ni; i++)
                d[i] = (uint16_t)(src[i] + b);
        } else {
            for (int i = 0; i < ni; i++)
                d[i] = I(i);
        }
        break;
    case GL_TRIANGLE_STRIP:
        for (int i = 0; i + 2 < count; i++, d += 3) {
            if (i & 1) { d[0] = I(i + 1); d[1] = I(i); }
            else { d[0] = I(i); d[1] = I(i + 1); }
            d[2] = I(i + 2);
        }
        break;
    case GL_QUADS:
        for (int i = 0; i + 3 < count; i += 4, d += 6) {
            d[0] = I(i); d[1] = I(i + 1); d[2] = I(i + 2);
            d[3] = I(i); d[4] = I(i + 2); d[5] = I(i + 3);
        }
        break;
    default:                                  /* fan, polygon */
        for (int i = 1; i + 1 < count; i++, d += 3) {
            d[0] = I(0); d[1] = I(i); d[2] = I(i + 1);
        }
    }
#undef I
    g.ilen += ni;
}

static void draw_inner(GLenum mode, int count, const void *indices, GLenum itype, int first);
static void draw(GLenum mode, int count, const void *indices, GLenum itype, int first)
{
    double t0 = v3d_now();
    draw_inner(mode, count, indices, itype, first);
    g.stats.draw_us += (v3d_now() - t0) * 1e6;
}

static void draw_inner(GLenum mode, int count, const void *indices, GLenum itype, int first)
{
    if (!g.up || count <= 0 || !g.va.enabled)
        return;
    if (mode != GL_TRIANGLES && mode != GL_TRIANGLE_STRIP && mode != GL_TRIANGLE_FAN &&
        mode != GL_QUADS && mode != GL_POLYGON) {
        WARN_ONCE("primitive mode 0x%x not drawn\n", mode);
        return;
    }
    if (!g.color_mask)
        return;
    ensure_frame();
    setup_viewport();
    struct batch_key k;
    int nv;
    make_key(&k, &nv);

    /* referenced vertex range */
    int lo = first, hi = first + count - 1;
    if (indices) {
        lo = 1 << 30; hi = -1;
        for (int i = 0; i < count; i++) {
            int ix = itype == GL_UNSIGNED_SHORT ? ((const uint16_t *)indices)[i] :
                     itype == GL_UNSIGNED_BYTE ? ((const uint8_t *)indices)[i] :
                     (int)((const uint32_t *)indices)[i];
            if (ix < lo) lo = ix;
            if (ix > hi) hi = ix;
        }
    }
    int n = hi - lo + 1;
    /* The binner loses the primitives of the next job after the shader
     * state switches between NV and GL mode (in either direction; found by
     * tests/gl_test.c), so GPU mode never falls back to NV mode. */
    if (!g.cpu_verts) {
        if (n > MAX_BATCH_VERTS) {
            WARN_ONCE("draw spans more than %d vertices, not drawn\n", MAX_BATCH_VERTS);
            return;
        }
        draw_gpu(mode, count, indices, itype, first, &k, lo, n);
        return;
    }
    if (n > xf_cap) {
        xf_cap = n + 1024;
        xf = realloc(xf, xf_cap * sizeof(*xf));
        xf_code = realloc(xf_code, xf_cap * sizeof(*xf_code));
        xf_slot = realloc(xf_slot, xf_cap * sizeof(*xf_slot));
    }
    xf_n = n;
    frame_poll(&g.fr);                    /* start the last frame's render if the GPU is free */
    if (open_batch(&k, 0, 0))
        return;
    g.stats.xf_verts += n;
    g.stats.draws++;
    memset(xf_slot, 0xff, n * sizeof(*xf_slot));
    xf_batch = g.batch_id;
    mat4 mvp;
    mat_mul(&mvp, &g.proj[g.proj_top], &g.mv[g.mv_top]);
    static const float def_pos[4] = { 0, 0, 0, 1 }, def_tc[2] = { 0, 0 };
    for (int i = 0; i < n; i++) {
        float p[4];
        fetch(&g.va, lo + i, p, 4, def_pos, 0);
        struct cv *c = &xf[i];
        for (int r = 0; r < 4; r++)
            c->p[r] = mvp.m[r] * p[0] + mvp.m[4 + r] * p[1] + mvp.m[8 + r] * p[2] + mvp.m[12 + r] * p[3];
        int o = 0;
        if (k.fs & FS_TEX) {
            if (g.ta[0].enabled) fetch(&g.ta[0], lo + i, c->v, 2, def_tc, 0);
            else c->v[0] = c->v[1] = 0;
            o = 2;
        }
        if (k.fs & FS_TEX2) {
            if (g.ta[1].enabled) fetch(&g.ta[1], lo + i, c->v + o, 2, def_tc, 0);
            else c->v[o] = c->v[o + 1] = 0;
            o += 2;
        }
        if (k.fs & FS_COL) {
            if (g.ca.enabled) fetch(&g.ca, lo + i, c->v + o, 4, g.color, 1);
            else memcpy(c->v + o, g.color, 16);
        }
        xf_code[i] = outcode(c);
        if (!xf_code[i])
            project(c);
    }

#define IDX(i) ((indices ? (itype == GL_UNSIGNED_SHORT ? ((const uint16_t *)indices)[i] : \
                 itype == GL_UNSIGNED_BYTE ? ((const uint8_t *)indices)[i] : \
                 (int)((const uint32_t *)indices)[i]) : first + (i)) - lo)
#define TRI(a, b, c) draw_tri(a, b, c, &k, nv)
    switch (mode) {
    case GL_TRIANGLES:
        for (int i = 0; i + 2 < count; i += 3)
            TRI(IDX(i), IDX(i + 1), IDX(i + 2));
        break;
    case GL_TRIANGLE_STRIP:
        for (int i = 0; i + 2 < count; i++) {
            if (i & 1) TRI(IDX(i + 1), IDX(i), IDX(i + 2));
            else TRI(IDX(i), IDX(i + 1), IDX(i + 2));
        }
        break;
    case GL_QUADS:
        for (int i = 0; i + 3 < count; i += 4) {
            TRI(IDX(i), IDX(i + 1), IDX(i + 2));
            TRI(IDX(i), IDX(i + 2), IDX(i + 3));
        }
        break;
    default:                                  /* fan, polygon */
        for (int i = 1; i + 1 < count; i++)
            TRI(IDX(0), IDX(i), IDX(i + 1));
    }
#undef TRI
#undef IDX
}

void glDrawArrays(GLenum mode, GLint first, GLsizei count) { draw(mode, count, NULL, 0, first); }
void glDrawElements(GLenum mode, GLsizei count, GLenum type, const void *idx) { draw(mode, count, idx, type, 0); }

static uint32_t pack_color(const float *c)
{
    uint32_t b[4];
    for (int i = 0; i < 4; i++) {
        float v = c[i] < 0 ? 0 : c[i] > 1 ? 1 : c[i];
        b[i] = (uint32_t)lrintf(v * 255);
    }
    return b[3] << 24 | b[0] << 16 | b[1] << 8 | b[2];
}

void glClear(GLbitfield mask)
{
    if (!g.up)
        return;
    ensure_frame();
    if (g.frame_batches == 0) {               /* start of frame: tile buffer clear */
        if (mask & GL_COLOR_BUFFER_BIT)
            g.fr.clear_color = pack_color(g.clear_color);
        return;
    }
    if (!(mask & (GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)))
        return;
    /* mid-frame: a full-screen quad at depth 1 with depth test off */
    if (mask & GL_DEPTH_BUFFER_BIT)
        g.early_z_ok = 0;
    struct batch_key k;
    memset(&k, 0, sizeof(k));
    k.fs = FS_COL;
    if (!(mask & GL_COLOR_BUFFER_BIT))
        k.fs |= 2 << FS_BLEND_SHIFT;          /* dst + 0: colour kept */
    k.cfg = CFG_ENABLE_FORWARD_FACING | CFG_ENABLE_REVERSE_FACING | CFG_DEPTH_FUNC(DEPTH_ALWAYS) |
            (mask & GL_DEPTH_BUFFER_BIT ? CFG_Z_UPDATES : 0);
    k.clip[2] = g.w; k.clip[3] = g.h;
    struct cv q[4];
    static const float xy[4][2] = { { -1, -1 }, { 1, -1 }, { 1, 1 }, { -1, 1 } };
    for (int i = 0; i < 4; i++) {
        q[i].p[0] = xy[i][0]; q[i].p[1] = xy[i][1]; q[i].p[2] = 1; q[i].p[3] = 1;
        if (mask & GL_COLOR_BUFFER_BIT) memcpy(q[i].v, g.clear_color, 16);
        else memset(q[i].v, 0, 16);
    }
    int save_vp[4];
    float save_dr[2] = { g.dr_near, g.dr_far };
    memcpy(save_vp, g.vp, sizeof(save_vp));
    g.vp[0] = 0; g.vp[1] = 0; g.vp[2] = g.w; g.vp[3] = g.h;
    g.dr_near = 0; g.dr_far = 1;
    setup_viewport();
    if (!g.cpu_verts) {
        /* the same quad in GL mode: identity matrices, colour from g.color */
        static const float pos[12] = { -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, 1 };
        struct array save_va = g.va, save_ca = g.ca;
        float save_color[4];
        memcpy(save_color, g.color, sizeof(save_color));
        int save_cull = g.cull, save_mv = g.mv_top, save_proj = g.proj_top;
        mat4 save_mvm = g.mv[g.mv_top], save_pm = g.proj[g.proj_top];
        g.va = (struct array){ 1, 3, GL_FLOAT, 0, pos };
        g.ca.enabled = 0;
        if (mask & GL_COLOR_BUFFER_BIT) memcpy(g.color, g.clear_color, 16);
        else memset(g.color, 0, 16);
        g.cull = 0;
        mat_identity(&g.mv[g.mv_top]);
        mat_identity(&g.proj[g.proj_top]);
        draw_gpu(GL_TRIANGLE_FAN, 4, NULL, 0, 0, &k, 0, 4);
        g.va = save_va; g.ca = save_ca;
        memcpy(g.color, save_color, sizeof(save_color));
        g.cull = save_cull;
        g.mv[save_mv] = save_mvm; g.proj[save_proj] = save_pm;
    } else if (!open_batch(&k, 4, 6)) {
        uint16_t ix[4];
        for (int i = 0; i < 4; i++) {
            project(&q[i]);
            ix[i] = emit_vertex(&q[i], 4);
        }
        static const int order[6] = { 0, 1, 2, 0, 2, 3 };
        for (int i = 0; i < 6; i++)
            emit_index(ix[order[i]]);
    }
    memcpy(g.vp, save_vp, sizeof(save_vp));
    g.dr_near = save_dr[0]; g.dr_far = save_dr[1];
}

/* ---------------------------------------------------------------- frame submission */

int v3dgl_swap(void)
{
    if (!g.up)
        return -1;
    ensure_frame();
    close_batch();
    int slot = frame_slot(&g.fr);
    double t0 = v3d_now();
    v3d_bo_write(&g.vbo[slot], 0, g.vstage, (g.vlen + 3) & ~3u);
    v3d_bo_write(&g.sbo[slot], 0, g.sstage, g.slen);
    v3d_bo_write(&g.ibo[slot], 0, g.istage, 2 * g.ilen);
    double t1 = v3d_now();
    int r = frame_submit(&g.fr);
    g.stats.copy_us += (t1 - t0) * 1e6;
    g.stats.submit_us += (v3d_now() - t1) * 1e6;
    g.stats.vbytes += g.vlen;
    g.stats.bin_us += g.fr.bin_us;
    g.stats.wait_us += g.fr.render_us;
    g.in_frame = 0;
    g.submitted++;
    g.serial++;
    g.stats.frames++;
    return r;
}

/* ---------------------------------------------------------------- frame readers */

static pthread_mutex_t rd_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t rd_cv = PTHREAD_COND_INITIALIZER;
static int rd_busy[FRAME_SLOTS];          /* a reader is copying this slot */
static long rd_gen[FRAME_SLOTS];          /* renders started into this slot */

static void before_render(void *ctx, int slot)
{
    (void)ctx;
    pthread_mutex_lock(&rd_mu);
    while (rd_busy[slot])
        pthread_cond_wait(&rd_cv, &rd_mu);
    rd_gen[slot]++;
    pthread_mutex_unlock(&rd_mu);
}

long v3dgl_frame_ticket(void)
{
    if (!g.up)
        return -1;
    int slot = frame_newest_done(&g.fr);
    if (slot < 0)
        return -1;
    pthread_mutex_lock(&rd_mu);
    long t = rd_gen[slot] * FRAME_SLOTS + slot;
    pthread_mutex_unlock(&rd_mu);
    return t;
}

int v3dgl_read_ticket(long ticket, uint32_t *dst)
{
    if (ticket < 0)
        return -1;
    int slot = ticket % FRAME_SLOTS;
    pthread_mutex_lock(&rd_mu);
    if (!g.up || rd_gen[slot] != ticket / FRAME_SLOTS) {
        pthread_mutex_unlock(&rd_mu);
        return -1;                        /* already being re-rendered */
    }
    rd_busy[slot] = 1;
    pthread_mutex_unlock(&rd_mu);
    v3d_bo_read(frame_fb(&g.fr, slot), 0, dst, (size_t)g.w * g.h * 4);
    pthread_mutex_lock(&rd_mu);
    rd_busy[slot] = 0;
    pthread_cond_broadcast(&rd_cv);
    pthread_mutex_unlock(&rd_mu);
    return 0;
}

int v3dgl_read_last_frame(uint32_t *dst)
{
    if (!g.up || g.submitted < 2)
        return -1;
    /* the frame before the last one swapped */
    int slot = frame_wait_back(&g.fr, 2);
    if (slot < 0)
        return -1;
    v3d_bo_read(frame_fb(&g.fr, slot), 0, dst, (size_t)g.w * g.h * 4);
    return 0;
}

void glReadPixels(GLint x, GLint y, GLsizei w, GLsizei h, GLenum format, GLenum type, void *out)
{
    if (type != GL_UNSIGNED_BYTE || !g.up)
        return;
    uint32_t *px = malloc((size_t)g.w * g.h * 4);
    if (v3dgl_read_last_frame(px))
        memset(px, 0, (size_t)g.w * g.h * 4);
    int bpp = format == GL_RGB ? 3 : 4;
    uint8_t *o = out;
    for (int r = 0; r < h; r++)
        for (int c = 0; c < w; c++) {
            int sx = x + c, sy = g.h - 1 - (y + r);
            uint32_t p = sx >= 0 && sx < g.w && sy >= 0 && sy < g.h ? px[sy * g.w + sx] : 0;
            uint8_t *d = o + ((size_t)r * w + c) * bpp;
            d[0] = p >> 16; d[1] = p >> 8; d[2] = p;
            if (bpp == 4) d[3] = p >> 24;
        }
    free(px);
}

void v3dgl_get_stats(struct v3dgl_stats *s) { *s = g.stats; }

/* ---------------------------------------------------------------- init */

/* The first job after the binner last saw the other kind of shader state
 * (NV vs GL mode, possibly in an earlier process) loses its primitives.
 * Absorb that with one throwaway frame holding a one-pixel triangle. */
static void warm_up(void)
{
    static const float tri[9] = { -1, -1, 0, -0.99f, -1, 0, -1, -0.99f, 0 };
    struct array save_va = g.va;
    int save_vp[4];
    memcpy(save_vp, g.vp, sizeof(save_vp));
    g.va = (struct array){ 1, 3, GL_FLOAT, 0, tri };
    g.vp[0] = 0; g.vp[1] = 0; g.vp[2] = g.w; g.vp[3] = g.h;
    draw(GL_TRIANGLES, 3, NULL, 0, 0);
    v3dgl_swap();
    frame_finish(&g.fr);
    g.va = save_va;
    memcpy(g.vp, save_vp, sizeof(save_vp));
    memset(&g.stats, 0, sizeof(g.stats));
}

int v3dgl_init(int width, int height)
{
    if (g.up)
        return 0;
    memset(&g, 0, sizeof(g));
    if (v3d_open(&g.v))
        return -1;
    struct frame_opts o = frame_default_opts;
    o.cl_size = 512u << 10;
    o.tile_alloc_size = 4u << 20;
    o.overspill_size = 2u << 20;
    o.fb_per_slot = 1;
    o.deferred = !getenv("V3DGL_NO_DEFER");
    if (frame_init_opts(&g.fr, &g.v, width, height, &o))
        return -1;
    g.w = width;
    g.h = height;
    g.fr.before_render = before_render;
    /* all fragment shader variants in one buffer */
    uint32_t total = 0;
    for (int i = 0; i < FS_VARIANTS; i++)
        total += (fs_fixed[i].size + 15) & ~15u;
    total += (sizeof(cs_fixed) + 15) & ~15u;
    for (int i = 0; i < 9; i++)
        total += (vs_fixed[i].size + 15) & ~15u;
    if (v3d_bo_alloc(&g.v, &g.code, total, 4096))
        return -1;
    uint32_t off = 0;
    v3d_bo_write(&g.code, off, cs_fixed, sizeof(cs_fixed));
    g.cs_addr = g.code.bus + off;
    off += (sizeof(cs_fixed) + 15) & ~15u;
    for (int i = 0; i < 9; i++) {
        if (!vs_fixed[i].code)
            continue;
        v3d_bo_write(&g.code, off, vs_fixed[i].code, vs_fixed[i].size);
        g.vs_addr[i] = g.code.bus + off;
        off += (vs_fixed[i].size + 15) & ~15u;
    }
    for (int i = 0; i < FS_VARIANTS; i++) {
        if (!fs_fixed[i].code)
            continue;
        v3d_bo_write(&g.code, off, fs_fixed[i].code, fs_fixed[i].size);
        g.fs_addr[i] = g.code.bus + off;
        off += (fs_fixed[i].size + 15) & ~15u;
    }
    for (int i = 0; i < FRAME_SLOTS; i++)
        if (v3d_bo_alloc(&g.v, &g.vbo[i], VBUF_SIZE, 4096) ||
            v3d_bo_alloc(&g.v, &g.sbo[i], SBUF_SIZE, 4096) ||
            v3d_bo_alloc(&g.v, &g.ibo[i], IBUF_SIZE, 4096))
            return -1;
    g.vstage = malloc(VBUF_SIZE);
    g.sstage = malloc(SBUF_SIZE);
    g.istage = malloc(IBUF_SIZE);
    mat_identity(&g.mv[0]);
    mat_identity(&g.proj[0]);
    g.matrix_mode = GL_MODELVIEW;
    g.blend_src = GL_ONE; g.blend_dst = GL_ZERO;
    g.depth_func = GL_LESS;
    g.depth_mask = 1;
    g.color_mask = 1;
    g.cull_mode = GL_BACK;
    g.atest_func = GL_ALWAYS;
    g.texenv[0] = g.texenv[1] = GL_MODULATE;
    g.dr_near = 0; g.dr_far = 1;
    g.vp[2] = width; g.vp[3] = height;
    g.sc[2] = width; g.sc[3] = height;
    g.color[0] = g.color[1] = g.color[2] = g.color[3] = 1;
    g.unpack_align = 4;
    g.trace = getenv("V3DGL_TRACE") != NULL;
    g.no_early_z = getenv("V3DGL_NO_EARLY_Z") != NULL;
    g.cpu_verts = getenv("V3DGL_CPU_VERTS") != NULL;
    g.up = 1;
    warm_up();
    return 0;
}

void v3dgl_shutdown(void)
{
    if (!g.up)
        return;
    frame_finish(&g.fr);
    for (unsigned i = 0; i < g.ntex; i++) {
        free(g.tex[i].pix);
        if (g.tex[i].has_bo)
            v3d_bo_free(&g.v, &g.tex[i].bo);
    }
    for (unsigned i = 0; i < g.npool; i++)
        v3d_bo_free(&g.v, &g.pool[i].bo);
    for (int i = 0; i < FRAME_SLOTS; i++) {
        v3d_bo_free(&g.v, &g.vbo[i]);
        v3d_bo_free(&g.v, &g.sbo[i]);
        v3d_bo_free(&g.v, &g.ibo[i]);
    }
    v3d_bo_free(&g.v, &g.code);
    frame_fini(&g.fr);
    v3d_close(&g.v);
    free(g.tex); free(g.pool); free(g.vstage); free(g.sstage); free(g.istage);
    free(xf); free(xf_code); free(xf_slot);
    xf = NULL; xf_code = NULL; xf_slot = NULL; xf_cap = 0;
    memset(&g, 0, sizeof(g));
}

/* ---------------------------------------------------------------- proc lookup */

#define P(fn) { #fn, (void *)fn }
static const struct { const char *name; void *fn; } procs[] = {
    P(glActiveTexture), P(glClientActiveTexture),
    { "glActiveTextureARB", (void *)glActiveTexture },
    { "glClientActiveTextureARB", (void *)glClientActiveTexture },
    P(glAlphaFunc), P(glBindTexture), P(glBlendFunc), P(glClear), P(glClearColor),
    P(glClearStencil), P(glColor4f), P(glColor4ub), P(glColorMask), P(glColorPointer),
    P(glCullFace), P(glDeleteTextures), P(glDepthFunc), P(glDepthMask), P(glDepthRange),
    P(glDisable), P(glDisableClientState), P(glDrawArrays), P(glDrawBuffer), P(glDrawElements),
    P(glEnable), P(glEnableClientState), P(glFinish), P(glFrustum), P(glGetFloatv),
    P(glGetString), P(glHint), P(glLoadIdentity), P(glLoadMatrixf), P(glMatrixMode),
    P(glOrtho), P(glPixelStorei), P(glPointSize), P(glPolygonMode), P(glPolygonOffset),
    P(glPopMatrix), P(glPushMatrix), P(glReadPixels), P(glRotatef), P(glScalef),
    P(glScissor), P(glShadeModel), P(glStencilFunc), P(glStencilMask), P(glStencilOp),
    P(glTexCoordPointer), P(glTexEnvi), P(glTexImage2D), P(glTexParameteri),
    P(glTexSubImage2D), P(glTranslatef), P(glVertexPointer), P(glViewport),
};
#undef P

void *v3dgl_get_proc(const char *name)
{
    for (unsigned i = 0; i < sizeof(procs) / sizeof(procs[0]); i++)
        if (!strcmp(procs[i].name, name))
            return procs[i].fn;
    return NULL;
}
