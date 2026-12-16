/* Control list builder for the V3D control list executor (CLE).
 *
 * Record ids and layouts: Reference Guide Section 9, Table 38. Records are
 * byte packed and little endian, so lists are built in ordinary memory and
 * then copied into a GPU buffer. */
#ifndef CL_H
#define CL_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    CL_HALT = 0,
    CL_NOP = 1,
    CL_FLUSH = 4,
    CL_FLUSH_ALL_STATE = 5,
    CL_START_TILE_BINNING = 6,
    CL_INCREMENT_SEMAPHORE = 7,
    CL_WAIT_ON_SEMAPHORE = 8,
    CL_BRANCH = 16,
    CL_BRANCH_TO_SUBLIST = 17,
    CL_RETURN_FROM_SUBLIST = 18,
    CL_STORE_MS_TILE_BUFFER = 24,
    CL_STORE_MS_TILE_BUFFER_AND_EOF = 25,
    CL_STORE_FULL_RES_TILE_BUFFER = 26,
    CL_LOAD_FULL_RES_TILE_BUFFER = 27,
    CL_STORE_TILE_BUFFER_GENERAL = 28,
    CL_LOAD_TILE_BUFFER_GENERAL = 29,
    CL_INDEXED_PRIMITIVE_LIST = 32,
    CL_VERTEX_ARRAY_PRIMITIVES = 33,
    CL_PRIMITIVE_LIST_FORMAT = 56,
    CL_GL_SHADER_STATE = 64,
    CL_NV_SHADER_STATE = 65,
    CL_VG_SHADER_STATE = 66,
    CL_CONFIGURATION_BITS = 96,
    CL_FLAT_SHADE_FLAGS = 97,
    CL_POINT_SIZE = 98,
    CL_LINE_WIDTH = 99,
    CL_RHT_X_BOUNDARY = 100,
    CL_DEPTH_OFFSET = 101,
    CL_CLIP_WINDOW = 102,
    CL_VIEWPORT_OFFSET = 103,
    CL_Z_CLIPPING = 104,
    CL_CLIPPER_XY_SCALING = 105,
    CL_CLIPPER_Z_SCALING = 106,
    CL_TILE_BINNING_MODE_CONFIG = 112,
    CL_TILE_RENDERING_MODE_CONFIG = 113,
    CL_CLEAR_COLORS = 114,
    CL_TILE_COORDINATES = 115,
};

/* Primitive modes (Indexed Primitive List / Vertex Array Primitives). */
enum { PRIM_POINTS, PRIM_LINES, PRIM_LINE_LOOP, PRIM_LINE_STRIP,
       PRIM_TRIANGLES, PRIM_TRIANGLE_STRIP, PRIM_TRIANGLE_FAN };

/* Configuration Bits (id 96), 24 bits. */
#define CFG_ENABLE_FORWARD_FACING   (1u << 0)
#define CFG_ENABLE_REVERSE_FACING   (1u << 1)
#define CFG_CLOCKWISE               (1u << 2)
#define CFG_DEPTH_FUNC(f)           ((uint32_t)(f) << 12)
#define CFG_Z_UPDATES               (1u << 15)
#define CFG_EARLY_Z                 (1u << 16)
#define CFG_EARLY_Z_UPDATES         (1u << 17)
enum { DEPTH_NEVER, DEPTH_LT, DEPTH_EQ, DEPTH_LE, DEPTH_GT, DEPTH_NE,
       DEPTH_GE, DEPTH_ALWAYS };

/* Tile Rendering Mode Configuration (id 113) flag bits (bits 64..79). */
#define RENDER_FMT_BGR565_DITHER    (0u << 2)
#define RENDER_FMT_RGBA8888         (1u << 2)
#define RENDER_FMT_BGR565           (2u << 2)
#define RENDER_MEM_LINEAR           (0u << 6)
#define RENDER_MEM_TFORMAT          (1u << 6)
#define RENDER_EARLY_Z_DISABLE      (1u << 11)

/* Tile Binning Mode Configuration (id 112) flag byte (bits 112..119). */
#define BIN_AUTO_INIT_TSDA          (1u << 2)
#define BIN_INITIAL_BLOCK_32        (0u << 3)
#define BIN_BLOCK_32                (0u << 5)

struct cl {
    uint8_t *data;
    uint32_t len, cap;
};

static inline void cl_init(struct cl *c, uint32_t cap)
{
    c->data = malloc(cap);
    c->len = 0;
    c->cap = cap;
}

static inline void cl_free(struct cl *c)
{
    free(c->data);
    c->data = NULL;
}

static inline void cl_reset(struct cl *c) { c->len = 0; }

static inline void cl_u8(struct cl *c, uint8_t v)
{
    if (c->len + 1 > c->cap) {
        c->cap *= 2;
        c->data = realloc(c->data, c->cap);
    }
    c->data[c->len++] = v;
}

static inline void cl_u16(struct cl *c, uint16_t v) { cl_u8(c, v); cl_u8(c, v >> 8); }
static inline void cl_u32(struct cl *c, uint32_t v) { cl_u16(c, v); cl_u16(c, v >> 16); }
static inline void cl_f32(struct cl *c, float f)
{
    uint32_t v;
    memcpy(&v, &f, 4);
    cl_u32(c, v);
}

/* ---- records ---- */

static inline void cl_tile_binning_mode_config(struct cl *c, uint32_t tile_alloc,
        uint32_t tile_alloc_size, uint32_t tsda, uint8_t w_tiles, uint8_t h_tiles,
        uint8_t flags)
{
    cl_u8(c, CL_TILE_BINNING_MODE_CONFIG);
    cl_u32(c, tile_alloc);
    cl_u32(c, tile_alloc_size);
    cl_u32(c, tsda);
    cl_u8(c, w_tiles);
    cl_u8(c, h_tiles);
    cl_u8(c, flags);
}

static inline void cl_tile_rendering_mode_config(struct cl *c, uint32_t fb,
        uint16_t width, uint16_t height, uint16_t flags)
{
    cl_u8(c, CL_TILE_RENDERING_MODE_CONFIG);
    cl_u32(c, fb);
    cl_u16(c, width);
    cl_u16(c, height);
    cl_u16(c, flags);
}

static inline void cl_clear_colors(struct cl *c, uint32_t rgba, uint32_t z24,
                                   uint8_t vgmask, uint8_t stencil)
{
    cl_u8(c, CL_CLEAR_COLORS);
    cl_u32(c, rgba);
    cl_u32(c, rgba);
    cl_u32(c, (z24 & 0xffffff) | (uint32_t)vgmask << 24);
    cl_u8(c, stencil);
}

static inline void cl_tile_coordinates(struct cl *c, uint8_t col, uint8_t row)
{
    cl_u8(c, CL_TILE_COORDINATES);
    cl_u8(c, col);
    cl_u8(c, row);
}

/* Store Tile Buffer General with buffer = none: a "dummy" store. */
static inline void cl_store_tile_buffer_general(struct cl *c, uint16_t flags16,
                                                uint32_t addr_and_flags)
{
    cl_u8(c, CL_STORE_TILE_BUFFER_GENERAL);
    cl_u16(c, flags16);
    cl_u32(c, addr_and_flags);
}

static inline void cl_branch_to_sublist(struct cl *c, uint32_t addr)
{
    cl_u8(c, CL_BRANCH_TO_SUBLIST);
    cl_u32(c, addr);
}

static inline void cl_store_ms(struct cl *c, int last)
{
    cl_u8(c, last ? CL_STORE_MS_TILE_BUFFER_AND_EOF : CL_STORE_MS_TILE_BUFFER);
}

static inline void cl_clip_window(struct cl *c, uint16_t left, uint16_t bottom,
                                  uint16_t width, uint16_t height)
{
    cl_u8(c, CL_CLIP_WINDOW);
    cl_u16(c, left);
    cl_u16(c, bottom);
    cl_u16(c, width);
    cl_u16(c, height);
}

static inline void cl_configuration_bits(struct cl *c, uint32_t bits)
{
    cl_u8(c, CL_CONFIGURATION_BITS);
    cl_u8(c, bits);
    cl_u8(c, bits >> 8);
    cl_u8(c, bits >> 16);
}

/* Centre in 1/16 pixel units (the hardware adds it to XS/YS, which are 12.4). */
static inline void cl_viewport_offset(struct cl *c, int16_t x16, int16_t y16)
{
    cl_u8(c, CL_VIEWPORT_OFFSET);
    cl_u16(c, (uint16_t)x16);
    cl_u16(c, (uint16_t)y16);
}

static inline void cl_clipper_xy_scaling(struct cl *c, float half_w16, float half_h16)
{
    cl_u8(c, CL_CLIPPER_XY_SCALING);
    cl_f32(c, half_w16);
    cl_f32(c, half_h16);
}

static inline void cl_clipper_z_scaling(struct cl *c, float scale, float offset)
{
    cl_u8(c, CL_CLIPPER_Z_SCALING);
    cl_f32(c, scale);
    cl_f32(c, offset);
}

static inline void cl_z_clipping(struct cl *c, float zmin, float zmax)
{
    cl_u8(c, CL_Z_CLIPPING);
    cl_f32(c, zmin);
    cl_f32(c, zmax);
}

static inline void cl_flat_shade_flags(struct cl *c, uint32_t flags)
{
    cl_u8(c, CL_FLAT_SHADE_FLAGS);
    cl_u32(c, flags);
}

static inline void cl_nv_shader_state(struct cl *c, uint32_t record)
{
    cl_u8(c, CL_NV_SHADER_STATE);
    cl_u32(c, record);
}

/* nattr: number of attribute arrays (1..8; 8 is encoded as 0). */
static inline void cl_gl_shader_state(struct cl *c, uint32_t record, unsigned nattr)
{
    cl_u8(c, CL_GL_SHADER_STATE);
    cl_u32(c, record | (nattr & 7));
}

static inline void cl_vertex_array_primitives(struct cl *c, uint8_t mode,
                                              uint32_t count, uint32_t first)
{
    cl_u8(c, CL_VERTEX_ARRAY_PRIMITIVES);
    cl_u8(c, mode);
    cl_u32(c, count);
    cl_u32(c, first);
}

static inline void cl_indexed_primitive_list(struct cl *c, uint8_t mode,
        int index16, uint32_t count, uint32_t indices, uint32_t max_index)
{
    cl_u8(c, CL_INDEXED_PRIMITIVE_LIST);
    cl_u8(c, mode | (index16 ? 0x10 : 0));
    cl_u32(c, count);
    cl_u32(c, indices);
    cl_u32(c, max_index);
}

#endif
