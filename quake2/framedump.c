/* Frame capture for comparing renderers: LD_PRELOAD this into quake2 running
 * an OpenGL renderer (e.g. Mesa's) and it writes the frames listed in
 * FRAMEDUMP="n1,n2,..." (counting buffer swaps from 0) to
 * FRAMEDUMP_DIR/frame_<n>.ppm. ref_v3d.so understands the same variables.
 *
 *   cc -O2 -shared -fPIC -o framedump.so quake2/framedump.c -ldl
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct SDL_Window SDL_Window;
#define GL_RGB 0x1907
#define GL_UNSIGNED_BYTE 0x1401
#define GL_PACK_ALIGNMENT 0x0D05

static int wanted(long n)
{
    const char *list = getenv("FRAMEDUMP");
    if (!list)
        return 0;
    for (const char *p = list; *p;) {
        char *end;
        long v = strtol(p, &end, 10);
        if (end == p)
            break;
        if (v == n)
            return 1;
        p = *end ? end + 1 : end;
    }
    return 0;
}

void SDL_GL_SwapWindow(SDL_Window *w)
{
    static long frame;
    static void (*real)(SDL_Window *);
    static void (*read_px)(int, int, int, int, unsigned, unsigned, void *);
    static void (*store)(unsigned, int);
    static void (*size)(SDL_Window *, int *, int *);
    if (!real) {
        real = (void (*)(SDL_Window *))dlsym(RTLD_NEXT, "SDL_GL_SwapWindow");
        void *gl = dlopen("libGL.so.1", RTLD_NOW | RTLD_GLOBAL);
        read_px = (void (*)(int, int, int, int, unsigned, unsigned, void *))dlsym(gl, "glReadPixels");
        store = (void (*)(unsigned, int))dlsym(gl, "glPixelStorei");
        size = (void (*)(SDL_Window *, int *, int *))dlsym(RTLD_DEFAULT, "SDL_GL_GetDrawableSize");
    }
    if (wanted(frame) && read_px && size) {
        int ww, hh;
        size(w, &ww, &hh);
        unsigned char *px = malloc((size_t)ww * hh * 3);
        store(GL_PACK_ALIGNMENT, 1);
        read_px(0, 0, ww, hh, GL_RGB, GL_UNSIGNED_BYTE, px);
        char path[512];
        snprintf(path, sizeof(path), "%s/frame_%ld.ppm", getenv("FRAMEDUMP_DIR") ? getenv("FRAMEDUMP_DIR") : ".", frame);
        FILE *f = fopen(path, "wb");
        if (f) {
            fprintf(f, "P6\n%d %d\n255\n", ww, hh);
            for (int y = hh - 1; y >= 0; y--)          /* GL rows are bottom-up */
                fwrite(px + (size_t)y * ww * 3, 1, (size_t)ww * 3, f);
            fclose(f);
        }
        free(px);
    }
    frame++;
    real(w);
}
