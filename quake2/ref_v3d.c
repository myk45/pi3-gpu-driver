/* Window/context glue for building Yamagi Quake II's GL1 renderer on v3dgl.
 *
 * The GL1 renderer keeps its platform glue in gl1_sdl.c (create an SDL GL
 * context, swap buffers, look up GL entry points). This file provides the
 * same RI_* functions on top of this repo's GL layer instead, plus frame
 * streaming to a browser. quake2/build-ref.sh links it with the renderer's other
 * objects into ref_v3d.so; select it with +set vid_renderer v3d.
 *
 * Environment:
 *   V3D_STREAM=port      serve the game at http://<pi>:port/ (MJPEG + input)
 *   V3D_STREAM_FPS=n     stream frame rate cap (default 30)
 *   V3D_STREAM_Q=n       JPEG quality (default 75)
 *   V3DGL_STATS=1        print frame statistics every 5 seconds
 *   FRAMEDUMP=n1,n2,...  write those frames (counting from 0) as
 *   FRAMEDUMP_DIR=dir    dir/frame_<n>.ppm, like quake2/framedump.c does for
 *                        OpenGL renderers
 */
#include "header/local.h"
#include <SDL2/SDL.h>
#include <stdlib.h>

#include "v3dgl.h"
#include "stream.h"

qboolean IsHighDPIaware = false;
static SDL_Window *window;
static int width, height, streaming;
static double stats_t0;
static unsigned stats_frames;

static long frame_no;

static int dump_wanted(long n)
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

/* frame n has finished once frame n+1 is submitted */
static void dump_frame(long n)
{
    uint32_t *px = malloc((size_t)width * height * 4);
    if (!px || v3dgl_read_last_frame(px)) {
        free(px);
        return;
    }
    char path[512];
    snprintf(path, sizeof(path), "%s/frame_%ld.ppm",
             getenv("FRAMEDUMP_DIR") ? getenv("FRAMEDUMP_DIR") : ".", n);
    FILE *f = fopen(path, "wb");
    if (f) {
        fprintf(f, "P6\n%d %d\n255\n", width, height);
        for (int i = 0; i < width * height; i++) {
            unsigned char rgb[3] = { px[i] >> 16, px[i] >> 8, px[i] };
            fwrite(rgb, 1, 3, f);
        }
        fclose(f);
    }
    free(px);
}

static double now_s(void) { return SDL_GetPerformanceCounter() / (double)SDL_GetPerformanceFrequency(); }

static void push_input(void)
{
    struct stream_event ev[64];
    int n;
    while ((n = stream_poll_input(ev, 64)) > 0)
        for (int i = 0; i < n; i++) {
            SDL_Event e;
            memset(&e, 0, sizeof(e));
            switch (ev[i].type) {
            case 'k':
                e.type = ev[i].a ? SDL_KEYDOWN : SDL_KEYUP;
                e.key.state = ev[i].a ? SDL_PRESSED : SDL_RELEASED;
                e.key.keysym.sym = ev[i].b;
                e.key.keysym.scancode = SDL_GetScancodeFromKey(ev[i].b);
                e.key.windowID = SDL_GetWindowID(window);
                break;
            case 't':
                e.type = SDL_TEXTINPUT;
                e.text.text[0] = (char)ev[i].a;
                e.text.windowID = SDL_GetWindowID(window);
                break;
            case 'm':
                e.type = SDL_MOUSEMOTION;
                e.motion.xrel = ev[i].a;
                e.motion.yrel = ev[i].b;
                e.motion.windowID = SDL_GetWindowID(window);
                break;
            case 'b':
                e.type = ev[i].a ? SDL_MOUSEBUTTONDOWN : SDL_MOUSEBUTTONUP;
                e.button.state = ev[i].a ? SDL_PRESSED : SDL_RELEASED;
                e.button.button = ev[i].b;
                e.button.windowID = SDL_GetWindowID(window);
                break;
            default:
                continue;
            }
            SDL_PushEvent(&e);
        }
}

void RI_EndFrame(void)
{
    R_ApplyGLBuffer();                 /* buffered 2D text */
    v3dgl_swap();
    if (frame_no > 0 && dump_wanted(frame_no - 1))
        dump_frame(frame_no - 1);
    frame_no++;
    if (streaming) {
        /* the encoder thread copies the frame out of GPU memory itself */
        if (stream_want_frame()) {
            long ticket = v3dgl_frame_ticket();
            if (ticket >= 0)
                stream_frame_fn(v3dgl_read_ticket, ticket);
        }
        push_input();
    }
    if (getenv("V3DGL_STATS") && *getenv("V3DGL_STATS")) {
        stats_frames++;
        double t = now_s();
        if (!stats_t0)
            stats_t0 = t;
        if (t - stats_t0 >= 2) {
            struct v3dgl_stats st;
            v3dgl_get_stats(&st);
            static struct v3dgl_stats prev;
            double nf = st.frames - prev.frames;
            if (nf > 0)
                R_Printf(PRINT_ALL, "v3dgl: %.1f fps | per frame: %.0f batches %.0f tris %.0f KB verts "
                         "%.1f uploads %.0f draws %.0f xf verts | us: draw %.0f upload %.0f copy %.0f submit %.0f (bin %.0f, "
                         "render wait %.0f) | textures %u KB\n",
                         stats_frames / (t - stats_t0), (st.batches - prev.batches) / nf,
                         (st.tris - prev.tris) / nf, (st.vbytes - prev.vbytes) / nf / 1024,
                         (st.uploads - prev.uploads) / nf, (st.draws - prev.draws) / nf,
                         (st.xf_verts - prev.xf_verts) / nf, (st.draw_us - prev.draw_us) / nf,
                         (st.upload_us - prev.upload_us) / nf, (st.copy_us - prev.copy_us) / nf,
                         (st.submit_us - prev.submit_us) / nf, (st.bin_us - prev.bin_us) / nf,
                         (st.wait_us - prev.wait_us) / nf, st.gpu_bytes >> 10);
            prev = st;
            stats_t0 = t;
            stats_frames = 0;
        }
    }
}

void *RI_GetProcAddress(const char *proc) { return v3dgl_get_proc(proc); }
qboolean RI_IsVSyncActive(void) { return false; }
void RI_SetVsync(void) {}
void RI_UpdateGamma(void) {}           /* no hardware gamma (as with Mesa here) */

int RI_PrepareForWindow(void)
{
    gl_state.stencil = false;          /* no stencil buffer: stencil shadows off */
    return 0;                          /* a plain window: no SDL GL context */
}

int RI_InitContext(void *win)
{
    if (!win) {
        Com_Error(ERR_FATAL, "%s must not be called with NULL argument!", __func__);
        return false;
    }
    window = win;
    SDL_GetWindowSize(window, &width, &height);
    if (v3dgl_init(width, height)) {
        R_Printf(PRINT_ALL, "%s: v3dgl_init(%d, %d) failed (run as root, V3D powered?)\n",
                 __func__, width, height);
        window = NULL;
        return false;
    }
    gl_config.major_version = 1;
    gl_config.minor_version = 4;
    vid_gamma->modified = true;
    SDL_SetWindowTitle(window, "Yamagi Quake II - v3dgl (pi3-gpu-driver)");

    const char *port = getenv("V3D_STREAM");
    if (port && *port && !streaming) {
        int fps = getenv("V3D_STREAM_FPS") ? atoi(getenv("V3D_STREAM_FPS")) : 30;
        int q = getenv("V3D_STREAM_Q") ? atoi(getenv("V3D_STREAM_Q")) : 75;
        streaming = !stream_start(atoi(port), width, height, fps, q);
    }
    return true;
}

void RI_GetDrawableSize(int *w, int *h)
{
    SDL_GetWindowSize(window, w, h);
}

void RI_ShutdownContext(void)
{
    if (streaming) {
        stream_stop();
        streaming = 0;
    }
    v3dgl_shutdown();
    window = NULL;
}

int RI_GetSDLVersion(void)
{
    SDL_version ver;
    SDL_VERSION(&ver);
    return ver.major;
}
