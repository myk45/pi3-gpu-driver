/* The same gears scene on the stock Mesa vc4 driver, for comparison.
 *
 * OpenGL ES 2 through EGL on a GBM device (the kernel vc4 driver), drawing
 * into an off-screen 640x480 RGBA8 + 24-bit depth framebuffer: no window
 * system and no compositor, the same work as apps/gears.c. The shaders are
 * es2gears' GLSL (mesa-demos 8.4.0), comments removed. Same 280 glDrawArrays(GL_TRIANGLE_STRIP) per
 * frame, depth test, back-face culling.
 *
 * usage: mesa_gears [-s WxH] [-t seconds] [--finish] [-o out.ppm]
 *   --finish  glFinish() after every frame (synchronous, like apps/gears.c)
 *
 * The GLSL shaders and scene are from es2gears.c (Mesa demos), Copyright (C)
 * 1999-2001 Brian Paul, MIT licence: see THIRD_PARTY_NOTICES.md.
 */
#define GL_GLEXT_PROTOTYPES
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES2/gl2.h>
#include <GLES2/gl2ext.h>
#include <fcntl.h>
#include <gbm.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>

#include "gears_scene.h"

static const char *vs_src =
    "attribute vec3 position;\n"
    "attribute vec3 normal;\n"
    "uniform mat4 ModelViewProjectionMatrix;\n"
    "uniform mat4 NormalMatrix;\n"
    "uniform vec4 LightSourcePosition;\n"
    "uniform vec4 MaterialColor;\n"
    "varying vec4 Color;\n"
    "void main(void)\n"
    "{\n"
    "    vec3 N = normalize(vec3(NormalMatrix * vec4(normal, 1.0)));\n"
    "    vec3 L = normalize(LightSourcePosition.xyz);\n"
    "    float diffuse = max(dot(N, L), 0.0);\n"
    "    Color = diffuse * MaterialColor;\n"
    "    gl_Position = ModelViewProjectionMatrix * vec4(position, 1.0);\n"
    "}";
static const char *fs_src =
    "precision mediump float;\n"
    "varying vec4 Color;\n"
    "void main(void)\n"
    "{\n"
    "    gl_FragColor = Color;\n"
    "}";

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static GLuint shader(GLenum type, const char *src)
{
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, NULL);
    glCompileShader(s);
    GLint ok;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetShaderInfoLog(s, sizeof(log), NULL, log);
        fprintf(stderr, "shader: %s\n", log);
        exit(1);
    }
    return s;
}

/* NormalMatrix = transpose(inverse(MV)); MV is a rotation + translation, so
 * that is [R 0; -(R^T t)^T 1]. */
static void normal_matrix(const float *mv, float *n)
{
    mat_identity(n);
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            n[c * 4 + r] = mv[c * 4 + r];
    for (int c = 0; c < 3; c++) {
        float d = 0;
        for (int r = 0; r < 3; r++)
            d += mv[c * 4 + r] * mv[12 + r];
        n[c * 4 + 3] = -d;
    }
    n[12] = n[13] = n[14] = 0;
}

int main(int argc, char **argv)
{
    int width = 640, height = 480, finish = 0;
    double seconds = 20;
    const char *out = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-s") && i + 1 < argc)
            sscanf(argv[++i], "%dx%d", &width, &height);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc)
            seconds = atof(argv[++i]);
        else if (!strcmp(argv[i], "--finish"))
            finish = 1;
        else if (!strcmp(argv[i], "-o") && i + 1 < argc)
            out = argv[++i];
    }

    int fd = open("/dev/dri/renderD128", O_RDWR);
    if (fd < 0) {
        perror("open /dev/dri/renderD128");
        return 1;
    }
    struct gbm_device *gbm = gbm_create_device(fd);
    EGLDisplay dpy = eglGetPlatformDisplay(EGL_PLATFORM_GBM_KHR, gbm, NULL);
    EGLint major, minor;
    if (!eglInitialize(dpy, &major, &minor)) {
        fprintf(stderr, "eglInitialize failed\n");
        return 1;
    }
    eglBindAPI(EGL_OPENGL_ES_API);
    static const EGLint ctx_attr[] = { EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE };
    EGLContext ctx = eglCreateContext(dpy, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, ctx_attr);
    if (!ctx || !eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)) {
        fprintf(stderr, "surfaceless context failed\n");
        return 1;
    }
    printf("mesa_gears: %s / %s, %dx%d, %s\n", glGetString(GL_RENDERER),
           glGetString(GL_VERSION), width, height,
           finish ? "glFinish every frame" : "pipelined");

    GLuint fbo, rb[2];
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glGenRenderbuffers(2, rb);
    glBindRenderbuffer(GL_RENDERBUFFER, rb[0]);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8_OES, width, height);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb[0]);
    glBindRenderbuffer(GL_RENDERBUFFER, rb[1]);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24_OES, width, height);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rb[1]);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        fprintf(stderr, "framebuffer incomplete\n");
        return 1;
    }
    glViewport(0, 0, width, height);

    GLuint prog = glCreateProgram();
    glAttachShader(prog, shader(GL_VERTEX_SHADER, vs_src));
    glAttachShader(prog, shader(GL_FRAGMENT_SHADER, fs_src));
    glBindAttribLocation(prog, 0, "position");
    glBindAttribLocation(prog, 1, "normal");
    glLinkProgram(prog);
    glUseProgram(prog);
    GLint u_mvp = glGetUniformLocation(prog, "ModelViewProjectionMatrix");
    GLint u_nm = glGetUniformLocation(prog, "NormalMatrix");
    GLint u_light = glGetUniformLocation(prog, "LightSourcePosition");
    GLint u_color = glGetUniformLocation(prog, "MaterialColor");
    static const GLfloat light[4] = { 5.0, 5.0, 10.0, 1.0 };
    glUniform4fv(u_light, 1, light);

    struct gear gears[3];
    make_gears(gears);
    GLuint vbo[3];
    glGenBuffers(3, vbo);
    for (int i = 0; i < 3; i++) {
        glBindBuffer(GL_ARRAY_BUFFER, vbo[i]);
        glBufferData(GL_ARRAY_BUFFER, gears[i].nverts * 24, gears[i].verts, GL_STATIC_DRAW);
    }
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glEnable(GL_CULL_FACE);
    glEnable(GL_DEPTH_TEST);
    glClearColor(0, 0, 0, 0);

    double t0 = now(), tw = t0, last = t0, angle = 0;
    int frames = 0, wframes = 0;
    for (;;) {
        double t = now();
        angle += 70.0 * (t - last);
        last = t;
        float mv[3][16], mvp[3][16];
        scene_matrices(angle, width, height, mv, mvp);

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        for (int i = 0; i < 3; i++) {
            float nm[16];
            normal_matrix(mv[i], nm);
            glUniformMatrix4fv(u_mvp, 1, GL_FALSE, mvp[i]);
            glUniformMatrix4fv(u_nm, 1, GL_FALSE, nm);
            glUniform4fv(u_color, 1, gear_colors[i]);
            glBindBuffer(GL_ARRAY_BUFFER, vbo[i]);
            glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 24, (void *)0);
            glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 24, (void *)12);
            for (int s = 0; s < gears[i].nstrips; s++)
                glDrawArrays(GL_TRIANGLE_STRIP, gears[i].strips[s].first,
                             gears[i].strips[s].count);
        }
        /* End the frame: Mesa's vc4 submits a frame's job on flush. */
        if (finish)
            glFinish();
        else
            glFlush();
        frames++;
        wframes++;
        t = now();
        if (t - tw >= 5.0) {
            printf("%d frames in %.1f seconds = %.3f FPS\n", wframes, t - tw, wframes / (t - tw));
            fflush(stdout);
            tw = t;
            wframes = 0;
        }
        if (t - t0 >= seconds)
            break;
    }
    glFinish();
    double total = now() - t0;
    printf("total: %d frames in %.2f s = %.1f FPS\n", frames, total, frames / total);

    if (out) {
        unsigned char *px = malloc(width * height * 4);
        glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, px);
        FILE *f = fopen(out, "wb");
        fprintf(f, "P6\n%d %d\n255\n", width, height);
        for (int y = height - 1; y >= 0; y--)
            for (int x = 0; x < width; x++)
                fwrite(px + (y * width + x) * 4, 1, 3, f);
        fclose(f);
    }
    return 0;
}
