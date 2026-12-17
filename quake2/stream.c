/* MJPEG-over-HTTP streamer with input back-channel. See stream.h. */
#define _GNU_SOURCE
#include "stream.h"

#include <arpa/inet.h>
#include <errno.h>
#include <stdio.h>          /* before jpeglib.h, which uses FILE */
#include <jpeglib.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static const char page[] =
"<!DOCTYPE html><html><head><meta charset=utf-8><title>Quake II on pi3-gpu-driver</title>\n"
"<style>body{background:#111;color:#bbb;font:14px sans-serif;margin:0;text-align:center}\n"
"img{width:min(100vw,133vh);image-rendering:auto;display:block;margin:0 auto;cursor:crosshair}\n"
"p{margin:6px}</style></head><body>\n"
"<img id=v src=/stream>\n"
"<p>Click the picture to capture mouse and keyboard (Esc releases the mouse). "
"Rendered on the Pi's VideoCore IV by a from-scratch user-space driver.</p>\n"
"<script>\n"
"const S={Space:32,Enter:13,Escape:27,Tab:9,Backspace:8,Backquote:96,Minus:45,Equal:61,"
"BracketLeft:91,BracketRight:93,Backslash:92,Semicolon:59,Quote:39,Comma:44,Period:46,Slash:47,"
"Delete:127,ArrowRight:1073741903,ArrowLeft:1073741904,ArrowDown:1073741905,ArrowUp:1073741906,"
"Insert:1073741897,Home:1073741898,PageUp:1073741899,End:1073741901,PageDown:1073741902,"
"ControlLeft:1073742048,ShiftLeft:1073742049,AltLeft:1073742050,ControlRight:1073742052,"
"ShiftRight:1073742053,AltRight:1073742054};\n"
"for(let i=0;i<26;i++)S['Key'+String.fromCharCode(65+i)]=97+i;\n"
"for(let i=0;i<10;i++)S['Digit'+i]=48+i;\n"
"for(let i=1;i<=12;i++)S['F'+i]=1073741881+i;\n"
"let q=[],mx=0,my=0;const v=document.getElementById('v');\n"
"function key(e,d){const c=S[e.code];if(c===undefined)return;e.preventDefault();"
"if(d&&e.repeat)return;q.push('k,'+(d?1:0)+','+c);"
"if(d&&e.key.length==1)q.push('t,'+e.key.charCodeAt(0));}\n"
"addEventListener('keydown',e=>key(e,1));addEventListener('keyup',e=>key(e,0));\n"
"v.addEventListener('click',()=>v.requestPointerLock());\n"
"addEventListener('mousemove',e=>{if(document.pointerLockElement===v){mx+=e.movementX;my+=e.movementY;}});\n"
"addEventListener('mousedown',e=>{if(document.pointerLockElement===v)q.push('b,1,'+(e.button+1));});\n"
"addEventListener('mouseup',e=>{if(document.pointerLockElement===v)q.push('b,0,'+(e.button+1));});\n"
"addEventListener('contextmenu',e=>e.preventDefault());\n"
"let busy=false;setInterval(()=>{if(mx||my){q.push('m,'+mx+','+my);mx=my=0;}"
"if(!q.length||busy)return;const b=q.join(';');q=[];busy=true;"
"fetch('/input?e='+encodeURIComponent(b)).finally(()=>busy=false);},16);\n"
"</script></body></html>\n";

static struct {
    int listen_fd, port, w, h, quality;
    double interval;
    pthread_t accept_thr, enc_thr;
    pthread_mutex_t mu;
    pthread_cond_t frame_cv, enc_cv;
    int running, viewers;
    /* raw frame handed to the encoder, or a function to fetch it */
    uint32_t *raw;
    int (*fill)(long, uint32_t *);
    long fill_ctx;
    /* statistics */
    unsigned st_frames, st_dropped;
    double st_fill, st_encode, st_t0;
    int raw_ready, enc_busy;
    double last_frame;
    /* latest JPEG */
    uint8_t *jpg;
    unsigned long jpg_len;
    unsigned seq;
    /* input queue */
    struct stream_event in[1024];
    int in_head, in_tail;
} s;

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int send_all(int fd, const void *buf, size_t len)
{
    const char *p = buf;
    while (len) {
        ssize_t n = send(fd, p, len, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR)
                continue;
            return -1;
        }
        p += n;
        len -= n;
    }
    return 0;
}

static void *encoder(void *arg)
{
    (void)arg;
    uint8_t *row = malloc(s.w * 3);
    pthread_mutex_lock(&s.mu);
    while (s.running) {
        while (s.running && !s.raw_ready)
            pthread_cond_wait(&s.enc_cv, &s.mu);
        if (!s.running)
            break;
        s.raw_ready = 0;
        int (*fill)(long, uint32_t *) = s.fill;
        long fill_ctx = s.fill_ctx;
        s.fill = NULL;
        pthread_mutex_unlock(&s.mu);
        double t0 = now();
        if (fill && fill(fill_ctx, s.raw)) {
            pthread_mutex_lock(&s.mu);
            s.enc_busy = 0;                      /* frame went stale: drop it */
            s.st_dropped++;
            continue;
        }
        double t1 = now();

        struct jpeg_compress_struct c;
        struct jpeg_error_mgr err;
        c.err = jpeg_std_error(&err);
        jpeg_create_compress(&c);
        uint8_t *out = NULL;
        unsigned long out_len = 0;
        jpeg_mem_dest(&c, &out, &out_len);
        c.image_width = s.w;
        c.image_height = s.h;
#ifdef JCS_EXTENSIONS
        /* libjpeg-turbo reads the 0xAARRGGBB words (bytes B G R A) directly */
        c.input_components = 4;
        c.in_color_space = JCS_EXT_BGRX;
#else
        c.input_components = 3;
        c.in_color_space = JCS_RGB;
#endif
        jpeg_set_defaults(&c);
        jpeg_set_quality(&c, s.quality, TRUE);
        c.dct_method = JDCT_IFAST;
        jpeg_start_compress(&c, TRUE);
        for (int y = 0; y < s.h; y++) {
            const uint32_t *src = s.raw + (size_t)y * s.w;
#ifdef JCS_EXTENSIONS
            JSAMPROW r = (JSAMPROW)src;
#else
            for (int x = 0; x < s.w; x++) {
                row[3 * x] = src[x] >> 16;
                row[3 * x + 1] = src[x] >> 8;
                row[3 * x + 2] = src[x];
            }
            JSAMPROW r = row;
#endif
            jpeg_write_scanlines(&c, &r, 1);
        }
        jpeg_finish_compress(&c);
        jpeg_destroy_compress(&c);

        double t2 = now();
        pthread_mutex_lock(&s.mu);
        s.st_frames++;
        s.st_fill += t1 - t0;
        s.st_encode += t2 - t1;
        if (getenv("V3D_STREAM_STATS") && t2 - s.st_t0 >= 2) {
            if (s.st_t0)
                fprintf(stderr, "stream: %.1f fps sent, %u dropped, copy %.1f ms, encode %.1f ms, %lu KB/frame\n",
                        s.st_frames / (t2 - s.st_t0), s.st_dropped, 1e3 * s.st_fill / s.st_frames,
                        1e3 * s.st_encode / s.st_frames, out_len >> 10);
            s.st_t0 = t2;
            s.st_frames = s.st_dropped = 0;
            s.st_fill = s.st_encode = 0;
        }
        free(s.jpg);
        s.jpg = out;
        s.jpg_len = out_len;
        s.seq++;
        s.enc_busy = 0;
        pthread_cond_broadcast(&s.frame_cv);
    }
    pthread_mutex_unlock(&s.mu);
    free(row);
    return NULL;
}

static void push_event(char type, int a, int b)
{
    int next = (s.in_head + 1) % 1024;
    if (next == s.in_tail)
        return;                                  /* full: drop */
    s.in[s.in_head] = (struct stream_event){ type, a, b };
    s.in_head = next;
}

static void parse_input(char *q)
{
    /* q: url-encoded "e=..." */
    char *e = strstr(q, "e=");
    if (!e)
        return;
    e += 2;
    char dec[4096];
    int n = 0;
    for (char *p = e; *p && *p != '&' && *p != ' ' && n < (int)sizeof(dec) - 1; p++) {
        if (*p == '%' && p[1] && p[2]) {
            char hex[3] = { p[1], p[2], 0 };
            dec[n++] = (char)strtol(hex, NULL, 16);
            p += 2;
        } else {
            dec[n++] = *p;
        }
    }
    dec[n] = 0;
    pthread_mutex_lock(&s.mu);
    for (char *save, *tok = strtok_r(dec, ";", &save); tok; tok = strtok_r(NULL, ";", &save)) {
        char t;
        int a = 0, b = 0;
        if (sscanf(tok, "%c,%d,%d", &t, &a, &b) >= 2 && strchr("kmbt", t))
            push_event(t, a, b);
    }
    pthread_mutex_unlock(&s.mu);
}

static void serve_stream(int fd)
{
    static const char hdr[] =
        "HTTP/1.0 200 OK\r\nCache-Control: no-cache\r\nPragma: no-cache\r\n"
        "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n";
    if (send_all(fd, hdr, sizeof(hdr) - 1))
        return;
    pthread_mutex_lock(&s.mu);
    s.viewers++;
    unsigned seen = s.seq;
    uint8_t *buf = NULL;
    size_t cap = 0;
    while (s.running) {
        while (s.running && s.seq == seen)
            pthread_cond_wait(&s.frame_cv, &s.mu);
        if (!s.running)
            break;
        seen = s.seq;
        size_t len = s.jpg_len;
        if (len > cap) {
            cap = len;
            buf = realloc(buf, cap);
        }
        memcpy(buf, s.jpg, len);
        pthread_mutex_unlock(&s.mu);
        char part[128];
        int pn = snprintf(part, sizeof(part),
                          "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %zu\r\n\r\n", len);
        int bad = send_all(fd, part, pn) || send_all(fd, buf, len) || send_all(fd, "\r\n", 2);
        pthread_mutex_lock(&s.mu);
        if (bad)
            break;
    }
    s.viewers--;
    pthread_mutex_unlock(&s.mu);
    free(buf);
}

static void *client(void *arg)
{
    int fd = (int)(intptr_t)arg;
    char req[8192];
    int n = 0;
    while (n < (int)sizeof(req) - 1) {
        ssize_t r = recv(fd, req + n, sizeof(req) - 1 - n, 0);
        if (r <= 0)
            break;
        n += r;
        req[n] = 0;
        if (strstr(req, "\r\n\r\n"))
            break;
    }
    req[n] = 0;
    char method[8] = "", path[4096] = "";
    sscanf(req, "%7s %4095s", method, path);
    if (!strcmp(path, "/") || !strcmp(path, "/index.html")) {
        char hdr[160];
        int hn = snprintf(hdr, sizeof(hdr), "HTTP/1.0 200 OK\r\nContent-Type: text/html\r\n"
                          "Content-Length: %zu\r\n\r\n", sizeof(page) - 1);
        if (!send_all(fd, hdr, hn))
            send_all(fd, page, sizeof(page) - 1);
    } else if (!strcmp(path, "/stream")) {
        serve_stream(fd);
    } else if (!strcmp(path, "/shot.jpg")) {
        /* make sure a frame gets encoded, wait for it */
        pthread_mutex_lock(&s.mu);
        s.viewers++;
        unsigned seen = s.seq;
        struct timespec dl;
        clock_gettime(CLOCK_REALTIME, &dl);
        dl.tv_sec += 3;
        while (s.running && s.seq == seen)
            if (pthread_cond_timedwait(&s.frame_cv, &s.mu, &dl))
                break;
        s.viewers--;
        size_t len = s.jpg_len;
        uint8_t *buf = len ? malloc(len) : NULL;
        if (buf)
            memcpy(buf, s.jpg, len);
        pthread_mutex_unlock(&s.mu);
        char hdr[160];
        int hn = snprintf(hdr, sizeof(hdr), "HTTP/1.0 %s\r\nContent-Type: image/jpeg\r\n"
                          "Content-Length: %zu\r\n\r\n", buf ? "200 OK" : "503 No frame", len);
        if (!send_all(fd, hdr, hn) && buf)
            send_all(fd, buf, len);
        free(buf);
    } else if (!strncmp(path, "/input?", 7)) {
        parse_input(path + 7);
        static const char ok[] = "HTTP/1.0 204 No Content\r\n\r\n";
        send_all(fd, ok, sizeof(ok) - 1);
    } else {
        static const char nf[] = "HTTP/1.0 404 Not Found\r\nContent-Length: 0\r\n\r\n";
        send_all(fd, nf, sizeof(nf) - 1);
    }
    close(fd);
    return NULL;
}

static void *acceptor(void *arg)
{
    (void)arg;
    while (s.running) {
        int fd = accept(s.listen_fd, NULL, NULL);
        if (fd < 0) {
            if (errno == EINTR)
                continue;
            break;
        }
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        pthread_t t;
        pthread_attr_t at;
        pthread_attr_init(&at);
        pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&t, &at, client, (void *)(intptr_t)fd))
            close(fd);
        pthread_attr_destroy(&at);
    }
    return NULL;
}

int stream_start(int port, int width, int height, int fps, int quality)
{
    memset(&s, 0, sizeof(s));
    s.port = port;
    s.w = width;
    s.h = height;
    s.quality = quality;
    s.interval = fps > 0 ? 1.0 / fps : 0;
    s.raw = malloc((size_t)width * height * 4);
    pthread_mutex_init(&s.mu, NULL);
    pthread_cond_init(&s.frame_cv, NULL);
    pthread_cond_init(&s.enc_cv, NULL);
    s.listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(s.listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in a = { .sin_family = AF_INET, .sin_port = htons(port),
                             .sin_addr.s_addr = htonl(INADDR_ANY) };
    if (bind(s.listen_fd, (struct sockaddr *)&a, sizeof(a)) || listen(s.listen_fd, 16)) {
        perror("stream: bind/listen");
        close(s.listen_fd);
        return -1;
    }
    s.running = 1;
    pthread_create(&s.enc_thr, NULL, encoder, NULL);
    pthread_create(&s.accept_thr, NULL, acceptor, NULL);
    fprintf(stderr, "stream: http://<pi>:%d/  (%dx%d, up to %d fps, JPEG quality %d)\n",
            port, width, height, fps, quality);
    return 0;
}

int stream_want_frame(void)
{
    if (!s.running)
        return 0;
    pthread_mutex_lock(&s.mu);
    int want = s.viewers > 0 && !s.enc_busy && now() - s.last_frame >= s.interval;
    pthread_mutex_unlock(&s.mu);
    return want;
}

void stream_frame(const uint32_t *px)
{
    pthread_mutex_lock(&s.mu);
    if (!s.enc_busy) {
        memcpy(s.raw, px, (size_t)s.w * s.h * 4);
        s.enc_busy = 1;
        s.raw_ready = 1;
        s.last_frame = now();
        pthread_cond_signal(&s.enc_cv);
    }
    pthread_mutex_unlock(&s.mu);
}

void stream_frame_fn(int (*fill)(long ctx, uint32_t *dst), long ctx)
{
    pthread_mutex_lock(&s.mu);
    if (!s.enc_busy) {
        s.fill = fill;
        s.fill_ctx = ctx;
        s.enc_busy = 1;
        s.raw_ready = 1;
        s.last_frame = now();
        pthread_cond_signal(&s.enc_cv);
    }
    pthread_mutex_unlock(&s.mu);
}

int stream_poll_input(struct stream_event *ev, int max)
{
    if (!s.running)
        return 0;
    int n = 0;
    pthread_mutex_lock(&s.mu);
    while (n < max && s.in_tail != s.in_head) {
        ev[n++] = s.in[s.in_tail];
        s.in_tail = (s.in_tail + 1) % 1024;
    }
    pthread_mutex_unlock(&s.mu);
    return n;
}

void stream_stop(void)
{
    if (!s.running)
        return;
    pthread_mutex_lock(&s.mu);
    s.running = 0;
    pthread_cond_broadcast(&s.frame_cv);
    pthread_cond_broadcast(&s.enc_cv);
    pthread_mutex_unlock(&s.mu);
    shutdown(s.listen_fd, SHUT_RDWR);
    close(s.listen_fd);
    pthread_join(s.enc_thr, NULL);
    pthread_join(s.accept_thr, NULL);
}
