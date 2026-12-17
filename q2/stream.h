/* Minimal HTTP game streamer: frames out as MJPEG
 * (multipart/x-mixed-replace, which browsers show in a plain <img>), and
 * keyboard/mouse events back in from the page's JavaScript.
 *
 *   GET /          the player page
 *   GET /stream    MJPEG stream
 *   GET /shot.jpg  latest frame as one JPEG
 *   GET /input?e=  input events: k,<down>,<sdl keycode>  m,<dx>,<dy>
 *                  b,<down>,<button>  t,<char code>   separated by ';'
 */
#ifndef STREAM_H
#define STREAM_H
#include <stdint.h>

struct stream_event {
    char type;           /* 'k' key, 'm' mouse motion, 'b' button, 't' text */
    int a, b;
};

int  stream_start(int port, int width, int height, int fps, int quality);
/* Nonzero when a new frame should be handed over (a viewer is connected,
 * the encoder is idle and the frame interval has passed). */
int  stream_want_frame(void);
/* Hand over a frame of 0xAARRGGBB words, top row first (copied). */
void stream_frame(const uint32_t *px);
/* Or let the encoder thread fetch it: fill(ctx, dst) writes width*height
 * words and returns 0, or nonzero to drop the frame. */
void stream_frame_fn(int (*fill)(long ctx, uint32_t *dst), long ctx);
/* Pop queued input events; returns the number written. */
int  stream_poll_input(struct stream_event *ev, int max);
void stream_stop(void);

#endif
