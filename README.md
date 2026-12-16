# pi3-gpu-driver

A from-scratch user-space driver for the **Broadcom VideoCore IV 3D GPU
(V3D 2.1)** in the Raspberry Pi 3 Model B+, written directly against the
[VideoCore IV 3D Architecture Reference Guide](https://docs.broadcom.com/doc/12358545).

No Mesa, no libdrm and no kernel GPU submission path are used for
rendering. The driver maps the V3D registers with `/dev/mem`, gets GPU memory
from the firmware mailbox, builds its own binning and rendering control lists,
assembles its own QPU shader code with its own assembler, starts the hardware
and polls it for completion.

Goal: run **gears** on it and compare against the stock Mesa `vc4` driver.

## Baseline: stock Mesa driver (measured 2026-12-16)

Pi 3B+, Raspberry Pi OS trixie arm64, kernel 6.18, Mesa 26.2.8, V3D at its
default clock. Headless Weston (GL renderer on the real GPU) with the frame-rate
cap removed (`--refresh-rate=1000000`).

| Benchmark                     | Result           |
|-------------------------------|------------------|
| `es2gears_wayland`, 640×480   | **~400 FPS** (386.7, 398.4, 399.4, 399.8 over 5 s windows) |
| `glmark2-es2-wayland`, 800×600 | **score 276**   |

## Result: gears

![gears rendered by this driver](media/gears.png)

Same scene on both drivers (`apps/gears_scene.h`): es2gears geometry (3 gears,
280 triangle-strip draws, 800 triangles per frame), es2gears lighting maths,
depth test, back-face culling, 640×480. `scripts/bench.sh`, 20 s per run,
2026-12-16. The firmware boosted V3D to **300 MHz** under load in every run.

| Driver | Steady FPS | vs baseline |
|---|---|---|
| Mesa `es2gears_wayland` via headless Weston (baseline above) | ~400 | 1.0× |
| Mesa `apps/mesa_gears.c`, off-screen FBO, `glFinish` every frame | ~678 | 1.7× |
| Mesa `apps/mesa_gears.c`, off-screen FBO, `glFlush` (pipelined) | ~1,072 | 2.7× |
| This driver, `gears --sync` (bin → wait → render → wait) | ~1,674 | 4.2× |
| **This driver, `gears` (pipelined)** | **~1,785** | **4.5×** |

Pipelining: two frame slots, each with its own binning list, tile lists and
uniforms. Frame N+1 is binned while frame N renders, and the CPU prepares
frame N+2 meanwhile. The render pass is the bottleneck; about 370 µs of it
is writing the 1.2 MB colour buffer out to memory, a fixed cost. The
fragment shader is 11 instructions (`shaders/fs_gears.qasm`), down from 16,
by pairing each varying's add with the next varying's multiply and putting
the signals on existing instructions; output is bit-identical (`--angle`
freezes the scene for image comparisons).

Why it is faster, and what it gives up: the kernel path validates and
relocates every control list and shader (the price of letting unprivileged
processes share the GPU safely), and Mesa does generic GL state tracking for
each of the 280 draws. This driver skips all of that: it is one root process
writing straight to the hardware with no isolation or validation. The
comparison measures that overhead as much as the GPU work.

Caveat: the Pi's power supply reported under-voltage and throttling
(`get_throttled` 0x50005) during these runs. All three ran under the same
conditions, but absolute numbers should go up with a proper 5 V / 2.5 A supply.

## Licence

MIT, see [LICENSE](LICENSE). Parts derived from es2gears are under their
own MIT licence, see below.

## Credits

The gears scene and the GLSL shaders used for the Mesa comparison come from
Mesa demos' es2gears (MIT licence, Brian Paul, Kristian Høgsberg, Alexandros
Frantzis). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Hardware as reported by the driver

| | |
|---|---|
| IDENT0 | `V3D`, tech version 2 |
| Slices × QPUs | 3 × 4 = 12 QPUs |
| TMUs | 2 per slice |
| VPM | 12 KB |
| V3D clock | 250 MHz default, 300 MHz max |

## Result: compute (SGEMM)

`apps/sgemm.c` computes C = αAB + βC in single precision on all 12 QPUs.
It uses the size and FLOP formula of py-videocore's published record ("8
GFlops with sgemm"): 96×363 times 363×3072, α = β = 1, 12 jobs split 2 × 6,
GFLOPS = (2pqr + 3pr) / time. Time covers cache flush, job launch and
completion. Results are checked against a double-precision CPU reference
(max abs error 9e-4).

To compare like for like, `--pyvc FILE` runs py-videocore's own sgemm kernel
(the binary its assembler makes for `examples/sgemm.py`, MIT; not included
here) through the same launcher, with the same inputs, memory layout and
uniforms as its example script. Its own launcher, the firmware's
`execute_qpu` mailbox call, hangs the firmware on current Raspberry Pi OS
while the kernel's vc4 driver owns the GPU. 100 runs per row, alternated over
three rounds, V3D at 300 MHz, 2026-12-16:

| Kernel | Best | Median |
|---|---|---|
| py-videocore `examples/sgemm.py` | 9.2 GFLOPS | 9.0 GFLOPS |
| **This driver, `shaders/sgemm.qasm`** | **11.1 GFLOPS** | **11.0 GFLOPS** |
| CPU, naive single-thread loop (context) | 0.22 GFLOPS | |

py-videocore's published 8 GFLOPS predates the Pi 3 (Dec 2015), so it was
likely set on a Pi 2 with V3D at 250 MHz. Its kernel reaches 9.2 here.
Peak is 12 QPUs × 16 lanes × 2 flops per cycle ÷ 4 cycles per instruction =
28.8 GFLOPS at 300 MHz.

The kernel (`tools/gen_sgemm.py` generates it) keeps a 48×16 block of C in
the register files. Elements of A arrive as the uniform stream, so each one
costs no instruction to load. Rows of B come through the texture unit two
steps ahead. The inner step is 51 instructions for 48 multiply-adds (94% of
peak issue rate), so the remaining gap to 28.8 is memory bandwidth, not
instructions.

## Milestones

- [x] 1. Map registers, read V3D identity, allocate GPU memory
- [x] 2. QPU assembler + run a user program (compute) on all 12 QPUs
- [x] 3. Clear the screen through the tile renderer, read back a PNG
- [x] 4. One triangle (NV mode, fragment shader only)
- [x] 5. Vertex + coordinate shaders on the QPUs (GL mode), depth test
- [x] 6. Gears, FPS vs Mesa
- [x] 7. SGEMM compute benchmark vs py-videocore

## Layout

| Path | What |
|---|---|
| `src/mbox.*` | Firmware mailbox: GPU memory, clocks |
| `src/v3d.*`  | Register access, buffer objects, cache flushes |
| `tools/qpuasm.py` | QPU assembler (written from the guide's encoding tables) |
| `shaders/`   | QPU assembly sources |
| `src/cl.h`   | Control list records (binning + rendering) |
| `src/render.*` | Frame setup: tile binning, tile rendering, submission |
| `src/png.*`  | Dependency-free PNG writer for frame readback |
| `tests/`     | Milestone programs |
| `apps/gears.c` | gears on this driver |
| `apps/mesa_gears.c` | the same gears on stock Mesa (GLES2 + EGL/GBM, off-screen) |
| `apps/sgemm.c`, `tools/gen_sgemm.py` | SGEMM benchmark and its kernel generator |
| `scripts/bench.sh` | head-to-head benchmark |
| `scripts/v3d-hold-power.sh` | Keeps the V3D power island on (see below) |

## Running

```sh
make
sudo scripts/v3d-hold-power.sh   # once per boot
sudo build/ident          # milestone 1
sudo build/qpu_hello      # milestone 2
sudo build/clear          # milestone 3 -> clear.png
sudo build/triangle       # milestone 4 -> triangle.png
sudo build/gears -t 20 -o gears.png
scripts/bench.sh 20       # this driver vs Mesa
sudo build/sgemm -n 100   # SGEMM GFLOPS
```

The driver saves the kernel's interrupt mask, binner overspill block and VPM
split when it starts and restores them on exit, so Mesa keeps working
afterwards. Don't run it while another process is using the GPU.

### Why the kernel vc4 driver stays loaded

On the Pi 3 the V3D power island is switched by the kernel's
`bcm2835-power` domain driver; the firmware mailbox cannot turn it on
(the block reads `0xdeadbeef` when unpowered). The script keeps `vc4` bound and
pins its V3D device runtime-active, so the GPU stays powered. Nothing opens
`/dev/dri` while this driver runs, so the kernel never submits work; all GPU
programming is done here.
