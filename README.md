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

## Hardware as reported by the driver

| | |
|---|---|
| IDENT0 | `V3D`, tech version 2 |
| Slices × QPUs | 3 × 4 = 12 QPUs |
| TMUs | 2 per slice |
| VPM | 12 KB |
| V3D clock | 250 MHz default, 300 MHz max |

## Milestones

- [x] 1. Map registers, read V3D identity, allocate GPU memory
- [x] 2. QPU assembler + run a user program (compute) on all 12 QPUs
- [x] 3. Clear the screen through the tile renderer, read back a PNG
- [ ] 4. One triangle (NV mode, fragment shader only)
- [ ] 5. Vertex + coordinate shaders on the QPUs (GL mode), depth test
- [ ] 6. Gears, FPS vs Mesa

## Layout

| Path | What |
|---|---|
| `src/mbox.*` | Firmware mailbox: GPU memory, clocks |
| `src/v3d.*`  | Register access, buffer objects, cache flushes |
| `tools/qpuasm.py` | QPU assembler (written from the guide's encoding tables) |
| `shaders/`   | QPU assembly sources |
| `tests/`     | Milestone programs |
| `scripts/v3d-hold-power.sh` | Keeps the V3D power island on (see below) |

## Running

```sh
make
sudo scripts/v3d-hold-power.sh   # once per boot
sudo build/ident
```

### Why the kernel vc4 driver stays loaded

On the Pi 3 the V3D power island is switched by the kernel's
`bcm2835-power` domain driver; the firmware mailbox cannot turn it on
(the block reads `0xdeadbeef` when unpowered). The script keeps `vc4` bound and
pins its V3D device runtime-active, so the GPU stays powered. Nothing opens
`/dev/dri` while this driver runs, so the kernel never submits work; all GPU
programming is done here.
