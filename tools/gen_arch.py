#!/usr/bin/env python3
"""Generate the GPU architecture explainer from one layout:

  architecture/gpu-architecture.html   interactive, animated (open in a browser)
  media/gpu-architecture.gif           the same animation, for the README

Block diagram of the Raspberry Pi 3's VideoCore IV V3D (BCM2837), as
described in the Broadcom VideoCore IV 3D Architecture Reference Guide, with
the three ways this driver drives it: tile binning, tile rendering, and
compute (the SGEMM kernel). Needs Pillow for the GIF.
"""
import json
import math
import os
import sys

W, H = 1200, 780

# id: (x, y, w, h, title, subtitle, category)
BLOCKS = {
    'cpu':   (30, 20, 330, 72, 'ARM Cortex-A53 CPU', 'this driver, a user-space process', 'host'),
    'mmio':  (400, 20, 330, 72, 'V3D registers (MMIO)', '0x3FC00000 via /dev/mem', 'host'),
    'fw':    (770, 20, 400, 72, 'VideoCore firmware (mailbox)', 'GPU memory allocation, clocks', 'host'),

    'cle':   (40, 150, 200, 72, 'Control List Executor', 'thread 0: bin, thread 1: render', 'control'),
    'ptb':   (260, 150, 200, 72, 'Primitive Tile Binner', 'clips, sorts triangles into tiles', 'geometry'),
    'pse':   (480, 150, 190, 72, 'Primitive Setup', 'edge equations, varyings', 'geometry'),
    'fep':   (690, 150, 220, 72, 'Front-End Pipe', 'rasteriser + early Z', 'pixel'),
    'tlb':   (930, 150, 230, 72, 'Tile Buffer (TLB)', '64x64 px colour + Z on chip', 'pixel'),

    'sched': (40, 245, 200, 62, 'QPU Scheduler', 'starts shader programs', 'control'),
    'vpm':   (260, 245, 300, 62, 'VPM 12 KB + DMA', 'vertex memory; VCD, VDR, VDW', 'memory'),
    'sema':  (580, 245, 160, 62, 'Semaphores', '16 counters + mutex', 'control'),
    'l2':    (760, 245, 400, 62, 'L2 cache (128 KB)', 'shared by all slices; AXI bus to SDRAM', 'cache'),

    'sdram': (20, 690, 1160, 70, 'SDRAM (1 GB, shared with the CPU)',
              'control lists, shader code, uniforms, vertices, tile lists, textures, framebuffer', 'memory'),
}

SLICE_X = [40, 425, 810]
SLICE_W = 355
for s, sx in enumerate(SLICE_X):
    for q in range(4):
        BLOCKS[f's{s}q{q}'] = (sx + 12 + q * 85, 355, 78, 62, f'QPU {s * 4 + q}', 'shader core', 'qpu')
    for c, (name, sub) in enumerate([('QIC', 'instructions'), ('QUC', 'uniforms'),
                                     ('SFU', 'math unit'), ('VRI', 'varyings')]):
        BLOCKS[f's{s}c{c}'] = (sx + 12 + c * 85, 432, 78, 62, name, sub, 'cache' if c < 2 else 'qpu')
    BLOCKS[f's{s}t0'] = (sx + 12, 510, 163, 66, 'TMU0 + L1 cache', 'texture / memory loads', 'cache')
    BLOCKS[f's{s}t1'] = (sx + 182, 510, 163, 66, 'TMU1 + L1 cache', 'texture / memory loads', 'cache')

# virtual targets (not drawn): groups used by the animation
GROUPS = {
    'qpus': [f's{s}q{q}' for s in range(3) for q in range(4)],
    'tmus': [f's{s}t{t}' for s in range(3) for t in range(2)],
    'qucs': [f's{s}c1' for s in range(3)],
    'vris': [f's{s}c3' for s in range(3)],
}
SLICE_TARGET = {'qpus': [f's{s}q1' for s in range(3)], 'tmus': [f's{s}t0' for s in range(3)],
                'qucs': [f's{s}c1' for s in range(3)], 'vris': [f's{s}c3' for s in range(3)]}

COLORS = {
    'host': ('#e8edf5', '#51617a'), 'control': ('#efe7fb', '#6b4fa3'),
    'geometry': ('#e3effc', '#2f6db5'), 'pixel': ('#fde8e6', '#b5443a'),
    'memory': ('#fdf0dc', '#b4741c'), 'cache': ('#ddf4f0', '#1f7f70'),
    'qpu': ('#e4f5e1', '#3a8a35'),
}

# Each mode: list of steps (from, [to...], caption). Groups expand to blocks.
MODES = {
    'bin': ('Graphics 1: binning', [
        ('cpu', ['sdram'], 'The CPU writes everything the GPU needs into shared memory: the binning control list, shader code, uniforms and vertex data.'),
        ('cpu', ['mmio'], 'It starts thread 0 of the Control List Executor by writing the list\'s start and end addresses to CT0CA / CT0EA.'),
        ('mmio', ['cle'], 'The CLE starts executing the binning control list.'),
        ('sdram', ['cle'], 'It fetches control-list records from memory: tile binning config, shader state, then the draw calls.'),
        ('sdram', ['vpm'], 'For each draw, the vertex cache DMA (VCD) loads vertex attributes into the VPM.'),
        ('sched', ['qpus'], 'The scheduler runs the coordinate shader on free QPUs: only positions are needed to bin.'),
        ('qpus', ['vpm'], 'The shaders write clip-space and screen positions back to the VPM.'),
        ('vpm', ['ptb'], 'The Primitive Tile Binner reads the transformed vertices, clips and culls triangles...'),
        ('ptb', ['sdram'], '...and appends each triangle to the list of every 64x64 tile it touches. These tile lists go to memory.'),
        ('cle', ['mmio'], 'At the end of the list the binning flush count (BFC) goes up; the CPU polls for it.'),
    ]),
    'render': ('Graphics 2: rendering', [
        ('cpu', ['mmio'], 'The CPU starts thread 1 (CT1CA / CT1EA) with the rendering control list: one entry per tile.'),
        ('sdram', ['cle'], 'For each tile the CLE branches into that tile\'s list, made during binning.'),
        ('sdram', ['vpm'], 'Vertices of the triangles in this tile are fetched again into the VPM.'),
        ('sched', ['qpus'], 'The full vertex shader runs on the QPUs: transform, lighting, varyings.'),
        ('qpus', ['vpm'], 'Shaded vertices go back to the VPM.'),
        ('vpm', ['pse'], 'Primitive Setup builds edge equations and varying coefficients.'),
        ('pse', ['fep'], 'The Front-End Pipe rasterises each triangle into 2x2 pixel quads and does early Z.'),
        ('fep', ['qpus'], 'Surviving pixels are packed 16 at a time into fragment-shader threads on the QPUs.'),
        ('vris', ['qpus'], 'Each slice\'s varyings interpolator feeds per-pixel colour and depth inputs to its QPUs.'),
        ('qpus', ['tlb'], 'Fragment shaders write colour and Z into the on-chip 64x64 tile buffer.'),
        ('tlb', ['sdram'], 'When the tile is done, the tile buffer is stored to the framebuffer in memory in one burst.'),
        ('cle', ['mmio'], 'After the last tile the render flush count (RFC) goes up. Our driver bins frame N+1 while frame N renders.'),
    ]),
    'compute': ('Compute: the SGEMM kernel', [
        ('cpu', ['sdram'], 'The CPU writes matrices A, B, C, the kernel code and a few uniforms per job into memory.'),
        ('cpu', ['mmio'], 'For each of 12 jobs it writes SRQUA, SRQUL and SRQPC: uniforms address, length, program counter.'),
        ('mmio', ['sched'], 'The scheduler starts each job as a user program on a free QPU: all 12 QPUs run at once.'),
        ('sdram', ['l2'], 'Memory reads go through the shared 128 KB L2 cache.'),
        ('l2', ['qucs'], 'Elements of A stream in as uniforms through each slice\'s uniform cache: one broadcast value per read.'),
        ('qucs', ['qpus'], 'Each QPU multiplies them with rows of B, 32 columns at a time, keeping 24x32 results in registers.'),
        ('l2', ['tmus'], 'Rows of B are fetched by the texture units (TMU0, TMU1) one step ahead.'),
        ('tmus', ['qpus'], 'Loaded rows arrive in accumulator r4. Two writes to TMU registers in one instruction corrupt the request: found the hard way.'),
        ('qpus', ['sema'], 'When a block of C is done, a QPU takes the global mutex...'),
        ('qpus', ['vpm'], '...writes its results into the VPM...'),
        ('vpm', ['sdram'], '...and the VDW DMA engine copies them to C in memory.'),
        ('sched', ['mmio'], 'The completed-jobs counter in SRQCS tells the CPU that all 12 jobs are done.'),
    ]),
}


def center(b):
    x, y, w, h = BLOCKS[b][:4]
    return x + w / 2, y + h / 2


def expand(ids):
    out = []
    for i in ids:
        out += GROUPS.get(i, [i])
    return out


def endpoints(frm, tos):
    """List of (from_block, to_block) dot paths for one step."""
    srcs = SLICE_TARGET.get(frm, [frm])
    pairs = []
    for t in tos:
        dsts = SLICE_TARGET.get(t, [t])
        if len(srcs) == len(dsts):
            pairs += list(zip(srcs, dsts))
        else:
            pairs += [(s, d) for s in srcs for d in dsts]
    return pairs


# --------------------------------------------------------------------- HTML
HTML = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Raspberry Pi 3 GPU (VideoCore IV V3D): how it works</title>
<style>
  :root { --ink:#1d2433; --muted:#5b6476; --line:#d5dae3; --bg:#f7f8fa; --accent:#e0682b; }
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.55 -apple-system, "Segoe UI", Roboto, "DejaVu Sans", sans-serif;
         color:var(--ink); background:var(--bg); }
  main { max-width: 1240px; margin: 0 auto; padding: 28px 20px 60px; }
  h1 { font-size: 26px; margin: 0 0 4px; }
  h2 { font-size: 19px; margin: 36px 0 10px; }
  p.lede { color: var(--muted); margin: 0 0 18px; max-width: 900px; }
  .card { background:#fff; border:1px solid var(--line); border-radius:10px; padding:16px; }
  .controls { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:10px; }
  button { font:inherit; font-size:14px; padding:6px 12px; border-radius:7px; border:1px solid var(--line);
           background:#fff; color:var(--ink); cursor:pointer; }
  button.on { background:var(--ink); color:#fff; border-color:var(--ink); }
  button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  .spacer { flex:1; }
  #caption { min-height: 52px; padding:10px 14px; border-radius:8px; background:#fff7f1;
             border:1px solid #f3d3bf; margin-bottom: 10px; }
  #caption b { color: var(--accent); }
  svg { width:100%; height:auto; display:block; }
  .blk rect { transition: fill .25s, stroke-width .25s; }
  .blk.hl rect.box { stroke-width: 3.5; }
  .blk.dim rect.box { stroke-opacity: .45; fill-opacity: .5; }
  .blk.dim text { fill: #9aa1ad; }
  .blk text.t { font-weight: 600; font-size: 14px; }
  .blk text.s { font-size: 11.5px; fill: #4a5263; }
  .grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); gap:14px; }
  table { border-collapse: collapse; width:100%; font-size:14px; }
  td, th { text-align:left; padding:6px 8px; border-bottom:1px solid var(--line); vertical-align:top; }
  th { color: var(--muted); font-weight:600; }
  code { font: 13px "DejaVu Sans Mono", Menlo, monospace; background:#eef1f5; padding:1px 4px; border-radius:4px; }
  ul { padding-left: 20px; margin: 6px 0; }
  li { margin: 4px 0; }
  .legend { display:flex; flex-wrap:wrap; gap:14px; font-size:13px; color:var(--muted); margin-top:8px; }
  .legend span::before { content:""; display:inline-block; width:12px; height:12px; border-radius:3px;
                         margin-right:6px; vertical-align:-2px; background:var(--c); border:2px solid var(--b); }
  @media (prefers-reduced-motion: reduce) { .blk rect { transition: none; } }
</style>
</head>
<body>
<main>
<h1>Raspberry Pi 3 GPU: VideoCore IV V3D</h1>
<p class="lede">How the GPU this driver talks to is built, and how work flows through it. Pick a mode and press
play: the dots show data moving between blocks, one step at a time, with what happens at each step.
Block names follow the Broadcom <i>VideoCore IV 3D Architecture Reference Guide</i>.</p>

<div class="card">
  <div class="controls" role="toolbar" aria-label="Animation controls">
    <span id="modes"></span>
    <span class="spacer"></span>
    <button id="prev" aria-label="Previous step">&#9664; Step</button>
    <button id="play" aria-label="Play or pause">Pause</button>
    <button id="next" aria-label="Next step">Step &#9654;</button>
  </div>
  <div id="caption" aria-live="polite"></div>
  <svg id="dia" viewBox="0 0 __W__ __H__" role="img" aria-label="Block diagram of the VideoCore IV V3D GPU"></svg>
  <div class="legend">
    <span style="--c:#e8edf5;--b:#51617a">host side</span>
    <span style="--c:#efe7fb;--b:#6b4fa3">control</span>
    <span style="--c:#e3effc;--b:#2f6db5">geometry</span>
    <span style="--c:#fde8e6;--b:#b5443a">pixels</span>
    <span style="--c:#e4f5e1;--b:#3a8a35">shader processors</span>
    <span style="--c:#ddf4f0;--b:#1f7f70">caches / loads</span>
    <span style="--c:#fdf0dc;--b:#b4741c">memory</span>
  </div>
</div>

<h2>Inside one QPU (quad processing unit)</h2>
<div class="grid">
<div class="card">
<svg viewBox="0 0 560 330" role="img" aria-label="Inside a QPU">
  <defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
    <path d="M0,0 L10,5 L0,10 z" fill="#51617a"/></marker></defs>
  <rect x="10" y="10" width="540" height="310" rx="12" fill="#f4fbf3" stroke="#3a8a35" stroke-width="2"/>
  <text x="24" y="34" font-weight="600" font-size="15">QPU: 16-wide SIMD, 4 lanes x 4 clock cycles per instruction</text>
  <rect x="30" y="55" width="150" height="110" rx="8" fill="#fff" stroke="#6b4fa3"/>
  <text x="44" y="78" font-weight="600" font-size="14">Register file A</text>
  <text x="44" y="98" font-size="12">32 x 16-lane registers</text>
  <text x="44" y="116" font-size="12">ra0 .. ra31</text>
  <text x="44" y="134" font-size="12">1 read port</text>
  <rect x="380" y="55" width="150" height="110" rx="8" fill="#fff" stroke="#6b4fa3"/>
  <text x="394" y="78" font-weight="600" font-size="14">Register file B</text>
  <text x="394" y="98" font-size="12">32 x 16-lane registers</text>
  <text x="394" y="116" font-size="12">rb0 .. rb31</text>
  <text x="394" y="134" font-size="12">1 read port, or a</text>
  <text x="394" y="152" font-size="12">small immediate</text>
  <rect x="200" y="55" width="160" height="110" rx="8" fill="#fff" stroke="#b4741c"/>
  <text x="214" y="78" font-weight="600" font-size="14">Accumulators</text>
  <text x="214" y="98" font-size="12">r0 - r3: general</text>
  <text x="214" y="116" font-size="12">r4: SFU / TMU results</text>
  <text x="214" y="134" font-size="12">r5: broadcast per quad</text>
  <text x="214" y="152" font-size="12">no read latency</text>
  <rect x="60" y="205" width="200" height="60" rx="8" fill="#e3effc" stroke="#2f6db5"/>
  <text x="76" y="230" font-weight="600" font-size="14">Add ALU</text>
  <text x="76" y="250" font-size="12">fadd, fsub, add, shl, and, ...</text>
  <rect x="300" y="205" width="200" height="60" rx="8" fill="#fde8e6" stroke="#b5443a"/>
  <text x="316" y="230" font-weight="600" font-size="14">Multiply ALU</text>
  <text x="316" y="250" font-size="12">fmul, mul24, v8 ops</text>
  <line x1="105" y1="165" x2="140" y2="203" stroke="#51617a" marker-end="url(#ar)"/>
  <line x1="280" y1="165" x2="170" y2="203" stroke="#51617a" marker-end="url(#ar)"/>
  <line x1="280" y1="165" x2="390" y2="203" stroke="#51617a" marker-end="url(#ar)"/>
  <line x1="455" y1="165" x2="420" y2="203" stroke="#51617a" marker-end="url(#ar)"/>
  <text x="30" y="290" font-size="12.5">One 64-bit instruction = an add op + a mul op + a signal.</text>
  <text x="30" y="308" font-size="12.5">2 flops x 16 lanes / 4 cycles = 8 flops per clock per QPU.</text>
</svg>
</div>
<div class="card">
<table>
<tr><th>Fact</th><th>Value on the Pi 3</th></tr>
<tr><td>Shader processors</td><td>12 QPUs in 3 slices of 4</td></tr>
<tr><td>Clock</td><td>250 MHz, boosted to 300 MHz under load</td></tr>
<tr><td>Peak float32</td><td>12 x 8 flops x 300 MHz = <b>28.8 GFLOPS</b></td></tr>
<tr><td>Per-slice units</td><td>instruction cache, uniform cache, SFU, varyings interpolator, 2 TMUs</td></tr>
<tr><td>Shared units</td><td>VPM (12 KB), L2 cache, tile buffer, binner, rasteriser, scheduler</td></tr>
<tr><td>Tile size</td><td>64 x 64 pixels (32 x 32 with 4x multisampling)</td></tr>
<tr><td>Memory</td><td>shares the CPU's SDRAM; no dedicated video memory</td></tr>
<tr><td>Measured here</td><td>gears 1,785 FPS; SGEMM __GFLOPS__ GFLOPS</td></tr>
</table>
</div>
</div>

<h2>What this driver touches</h2>
<div class="grid">
<div class="card">
<ul>
<li><b>Registers</b>: mapped from <code>/dev/mem</code> at 0x3FC00000. The driver writes control-list
addresses (<code>CT0CA/CT0EA</code>, <code>CT1CA/CT1EA</code>), user-program queues
(<code>SRQPC/SRQUA/SRQUL</code>) and cache flushes, and polls completion counters (<code>BFC</code>, <code>RFC</code>, <code>SRQCS</code>).</li>
<li><b>Memory</b>: allocated through the firmware mailbox, mapped into the process, and shared with the GPU.
Control lists, shaders and uniforms are written there directly.</li>
<li><b>Shaders</b>: written in QPU assembly and assembled by <code>tools/qpuasm.py</code>.</li>
</ul>
</div>
<div class="card">
<b>Hardware rules found while writing it</b>
<ul>
<li>A register-file write can't be read by the next instruction; accumulators can.</li>
<li>SFU results (reciprocal, square root) arrive in r4 two instructions later.</li>
<li>Only one TMU register write per instruction, and not in the same instruction as a TMU result pop: otherwise requests get the wrong address.</li>
<li>A QPU only gets about one uniform every two instructions, so the SGEMM kernel reuses each value of A twice.</li>
<li>The first tile of a frame needs a dummy store before real tiles.</li>
</ul>
</div>
</div>
</main>

<script>
const BLOCKS = __BLOCKS__;
const COLORS = __COLORS__;
const MODES = __MODES__;
const GROUPS = __GROUPS__;
const SLICE_TARGET = __SLICE_TARGET__;
const SLICE_X = __SLICE_X__, SLICE_W = __SLICE_W__;
const NS = 'http://www.w3.org/2000/svg';
const svg = document.getElementById('dia');
const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  (parent || svg).appendChild(e);
  return e;
}
// V3D outline and slice outlines
el('rect', {x: 20, y: 118, width: 1160, height: 470, rx: 14, fill: '#fff', stroke: '#8a93a6', 'stroke-width': 2, 'stroke-dasharray': '6 4'});
el('text', {x: 34, y: 140, 'font-size': 14, 'font-weight': 700, fill: '#5b6476'}).textContent = 'V3D (inside the BCM2837 chip)';
SLICE_X.forEach((x, s) => {
  el('rect', {x: x, y: 325, width: SLICE_W, height: 258, rx: 10, fill: '#fafcf9', stroke: '#9ccf97', 'stroke-width': 1.5});
  el('text', {x: x + 12, y: 346, 'font-size': 13, 'font-weight': 700, fill: '#3a8a35'}).textContent = 'Slice ' + s;
});
el('line', {x1: 600, y1: 588, x2: 600, y2: 688, stroke: '#b4741c', 'stroke-width': 6, opacity: .35});
el('text', {x: 612, y: 645, 'font-size': 12, fill: '#7a5a20'}).textContent = 'AXI bus';
el('line', {x1: 565, y1: 92, x2: 565, y2: 118, stroke: '#51617a', 'stroke-width': 6, opacity: .35});

const lineLayer = el('g', {});
const nodes = {};
for (const id in BLOCKS) {
  const [x, y, w, h, t, s, cat] = BLOCKS[id];
  const g = el('g', {class: 'blk'});
  const [fill, stroke] = COLORS[cat];
  el('rect', {x, y, width: w, height: h, rx: 8, fill: '#fff', class: 'under'}, g);
  el('rect', {x, y, width: w, height: h, rx: 8, fill, stroke, 'stroke-width': 1.5, class: 'box'}, g);
  const small = w < 100;
  const tt = el('text', {x: x + (small ? w / 2 : 12), y: y + (small ? 26 : 30), class: 't',
                         'text-anchor': small ? 'middle' : 'start'}, g);
  tt.textContent = t;
  if (small) tt.setAttribute('font-size', 13);
  const st = el('text', {x: x + (small ? w / 2 : 12), y: y + (small ? 46 : 52), class: 's',
                         'text-anchor': small ? 'middle' : 'start'}, g);
  st.textContent = s;
  if (small) st.setAttribute('font-size', 9.5);
  nodes[id] = {g, x, y, w, h, fill, stroke};
}
const dotLayer = el('g', {});

const expand = ids => ids.flatMap(i => GROUPS[i] || [i]);
function pairs(frm, tos) {
  const srcs = SLICE_TARGET[frm] || [frm];
  let out = [];
  for (const t of tos) {
    const dsts = SLICE_TARGET[t] || [t];
    if (srcs.length === dsts.length) out = out.concat(srcs.map((s, i) => [s, dsts[i]]));
    else for (const s of srcs) for (const d of dsts) out.push([s, d]);
  }
  return out;
}
const ctr = id => { const n = nodes[id]; return [n.x + n.w / 2, n.y + n.h / 2]; };

let mode = 'bin', step = 0, t0 = performance.now(), playing = !reduced;
const STEP_MS = 2600, MOVE_MS = 1300;
const modeBox = document.getElementById('modes');
for (const m in MODES) {
  const b = document.createElement('button');
  b.textContent = MODES[m][0];
  b.onclick = () => { mode = m; step = 0; t0 = performance.now(); render(); };
  b.dataset.m = m;
  modeBox.appendChild(b);
  modeBox.appendChild(document.createTextNode(' '));
}
document.getElementById('prev').onclick = () => { const n = MODES[mode][1].length; step = (step + n - 1) % n; t0 = performance.now(); render(); };
document.getElementById('next').onclick = () => advance();
const playBtn = document.getElementById('play');
playBtn.onclick = () => { playing = !playing; t0 = performance.now(); playBtn.textContent = playing ? 'Pause' : 'Play'; };
playBtn.textContent = playing ? 'Pause' : 'Play';

function advance() {
  const n = MODES[mode][1].length;
  step += 1;
  if (step >= n) {                       // next mode
    const ms = Object.keys(MODES);
    mode = ms[(ms.indexOf(mode) + 1) % ms.length];
    step = 0;
  }
  t0 = performance.now();
  render();
}

let dots = [];
function render() {
  modeBox.querySelectorAll('button').forEach(b => b.classList.toggle('on', b.dataset.m === mode));
  const [title, steps] = MODES[mode];
  const [frm, tos, text] = steps[step];
  document.getElementById('caption').innerHTML =
    `<b>${title}, step ${step + 1} of ${steps.length}.</b> ` + text;
  const hl = new Set(expand([frm, ...tos]));
  for (const id in nodes) {
    const n = nodes[id], on = hl.has(id);
    n.g.classList.toggle('hl', on);
    n.g.querySelector('rect.box').setAttribute('stroke', on ? '#e0682b' : n.stroke);
    n.g.classList.toggle('dim', hl.size > 0 && !on);
  }
  dotLayer.innerHTML = '';
  lineLayer.innerHTML = '';
  dots = pairs(frm, tos).map(([a, b]) => {
    const [x1, y1] = ctr(a), [x2, y2] = ctr(b);
    el('line', {x1, y1, x2, y2, stroke: '#e0682b', 'stroke-width': 2.5, 'stroke-dasharray': '6 5', opacity: .8}, lineLayer);
    const c = el('circle', {r: 9, fill: '#e0682b', stroke: '#fff', 'stroke-width': 2.5}, dotLayer);
    return {c, x1, y1, x2, y2};
  });
  tick(performance.now());
}
function tick(now) {
  const f = reduced ? 1 : Math.min(1, ((now - t0) % STEP_MS) / MOVE_MS);
  const e = f < .5 ? 2 * f * f : 1 - Math.pow(-2 * f + 2, 2) / 2;
  for (const d of dots) {
    d.c.setAttribute('cx', d.x1 + (d.x2 - d.x1) * e);
    d.c.setAttribute('cy', d.y1 + (d.y2 - d.y1) * e);
  }
}
function loop(now) {
  if (playing && now - t0 >= STEP_MS) advance();
  if (playing || reduced) tick(now);
  requestAnimationFrame(loop);
}
render();
requestAnimationFrame(loop);
</script>
</body>
</html>
'''


def write_html(path, gflops):
    out = HTML
    for k, v in {
        '__W__': str(W), '__H__': str(H),
        '__BLOCKS__': json.dumps(BLOCKS), '__COLORS__': json.dumps(COLORS),
        '__MODES__': json.dumps(MODES), '__GROUPS__': json.dumps(GROUPS),
        '__SLICE_TARGET__': json.dumps(SLICE_TARGET),
        '__SLICE_X__': json.dumps(SLICE_X), '__SLICE_W__': str(SLICE_W),
        '__GFLOPS__': gflops,
    }.items():
        out = out.replace(k, v)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, 'w').write(out)


# ---------------------------------------------------------------------- GIF
def write_gif(path, scale=0.75, frames_per_move=7, hold=6):
    from PIL import Image, ImageDraw, ImageFont
    fdir = '/usr/share/fonts/truetype/dejavu/'
    def font(size, bold=False):
        try:
            return ImageFont.truetype(fdir + ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'), size)
        except OSError:
            return ImageFont.load_default()
    S = 2                                  # supersample, then shrink
    cap_h = 110
    big = (W * S, (H + cap_h) * S)
    ft, fs, fsm, fcap, fcapb = font(14 * S, True), font(11 * S), font(9 * S), font(15 * S), font(15 * S, True)
    ftq = font(12 * S, True)

    def draw_base(hl, prs=()):
        im = Image.new('RGB', big, '#f7f8fa')
        d = ImageDraw.Draw(im)
        def R(x, y, w, h, **kw):
            d.rounded_rectangle([x * S, (y + cap_h) * S, (x + w) * S, (y + h + cap_h) * S], radius=8 * S, **kw)
        R(20, 118, 1160, 470, fill='#ffffff', outline='#8a93a6', width=2 * S)
        d.text((34 * S, (128 + cap_h) * S), 'V3D (inside the BCM2837 chip)', font=ft, fill='#5b6476')
        for s, x in enumerate(SLICE_X):
            R(x, 325, SLICE_W, 258, fill='#fafcf9', outline='#9ccf97', width=S)
            d.text(((x + 12) * S, (333 + cap_h) * S), f'Slice {s}', font=ftq, fill='#3a8a35')
        d.line([600 * S, (588 + cap_h) * S, 600 * S, (688 + cap_h) * S], fill='#e9d4b3', width=6 * S)
        d.line([565 * S, (92 + cap_h) * S, 565 * S, (118 + cap_h) * S], fill='#c9cfda', width=6 * S)
        for a, b in prs:
            (x1, y1), (x2, y2) = center(a), center(b)
            dashed(d, x1 * S, (y1 + cap_h) * S, x2 * S, (y2 + cap_h) * S, '#f0a77f', 3 * S, 8 * S)
        for bid, (x, y, w, h, t, sub, cat) in BLOCKS.items():
            fill, stroke = COLORS[cat]
            on = bid in hl
            if hl and not on:
                fill = blend(fill, '#ffffff', 0.5)
                stroke = blend(stroke, '#ffffff', 0.5)
            R(x, y, w, h, fill=fill, outline='#e0682b' if on else stroke, width=(4 if on else 2) * S)
            ink = '#1d2433' if (on or not hl) else '#8d93a0'
            small = w < 100
            if small:
                d.text(((x + w / 2) * S, (y + 24 + cap_h) * S), t, font=ftq, fill=ink, anchor='mm')
                d.text(((x + w / 2) * S, (y + 44 + cap_h) * S), sub, font=fsm, fill=ink, anchor='mm')
            else:
                d.text(((x + 12) * S, (y + 18 + cap_h) * S), t, font=ft, fill=ink)
                d.text(((x + 12) * S, (y + 42 + cap_h) * S), sub, font=fs, fill=ink)
        return im

    def caption(d, title, n, total, text):
        d.rectangle([0, 0, big[0], cap_h * S], fill='#fff7f1')
        d.line([0, cap_h * S - 1, big[0], cap_h * S - 1], fill='#f3d3bf', width=2 * S)
        head = f'{title}  ·  step {n} of {total}'
        d.text((24 * S, 16 * S), head, font=fcapb, fill='#e0682b')
        # wrap caption
        words, lines, cur = text.split(), [], ''
        for w_ in words:
            trial = (cur + ' ' + w_).strip()
            if d.textlength(trial, font=fcap) > (W - 48) * S:
                lines.append(cur)
                cur = w_
            else:
                cur = trial
        lines.append(cur)
        for i, ln in enumerate(lines[:3]):
            d.text((24 * S, (44 + i * 21) * S), ln, font=fcap, fill='#1d2433')

    frames = []
    out_size = (int(W * scale), int((H + cap_h) * scale))
    for mkey, (title, steps) in MODES.items():
        for n, (frm, tos, text) in enumerate(steps):
            hl = set(expand([frm] + tos))
            prs = endpoints(frm, tos)
            base = draw_base(hl, prs)
            caption(ImageDraw.Draw(base), title, n + 1, len(steps), text)
            for f in range(frames_per_move + hold):
                im = base.copy()
                d = ImageDraw.Draw(im)
                tt = min(1.0, f / frames_per_move)
                e = 2 * tt * tt if tt < .5 else 1 - (-2 * tt + 2) ** 2 / 2
                for a, b in prs:
                    (x1, y1), (x2, y2) = center(a), center(b)
                    y1 += cap_h
                    y2 += cap_h
                    cx, cy = (x1 + (x2 - x1) * e) * S, (y1 + (y2 - y1) * e) * S
                    r = 9 * S
                    d.ellipse([cx - r - 2 * S, cy - r - 2 * S, cx + r + 2 * S, cy + r + 2 * S], fill='#ffffff')
                    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill='#e0682b')
                frames.append(im.resize(out_size, Image.LANCZOS))
    pal = frames[0].quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    q = [fr.quantize(palette=pal, dither=Image.Dither.NONE) for fr in frames]
    durations = []
    for mkey, (title, steps) in MODES.items():
        for _ in steps:
            durations += [70] * frames_per_move + [1400 // hold] * hold
    os.makedirs(os.path.dirname(path), exist_ok=True)
    q[0].save(path, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True)


def blend(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return '#%02x%02x%02x' % tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def dashed(d, x1, y1, x2, y2, fill, width, dash):
    length = math.hypot(x2 - x1, y2 - y1)
    if length == 0:
        return
    n = int(length // dash)
    for i in range(0, n, 2):
        a, b = i * dash / length, min(1, (i + 1) * dash / length)
        d.line([x1 + (x2 - x1) * a, y1 + (y2 - y1) * a, x1 + (x2 - x1) * b, y1 + (y2 - y1) * b],
               fill=fill, width=width)


if __name__ == '__main__':
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    gflops = sys.argv[1] if len(sys.argv) > 1 else '14.9'
    write_html(os.path.join(root, 'architecture', 'gpu-architecture.html'), gflops)
    if '--no-gif' not in sys.argv:
        write_gif(os.path.join(root, 'media', 'gpu-architecture.gif'))
    print('wrote architecture/gpu-architecture.html' + ('' if '--no-gif' in sys.argv else ' and media/gpu-architecture.gif'))
