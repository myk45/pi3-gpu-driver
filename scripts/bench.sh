#!/bin/sh
# Benchmark: this driver vs stock Mesa on the same gears scene.
# Usage: scripts/bench.sh [seconds]   (run from the repo root, after make)
T=${1:-20}
clk() { vcgencmd measure_clock v3d | sed 's/.*=//' | awk '{printf "%d MHz", $1/1e6}'; }
throttle() { vcgencmd get_throttled; }
echo "### V3D clock before: $(clk), $(throttle)"
echo "=== pi3-gpu-driver, pipelined (bin N+1 while N renders) ==="
( sleep $((T/2)); echo "    [mid-run V3D clock: $(clk)]" ) &
sudo build/gears -t "$T"
wait
echo "=== pi3-gpu-driver, synchronous (bin, wait, render, wait) ==="
sudo build/gears -t "$T" --sync
echo "=== Mesa vc4, glFinish every frame (synchronous) ==="
( sleep $((T/2)); echo "    [mid-run V3D clock: $(clk)]" ) &
build/mesa_gears -t "$T" --finish
wait
echo "=== Mesa vc4, glFlush (pipelined) ==="
( sleep $((T/2)); echo "    [mid-run V3D clock: $(clk)]" ) &
build/mesa_gears -t "$T"
wait
echo "### $(throttle)"
