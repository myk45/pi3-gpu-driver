#!/bin/sh
# Build ref_v3d.so: Yamagi Quake II's GL1 renderer running on this repo's GL
# layer (gl/v3dgl.c) instead of an OpenGL driver.
#
# Yamagi Quake II is GPL-2.0 and is not part of this repository: clone and
# build it yourself first, then point this script at the checkout:
#
#   git clone https://github.com/yquake2/yquake2 ~/q2/yquake2
#   make -C ~/q2/yquake2 WITH_SDL3=no WITH_OPENAL=no WITH_CURL=no
#   quake2/build-ref.sh ~/q2/yquake2
#
# The renderer's own objects are linked as built, except gl1_sdl.o (its
# SDL/OpenGL context glue), which quake2/ref_v3d.c replaces. The resulting
# ref_v3d.so is installed next to the quake2 binary.
set -e
YQ2=$(cd "${1:-$HOME/q2/yquake2}" && pwd)
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OBJ="$YQ2/build/release/ref_gl1"
OUT="$YQ2/release/ref_v3d.so"

[ -f "$OBJ/src/client/refresh/gl1/gl1_main.o" ] || {
    echo "build ref_gl1 in $YQ2 first (make WITH_SDL3=no ref_gl1)" >&2; exit 1; }

make -C "$ROOT" -s build/libv3dgl.a

CFLAGS="-O2 -Wall -fPIC -fno-strict-aliasing -fwrapv -fvisibility=hidden -mcpu=cortex-a53 -DYQ2OSTYPE=\"Linux\" -DYQ2ARCH=\"$(uname -m)\""
mkdir -p "$ROOT/build/quake2"
cc $CFLAGS $(sdl2-config --cflags) -I"$YQ2/src/client/refresh/gl1" -I"$ROOT/gl" -I"$ROOT/quake2" \
    -c "$ROOT/quake2/ref_v3d.c" -o "$ROOT/build/quake2/ref_v3d.o"
cc $CFLAGS -c "$ROOT/quake2/stream.c" -o "$ROOT/build/quake2/stream.o"

OBJS=$(find "$OBJ" -name '*.o' ! -name gl1_sdl.o ! -path '*glad*' | sort)
cc -shared -o "$OUT" $OBJS "$ROOT/build/quake2/ref_v3d.o" "$ROOT/build/quake2/stream.o" \
    "$ROOT/build/libv3dgl.a" $(sdl2-config --libs) -ljpeg -lpthread -lm

# every GL function the renderer calls must come from v3dgl, not libGL
if nm -D --undefined-only "$OUT" | grep -q ' gl[A-Z]'; then
    echo "unresolved GL functions:" >&2
    nm -D --undefined-only "$OUT" | grep ' gl[A-Z]' >&2
    exit 1
fi
echo "built $OUT"
