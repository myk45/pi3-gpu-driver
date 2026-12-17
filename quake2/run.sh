#!/bin/sh
# Run Yamagi Quake II with the v3d renderer (build it with quake2/build-ref.sh).
#
#   quake2/run.sh play [quake2 args]       play, streamed to http://<pi>:8080/
#   quake2/run.sh timedemo [quake2 args]   time the q2demo1 demo, no streaming
#
# The driver needs /dev/mem and /dev/vcio, but Quake II refuses to run as
# root, so this opens both as root, drops back to the calling user and
# passes the descriptors down in V3D_MEMFD and V3D_MBOXFD.
#
# Environment: YQ2 (yquake2 checkout, default ~/q2/yquake2), Q2DATA (directory
# holding baseq2/, default ~/q2/demo/Install/Data), W and H (default 640x480),
# PORT (default 8080).
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
YQ2=${YQ2:-$HOME/q2/yquake2}
Q2DATA=${Q2DATA:-$HOME/q2/demo/Install/Data}
W=${W:-640}
H=${H:-480}
PORT=${PORT:-8080}
MODE=${1:-play}
[ $# -gt 0 ] && shift

case "$MODE" in
play)
    ARGS="+set vid_maxfps 60 +map demo1"
    STREAM=$PORT
    ;;
timedemo)
    ARGS="+set vid_maxfps 999 +set cl_maxfps 999 +timedemo 1 +demomap q2demo1.dm2"
    STREAM=""
    ;;
*)
    echo "usage: $0 play|timedemo [quake2 args]" >&2
    exit 2
    ;;
esac

# two programs driving the GPU directly would corrupt each other's jobs
if pgrep -x quake2 >/dev/null; then
    echo "quake2 is already running (pid $(pgrep -x quake2)); only one GPU user at a time" >&2
    exit 1
fi

sudo "$ROOT/scripts/v3d-hold-power.sh" >/dev/null
mkdir -p "$HOME/.local/share"

cd "$YQ2/release"
exec sudo sh -c '
    exec 3<>/dev/mem 4</dev/vcio
    uid=$1 gid=$2 home=$3 stream=$4 stats=$5 dump=$6 dumpdir=$7 cpuverts=$8; shift 8
    exec env -i PATH=/usr/bin:/bin HOME="$home" V3D_MEMFD=3 V3D_MBOXFD=4 SDL_VIDEODRIVER=offscreen \
        V3D_STREAM="$stream" V3DGL_STATS="$stats" V3D_STREAM_STATS="$stats" FRAMEDUMP="$dump" FRAMEDUMP_DIR="$dumpdir" \
        ${cpuverts:+V3DGL_CPU_VERTS=1} setpriv --reuid="$uid" --regid="$gid" --init-groups ./quake2 "$@"
' sh "$(id -u)" "$(id -g)" "$HOME" "$STREAM" "${V3DGL_STATS:-}" "${FRAMEDUMP:-}" "${FRAMEDUMP_DIR:-.}" "${V3DGL_CPU_VERTS:-}" \
    -datadir "$Q2DATA" +set vid_renderer v3d +set r_mode -1 \
    +set r_customwidth "$W" +set r_customheight "$H" +set vid_fullscreen 0 \
    +set s_initsound 0 +set r_vsync 0 $ARGS "$@"
