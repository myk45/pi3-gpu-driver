#!/bin/sh
# Keep the V3D block powered and clocked so our user-space driver can drive it.
#
# On the Pi 3 the V3D power island is switched by the kernel's bcm2835-power
# domain driver; the firmware mailbox cannot override it. So we leave the vc4
# kernel driver bound (it submits nothing, nobody opens /dev/dri) and pin its
# V3D device runtime-active. Everything else -- memory, control lists,
# shaders, job submission -- is done by this project, not by vc4 or Mesa.
#
# Run with "off" to let the kernel power the GPU down again.
set -e
D=/sys/bus/platform/drivers/vc4-drm
[ -e "$D/soc:gpu" ] || echo soc:gpu > "$D/bind"
P=/sys/devices/platform/soc/3fc00000.v3d/power
if [ "$1" = off ]; then echo auto > $P/control; else echo on > $P/control; fi
echo "v3d runtime status: $(cat $P/runtime_status)"
