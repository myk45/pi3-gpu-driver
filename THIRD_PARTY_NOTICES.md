# Third-party notices

## es2gears / glxgears (Mesa demos)

`apps/gears_scene.h` (gear geometry, matrix helpers, camera and animation)
and `apps/mesa_gears.c` (the GLSL vertex and fragment shaders, taken from
the mesa-demos 8.4.0 es2gears with comments removed) are derived from `es2gears.c` and `glxgears.c` in the Mesa demos
(https://gitlab.freedesktop.org/mesa/demos). The QPU shaders in
`shaders/vs_gears.qasm` and `shaders/fs_gears.qasm` are hand translations of
those GLSL shaders.

    Copyright (C) 1999-2001  Brian Paul   All Rights Reserved.
    Ported to GLES2 by Kristian Høgsberg (2010); GLES2 port improved by
    Alexandros Frantzis (2010).

    SPDX-License-Identifier: MIT

    Permission is hereby granted, free of charge, to any person obtaining a
    copy of this software and associated documentation files (the "Software"),
    to deal in the Software without restriction, including without limitation
    the rights to use, copy, modify, merge, publish, distribute, sublicense,
    and/or sell copies of the Software, and to permit persons to whom the
    Software is furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included
    in all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
    THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
    FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
    DEALINGS IN THE SOFTWARE.

## VideoCore IV 3D Architecture Reference Guide

The driver was written from Broadcom's *VideoCore IV 3D Architecture
Reference Guide* (2013), https://docs.broadcom.com/doc/12358545. The guide
itself is not included in this repository.
