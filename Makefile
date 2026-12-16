CC      ?= gcc
CFLAGS  ?= -O2 -g -Wall -Wextra -std=gnu11 -mcpu=cortex-a53
LDLIBS  = -lm
CORE    = src/v3d.c src/mbox.c src/png.c src/render.c
HDRS    = src/*.h $(B)/shaders.h
B       = build
TESTS   = ident power qpu_hello clear triangle

all: $(addprefix $(B)/,$(TESTS)) $(B)/gears $(B)/mesa_gears

$(B)/shaders.h: tools/qpuasm.py $(wildcard shaders/*.qasm) | $(B)
	python3 tools/qpuasm.py -o $@ $(wildcard shaders/*.qasm)

$(B)/%: tests/%.c $(CORE) $(HDRS) | $(B)
	$(CC) $(CFLAGS) -o $@ $< $(CORE) $(LDLIBS)

$(B)/gears: apps/gears.c apps/gears_scene.h $(CORE) $(HDRS) | $(B)
	$(CC) $(CFLAGS) -o $@ $< $(CORE) $(LDLIBS)

$(B)/mesa_gears: apps/mesa_gears.c apps/gears_scene.h | $(B)
	$(CC) $(CFLAGS) -o $@ $< -lEGL -lGLESv2 -lgbm -lm

$(B):
	mkdir -p $(B)

clean:
	rm -rf $(B)
.PHONY: all clean
