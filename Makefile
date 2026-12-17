CC      ?= gcc
CFLAGS  ?= -O2 -g -Wall -Wextra -std=gnu11 -mcpu=cortex-a53
LDLIBS  = -lm
CORE    = src/v3d.c src/mbox.c src/png.c src/render.c src/tex.c
HDRS    = src/*.h $(B)/shaders.h
B       = build
TESTS   = ident power qpu_hello clear triangle texture bo_copy

all: $(addprefix $(B)/,$(TESTS)) $(B)/gears $(B)/mesa_gears $(B)/sgemm $(B)/gl_test $(B)/libv3dgl.a

shaders/sgemm.qasm: tools/gen_sgemm.py
	python3 tools/gen_sgemm.py $@

$(B)/shaders.h: tools/qpuasm.py shaders/sgemm.qasm $(wildcard shaders/*.qasm) | $(B)
	python3 tools/qpuasm.py -o $@ $(wildcard shaders/*.qasm)

$(B)/%: tests/%.c $(CORE) $(HDRS) | $(B)
	$(CC) $(CFLAGS) -o $@ $< $(CORE) $(LDLIBS)

$(B)/gears: apps/gears.c apps/gears_scene.h $(CORE) $(HDRS) | $(B)
	$(CC) $(CFLAGS) -o $@ $< $(CORE) $(LDLIBS)

$(B)/sgemm: apps/sgemm.c $(CORE) $(HDRS) | $(B)
	$(CC) $(CFLAGS) -o $@ $< $(CORE) $(LDLIBS)

# GL 1 layer (gl/): fixed-function fragment shaders + library (-fPIC, so it
# can be linked into a shared renderer module)
$(B)/fs_fixed.h: tools/gen_fs.py tools/qpuasm.py | $(B)
	python3 tools/gen_fs.py $@

$(B)/vs_fixed.h: tools/gen_vs.py tools/qpuasm.py | $(B)
	python3 tools/gen_vs.py $@

GL_SRC  = gl/v3dgl.c $(CORE)
GL_HDRS = gl/v3dgl.h $(B)/fs_fixed.h $(B)/vs_fixed.h $(HDRS)

$(B)/gl_test: tests/gl_test.c $(GL_SRC) $(GL_HDRS) | $(B)
	$(CC) $(CFLAGS) -I$(B) -o $@ $< $(GL_SRC) $(LDLIBS)

$(B)/libv3dgl.a: $(GL_SRC) $(GL_HDRS) | $(B)
	rm -rf $(B)/globj && mkdir -p $(B)/globj
	cd $(B)/globj && for f in $(GL_SRC); do $(CC) $(CFLAGS) -fPIC -I../../$(B) -c ../../$$f || exit 1; done
	ar rcs $@ $(B)/globj/*.o

$(B)/mesa_gears: apps/mesa_gears.c apps/gears_scene.h | $(B)
	$(CC) $(CFLAGS) -o $@ $< -lEGL -lGLESv2 -lgbm -lm

$(B):
	mkdir -p $(B)

clean:
	rm -rf $(B)
.PHONY: all clean
