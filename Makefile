CC      ?= gcc
CFLAGS  ?= -O2 -g -Wall -Wextra -std=gnu11 -mcpu=cortex-a53
LDLIBS  = -lm
CORE    = src/v3d.c src/mbox.c src/png.c src/render.c
HDRS    = src/*.h $(B)/shaders.h
B       = build
TESTS   = ident power qpu_hello clear triangle

all: $(addprefix $(B)/,$(TESTS))

$(B)/shaders.h: tools/qpuasm.py $(wildcard shaders/*.qasm) | $(B)
	python3 tools/qpuasm.py -o $@ $(wildcard shaders/*.qasm)

$(B)/%: tests/%.c $(CORE) $(HDRS) | $(B)
	$(CC) $(CFLAGS) -o $@ $< $(CORE) $(LDLIBS)

$(B):
	mkdir -p $(B)

clean:
	rm -rf $(B)
.PHONY: all clean
