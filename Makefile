CC      ?= gcc
CFLAGS  ?= -O2 -g -Wall -Wextra -std=gnu11 -mcpu=cortex-a53
LDLIBS  = -lm
CORE    = src/v3d.c src/mbox.c
B       = build

all: $(B)/ident $(B)/power

$(B)/%: tests/%.c $(CORE) src/*.h | $(B)
	$(CC) $(CFLAGS) -o $@ $< $(CORE) $(LDLIBS)

$(B):
	mkdir -p $(B)

clean:
	rm -rf $(B)
.PHONY: all clean
