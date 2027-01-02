CC      = gcc
CFLAGS  = -std=gnu2x -O3 -march=native -funroll-loops -Wall -Wextra
LDFLAGS = -lm -ldl

all: celc

celc: src/celc.c
	$(CC) $(CFLAGS) src/celc.c $(LDFLAGS) -o celc

test: celc
	./celc examples/emerald_pyro_alchemist.cel -o out/emerald_pyro_alchemist.glb

clean:
	rm -f celc out/*.glb out/*.vrm out/*.spv
