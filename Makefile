.PHONY: all clean test bench

CC ?= clang
CFLAGS = -O3 -march=native -ffast-math -std=c11 -Wall -Wextra -Ic_runtime
LDFLAGS = -lm

ifeq ($(OS),Windows_NT)
	BIN = c_runtime/jepa_runtime.exe
	LDFLAGS += -lws2_32
else
	BIN = c_runtime/jepa_runtime
	LDFLAGS += -lpthread
endif

all: $(BIN)

$(BIN): c_runtime/jepa_runtime.c c_runtime/megh.h
	$(CC) $(CFLAGS) c_runtime/jepa_runtime.c $(LDFLAGS) -o $(BIN)

test: $(BIN)
	python -m pytest -v

bench: $(BIN)
	python -m jepa_telemetry.benchmark --iters 200
	./$(BIN) --model artifacts/telemetry.jepa --iters 500

clean:
	rm -f c_runtime/jepa_runtime c_runtime/jepa_runtime.exe
