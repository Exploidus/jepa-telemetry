.PHONY: all clean test bench asan fuzz

CC ?= clang
CFLAGS = -O3 -march=native -ffast-math -std=c11 -Wall -Wextra -Ic_runtime
SAN_FLAGS = -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=undefined -std=c11 -Wall -Wextra -Ic_runtime
LDFLAGS = -lm

ifeq ($(OS),Windows_NT)
	BIN = c_runtime/jepa_runtime.exe
	LDFLAGS += -lws2_32
else
	BIN = c_runtime/jepa_runtime
	LDFLAGS += -lpthread
endif
ASAN_BIN = c_runtime/jepa_runtime_asan

all: $(BIN)

$(BIN): c_runtime/jepa_runtime.c c_runtime/megh.h
	$(CC) $(CFLAGS) c_runtime/jepa_runtime.c $(LDFLAGS) -o $(BIN)

# Same sources under ASan + UBSan (no -ffast-math); the test-suite can run against it via JEPA_RUNTIME_BIN.
asan: $(ASAN_BIN)

$(ASAN_BIN): c_runtime/jepa_runtime.c c_runtime/megh.h
	$(CC) $(SAN_FLAGS) c_runtime/jepa_runtime.c $(LDFLAGS) -o $(ASAN_BIN)

# libFuzzer: JSONL parser, HTTP parser/header scanner, .jepa loader, scoring with adversarial weights.
fuzz:
	$(CC) -O1 -g -fsanitize=fuzzer,address,undefined -std=c11 -Ic_runtime c_runtime/fuzz_jepa.c $(LDFLAGS) -o /tmp/fuzz_jepa
	/tmp/fuzz_jepa -max_total_time=30 -max_len=4096

test: $(BIN)
	python -m pytest -v

bench: $(BIN)
	python -m jepa_telemetry.benchmark --iters 200
	./$(BIN) --model artifacts/telemetry.jepa --iters 500

clean:
	rm -f c_runtime/jepa_runtime c_runtime/jepa_runtime.exe c_runtime/jepa_runtime_asan
