#define JEPA_NO_MAIN
#include "jepa_runtime.c"

#include <stddef.h>
#include <stdint.h>

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size == 0 || size > 65536) return 0;

    MeghArena *arena = megh_arena_create(512 * 1024);
    if (!arena) return 0;

    /* 1. Fuzz JSONL telemetry window parser */
    float win[128 * 6];
    (void)parse_jsonl_window(arena, (const char *)data, size, 128, 6, win);

    /* 2. Fuzz HTTP request parser */
    MeghHttpReq req;
    MeghStr8 raw = { data, size };
    (void)megh_http_parse_request(arena, raw, &req);

    megh_arena_destroy(arena);
    return 0;
}
