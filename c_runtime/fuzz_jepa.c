#define JEPA_NO_MAIN
#define JEPA_QUIET
#include "jepa_runtime.c"

#include <stddef.h>
#include <stdint.h>

/* Fills dst with `count` floats taken (cyclically) from the fuzz input: any bit pattern, including NaN/Inf. */
static void fill_f32(float *dst, size_t count, const uint8_t *data, size_t size, size_t *cursor) {
    for (size_t i = 0; i < count; i++) {
        uint8_t b[4];
        for (int k = 0; k < 4; k++) b[k] = data[(*cursor)++ % size];
        memcpy(&dst[i], b, 4);
    }
}

/* Target 3a: arbitrary bytes presented as a .jepa file must be rejected or loaded, never crash. */
static void fuzz_model_loader_raw(const uint8_t *data, size_t size) {
#ifndef _WIN32
    MeghArena *arena = megh_arena_create(256 * 1024);
    FILE *f = fmemopen((void *)data, size, "rb");
    if (arena && f) {
        JepaModel m;
        (void)load_jepa_model_fp(arena, f, &m);
    }
    if (f) fclose(f);
    megh_arena_destroy(arena);
#else
    (void)data; (void)size;
#endif
}

/* Target 3b: a structurally valid tiny model with adversarial weights, scored on an adversarial window. */
static void fuzz_model_structured(const uint8_t *data, size_t size) {
#ifndef _WIN32
    if (size < 16) return;
    uint32_t meta[8] = {
        16u,                       /* seq_len */
        4u,                        /* patch_size -> 4 patches */
        2u,                        /* channels */
        (data[0] & 1) ? 16u : 8u,  /* d_model */
        2u,                        /* n_heads */
        1u + (data[1] & 1),        /* encoder layers */
        1u + (data[2] & 1),        /* predictor layers */
        (data[3] & 1) ? 16u : 8u,  /* predictor dim */
    };
    JepaHeader h = {0};
    h.seq_len = meta[0]; h.patch_size = meta[1]; h.num_channels = meta[2]; h.d_model = meta[3];
    h.n_heads = meta[4]; h.encoder_layers = meta[5]; h.predictor_layers = meta[6]; h.predictor_dim = meta[7];
    h.num_patches = h.seq_len / h.patch_size;
    h.threshold = 0.05f;
    if (!jepa_header_valid(&h)) return;

    size_t n_floats = (size_t)jepa_expected_floats(&h);
    size_t bytes = JEPA_HEADER_BYTES + n_floats * sizeof(float);
    uint8_t *img = (uint8_t *)malloc(bytes);
    if (!img) return;
    memcpy(img, "JEPA0001", 8);
    memcpy(img + 8, meta, sizeof meta);
    memcpy(img + 40, &h.threshold, sizeof(float));
    size_t cursor = 4;
    fill_f32((float *)(void *)(img + JEPA_HEADER_BYTES), n_floats, data, size, &cursor);

    MeghArena *arena = megh_arena_create(512 * 1024);
    FILE *f = fmemopen(img, bytes, "rb");
    JepaModel m;
    if (arena && f && load_jepa_model_fp(arena, f, &m)) {
        float win[16 * 2];
        fill_f32(win, 16 * 2, data, size, &cursor);
        float s = 0.0f;
        (void)score_window(arena, &m, win, JEPA_HORIZON, &s);
    }
    if (f) fclose(f);
    megh_arena_destroy(arena);
    free(img);
#else
    (void)data; (void)size;
#endif
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size == 0 || size > 65536) return 0;

    MeghArena *arena = megh_arena_create(512 * 1024);
    if (!arena) return 0;

    /* 1. JSONL telemetry window parser (must reject non-finite / overflowing numbers) */
    float win[128 * 6];
    int parsed = parse_jsonl_window(arena, (const char *)data, size, 128, 6, win);
    if (parsed) {
        for (size_t i = 0; i < 128 * 6; i++) {
            if (!f32_is_finite(win[i])) __builtin_trap(); /* parser let a non-finite value through */
        }
    }

    /* 2. HTTP request parser and the daemon's header scanner */
    MeghHttpReq req;
    MeghStr8 raw = { data, size };
    (void)megh_http_parse_request(arena, raw, &req);
    (void)scan_headers((const char *)data, size);

    megh_arena_destroy(arena);

    /* 3. .jepa model loader + scoring with adversarial weights */
    fuzz_model_loader_raw(data, size);
    fuzz_model_structured(data, size);
    return 0;
}
