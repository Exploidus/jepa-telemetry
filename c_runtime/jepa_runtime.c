#define MEGH_IMPLEMENTATION
#include "megh.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
static double now_sec(void) {
    static LARGE_INTEGER freq;
    static int init = 0;
    if (!init) {
        QueryPerformanceFrequency(&freq);
        init = 1;
    }
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)freq.QuadPart;
}
#else
#include <time.h>
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

typedef struct {
    uint32_t seq_len;
    uint32_t patch_size;
    uint32_t num_channels;
    uint32_t d_model;
    uint32_t n_heads;
    uint32_t encoder_layers;
    uint32_t predictor_layers;
    uint32_t predictor_dim;
    float threshold;
    uint32_t num_patches;
} JepaHeader;

typedef struct {
    float *w;
    float *b;
    uint32_t out_dim;
    uint32_t in_dim;
} Linear;

typedef struct {
    float *w;
    float *b;
    uint32_t dim;
} LayerNorm;

typedef struct {
    LayerNorm norm1;
    float *in_proj_w; /* (3*D, D) */
    float *in_proj_b; /* (3*D) */
    Linear out_proj;
    LayerNorm norm2;
    Linear linear1;   /* (4*D, D) */
    Linear linear2;   /* (D, 4*D) */
} EncoderBlock;

typedef struct {
    EncoderBlock *blocks;
    uint32_t n_layers;
    LayerNorm norm;
} TransformerEncoder;

typedef struct {
    JepaHeader hdr;
    /* Context branch */
    Linear ctx_tok_proj;
    LayerNorm ctx_tok_norm;
    float *ctx_pos;
    TransformerEncoder ctx_enc;
    /* Target EMA branch */
    Linear tgt_tok_proj;
    LayerNorm tgt_tok_norm;
    float *tgt_pos;
    TransformerEncoder tgt_enc;
    /* Predictor branch */
    Linear pred_in;
    float *mask_token;
    float *pred_pos;
    TransformerEncoder pred_enc;
    Linear pred_out;
} JepaModel;

static float *read_f32(MeghArena *arena, FILE *f, size_t count) {
    float *buf = (float *)megh_arena_alloc(arena, count * sizeof(float));
    if (!buf || fread(buf, sizeof(float), count, f) != count) {
        return NULL;
    }
    return buf;
}

static int read_linear(MeghArena *arena, FILE *f, Linear *l, uint32_t out_dim, uint32_t in_dim) {
    l->out_dim = out_dim;
    l->in_dim = in_dim;
    l->w = read_f32(arena, f, (size_t)out_dim * in_dim);
    l->b = read_f32(arena, f, out_dim);
    return l->w && l->b;
}

static int read_ln(MeghArena *arena, FILE *f, LayerNorm *ln, uint32_t dim) {
    ln->dim = dim;
    ln->w = read_f32(arena, f, dim);
    ln->b = read_f32(arena, f, dim);
    return ln->w && ln->b;
}

static int read_encoder(MeghArena *arena, FILE *f, TransformerEncoder *enc, uint32_t n_layers, uint32_t dim) {
    enc->n_layers = n_layers;
    enc->blocks = (EncoderBlock *)megh_arena_alloc(arena, n_layers * sizeof(EncoderBlock));
    if (!enc->blocks) return 0;

    for (uint32_t i = 0; i < n_layers; i++) {
        EncoderBlock *b = &enc->blocks[i];
        if (!read_ln(arena, f, &b->norm1, dim)) return 0;
        b->in_proj_w = read_f32(arena, f, (size_t)3 * dim * dim);
        b->in_proj_b = read_f32(arena, f, (size_t)3 * dim);
        if (!b->in_proj_w || !b->in_proj_b) return 0;
        if (!read_linear(arena, f, &b->out_proj, dim, dim)) return 0;
        if (!read_ln(arena, f, &b->norm2, dim)) return 0;
        if (!read_linear(arena, f, &b->linear1, 4 * dim, dim)) return 0;
        if (!read_linear(arena, f, &b->linear2, dim, 4 * dim)) return 0;
    }
    return read_ln(arena, f, &enc->norm, dim);
}

static int load_jepa_model(MeghArena *arena, const char *path, JepaModel *m) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open model file: %s\n", path);
        return 0;
    }

    char magic[8];
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "JEPA0001", 8) != 0) {
        fprintf(stderr, "Invalid JEPA magic header\n");
        fclose(f);
        return 0;
    }

    uint32_t meta[8];
    if (fread(meta, sizeof(uint32_t), 8, f) != 8 || fread(&m->hdr.threshold, sizeof(float), 1, f) != 1) {
        fclose(f);
        return 0;
    }

    m->hdr.seq_len = meta[0];
    m->hdr.patch_size = meta[1];
    m->hdr.num_channels = meta[2];
    m->hdr.d_model = meta[3];
    m->hdr.n_heads = meta[4];
    m->hdr.encoder_layers = meta[5];
    m->hdr.predictor_layers = meta[6];
    m->hdr.predictor_dim = meta[7];
    m->hdr.num_patches = m->hdr.seq_len / m->hdr.patch_size;

    uint32_t P = m->hdr.patch_size * m->hdr.num_channels;
    uint32_t D = m->hdr.d_model;
    uint32_t DP = m->hdr.predictor_dim;
    uint32_t N = m->hdr.num_patches;

    int ok = 1;
    ok &= read_linear(arena, f, &m->ctx_tok_proj, D, P);
    ok &= read_ln(arena, f, &m->ctx_tok_norm, D);
    m->ctx_pos = read_f32(arena, f, (size_t)N * D);
    ok &= (m->ctx_pos != NULL);
    ok &= read_encoder(arena, f, &m->ctx_enc, m->hdr.encoder_layers, D);

    ok &= read_linear(arena, f, &m->tgt_tok_proj, D, P);
    ok &= read_ln(arena, f, &m->tgt_tok_norm, D);
    m->tgt_pos = read_f32(arena, f, (size_t)N * D);
    ok &= (m->tgt_pos != NULL);
    ok &= read_encoder(arena, f, &m->tgt_enc, m->hdr.encoder_layers, D);

    ok &= read_linear(arena, f, &m->pred_in, DP, D);
    m->mask_token = read_f32(arena, f, DP);
    m->pred_pos = read_f32(arena, f, (size_t)N * DP);
    ok &= (m->mask_token != NULL && m->pred_pos != NULL);
    ok &= read_encoder(arena, f, &m->pred_enc, m->hdr.predictor_layers, DP);
    ok &= read_linear(arena, f, &m->pred_out, D, DP);

    fclose(f);
    return ok;
}

static void linear_fwd(const float * restrict x, const Linear * restrict l, uint32_t seq, float * restrict out) {
    uint32_t in_d = l->in_dim;
    uint32_t out_d = l->out_dim;
    for (uint32_t t = 0; t < seq; t++) {
        const float * restrict xt = x + t * in_d;
        float * restrict ot = out + t * out_d;
        for (uint32_t o = 0; o < out_d; o++) {
            const float * restrict wo = l->w + o * in_d;
            float acc = l->b[o];
            for (uint32_t i = 0; i < in_d; i++) {
                acc += xt[i] * wo[i];
            }
            ot[o] = acc;
        }
    }
}

static void layernorm_fwd(const float *x, const float *w, const float *b, uint32_t seq, uint32_t dim, float *out) {
    const float eps = 1e-5f;
    for (uint32_t t = 0; t < seq; t++) {
        const float *xt = x + t * dim;
        float *ot = out + t * dim;
        float mean = 0.0f;
        for (uint32_t i = 0; i < dim; i++) mean += xt[i];
        mean /= (float)dim;

        float var = 0.0f;
        for (uint32_t i = 0; i < dim; i++) {
            float d = xt[i] - mean;
            var += d * d;
        }
        var /= (float)dim;
        float inv = 1.0f / sqrtf(var + eps);
        for (uint32_t i = 0; i < dim; i++) {
            float norm = (xt[i] - mean) * inv;
            ot[i] = w ? (norm * w[i] + b[i]) : norm;
        }
    }
}

static inline float gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

static void encoder_fwd(
    MeghArena *scratch,
    const TransformerEncoder *enc,
    uint32_t n_heads,
    uint32_t seq,
    uint32_t dim,
    float *x_inout
) {
    uint32_t head_dim = dim / n_heads;
    float scale = 1.0f / sqrtf((float)head_dim);

    float *normed = (float *)megh_arena_alloc(scratch, (size_t)seq * dim * sizeof(float));
    float *qkv = (float *)megh_arena_alloc(scratch, (size_t)seq * 3 * dim * sizeof(float));
    float *attn_ctx = (float *)megh_arena_alloc(scratch, (size_t)seq * dim * sizeof(float));
    float *proj = (float *)megh_arena_alloc(scratch, (size_t)seq * dim * sizeof(float));
    float *ffn_h = (float *)megh_arena_alloc(scratch, (size_t)seq * 4 * dim * sizeof(float));
    float *scores = (float *)megh_arena_alloc(scratch, (size_t)seq * sizeof(float));

    for (uint32_t l = 0; l < enc->n_layers; l++) {
        const EncoderBlock *b = &enc->blocks[l];

        /* Pre-norm + Self-Attention */
        layernorm_fwd(x_inout, b->norm1.w, b->norm1.b, seq, dim, normed);

        for (uint32_t t = 0; t < seq; t++) {
            const float *xt = normed + t * dim;
            float *qt = qkv + t * 3 * dim;
            for (uint32_t o = 0; o < 3 * dim; o++) {
                const float *wo = b->in_proj_w + o * dim;
                float acc = b->in_proj_b[o];
                for (uint32_t i = 0; i < dim; i++) acc += xt[i] * wo[i];
                qt[o] = acc;
            }
        }

        memset(attn_ctx, 0, (size_t)seq * dim * sizeof(float));
        for (uint32_t h = 0; h < n_heads; h++) {
            uint32_t off = h * head_dim;
            for (uint32_t i = 0; i < seq; i++) {
                const float *qi = qkv + i * 3 * dim + off;
                float max_s = -1e30f;
                for (uint32_t j = 0; j < seq; j++) {
                    const float *kj = qkv + j * 3 * dim + dim + off;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < head_dim; d++) dot += qi[d] * kj[d];
                    float s = dot * scale;
                    scores[j] = s;
                    if (s > max_s) max_s = s;
                }
                float sum_e = 0.0f;
                for (uint32_t j = 0; j < seq; j++) {
                    scores[j] = expf(scores[j] - max_s);
                    sum_e += scores[j];
                }
                float inv_sum = 1.0f / sum_e;
                float *out_i = attn_ctx + i * dim + off;
                for (uint32_t j = 0; j < seq; j++) {
                    float p = scores[j] * inv_sum;
                    const float *vj = qkv + j * 3 * dim + 2 * dim + off;
                    for (uint32_t d = 0; d < head_dim; d++) {
                        out_i[d] += p * vj[d];
                    }
                }
            }
        }

        linear_fwd(attn_ctx, &b->out_proj, seq, proj);
        for (uint32_t i = 0; i < seq * dim; i++) x_inout[i] += proj[i];

        /* Pre-norm + FFN */
        layernorm_fwd(x_inout, b->norm2.w, b->norm2.b, seq, dim, normed);
        linear_fwd(normed, &b->linear1, seq, ffn_h);
        for (uint32_t i = 0; i < seq * 4 * dim; i++) ffn_h[i] = gelu_exact(ffn_h[i]);
        linear_fwd(ffn_h, &b->linear2, seq, proj);
        for (uint32_t i = 0; i < seq * dim; i++) x_inout[i] += proj[i];
    }

    layernorm_fwd(x_inout, enc->norm.w, enc->norm.b, seq, dim, normed);
    memcpy(x_inout, normed, (size_t)seq * dim * sizeof(float));
}

static float score_window(
    MeghArena *arena,
    const JepaModel *m,
    const float *window,
    uint32_t horizon_patches
) {
    uint32_t N = m->hdr.num_patches;
    uint32_t split = N - horizon_patches;
    uint32_t D = m->hdr.d_model;
    uint32_t DP = m->hdr.predictor_dim;

    float score = 0.0f;
    MEGH_SCRATCH_SCOPE(arena) {
        /* 1. Context encoder on [0..split) */
        float *ctx_tok = (float *)megh_arena_alloc(arena, (size_t)split * D * sizeof(float));
        float *ctx_norm = (float *)megh_arena_alloc(arena, (size_t)split * D * sizeof(float));
        linear_fwd(window, &m->ctx_tok_proj, split, ctx_tok);
        layernorm_fwd(ctx_tok, m->ctx_tok_norm.w, m->ctx_tok_norm.b, split, D, ctx_norm);
        for (uint32_t i = 0; i < split * D; i++) ctx_norm[i] += m->ctx_pos[i];
        encoder_fwd(arena, &m->ctx_enc, m->hdr.n_heads, split, D, ctx_norm);

        /* 2. Target EMA encoder on all N patches, take [split..N) */
        float *tgt_tok = (float *)megh_arena_alloc(arena, (size_t)N * D * sizeof(float));
        float *tgt_all = (float *)megh_arena_alloc(arena, (size_t)N * D * sizeof(float));
        linear_fwd(window, &m->tgt_tok_proj, N, tgt_tok);
        layernorm_fwd(tgt_tok, m->tgt_tok_norm.w, m->tgt_tok_norm.b, N, D, tgt_all);
        for (uint32_t i = 0; i < N * D; i++) tgt_all[i] += m->tgt_pos[i];
        encoder_fwd(arena, &m->tgt_enc, m->hdr.n_heads, N, D, tgt_all);

        float *tgt_lat = (float *)megh_arena_alloc(arena, (size_t)horizon_patches * D * sizeof(float));
        layernorm_fwd(tgt_all + split * D, NULL, NULL, horizon_patches, D, tgt_lat);

        /* 3. Predictor on [ctx_latents, mask_tokens] */
        float *pred_seq = (float *)megh_arena_alloc(arena, (size_t)N * DP * sizeof(float));
        linear_fwd(ctx_norm, &m->pred_in, split, pred_seq);
        for (uint32_t i = 0; i < split * DP; i++) pred_seq[i] += m->pred_pos[i];
        for (uint32_t p = 0; p < horizon_patches; p++) {
            float *dst = pred_seq + (split + p) * DP;
            const float *pos = m->pred_pos + (split + p) * DP;
            for (uint32_t d = 0; d < DP; d++) dst[d] = m->mask_token[d] + pos[d];
        }
        encoder_fwd(arena, &m->pred_enc, m->hdr.n_heads, N, DP, pred_seq);

        float *pred_raw = (float *)megh_arena_alloc(arena, (size_t)horizon_patches * D * sizeof(float));
        float *pred_lat = (float *)megh_arena_alloc(arena, (size_t)horizon_patches * D * sizeof(float));
        linear_fwd(pred_seq + split * DP, &m->pred_out, horizon_patches, pred_raw);
        layernorm_fwd(pred_raw, NULL, NULL, horizon_patches, D, pred_lat);

        /* 4. Smooth L1 anomaly score */
        uint32_t count = horizon_patches * D;
        float sum = 0.0f;
        for (uint32_t i = 0; i < count; i++) {
            float diff = fabsf(pred_lat[i] - tgt_lat[i]);
            sum += (diff < 1.0f) ? (0.5f * diff * diff) : (diff - 0.5f);
        }
        score = sum / (float)count;
    }
    return score;
}

static int parse_jsonl_window(MeghArena *arena, const char *line, size_t line_len,
                              uint32_t seq_len, uint32_t num_channels, float *out_win) {
    bool ok = false;
    MeghStr8 input = { (const uint8_t *)line, line_len };
    MeghJsonVal *root = megh_json_parse(arena, input, &ok);
    if (!ok || !root || root->type != MEGH_JSON_OBJECT) return 0;

    const MeghJsonVal *vals = megh_json_get(root, "values");
    if (vals && vals->type == MEGH_JSON_ARRAY) {
        size_t need = (size_t)seq_len * num_channels;
        if (megh_vec_len(vals->as.arr) != need) return 0;
        for (size_t i = 0; i < need; i++) {
            if (vals->as.arr[i]->type != MEGH_JSON_NUMBER) return 0;
            out_win[i] = (float)vals->as.arr[i]->as.number;
        }
        return 1;
    }

    const MeghJsonVal *win = megh_json_get(root, "window");
    if (win && win->type == MEGH_JSON_ARRAY && megh_vec_len(win->as.arr) == seq_len) {
        for (uint32_t t = 0; t < seq_len; t++) {
            const MeghJsonVal *row = win->as.arr[t];
            if (!row || row->type != MEGH_JSON_ARRAY || megh_vec_len(row->as.arr) != num_channels) {
                return 0;
            }
            for (uint32_t c = 0; c < num_channels; c++) {
                if (row->as.arr[c]->type != MEGH_JSON_NUMBER) return 0;
                out_win[t * num_channels + c] = (float)row->as.arr[c]->as.number;
            }
        }
        return 1;
    }
    return 0;
}

typedef struct {
    const JepaModel *model;
    MeghArena *arena;
    float *win_buf;
    uint64_t requests_total;
    uint64_t anomalies_total;
    float last_score;
    double last_latency_us;
} DaemonState;

static void handle_health(const MeghHttpReq *req, MeghArena *arena,
                          MeghStr8 *out_status, MeghStr8 *out_body, void *ud) {
    (void)req;
    DaemonState *st = (DaemonState *)ud;
    *out_status = MEGH_STR("200 OK");
    *out_body = megh_str8_fmt(
        arena,
        "{\"status\":\"ok\",\"seq_len\":%u,\"num_channels\":%u,\"threshold\":%.6f,"
        "\"requests_total\":%llu,\"anomalies_total\":%llu}\n",
        st->model->hdr.seq_len,
        st->model->hdr.num_channels,
        st->model->hdr.threshold,
        (unsigned long long)st->requests_total,
        (unsigned long long)st->anomalies_total);
}

static void handle_metrics(const MeghHttpReq *req, MeghArena *arena,
                           MeghStr8 *out_status, MeghStr8 *out_body, void *ud) {
    (void)req;
    DaemonState *st = (DaemonState *)ud;
    *out_status = MEGH_STR("200 OK");
    *out_body = megh_str8_fmt(
        arena,
        "# TYPE jepa_windows_total counter\njepa_windows_total %llu\n"
        "# TYPE jepa_anomalies_total counter\njepa_anomalies_total %llu\n"
        "# TYPE jepa_last_score gauge\njepa_last_score %.6f\n"
        "# TYPE jepa_threshold gauge\njepa_threshold %.6f\n"
        "# TYPE jepa_last_latency_us gauge\njepa_last_latency_us %.1f\n",
        (unsigned long long)st->requests_total,
        (unsigned long long)st->anomalies_total,
        st->last_score,
        st->model->hdr.threshold,
        st->last_latency_us);
}

static void handle_score(const MeghHttpReq *req, MeghArena *arena,
                         MeghStr8 *out_status, MeghStr8 *out_body, void *ud) {
    DaemonState *st = (DaemonState *)ud;
    if (!parse_jsonl_window(arena, (const char *)req->body.data, req->body.len,
                            st->model->hdr.seq_len, st->model->hdr.num_channels, st->win_buf)) {
        *out_status = MEGH_STR("400 Bad Request");
        *out_body = MEGH_STR("{\"error\":\"expected JSON with window[128][6] or values[768]\"}\n");
        return;
    }

    double t0 = now_sec();
    float s = score_window(st->arena, st->model, st->win_buf, 4);
    double us = (now_sec() - t0) * 1e6;
    bool is_anom = (s > st->model->hdr.threshold);

    st->requests_total++;
    if (is_anom) st->anomalies_total++;
    st->last_score = s;
    st->last_latency_us = us;

    *out_status = MEGH_STR("200 OK");
    *out_body = megh_str8_fmt(
        arena,
        "{\"score\":%.6f,\"threshold\":%.6f,\"anomaly\":%s,\"latency_us\":%.1f}\n",
        s, st->model->hdr.threshold, is_anom ? "true" : "false", us);
}

static size_t parse_content_length(const char *hdr_buf, size_t hdr_len) {
    for (size_t i = 0; i + 15 < hdr_len; i++) {
        if ((hdr_buf[i] == 'C' || hdr_buf[i] == 'c') &&
            (hdr_buf[i + 7] == '-' || hdr_buf[i + 7] == '-') &&
            (hdr_buf[i + 8] == 'L' || hdr_buf[i + 8] == 'l')) {
            if (strncmp(hdr_buf + i, "Content-Length:", 15) == 0 ||
                strncmp(hdr_buf + i, "content-length:", 15) == 0) {
                return (size_t)strtoull(hdr_buf + i + 15, NULL, 10);
            }
        }
    }
    return 0;
}

static int run_http_daemon(MeghArena *model_arena, MeghArena *arena, const JepaModel *model, const char *bind_addr) {
    char host[128] = "127.0.0.1";
    uint16_t port = 8080;
    const char *colon = strchr(bind_addr, ':');
    if (colon) {
        size_t hlen = (size_t)(colon - bind_addr);
        if (hlen > 0 && hlen < sizeof(host)) {
            memcpy(host, bind_addr, hlen);
            host[hlen] = '\0';
        }
        port = (uint16_t)atoi(colon + 1);
    } else {
        port = (uint16_t)atoi(bind_addr);
    }

    if (!megh_net_init()) {
        fprintf(stderr, "Failed to initialize networking\n");
        return 1;
    }

    MeghSock listener = megh_tcp_listen(host, port, 64);
    if (listener.fd == MEGH_SOCK_INVALID.fd) {
        fprintf(stderr, "Failed to listen on %s:%u\n", host, (unsigned)port);
        megh_net_shutdown();
        return 1;
    }

    size_t win_floats = (size_t)model->hdr.seq_len * model->hdr.num_channels;
    DaemonState state = {
        .model = model,
        .arena = arena,
        .win_buf = (float *)megh_arena_alloc(model_arena, win_floats * sizeof(float)),
        .requests_total = 0,
        .anomalies_total = 0,
        .last_score = 0.0f,
        .last_latency_us = 0.0,
    };

    MeghHttpRouter *router = megh_http_router_create(model_arena);
    megh_http_route(router, "GET", "/health", handle_health, &state);
    megh_http_route(router, "GET", "/metrics", handle_metrics, &state);
    megh_http_route(router, "POST", "/score", handle_score, &state);

    char *rx_buf = (char *)megh_arena_alloc(model_arena, 256 * 1024);
    printf("jepa-telemetry C11 daemon listening on http://%s:%u (/health, /metrics, POST /score)\n",
           host, (unsigned)port);
    fflush(stdout);

    for (;;) {
        MeghSock client = megh_tcp_accept(listener);
        if (client.fd == MEGH_SOCK_INVALID.fd) continue;

        size_t total = 0;
        size_t expected = 0;
        int found_hdr = 0;
        while (total + 1 < 256 * 1024) {
            ptrdiff_t n = megh_sock_read(client, rx_buf + total, (256 * 1024 - 1) - total);
            if (n <= 0) break;
            total += (size_t)n;
            rx_buf[total] = '\0';
            if (!found_hdr) {
                char *sep = strstr(rx_buf, "\r\n\r\n");
                if (sep) {
                    found_hdr = 1;
                    size_t hdr_len = (size_t)(sep - rx_buf) + 4;
                    expected = hdr_len + parse_content_length(rx_buf, hdr_len);
                }
            }
            if (found_hdr && total >= expected) break;
        }

        if (total > 0) {
            MEGH_SCRATCH_SCOPE(arena) {
                MeghHttpReq req;
                MeghStr8 raw = { (const uint8_t *)rx_buf, total };
                MeghStr8 resp = MEGH_STR("");
                if (megh_http_parse_request(arena, raw, &req) &&
                    megh_http_dispatch(router, &req, arena, &resp)) {
                    megh_sock_write(client, resp.data, resp.len);
                } else {
                    const char *not_found = "HTTP/1.1 404 Not Found\r\nContent-Length: 10\r\nConnection: close\r\n\r\nNot Found\n";
                    megh_sock_write(client, not_found, strlen(not_found));
                }
            }
        }
        megh_sock_close(client);
    }

    megh_sock_close(listener);
    megh_net_shutdown();
    return 0;
}

#ifndef JEPA_NO_MAIN
int main(int argc, char **argv) {
    const char *model_path = "artifacts/telemetry.jepa";
    const char *verify_path = NULL;
    const char *jsonl_path = NULL;
    const char *serve_addr = NULL;
    int iters = 200;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--verify") == 0 && i + 1 < argc) {
            verify_path = argv[++i];
        } else if (strcmp(argv[i], "--score-jsonl") == 0 && i + 1 < argc) {
            jsonl_path = argv[++i];
        } else if (strcmp(argv[i], "--serve") == 0 && i + 1 < argc) {
            serve_addr = argv[++i];
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = atoi(argv[++i]);
        }
    }

    MeghArena *model_arena = megh_arena_create(8 * 1024 * 1024);
    MeghArena *arena = megh_arena_create(4 * 1024 * 1024);
    JepaModel model;
    if (!load_jepa_model(model_arena, model_path, &model)) {
        return 1;
    }

    if (serve_addr) {
        return run_http_daemon(model_arena, arena, &model, serve_addr);
    }

    size_t win_floats = (size_t)model.hdr.seq_len * model.hdr.num_channels;

    if (jsonl_path) {
        FILE *jf = fopen(jsonl_path, "rb");
        if (!jf) {
            fprintf(stderr, "Cannot open JSONL file: %s\n", jsonl_path);
            return 1;
        }
        char *line_buf = (char *)megh_arena_alloc(model_arena, 256 * 1024);
        float *win = (float *)megh_arena_alloc(model_arena, win_floats * sizeof(float));
        size_t idx = 0;
        while (fgets(line_buf, 256 * 1024, jf)) {
            size_t len = strlen(line_buf);
            while (len > 0 && (line_buf[len - 1] == '\n' || line_buf[len - 1] == '\r')) len--;
            if (len == 0) continue;
            MEGH_SCRATCH_SCOPE(arena) {
                if (parse_jsonl_window(arena, line_buf, len,
                                       model.hdr.seq_len, model.hdr.num_channels, win)) {
                    float s = score_window(arena, &model, win, 4);
                    printf("{\"window_idx\":%zu,\"score\":%.6f,\"threshold\":%.6f,\"anomaly\":%s}\n",
                           idx, s, model.hdr.threshold, (s > model.hdr.threshold) ? "true" : "false");
                } else {
                    fprintf(stderr, "Skipping invalid window at line %zu\n", idx);
                }
            }
            idx++;
        }
        fclose(jf);
        megh_arena_destroy(arena);
        megh_arena_destroy(model_arena);
        return 0;
    }

    if (verify_path) {
        FILE *vf = fopen(verify_path, "rb");
        if (!vf) {
            fprintf(stderr, "Cannot open verify input: %s\n", verify_path);
            return 1;
        }
        float *win = (float *)megh_arena_alloc(arena, win_floats * sizeof(float));
        if (fread(win, sizeof(float), win_floats, vf) != win_floats) {
            fclose(vf);
            return 1;
        }
        fclose(vf);
        float s = score_window(arena, &model, win, 4);
        printf("score=%.8f\n", s);
        megh_arena_destroy(arena);
        megh_arena_destroy(model_arena);
        return 0;
    }

    /* Stream synthetic windows through lock-free MeghRing and benchmark latency */
    MeghRing *ring = megh_ring_create(model_arena, 64);
    float *win = (float *)megh_arena_alloc(model_arena, win_floats * sizeof(float));
    for (size_t i = 0; i < win_floats; i++) {
        win[i] = 0.25f + 0.05f * sinf((float)i * 0.1f);
    }

    for (int i = 0; i < 10; i++) {
        (void)score_window(arena, &model, win, 4);
    }

    double t0 = now_sec();
    float last_score = 0.0f;
    for (int i = 0; i < iters; i++) {
        megh_ring_push(ring, win);
        void *item = NULL;
        if (megh_ring_pop(ring, &item)) {
            last_score = score_window(arena, &model, (const float *)item, 4);
        }
    }
    double elapsed = now_sec() - t0;
    double us_per_call = (elapsed / (double)iters) * 1e6;
    double win_per_sec = (double)iters / elapsed;

    printf("C11 megh runtime (batch=1, zero-malloc MeghArena + MeghRing): %.1f us/call | %.1f windows/s | sample_score=%.5f\n",
           us_per_call, win_per_sec, last_score);

    megh_arena_destroy(arena);
    megh_arena_destroy(model_arena);
    return 0;
}
#endif /* JEPA_NO_MAIN */
