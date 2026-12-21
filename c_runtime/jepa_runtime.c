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

#ifdef JEPA_QUIET
#define jepa_err(...) ((void)0)
#else
#define jepa_err(...) fprintf(stderr, __VA_ARGS__)
#endif

/* ------------------------------------------------------------------------ */
/* Limits. Anything outside these is rejected before memory is allocated.   */
/* ------------------------------------------------------------------------ */
#define JEPA_HORIZON 4u /* trailing patches scored (matches the Python default) */
#define JEPA_MAX_SEQ_LEN 4096u
#define JEPA_MAX_CHANNELS 256u
#define JEPA_MAX_DIM 1024u
#define JEPA_MAX_LAYERS 32u
#define JEPA_MAX_HEADS 64u
#define JEPA_HEADER_BYTES 44u /* 8 magic + 8*u32 + f32 threshold */
#define JEPA_LINE_CAP (256u * 1024u)
#define JEPA_RX_CAP (256u * 1024u)
#define JEPA_DEFAULT_IO_TIMEOUT_MS 2000
#define JEPA_REQ_DEADLINE_S 5.0
#define JEPA_MAX_ITERS 10000000

/*
 * isfinite()/isnan() are folded to constants under -ffast-math (finite-math-only),
 * so finiteness is checked on the IEEE-754 bit pattern instead.
 */
static int f32_is_finite(float x) {
    volatile float vx = x;
    uint32_t u;
    memcpy(&u, (const void *)&vx, sizeof u);
    return (u & 0x7f800000u) != 0x7f800000u;
}

static int f64_is_finite(double x) {
    volatile double vx = x;
    uint64_t u;
    memcpy(&u, (const void *)&vx, sizeof u);
    return (u & 0x7ff0000000000000ull) != 0x7ff0000000000000ull;
}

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
    /* Optional v2 latent Mahalanobis parameters */
    int has_maha;
    float *maha_mean;
    float *maha_inv_cov;
} JepaModel;

/* ------------------------------------------------------------------------ */
/* .jepa loader: validate the header, then require the exact file size.     */
/* ------------------------------------------------------------------------ */
static uint64_t n_linear(uint64_t out, uint64_t in) { return out * in + out; }
static uint64_t n_ln(uint64_t d) { return 2 * d; }

static uint64_t n_encoder(uint64_t layers, uint64_t d) {
    uint64_t per_layer = n_ln(d) + 3 * d * d + 3 * d + n_linear(d, d) + n_ln(d) +
                         n_linear(4 * d, d) + n_linear(d, 4 * d);
    return layers * per_layer + n_ln(d);
}

static uint64_t jepa_expected_floats(const JepaHeader *h, int has_maha) {
    uint64_t P = (uint64_t)h->patch_size * h->num_channels;
    uint64_t D = h->d_model, DP = h->predictor_dim, N = h->num_patches;
    uint64_t branch = n_linear(D, P) + n_ln(D) + N * D + n_encoder(h->encoder_layers, D);
    uint64_t total = 2 * branch + n_linear(DP, D) + DP + N * DP +
                     n_encoder(h->predictor_layers, DP) + n_linear(D, DP);
    if (has_maha) {
        total += D + D * D;
    }
    return total;
}

static int jepa_header_valid(const JepaHeader *h) {
    if (h->seq_len == 0 || h->seq_len > JEPA_MAX_SEQ_LEN) return 0;
    if (h->patch_size == 0 || h->patch_size > h->seq_len || h->seq_len % h->patch_size != 0) return 0;
    if (h->num_channels == 0 || h->num_channels > JEPA_MAX_CHANNELS) return 0;
    if (h->d_model == 0 || h->d_model > JEPA_MAX_DIM) return 0;
    if (h->predictor_dim == 0 || h->predictor_dim > JEPA_MAX_DIM) return 0;
    if (h->n_heads == 0 || h->n_heads > JEPA_MAX_HEADS) return 0;
    if (h->d_model % h->n_heads != 0 || h->predictor_dim % h->n_heads != 0) return 0;
    if (h->encoder_layers == 0 || h->encoder_layers > JEPA_MAX_LAYERS) return 0;
    if (h->predictor_layers == 0 || h->predictor_layers > JEPA_MAX_LAYERS) return 0;
    if (h->num_patches <= JEPA_HORIZON) return 0; /* need >=1 context patch */
    if (!f32_is_finite(h->threshold) || h->threshold < 0.0f) return 0;
    return 1;
}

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

static int load_jepa_model_fp(MeghArena *arena, FILE *f, JepaModel *m) {
    memset(m, 0, sizeof *m);

    if (fseek(f, 0, SEEK_END) != 0) return 0;
    long fsz = ftell(f);
    if (fsz < (long)JEPA_HEADER_BYTES || fseek(f, 0, SEEK_SET) != 0) {
        jepa_err("Model file too small or unreadable\n");
        return 0;
    }

    char magic[8];
    if (fread(magic, 1, 8, f) != 8) {
        jepa_err("Invalid JEPA magic header\n");
        return 0;
    }
    int has_maha = 0;
    if (memcmp(magic, "JEPA0002", 8) == 0) {
        has_maha = 1;
    } else if (memcmp(magic, "JEPA0001", 8) != 0) {
        jepa_err("Invalid JEPA magic header\n");
        return 0;
    }
    m->has_maha = has_maha;

    uint32_t meta[8];
    uint32_t thresh_bits = 0;
    if (fread(meta, sizeof(uint32_t), 8, f) != 8 || fread(&thresh_bits, sizeof(uint32_t), 1, f) != 1) {
        return 0;
    }
    if ((thresh_bits & 0x7f800000u) == 0x7f800000u) {
        jepa_err("Invalid non-finite threshold in model header\n");
        return 0;
    }
    memcpy(&m->hdr.threshold, &thresh_bits, sizeof(float));

    m->hdr.seq_len = meta[0];
    m->hdr.patch_size = meta[1];
    m->hdr.num_channels = meta[2];
    m->hdr.d_model = meta[3];
    m->hdr.n_heads = meta[4];
    m->hdr.encoder_layers = meta[5];
    m->hdr.predictor_layers = meta[6];
    m->hdr.predictor_dim = meta[7];
    if (m->hdr.patch_size == 0) {
        jepa_err("Invalid model header (patch_size=0)\n");
        return 0;
    }
    m->hdr.num_patches = m->hdr.seq_len / m->hdr.patch_size;

    if (!jepa_header_valid(&m->hdr)) {
        jepa_err("Invalid or unsupported model header\n");
        return 0;
    }

    uint64_t expected = (uint64_t)JEPA_HEADER_BYTES + 4ull * jepa_expected_floats(&m->hdr, has_maha);
    if ((uint64_t)fsz != expected) {
        jepa_err("Model file is %ld bytes but its header implies %llu\n", fsz, (unsigned long long)expected);
        return 0;
    }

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
    if (ok && has_maha) {
        m->maha_mean = read_f32(arena, f, D);
        m->maha_inv_cov = read_f32(arena, f, (size_t)D * D);
        ok &= (m->maha_mean != NULL && m->maha_inv_cov != NULL);
        if (ok) {
            for (uint32_t i = 0; i < D; i++) {
                if (!f32_is_finite(m->maha_mean[i])) return 0;
            }
            for (size_t i = 0; i < (size_t)D * D; i++) {
                if (!f32_is_finite(m->maha_inv_cov[i])) return 0;
            }
        }
    }
    return ok;
}

static int load_jepa_model(MeghArena *arena, const char *path, JepaModel *m) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        jepa_err("Failed to open model file: %s\n", path);
        return 0;
    }
    int ok = load_jepa_model_fp(arena, f, m);
    fclose(f);
    return ok;
}

/* ------------------------------------------------------------------------ */
/* Inference                                                                */
/* ------------------------------------------------------------------------ */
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

static int encoder_fwd(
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
    if (!normed || !qkv || !attn_ctx || !proj || !ffn_h || !scores) return 0;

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
    return 1;
}

static int score_window_inner(
    MeghArena *arena,
    const JepaModel *m,
    const float *window,
    uint32_t horizon_patches,
    float *out_score
) {
    uint32_t N = m->hdr.num_patches;
    uint32_t split = N - horizon_patches;
    uint32_t D = m->hdr.d_model;
    uint32_t DP = m->hdr.predictor_dim;

    if (m->has_maha) {
        float *tgt_tok = (float *)megh_arena_alloc(arena, (size_t)N * D * sizeof(float));
        float *tgt_all = (float *)megh_arena_alloc(arena, (size_t)N * D * sizeof(float));
        double *diff = (double *)megh_arena_alloc(arena, (size_t)D * sizeof(double));
        if (!tgt_tok || !tgt_all || !diff) return 0;
        linear_fwd(window, &m->tgt_tok_proj, N, tgt_tok);
        layernorm_fwd(tgt_tok, m->tgt_tok_norm.w, m->tgt_tok_norm.b, N, D, tgt_all);
        for (uint32_t i = 0; i < N * D; i++) tgt_all[i] += m->tgt_pos[i];
        if (!encoder_fwd(arena, &m->tgt_enc, m->hdr.n_heads, N, D, tgt_all)) return 0;

        double max_dist = 0.0;
        for (uint32_t p = 0; p < horizon_patches; p++) {
            const float *z = tgt_all + (size_t)(split + p) * D;
            for (uint32_t i = 0; i < D; i++) {
                diff[i] = (double)z[i] - (double)m->maha_mean[i];
            }
            double dist = 0.0;
            for (uint32_t i = 0; i < D; i++) {
                const float *row = m->maha_inv_cov + (size_t)i * D;
                double row_dot = 0.0;
                for (uint32_t j = 0; j < D; j++) {
                    row_dot += (double)row[j] * diff[j];
                }
                dist += diff[i] * row_dot;
            }
            if (p == 0 || dist > max_dist) max_dist = dist;
        }
        *out_score = (float)max_dist;
        return 1;
    }

    /* 1. Context encoder on [0..split) */
    float *ctx_tok = (float *)megh_arena_alloc(arena, (size_t)split * D * sizeof(float));
    float *ctx_norm = (float *)megh_arena_alloc(arena, (size_t)split * D * sizeof(float));
    if (!ctx_tok || !ctx_norm) return 0;
    linear_fwd(window, &m->ctx_tok_proj, split, ctx_tok);
    layernorm_fwd(ctx_tok, m->ctx_tok_norm.w, m->ctx_tok_norm.b, split, D, ctx_norm);
    for (uint32_t i = 0; i < split * D; i++) ctx_norm[i] += m->ctx_pos[i];
    if (!encoder_fwd(arena, &m->ctx_enc, m->hdr.n_heads, split, D, ctx_norm)) return 0;

    /* 2. Target EMA encoder on all N patches, take [split..N) */
    float *tgt_tok = (float *)megh_arena_alloc(arena, (size_t)N * D * sizeof(float));
    float *tgt_all = (float *)megh_arena_alloc(arena, (size_t)N * D * sizeof(float));
    float *tgt_lat = (float *)megh_arena_alloc(arena, (size_t)horizon_patches * D * sizeof(float));
    if (!tgt_tok || !tgt_all || !tgt_lat) return 0;
    linear_fwd(window, &m->tgt_tok_proj, N, tgt_tok);
    layernorm_fwd(tgt_tok, m->tgt_tok_norm.w, m->tgt_tok_norm.b, N, D, tgt_all);
    for (uint32_t i = 0; i < N * D; i++) tgt_all[i] += m->tgt_pos[i];
    if (!encoder_fwd(arena, &m->tgt_enc, m->hdr.n_heads, N, D, tgt_all)) return 0;
    layernorm_fwd(tgt_all + split * D, NULL, NULL, horizon_patches, D, tgt_lat);

    /* 3. Predictor on [ctx_latents, mask_tokens] */
    float *pred_seq = (float *)megh_arena_alloc(arena, (size_t)N * DP * sizeof(float));
    float *pred_raw = (float *)megh_arena_alloc(arena, (size_t)horizon_patches * D * sizeof(float));
    float *pred_lat = (float *)megh_arena_alloc(arena, (size_t)horizon_patches * D * sizeof(float));
    if (!pred_seq || !pred_raw || !pred_lat) return 0;
    linear_fwd(ctx_norm, &m->pred_in, split, pred_seq);
    for (uint32_t i = 0; i < split * DP; i++) pred_seq[i] += m->pred_pos[i];
    for (uint32_t p = 0; p < horizon_patches; p++) {
        float *dst = pred_seq + (split + p) * DP;
        const float *pos = m->pred_pos + (split + p) * DP;
        for (uint32_t d = 0; d < DP; d++) dst[d] = m->mask_token[d] + pos[d];
    }
    if (!encoder_fwd(arena, &m->pred_enc, m->hdr.n_heads, N, DP, pred_seq)) return 0;

    linear_fwd(pred_seq + split * DP, &m->pred_out, horizon_patches, pred_raw);
    layernorm_fwd(pred_raw, NULL, NULL, horizon_patches, D, pred_lat);

    /* 4. Smooth L1 anomaly score */
    uint32_t count = horizon_patches * D;
    float sum = 0.0f;
    for (uint32_t i = 0; i < count; i++) {
        float diff = fabsf(pred_lat[i] - tgt_lat[i]);
        sum += (diff < 1.0f) ? (0.5f * diff * diff) : (diff - 0.5f);
    }
    *out_score = sum / (float)count;
    return 1;
}

/* Returns 1 and writes *out_score on success; 0 on allocation failure or a non-finite score. */
static int score_window(
    MeghArena *arena,
    const JepaModel *m,
    const float *window,
    uint32_t horizon_patches,
    float *out_score
) {
    if (horizon_patches == 0 || horizon_patches >= m->hdr.num_patches) return 0;
    MeghTemp tmp = megh_temp_begin(arena);
    int ok = score_window_inner(arena, m, window, horizon_patches, out_score);
    megh_temp_end(tmp);
    return ok && f32_is_finite(*out_score);
}

/* ------------------------------------------------------------------------ */
/* Input parsing                                                            */
/* ------------------------------------------------------------------------ */
static int json_num_to_f32(const MeghJsonVal *v, float *out) {
    if (!v || v->type != MEGH_JSON_NUMBER) return 0;
    double d = v->as.number;
    if (!f64_is_finite(d) || d > 3.0e38 || d < -3.0e38) return 0; /* inf/NaN/float overflow */
    *out = (float)d;
    return 1;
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
            if (!json_num_to_f32(vals->as.arr[i], &out_win[i])) return 0;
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
                if (!json_num_to_f32(row->as.arr[c], &out_win[t * num_channels + c])) return 0;
            }
        }
        return 1;
    }
    return 0;
}

/* ------------------------------------------------------------------------ */
/* HTTP daemon                                                              */
/* ------------------------------------------------------------------------ */
#include <stdarg.h>
#include <stdatomic.h>
#ifndef _WIN32
#define JEPA_THREADS 1
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <unistd.h>
#endif

#define JEPA_LAT_BUCKETS 8
#define JEPA_RATIO_BUCKETS 6
static const uint64_t k_lat_le_us[JEPA_LAT_BUCKETS] = {250, 500, 1000, 2000, 5000, 10000, 50000, 250000};
static const double k_ratio_le[JEPA_RATIO_BUCKETS] = {0.25, 0.5, 1.0, 2.0, 4.0, 8.0};

#define ADD(x, n) atomic_fetch_add_explicit(&(x), (n), memory_order_relaxed)
#define LOAD(x) atomic_load_explicit(&(x), memory_order_relaxed)

typedef struct {
    int workers;             /* request-handling threads */
    int queue_cap;           /* accepted connections allowed to wait for a worker */
    int io_timeout_ms;       /* per recv/send timeout */
    int request_deadline_ms; /* total time a client may take to deliver one request */
    int queue_timeout_ms;    /* connections that waited longer than this are shed (stale) */
    int drain_delay_ms;      /* after SIGTERM: keep serving while /ready reports 503 */
    const char *token;       /* optional bearer token for /score and /metrics */
} DaemonCfg;

typedef struct {
    _Atomic uint64_t connections, requests, anomalies, rejected, timeouts, auth_failures;
    _Atomic uint64_t shed_full, shed_stale, in_flight;
    _Atomic int queue_depth;
    _Atomic int draining;
    _Atomic uint32_t last_score_bits;
    _Atomic uint64_t last_latency_us;
    _Atomic uint64_t lat_bucket[JEPA_LAT_BUCKETS + 1];
    _Atomic uint64_t lat_sum_us, lat_count;
    _Atomic uint64_t ratio_bucket[JEPA_RATIO_BUCKETS + 1];
} DaemonStats;

static DaemonStats g_stats; /* zero-initialised */

typedef struct {
    const JepaModel *model;
    DaemonStats *st;
    const DaemonCfg *cfg;
    double t_start;
} DaemonCtx;

static void log_event(const char *event, const char *fmt, ...) {
    char fields[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(fields, sizeof fields, fmt, ap);
    va_end(ap);
    fprintf(stderr, "{\"ts\":%.3f,\"event\":\"%s\"%s%s}\n", now_sec(), event, fields[0] ? "," : "", fields);
}

static int auth_ok(const DaemonCtx *c, const MeghHttpReq *req) {
    if (!c->cfg->token) return 1;
    bool found = false;
    const char *v = (const char *)megh_map_get(req->headers, MEGH_STR("authorization"), &found);
    if (!found || !v) return 0;
    size_t i = 0;
    while (v[i] == ' ') i++;
    static const char bearer[] = "Bearer ";
    for (size_t k = 0; k + 1 < sizeof bearer; k++) {
        char x = v[i + k];
        if (x >= 'A' && x <= 'Z') x = (char)(x + 32);
        char y = bearer[k];
        if (y >= 'A' && y <= 'Z') y = (char)(y + 32);
        if (x != y) return 0;
    }
    const char *got = v + i + 7;
    size_t tl = strlen(c->cfg->token), gl = strlen(got);
    unsigned diff = (unsigned)(tl != gl);  /* constant-time compare over the token length */
    for (size_t k = 0; k < tl; k++) {
        diff |= (unsigned char)c->cfg->token[k] ^ (unsigned char)(k < gl ? got[k] : 0);
    }
    return diff == 0;
}

static void handle_health(const MeghHttpReq *req, MeghArena *arena,
                          MeghStr8 *out_status, MeghStr8 *out_body, void *ud) {
    (void)req;
    DaemonCtx *c = (DaemonCtx *)ud;
    *out_status = MEGH_STR("200 OK");
    *out_body = megh_str8_fmt(
        arena,
        "{\"status\":\"ok\",\"seq_len\":%u,\"num_channels\":%u,\"threshold\":%.6f,"
        "\"requests_total\":%llu,\"anomalies_total\":%llu,\"rejected_total\":%llu}\n",
        c->model->hdr.seq_len, c->model->hdr.num_channels, c->model->hdr.threshold,
        (unsigned long long)LOAD(c->st->requests), (unsigned long long)LOAD(c->st->anomalies),
        (unsigned long long)LOAD(c->st->rejected));
}

/* Readiness: not ready while draining or when the connection queue is >90% full. */
static void handle_ready(const MeghHttpReq *req, MeghArena *arena,
                         MeghStr8 *out_status, MeghStr8 *out_body, void *ud) {
    (void)req; (void)arena;
    DaemonCtx *c = (DaemonCtx *)ud;
    int depth = atomic_load_explicit(&c->st->queue_depth, memory_order_relaxed);
    int draining = atomic_load_explicit(&c->st->draining, memory_order_relaxed);
    if (draining || depth * 10 > c->cfg->queue_cap * 9) {
        *out_status = MEGH_STR("503 Service Unavailable");
        *out_body = MEGH_STR("{\"status\":\"not_ready\"}\n");
    } else {
        *out_status = MEGH_STR("200 OK");
        *out_body = MEGH_STR("{\"status\":\"ready\"}\n");
    }
}

static void mappend(char *buf, size_t cap, size_t *n, const char *fmt, ...) {
    if (*n >= cap) return;
    va_list ap;
    va_start(ap, fmt);
    int w = vsnprintf(buf + *n, cap - *n, fmt, ap);
    va_end(ap);
    if (w > 0) *n = (*n + (size_t)w < cap) ? *n + (size_t)w : cap - 1;
}

static long read_rss_bytes(void) {
#ifdef __linux__
    FILE *f = fopen("/proc/self/statm", "r");
    if (!f) return -1;
    long pages_total = 0, pages_res = 0;
    int ok = fscanf(f, "%ld %ld", &pages_total, &pages_res);
    fclose(f);
    return ok == 2 ? pages_res * (long)sysconf(_SC_PAGESIZE) : -1;
#else
    return -1;
#endif
}

static void handle_metrics(const MeghHttpReq *req, MeghArena *arena,
                           MeghStr8 *out_status, MeghStr8 *out_body, void *ud) {
    DaemonCtx *c = (DaemonCtx *)ud;
    DaemonStats *st = c->st;
    if (!auth_ok(c, req)) {
        ADD(st->auth_failures, 1);
        *out_status = MEGH_STR("401 Unauthorized");
        *out_body = MEGH_STR("{\"error\":\"missing or invalid bearer token\"}\n");
        return;
    }
    const size_t cap = 8192;
    char *buf = (char *)megh_arena_alloc(arena, cap);
    if (!buf) {
        *out_status = MEGH_STR("500 Internal Server Error");
        *out_body = MEGH_STR("");
        return;
    }
    size_t n = 0;
    float last_score;
    uint32_t bits = atomic_load_explicit(&st->last_score_bits, memory_order_relaxed);
    memcpy(&last_score, &bits, sizeof last_score);

    mappend(buf, cap, &n, "# TYPE jepa_windows_total counter\njepa_windows_total %llu\n", (unsigned long long)LOAD(st->requests));
    mappend(buf, cap, &n, "# TYPE jepa_anomalies_total counter\njepa_anomalies_total %llu\n", (unsigned long long)LOAD(st->anomalies));
    mappend(buf, cap, &n, "# TYPE jepa_rejected_total counter\njepa_rejected_total %llu\n", (unsigned long long)LOAD(st->rejected));
    mappend(buf, cap, &n, "# TYPE jepa_connections_total counter\njepa_connections_total %llu\n", (unsigned long long)LOAD(st->connections));
    mappend(buf, cap, &n, "# TYPE jepa_shed_total counter\njepa_shed_total{reason=\"queue_full\"} %llu\njepa_shed_total{reason=\"stale\"} %llu\n",
            (unsigned long long)LOAD(st->shed_full), (unsigned long long)LOAD(st->shed_stale));
    mappend(buf, cap, &n, "# TYPE jepa_request_timeouts_total counter\njepa_request_timeouts_total %llu\n", (unsigned long long)LOAD(st->timeouts));
    mappend(buf, cap, &n, "# TYPE jepa_auth_failures_total counter\njepa_auth_failures_total %llu\n", (unsigned long long)LOAD(st->auth_failures));
    mappend(buf, cap, &n, "# TYPE jepa_in_flight gauge\njepa_in_flight %llu\n", (unsigned long long)LOAD(st->in_flight));
    mappend(buf, cap, &n, "# TYPE jepa_queue_depth gauge\njepa_queue_depth %d\n", atomic_load_explicit(&st->queue_depth, memory_order_relaxed));
    mappend(buf, cap, &n, "# TYPE jepa_queue_capacity gauge\njepa_queue_capacity %d\n# TYPE jepa_workers gauge\njepa_workers %d\n", c->cfg->queue_cap, c->cfg->workers);
    mappend(buf, cap, &n, "# TYPE jepa_last_score gauge\njepa_last_score %.6f\n", (double)last_score);
    mappend(buf, cap, &n, "# TYPE jepa_threshold gauge\njepa_threshold %.6f\n", (double)c->model->hdr.threshold);
    mappend(buf, cap, &n, "# TYPE jepa_last_latency_us gauge\njepa_last_latency_us %.1f\n", (double)LOAD(st->last_latency_us));
    mappend(buf, cap, &n, "# TYPE jepa_uptime_seconds gauge\njepa_uptime_seconds %.1f\n", now_sec() - c->t_start);
    long rss = read_rss_bytes();
    if (rss >= 0) mappend(buf, cap, &n, "# TYPE process_resident_memory_bytes gauge\nprocess_resident_memory_bytes %ld\n", rss);

    mappend(buf, cap, &n, "# TYPE jepa_score_latency_seconds histogram\n");
    uint64_t cum = 0;
    for (int i = 0; i < JEPA_LAT_BUCKETS; i++) {
        cum += LOAD(st->lat_bucket[i]);
        mappend(buf, cap, &n, "jepa_score_latency_seconds_bucket{le=\"%g\"} %llu\n", (double)k_lat_le_us[i] * 1e-6, (unsigned long long)cum);
    }
    cum += LOAD(st->lat_bucket[JEPA_LAT_BUCKETS]);
    mappend(buf, cap, &n, "jepa_score_latency_seconds_bucket{le=\"+Inf\"} %llu\njepa_score_latency_seconds_sum %.6f\njepa_score_latency_seconds_count %llu\n",
            (unsigned long long)cum, (double)LOAD(st->lat_sum_us) * 1e-6, (unsigned long long)LOAD(st->lat_count));

    /* score / threshold: a drift signal (a rising median means the input distribution is moving) */
    mappend(buf, cap, &n, "# TYPE jepa_score_ratio histogram\n");
    cum = 0;
    for (int i = 0; i < JEPA_RATIO_BUCKETS; i++) {
        cum += LOAD(st->ratio_bucket[i]);
        mappend(buf, cap, &n, "jepa_score_ratio_bucket{le=\"%g\"} %llu\n", k_ratio_le[i], (unsigned long long)cum);
    }
    cum += LOAD(st->ratio_bucket[JEPA_RATIO_BUCKETS]);
    mappend(buf, cap, &n, "jepa_score_ratio_bucket{le=\"+Inf\"} %llu\njepa_score_ratio_count %llu\n", (unsigned long long)cum, (unsigned long long)cum);

    *out_status = MEGH_STR("200 OK");
    *out_body = (MeghStr8){(const uint8_t *)buf, n};
}

static void handle_score(const MeghHttpReq *req, MeghArena *arena,
                         MeghStr8 *out_status, MeghStr8 *out_body, void *ud) {
    DaemonCtx *c = (DaemonCtx *)ud;
    const JepaModel *m = c->model;
    DaemonStats *st = c->st;
    if (!auth_ok(c, req)) {
        ADD(st->auth_failures, 1);
        *out_status = MEGH_STR("401 Unauthorized");
        *out_body = MEGH_STR("{\"error\":\"missing or invalid bearer token\"}\n");
        return;
    }
    size_t win_floats = (size_t)m->hdr.seq_len * m->hdr.num_channels;
    float *win = (float *)megh_arena_alloc(arena, win_floats * sizeof(float));
    if (!win) {
        *out_status = MEGH_STR("500 Internal Server Error");
        *out_body = MEGH_STR("{\"error\":\"out of memory\"}\n");
        return;
    }
    if (!parse_jsonl_window(arena, (const char *)req->body.data, req->body.len,
                            m->hdr.seq_len, m->hdr.num_channels, win)) {
        ADD(st->rejected, 1);
        *out_status = MEGH_STR("400 Bad Request");
        *out_body = megh_str8_fmt(
            arena, "{\"error\":\"expected JSON with finite numbers in window[%u][%u] or values[%u]\"}\n",
            m->hdr.seq_len, m->hdr.num_channels, m->hdr.seq_len * m->hdr.num_channels);
        return;
    }

    double t0 = now_sec();
    float s = 0.0f;
    int ok = score_window(arena, m, win, JEPA_HORIZON, &s);
    uint64_t us = (uint64_t)((now_sec() - t0) * 1e6);
    if (!ok) {
        ADD(st->rejected, 1);
        *out_status = MEGH_STR("422 Unprocessable Entity");
        *out_body = MEGH_STR("{\"error\":\"score is not finite for this window\"}\n");
        return;
    }
    bool is_anom = (s > m->hdr.threshold);

    ADD(st->requests, 1);
    if (is_anom) ADD(st->anomalies, 1);
    uint32_t bits;
    memcpy(&bits, &s, sizeof bits);
    atomic_store_explicit(&st->last_score_bits, bits, memory_order_relaxed);
    atomic_store_explicit(&st->last_latency_us, us, memory_order_relaxed);
    int lb = JEPA_LAT_BUCKETS;
    for (int i = 0; i < JEPA_LAT_BUCKETS; i++) {
        if (us <= k_lat_le_us[i]) { lb = i; break; }
    }
    ADD(st->lat_bucket[lb], 1);
    ADD(st->lat_sum_us, us);
    ADD(st->lat_count, 1);
    double ratio = m->hdr.threshold > 0.0f ? (double)s / (double)m->hdr.threshold : (s > 0.0f ? 1e9 : 0.0);
    int rb = JEPA_RATIO_BUCKETS;
    for (int i = 0; i < JEPA_RATIO_BUCKETS; i++) {
        if (ratio <= k_ratio_le[i]) { rb = i; break; }
    }
    ADD(st->ratio_bucket[rb], 1);

    *out_status = MEGH_STR("200 OK");
    *out_body = megh_str8_fmt(
        arena, "{\"score\":%.6f,\"threshold\":%.6f,\"anomaly\":%s,\"latency_us\":%.1f}\n",
        s, m->hdr.threshold, is_anom ? "true" : "false", (double)us);
}

typedef struct {
    int ok;               /* 0 => malformed header block */
    int has_cl;
    int has_te;           /* Transfer-Encoding present: unsupported */
    uint64_t content_length;
} HttpHdrInfo;

static int ieq_n(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        char x = a[i], y = b[i];
        if (x >= 'A' && x <= 'Z') x = (char)(x + 32);
        if (y >= 'A' && y <= 'Z') y = (char)(y + 32);
        if (x != y) return 0;
    }
    return 1;
}

/* Header names are case-insensitive (RFC 9110); a duplicate, conflicting Content-Length is rejected. */
static HttpHdrInfo scan_headers(const char *buf, size_t hdr_len) {
    HttpHdrInfo r = {1, 0, 0, 0};
    size_t i = 0;
    while (i + 1 < hdr_len && !(buf[i] == '\r' && buf[i + 1] == '\n')) i++;
    i += 2; /* past the request line */

    while (i < hdr_len) {
        size_t e = i;
        while (e + 1 < hdr_len && !(buf[e] == '\r' && buf[e + 1] == '\n')) e++;
        if (e + 1 >= hdr_len) break;
        size_t line_len = e - i;
        if (line_len == 0) break; /* blank line: end of headers */

        const char *line = buf + i;
        if (line_len >= 15 && ieq_n(line, "content-length:", 15)) {
            size_t p = 15;
            while (p < line_len && (line[p] == ' ' || line[p] == '\t')) p++;
            uint64_t v = 0;
            size_t digits = 0;
            while (p < line_len && line[p] >= '0' && line[p] <= '9') {
                v = v * 10 + (uint64_t)(line[p] - '0');
                if (v > (1ull << 40)) { r.ok = 0; return r; }
                p++;
                digits++;
            }
            while (p < line_len && (line[p] == ' ' || line[p] == '\t')) p++;
            if (digits == 0 || p != line_len) { r.ok = 0; return r; }
            if (r.has_cl && r.content_length != v) { r.ok = 0; return r; }
            r.has_cl = 1;
            r.content_length = v;
        } else if (line_len >= 18 && ieq_n(line, "transfer-encoding:", 18)) {
            r.has_te = 1;
        }
        i = e + 2;
    }
    return r;
}

static void set_sock_timeouts(MeghSock s, int ms) {
    if (ms <= 0) return;
#ifdef _WIN32
    DWORD t = (DWORD)ms;
    setsockopt((SOCKET)s.fd, SOL_SOCKET, SO_RCVTIMEO, (const char *)&t, sizeof t);
    setsockopt((SOCKET)s.fd, SOL_SOCKET, SO_SNDTIMEO, (const char *)&t, sizeof t);
#else
    struct timeval tv;
    tv.tv_sec = ms / 1000;
    tv.tv_usec = (ms % 1000) * 1000;
    setsockopt((int)s.fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt((int)s.fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
#endif
}

static void write_all(MeghSock s, const void *buf, size_t len) {
    const char *p = (const char *)buf;
    while (len > 0) {
        ptrdiff_t n = megh_sock_write(s, p, len);
        if (n <= 0) return;
        p += n;
        len -= (size_t)n;
    }
}

static void send_simple(MeghSock s, const char *status, const char *extra_headers, const char *body) {
    char out[512];
    int n = snprintf(out, sizeof out,
                     "HTTP/1.1 %s\r\nContent-Type: text/plain\r\nContent-Length: %zu\r\n%s"
                     "Connection: close\r\n\r\n%s",
                     status, strlen(body), extra_headers ? extra_headers : "", body);
    if (n > 0 && (size_t)n < sizeof out) write_all(s, out, (size_t)n);
}

/* Reply to a connection without reading its request, then close it politely (FIN before close, so the
 * client sees the 503 rather than a reset). Never blocks for more than ~100 ms. */
static void shed_close(MeghSock s) {
    set_sock_timeouts(s, 100);
    send_simple(s, "503 Service Unavailable", "Retry-After: 1\r\n", "Overloaded, retry later\n");
#ifndef _WIN32
    shutdown((int)s.fd, SHUT_WR);
    char drain[1024];
    (void)recv((int)s.fd, drain, sizeof drain, MSG_DONTWAIT);
#endif
    megh_sock_close(s);
}

static int is_loopback_host(const char *h) {
    return strcmp(h, "127.0.0.1") == 0 || strcmp(h, "localhost") == 0 || strcmp(h, "::1") == 0;
}

typedef struct {
    const MeghHttpRouter *router;
    const DaemonCfg *cfg;
    MeghArena *arena;
    char *rx_buf;
} WorkerCtx;

static void handle_connection(WorkerCtx *w, MeghSock client) {
    set_sock_timeouts(client, w->cfg->io_timeout_ms);
    double t_start = now_sec();
    double deadline_s = (double)w->cfg->request_deadline_ms / 1000.0;
    char *rx_buf = w->rx_buf;
    size_t total = 0, expected = 0;
    int found_hdr = 0, reject = 0;

    while (total + 1 < JEPA_RX_CAP) {
        if (now_sec() - t_start > deadline_s) break; /* slow-client deadline */
        ptrdiff_t n = megh_sock_read(client, rx_buf + total, (JEPA_RX_CAP - 1) - total);
        if (n <= 0) break; /* closed, error, or SO_RCVTIMEO */
        total += (size_t)n;
        rx_buf[total] = '\0';
        if (!found_hdr) {
            char *sep = strstr(rx_buf, "\r\n\r\n");
            if (sep) {
                found_hdr = 1;
                size_t hdr_len = (size_t)(sep - rx_buf) + 4;
                HttpHdrInfo hi = scan_headers(rx_buf, hdr_len);
                if (!hi.ok) { reject = 400; break; }
                if (hi.has_te) { reject = 501; break; }
                if (hi.has_cl && hi.content_length > (uint64_t)(JEPA_RX_CAP - 1 - hdr_len)) {
                    reject = 413;
                    break;
                }
                expected = hdr_len + (hi.has_cl ? (size_t)hi.content_length : 0);
            }
        }
        if (found_hdr && total >= expected) break;
    }

    if (reject == 400) {
        send_simple(client, "400 Bad Request", NULL, "Bad Request\n");
    } else if (reject == 413) {
        send_simple(client, "413 Payload Too Large", NULL, "Payload Too Large\n");
    } else if (reject == 501) {
        send_simple(client, "501 Not Implemented", NULL, "Transfer-Encoding is not supported\n");
    } else if (total > 0 && (!found_hdr || total < expected)) {
        ADD(g_stats.timeouts, 1);
        send_simple(client, "408 Request Timeout", NULL, "Request Timeout\n");
    } else if (total > 0) {
        MeghArena *arena = w->arena; /* MEGH_SCRATCH_SCOPE needs a plain identifier */
        MEGH_SCRATCH_SCOPE(arena) {
            MeghHttpReq req;
            MeghStr8 raw = { (const uint8_t *)rx_buf, total };
            MeghStr8 resp = MEGH_STR("");
            if (!megh_http_parse_request(arena, raw, &req)) {
                send_simple(client, "400 Bad Request", NULL, "Bad Request\n");
            } else if (megh_http_dispatch(w->router, &req, arena, &resp)) {
                write_all(client, resp.data, resp.len);
            } else {
                send_simple(client, "404 Not Found", NULL, "Not Found\n");
            }
        }
    }
    megh_sock_close(client);
}

#ifdef JEPA_THREADS
typedef struct {
    MeghSock s;
    double t_accept;
} QItem;

typedef struct {
    QItem *items;
    int cap, head, count, closed;
    pthread_mutex_t mu;
    pthread_cond_t cv;
} ConnQueue;

static int queue_push(ConnQueue *q, QItem it) {
    pthread_mutex_lock(&q->mu);
    int ok = !q->closed && q->count < q->cap;
    if (ok) {
        q->items[(q->head + q->count) % q->cap] = it;
        q->count++;
        atomic_store_explicit(&g_stats.queue_depth, q->count, memory_order_relaxed);
        pthread_cond_signal(&q->cv);
    }
    pthread_mutex_unlock(&q->mu);
    return ok;
}

/* Blocks for an item; returns 0 once the queue is closed and empty. */
static int queue_pop(ConnQueue *q, QItem *out) {
    pthread_mutex_lock(&q->mu);
    while (q->count == 0 && !q->closed) pthread_cond_wait(&q->cv, &q->mu);
    int ok = q->count > 0;
    if (ok) {
        *out = q->items[q->head];
        q->head = (q->head + 1) % q->cap;
        q->count--;
        atomic_store_explicit(&g_stats.queue_depth, q->count, memory_order_relaxed);
    }
    pthread_mutex_unlock(&q->mu);
    return ok;
}

static void queue_close(ConnQueue *q) {
    pthread_mutex_lock(&q->mu);
    q->closed = 1;
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mu);
}

typedef struct {
    ConnQueue *q;
    const MeghHttpRouter *router;
    const DaemonCfg *cfg;
} WorkerArgs;

static void *worker_main(void *p) {
    WorkerArgs *a = (WorkerArgs *)p;
    WorkerCtx w;
    w.router = a->router;
    w.cfg = a->cfg;
    w.arena = megh_arena_create(2 * 1024 * 1024);
    w.rx_buf = (char *)malloc(JEPA_RX_CAP);
    if (!w.arena || !w.rx_buf) {
        log_event("worker_init_failed", "");
        free(w.rx_buf);
        return NULL;
    }
    QItem it;
    while (queue_pop(a->q, &it)) {
        if ((now_sec() - it.t_accept) * 1000.0 > (double)a->cfg->queue_timeout_ms) {
            ADD(g_stats.shed_stale, 1); /* waited too long: the client has likely given up; free the worker */
            shed_close(it.s);
            continue;
        }
        ADD(g_stats.in_flight, 1);
        handle_connection(&w, it.s);
        atomic_fetch_sub_explicit(&g_stats.in_flight, 1, memory_order_relaxed);
    }
    megh_arena_destroy(w.arena);
    free(w.rx_buf);
    return NULL;
}

static volatile sig_atomic_t g_stop = 0;
static void on_signal(int sig) { (void)sig; g_stop = 1; }
#endif /* JEPA_THREADS */

static int cpu_count(void) {
#ifdef JEPA_THREADS
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n < 1 ? 1 : (n > 64 ? 64 : (int)n);
#else
    return 1;
#endif
}

static int run_http_daemon(MeghArena *model_arena, const JepaModel *model,
                           const char *bind_addr, DaemonCfg *cfg) {
    char host[128] = "127.0.0.1";
    long port_l = 8080;
    const char *colon = strchr(bind_addr, ':');
    if (colon) {
        size_t hlen = (size_t)(colon - bind_addr);
        if (hlen > 0 && hlen < sizeof(host)) {
            memcpy(host, bind_addr, hlen);
            host[hlen] = '\0';
        }
        port_l = strtol(colon + 1, NULL, 10);
    } else {
        port_l = strtol(bind_addr, NULL, 10);
    }
    if (port_l < 1 || port_l > 65535) {
        fprintf(stderr, "Invalid port in --serve address: %s\n", bind_addr);
        return 1;
    }
    uint16_t port = (uint16_t)port_l;

    if (!is_loopback_host(host) && !cfg->token) {
        fprintf(stderr,
                "WARNING: binding to %s without --token-file/JEPA_TOKEN: /score and /metrics are unauthenticated "
                "and there is no TLS; keep it on loopback or behind a reverse proxy.\n", host);
    }
    if (!megh_net_init()) {
        fprintf(stderr, "Failed to initialize networking\n");
        return 1;
    }
    MeghSock listener = megh_tcp_listen(host, port, 1024);
    if (listener.fd == MEGH_SOCK_INVALID.fd) {
        fprintf(stderr, "Failed to listen on %s:%u\n", host, (unsigned)port);
        megh_net_shutdown();
        return 1;
    }

    static DaemonCtx ctx;
    ctx.model = model;
    ctx.st = &g_stats;
    ctx.cfg = cfg;
    ctx.t_start = now_sec();
    MeghHttpRouter *router = megh_http_router_create(model_arena);
    if (!router) {
        fprintf(stderr, "Out of memory while starting the daemon\n");
        return 1;
    }
    megh_http_route(router, "GET", "/health", handle_health, &ctx);
    megh_http_route(router, "GET", "/ready", handle_ready, &ctx);
    megh_http_route(router, "GET", "/metrics", handle_metrics, &ctx);
    megh_http_route(router, "POST", "/score", handle_score, &ctx);

#ifdef JEPA_THREADS
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_signal; /* no SA_RESTART: poll() must wake up */
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    ConnQueue q;
    memset(&q, 0, sizeof q);
    q.cap = cfg->queue_cap;
    q.items = (QItem *)calloc((size_t)q.cap, sizeof(QItem));
    pthread_mutex_init(&q.mu, NULL);
    pthread_cond_init(&q.cv, NULL);
    pthread_t *threads = (pthread_t *)calloc((size_t)cfg->workers, sizeof(pthread_t));
    WorkerArgs wa = { &q, router, cfg };
    if (!q.items || !threads) {
        fprintf(stderr, "Out of memory while starting the daemon\n");
        return 1;
    }

    sigset_t block, old;
    sigemptyset(&block);
    sigaddset(&block, SIGINT);
    sigaddset(&block, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &block, &old); /* workers inherit the mask: only the main thread handles signals */
    int started = 0;
    for (int i = 0; i < cfg->workers; i++) {
        if (pthread_create(&threads[i], NULL, worker_main, &wa) != 0) break;
        started++;
    }
    pthread_sigmask(SIG_SETMASK, &old, NULL);
    if (started != cfg->workers) {
        fprintf(stderr, "Failed to start %d worker threads (started %d)\n", cfg->workers, started);
        cfg->workers = started;
        if (started == 0) return 1;
    }

    log_event("start", "\"addr\":\"%s:%u\",\"workers\":%d,\"queue\":%d,\"queue_timeout_ms\":%d,\"request_deadline_ms\":%d,\"auth\":%s",
              host, (unsigned)port, cfg->workers, cfg->queue_cap, cfg->queue_timeout_ms, cfg->request_deadline_ms,
              cfg->token ? "true" : "false");
    printf("jepa-telemetry C11 daemon listening on http://%s:%u (/health, /ready, /metrics, POST /score)\n", host, (unsigned)port);
    fflush(stdout);

    double t_stop = 0.0, t_last_log = now_sec();
    uint64_t last_full = 0, last_stale = 0;
    struct pollfd pfd;
    pfd.fd = (int)listener.fd;
    pfd.events = POLLIN;
    for (;;) {
        if (g_stop && t_stop == 0.0) {
            t_stop = now_sec();
            atomic_store_explicit(&g_stats.draining, 1, memory_order_relaxed);
            log_event("shutdown_begin", "\"drain_delay_ms\":%d", cfg->drain_delay_ms);
        }
        if (t_stop != 0.0 && (now_sec() - t_stop) * 1000.0 >= (double)cfg->drain_delay_ms) break;

        double now = now_sec();
        if (now - t_last_log >= 1.0) { /* at most one shed summary per second */
            uint64_t f = LOAD(g_stats.shed_full), st = LOAD(g_stats.shed_stale);
            if (f != last_full || st != last_stale) {
                log_event("load_shed", "\"queue_full\":%llu,\"stale\":%llu,\"queue_depth\":%d",
                          (unsigned long long)(f - last_full), (unsigned long long)(st - last_stale),
                          atomic_load_explicit(&g_stats.queue_depth, memory_order_relaxed));
                last_full = f;
                last_stale = st;
            }
            t_last_log = now;
        }

        int r = poll(&pfd, 1, 200);
        if (r <= 0) continue; /* timeout, or EINTR from a signal */
        MeghSock client = megh_tcp_accept(listener);
        if (client.fd == MEGH_SOCK_INVALID.fd) {
            if (errno == EMFILE || errno == ENFILE) usleep(5000); /* out of fds: back off instead of spinning */
            continue;
        }
        ADD(g_stats.connections, 1);
        QItem it = { client, now_sec() };
        if (!queue_push(&q, it)) {
            ADD(g_stats.shed_full, 1);
            shed_close(client); /* bounded queue full: reject immediately instead of growing latency */
        }
    }

    megh_sock_close(listener);
    queue_close(&q);
    for (int i = 0; i < cfg->workers; i++) pthread_join(threads[i], NULL);
    log_event("shutdown_done",
              "\"requests\":%llu,\"anomalies\":%llu,\"rejected\":%llu,\"shed_full\":%llu,\"shed_stale\":%llu,\"timeouts\":%llu",
              (unsigned long long)LOAD(g_stats.requests), (unsigned long long)LOAD(g_stats.anomalies),
              (unsigned long long)LOAD(g_stats.rejected), (unsigned long long)LOAD(g_stats.shed_full),
              (unsigned long long)LOAD(g_stats.shed_stale), (unsigned long long)LOAD(g_stats.timeouts));
    free(threads);
    free(q.items);
    megh_net_shutdown();
    return 0;
#else
    /* Windows: single-threaded, sequential fallback (no worker pool, queue or signals). */
    WorkerCtx w;
    w.router = router;
    w.cfg = cfg;
    w.arena = megh_arena_create(2 * 1024 * 1024);
    w.rx_buf = (char *)malloc(JEPA_RX_CAP);
    if (!w.arena || !w.rx_buf) return 1;
    printf("jepa-telemetry C11 daemon listening on http://%s:%u (single-threaded)\n", host, (unsigned)port);
    fflush(stdout);
    for (;;) {
        MeghSock client = megh_tcp_accept(listener);
        if (client.fd == MEGH_SOCK_INVALID.fd) continue;
        ADD(g_stats.connections, 1);
        handle_connection(&w, client);
    }
#endif
}

/* ------------------------------------------------------------------------ */
/* CLI                                                                      */
/* ------------------------------------------------------------------------ */
static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void usage(void) {
    fprintf(stderr,
            "usage: jepa_runtime [--model FILE] [--score-jsonl FILE] [--verify WINDOW.bin] [--iters N]\n"
            "       jepa_runtime [--model FILE] --serve HOST:PORT [--workers N] [--queue N]\n"
            "                    [--queue-timeout-ms N] [--request-deadline-ms N] [--io-timeout-ms N]\n"
            "                    [--drain-delay-ms N] [--token-file FILE]   (or env JEPA_TOKEN)\n");
}

#ifndef JEPA_NO_MAIN
int main(int argc, char **argv) {
    const char *model_path = "artifacts/telemetry.jepa";
    const char *verify_path = NULL;
    const char *jsonl_path = NULL;
    const char *serve_addr = NULL;
    int iters = 200;
    DaemonCfg cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.workers = 0; /* 0 = one per online CPU */
    cfg.queue_cap = 0; /* 0 = auto: 32 waiting connections per worker (about 50 ms of queueing at ~600 req/s/core) */
    cfg.io_timeout_ms = JEPA_DEFAULT_IO_TIMEOUT_MS;
    cfg.request_deadline_ms = (int)(JEPA_REQ_DEADLINE_S * 1000.0);
    cfg.queue_timeout_ms = 250;
    cfg.drain_delay_ms = 0;
    const char *token_file = NULL;
    char token_buf[256];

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
        } else if (strcmp(argv[i], "--io-timeout-ms") == 0 && i + 1 < argc) {
            cfg.io_timeout_ms = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--workers") == 0 && i + 1 < argc) {
            cfg.workers = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--queue") == 0 && i + 1 < argc) {
            cfg.queue_cap = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--queue-timeout-ms") == 0 && i + 1 < argc) {
            cfg.queue_timeout_ms = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--request-deadline-ms") == 0 && i + 1 < argc) {
            cfg.request_deadline_ms = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--drain-delay-ms") == 0 && i + 1 < argc) {
            cfg.drain_delay_ms = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--token-file") == 0 && i + 1 < argc) {
            token_file = argv[++i];
        } else {
            fprintf(stderr, "unknown or incomplete argument: %s\n", argv[i]);
            usage();
            return 2;
        }
    }
    if (iters < 1 || iters > JEPA_MAX_ITERS) {
        fprintf(stderr, "--iters must be in [1, %d]\n", JEPA_MAX_ITERS);
        return 2;
    }
    if (cfg.workers == 0) cfg.workers = cpu_count();
    if (cfg.queue_cap == 0) cfg.queue_cap = cfg.workers * 32 < 16 ? 16 : cfg.workers * 32;
    if (cfg.workers < 1 || cfg.workers > 256 || cfg.queue_cap < 1 || cfg.queue_cap > 1000000 ||
        cfg.io_timeout_ms < 1 || cfg.request_deadline_ms < 1 || cfg.queue_timeout_ms < 1 ||
        cfg.drain_delay_ms < 0 || cfg.drain_delay_ms > 600000) {
        fprintf(stderr, "invalid --workers/--queue/timeout value\n");
        return 2;
    }
    if (serve_addr) {
        const char *env_tok = getenv("JEPA_TOKEN");
        if (token_file) {
            FILE *tf = fopen(token_file, "rb");
            size_t n = tf ? fread(token_buf, 1, sizeof token_buf - 1, tf) : 0;
            if (tf) fclose(tf);
            while (n > 0 && (token_buf[n - 1] == '\n' || token_buf[n - 1] == '\r' || token_buf[n - 1] == ' ')) n--;
            token_buf[n] = '\0';
            cfg.token = token_buf;
        } else if (env_tok && *env_tok) {
            snprintf(token_buf, sizeof token_buf, "%s", env_tok);
            cfg.token = token_buf;
        }
        if (cfg.token && strlen(cfg.token) < 16) {
            fprintf(stderr, "auth token must be at least 16 characters\n");
            return 2;
        }
    }

    MeghArena *model_arena = megh_arena_create(8 * 1024 * 1024);
    MeghArena *arena = megh_arena_create(4 * 1024 * 1024);
    if (!model_arena || !arena) {
        fprintf(stderr, "Out of memory\n");
        return 1;
    }
    JepaModel model;
    if (!load_jepa_model(model_arena, model_path, &model)) {
        return 1;
    }

    if (serve_addr) {
        int rc = run_http_daemon(model_arena, &model, serve_addr, &cfg);
        megh_arena_destroy(arena);
        megh_arena_destroy(model_arena);
        return rc;
    }

    size_t win_floats = (size_t)model.hdr.seq_len * model.hdr.num_channels;

    if (jsonl_path) {
        FILE *jf = fopen(jsonl_path, "rb");
        if (!jf) {
            fprintf(stderr, "Cannot open JSONL file: %s\n", jsonl_path);
            return 1;
        }
        char *line_buf = (char *)megh_arena_alloc(model_arena, JEPA_LINE_CAP);
        float *win = (float *)megh_arena_alloc(model_arena, win_floats * sizeof(float));
        if (!line_buf || !win) {
            fclose(jf);
            return 1;
        }
        size_t idx = 0, lineno = 0, rejected = 0;
        while (fgets(line_buf, JEPA_LINE_CAP, jf)) {
            lineno++;
            size_t len = strlen(line_buf);
            if (len == JEPA_LINE_CAP - 1 && line_buf[len - 1] != '\n') {
                int c;
                while ((c = fgetc(jf)) != EOF && c != '\n') {}
                fprintf(stderr, "Skipping oversized line %zu\n", lineno);
                rejected++;
                idx++;
                continue;
            }
            while (len > 0 && (line_buf[len - 1] == '\n' || line_buf[len - 1] == '\r')) len--;
            if (len == 0) continue;
            MEGH_SCRATCH_SCOPE(arena) {
                float s = 0.0f;
                if (parse_jsonl_window(arena, line_buf, len,
                                       model.hdr.seq_len, model.hdr.num_channels, win) &&
                    score_window(arena, &model, win, JEPA_HORIZON, &s)) {
                    printf("{\"window_idx\":%zu,\"score\":%.6f,\"threshold\":%.6f,\"anomaly\":%s}\n",
                           idx, s, model.hdr.threshold, (s > model.hdr.threshold) ? "true" : "false");
                } else {
                    fprintf(stderr, "Skipping invalid window %zu (line %zu)\n", idx, lineno);
                    rejected++;
                }
            }
            idx++;
        }
        fclose(jf);
        if (rejected) fprintf(stderr, "rejected=%zu of %zu windows\n", rejected, idx);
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
        if (!win || fread(win, sizeof(float), win_floats, vf) != win_floats) {
            fclose(vf);
            return 1;
        }
        fclose(vf);
        for (size_t i = 0; i < win_floats; i++) {
            if (!f32_is_finite(win[i])) {
                fprintf(stderr, "verify input contains non-finite values\n");
                return 1;
            }
        }
        float s = 0.0f;
        if (!score_window(arena, &model, win, JEPA_HORIZON, &s)) {
            fprintf(stderr, "scoring failed\n");
            return 1;
        }
        printf("score=%.8f\n", s);
        megh_arena_destroy(arena);
        megh_arena_destroy(model_arena);
        return 0;
    }

    /* Benchmark: synthetic window, single thread, per-call latency percentiles */
    float *win = (float *)megh_arena_alloc(model_arena, win_floats * sizeof(float));
    double *lat = (double *)malloc((size_t)iters * sizeof(double));
    if (!win || !lat) {
        free(lat);
        return 1;
    }
    for (size_t i = 0; i < win_floats; i++) {
        win[i] = 0.25f + 0.05f * sinf((float)i * 0.1f);
    }

    float last_score = 0.0f;
    for (int i = 0; i < 10; i++) {
        (void)score_window(arena, &model, win, JEPA_HORIZON, &last_score);
    }

    double t_all = now_sec();
    for (int i = 0; i < iters; i++) {
        double t0 = now_sec();
        if (!score_window(arena, &model, win, JEPA_HORIZON, &last_score)) {
            fprintf(stderr, "scoring failed\n");
            free(lat);
            return 1;
        }
        lat[i] = (now_sec() - t0) * 1e6;
    }
    double elapsed = now_sec() - t_all;
    qsort(lat, (size_t)iters, sizeof(double), cmp_double);
    double p50 = lat[(size_t)iters / 2];
    size_t i99 = ((size_t)iters * 99) / 100;
    if (i99 >= (size_t)iters) i99 = (size_t)iters - 1;
    double p99 = lat[i99];

    printf("C11 megh runtime (batch=1, single thread, arena scratch): mean=%.1f us p50=%.1f us p99=%.1f us | "
           "%.1f windows/s | sample_score=%.5f\n",
           (elapsed / (double)iters) * 1e6, p50, p99, (double)iters / elapsed, last_score);

    free(lat);
    megh_arena_destroy(arena);
    megh_arena_destroy(model_arena);
    return 0;
}
#endif /* JEPA_NO_MAIN */
