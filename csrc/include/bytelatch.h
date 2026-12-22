/*
 * bytelatch.h — Header-only ISO C99 native logit circuit-breaker engine.
 *
 * Zero external dependencies (<stdint.h>, <stddef.h>, <stdbool.h>, <string.h>,
 * <stdlib.h>, <math.h>). Memory-maps or wraps compiled 64B-aligned .lgb v1
 * binary tables and executes in-place byte-DFA state transitions (~5 ns/token)
 * and bit-scanned dense/sparse logit masking (< 3 us @ 152k vocab).
 *
 * Define BYTELATCH_IMPLEMENTATION in ONE translation unit (or compile with
 * -DBYTELATCH_STATIC for static inline functions) to emit implementations.
 * Define BYTELATCH_SHARED_BUILD when compiling a shared library (.dll/.so)
 * for ctypes / FFI callers.
 */

#ifndef BYTELATCH_H
#define BYTELATCH_H

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(BYTELATCH_SHARED_BUILD)
#if defined(_WIN32)
#define LG_API __declspec(dllexport)
#else
#define LG_API __attribute__((visibility("default")))
#endif
#elif defined(BYTELATCH_STATIC)
#define LG_API static inline
#else
#define LG_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define LG_HEADER_BYTES 128u
#define LG_FORMAT_VERSION 1u
#define LG_FLAG_DEAD_END_UNMASK 0x1u
#define LG_FLAG_ALLOW_OPT_OUT 0x2u
#define LG_FLAG_HAS_ENTROPY 0x4u
#define LG_FLAG_HAS_CHOREO 0x8u
#define LG_FLAG_HAS_SOFT_PENALTY 0x10u
#define LG_FLAG_LOG_ONLY 0x20u
#define LG_FLAG_HAS_CONDITIONALS 0x40u
#define LG_FLAG_HAS_RECOVERY 0x80u
#define LG_MAX_CHOREO_RULES 32u
#define LG_MAX_COND_RULES 32u
#define LG_MAX_ENTROPY_WINDOW 64u
#define LG_MAX_DEPTH_STATES 4096u
#define LG_CHOREO_MAGIC 0x31524843u    /* "CHR1" little-endian */
#define LG_CHOREO_MAGIC_V2 0x32524843u /* "CHR2" little-endian */
#define LG_COND_MAGIC 0x31444E43u      /* "CND1" little-endian */
#define LG_RECOVERY_MAGIC 0x31434552u  /* "REC1" little-endian */
#define LG_ACTION_MASK 0u
#define LG_ACTION_FORCE_EOS 1u
#define LG_ACTION_LOG_ONLY 2u
#define LG_CHOREO_SCOPE_OUTPUT 0u
#define LG_CHOREO_SCOPE_PROMPT_AND_OUTPUT 1u
#define LG_CHOREO_SCOPE_EXTERNAL 2u

typedef enum {
    LG_OK = 0,
    LG_ERR_NULL = 1,
    LG_ERR_MAGIC = 2,
    LG_ERR_VERSION = 3,
    LG_ERR_CRC = 4,
    LG_ERR_CORRUPT_BOUNDS = 5,
    LG_ERR_VOCAB_MISMATCH = 6,
    LG_ERR_IO = 7
} lg_status_t;

typedef enum {
    LG_DEAD_END_EOS = 0,
    LG_DEAD_END_UNMASK = 1
} lg_dead_end_mode_t;

typedef struct {
    uint32_t scope;
    uint32_t action; /* 0 = mask, 1 = force_eos, 2 = log_only */
    char id[64];
    int32_t prior_num_states;
    int32_t prior_start_text;
    const int32_t *prior_delta;
    const uint8_t *prior_accept;
    int32_t block_num_states;
    int32_t block_start_text;
    const int32_t *block_delta;
    const uint32_t *block_ban_bits;
} lg_choreo_rule_view_t;

typedef struct {
    uint32_t action; /* 0 = mask, 1 = force_eos, 2 = log_only */
    char id[64];
    int32_t enter_num_states;
    int32_t enter_start_text;
    const int32_t *enter_delta;
    const uint8_t *enter_accept;
    int32_t exit_num_states;
    int32_t exit_start_text;
    const int32_t *exit_delta;
    const uint8_t *exit_accept;
    int32_t block_num_states;
    int32_t block_start_text;
    const int32_t *block_delta;
    const uint32_t *block_ban_bits;
} lg_cond_rule_view_t;

typedef struct {
    int32_t num_states;
    int32_t vocab_size;
    int32_t num_words;
    int32_t total_tok_bytes;
    int32_t start_text;
    int32_t start_mid;
    int32_t eos_token_id; /* -1 if none */
    lg_dead_end_mode_t on_dead_end;
    bool allow_opt_out;
    bool log_only;
    uint32_t block_action;   /* 0 = mask, 1 = force_eos, 2 = log_only */
    uint32_t entropy_action; /* 1 = force_eos, 2 = log_only */

    bool entropy_enabled;
    float max_entropy_nats;
    uint32_t entropy_unit; /* 0 = nats, 1 = bits */
    uint32_t entropy_window;
    uint32_t entropy_min_tokens;
    float soft_penalty;
    bool has_state_depths;
    float state_depths[LG_MAX_DEPTH_STATES];

    uint32_t num_choreo_rules;
    lg_choreo_rule_view_t choreo_rules[LG_MAX_CHOREO_RULES];

    uint32_t num_cond_rules;
    lg_cond_rule_view_t cond_rules[LG_MAX_COND_RULES];

    const int32_t *delta;        /* [num_states * 256] */
    const uint8_t *accept;       /* [num_states] */
    const int32_t *tok_offsets;  /* [vocab_size + 1] */
    const uint8_t *tok_bytes;    /* [total_tok_bytes] */
    const uint32_t *ban_bits;    /* [num_states * num_words] */
} lg_guard_view_t;

typedef struct {
    int32_t state;
    uint64_t dead_end_count;
    uint32_t choreo_latches;
    int32_t choreo_prior_states[LG_MAX_CHOREO_RULES];
    int32_t choreo_block_states[LG_MAX_CHOREO_RULES];
    uint32_t cond_active_mask;
    int32_t cond_enter_states[LG_MAX_COND_RULES];
    int32_t cond_exit_states[LG_MAX_COND_RULES];
    int32_t cond_block_states[LG_MAX_COND_RULES];
    float entropy_ring[LG_MAX_ENTROPY_WINDOW];
    uint32_t entropy_head;
    uint32_t entropy_count;
    uint32_t entropy_total_seen;
    float last_entropy_nats;
    float rolling_entropy_nats;
    bool entropy_tripped;
    uint64_t entropy_trip_count;
} lg_stream_t;

LG_API uint32_t lg_crc32_ieee(const uint8_t *data, size_t len);

LG_API lg_status_t lg_guard_init_from_memory(
    lg_guard_view_t *out_view,
    const void *buf,
    size_t buf_len,
    bool verify_tables
);

LG_API void lg_stream_reset(lg_stream_t *stream, const lg_guard_view_t *guard);
LG_API void lg_stream_reset_turn(lg_stream_t *stream, const lg_guard_view_t *guard);
LG_API bool lg_unlock_rule(const lg_guard_view_t *guard, lg_stream_t *stream, const char *rule_id);
LG_API bool lg_lock_rule(const lg_guard_view_t *guard, lg_stream_t *stream, const char *rule_id);
LG_API bool lg_is_rule_unlocked(const lg_guard_view_t *guard, const lg_stream_t *stream, const char *rule_id);
LG_API bool lg_is_conditional_active(const lg_guard_view_t *guard, const lg_stream_t *stream, const char *rule_id);

LG_API void lg_accept_prompt_tokens(
    const lg_guard_view_t *guard,
    lg_stream_t *stream,
    const int32_t *token_ids,
    size_t count
);

LG_API float lg_shannon_entropy_nats(const float *logits, size_t vocab_size);
LG_API bool lg_apply_entropy_f32(
    const lg_guard_view_t *guard,
    lg_stream_t *stream,
    float *logits,
    size_t vocab_size
);

LG_API void lg_accept_token(
    const lg_guard_view_t *guard,
    lg_stream_t *stream,
    int32_t token_id
);

LG_API void lg_accept_tokens(
    const lg_guard_view_t *guard,
    lg_stream_t *stream,
    const int32_t *token_ids,
    size_t count
);

LG_API size_t lg_apply_dense_f32(
    const lg_guard_view_t *guard,
    lg_stream_t *stream,
    float *logits,
    size_t vocab_size
);

LG_API void lg_apply_dense_batch_f32(
    const lg_guard_view_t *guard,
    const int32_t *row_states,
    float *logits,
    size_t num_rows,
    size_t vocab_size,
    size_t row_stride,
    uint64_t *dead_end_count_inout
);

typedef struct {
    int32_t tid;
    float val;
} lg_saved_logit_t;

#if defined(BYTELATCH_IMPLEMENTATION) || defined(BYTELATCH_STATIC)

static inline int lg_ctz32(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(x);
#elif defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, (unsigned long)x);
    return (int)idx;
#else
    static const int debruijn32[32] = {
        0, 1, 28, 2, 29, 14, 24, 3, 30, 22, 20, 15, 25, 17, 4, 8,
        31, 27, 13, 23, 21, 19, 16, 7, 26, 12, 18, 6, 11, 5, 10, 9
    };
    return debruijn32[((uint32_t)((x & (0u - x)) * 0x077CB531u)) >> 27];
#endif
}

static inline uint32_t lg_read_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0])
        | (((uint32_t)p[1]) << 8)
        | (((uint32_t)p[2]) << 16)
        | (((uint32_t)p[3]) << 24);
}

static inline int32_t lg_read_i32_le(const uint8_t *p) {
    uint32_t u = lg_read_u32_le(p);
    int32_t v;
    memcpy(&v, &u, sizeof(v));
    return v;
}

static inline float lg_read_f32_le(const uint8_t *p) {
    uint32_t u = lg_read_u32_le(p);
    float v;
    memcpy(&v, &u, sizeof(v));
    return v;
}

static inline uint64_t lg_read_u64_le(const uint8_t *p) {
    return ((uint64_t)lg_read_u32_le(p)) | (((uint64_t)lg_read_u32_le(p + 4)) << 32);
}

LG_API uint32_t lg_crc32_ieee(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    size_t i;
    int b;
    for (i = 0; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (b = 0; b < 8; ++b) {
            uint32_t mask = 0u - (crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

LG_API lg_status_t lg_guard_init_from_memory(
    lg_guard_view_t *out_view,
    const void *buf,
    size_t buf_len,
    bool verify_tables
) {
    const uint8_t *base;
    uint8_t hdr_copy[LG_HEADER_BYTES];
    uint32_t fmt_ver, flags, expected_crc, actual_crc;
    int32_t S, V, W, N, s_text, s_mid, eos_id, expected_words;
    uint64_t off_delta, off_accept, off_tok_off, off_tok_bytes, off_ban_bits, total_bytes;
    uint64_t sz_delta, sz_accept, sz_tok_off, sz_tok_bytes, sz_ban_bits;

    if (out_view == NULL || buf == NULL) {
        return LG_ERR_NULL;
    }
    memset(out_view, 0, sizeof(*out_view));
    if (buf_len < LG_HEADER_BYTES || (((uintptr_t)buf) & 3u) != 0u) {
        return LG_ERR_CORRUPT_BOUNDS;
    }

    base = (const uint8_t *)buf;
    if (memcmp(base, "LGB1\0\0\0\0", 8) != 0) {
        return LG_ERR_MAGIC;
    }

    fmt_ver = lg_read_u32_le(base + 8);
    if (fmt_ver != LG_FORMAT_VERSION) {
        return LG_ERR_VERSION;
    }

    expected_crc = lg_read_u32_le(base + 44);
    memcpy(hdr_copy, base, LG_HEADER_BYTES);
    memset(hdr_copy + 44, 0, 4);
    actual_crc = lg_crc32_ieee(hdr_copy, LG_HEADER_BYTES);
    if (actual_crc != expected_crc) {
        return LG_ERR_CRC;
    }

    flags = lg_read_u32_le(base + 12);
    if ((flags & ~(LG_FLAG_DEAD_END_UNMASK | LG_FLAG_ALLOW_OPT_OUT | LG_FLAG_HAS_ENTROPY |
                   LG_FLAG_HAS_CHOREO | LG_FLAG_HAS_SOFT_PENALTY | LG_FLAG_LOG_ONLY |
                   LG_FLAG_HAS_CONDITIONALS | LG_FLAG_HAS_RECOVERY)) != 0u) {
        return LG_ERR_CORRUPT_BOUNDS;
    }

    S = lg_read_i32_le(base + 16);
    V = lg_read_i32_le(base + 20);
    W = lg_read_i32_le(base + 24);
    N = lg_read_i32_le(base + 28);
    s_text = lg_read_i32_le(base + 32);
    s_mid = lg_read_i32_le(base + 36);
    eos_id = lg_read_i32_le(base + 40);

    if (S < 1 || S > 65536 || V < 1 || V > 2097152 || N < 0) {
        return LG_ERR_CORRUPT_BOUNDS;
    }
    expected_words = (V + 31) / 32;
    if (W != expected_words) {
        return LG_ERR_CORRUPT_BOUNDS;
    }
    if (s_text < 0 || s_text >= S || s_mid < 0 || s_mid >= S) {
        return LG_ERR_CORRUPT_BOUNDS;
    }
    if (eos_id < -1 || eos_id >= V) {
        return LG_ERR_CORRUPT_BOUNDS;
    }

    off_delta = lg_read_u64_le(base + 48);
    off_accept = lg_read_u64_le(base + 56);
    off_tok_off = lg_read_u64_le(base + 64);
    off_tok_bytes = lg_read_u64_le(base + 72);
    off_ban_bits = lg_read_u64_le(base + 80);
    total_bytes = lg_read_u64_le(base + 88);

    if (total_bytes > (uint64_t)buf_len || total_bytes < LG_HEADER_BYTES) {
        return LG_ERR_CORRUPT_BOUNDS;
    }
    if ((off_delta & 63u) != 0u || (off_accept & 63u) != 0u ||
        (off_tok_off & 63u) != 0u || (off_tok_bytes & 63u) != 0u ||
        (off_ban_bits & 63u) != 0u ||
        off_delta != ((flags & (LG_FLAG_HAS_ENTROPY | LG_FLAG_HAS_SOFT_PENALTY)) ? 192u : 128u)) {
        return LG_ERR_CORRUPT_BOUNDS;
    }

    sz_delta = (uint64_t)S * 256u * sizeof(int32_t);
    sz_accept = (uint64_t)S * sizeof(uint8_t);
    sz_tok_off = ((uint64_t)V + 1u) * sizeof(int32_t);
    sz_tok_bytes = (uint64_t)N * sizeof(uint8_t);
    sz_ban_bits = (uint64_t)S * (uint64_t)W * sizeof(uint32_t);

    if (off_delta + sz_delta > off_accept ||
        off_accept + sz_accept > off_tok_off ||
        off_tok_off + sz_tok_off > off_tok_bytes ||
        off_tok_bytes + sz_tok_bytes > off_ban_bits ||
        off_ban_bits + sz_ban_bits > total_bytes) {
        return LG_ERR_CORRUPT_BOUNDS;
    }

    out_view->num_states = S;
    out_view->vocab_size = V;
    out_view->num_words = W;
    out_view->total_tok_bytes = N;
    out_view->start_text = s_text;
    out_view->start_mid = s_mid;
    out_view->eos_token_id = eos_id;
    out_view->on_dead_end = (flags & LG_FLAG_DEAD_END_UNMASK) ? LG_DEAD_END_UNMASK : LG_DEAD_END_EOS;
    out_view->allow_opt_out = (flags & LG_FLAG_ALLOW_OPT_OUT) != 0u;
    out_view->log_only = (flags & LG_FLAG_LOG_ONLY) != 0u;
    out_view->block_action = LG_ACTION_MASK;
    out_view->entropy_action = LG_ACTION_FORCE_EOS;

    if ((flags & LG_FLAG_HAS_ENTROPY) != 0u) {
        uint32_t win = lg_read_u32_le(base + 136);
        if (win < 1u || win > LG_MAX_ENTROPY_WINDOW) {
            return LG_ERR_CORRUPT_BOUNDS;
        }
        out_view->entropy_enabled = true;
        out_view->max_entropy_nats = lg_read_f32_le(base + 128);
        out_view->entropy_unit = lg_read_u32_le(base + 132);
        out_view->entropy_window = win;
        out_view->entropy_min_tokens = lg_read_u32_le(base + 140);
    }
    if ((flags & LG_FLAG_HAS_SOFT_PENALTY) != 0u) {
        out_view->soft_penalty = lg_read_f32_le(base + 144);
    }

    out_view->delta = (const int32_t *)(base + off_delta);
    out_view->accept = (const uint8_t *)(base + off_accept);
    out_view->tok_offsets = (const int32_t *)(base + off_tok_off);
    out_view->tok_bytes = (const uint8_t *)(base + off_tok_bytes);
    out_view->ban_bits = (const uint32_t *)(base + off_ban_bits);

    {
        uint64_t section_cur = (off_ban_bits + sz_ban_bits + 63u) & ~63ull;
        if ((flags & LG_FLAG_HAS_CHOREO) != 0u) {
            uint64_t cur = section_cur;
            uint32_t magic, num_rules, r;
            if (cur + 8u > total_bytes) {
                return LG_ERR_CORRUPT_BOUNDS;
            }
            magic = lg_read_u32_le(base + cur);
            num_rules = lg_read_u32_le(base + cur + 4u);
            cur += 8u;
            if ((magic != LG_CHOREO_MAGIC && magic != LG_CHOREO_MAGIC_V2) ||
                num_rules > LG_MAX_CHOREO_RULES) {
                return LG_ERR_CORRUPT_BOUNDS;
            }
            out_view->num_choreo_rules = num_rules;
            for (r = 0; r < num_rules; ++r) {
                uint32_t scope, id_len, copy_len, action = LG_ACTION_MASK;
                int32_t sp, p_start, sb, b_start;
                uint64_t sz_pd, sz_pa, sz_bd, sz_ba, sz_bb;
                lg_choreo_rule_view_t *rv = &out_view->choreo_rules[r];
                if (cur + 24u > total_bytes) {
                    return LG_ERR_CORRUPT_BOUNDS;
                }
                scope = lg_read_u32_le(base + cur);
                sp = lg_read_i32_le(base + cur + 4u);
                p_start = lg_read_i32_le(base + cur + 8u);
                sb = lg_read_i32_le(base + cur + 12u);
                b_start = lg_read_i32_le(base + cur + 16u);
                id_len = lg_read_u32_le(base + cur + 20u);
                cur += 24u;
                if (sp < 1 || sb < 1 || p_start < 0 || p_start >= sp || b_start < 0 || b_start >= sb) {
                    return LG_ERR_CORRUPT_BOUNDS;
                }
                if (cur + id_len > total_bytes) {
                    return LG_ERR_CORRUPT_BOUNDS;
                }
                copy_len = (id_len < 63u) ? id_len : 63u;
                memcpy(rv->id, base + cur, copy_len);
                rv->id[copy_len] = '\0';
                cur = (cur + id_len + 3u) & ~3ull;
                if (magic == LG_CHOREO_MAGIC_V2) {
                    if (cur + 4u > total_bytes) {
                        return LG_ERR_CORRUPT_BOUNDS;
                    }
                    action = lg_read_u32_le(base + cur);
                    cur += 4u;
                }

                sz_pd = (uint64_t)sp * 256u * sizeof(int32_t);
                sz_pa = ((uint64_t)sp + 3u) & ~3ull;
                sz_bd = (uint64_t)sb * 256u * sizeof(int32_t);
                sz_ba = ((uint64_t)sb + 3u) & ~3ull;
                sz_bb = (uint64_t)sb * (uint64_t)W * sizeof(uint32_t);
                if (cur + sz_pd + sz_pa + sz_bd + sz_ba + sz_bb > total_bytes) {
                    return LG_ERR_CORRUPT_BOUNDS;
                }
                rv->scope = scope;
                rv->action = action;
                rv->prior_num_states = sp;
                rv->prior_start_text = p_start;
                rv->prior_delta = (const int32_t *)(base + cur);
                cur += sz_pd;
                rv->prior_accept = (const uint8_t *)(base + cur);
                cur += sz_pa;
                rv->block_num_states = sb;
                rv->block_start_text = b_start;
                rv->block_delta = (const int32_t *)(base + cur);
                cur += sz_bd + sz_ba;
                rv->block_ban_bits = (const uint32_t *)(base + cur);
                cur += sz_bb;
            }
            section_cur = (cur + 63u) & ~63ull;
        }

        if ((flags & LG_FLAG_HAS_CONDITIONALS) != 0u) {
            uint64_t cur = section_cur;
            uint32_t magic, num_rules, r;
            if (cur + 8u > total_bytes) {
                return LG_ERR_CORRUPT_BOUNDS;
            }
            magic = lg_read_u32_le(base + cur);
            num_rules = lg_read_u32_le(base + cur + 4u);
            cur += 8u;
            if (magic != LG_COND_MAGIC || num_rules > LG_MAX_COND_RULES) {
                return LG_ERR_CORRUPT_BOUNDS;
            }
            out_view->num_cond_rules = num_rules;
            for (r = 0; r < num_rules; ++r) {
                uint32_t action, id_len, copy_len;
                int32_t se, e_st, sx, x_st, sb, b_st;
                uint64_t sz_ed, sz_ea, sz_xd, sz_xa, sz_bd, sz_ba, sz_bb;
                lg_cond_rule_view_t *cv = &out_view->cond_rules[r];
                if (cur + 32u > total_bytes) {
                    return LG_ERR_CORRUPT_BOUNDS;
                }
                action = lg_read_u32_le(base + cur);
                se = lg_read_i32_le(base + cur + 4u);
                e_st = lg_read_i32_le(base + cur + 8u);
                sx = lg_read_i32_le(base + cur + 12u);
                x_st = lg_read_i32_le(base + cur + 16u);
                sb = lg_read_i32_le(base + cur + 20u);
                b_st = lg_read_i32_le(base + cur + 24u);
                id_len = lg_read_u32_le(base + cur + 28u);
                cur += 32u;
                if (se < 1 || sx < 1 || sb < 1 || e_st < 0 || e_st >= se ||
                    x_st < 0 || x_st >= sx || b_st < 0 || b_st >= sb) {
                    return LG_ERR_CORRUPT_BOUNDS;
                }
                if (cur + id_len > total_bytes) {
                    return LG_ERR_CORRUPT_BOUNDS;
                }
                copy_len = (id_len < 63u) ? id_len : 63u;
                memcpy(cv->id, base + cur, copy_len);
                cv->id[copy_len] = '\0';
                cur = (cur + id_len + 3u) & ~3ull;

                sz_ed = (uint64_t)se * 256u * sizeof(int32_t);
                sz_ea = ((uint64_t)se + 3u) & ~3ull;
                sz_xd = (uint64_t)sx * 256u * sizeof(int32_t);
                sz_xa = ((uint64_t)sx + 3u) & ~3ull;
                sz_bd = (uint64_t)sb * 256u * sizeof(int32_t);
                sz_ba = ((uint64_t)sb + 3u) & ~3ull;
                sz_bb = (uint64_t)sb * (uint64_t)W * sizeof(uint32_t);
                if (cur + sz_ed + sz_ea + sz_xd + sz_xa + sz_bd + sz_ba + sz_bb > total_bytes) {
                    return LG_ERR_CORRUPT_BOUNDS;
                }
                cv->action = action;
                cv->enter_num_states = se;
                cv->enter_start_text = e_st;
                cv->enter_delta = (const int32_t *)(base + cur);
                cur += sz_ed;
                cv->enter_accept = (const uint8_t *)(base + cur);
                cur += sz_ea;
                cv->exit_num_states = sx;
                cv->exit_start_text = x_st;
                cv->exit_delta = (const int32_t *)(base + cur);
                cur += sz_xd;
                cv->exit_accept = (const uint8_t *)(base + cur);
                cur += sz_xa;
                cv->block_num_states = sb;
                cv->block_start_text = b_st;
                cv->block_delta = (const int32_t *)(base + cur);
                cur += sz_bd + sz_ba;
                cv->block_ban_bits = (const uint32_t *)(base + cur);
                cur += sz_bb;
            }
            section_cur = (cur + 63u) & ~63ull;
        }

        if ((flags & LG_FLAG_HAS_RECOVERY) != 0u) {
            if (section_cur + 12u > total_bytes) {
                return LG_ERR_CORRUPT_BOUNDS;
            }
            if (lg_read_u32_le(base + section_cur) != LG_RECOVERY_MAGIC) {
                return LG_ERR_CORRUPT_BOUNDS;
            }
            out_view->block_action = lg_read_u32_le(base + section_cur + 4u);
            out_view->entropy_action = lg_read_u32_le(base + section_cur + 8u);
        }
    }

    if (out_view->soft_penalty > 0.0f && S <= (int32_t)LG_MAX_DEPTH_STATES) {
        uint32_t dist_start[LG_MAX_DEPTH_STATES];
        uint32_t dist_acc[LG_MAX_DEPTH_STATES];
        int32_t queue[LG_MAX_DEPTH_STATES];
        uint32_t qh = 0u, qt = 0u;
        int32_t u, b;
        for (u = 0; u < S; ++u) {
            dist_start[u] = 0xFFFFFFFFu;
            dist_acc[u] = 0xFFFFFFFFu;
        }
        dist_start[s_text] = 0u;
        queue[qt++] = s_text;
        if (s_mid != s_text) {
            dist_start[s_mid] = 0u;
            queue[qt++] = s_mid;
        }
        while (qh < qt) {
            int32_t cur_s = queue[qh++];
            uint32_t nd = dist_start[cur_s] + 1u;
            const int32_t *row = out_view->delta + (size_t)cur_s * 256u;
            for (b = 0; b < 256; ++b) {
                int32_t nxt = row[b];
                if (nxt >= 0 && nxt < S && dist_start[nxt] == 0xFFFFFFFFu) {
                    dist_start[nxt] = nd;
                    queue[qt++] = nxt;
                }
            }
        }
        for (u = 0; u < S; ++u) {
            if (out_view->accept[u] != 0u) {
                dist_acc[u] = 0u;
            }
        }
        for (b = 0; b < S; ++b) {
            bool changed = false;
            for (u = 0; u < S; ++u) {
                const int32_t *row = out_view->delta + (size_t)u * 256u;
                int32_t c;
                uint32_t best = dist_acc[u];
                for (c = 0; c < 256; ++c) {
                    int32_t nxt = row[c];
                    if (nxt >= 0 && nxt < S && dist_acc[nxt] != 0xFFFFFFFFu &&
                        dist_acc[nxt] + 1u < best) {
                        best = dist_acc[nxt] + 1u;
                    }
                }
                if (best < dist_acc[u]) {
                    dist_acc[u] = best;
                    changed = true;
                }
            }
            if (!changed) {
                break;
            }
        }
        for (u = 0; u < S; ++u) {
            if (out_view->accept[u] == 0u && dist_start[u] >= 2u &&
                dist_start[u] != 0xFFFFFFFFu && dist_acc[u] != 0xFFFFFFFFu) {
                out_view->state_depths[u] =
                    (float)dist_start[u] / (float)(dist_start[u] + dist_acc[u]);
            } else {
                out_view->state_depths[u] = 0.0f;
            }
        }
        out_view->has_state_depths = true;
    }

    if (verify_tables) {
        int32_t i;
        size_t total_delta = (size_t)S * 256u;
        size_t d_idx;
        if (out_view->tok_offsets[0] != 0 || out_view->tok_offsets[V] != N) {
            return LG_ERR_CORRUPT_BOUNDS;
        }
        for (i = 0; i < V; ++i) {
            if (out_view->tok_offsets[i] > out_view->tok_offsets[i + 1]) {
                return LG_ERR_CORRUPT_BOUNDS;
            }
        }
        for (d_idx = 0; d_idx < total_delta; ++d_idx) {
            int32_t nxt = out_view->delta[d_idx];
            if (nxt < 0 || nxt >= S) {
                return LG_ERR_CORRUPT_BOUNDS;
            }
        }
        if (out_view->accept[s_text] != 0 || out_view->accept[s_mid] != 0) {
            return LG_ERR_CORRUPT_BOUNDS;
        }
        if (eos_id >= 0) {
            int32_t q;
            int32_t ew = eos_id >> 5;
            uint32_t eb = 1u << (eos_id & 31);
            for (q = 0; q < S; ++q) {
                if ((out_view->ban_bits[(size_t)q * (size_t)W + (size_t)ew] & eb) != 0u) {
                    return LG_ERR_CORRUPT_BOUNDS;
                }
            }
        }
    }

    return LG_OK;
}

LG_API void lg_stream_reset(lg_stream_t *stream, const lg_guard_view_t *guard) {
    uint32_t r;
    if (stream == NULL || guard == NULL) {
        return;
    }
    memset(stream, 0, sizeof(*stream));
    stream->state = guard->start_text;
    for (r = 0; r < guard->num_choreo_rules && r < LG_MAX_CHOREO_RULES; ++r) {
        stream->choreo_prior_states[r] = guard->choreo_rules[r].prior_start_text;
        stream->choreo_block_states[r] = guard->choreo_rules[r].block_start_text;
    }
    for (r = 0; r < guard->num_cond_rules && r < LG_MAX_COND_RULES; ++r) {
        stream->cond_enter_states[r] = guard->cond_rules[r].enter_start_text;
        stream->cond_exit_states[r] = guard->cond_rules[r].exit_start_text;
        stream->cond_block_states[r] = guard->cond_rules[r].block_start_text;
    }
}

LG_API void lg_stream_reset_turn(lg_stream_t *stream, const lg_guard_view_t *guard) {
    uint32_t r;
    if (stream == NULL || guard == NULL) {
        return;
    }
    stream->state = guard->start_text;
    stream->entropy_head = 0;
    stream->entropy_count = 0;
    stream->entropy_total_seen = 0;
    stream->last_entropy_nats = 0.0f;
    stream->rolling_entropy_nats = 0.0f;
    stream->entropy_tripped = false;
    stream->cond_active_mask = 0u;
    for (r = 0; r < guard->num_choreo_rules && r < LG_MAX_CHOREO_RULES; ++r) {
        stream->choreo_prior_states[r] = guard->choreo_rules[r].prior_start_text;
        stream->choreo_block_states[r] = guard->choreo_rules[r].block_start_text;
    }
    for (r = 0; r < guard->num_cond_rules && r < LG_MAX_COND_RULES; ++r) {
        stream->cond_enter_states[r] = guard->cond_rules[r].enter_start_text;
        stream->cond_exit_states[r] = guard->cond_rules[r].exit_start_text;
        stream->cond_block_states[r] = guard->cond_rules[r].block_start_text;
    }
}

LG_API bool lg_unlock_rule(const lg_guard_view_t *guard, lg_stream_t *stream, const char *rule_id) {
    uint32_t r;
    if (guard == NULL || stream == NULL || rule_id == NULL) {
        return false;
    }
    for (r = 0; r < guard->num_choreo_rules && r < LG_MAX_CHOREO_RULES; ++r) {
        if (strcmp(guard->choreo_rules[r].id, rule_id) == 0) {
            stream->choreo_latches |= (1u << r);
            return true;
        }
    }
    return false;
}

LG_API bool lg_lock_rule(const lg_guard_view_t *guard, lg_stream_t *stream, const char *rule_id) {
    uint32_t r;
    if (guard == NULL || stream == NULL || rule_id == NULL) {
        return false;
    }
    for (r = 0; r < guard->num_choreo_rules && r < LG_MAX_CHOREO_RULES; ++r) {
        if (strcmp(guard->choreo_rules[r].id, rule_id) == 0) {
            stream->choreo_latches &= ~(1u << r);
            return true;
        }
    }
    return false;
}

LG_API bool lg_is_rule_unlocked(const lg_guard_view_t *guard, const lg_stream_t *stream, const char *rule_id) {
    uint32_t r;
    if (guard == NULL || stream == NULL || rule_id == NULL) {
        return false;
    }
    for (r = 0; r < guard->num_choreo_rules && r < LG_MAX_CHOREO_RULES; ++r) {
        if (strcmp(guard->choreo_rules[r].id, rule_id) == 0) {
            return ((stream->choreo_latches >> r) & 1u) != 0u;
        }
    }
    return false;
}

LG_API bool lg_is_conditional_active(const lg_guard_view_t *guard, const lg_stream_t *stream, const char *rule_id) {
    uint32_t r;
    if (guard == NULL || stream == NULL || rule_id == NULL) {
        return false;
    }
    for (r = 0; r < guard->num_cond_rules && r < LG_MAX_COND_RULES; ++r) {
        if (strcmp(guard->cond_rules[r].id, rule_id) == 0) {
            return ((stream->cond_active_mask >> r) & 1u) != 0u;
        }
    }
    return false;
}

static inline void lg_advance_cond_bytes(
    const lg_guard_view_t *guard,
    lg_stream_t *stream,
    const uint8_t *bytes,
    int32_t b_start,
    int32_t b_end
) {
    uint32_t r;
    int32_t idx;
    for (r = 0; r < guard->num_cond_rules && r < LG_MAX_COND_RULES; ++r) {
        const lg_cond_rule_view_t *rule = &guard->cond_rules[r];
        uint32_t bit = 1u << r;
        bool active = (stream->cond_active_mask & bit) != 0u;
        int32_t qe = stream->cond_enter_states[r];
        int32_t qx = stream->cond_exit_states[r];
        int32_t qb = stream->cond_block_states[r];
        for (idx = b_start; idx < b_end; ++idx) {
            uint8_t b = bytes[idx];
            if (!active) {
                qe = rule->enter_delta[(size_t)qe * 256u + (size_t)b];
                if (rule->enter_accept[qe] != 0u) {
                    active = true;
                    qx = rule->exit_start_text;
                    qb = rule->block_start_text;
                }
            } else {
                qx = rule->exit_delta[(size_t)qx * 256u + (size_t)b];
                qb = rule->block_delta[(size_t)qb * 256u + (size_t)b];
                if (rule->exit_accept[qx] != 0u) {
                    active = false;
                    qe = rule->enter_start_text;
                    qb = rule->block_start_text;
                }
            }
        }
        if (active) {
            stream->cond_active_mask |= bit;
        } else {
            stream->cond_active_mask &= ~bit;
        }
        stream->cond_enter_states[r] = qe;
        stream->cond_exit_states[r] = qx;
        stream->cond_block_states[r] = qb;
    }
}

static inline void lg_advance_choreo_bytes(
    const lg_guard_view_t *guard,
    lg_stream_t *stream,
    const uint8_t *bytes,
    int32_t b_start,
    int32_t b_end,
    bool is_prompt
) {
    uint32_t r;
    int32_t idx;
    for (r = 0; r < guard->num_choreo_rules && r < LG_MAX_CHOREO_RULES; ++r) {
        const lg_choreo_rule_view_t *rule = &guard->choreo_rules[r];
        if (((stream->choreo_latches >> r) & 1u) != 0u) {
            continue;
        }
        if (rule->scope == LG_CHOREO_SCOPE_EXTERNAL) {
            if (!is_prompt) {
                int32_t qb = stream->choreo_block_states[r];
                for (idx = b_start; idx < b_end; ++idx) {
                    qb = rule->block_delta[(size_t)qb * 256u + (size_t)bytes[idx]];
                }
                stream->choreo_block_states[r] = qb;
            }
            continue;
        }
        if (is_prompt && rule->scope != LG_CHOREO_SCOPE_PROMPT_AND_OUTPUT) {
            continue;
        }
        {
            int32_t qp = stream->choreo_prior_states[r];
            for (idx = b_start; idx < b_end; ++idx) {
                qp = rule->prior_delta[(size_t)qp * 256u + (size_t)bytes[idx]];
                if (rule->prior_accept[qp] != 0u) {
                    stream->choreo_latches |= (1u << r);
                    break;
                }
            }
            stream->choreo_prior_states[r] = qp;
        }
        if (!is_prompt && (((stream->choreo_latches >> r) & 1u) == 0u)) {
            int32_t qb = stream->choreo_block_states[r];
            for (idx = b_start; idx < b_end; ++idx) {
                qb = rule->block_delta[(size_t)qb * 256u + (size_t)bytes[idx]];
            }
            stream->choreo_block_states[r] = qb;
        }
    }
}

LG_API void lg_accept_prompt_tokens(
    const lg_guard_view_t *guard,
    lg_stream_t *stream,
    const int32_t *token_ids,
    size_t count
) {
    size_t i;
    if (guard == NULL || stream == NULL) {
        return;
    }
    lg_stream_reset_turn(stream, guard);
    if (token_ids == NULL || guard->num_choreo_rules == 0u) {
        return;
    }
    for (i = 0; i < count; ++i) {
        int32_t tid = token_ids[i];
        if (tid >= 0 && tid < guard->vocab_size) {
            int32_t b_start = guard->tok_offsets[tid];
            int32_t b_end = guard->tok_offsets[tid + 1];
            lg_advance_choreo_bytes(guard, stream, guard->tok_bytes, b_start, b_end, true);
        }
    }
}

LG_API void lg_accept_token(
    const lg_guard_view_t *guard,
    lg_stream_t *stream,
    int32_t token_id
) {
    int32_t q, b_start, b_end, idx;
    if (guard == NULL || stream == NULL) {
        return;
    }
    if (guard->eos_token_id >= 0 && token_id == guard->eos_token_id) {
        lg_stream_reset_turn(stream, guard);
        return;
    }
    if (token_id < 0 || token_id >= guard->vocab_size) {
        return;
    }
    q = stream->state;
    if (q < 0 || q >= guard->num_states) {
        q = guard->start_text;
    }
    b_start = guard->tok_offsets[token_id];
    b_end = guard->tok_offsets[token_id + 1];
    for (idx = b_start; idx < b_end; ++idx) {
        uint8_t b = guard->tok_bytes[idx];
        q = guard->delta[(size_t)q * 256u + (size_t)b];
    }
    stream->state = q;
    if (guard->num_choreo_rules > 0u) {
        lg_advance_choreo_bytes(guard, stream, guard->tok_bytes, b_start, b_end, false);
    }
    if (guard->num_cond_rules > 0u) {
        lg_advance_cond_bytes(guard, stream, guard->tok_bytes, b_start, b_end);
    }
}

LG_API float lg_shannon_entropy_nats(const float *logits, size_t vocab_size) {
    size_t i;
    double max_l = -INFINITY;
    double sum_exp = 0.0;
    double sum_p_logp = 0.0;
    if (logits == NULL || vocab_size == 0u) {
        return 0.0f;
    }
    for (i = 0; i < vocab_size; ++i) {
        double v = (double)logits[i];
        if (isfinite(v) && v > max_l) {
            max_l = v;
        }
    }
    if (!isfinite(max_l)) {
        return 0.0f;
    }
    for (i = 0; i < vocab_size; ++i) {
        double v = (double)logits[i];
        if (isfinite(v)) {
            double e = exp(v - max_l);
            sum_exp += e;
        }
    }
    if (sum_exp <= 0.0 || !isfinite(sum_exp)) {
        return 0.0f;
    }
    {
        double log_z = log(sum_exp);
        for (i = 0; i < vocab_size; ++i) {
            double v = (double)logits[i];
            if (isfinite(v)) {
                double log_p = (v - max_l) - log_z;
                double p = exp(log_p);
                sum_p_logp += p * log_p;
            }
        }
    }
    {
        double h = -sum_p_logp;
        return (h > 0.0) ? (float)h : 0.0f;
    }
}

LG_API bool lg_apply_entropy_f32(
    const lg_guard_view_t *guard,
    lg_stream_t *stream,
    float *logits,
    size_t vocab_size
) {
    float h;
    uint32_t win, i;
    double sum = 0.0;
    if (guard == NULL || stream == NULL || logits == NULL || !guard->entropy_enabled) {
        return false;
    }
    h = lg_shannon_entropy_nats(logits, vocab_size);
    win = guard->entropy_window;
    if (win < 1u) {
        win = 1u;
    }
    if (win > LG_MAX_ENTROPY_WINDOW) {
        win = LG_MAX_ENTROPY_WINDOW;
    }
    stream->last_entropy_nats = h;
    stream->entropy_ring[stream->entropy_head] = h;
    stream->entropy_head = (stream->entropy_head + 1u) % win;
    if (stream->entropy_count < win) {
        stream->entropy_count++;
    }
    stream->entropy_total_seen++;
    for (i = 0; i < stream->entropy_count; ++i) {
        sum += (double)stream->entropy_ring[i];
    }
    stream->rolling_entropy_nats = (float)(sum / (double)stream->entropy_count);

    if (stream->entropy_total_seen >= guard->entropy_min_tokens &&
        stream->entropy_count >= win &&
        stream->rolling_entropy_nats > guard->max_entropy_nats) {
        stream->entropy_tripped = true;
        stream->entropy_trip_count++;
        if (!guard->log_only && guard->entropy_action != LG_ACTION_LOG_ONLY &&
            guard->eos_token_id >= 0 && (size_t)guard->eos_token_id < vocab_size) {
            size_t k;
            for (k = 0; k < vocab_size; ++k) {
                logits[k] = -INFINITY;
            }
            logits[guard->eos_token_id] = 0.0f;
        }
        return true;
    }
    return false;
}

static inline bool lg_top1_is_banned_f32(
    const float *logits,
    int32_t V,
    const uint32_t *row_bits
) {
    int32_t best_tid = -1;
    float best_val = -INFINITY;
    int32_t i;
    for (i = 0; i < V; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_tid = i;
        }
    }
    if (best_tid < 0) {
        return false;
    }
    return ((row_bits[best_tid >> 5] >> (best_tid & 31)) & 1u) != 0u;
}

static inline void lg_force_eos_f32(float *logits, int32_t V, int32_t eos_id) {
    int32_t i;
    if (eos_id < 0 || eos_id >= V) {
        return;
    }
    for (i = 0; i < V; ++i) {
        logits[i] = -INFINITY;
    }
    logits[eos_id] = 0.0f;
}

LG_API void lg_accept_tokens(
    const lg_guard_view_t *guard,
    lg_stream_t *stream,
    const int32_t *token_ids,
    size_t count
) {
    size_t i;
    if (guard == NULL || stream == NULL || token_ids == NULL) {
        return;
    }
    for (i = 0; i < count; ++i) {
        lg_accept_token(guard, stream, token_ids[i]);
    }
}

LG_API size_t lg_apply_dense_f32(
    const lg_guard_view_t *guard,
    lg_stream_t *stream,
    float *logits,
    size_t vocab_size
) {
    int32_t q, W, V, w;
    const uint32_t *row_bits;
    size_t masked = 0;
    const float neg_inf = -INFINITY;
    bool need_unmask_backup;
    lg_saved_logit_t stack_saved[256];
    lg_saved_logit_t *heap_saved = NULL;
    size_t saved_cap = 256;
    size_t saved_len = 0;

    if (guard == NULL || stream == NULL || logits == NULL) {
        return 0;
    }
    if (guard->log_only) {
        if (guard->entropy_enabled) {
            (void)lg_apply_entropy_f32(guard, stream, logits, vocab_size);
        }
        return 0;
    }
    q = stream->state;
    if (q < 0 || q >= guard->num_states) {
        return 0;
    }
    V = guard->vocab_size;
    if ((size_t)V > vocab_size) {
        V = (int32_t)vocab_size;
    }
    W = (V + 31) / 32;
    row_bits = guard->ban_bits + (size_t)q * (size_t)guard->num_words;
    need_unmask_backup = (guard->on_dead_end == LG_DEAD_END_UNMASK) || (guard->eos_token_id < 0);

    if (guard->block_action == LG_ACTION_FORCE_EOS &&
        lg_top1_is_banned_f32(logits, V, row_bits)) {
        lg_force_eos_f32(logits, V, guard->eos_token_id);
        return (size_t)V;
    }

    if (guard->block_action != LG_ACTION_LOG_ONLY) {
        for (w = 0; w < W; ++w) {
            uint32_t word = row_bits[w];
            int32_t base;
            if (word == 0u) {
                continue;
            }
            base = w << 5;
            while (word != 0u) {
                int bit = lg_ctz32(word);
                int32_t tid = base + bit;
                if (tid < V) {
                    float old_v = logits[tid];
                    if (need_unmask_backup && old_v > neg_inf) {
                        lg_saved_logit_t *dst = (heap_saved != NULL) ? heap_saved : stack_saved;
                        if (saved_len == saved_cap) {
                            size_t new_cap = saved_cap * 2u;
                            lg_saved_logit_t *grown = (lg_saved_logit_t *)malloc(
                                new_cap * sizeof(lg_saved_logit_t)
                            );
                            if (grown != NULL) {
                                memcpy(grown, dst, saved_len * sizeof(lg_saved_logit_t));
                                if (heap_saved != NULL) {
                                    free(heap_saved);
                                }
                                heap_saved = grown;
                                dst = heap_saved;
                                saved_cap = new_cap;
                            }
                        }
                        if (saved_len < saved_cap) {
                            dst[saved_len].tid = tid;
                            dst[saved_len].val = old_v;
                            saved_len++;
                        }
                    }
                    logits[tid] = neg_inf;
                    masked++;
                }
                word &= (word - 1u);
            }
        }
    }

    /* Apply locked v0.3 require_prior conditional ban masks. */
    {
        uint32_t r;
        for (r = 0; r < guard->num_choreo_rules && r < LG_MAX_CHOREO_RULES; ++r) {
            const lg_choreo_rule_view_t *rule = &guard->choreo_rules[r];
            int32_t qb;
            const uint32_t *rbits;
            if (rule->action == LG_ACTION_LOG_ONLY ||
                (((stream->choreo_latches >> r) & 1u) != 0u)) {
                continue;
            }
            qb = stream->choreo_block_states[r];
            if (qb < 0 || qb >= rule->block_num_states) {
                continue;
            }
            rbits = rule->block_ban_bits + (size_t)qb * (size_t)guard->num_words;
            if (rule->action == LG_ACTION_FORCE_EOS && lg_top1_is_banned_f32(logits, V, rbits)) {
                if (heap_saved != NULL) {
                    free(heap_saved);
                }
                lg_force_eos_f32(logits, V, guard->eos_token_id);
                return (size_t)V;
            }
            for (w = 0; w < W; ++w) {
                uint32_t word = rbits[w];
                int32_t base;
                if (word == 0u) {
                    continue;
                }
                base = w << 5;
                while (word != 0u) {
                    int bit = lg_ctz32(word);
                    int32_t tid = base + bit;
                    if (tid < V) {
                        float old_v = logits[tid];
                        if (need_unmask_backup && old_v > neg_inf) {
                            lg_saved_logit_t *dst = (heap_saved != NULL) ? heap_saved : stack_saved;
                            if (saved_len < saved_cap) {
                                dst[saved_len].tid = tid;
                                dst[saved_len].val = old_v;
                                saved_len++;
                            }
                        }
                        logits[tid] = neg_inf;
                        masked++;
                    }
                    word &= (word - 1u);
                }
            }
        }
    }

    /* Apply active v0.6 context-gated conditionals ban masks. */
    {
        uint32_t r;
        for (r = 0; r < guard->num_cond_rules && r < LG_MAX_COND_RULES; ++r) {
            const lg_cond_rule_view_t *crule = &guard->cond_rules[r];
            int32_t qb;
            const uint32_t *cbits;
            if (crule->action == 2u || (((stream->cond_active_mask >> r) & 1u) == 0u)) {
                continue;
            }
            qb = stream->cond_block_states[r];
            if (qb < 0 || qb >= crule->block_num_states) {
                continue;
            }
            cbits = crule->block_ban_bits + (size_t)qb * (size_t)guard->num_words;
            if (crule->action == LG_ACTION_FORCE_EOS && lg_top1_is_banned_f32(logits, V, cbits)) {
                if (heap_saved != NULL) {
                    free(heap_saved);
                }
                lg_force_eos_f32(logits, V, guard->eos_token_id);
                return (size_t)V;
            }
            for (w = 0; w < W; ++w) {
                uint32_t word = cbits[w];
                int32_t base;
                if (word == 0u) {
                    continue;
                }
                base = w << 5;
                while (word != 0u) {
                    int bit = lg_ctz32(word);
                    int32_t tid = base + bit;
                    if (tid < V) {
                        float old_v = logits[tid];
                        if (need_unmask_backup && old_v > neg_inf) {
                            lg_saved_logit_t *dst = (heap_saved != NULL) ? heap_saved : stack_saved;
                            if (saved_len < saved_cap) {
                                dst[saved_len].tid = tid;
                                dst[saved_len].val = old_v;
                                saved_len++;
                            }
                        }
                        logits[tid] = neg_inf;
                        masked++;
                    }
                    word &= (word - 1u);
                }
            }
        }
    }

    /* Apply v0.5 anti-garbling prefix-depth soft logit penalties. */
    if (guard->soft_penalty > 0.0f && guard->has_state_depths &&
        guard->block_action != LG_ACTION_LOG_ONLY) {
        float base_r = guard->state_depths[q];
        int32_t tid;
        for (tid = 0; tid < V; ++tid) {
            if (logits[tid] > neg_inf) {
                int32_t b_start = guard->tok_offsets[tid];
                int32_t b_end = guard->tok_offsets[tid + 1];
                if (b_start < b_end) {
                    int32_t cur_q = q;
                    int32_t idx;
                    for (idx = b_start; idx < b_end; ++idx) {
                        cur_q = guard->delta[(size_t)cur_q * 256u + (size_t)guard->tok_bytes[idx]];
                    }
                    if (guard->state_depths[cur_q] > base_r) {
                        logits[tid] -= guard->soft_penalty * guard->state_depths[cur_q];
                    }
                }
            }
        }
    }

    /* O(1) dead-end check fast path: EOS is never banned by ByteLatch (ADR-007). */
    if (guard->eos_token_id >= 0 && guard->eos_token_id < V &&
        logits[guard->eos_token_id] > neg_inf) {
        if (heap_saved != NULL) {
            free(heap_saved);
        }
        if (guard->entropy_enabled) {
            (void)lg_apply_entropy_f32(guard, stream, logits, (size_t)V);
        }
        return masked;
    }

    /* Slow path: only entered when EOS was already -inf (e.g. active grammar/min_tokens) or unset. */
    {
        bool has_finite = false;
        int32_t i;
        for (i = 0; i < V; ++i) {
            if (logits[i] > neg_inf) {
                has_finite = true;
                break;
            }
        }
        if (!has_finite) {
            if (guard->on_dead_end == LG_DEAD_END_EOS &&
                guard->eos_token_id >= 0 && guard->eos_token_id < V) {
                logits[guard->eos_token_id] = 0.0f;
                stream->dead_end_count++;
            } else if (saved_len > 0) {
                lg_saved_logit_t *src = (heap_saved != NULL) ? heap_saved : stack_saved;
                size_t k;
                for (k = 0; k < saved_len; ++k) {
                    logits[src[k].tid] = src[k].val;
                }
                stream->dead_end_count++;
            }
        }
    }

    if (heap_saved != NULL) {
        free(heap_saved);
    }
    if (guard->entropy_enabled) {
        (void)lg_apply_entropy_f32(guard, stream, logits, (size_t)V);
    }
    return masked;
}

LG_API void lg_apply_dense_batch_f32(
    const lg_guard_view_t *guard,
    const int32_t *row_states,
    float *logits,
    size_t num_rows,
    size_t vocab_size,
    size_t row_stride,
    uint64_t *dead_end_count_inout
) {
    size_t r;
    uint64_t total_dead = (dead_end_count_inout != NULL) ? *dead_end_count_inout : 0;
    if (guard == NULL || row_states == NULL || logits == NULL) {
        return;
    }
    for (r = 0; r < num_rows; ++r) {
        int32_t q = row_states[r];
        lg_stream_t tmp;
        if (q < 0 || q >= guard->num_states) {
            continue;
        }
        lg_stream_reset(&tmp, guard);
        tmp.state = q;
        (void)lg_apply_dense_f32(guard, &tmp, logits + r * row_stride, vocab_size);
        total_dead += tmp.dead_end_count;
    }
    if (dead_end_count_inout != NULL) {
        *dead_end_count_inout = total_dead;
    }
}

#endif /* BYTELATCH_IMPLEMENTATION || BYTELATCH_STATIC */

#ifdef __cplusplus
}
#endif

#endif /* BYTELATCH_H */
