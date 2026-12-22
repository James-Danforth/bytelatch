/*
 * bytelatch_llama.h — Native C/C++ llama.cpp `llama_sampler_i` integration.
 *
 * Wraps `lg_guard_view_t` from `bytelatch.h` as a zero-Python `llama_sampler`
 * compatible with `llama_sampler_chain_add(chain, smpl)`.
 *
 * Usage:
 *   1. Offline: `bytelatch compile guard.yml --gguf model.gguf -o guard.lgb`
 *   2. Runtime: mmap/read `guard.lgb`, call `lg_guard_init_from_memory(&guard, ...)`,
 *      optionally verify against `llama_vocab` with `lg_llama_verify_vocab(&guard, vocab)`,
 *      and add `llama_sampler_init_bytelatch(&guard)` to your `llama_sampler_chain`
 *      BEFORE `top_k` / `top_p` / `min_p` / `temp`.
 *   3. Call `llama_sampler_reset(smpl)` right before generation begins so prompt
 *      ingestion tokens do not advance output-only guardrail state.
 */

#ifndef BYTELATCH_LLAMA_H
#define BYTELATCH_LLAMA_H

#ifndef BYTELATCH_SKIP_LLAMA_H
#include "llama.h"
#endif
#include "bytelatch.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const lg_guard_view_t *guard;
    lg_stream_t stream;
} lg_llama_sampler_ctx_t;

static inline const char *lg_llama_sampler_name(const struct llama_sampler *smpl) {
    (void)smpl;
    return "bytelatch";
}

static inline void lg_llama_sampler_accept(struct llama_sampler *smpl, llama_token token) {
    lg_llama_sampler_ctx_t *ctx = (lg_llama_sampler_ctx_t *)smpl->ctx;
    lg_accept_token(ctx->guard, &ctx->stream, (int32_t)token);
}

static inline void lg_llama_sampler_apply(
    struct llama_sampler *smpl,
    llama_token_data_array *cur_p
) {
    lg_llama_sampler_ctx_t *ctx = (lg_llama_sampler_ctx_t *)smpl->ctx;
    const lg_guard_view_t *g = ctx->guard;
    int32_t q;
    const uint32_t *row_bits;
    const float neg_inf = -INFINITY;
    bool modified = false;
    bool has_finite = false;
    bool had_pre_finite = false;
    ptrdiff_t eos_idx = -1;
    size_t i;

    lg_saved_logit_t stack_saved[256];
    lg_saved_logit_t *heap_saved = NULL;
    size_t saved_cap = 256;
    size_t saved_len = 0;
    bool need_unmask_backup;

    if (g == NULL || cur_p == NULL || cur_p->size == 0) {
        return;
    }
    if (g->log_only) {
        return;
    }
    q = ctx->stream.state;
    if (q < 0 || q >= g->num_states) {
        return;
    }
    row_bits = g->ban_bits + (size_t)q * (size_t)g->num_words;
    need_unmask_backup = (g->on_dead_end == LG_DEAD_END_UNMASK) || (g->eos_token_id < 0);

    for (i = 0; i < cur_p->size; ++i) {
        int32_t id = (int32_t)cur_p->data[i].id;
        float val = cur_p->data[i].logit;
        bool is_banned = false;

        if (val > neg_inf) {
            had_pre_finite = true;
        }
        if (id == g->eos_token_id) {
            eos_idx = (ptrdiff_t)i;
        }
        if (id >= 0 && id < g->vocab_size) {
            uint32_t r;
            if (g->block_action != LG_ACTION_LOG_ONLY) {
                uint32_t word = row_bits[id >> 5];
                is_banned = ((word >> (id & 31)) & 1u) != 0u;
            }
            if (!is_banned && g->num_choreo_rules > 0u) {
                for (r = 0; r < g->num_choreo_rules && r < LG_MAX_CHOREO_RULES; ++r) {
                    const lg_choreo_rule_view_t *rule = &g->choreo_rules[r];
                    if (rule->action != LG_ACTION_LOG_ONLY &&
                        (((ctx->stream.choreo_latches >> r) & 1u) == 0u)) {
                        int32_t qb = ctx->stream.choreo_block_states[r];
                        if (qb >= 0 && qb < rule->block_num_states) {
                            uint32_t rword = rule->block_ban_bits[(size_t)qb * (size_t)g->num_words + (size_t)(id >> 5)];
                            if (((rword >> (id & 31)) & 1u) != 0u) {
                                is_banned = true;
                                break;
                            }
                        }
                    }
                }
            }
            if (!is_banned && g->num_cond_rules > 0u) {
                for (r = 0; r < g->num_cond_rules && r < LG_MAX_COND_RULES; ++r) {
                    const lg_cond_rule_view_t *crule = &g->cond_rules[r];
                    if (crule->action != LG_ACTION_LOG_ONLY &&
                        (((ctx->stream.cond_active_mask >> r) & 1u) != 0u)) {
                        int32_t qb = ctx->stream.cond_block_states[r];
                        if (qb >= 0 && qb < crule->block_num_states) {
                            uint32_t cword = crule->block_ban_bits[(size_t)qb * (size_t)g->num_words + (size_t)(id >> 5)];
                            if (((cword >> (id & 31)) & 1u) != 0u) {
                                is_banned = true;
                                break;
                            }
                        }
                    }
                }
            }
            if (!is_banned && g->soft_penalty > 0.0f && g->has_state_depths &&
                g->block_action != LG_ACTION_LOG_ONLY && val > neg_inf) {
                int32_t b_start = g->tok_offsets[id];
                int32_t b_end = g->tok_offsets[id + 1];
                if (b_start < b_end) {
                    int32_t cur_q = q;
                    int32_t idx;
                    for (idx = b_start; idx < b_end; ++idx) {
                        cur_q = g->delta[(size_t)cur_q * 256u + (size_t)g->tok_bytes[idx]];
                    }
                    if (g->state_depths[cur_q] > g->state_depths[q]) {
                        cur_p->data[i].logit = val - g->soft_penalty * g->state_depths[cur_q];
                        modified = true;
                    }
                }
            }
        }
        if (is_banned) {
            if (need_unmask_backup && val > neg_inf) {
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
                    dst[saved_len].tid = (int32_t)i; /* store candidate slot index */
                    dst[saved_len].val = val;
                    saved_len++;
                }
            }
            if (val > neg_inf) {
                modified = true;
            }
            cur_p->data[i].logit = neg_inf;
        } else if (val > neg_inf) {
            has_finite = true;
        }
    }

    if (!has_finite) {
        if (g->on_dead_end == LG_DEAD_END_EOS && g->eos_token_id >= 0) {
            if (eos_idx >= 0) {
                cur_p->data[eos_idx].logit = 0.0f;
            } else {
                cur_p->data[0].id = (llama_token)g->eos_token_id;
                cur_p->data[0].logit = 0.0f;
                cur_p->data[0].p = 0.0f;
                cur_p->size = 1;
            }
            ctx->stream.dead_end_count++;
            modified = true;
        } else if (had_pre_finite && saved_len > 0) {
            lg_saved_logit_t *src = (heap_saved != NULL) ? heap_saved : stack_saved;
            size_t k;
            for (k = 0; k < saved_len; ++k) {
                cur_p->data[src[k].tid].logit = src[k].val;
            }
            ctx->stream.dead_end_count++;
        }
    }

    if (modified) {
        /* Crucial: tell downstream top_k / top_p / min_p samplers to re-sort! */
        cur_p->sorted = false;
    }
    if (heap_saved != NULL) {
        free(heap_saved);
    }

    if (g->entropy_enabled && cur_p->size > 0) {
        double max_l = -INFINITY;
        double sum_exp = 0.0;
        double sum_p_logp = 0.0;
        for (i = 0; i < cur_p->size; ++i) {
            double v = (double)cur_p->data[i].logit;
            if (isfinite(v) && v > max_l) {
                max_l = v;
            }
        }
        if (isfinite(max_l)) {
            for (i = 0; i < cur_p->size; ++i) {
                double v = (double)cur_p->data[i].logit;
                if (isfinite(v)) {
                    sum_exp += exp(v - max_l);
                }
            }
            if (sum_exp > 0.0 && isfinite(sum_exp)) {
                double log_z = log(sum_exp);
                for (i = 0; i < cur_p->size; ++i) {
                    double v = (double)cur_p->data[i].logit;
                    if (isfinite(v)) {
                        double lp = (v - max_l) - log_z;
                        sum_p_logp += exp(lp) * lp;
                    }
                }
            }
        }
        {
            float h = (-sum_p_logp > 0.0) ? (float)(-sum_p_logp) : 0.0f;
            uint32_t win = g->entropy_window;
            uint32_t k;
            double sum = 0.0;
            if (win < 1u) {
                win = 1u;
            }
            if (win > LG_MAX_ENTROPY_WINDOW) {
                win = LG_MAX_ENTROPY_WINDOW;
            }
            ctx->stream.last_entropy_nats = h;
            ctx->stream.entropy_ring[ctx->stream.entropy_head] = h;
            ctx->stream.entropy_head = (ctx->stream.entropy_head + 1u) % win;
            if (ctx->stream.entropy_count < win) {
                ctx->stream.entropy_count++;
            }
            ctx->stream.entropy_total_seen++;
            for (k = 0; k < ctx->stream.entropy_count; ++k) {
                sum += (double)ctx->stream.entropy_ring[k];
            }
            ctx->stream.rolling_entropy_nats = (float)(sum / (double)ctx->stream.entropy_count);
            if (ctx->stream.entropy_total_seen >= g->entropy_min_tokens &&
                ctx->stream.entropy_count >= win &&
                ctx->stream.rolling_entropy_nats > g->max_entropy_nats) {
                ctx->stream.entropy_tripped = true;
                ctx->stream.entropy_trip_count++;
                if (g->entropy_action != LG_ACTION_LOG_ONLY && g->eos_token_id >= 0) {
                    if (eos_idx >= 0) {
                        for (i = 0; i < cur_p->size; ++i) {
                            cur_p->data[i].logit = neg_inf;
                        }
                        cur_p->data[eos_idx].logit = 0.0f;
                    } else {
                        cur_p->data[0].id = (llama_token)g->eos_token_id;
                        cur_p->data[0].logit = 0.0f;
                        cur_p->data[0].p = 0.0f;
                        cur_p->size = 1;
                    }
                    cur_p->sorted = false;
                }
            }
        }
    }
}

static inline bool lg_llama_sampler_unlock_rule(struct llama_sampler *smpl, const char *rule_id) {
    lg_llama_sampler_ctx_t *ctx = (lg_llama_sampler_ctx_t *)smpl->ctx;
    return lg_unlock_rule(ctx->guard, &ctx->stream, rule_id);
}

static inline bool lg_llama_sampler_lock_rule(struct llama_sampler *smpl, const char *rule_id) {
    lg_llama_sampler_ctx_t *ctx = (lg_llama_sampler_ctx_t *)smpl->ctx;
    return lg_lock_rule(ctx->guard, &ctx->stream, rule_id);
}

static inline bool lg_llama_sampler_is_rule_unlocked(const struct llama_sampler *smpl, const char *rule_id) {
    const lg_llama_sampler_ctx_t *ctx = (const lg_llama_sampler_ctx_t *)smpl->ctx;
    return lg_is_rule_unlocked(ctx->guard, &ctx->stream, rule_id);
}

static inline void lg_llama_sampler_reset_turn(struct llama_sampler *smpl) {
    lg_llama_sampler_ctx_t *ctx = (lg_llama_sampler_ctx_t *)smpl->ctx;
    lg_stream_reset_turn(&ctx->stream, ctx->guard);
}

static inline void lg_llama_sampler_reset(struct llama_sampler *smpl) {
    lg_llama_sampler_ctx_t *ctx = (lg_llama_sampler_ctx_t *)smpl->ctx;
    lg_stream_reset(&ctx->stream, ctx->guard);
}

static inline struct llama_sampler *lg_llama_sampler_clone(const struct llama_sampler *smpl);
static inline void lg_llama_sampler_free(struct llama_sampler *smpl) {
    free(smpl->ctx);
}

static const struct llama_sampler_i lg_llama_sampler_iface = {
    /* .name   = */ lg_llama_sampler_name,
    /* .accept = */ lg_llama_sampler_accept,
    /* .apply  = */ lg_llama_sampler_apply,
    /* .reset  = */ lg_llama_sampler_reset,
    /* .clone  = */ lg_llama_sampler_clone,
    /* .free   = */ lg_llama_sampler_free,
};

static inline struct llama_sampler *llama_sampler_init_bytelatch(
    const lg_guard_view_t *guard
) {
    lg_llama_sampler_ctx_t *ctx;
    if (guard == NULL) {
        return NULL;
    }
    ctx = (lg_llama_sampler_ctx_t *)malloc(sizeof(lg_llama_sampler_ctx_t));
    if (ctx == NULL) {
        return NULL;
    }
    ctx->guard = guard;
    lg_stream_reset(&ctx->stream, guard);
    return llama_sampler_init(&lg_llama_sampler_iface, ctx);
}

static inline struct llama_sampler *lg_llama_sampler_clone(const struct llama_sampler *smpl) {
    const lg_llama_sampler_ctx_t *src = (const lg_llama_sampler_ctx_t *)smpl->ctx;
    struct llama_sampler *copy = llama_sampler_init_bytelatch(src->guard);
    if (copy != NULL) {
        lg_llama_sampler_ctx_t *dst = (lg_llama_sampler_ctx_t *)copy->ctx;
        dst->stream = src->stream;
    }
    return copy;
}

#ifdef __cplusplus
}
#endif

#endif /* BYTELATCH_LLAMA_H */
