"""Zero-host-sync Triton GPU kernels for ByteLatch (WP-6).

Implements the exact same three-operation runtime contract as
`bytelatch.runtime.reference`:
  - `advance_committed(...)`
  - `compute_row_states(...)`
  - `apply_ban_mask(...)`

Design invariants (ADR-003, doc 06 §5):
  1. Zero device-to-host synchronizations (`.item()`, `.tolist()`, `nonzero`,
     boolean indexing are strictly forbidden). Runs cleanly under
     `torch.cuda.set_sync_debug_mode("error")`.
  2. Bitmask polarity: bit `t & 31` of `ban_bits[q, t >> 5]` is `1` = BANNED,
     `0` = ALLOWED.
  3. Early-exit 4096-token blocks whose 128 `int32` bitmask words are all zero.
  4. O(1) dead-end fast path: because `eos_token_id` is never banned (ADR-007),
     any row where `logits[row, eos_token_id] > -inf` is provably non-dead-end
     without scanning the vocabulary.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU/Windows environments without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

if TYPE_CHECKING:
    from bytelatch._rust import DeviceGuard


if HAS_TRITON:

    @triton.jit  # type: ignore[untyped-decorator]
    def _advance_committed_kernel(
        slot_state_ptr,
        slot_cursor_ptr,
        enabled_ptr,
        idx_mapping_ptr,
        all_token_ids_ptr,
        all_token_ids_stride,
        prompt_len_ptr,
        total_len_ptr,
        tok_offsets_ptr,
        tok_bytes_ptr,
        delta_ptr,
        vocab_size,
        max_num_reqs,
    ):
        req_batch_idx = tl.program_id(0)
        slot = tl.load(idx_mapping_ptr + req_batch_idx).to(tl.int64)
        if slot < 0 or slot >= max_num_reqs:
            return

        enabled = tl.load(enabled_ptr + slot)
        if not enabled:
            return

        p_len = tl.load(prompt_len_ptr + slot).to(tl.int64)
        t_len = tl.load(total_len_ptr + slot).to(tl.int64)
        stride64 = tl.full((), all_token_ids_stride, dtype=tl.int64)
        if p_len < 0 or t_len < p_len or t_len > stride64:
            return

        out_len = (t_len - p_len).to(tl.int32)
        cursor = tl.load(slot_cursor_ptr + slot)
        if out_len <= cursor:
            return

        q = tl.load(slot_state_ptr + slot)
        row_base = all_token_ids_ptr + slot * stride64 + p_len
        for k in range(cursor, out_len):
            tid = tl.load(row_base + k).to(tl.int32)
            if tid >= 0 and tid < vocab_size:
                b_start = tl.load(tok_offsets_ptr + tid)
                b_end = tl.load(tok_offsets_ptr + tid + 1)
                for b_idx in range(b_start, b_end):
                    byte_val = tl.load(tok_bytes_ptr + b_idx).to(tl.int32)
                    q = tl.load(delta_ptr + q.to(tl.int64) * 256 + byte_val)

        tl.store(slot_state_ptr + slot, q)
        tl.store(slot_cursor_ptr + slot, out_len)

    @triton.jit  # type: ignore[untyped-decorator]
    def _compute_row_states_kernel(
        row_states_ptr,
        slot_state_ptr,
        enabled_ptr,
        expanded_idx_mapping_ptr,
        expanded_local_pos_ptr,
        input_ids_ptr,
        tok_offsets_ptr,
        tok_bytes_ptr,
        delta_ptr,
        vocab_size,
        max_num_reqs,
    ):
        row = tl.program_id(0).to(tl.int64)
        slot = tl.load(expanded_idx_mapping_ptr + row).to(tl.int64)
        if slot < 0 or slot >= max_num_reqs:
            tl.store(row_states_ptr + row, -1)
            return

        enabled = tl.load(enabled_ptr + slot)
        if not enabled:
            tl.store(row_states_ptr + row, -1)
            return

        q = tl.load(slot_state_ptr + slot)
        local_pos = tl.load(expanded_local_pos_ptr + row).to(tl.int32)
        first_row = row - local_pos.to(tl.int64)
        if local_pos > 0 and first_row >= 0:
            for k in range(1, local_pos + 1):
                draft_tid = tl.load(input_ids_ptr + first_row + k).to(tl.int32)
                if draft_tid < 0 or draft_tid >= vocab_size:
                    tl.store(row_states_ptr + row, -1)
                    return
                b_start = tl.load(tok_offsets_ptr + draft_tid)
                b_end = tl.load(tok_offsets_ptr + draft_tid + 1)
                for b_idx in range(b_start, b_end):
                    byte_val = tl.load(tok_bytes_ptr + b_idx).to(tl.int32)
                    q = tl.load(delta_ptr + q.to(tl.int64) * 256 + byte_val)

        tl.store(row_states_ptr + row, q)

    @triton.jit  # type: ignore[untyped-decorator]
    def _apply_ban_bitmask_kernel(
        logits_ptr,
        logits_stride,
        row_states_ptr,
        ban_bits_ptr,
        ban_bits_stride,
        ban_count_ptr,
        COUNT_BANS: tl.constexpr,
        vocab_size,
        num_words,
        num_states,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        q = tl.load(row_states_ptr + row).to(tl.int64)
        if q < 0 or q >= num_states:
            return

        block_id = tl.program_id(1)
        words_per_block: tl.constexpr = BLOCK_SIZE // 32
        word_offs = block_id * words_per_block + tl.arange(0, words_per_block)
        packed = tl.load(
            ban_bits_ptr + q * tl.full((), ban_bits_stride, dtype=tl.int64) + word_offs,
            mask=word_offs < num_words,
            other=0,
        )
        # Fast skip when none of the 4096 tokens in this block are banned.
        if tl.max(packed != 0, axis=0) == 0:
            return

        shifts = tl.arange(0, 32)[None, :]
        is_banned = ((packed[:, None] >> shifts) & 1) != 0
        is_banned = tl.reshape(is_banned, (BLOCK_SIZE,))

        col_offs = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = is_banned & (col_offs < vocab_size)
        row_logits_ptr = logits_ptr + row * tl.full((), logits_stride, dtype=tl.int64)
        if COUNT_BANS:
            cur = tl.load(row_logits_ptr + col_offs, mask=mask, other=-float("inf"))
            if tl.max(cur > -float("inf"), axis=0) != 0:
                tl.atomic_add(ban_count_ptr, 1)
        tl.store(
            row_logits_ptr + col_offs,
            -float("inf"),
            mask=mask,
        )

    @triton.jit  # type: ignore[untyped-decorator]
    def _dead_end_eos_fallback_kernel(
        logits_ptr,
        logits_stride,
        row_states_ptr,
        dead_end_count_ptr,
        vocab_size,
        num_states,
        eos_token_id,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        q = tl.load(row_states_ptr + row).to(tl.int64)
        if q < 0 or q >= num_states:
            return
        if eos_token_id < 0 or eos_token_id >= vocab_size:
            return

        row_base = logits_ptr + row * tl.full((), logits_stride, dtype=tl.int64)
        # O(1) fast path: EOS is never banned by ByteLatch (ADR-007).
        eos_val = tl.load(row_base + eos_token_id)
        if eos_val > -float("inf"):
            return

        # Slow path: check whether any logit in the row remains > -inf.
        has_valid = 0
        for start in range(0, vocab_size, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            vals = tl.load(row_base + offs, mask=offs < vocab_size, other=-float("inf"))
            block_ok = tl.max(vals > -float("inf"), axis=0)
            has_valid = has_valid | block_ok

        if has_valid == 0:
            tl.store(row_base + eos_token_id, 0.0)
            tl.atomic_add(dead_end_count_ptr, 1)

    @triton.jit  # type: ignore[untyped-decorator]
    def _dead_end_unmask_fallback_kernel(
        logits_ptr,
        pre_logits_ptr,
        logits_stride,
        pre_logits_stride,
        row_states_ptr,
        dead_end_count_ptr,
        vocab_size,
        num_states,
        eos_token_id,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        q = tl.load(row_states_ptr + row).to(tl.int64)
        if q < 0 or q >= num_states:
            return

        row_base = logits_ptr + row * tl.full((), logits_stride, dtype=tl.int64)
        if eos_token_id >= 0 and eos_token_id < vocab_size:  # noqa: SIM102
            if tl.load(row_base + eos_token_id) > -float("inf"):
                return

        pre_base = pre_logits_ptr + row * tl.full((), pre_logits_stride, dtype=tl.int64)
        post_valid = 0
        pre_valid = 0
        for start in range(0, vocab_size, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            m = offs < vocab_size
            post_vals = tl.load(row_base + offs, mask=m, other=-float("inf"))
            pre_vals = tl.load(pre_base + offs, mask=m, other=-float("inf"))
            post_valid = post_valid | tl.max(post_vals > -float("inf"), axis=0)
            pre_valid = pre_valid | tl.max(pre_vals > -float("inf"), axis=0)

        if post_valid == 0 and pre_valid != 0:
            for start in range(0, vocab_size, BLOCK_SIZE):
                offs = start + tl.arange(0, BLOCK_SIZE)
                m = offs < vocab_size
                pre_vals = tl.load(pre_base + offs, mask=m, other=-float("inf"))
                tl.store(row_base + offs, pre_vals, mask=m)
            tl.atomic_add(dead_end_count_ptr, 1)

    @triton.jit  # type: ignore[untyped-decorator]
    def _entropy_circuit_breaker_kernel(
        logits_ptr,
        logits_stride,
        expanded_idx_mapping_ptr,
        expanded_local_pos_ptr,
        enabled_ptr,
        ring_ptr,
        ring_stride,
        head_ptr,
        count_ptr,
        total_seen_ptr,
        last_entropy_ptr,
        trip_count_ptr,
        vocab_size,
        max_num_reqs,
        eos_token_id,
        max_entropy_nats,
        window_tokens,
        min_output_tokens,
        LOG_ONLY: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Single-pass online log-sum-exp Shannon entropy (nats) + rolling EOS breaker."""
        row = tl.program_id(0).to(tl.int64)
        # Only update rolling state on the primary (local_pos == 0) row per request.
        local_pos = tl.load(expanded_local_pos_ptr + row)
        if local_pos != 0:
            return
        slot = tl.load(expanded_idx_mapping_ptr + row).to(tl.int64)
        if slot < 0 or slot >= max_num_reqs:
            return
        if not tl.load(enabled_ptr + slot):
            return

        row_base = logits_ptr + row * tl.full((), logits_stride, dtype=tl.int64)

        # Online (m, Z, S) monoid across vocab tiles (zero extra [rows, vocab] allocation).
        m = tl.full((), -float("inf"), dtype=tl.float32)
        z_sum = tl.full((), 0.0, dtype=tl.float32)
        s_sum = tl.full((), 0.0, dtype=tl.float32)

        for start in range(0, vocab_size, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            in_bounds = offs < vocab_size
            vals = tl.load(row_base + offs, mask=in_bounds, other=-float("inf"))
            valid = in_bounds & (vals > -float("inf"))
            blk_vals = tl.where(valid, vals, -float("inf"))
            m_blk = tl.max(blk_vals, axis=0)

            has_blk = m_blk > -float("inf")
            m_new = tl.where(has_blk, tl.maximum(m, m_blk), m)
            alpha = tl.where(m > -float("inf"), tl.exp(m - m_new), 0.0)
            beta = tl.where(has_blk, tl.exp(m_blk - m_new), 0.0)

            shifted = tl.where(valid, vals - m_blk, -1.0e9)
            e_blk = tl.where(valid, tl.exp(shifted), 0.0)
            z_blk = tl.sum(e_blk, axis=0)
            s_blk = tl.sum(tl.where(valid, shifted * e_blk, 0.0), axis=0)

            s_sum = (s_sum + z_sum * tl.where(m > -float("inf"), m - m_new, 0.0)) * alpha + (
                s_blk + z_blk * tl.where(has_blk, m_blk - m_new, 0.0)
            ) * beta
            z_sum = z_sum * alpha + z_blk * beta
            m = m_new

        h_nats = tl.where(z_sum > 0.0, tl.log(z_sum) - s_sum / z_sum, 0.0)
        h_nats = tl.maximum(h_nats, 0.0)
        tl.store(last_entropy_ptr + slot, h_nats)

        # Update per-slot rolling ring buffer on GPU.
        head = tl.load(head_ptr + slot)
        cnt = tl.load(count_ptr + slot)
        tot = tl.load(total_seen_ptr + slot) + 1
        tl.store(ring_ptr + slot * ring_stride + head, h_nats)
        new_cnt = tl.minimum(cnt + 1, window_tokens)
        new_head = (head + 1) % window_tokens
        tl.store(head_ptr + slot, new_head)
        tl.store(count_ptr + slot, new_cnt)
        tl.store(total_seen_ptr + slot, tot)

        if tot >= min_output_tokens and new_cnt >= window_tokens:
            win_sum = tl.full((), 0.0, dtype=tl.float32)
            for i in range(0, 64):
                if i < window_tokens:
                    win_sum += tl.load(ring_ptr + slot * ring_stride + i)
            mean_nats = win_sum / window_tokens.to(tl.float32)
            if mean_nats > max_entropy_nats and eos_token_id >= 0 and eos_token_id < vocab_size:
                if not LOG_ONLY:
                    for start in range(0, vocab_size, BLOCK_SIZE):
                        offs = start + tl.arange(0, BLOCK_SIZE)
                        tl.store(row_base + offs, -float("inf"), mask=offs < vocab_size)
                    tl.store(row_base + eos_token_id, 0.0)
                tl.atomic_add(trip_count_ptr, 1)


def _require_triton() -> None:
    if not HAS_TRITON:
        raise RuntimeError(
            "Triton is not installed in this Python environment; "
            "use bytelatch.runtime.reference or cpu_native instead."
        )


def advance_committed(
    guard: DeviceGuard,
    slot_state: torch.Tensor,
    slot_cursor: torch.Tensor,
    enabled_mask: torch.Tensor,
    idx_mapping: torch.Tensor,
    all_token_ids: torch.Tensor,
    prompt_len: torch.Tensor,
    total_len: torch.Tensor,
) -> None:
    """Advance per-slot DFA state on GPU over newly committed output tokens."""
    _require_triton()
    num_reqs = int(idx_mapping.shape[0])
    if num_reqs == 0:
        return
    max_num_reqs = int(slot_state.shape[0])
    _advance_committed_kernel[(num_reqs,)](
        slot_state,
        slot_cursor,
        enabled_mask,
        idx_mapping,
        all_token_ids,
        all_token_ids.stride(0),
        prompt_len,
        total_len,
        guard.tok_offsets,
        guard.tok_bytes,
        guard.delta,
        guard.vocab_size,
        max_num_reqs,
        num_warps=1,
    )


def compute_row_states(
    guard: DeviceGuard,
    slot_state: torch.Tensor,
    enabled_mask: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    input_ids: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute transient per-row DFA states (walking draft tokens when local_pos > 0)."""
    _require_triton()
    num_rows = int(expanded_idx_mapping.shape[0])
    if out is None or out.shape[0] < num_rows:
        row_states = torch.empty((num_rows,), dtype=torch.int32, device=slot_state.device)
    else:
        row_states = out[:num_rows]
    if num_rows == 0:
        return row_states

    max_num_reqs = int(slot_state.shape[0])
    _compute_row_states_kernel[(num_rows,)](
        row_states,
        slot_state,
        enabled_mask,
        expanded_idx_mapping,
        expanded_local_pos,
        input_ids,
        guard.tok_offsets,
        guard.tok_bytes,
        guard.delta,
        guard.vocab_size,
        max_num_reqs,
        num_warps=1,
    )
    return row_states


def apply_ban_mask(
    logits: torch.Tensor,
    row_states: torch.Tensor,
    guard: DeviceGuard,
    *,
    ban_count: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mask banned completing token logits to -inf in-place on GPU with dead-end fallback."""
    _require_triton()
    num_rows = int(logits.shape[0])
    if num_rows == 0:
        return logits

    vocab_size = min(int(logits.shape[1]), guard.vocab_size)
    need_unmask = guard.on_dead_end == "unmask" or guard.eos_token_id < 0
    pre_logits = logits.clone() if need_unmask else None

    block_size = 4096
    grid = (num_rows, triton.cdiv(vocab_size, block_size))
    count_bans = ban_count is not None
    ban_count_arg = ban_count if ban_count is not None else guard.dead_end_count
    _apply_ban_bitmask_kernel[grid](
        logits,
        logits.stride(0),
        row_states,
        guard.ban_bits,
        guard.ban_bits.stride(0),
        ban_count_arg,
        count_bans,
        vocab_size,
        guard.num_words,
        guard.num_states,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )

    if not need_unmask:
        _dead_end_eos_fallback_kernel[(num_rows,)](
            logits,
            logits.stride(0),
            row_states,
            guard.dead_end_count,
            vocab_size,
            guard.num_states,
            guard.eos_token_id,
            BLOCK_SIZE=2048,
            num_warps=4,
        )
    else:
        assert pre_logits is not None
        _dead_end_unmask_fallback_kernel[(num_rows,)](
            logits,
            pre_logits,
            logits.stride(0),
            pre_logits.stride(0),
            row_states,
            guard.dead_end_count,
            vocab_size,
            guard.num_states,
            guard.eos_token_id,
            BLOCK_SIZE=2048,
            num_warps=4,
        )
    return logits


if HAS_TRITON:

    @triton.jit  # type: ignore[untyped-decorator]
    def _apply_choreo_rule_bitmask_kernel(
        logits_ptr,
        logits_row_stride,
        row_block_states_ptr,
        row_latches_ptr,
        rule_bit_mask,
        rule_ban_bits_ptr,
        ban_bits_row_stride,
        vocab_size,
        num_words,
        num_states,
        BLOCK_SIZE: tl.constexpr,
    ):
        """v0.3 zero-sync GPU conditional ban mask: skips row in O(1) when latch bit is 1."""
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)

        latch = tl.load(row_latches_ptr + row)
        if (latch & rule_bit_mask) != 0:
            return

        q = tl.load(row_block_states_ptr + row)
        if q < 0 or q >= num_states:
            return

        NUM_WORDS_BLK: tl.constexpr = BLOCK_SIZE // 32
        w_start = blk * NUM_WORDS_BLK
        w_offs = w_start + tl.arange(0, NUM_WORDS_BLK)
        w_valid = w_offs < num_words

        ban_row_ptr = rule_ban_bits_ptr + q.to(tl.int64) * ban_bits_row_stride
        words = tl.load(ban_row_ptr + w_offs, mask=w_valid, other=0)
        if tl.max(words != 0, axis=0) == 0:
            return

        t_offs = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        t_valid = t_offs < vocab_size
        t_words = tl.load(ban_row_ptr + (t_offs >> 5), mask=t_valid, other=0)
        is_banned = ((t_words >> (t_offs & 31)) & 1) != 0

        logit_ptrs = logits_ptr + row * logits_row_stride + t_offs
        tl.store(logit_ptrs, float("-inf"), mask=t_valid & is_banned)

    @triton.jit
    def _apply_soft_penalty_kernel(
        logits_ptr,
        logits_row_stride,
        row_states_ptr,
        row_latches_ptr,
        rule_bit_mask,
        use_latches: tl.constexpr,
        pen_offsets_ptr,
        pen_tids_ptr,
        pen_ratios_ptr,
        alpha,
        vocab_size,
        num_states,
        BLOCK_SIZE: tl.constexpr,
    ):
        """v0.5 zero-sync GPU sparse prefix-depth soft logit penalty."""
        row = tl.program_id(0).to(tl.int64)
        if use_latches:
            latch = tl.load(row_latches_ptr + row)
            if (latch & rule_bit_mask) != 0:
                return
        q = tl.load(row_states_ptr + row)
        if q < 0 or q >= num_states:
            return
        start = tl.load(pen_offsets_ptr + q)
        end = tl.load(pen_offsets_ptr + q + 1)
        if start >= end:
            return
        row_logits = logits_ptr + row * logits_row_stride
        for base in range(start, end, BLOCK_SIZE):
            offs = base + tl.arange(0, BLOCK_SIZE)
            mask = offs < end
            tids = tl.load(pen_tids_ptr + offs, mask=mask, other=0)
            ratios = tl.load(pen_ratios_ptr + offs, mask=mask, other=0.0)
            valid = mask & (tids >= 0) & (tids < vocab_size)
            cur = tl.load(row_logits + tids, mask=valid, other=float("-inf"))
            finite = valid & (cur > float("-inf"))
            tl.store(row_logits + tids, cur - alpha * ratios, mask=finite)

    @triton.jit  # type: ignore[untyped-decorator]
    def _advance_choreo_rule_kernel(
        slot_prior_state_ptr,
        slot_block_state_ptr,
        slot_latches_ptr,
        slot_cursor_ptr,
        enabled_ptr,
        idx_mapping_ptr,
        all_token_ids_ptr,
        all_token_ids_stride,
        prompt_len_ptr,
        total_len_ptr,
        tok_offsets_ptr,
        tok_bytes_ptr,
        prior_delta_ptr,
        prior_accept_ptr,
        block_delta_ptr,
        unlock_count_ptr,
        COUNT_UNLOCKS: tl.constexpr,
        rule_bit_mask,
        rule_scope,
        vocab_size,
        max_num_reqs,
    ):
        """Zero-sync GPU advance for a single v0.3 `require_prior` rule across active slots."""
        req_batch_idx = tl.program_id(0)
        slot = tl.load(idx_mapping_ptr + req_batch_idx).to(tl.int64)
        if slot < 0 or slot >= max_num_reqs:
            return
        if not tl.load(enabled_ptr + slot):
            return

        latch = tl.load(slot_latches_ptr + slot)
        if (latch & rule_bit_mask) != 0:
            return

        p_len = tl.load(prompt_len_ptr + slot).to(tl.int64)
        t_len = tl.load(total_len_ptr + slot).to(tl.int64)
        stride64 = tl.full((), all_token_ids_stride, dtype=tl.int64)
        if p_len < 0 or t_len < p_len or t_len > stride64:
            return

        out_len = (t_len - p_len).to(tl.int32)
        cursor = tl.load(slot_cursor_ptr + slot)
        row_start = all_token_ids_ptr + slot * stride64
        qp = tl.load(slot_prior_state_ptr + slot)
        qb = tl.load(slot_block_state_ptr + slot)
        unlocked = False

        # Scan prompt tokens once (when cursor == 0) for scope == 1 (prompt_and_output).
        if rule_scope == 1 and cursor == 0:
            for k in range(0, p_len.to(tl.int32)):
                if not unlocked:
                    tid = tl.load(row_start + k).to(tl.int32)
                    if tid >= 0 and tid < vocab_size:
                        b_start = tl.load(tok_offsets_ptr + tid)
                        b_end = tl.load(tok_offsets_ptr + tid + 1)
                        for b_idx in range(b_start, b_end):
                            if not unlocked:
                                byte_val = tl.load(tok_bytes_ptr + b_idx).to(tl.int32)
                                qp = tl.load(prior_delta_ptr + qp.to(tl.int64) * 256 + byte_val)
                                if tl.load(prior_accept_ptr + qp) != 0:
                                    unlocked = True

        # Scan newly committed output tokens [cursor..out_len).
        out_base = row_start + p_len
        if out_len > cursor:
            for k in range(cursor, out_len):
                if not unlocked:
                    tid = tl.load(out_base + k).to(tl.int32)
                    if tid >= 0 and tid < vocab_size:
                        b_start = tl.load(tok_offsets_ptr + tid)
                        b_end = tl.load(tok_offsets_ptr + tid + 1)
                        if rule_scope != 2:
                            for b_idx in range(b_start, b_end):
                                if not unlocked:
                                    byte_val = tl.load(tok_bytes_ptr + b_idx).to(tl.int32)
                                    qp = tl.load(prior_delta_ptr + qp.to(tl.int64) * 256 + byte_val)
                                    if tl.load(prior_accept_ptr + qp) != 0:
                                        unlocked = True
                        if not unlocked:
                            for b_idx in range(b_start, b_end):
                                byte_val = tl.load(tok_bytes_ptr + b_idx).to(tl.int32)
                                qb = tl.load(block_delta_ptr + qb.to(tl.int64) * 256 + byte_val)

        if unlocked:
            tl.store(slot_latches_ptr + slot, latch | rule_bit_mask)
            if COUNT_UNLOCKS:
                tl.atomic_add(unlock_count_ptr, 1)
        tl.store(slot_prior_state_ptr + slot, qp)
        tl.store(slot_block_state_ptr + slot, qb)

    @triton.jit
    def _advance_conditional_rule_kernel(
        slot_enter_state_ptr,
        slot_exit_state_ptr,
        slot_block_state_ptr,
        slot_active_mask_ptr,
        slot_cursor_ptr,
        enabled_ptr,
        idx_mapping_ptr,
        all_token_ids_ptr,
        all_token_ids_stride,
        prompt_len_ptr,
        total_len_ptr,
        tok_offsets_ptr,
        tok_bytes_ptr,
        enter_delta_ptr,
        enter_accept_ptr,
        enter_start_text,
        exit_delta_ptr,
        exit_accept_ptr,
        exit_start_text,
        block_delta_ptr,
        block_start_text,
        rule_bit_mask,
        vocab_size,
        max_num_reqs,
    ):
        """Zero-sync GPU advance for a single v0.6 context-gated `conditionals` rule."""
        req_batch_idx = tl.program_id(0)
        slot = tl.load(idx_mapping_ptr + req_batch_idx).to(tl.int64)
        if slot < 0 or slot >= max_num_reqs:
            return
        if not tl.load(enabled_ptr + slot):
            return

        p_len = tl.load(prompt_len_ptr + slot).to(tl.int64)
        t_len = tl.load(total_len_ptr + slot).to(tl.int64)
        stride64 = tl.full((), all_token_ids_stride, dtype=tl.int64)
        if p_len < 0 or t_len < p_len or t_len > stride64:
            return

        out_len = (t_len - p_len).to(tl.int32)
        cursor = tl.load(slot_cursor_ptr + slot)
        if out_len <= cursor:
            return

        mask_val = tl.load(slot_active_mask_ptr + slot)
        active = (mask_val & rule_bit_mask) != 0
        qe = tl.load(slot_enter_state_ptr + slot)
        qx = tl.load(slot_exit_state_ptr + slot)
        qb = tl.load(slot_block_state_ptr + slot)

        out_base = all_token_ids_ptr + slot * stride64 + p_len
        for k in range(cursor, out_len):
            tid = tl.load(out_base + k).to(tl.int32)
            if tid >= 0 and tid < vocab_size:
                b_start = tl.load(tok_offsets_ptr + tid)
                b_end = tl.load(tok_offsets_ptr + tid + 1)
                for b_idx in range(b_start, b_end):
                    byte_val = tl.load(tok_bytes_ptr + b_idx).to(tl.int32)
                    if not active:
                        qe = tl.load(enter_delta_ptr + qe.to(tl.int64) * 256 + byte_val)
                        if tl.load(enter_accept_ptr + qe) != 0:
                            active = True
                            qx = exit_start_text
                            qb = block_start_text
                    else:
                        qx = tl.load(exit_delta_ptr + qx.to(tl.int64) * 256 + byte_val)
                        qb = tl.load(block_delta_ptr + qb.to(tl.int64) * 256 + byte_val)
                        if tl.load(exit_accept_ptr + qx) != 0:
                            active = False
                            qe = enter_start_text
                            qb = block_start_text

        new_mask = (mask_val | rule_bit_mask) if active else (mask_val & (~rule_bit_mask))
        tl.store(slot_active_mask_ptr + slot, new_mask)
        tl.store(slot_enter_state_ptr + slot, qe)
        tl.store(slot_exit_state_ptr + slot, qx)
        tl.store(slot_block_state_ptr + slot, qb)

    @triton.jit
    def _apply_conditional_rule_bitmask_kernel(
        logits_ptr,
        logits_row_stride,
        row_block_states_ptr,
        row_active_mask_ptr,
        rule_bit_mask,
        rule_ban_bits_ptr,
        ban_bits_row_stride,
        vocab_size,
        num_words,
        num_states,
        BLOCK_SIZE: tl.constexpr,
    ):
        """v0.6 zero-sync GPU conditional ban mask: skips row in O(1) when context bit is 0."""
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)

        active_mask = tl.load(row_active_mask_ptr + row)
        if (active_mask & rule_bit_mask) == 0:
            return

        q = tl.load(row_block_states_ptr + row)
        if q < 0 or q >= num_states:
            return

        NUM_WORDS_BLK: tl.constexpr = BLOCK_SIZE // 32
        w_start = blk * NUM_WORDS_BLK
        w_offs = w_start + tl.arange(0, NUM_WORDS_BLK)
        w_valid = w_offs < num_words

        ban_row_ptr = rule_ban_bits_ptr + q.to(tl.int64) * ban_bits_row_stride
        words = tl.load(ban_row_ptr + w_offs, mask=w_valid, other=0)
        if tl.max(words != 0, axis=0) == 0:
            return

        t_offs = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        t_valid = t_offs < vocab_size
        t_words = tl.load(ban_row_ptr + (t_offs >> 5), mask=t_valid, other=0)
        is_banned = ((t_words >> (t_offs & 31)) & 1) != 0

        logit_ptrs = logits_ptr + row * logits_row_stride + t_offs
        tl.store(logit_ptrs, float("-inf"), mask=t_valid & is_banned)

    @triton.jit
    def _force_eos_if_top1_banned_kernel(
        logits_ptr,
        logits_row_stride,
        row_states_ptr,
        gate_mask_ptr,
        rule_bit_mask,
        GATE_MODE: tl.constexpr,
        ban_bits_ptr,
        ban_bits_row_stride,
        vocab_size,
        num_states,
        eos_token_id,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Force EOS on GPU when a row's greedy top-1 token is banned (v0.6 `action: force_eos`)."""
        row = tl.program_id(0).to(tl.int64)
        if GATE_MODE == 1:  # noqa: SIM102
            if (tl.load(gate_mask_ptr + row) & rule_bit_mask) != 0:
                return
        if GATE_MODE == 2:  # noqa: SIM102
            if (tl.load(gate_mask_ptr + row) & rule_bit_mask) == 0:
                return
        q = tl.load(row_states_ptr + row)
        if q < 0 or q >= num_states or eos_token_id < 0 or eos_token_id >= vocab_size:
            return

        row_base = logits_ptr + row * tl.full((), logits_row_stride, dtype=tl.int64)
        best_val = tl.full((), -float("inf"), dtype=tl.float32)
        best_tid = tl.full((), -1, dtype=tl.int32)
        for start in range(0, vocab_size, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            valid = offs < vocab_size
            vals = tl.load(row_base + offs, mask=valid, other=-float("inf"))
            blk_max = tl.max(vals, axis=0)
            if blk_max > best_val:
                is_max = valid & (vals == blk_max)
                cand_tid = tl.min(tl.where(is_max, offs, vocab_size), axis=0)
                best_val = blk_max
                best_tid = cand_tid.to(tl.int32)

        if best_tid >= 0 and best_tid < vocab_size:
            ban_row = ban_bits_ptr + q.to(tl.int64) * ban_bits_row_stride
            word = tl.load(ban_row + (best_tid >> 5))
            if ((word >> (best_tid & 31)) & 1) != 0:
                for start in range(0, vocab_size, BLOCK_SIZE):
                    offs = start + tl.arange(0, BLOCK_SIZE)
                    tl.store(row_base + offs, -float("inf"), mask=offs < vocab_size)
                tl.store(row_base + eos_token_id, 0.0)


def advance_choreo_rule(
    guard: DeviceGuard,
    rule_idx: int,
    slot_prior_state: torch.Tensor,
    slot_block_state: torch.Tensor,
    slot_latches: torch.Tensor,
    slot_cursor: torch.Tensor,
    enabled_gpu: torch.Tensor,
    idx_mapping: torch.Tensor,
    all_token_ids: torch.Tensor,
    prompt_len: torch.Tensor,
    total_len: torch.Tensor,
    *,
    unlock_count: torch.Tensor | None = None,
) -> None:
    """Advance a single v0.3 `require_prior` rule across active requests on GPU."""
    _require_triton()
    num_reqs = int(idx_mapping.shape[0])
    if num_reqs == 0:
        return
    rule = guard.choreo_rules[rule_idx]
    count_unlocks = unlock_count is not None
    unlock_count_arg = unlock_count if unlock_count is not None else guard.dead_end_count
    _advance_choreo_rule_kernel[(num_reqs,)](
        slot_prior_state,
        slot_block_state,
        slot_latches,
        slot_cursor,
        enabled_gpu,
        idx_mapping,
        all_token_ids,
        all_token_ids.stride(0),
        prompt_len,
        total_len,
        guard.tok_offsets,
        guard.tok_bytes,
        rule.prior_delta,
        rule.prior_accept,
        rule.block_delta,
        unlock_count_arg,
        count_unlocks,
        1 << int(rule_idx),
        int(rule.scope),
        guard.vocab_size,
        int(slot_latches.shape[0]),
        num_warps=1,
    )


def apply_entropy_circuit_breaker(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    enabled_gpu: torch.Tensor,
    entropy_ring: torch.Tensor,
    entropy_head: torch.Tensor,
    entropy_count: torch.Tensor,
    entropy_total_seen: torch.Tensor,
    last_entropy: torch.Tensor,
    trip_count: torch.Tensor,
    guard: DeviceGuard,
) -> torch.Tensor:
    """Evaluate v0.2 rolling Shannon entropy breaker on GPU (zero host syncs)."""
    _require_triton()
    num_rows = int(logits.shape[0])
    if num_rows == 0 or not guard.entropy_enabled:
        return logits
    v = min(int(logits.shape[1]), guard.vocab_size)
    _entropy_circuit_breaker_kernel[(num_rows,)](
        logits,
        logits.stride(0),
        expanded_idx_mapping,
        expanded_local_pos,
        enabled_gpu,
        entropy_ring,
        entropy_ring.stride(0),
        entropy_head,
        entropy_count,
        entropy_total_seen,
        last_entropy,
        trip_count,
        v,
        int(enabled_gpu.shape[0]),
        guard.eos_token_id,
        float(guard.max_entropy_nats),
        int(guard.entropy_window),
        int(guard.entropy_min_tokens),
        LOG_ONLY=bool(guard.log_only or guard.entropy_action == 2),
        BLOCK_SIZE=2048,
        num_warps=4,
    )
    return logits


def apply_choreo_rule_mask(
    logits: torch.Tensor,
    row_block_states: torch.Tensor,
    row_latches: torch.Tensor,
    rule_idx: int,
    rule_ban_bits: torch.Tensor,
    vocab_size: int,
    num_states: int,
) -> torch.Tensor:
    """Apply a single v0.3 `require_prior` rule's conditional ban mask on GPU (zero host sync)."""
    _require_triton()
    num_rows = int(logits.shape[0])
    if num_rows == 0:
        return logits
    v = min(int(logits.shape[1]), vocab_size)
    num_words = int(rule_ban_bits.shape[1])
    block_size = 4096
    grid = (num_rows, triton.cdiv(v, block_size))
    _apply_choreo_rule_bitmask_kernel[grid](
        logits,
        logits.stride(0),
        row_block_states,
        row_latches,
        1 << int(rule_idx),
        rule_ban_bits,
        rule_ban_bits.stride(0),
        v,
        num_words,
        num_states,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return logits


def apply_soft_penalty(
    logits: torch.Tensor,
    row_states: torch.Tensor,
    alpha: float,
    pen_offsets: torch.Tensor | None,
    pen_tids: torch.Tensor | None,
    pen_ratios: torch.Tensor | None,
    vocab_size: int,
    num_states: int,
    *,
    row_latches: torch.Tensor | None = None,
    rule_idx: int = -1,
) -> torch.Tensor:
    """Apply v0.5 sparse prefix-depth soft logit penalties on GPU (zero host sync)."""
    if alpha <= 0.0 or pen_offsets is None or pen_tids is None or pen_ratios is None:
        return logits
    _require_triton()
    num_rows = int(logits.shape[0])
    if num_rows == 0:
        return logits
    v = min(int(logits.shape[1]), vocab_size)
    use_latches = row_latches is not None and rule_idx >= 0
    latches_arg = row_latches if row_latches is not None else row_states
    rule_bit = (1 << int(rule_idx)) if rule_idx >= 0 else 0
    _apply_soft_penalty_kernel[(num_rows,)](
        logits,
        logits.stride(0),
        row_states,
        latches_arg,
        rule_bit,
        use_latches,
        pen_offsets,
        pen_tids,
        pen_ratios,
        float(alpha),
        v,
        num_states,
        BLOCK_SIZE=128,
        num_warps=2,
    )
    return logits


def advance_conditional_rule(
    guard: DeviceGuard,
    rule_idx: int,
    slot_enter_state: torch.Tensor,
    slot_exit_state: torch.Tensor,
    slot_block_state: torch.Tensor,
    slot_active_mask: torch.Tensor,
    slot_cursor: torch.Tensor,
    enabled_gpu: torch.Tensor,
    idx_mapping: torch.Tensor,
    all_token_ids: torch.Tensor,
    prompt_len: torch.Tensor,
    total_len: torch.Tensor,
) -> None:
    """Advance a single v0.6 context-gated `conditionals` rule across active slots on GPU."""
    _require_triton()
    num_reqs = int(idx_mapping.shape[0])
    if num_reqs == 0:
        return
    rule = guard.conditional_rules[rule_idx]
    _advance_conditional_rule_kernel[(num_reqs,)](
        slot_enter_state,
        slot_exit_state,
        slot_block_state,
        slot_active_mask,
        slot_cursor,
        enabled_gpu,
        idx_mapping,
        all_token_ids,
        all_token_ids.stride(0),
        prompt_len,
        total_len,
        guard.tok_offsets,
        guard.tok_bytes,
        rule.enter_delta,
        rule.enter_accept,
        rule.enter_start_text,
        rule.exit_delta,
        rule.exit_accept,
        rule.exit_start_text,
        rule.block_delta,
        rule.block_start_text,
        1 << int(rule_idx),
        guard.vocab_size,
        int(slot_active_mask.shape[0]),
        num_warps=1,
    )


def apply_conditional_rule_mask(
    logits: torch.Tensor,
    row_block_states: torch.Tensor,
    row_active_mask: torch.Tensor,
    rule_idx: int,
    rule_ban_bits: torch.Tensor,
    vocab_size: int,
    num_states: int,
) -> torch.Tensor:
    """Apply a single v0.6 `conditionals` rule ban mask on GPU when its context bit is 1."""
    _require_triton()
    num_rows = int(logits.shape[0])
    if num_rows == 0:
        return logits
    v = min(int(logits.shape[1]), vocab_size)
    num_words = int(rule_ban_bits.shape[1])
    block_size = 4096
    grid = (num_rows, triton.cdiv(v, block_size))
    _apply_conditional_rule_bitmask_kernel[grid](
        logits,
        logits.stride(0),
        row_block_states,
        row_active_mask,
        1 << int(rule_idx),
        rule_ban_bits,
        rule_ban_bits.stride(0),
        v,
        num_words,
        num_states,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return logits


def apply_force_eos_if_top1_banned(
    logits: torch.Tensor,
    row_states: torch.Tensor,
    ban_bits: torch.Tensor,
    vocab_size: int,
    num_states: int,
    eos_token_id: int,
    *,
    gate_mask: torch.Tensor | None = None,
    rule_idx: int = -1,
    gate_mode: int = 0,
) -> torch.Tensor:
    """Force EOS on GPU when top-1 token is banned (`gate_mode`: 0=base, 1=choreo, 2=cond)."""
    _require_triton()
    num_rows = int(logits.shape[0])
    if num_rows == 0 or eos_token_id < 0:
        return logits
    v = min(int(logits.shape[1]), vocab_size)
    gate_arg = gate_mask if gate_mask is not None else row_states
    rule_bit = (1 << int(rule_idx)) if rule_idx >= 0 else 0
    _force_eos_if_top1_banned_kernel[(num_rows,)](
        logits,
        logits.stride(0),
        row_states,
        gate_arg,
        rule_bit,
        gate_mode,
        ban_bits,
        ban_bits.stride(0),
        v,
        num_states,
        eos_token_id,
        BLOCK_SIZE=2048,
        num_warps=4,
    )
    return logits
