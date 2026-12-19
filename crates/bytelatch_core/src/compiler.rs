//! Parallel (rayon) ban-bitmask table compiler.
//!
//! For each DFA state `q in 0..num_states` and token `t in 0..vocab_size`:
//!   `BAN[q, t] = 1` iff walking `B(t)` (`tok_bytes[tok_offsets[t]..tok_offsets[t+1]]`)
//!   from state `q` through `delta[S, 256]` visits any state with `accept[s] != 0`.
//!
//! Empty-byte tokens (`len(B(t)) == 0`, including special tokens and EOS) always
//! yield `BAN[q, t] = 0` for every state `q` (ADR-007).

use rayon::prelude::*;

/// Compile packed `ban_bits[num_states * num_words]` (`uint32` little-endian, bit `t & 31`
/// of word `t >> 5` is `1` = BANNED, `0` = ALLOWED) in parallel across DFA states.
pub fn compile_ban_bits(
    delta: &[i32],
    accept: &[u8],
    tok_offsets: &[i32],
    tok_bytes: &[u8],
    num_states: usize,
    vocab_size: usize,
    out_ban_bits: &mut [u32],
) -> Result<(), &'static str> {
    if num_states == 0 || vocab_size == 0 {
        return Err("num_states and vocab_size must be > 0");
    }
    let num_words = (vocab_size + 31) / 32;
    if delta.len() < num_states * 256
        || accept.len() < num_states
        || tok_offsets.len() < vocab_size + 1
        || out_ban_bits.len() < num_states * num_words
    {
        return Err("slice length mismatch in compile_ban_bits");
    }

    // Parallelize across states: each row owns a disjoint `num_words` slice of `out_ban_bits`.
    out_ban_bits[..num_states * num_words]
        .par_chunks_mut(num_words)
        .enumerate()
        .for_each(|(q0, row_words)| {
            row_words.fill(0u32);
            for w in 0..num_words {
                let base_tid = w * 32;
                let end_tid = (base_tid + 32).min(vocab_size);
                let mut packed: u32 = 0;

                for tid in base_tid..end_tid {
                    let b_start = tok_offsets[tid] as usize;
                    let b_end = tok_offsets[tid + 1] as usize;
                    if b_start >= b_end || b_end > tok_bytes.len() {
                        continue;
                    }
                    let mut q = q0;
                    let mut hit = false;
                    // Safety: `b_start..b_end` verified in bounds above.
                    for &byte in &tok_bytes[b_start..b_end] {
                        let nxt = delta[q * 256 + (byte as usize)] as usize;
                        q = nxt;
                        if accept[q] != 0 {
                            hit = true;
                            break;
                        }
                    }
                    if hit {
                        packed |= 1u32 << (tid - base_tid);
                    }
                }
                row_words[w] = packed;
            }
        });

    Ok(())
}
