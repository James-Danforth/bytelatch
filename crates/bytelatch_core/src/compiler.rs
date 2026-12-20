//! Parallel (rayon) ban-bitmask table compiler.
//!
//! For each DFA state `q in 0..num_states` and token `t in 0..vocab_size`:
//!   `BAN[q, t] = 1` iff walking `B(t)` (`tok_bytes[tok_offsets[t]..tok_offsets[t+1]]`)
//!   from state `q` through `delta[S, 256]` visits any state with `accept[s] != 0`.
//!
//! Empty-byte tokens (`len(B(t)) == 0`, including special tokens and EOS) always
//! yield `BAN[q, t] = 0` for every state `q` (ADR-007).

use std::collections::VecDeque;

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

/// Compute per-state prefix depth ratios in `[0.0, 1.0)` via forward & reverse BFS.
///
/// Start states and dead/non-prefix states have `0.0`. Non-accepting states that
/// are strictly partway toward an accepting state get:
///   `depth_ratio[q] = dist_from_start[q] / (dist_from_start[q] + dist_to_accept[q])`
pub fn compute_state_depths(
    delta: &[i32],
    accept: &[u8],
    num_states: usize,
    start_text: usize,
    start_mid: usize,
) -> Vec<f32> {
    if num_states == 0 || delta.len() < num_states * 256 || accept.len() < num_states {
        return vec![0.0; num_states];
    }
    let inf = u32::MAX;

    // 1. Forward BFS from start states
    let mut dist_start = vec![inf; num_states];
    let mut q = VecDeque::new();
    for s in [start_text, start_mid] {
        if s < num_states && dist_start[s] == inf {
            dist_start[s] = 0;
            q.push_back(s);
        }
    }
    while let Some(u) = q.pop_front() {
        let d = dist_start[u] + 1;
        let row = &delta[u * 256..(u + 1) * 256];
        for &nxt in row {
            let v = nxt as usize;
            if v < num_states && dist_start[v] == inf {
                dist_start[v] = d;
                q.push_back(v);
            }
        }
    }

    // 2. Build deduplicated reverse adjacency list & run reverse BFS from accepting states
    let mut rev: Vec<Vec<usize>> = vec![Vec::new(); num_states];
    for u in 0..num_states {
        let row = &delta[u * 256..(u + 1) * 256];
        let mut seen = [false; 256];
        let mut big_seen: Option<Vec<bool>> = if num_states > 256 {
            Some(vec![false; num_states])
        } else {
            None
        };
        for &nxt in row {
            let v = nxt as usize;
            if v >= num_states {
                continue;
            }
            if let Some(ref mut bs) = big_seen {
                if !bs[v] {
                    bs[v] = true;
                    rev[v].push(u);
                }
            } else if !seen[v] {
                seen[v] = true;
                rev[v].push(u);
            }
        }
    }

    let mut dist_acc = vec![inf; num_states];
    for s in 0..num_states {
        if accept[s] != 0 {
            dist_acc[s] = 0;
            q.push_back(s);
        }
    }
    while let Some(v) = q.pop_front() {
        let d = dist_acc[v] + 1;
        for &u in &rev[v] {
            if dist_acc[u] == inf {
                dist_acc[u] = d;
                q.push_back(u);
            }
        }
    }

    // 3. Compute progress ratio in (0, 1) for non-accepting prefix states (>= 2 bytes deep
    //    so single-letter coincidental endings like "password" -> 'd' before "DROP" aren't penalized)
    let mut ratios = vec![0.0f32; num_states];
    for s in 0..num_states {
        if accept[s] == 0 && dist_start[s] >= 2 && dist_start[s] < inf && dist_acc[s] < inf {
            ratios[s] = (dist_start[s] as f32) / ((dist_start[s] + dist_acc[s]) as f32);
        }
    }
    ratios
}

/// Compile sparse per-state soft-penalty entries `(token_id, depth_ratio)` for non-banned
/// tokens that strictly advance deeper into a banned phrase.
pub fn compile_prefix_penalties(
    delta: &[i32],
    accept: &[u8],
    depth_ratios: &[f32],
    tok_offsets: &[i32],
    tok_bytes: &[u8],
    num_states: usize,
    vocab_size: usize,
) -> Vec<Vec<(u32, f32)>> {
    if num_states == 0 || vocab_size == 0 || depth_ratios.iter().all(|&r| r <= 0.0) {
        return vec![Vec::new(); num_states];
    }
    (0..num_states)
        .into_par_iter()
        .map(|q0| {
            let base_r = depth_ratios[q0];
            let mut entries = Vec::new();
            for tid in 0..vocab_size {
                let b_start = tok_offsets[tid] as usize;
                let b_end = tok_offsets[tid + 1] as usize;
                if b_start >= b_end || b_end > tok_bytes.len() {
                    continue;
                }
                let mut q = q0;
                let mut hit = false;
                for &byte in &tok_bytes[b_start..b_end] {
                    q = delta[q * 256 + (byte as usize)] as usize;
                    if accept[q] != 0 {
                        hit = true;
                        break;
                    }
                }
                if !hit {
                    let end_r = depth_ratios[q];
                    if end_r > base_r {
                        entries.push((tid as u32, end_r));
                    }
                }
            }
            entries
        })
        .collect()
}
