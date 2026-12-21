//! Byte-level pattern normaliser, NFA, equivalence-class subset construction,
//! and Hopcroft DFA minimiser in pure Rust.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use crate::policy::{BlockRules, WordBoundary};
use crate::regex::{emit_regex_nfa, parse_regex, RegexAst};

const C_BOUNDARY: usize = 0;
const C_WORD: usize = 1;

const WS_CHARS: &[char] = &[
    ' ', '\t', '\n', '\x0b', '\x0c', '\r', '\u{00a0}', '\u{2000}', '\u{2001}', '\u{2002}',
    '\u{2003}', '\u{2004}', '\u{2005}', '\u{2006}', '\u{2007}', '\u{2008}', '\u{2009}',
    '\u{200a}', '\u{202f}', '\u{205f}', '\u{3000}',
];

#[inline]
pub fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Element {
    CharAlt(Vec<Vec<u8>>), // sorted unique UTF-8 byte alternatives
    WsRun,
}

#[derive(Debug, Clone)]
pub struct PatternSpec {
    pub source: String,
    pub elements: Vec<Element>,
    pub regex: Option<RegexAst>,
    pub left_boundary: bool,
    pub right_boundary: bool,
}

#[derive(Debug, Clone)]
pub struct ByteDfa {
    pub num_states: usize,
    pub delta: Vec<i32>,  // [num_states * 256]
    pub accept: Vec<u8>,  // [num_states], 0 or 1
    pub start_text: usize,
    pub start_mid: usize,
    pub patterns: Vec<PatternSpec>,
}

impl ByteDfa {
    /// Walk `data` from `state`; returns `(end_state, hit_any_accept)`.
    #[inline]
    pub fn walk(&self, mut state: usize, data: &[u8]) -> (usize, bool) {
        let mut hit = false;
        for &b in data {
            state = self.delta[state * 256 + (b as usize)] as usize;
            if self.accept[state] != 0 {
                hit = true;
            }
        }
        (state, hit)
    }

    #[inline]
    pub fn contains_banned(&self, data: &[u8]) -> bool {
        self.walk(self.start_text, data).1
    }

    /// Return all 1-based exclusive byte offsets where an accepting state is visited.
    pub fn match_end_offsets(&self, data: &[u8]) -> Vec<usize> {
        let mut out = Vec::new();
        let mut state = self.start_text;
        for (idx, &b) in data.iter().enumerate() {
            state = self.delta[state * 256 + (b as usize)] as usize;
            if self.accept[state] != 0 {
                out.push(idx + 1);
            }
        }
        out
    }
}

fn char_to_alt(ch: char, case_sensitive: bool) -> Element {
    let mut set: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut buf = [0u8; 4];
    set.insert(ch.encode_utf8(&mut buf).as_bytes().to_vec());
    if !case_sensitive {
        let lower: Vec<char> = ch.to_lowercase().collect();
        if lower.len() == 1 {
            set.insert(lower[0].encode_utf8(&mut buf).as_bytes().to_vec());
        }
        let upper: Vec<char> = ch.to_uppercase().collect();
        if upper.len() == 1 {
            set.insert(upper[0].encode_utf8(&mut buf).as_bytes().to_vec());
        }
    }
    Element::CharAlt(set.into_iter().collect())
}

pub fn normalize_policy(block: &BlockRules) -> Vec<PatternSpec> {
    let left_boundary = matches!(
        block.word_boundary,
        WordBoundary::Left | WordBoundary::Both
    );
    let right_boundary = matches!(
        block.word_boundary,
        WordBoundary::Right | WordBoundary::Both
    );
    let mut out: Vec<PatternSpec> = Vec::with_capacity(block.words.len() + block.patterns.len());
    let mut seen: HashMap<Vec<Element>, usize> = HashMap::new();

    for word in &block.words {
        let mut elements: Vec<Element> = Vec::new();
        if block.normalize_whitespace {
            let trimmed = word.trim();
            let mut in_ws = false;
            for ch in trimmed.chars() {
                if ch.is_whitespace() {
                    if !in_ws {
                        elements.push(Element::WsRun);
                        in_ws = true;
                    }
                } else {
                    in_ws = false;
                    elements.push(char_to_alt(ch, block.case_sensitive));
                }
            }
        } else {
            for ch in word.chars() {
                if ch.is_whitespace() {
                    let mut buf = [0u8; 4];
                    elements.push(Element::CharAlt(vec![ch
                        .encode_utf8(&mut buf)
                        .as_bytes()
                        .to_vec()]));
                } else {
                    elements.push(char_to_alt(ch, block.case_sensitive));
                }
            }
        }
        if !elements.is_empty() && !seen.contains_key(&elements) {
            seen.insert(elements.clone(), out.len());
            out.push(PatternSpec {
                source: word.clone(),
                elements,
                regex: None,
                left_boundary,
                right_boundary,
            });
        }
    }

    for pat in &block.patterns {
        if let Ok(ast) = parse_regex(pat, block.case_sensitive) {
            out.push(PatternSpec {
                source: pat.clone(),
                elements: Vec::new(),
                regex: Some(ast),
                left_boundary,
                right_boundary,
            });
        }
    }
    out
}

fn ws_byte_seqs() -> Vec<Vec<u8>> {
    let mut buf = [0u8; 4];
    WS_CHARS
        .iter()
        .map(|&ch| ch.encode_utf8(&mut buf).as_bytes().to_vec())
        .collect()
}

fn build_nfa(
    patterns: &[PatternSpec],
) -> (Vec<BTreeMap<u8, BTreeSet<usize>>>, Vec<Vec<usize>>, Vec<bool>) {
    let mut edges: Vec<BTreeMap<u8, BTreeSet<usize>>> = vec![BTreeMap::new(), BTreeMap::new()];
    let mut eps: Vec<Vec<usize>> = vec![Vec::new(), Vec::new()];
    let mut is_final: Vec<bool> = vec![false, false];

    for b in 0u8..=255 {
        let next_ctx = if is_word_byte(b) { C_WORD } else { C_BOUNDARY };
        edges[C_BOUNDARY].entry(b).or_default().insert(next_ctx);
        edges[C_WORD].entry(b).or_default().insert(next_ctx);
    }

    let ws_seqs = ws_byte_seqs();

    let alloc = |edges: &mut Vec<BTreeMap<u8, BTreeSet<usize>>>,
                 eps: &mut Vec<Vec<usize>>,
                 is_final: &mut Vec<bool>|
     -> usize {
        let id = edges.len();
        edges.push(BTreeMap::new());
        eps.push(Vec::new());
        is_final.push(false);
        id
    };

    let add_byte_trie = |edges: &mut Vec<BTreeMap<u8, BTreeSet<usize>>>,
                         eps: &mut Vec<Vec<usize>>,
                         is_final: &mut Vec<bool>,
                         sources: &[usize],
                         dst: usize,
                         seqs: &[Vec<u8>]| {
        let mut prefix_nodes: HashMap<Vec<u8>, usize> = HashMap::new();
        for seq in seqs {
            if seq.is_empty() {
                continue;
            }
            for k in 1..seq.len() {
                let pref = seq[..k].to_vec();
                if !prefix_nodes.contains_key(&pref) {
                    let nid = alloc(edges, eps, is_final);
                    prefix_nodes.insert(pref, nid);
                }
            }
            if seq.len() == 1 {
                for &src in sources {
                    edges[src].entry(seq[0]).or_default().insert(dst);
                }
            } else {
                let first_mid = prefix_nodes[&seq[..1]];
                for &src in sources {
                    edges[src].entry(seq[0]).or_default().insert(first_mid);
                }
                for k in 1..(seq.len() - 1) {
                    let u = prefix_nodes[&seq[..k]];
                    let v = prefix_nodes[&seq[..k + 1]];
                    edges[u].entry(seq[k]).or_default().insert(v);
                }
                let last_u = prefix_nodes[&seq[..seq.len() - 1]];
                edges[last_u].entry(seq[seq.len() - 1]).or_default().insert(dst);
            }
        }
    };

    for pat in patterns {
        let entry_sources: &[usize] = if pat.left_boundary {
            &[C_BOUNDARY]
        } else {
            &[C_BOUNDARY, C_WORD]
        };

        let pre_final = if let Some(ref ast) = pat.regex {
            let re_entry = alloc(&mut edges, &mut eps, &mut is_final);
            let re_exit = alloc(&mut edges, &mut eps, &mut is_final);
            for &src in entry_sources {
                eps[src].push(re_entry);
            }
            emit_regex_nfa(ast, re_entry, re_exit, &mut edges, &mut eps);
            let prev_len = edges.len();
            is_final.resize(prev_len, false);
            re_exit
        } else {
            let mut chain: Vec<usize> = Vec::with_capacity(pat.elements.len());
            for _ in 0..pat.elements.len() {
                chain.push(alloc(&mut edges, &mut eps, &mut is_final));
            }
            for (idx, elem) in pat.elements.iter().enumerate() {
                let dst = chain[idx];
                let srcs: &[usize] = if idx == 0 {
                    entry_sources
                } else {
                    &chain[idx - 1..idx]
                };
                match elem {
                    Element::CharAlt(alts) => {
                        add_byte_trie(&mut edges, &mut eps, &mut is_final, srcs, dst, alts);
                    }
                    Element::WsRun => {
                        add_byte_trie(&mut edges, &mut eps, &mut is_final, srcs, dst, &ws_seqs);
                        add_byte_trie(&mut edges, &mut eps, &mut is_final, &[dst], dst, &ws_seqs);
                    }
                }
            }
            *chain.last().unwrap()
        };

        if pat.right_boundary {
            let final_node = alloc(&mut edges, &mut eps, &mut is_final);
            is_final[final_node] = true;
            for b in 0u8..=255 {
                if !is_word_byte(b) {
                    edges[pre_final].entry(b).or_default().insert(final_node);
                }
            }
        } else {
            is_final[pre_final] = true;
        }
    }

    (edges, eps, is_final)
}

fn eps_closure(seed: &[usize], eps: &[Vec<usize>]) -> Vec<usize> {
    let mut visited: BTreeSet<usize> = seed.iter().copied().collect();
    let mut stack: Vec<usize> = seed.to_vec();
    while let Some(u) = stack.pop() {
        if let Some(targets) = eps.get(u) {
            for &v in targets {
                if visited.insert(v) {
                    stack.push(v);
                }
            }
        }
    }
    visited.into_iter().collect()
}

/// Partition 0..255 into equivalence classes with identical NFA transitions.
fn compute_byte_classes(edges: &[BTreeMap<u8, BTreeSet<usize>>]) -> ([usize; 256], Vec<u8>) {
    let mut sig_to_class: HashMap<Vec<(usize, Vec<usize>)>, usize> = HashMap::new();
    let mut byte_to_class = [0usize; 256];
    let mut class_rep: Vec<u8> = Vec::new();

    for b in 0u8..=255 {
        let mut sig: Vec<(usize, Vec<usize>)> = Vec::new();
        for (node, map) in edges.iter().enumerate() {
            if let Some(tgts) = map.get(&b) {
                sig.push((node, tgts.iter().copied().collect()));
            }
        }
        let cid = if let Some(&existing) = sig_to_class.get(&sig) {
            existing
        } else {
            let id = class_rep.len();
            sig_to_class.insert(sig, id);
            class_rep.push(b);
            id
        };
        byte_to_class[b as usize] = cid;
    }

    (byte_to_class, class_rep)
}

/// Partition-refinement (Hopcroft/Moore) minimisation over equivalence classes.
fn minimize_dfa(
    num_states: usize,
    num_classes: usize,
    class_delta: &[usize],
    accept: &[u8],
    start_text: usize,
    start_mid: usize,
) -> (usize, Vec<usize>, Vec<u8>, usize, usize) {
    let mut part_of = vec![0usize; num_states];
    let mut has_acc = false;
    let mut has_non = false;
    for q in 0..num_states {
        if accept[q] != 0 {
            part_of[q] = 1;
            has_acc = true;
        } else {
            part_of[q] = 0;
            has_non = true;
        }
    }
    if !(has_acc && has_non) {
        return (
            num_states,
            class_delta.to_vec(),
            accept.to_vec(),
            start_text,
            start_mid,
        );
    }

    loop {
        let mut sig_map: HashMap<(usize, Vec<usize>), usize> = HashMap::new();
        let mut new_part = vec![0usize; num_states];
        let mut next_id = 0usize;
        for q in 0..num_states {
            let mut row = Vec::with_capacity(num_classes);
            let base = q * num_classes;
            for c in 0..num_classes {
                row.push(part_of[class_delta[base + c]]);
            }
            let key = (part_of[q], row);
            let pid = *sig_map.entry(key).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            });
            new_part[q] = pid;
        }
        if new_part == part_of {
            break;
        }
        part_of = new_part;
    }

    let new_num = part_of.iter().copied().max().unwrap_or(0) + 1;
    let mut rep = vec![usize::MAX; new_num];
    for q in 0..num_states {
        let p = part_of[q];
        if rep[p] == usize::MAX {
            rep[p] = q;
        }
    }

    let mut new_delta = vec![0usize; new_num * num_classes];
    let mut new_accept = vec![0u8; new_num];
    for p in 0..new_num {
        let rq = rep[p];
        new_accept[p] = accept[rq];
        for c in 0..num_classes {
            new_delta[p * num_classes + c] = part_of[class_delta[rq * num_classes + c]];
        }
    }

    (
        new_num,
        new_delta,
        new_accept,
        part_of[start_text],
        part_of[start_mid],
    )
}

/// Compile normalized `PatternSpec` list into a deterministic byte DFA.
/// When `patterns` is empty (e.g. an entropy-only v0.2 policy), returns a
/// trivial 1-state non-accepting DFA.
pub fn compile_dfa(
    patterns: &[PatternSpec],
    max_states: usize,
    minimize: bool,
) -> Result<ByteDfa, String> {
    if max_states < 1 {
        return Err(format!(
            "limits.max_dfa_states={max_states} is too small (need >= 1)"
        ));
    }
    if patterns.is_empty() {
        return Ok(ByteDfa {
            num_states: 1,
            delta: vec![0i32; 256],
            accept: vec![0u8; 1],
            start_text: 0,
            start_mid: 0,
            patterns: Vec::new(),
        });
    }

    let (edges, eps, is_final) = build_nfa(patterns);
    let (byte_to_class, class_rep) = compute_byte_classes(&edges);
    let num_classes = class_rep.len();

    // Subset construction over byte equivalence classes.
    let mut state_map: HashMap<Vec<usize>, usize> = HashMap::new();
    let mut state_sets: Vec<Vec<usize>> = Vec::new();
    let mut class_delta: Vec<usize> = Vec::new();
    let mut accept: Vec<u8> = Vec::new();
    let mut queue: VecDeque<usize> = VecDeque::new();

    let register = |set: Vec<usize>,
                    state_map: &mut HashMap<Vec<usize>, usize>,
                    state_sets: &mut Vec<Vec<usize>>,
                    class_delta: &mut Vec<usize>,
                    accept: &mut Vec<u8>,
                    queue: &mut VecDeque<usize>|
     -> Result<usize, String> {
        if let Some(&id) = state_map.get(&set) {
            return Ok(id);
        }
        let id = state_sets.len();
        if id >= max_states {
            return Err(format!(
                "DFA state count exceeded limits.max_dfa_states={max_states}; \
                 increase limits.max_dfa_states or simplify block.words"
            ));
        }
        let acc = if set.iter().any(|&n| is_final[n]) { 1 } else { 0 };
        state_map.insert(set.clone(), id);
        state_sets.push(set);
        class_delta.resize((id + 1) * num_classes, 0);
        accept.push(acc);
        queue.push_back(id);
        Ok(id)
    };

    let start_text = register(
        eps_closure(&[C_BOUNDARY], &eps),
        &mut state_map,
        &mut state_sets,
        &mut class_delta,
        &mut accept,
        &mut queue,
    )?;
    let start_mid = register(
        eps_closure(&[C_WORD], &eps),
        &mut state_map,
        &mut state_sets,
        &mut class_delta,
        &mut accept,
        &mut queue,
    )?;

    let mut next_buf: BTreeSet<usize> = BTreeSet::new();
    while let Some(sid) = queue.pop_front() {
        let cur_nodes = state_sets[sid].clone();
        for (cid, &rep_b) in class_rep.iter().enumerate() {
            next_buf.clear();
            for &n in &cur_nodes {
                if let Some(tgts) = edges[n].get(&rep_b) {
                    for &t in tgts {
                        next_buf.insert(t);
                    }
                }
            }
            let raw_targets: Vec<usize> = next_buf.iter().copied().collect();
            let target_vec = eps_closure(&raw_targets, &eps);
            let tid = register(
                target_vec,
                &mut state_map,
                &mut state_sets,
                &mut class_delta,
                &mut accept,
                &mut queue,
            )?;
            class_delta[sid * num_classes + cid] = tid;
        }
    }

    let (final_states, final_cdelta, final_accept, final_start_text, final_start_mid) = if minimize
    {
        minimize_dfa(
            state_sets.len(),
            num_classes,
            &class_delta,
            &accept,
            start_text,
            start_mid,
        )
    } else {
        (state_sets.len(), class_delta, accept, start_text, start_mid)
    };

    // Expand class transitions to dense [final_states, 256] int32 table.
    let mut delta = vec![0i32; final_states * 256];
    for q in 0..final_states {
        let cbase = q * num_classes;
        let dbase = q * 256;
        for b in 0..256 {
            delta[dbase + b] = final_cdelta[cbase + byte_to_class[b]] as i32;
        }
    }

    Ok(ByteDfa {
        num_states: final_states,
        delta,
        accept: final_accept,
        start_text: final_start_text,
        start_mid: final_start_mid,
        patterns: patterns.to_vec(),
    })
}
