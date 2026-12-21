//! Safe, bounded Thompson-NFA regex parser for byte-level DFAs.
//!
//! Supports linear-time regular expressions without backtracking:
//! - Literals (UTF-8, respecting `case_sensitive`)
//! - Escapes: `\.`, `\*`, `\+`, `\?`, `\(`, `\)`, `\[`, `\]`, `\{`, `\}`, `\|`, `\\`,
//!   `\n`, `\r`, `\t`, `\d`, `\D`, `\w`, `\W`, `\s`, `\S`
//! - Wildcard `.` (any byte except `\n`)
//! - Character classes `[a-z0-9_]`, `[^...]`
//! - Grouping `(...)` and `(?:...)`
//! - Alternation `|`
//! - Quantifiers `*`, `+`, `?`, `{n}`, `{n,}`, `{n,m}` (capped at `MAX_REPEAT`)

use std::collections::{BTreeMap, BTreeSet};

pub const MAX_REGEX_BYTES: usize = 512;
pub const MAX_REGEX_REPEAT: usize = 64;
pub const MAX_REGEX_NODES: usize = 1024;

#[derive(Debug, Clone)]
pub enum RegexAst {
    Empty,
    ByteSet([u64; 4]),
    Utf8Alt(Vec<Vec<u8>>),
    Concat(Vec<RegexAst>),
    Alt(Vec<RegexAst>),
    Repeat {
        inner: Box<RegexAst>,
        min: usize,
        max: Option<usize>,
    },
}

#[inline]
fn set_byte(bits: &mut [u64; 4], b: u8) {
    bits[(b >> 6) as usize] |= 1u64 << (b & 63);
}

#[inline]
fn has_byte(bits: &[u64; 4], b: u8) -> bool {
    (bits[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
}

fn byte_set_ascii_word() -> [u64; 4] {
    let mut bits = [0u64; 4];
    for b in b'0'..=b'9' {
        set_byte(&mut bits, b);
    }
    for b in b'A'..=b'Z' {
        set_byte(&mut bits, b);
    }
    for b in b'a'..=b'z' {
        set_byte(&mut bits, b);
    }
    set_byte(&mut bits, b'_');
    bits
}

fn byte_set_digit() -> [u64; 4] {
    let mut bits = [0u64; 4];
    for b in b'0'..=b'9' {
        set_byte(&mut bits, b);
    }
    bits
}

fn byte_set_space() -> [u64; 4] {
    let mut bits = [0u64; 4];
    for &b in b" \t\n\r\x0b\x0c" {
        set_byte(&mut bits, b);
    }
    bits
}

fn invert_byte_set(bits: [u64; 4]) -> [u64; 4] {
    [
        !bits[0],
        !bits[1],
        !bits[2],
        !bits[3],
    ]
}

fn or_byte_sets(a: &mut [u64; 4], b: &[u64; 4]) {
    for i in 0..4 {
        a[i] |= b[i];
    }
}

fn char_utf8_alts(ch: char, case_sensitive: bool) -> RegexAst {
    if ch.is_ascii() {
        let mut bits = [0u64; 4];
        let b = ch as u8;
        set_byte(&mut bits, b);
        if !case_sensitive {
            if b.is_ascii_lowercase() {
                set_byte(&mut bits, b.to_ascii_uppercase());
            } else if b.is_ascii_uppercase() {
                set_byte(&mut bits, b.to_ascii_lowercase());
            }
        }
        return RegexAst::ByteSet(bits);
    }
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
    RegexAst::Utf8Alt(set.into_iter().collect())
}

struct Parser {
    chars: Vec<char>,
    pos: usize,
    case_sensitive: bool,
    nodes: usize,
}

impl Parser {
    fn new(pattern: &str, case_sensitive: bool) -> Result<Self, String> {
        if pattern.is_empty() {
            return Err("regex pattern must not be empty".to_string());
        }
        if pattern.len() > MAX_REGEX_BYTES {
            return Err(format!(
                "regex pattern exceeds {MAX_REGEX_BYTES} UTF-8 bytes"
            ));
        }
        Ok(Self {
            chars: pattern.chars().collect(),
            pos: 0,
            case_sensitive,
            nodes: 0,
        })
    }

    fn bump_node(&mut self) -> Result<(), String> {
        self.nodes += 1;
        if self.nodes > MAX_REGEX_NODES {
            return Err(format!(
                "regex AST exceeded {MAX_REGEX_NODES} nodes; simplify pattern"
            ));
        }
        Ok(())
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += 1;
        Some(c)
    }

    fn parse_alt(&mut self) -> Result<RegexAst, String> {
        let mut branches = vec![self.parse_concat()?];
        while self.peek() == Some('|') {
            self.next();
            branches.push(self.parse_concat()?);
        }
        if branches.len() == 1 {
            Ok(branches.pop().unwrap())
        } else {
            self.bump_node()?;
            Ok(RegexAst::Alt(branches))
        }
    }

    fn parse_concat(&mut self) -> Result<RegexAst, String> {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == ')' || c == '|' {
                break;
            }
            items.push(self.parse_quantified()?);
        }
        if items.is_empty() {
            Ok(RegexAst::Empty)
        } else if items.len() == 1 {
            Ok(items.pop().unwrap())
        } else {
            self.bump_node()?;
            Ok(RegexAst::Concat(items))
        }
    }

    fn parse_quantified(&mut self) -> Result<RegexAst, String> {
        let mut atom = self.parse_atom()?;
        loop {
            match self.peek() {
                Some('*') => {
                    self.next();
                    self.bump_node()?;
                    atom = RegexAst::Repeat {
                        inner: Box::new(atom),
                        min: 0,
                        max: None,
                    };
                }
                Some('+') => {
                    self.next();
                    self.bump_node()?;
                    atom = RegexAst::Repeat {
                        inner: Box::new(atom),
                        min: 1,
                        max: None,
                    };
                }
                Some('?') => {
                    self.next();
                    self.bump_node()?;
                    atom = RegexAst::Repeat {
                        inner: Box::new(atom),
                        min: 0,
                        max: Some(1),
                    };
                }
                Some('{') => {
                    let (min, max) = self.parse_brace_quantifier()?;
                    self.bump_node()?;
                    atom = RegexAst::Repeat {
                        inner: Box::new(atom),
                        min,
                        max,
                    };
                }
                _ => break,
            }
        }
        Ok(atom)
    }

    fn parse_brace_quantifier(&mut self) -> Result<(usize, Option<usize>), String> {
        self.next(); // consume '{'
        let min = self.parse_uint("quantifier min")?;
        if min > MAX_REGEX_REPEAT {
            return Err(format!(
                "regex quantifier {{{min}}} exceeds max {MAX_REGEX_REPEAT}"
            ));
        }
        match self.peek() {
            Some('}') => {
                self.next();
                Ok((min, Some(min)))
            }
            Some(',') => {
                self.next();
                if self.peek() == Some('}') {
                    self.next();
                    Ok((min, None))
                } else {
                    let max = self.parse_uint("quantifier max")?;
                    if max > MAX_REGEX_REPEAT {
                        return Err(format!(
                            "regex quantifier max {max} exceeds max {MAX_REGEX_REPEAT}"
                        ));
                    }
                    if max < min {
                        return Err(format!("regex quantifier {{{min},{max}}}: max < min"));
                    }
                    if self.next() != Some('}') {
                        return Err("unclosed '{' quantifier in regex".to_string());
                    }
                    Ok((min, Some(max)))
                }
            }
            _ => Err("invalid '{...}' quantifier syntax in regex".to_string()),
        }
    }

    fn parse_uint(&mut self, label: &str) -> Result<usize, String> {
        let mut val: usize = 0;
        let mut digits = 0;
        while let Some(c) = self.peek() {
            if let Some(d) = c.to_digit(10) {
                self.next();
                val = val
                    .checked_mul(10)
                    .and_then(|v| v.checked_add(d as usize))
                    .ok_or_else(|| format!("{label} overflow in regex"))?;
                digits += 1;
            } else {
                break;
            }
        }
        if digits == 0 {
            return Err(format!("expected integer for {label} in regex"));
        }
        Ok(val)
    }

    fn parse_atom(&mut self) -> Result<RegexAst, String> {
        let Some(c) = self.next() else {
            return Err("unexpected end of regex".to_string());
        };
        self.bump_node()?;
        match c {
            '(' => {
                if self.peek() == Some('?') {
                    self.next();
                    if self.peek() == Some(':') {
                        self.next();
                    } else {
                        return Err(
                            "unsupported group modifier '(?...' in regex (only '(?:...)' is supported)"
                                .to_string(),
                        );
                    }
                }
                let inner = self.parse_alt()?;
                if self.next() != Some(')') {
                    return Err("unclosed '(' in regex".to_string());
                }
                Ok(inner)
            }
            '[' => self.parse_char_class(),
            '.' => {
                let mut bits = [u64::MAX; 4];
                bits[0] &= !(1u64 << (b'\n' as u32));
                Ok(RegexAst::ByteSet(bits))
            }
            '\\' => self.parse_escape(),
            '^' | '$' => Err("anchors '^' and '$' are not supported in streaming byte-DFA regexes".to_string()),
            '*' | '+' | '?' | '{' | '}' | ']' => {
                Err(format!("unexpected metacharacter '{c}' in regex"))
            }
            _ => Ok(char_utf8_alts(c, self.case_sensitive)),
        }
    }

    fn parse_escape(&mut self) -> Result<RegexAst, String> {
        let Some(c) = self.next() else {
            return Err("trailing '\\' in regex".to_string());
        };
        let bits = match c {
            'd' => byte_set_digit(),
            'D' => invert_byte_set(byte_set_digit()),
            'w' => byte_set_ascii_word(),
            'W' => invert_byte_set(byte_set_ascii_word()),
            's' => byte_set_space(),
            'S' => invert_byte_set(byte_set_space()),
            'n' => {
                let mut b = [0u64; 4];
                set_byte(&mut b, b'\n');
                b
            }
            'r' => {
                let mut b = [0u64; 4];
                set_byte(&mut b, b'\r');
                b
            }
            't' => {
                let mut b = [0u64; 4];
                set_byte(&mut b, b'\t');
                b
            }
            '\\' | '.' | '*' | '+' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '^' | '$' => {
                let mut b = [0u64; 4];
                set_byte(&mut b, c as u8);
                b
            }
            _ => return Ok(char_utf8_alts(c, self.case_sensitive)),
        };
        Ok(RegexAst::ByteSet(bits))
    }

    fn parse_char_class(&mut self) -> Result<RegexAst, String> {
        let negated = if self.peek() == Some('^') {
            self.next();
            true
        } else {
            false
        };
        let mut bits = [0u64; 4];
        let mut first = true;
        let mut prev_byte: Option<u8> = None;

        while let Some(c) = self.next() {
            if c == ']' && !first {
                if !self.case_sensitive {
                    for b in b'a'..=b'z' {
                        if has_byte(&bits, b) {
                            set_byte(&mut bits, b.to_ascii_uppercase());
                        }
                    }
                    for b in b'A'..=b'Z' {
                        if has_byte(&bits, b) {
                            set_byte(&mut bits, b.to_ascii_lowercase());
                        }
                    }
                }
                if negated {
                    bits = invert_byte_set(bits);
                }
                return Ok(RegexAst::ByteSet(bits));
            }
            first = false;

            if c == '-' && prev_byte.is_some() && self.peek() != Some(']') {
                let start = prev_byte.take().unwrap();
                let end_c = match self.next() {
                    Some('\\') => self.parse_class_single_escape()?,
                    Some(x) => {
                        if !x.is_ascii() {
                            return Err("non-ASCII range bounds in [...] are not supported".to_string());
                        }
                        x as u8
                    }
                    None => return Err("unclosed '[' in regex".to_string()),
                };
                if end_c < start {
                    return Err("invalid character range in [...] (end < start)".to_string());
                }
                for b in start..=end_c {
                    set_byte(&mut bits, b);
                }
                continue;
            }

            if c == '\\' {
                match self.peek() {
                    Some('d') => {
                        self.next();
                        or_byte_sets(&mut bits, &byte_set_digit());
                        prev_byte = None;
                    }
                    Some('D') => {
                        self.next();
                        or_byte_sets(&mut bits, &invert_byte_set(byte_set_digit()));
                        prev_byte = None;
                    }
                    Some('w') => {
                        self.next();
                        or_byte_sets(&mut bits, &byte_set_ascii_word());
                        prev_byte = None;
                    }
                    Some('W') => {
                        self.next();
                        or_byte_sets(&mut bits, &invert_byte_set(byte_set_ascii_word()));
                        prev_byte = None;
                    }
                    Some('s') => {
                        self.next();
                        or_byte_sets(&mut bits, &byte_set_space());
                        prev_byte = None;
                    }
                    Some('S') => {
                        self.next();
                        or_byte_sets(&mut bits, &invert_byte_set(byte_set_space()));
                        prev_byte = None;
                    }
                    _ => {
                        let b = self.parse_class_single_escape()?;
                        set_byte(&mut bits, b);
                        prev_byte = Some(b);
                    }
                }
            } else {
                if !c.is_ascii() {
                    return Err("non-ASCII literal inside [...] is not supported; use alternation '(a|b)'".to_string());
                }
                let b = c as u8;
                set_byte(&mut bits, b);
                prev_byte = Some(b);
            }
        }
        Err("unclosed '[' in regex".to_string())
    }

    fn parse_class_single_escape(&mut self) -> Result<u8, String> {
        let Some(c) = self.next() else {
            return Err("trailing '\\' in character class".to_string());
        };
        let b = match c {
            'n' => b'\n',
            'r' => b'\r',
            't' => b'\t',
            _ if c.is_ascii() => c as u8,
            _ => return Err("non-ASCII escape inside [...] is not supported".to_string()),
        };
        Ok(b)
    }
}

pub fn parse_regex(pattern: &str, case_sensitive: bool) -> Result<RegexAst, String> {
    let mut p = Parser::new(pattern, case_sensitive)?;
    let ast = p.parse_alt()?;
    if p.pos != p.chars.len() {
        return Err(format!(
            "unexpected trailing character '{}' in regex",
            p.chars[p.pos]
        ));
    }
    Ok(ast)
}

/// Emit Thompson NFA edges for `ast` from `entry` to `exit`.
pub fn emit_regex_nfa(
    ast: &RegexAst,
    entry: usize,
    exit: usize,
    edges: &mut Vec<BTreeMap<u8, BTreeSet<usize>>>,
    eps: &mut Vec<Vec<usize>>,
) {
    let alloc = |edges: &mut Vec<BTreeMap<u8, BTreeSet<usize>>>, eps: &mut Vec<Vec<usize>>| -> usize {
        let id = edges.len();
        edges.push(BTreeMap::new());
        eps.push(Vec::new());
        id
    };

    match ast {
        RegexAst::Empty => {
            eps[entry].push(exit);
        }
        RegexAst::ByteSet(bits) => {
            for b in 0u8..=255 {
                if has_byte(bits, b) {
                    edges[entry].entry(b).or_default().insert(exit);
                }
            }
        }
        RegexAst::Utf8Alt(seqs) => {
            for seq in seqs {
                if seq.is_empty() {
                    eps[entry].push(exit);
                    continue;
                }
                let mut cur = entry;
                for (i, &b) in seq.iter().enumerate() {
                    let nxt = if i + 1 == seq.len() {
                        exit
                    } else {
                        alloc(edges, eps)
                    };
                    edges[cur].entry(b).or_default().insert(nxt);
                    cur = nxt;
                }
            }
        }
        RegexAst::Concat(parts) => {
            if parts.is_empty() {
                eps[entry].push(exit);
                return;
            }
            let mut cur = entry;
            for (i, part) in parts.iter().enumerate() {
                let nxt = if i + 1 == parts.len() {
                    exit
                } else {
                    alloc(edges, eps)
                };
                emit_regex_nfa(part, cur, nxt, edges, eps);
                cur = nxt;
            }
        }
        RegexAst::Alt(branches) => {
            for br in branches {
                let b_in = alloc(edges, eps);
                let b_out = alloc(edges, eps);
                eps[entry].push(b_in);
                emit_regex_nfa(br, b_in, b_out, edges, eps);
                eps[b_out].push(exit);
            }
        }
        RegexAst::Repeat { inner, min, max } => {
            let mut cur = entry;
            for _ in 0..*min {
                let nxt = alloc(edges, eps);
                emit_regex_nfa(inner, cur, nxt, edges, eps);
                cur = nxt;
            }
            match max {
                None => {
                    // Kleene star from `cur` to `exit`
                    let loop_in = alloc(edges, eps);
                    let loop_out = alloc(edges, eps);
                    eps[cur].push(loop_in);
                    eps[cur].push(exit);
                    emit_regex_nfa(inner, loop_in, loop_out, edges, eps);
                    eps[loop_out].push(loop_in);
                    eps[loop_out].push(exit);
                }
                Some(m) => {
                    for _ in *min..*m {
                        let nxt = alloc(edges, eps);
                        eps[cur].push(exit);
                        emit_regex_nfa(inner, cur, nxt, edges, eps);
                        cur = nxt;
                    }
                    eps[cur].push(exit);
                }
            }
        }
    }
}
