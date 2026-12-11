// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Non-deterministic random data generators for prototyping and testing.
//!
//! These nodes use thread-local RNG and produce different outputs on
//! each call regardless of input coordinates. They are NOT reproducible
//! across runs. Use the deterministic hash-based nodes for production
//! workloads.
//!
//! All "random" nodes are 0→1 (no inputs) to make the non-deterministic
//! nature clear. The "hashed line/extract" nodes are 1→1 (deterministic,
//! coordinate-driven) and use the bundled text data files.

use std::cell::RefCell;

use xxhash_rust::xxh3::xxh3_64;

// =================================================================
// Bundled data files (included at compile time)
// =================================================================

/// ~93KB of Lorem Ipsum text from nosqlbench's data files.
pub static LOREM_IPSUM: &str = include_str!("../data/lorem_ipsum_full.txt");
/// First names
pub static NAMES: &str = include_str!("../data/names.txt");
/// Last names
pub static LASTNAMES: &str = include_str!("../data/lastnames.txt");
/// Career titles
pub static CAREERS: &str = include_str!("../data/careers.txt");
/// Company names
pub static COMPANIES: &str = include_str!("../data/companies.txt");
/// Variable/metric words
pub static VARIABLE_WORDS: &str = include_str!("../data/variable_words.txt");

// =================================================================
// Thread-local xorshift64 PRNG
// =================================================================

thread_local! {
    static RNG: RefCell<u64> = RefCell::new(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u64
    );
}

fn next_u64() -> u64 {
    RNG.with(|r| {
        let mut s = *r.borrow();
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *r.borrow_mut() = s;
        s
    })
}

fn next_f64() -> f64 {
    next_u64() as f64 / u64::MAX as f64
}

// =================================================================
// Non-deterministic random nodes (0→1)
// =================================================================

/// Random u64 in [min, max). `range = max - min` is computed inline
/// per call (non-det node, per-call subtraction is noise).
#[polydat::polydat_node(
    category = Probability,
    purity = Nondeterministic("thread-local PRNG"),
)]
fn random_range(
    #[poly_default(0u64)] min: polydat::derive_support::Const<u64>,
    #[poly_default(100u64)] max: polydat::derive_support::Const<u64>,
) -> u64 {
    // Saturate the range to a non-zero value so a misconfigured
    // workload (min == max, or min > max) doesn't trap on the
    // modulus. `max.saturating_sub(min)` is 0 when min >= max.
    let range = max.saturating_sub(*min).max(1);
    *min + (next_u64() % range)
}

/// Random f64 in [min, max).
#[polydat::polydat_node(
    category = Probability,
    purity = Nondeterministic("thread-local PRNG"),
)]
fn random_f64(
    #[poly_default(0.0f64)] min: polydat::derive_support::Const<f64>,
    #[poly_default(1.0f64)] max: polydat::derive_support::Const<f64>,
) -> f64 {
    *min + next_f64() * (*max - *min)
}

/// Random byte buffer.
#[polydat::polydat_node(
    category = Probability,
    purity = Nondeterministic("thread-local PRNG"),
)]
fn random_bytes(#[poly_default(8u64)] size: polydat::derive_support::Const<u64>) -> Vec<u8> {
    let mut buf = polydat::derive_support::buffer_for(*size, "random_bytes");
    let sz = *size as usize; // fits: `buffer_for` refused anything that does not
    while buf.len() < sz {
        let take = (sz - buf.len()).min(8);
        buf.extend_from_slice(&next_u64().to_le_bytes()[..take]);
    }
    buf
}

/// Expanded character set for `random_string`, parsed once per
/// node instance from the charset spec via `parse`.
pub struct Charset(pub Vec<char>);

impl polydat::derive_support::PolydatSetup for Charset {}

impl Charset {
    /// Single-call setup. The `#[polydat_node]` macro invokes
    /// this exactly once in the generated `RandomString::new()`. A
    /// spec that names no characters is refused when the node is
    /// built: a string drawn from no characters has none of the length
    /// asked for.
    pub fn parse(spec: &str) -> Self {
        let chars = parse_charset(spec);
        assert!(
            !chars.is_empty(),
            "random_string: the charset {spec:?} names no characters"
        );
        Self(chars)
    }
}

/// Random string from a character set.
///
/// The charset spec (e.g. `"A-Za-z0-9"`) is expanded once at
/// construction; each call draws `length` characters from it.
/// For deterministic output, use `combinations` or `char_buf`.
#[polydat::polydat_node(
    category = Probability,
    purity = Nondeterministic("thread-local PRNG"),
)]
fn random_string(
    #[poly_default("A-Za-z0-9")] charset: polydat::derive_support::Const<&str>,
    #[poly_default(8u64)] length: polydat::derive_support::Const<u64>,
    #[poly_const(Charset::parse, from = charset)] chars: &Charset,
) -> String {
    let _ = charset; // expanded into `chars` at construction
    let chars = &chars.0;
    let mut out = polydat::derive_support::string_for(*length, "random_string");
    out.extend((0..*length).map(|_| chars[(next_u64() as usize) % chars.len()]));
    out
}

/// `random_bool(p)` — `true` with probability `p`, drawn from the
/// thread's generator.
///
/// The nondeterministic twin of `coin_flip(input, p)`: the same
/// parameter `p` (default `0.5`, a constant in `[0.0, 1.0]`, refused
/// when the program is built otherwise) and the same comparison against
/// the same threshold, with the next draw in place of `coin_flip`'s
/// input.
#[polydat::polydat_node(
    category = Probability,
    purity = Nondeterministic("thread-local PRNG"),
)]
fn random_bool(
    #[poly_default(0.5f64)]
    #[constraint(RangeF64 { min: 0.0, max: 1.0 })]
    p: polydat::derive_support::Const<f64>,
    #[poly_const(coin_threshold, from = p)] threshold: &u64,
) -> bool {
    let _ = p; // read into `threshold` at construction
    next_u64() < *threshold
}

/// The draw below which `random_bool(p)` is `true`: `p` of the word's
/// range, as `coin_flip`'s threshold is.
fn coin_threshold(p: f64) -> u64 {
    (p * u64::MAX as f64) as u64
}

impl RandomString {
    /// A random string node over `A-Za-z0-9` of the given length.
    pub fn alphanumeric(length: u64) -> Self {
        Self::new("A-Za-z0-9".to_string(), length)
    }
}

// =================================================================
// Deterministic text extraction nodes (1→1, hash-based)
// =================================================================

/// Extract a substring from bundled lorem ipsum text using a hash-based
/// offset. Deterministic: same input → same extract.
///
/// Signature: `hashed_lorem_extract(input: u64, min_len: u64, max_len: u64) -> str`
///
/// Equivalent to nosqlbench's `HashedLoremExtractToString`.
#[polydat::polydat_node(category = String)]
fn hashed_lorem_extract(
    input: u64,
    min_len: polydat::derive_support::Const<u64>,
    max_len: polydat::derive_support::Const<u64>,
) -> String {
    let min_len = *min_len as usize;
    let max_len = *max_len as usize;
    let len_range = max_len.saturating_sub(min_len) + 1;
    let extract_len = min_len + ((input as usize) % len_range);
    let max_offset = LOREM_IPSUM.len().saturating_sub(extract_len);
    let h2 = xxh3_64(&input.to_le_bytes());
    let offset = if max_offset > 0 {
        (h2 as usize) % (max_offset + 1)
    } else {
        0
    };
    let end = (offset + extract_len).min(LOREM_IPSUM.len());
    // Align to char boundaries
    let start = LOREM_IPSUM.floor_char_boundary(offset);
    let end = LOREM_IPSUM.ceil_char_boundary(end);
    LOREM_IPSUM[start..end].to_string()
}

/// Pre-split list of non-empty lines from a bundled text source.
/// Derived state for `hashed_line_to_string`, computed once per
/// node instance via `split_lines`.
pub struct HashedLines(pub Vec<String>);

impl polydat::derive_support::PolydatSetup for HashedLines {}

impl HashedLines {
    /// Single-call setup. The `#[polydat_node]` macro invokes
    /// this exactly once in the generated `HashedLineToString::new()`.
    pub fn split_lines(text: &str) -> Self {
        let lines: Vec<String> = text
            .lines()
            .map(|l| l.to_string())
            .filter(|l| !l.is_empty())
            .collect();
        assert!(!lines.is_empty(), "text source must have at least one line");
        Self(lines)
    }
}

/// Select a deterministic line from a bundled text source using
/// the input hash as an index. Deterministic: same input → same line.
///
/// Signature: `hashed_line_to_string(input: u64, source: &str) -> str`
///
/// Equivalent to nosqlbench's `HashedLineToString`. The text source
/// is split into lines at node-construction time (setup-derived
/// state).
#[polydat::polydat_node(category = String)]
fn hashed_line_to_string(
    input: u64,
    source: polydat::derive_support::Const<&str>,
    #[poly_const(HashedLines::split_lines, from = source)] lines: &HashedLines,
) -> String {
    let _ = source;
    let idx = (input as usize) % lines.0.len();
    lines.0[idx].clone()
}

impl HashedLineToString {
    /// From bundled first names.
    pub fn names() -> Self {
        Self::new(NAMES.to_string())
    }
    /// From bundled last names.
    pub fn lastnames() -> Self {
        Self::new(LASTNAMES.to_string())
    }
    /// From bundled careers.
    pub fn careers() -> Self {
        Self::new(CAREERS.to_string())
    }
    /// From bundled company names.
    pub fn companies() -> Self {
        Self::new(COMPANIES.to_string())
    }
}

fn parse_charset(spec: &str) -> Vec<char> {
    let mut chars = Vec::new();
    let spec_chars: Vec<char> = spec.chars().collect();
    let mut i = 0;
    while i < spec_chars.len() {
        if i + 2 < spec_chars.len() && spec_chars[i + 1] == '-' {
            for c in spec_chars[i]..=spec_chars[i + 2] {
                chars.push(c);
            }
            i += 3;
        } else {
            chars.push(spec_chars[i]);
            i += 1;
        }
    }
    chars
}

#[cfg(test)]
mod tests {
    use super::*;
    use polydat::ast::{PolydatNode, Value};

    #[test]
    fn lorem_ipsum_bundled() {
        assert!(LOREM_IPSUM.len() > 90_000, "lorem ipsum should be ~93KB");
        assert!(LOREM_IPSUM.starts_with("Lorem ipsum"));
    }

    #[test]
    fn names_bundled() {
        assert!(!NAMES.is_empty());
        assert!(NAMES.lines().count() > 10);
    }

    #[test]
    fn random_range_bounded() {
        let node = RandomRange::new(10, 20);
        let mut out = [Value::None];
        for _ in 0..1000 {
            node.eval(&[], &mut out);
            assert!((10..20).contains(&out[0].as_u64()));
        }
    }

    #[test]
    fn random_f64_bounded() {
        let node = RandomF64::new(1.0, 5.0);
        let mut out = [Value::None];
        for _ in 0..1000 {
            node.eval(&[], &mut out);
            let v = out[0].as_f64();
            assert!((1.0..5.0).contains(&v), "out of range: {v}");
        }
    }

    #[test]
    fn random_string_charset() {
        let node = RandomString::alphanumeric(20);
        let mut out = [Value::None];
        node.eval(&[], &mut out);
        assert_eq!(out[0].as_str().len(), 20);
        assert!(out[0].as_str().chars().all(|c| c.is_ascii_alphanumeric()));
    }

    #[test]
    fn hashed_lorem_extract_deterministic() {
        let node = HashedLoremExtract::new(50, 100);
        let mut out1 = [Value::None];
        let mut out2 = [Value::None];
        node.eval(&[Value::U64(42)], &mut out1);
        node.eval(&[Value::U64(42)], &mut out2);
        assert_eq!(out1[0].as_str(), out2[0].as_str());
    }

    #[test]
    fn hashed_lorem_extract_size_range() {
        let node = HashedLoremExtract::new(20, 50);
        let mut out = [Value::None];
        for i in 0..100u64 {
            let h = xxh3_64(&i.to_le_bytes());
            node.eval(&[Value::U64(h)], &mut out);
            let len = out[0].as_str().len();
            assert!((19..=55).contains(&len), "len={len}"); // char boundary wiggle
        }
    }

    #[test]
    fn hashed_lorem_extract_varies() {
        let node = HashedLoremExtract::new(10, 20);
        let mut out1 = [Value::None];
        let mut out2 = [Value::None];
        let h1 = xxh3_64(&0u64.to_le_bytes());
        let h2 = xxh3_64(&1u64.to_le_bytes());
        node.eval(&[Value::U64(h1)], &mut out1);
        node.eval(&[Value::U64(h2)], &mut out2);
        assert_ne!(out1[0].as_str(), out2[0].as_str());
    }

    #[test]
    fn hashed_line_names() {
        let node = HashedLineToString::names();
        let mut out = [Value::None];
        let h = xxh3_64(&42u64.to_le_bytes());
        node.eval(&[Value::U64(h)], &mut out);
        assert!(!out[0].as_str().is_empty());
    }

    #[test]
    fn hashed_line_careers() {
        let node = HashedLineToString::careers();
        let mut out = [Value::None];
        let h = xxh3_64(&42u64.to_le_bytes());
        node.eval(&[Value::U64(h)], &mut out);
        assert!(!out[0].as_str().is_empty());
    }

    #[test]
    fn hashed_line_deterministic() {
        let node = HashedLineToString::names();
        let mut out1 = [Value::None];
        let mut out2 = [Value::None];
        node.eval(&[Value::U64(12345)], &mut out1);
        node.eval(&[Value::U64(12345)], &mut out2);
        assert_eq!(out1[0].as_str(), out2[0].as_str());
    }
}
