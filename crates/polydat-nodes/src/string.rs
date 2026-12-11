// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! String generation and transformation nodes.

// =================================================================
// Combinations: mixed-radix character set mapping
// =================================================================

/// Map a u64 to a formatted string via mixed-radix indexing into
/// character sets.
///
/// Signature: `combinations(input: u64, pattern: &str) -> (str)`
///
/// The pattern is a semicolon-delimited list of character set specs.
/// Each spec is a character range (`A-Z`), literal characters, or
/// both. A single literal character (like `-`) is emitted as-is
/// without consuming a radix digit.
///
/// Use for generating structured identifiers with fixed character
/// classes per position. Examples: phone numbers
/// (`"0-9;0-9;0-9;-;0-9;0-9;0-9;-;0-9;0-9;0-9;0-9"` yields
/// `"372-841-9205"`), license plates (`"A-Z;A-Z;A-Z;-;0-9;0-9;0-9"`),
/// or hex tokens (`"0-9a-f;0-9a-f;0-9a-f;0-9a-f"`). Input wraps at
/// `cardinality()`, so every value in the cycle space maps to a valid
/// string.
///
/// JIT level: no u64 kit (String output); lowered through its slot
/// kit, called from native code.
/// Derived state for `combinations`. Computed once per node
/// instance via `from_pattern`; the macro stores the instance in a
/// struct field and hands the eval body a `&ParsedCombinations`
/// borrow each call.
pub struct ParsedCombinations {
    /// The segments, in output order.
    pub segments: Vec<Segment>,
    /// The product of the charset sizes: the distinct combinations.
    pub modulus: u64,
}

impl polydat::derive_support::PolydatSetup for ParsedCombinations {}

/// One piece of a combinations pattern.
pub enum Segment {
    /// Variable: select one char from the charset based on a radix digit.
    Charset(Vec<char>),
    /// Fixed: always emit this string (e.g., a literal separator).
    Literal(String),
}

impl ParsedCombinations {
    /// Single-call setup. The `#[polydat_node]` macro invokes
    /// this exactly once in the generated `Combinations::new()`;
    /// no other call path exists.
    pub fn from_pattern(pattern: &str) -> Self {
        let mut segments = Vec::new();
        let mut modulus: u64 = 1;
        for spec in pattern.split(';') {
            let chars = parse_charset(spec);
            if chars.len() == 1 && !spec.contains('-') {
                segments.push(Segment::Literal(chars[0].to_string()));
            } else if chars.is_empty() {
                segments.push(Segment::Literal(spec.to_string()));
            } else {
                modulus = modulus.saturating_mul(chars.len() as u64);
                segments.push(Segment::Charset(chars));
            }
        }
        Self { segments, modulus }
    }
}

/// Map a u64 input to a deterministic string by interpreting
/// it as a multi-positional choice over the pattern's charsets.
#[polydat::polydat_node(category = String)]
fn combinations(
    input: u64,
    pattern: polydat::derive_support::Const<&str>,
    #[poly_const(ParsedCombinations::from_pattern, from = pattern)] parsed: &ParsedCombinations,
) -> String {
    let mut remainder = if parsed.modulus > 0 {
        input % parsed.modulus
    } else {
        input
    };
    let mut result = String::with_capacity(parsed.segments.len() * 2);
    for seg in &parsed.segments {
        match seg {
            Segment::Literal(s) => result.push_str(s),
            Segment::Charset(chars) => {
                let radix = chars.len() as u64;
                if radix > 0 {
                    let idx = (remainder % radix) as usize;
                    result.push(chars[idx]);
                    remainder /= radix;
                }
            }
        }
    }
    result
}

impl Combinations {
    /// The total number of unique combinations before wrapping.
    pub fn cardinality(&self) -> u64 {
        self.parsed.modulus
    }
}

/// Parse a charset spec like "A-Z", "0-9", "a-z0-9", "A-Za-z0-9 _|/"
fn parse_charset(spec: &str) -> Vec<char> {
    let mut chars = Vec::new();
    let spec_chars: Vec<char> = spec.chars().collect();
    let mut i = 0;
    while i < spec_chars.len() {
        if i + 2 < spec_chars.len() && spec_chars[i + 1] == '-' {
            // Range: A-Z, 0-9, etc.
            let start = spec_chars[i];
            let end = spec_chars[i + 2];
            for c in start..=end {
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

// =================================================================
// NumberToWords: spell out numbers in English
// =================================================================

/// Convert a u64 to its English word representation.
///
/// Signature: `number_to_words(input: u64) -> (str)`
///
/// Examples: 0 produces "zero", 42 produces "forty-two", 1000
/// produces "one thousand". Supports the full u64 range up through
/// quintillions.
///
/// JIT level: no u64 kit (String output); lowered through its slot
/// kit, called from native code.
#[polydat::polydat_node(category = String)]
fn number_to_words(input: u64) -> String {
    u64_to_words(input)
}

const ONES: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];

const TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];

const SCALES: [&str; 7] = [
    "",
    "thousand",
    "million",
    "billion",
    "trillion",
    "quadrillion",
    "quintillion",
];

fn u64_to_words(n: u64) -> String {
    if n < 20 {
        return ONES[n as usize].to_string();
    }

    let mut buf = String::with_capacity(64);
    let mut chunks = [0u32; 7];
    let mut num_chunks = 0;
    let mut remaining = n;

    while remaining > 0 {
        chunks[num_chunks] = (remaining % 1000) as u32;
        num_chunks += 1;
        remaining /= 1000;
    }

    let mut first = true;
    for i in (0..num_chunks).rev() {
        let chunk = chunks[i];
        if chunk > 0 {
            if !first {
                buf.push(' ');
            }
            first = false;
            append_chunk_to_words(&mut buf, chunk);
            if i > 0 && i < SCALES.len() {
                buf.push(' ');
                buf.push_str(SCALES[i]);
            }
        }
    }

    buf
}

fn append_chunk_to_words(buf: &mut String, n: u32) {
    let hundreds = n / 100;
    let remainder = n % 100;

    let mut has_hundreds = false;
    if hundreds > 0 {
        buf.push_str(ONES[hundreds as usize]);
        buf.push_str(" hundred");
        has_hundreds = true;
    }

    if remainder >= 20 {
        if has_hundreds {
            buf.push(' ');
        }
        let tens = remainder / 10;
        let ones = remainder % 10;
        buf.push_str(TENS[tens as usize]);
        if ones > 0 {
            buf.push('-');
            buf.push_str(ONES[ones as usize]);
        }
    } else if remainder > 0 {
        if has_hundreds {
            buf.push(' ');
        }
        buf.push_str(ONES[remainder as usize]);
    }
}

// =================================================================
// HashedUuid: deterministic UUID v4 from a u64 seed
// =================================================================

/// Generate a deterministic UUID v4 string from a u64 seed.
/// Same seed always produces the same UUID; the hash output
/// fills the 128 UUID bits with version (4) and variant
/// (RFC 4122) bits set per spec.
///
/// Signature: `hashed_uuid(input: u64) -> (str)`
#[polydat::polydat_node(category = String)]
fn hashed_uuid(input: u64) -> String {
    // Two hashes fill 128 bits.
    let h1 = xxhash_rust::xxh3::xxh3_64(&input.to_le_bytes());
    let h2 = xxhash_rust::xxh3::xxh3_64(&h1.to_le_bytes());
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&h1.to_le_bytes());
    bytes[8..].copy_from_slice(&h2.to_le_bytes());
    // Version 4 (bits 12-15 of byte 6).
    bytes[6] = (bytes[6] & 0x0F) | 0x40;
    // Variant RFC 4122 (bits 6-7 of byte 8).
    bytes[8] = (bytes[8] & 0x3F) | 0x80;
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15],
    )
}

// =================================================================
// CharBuf: deterministic string from seed + charset + length
// =================================================================

/// Generate a deterministic string of a given length from a seed
/// and character set.
///
/// The seed is hashed and used to index into the charset repeatedly.
/// Same seed + charset + length always produces the same string.
///
/// Signature: `char_buf(seed: u64, charset: &str, length: u64) -> (str)`
///
/// A charset that names no characters is refused when the node is
/// built, rather than read as `a-z`.
/// Expand a charset spec like "A-Za-z0-9" into a Vec<char>.
/// Setup helper for `char_buf`.
fn expand_charset(charset: &str) -> Vec<char> {
    let mut result = Vec::new();
    let chars_vec: Vec<char> = charset.chars().collect();
    let mut i = 0;
    while i < chars_vec.len() {
        if i + 2 < chars_vec.len() && chars_vec[i + 1] == '-' {
            for c in chars_vec[i]..=chars_vec[i + 2] {
                result.push(c);
            }
            i += 3;
        } else {
            result.push(chars_vec[i]);
            i += 1;
        }
    }
    assert!(
        !result.is_empty(),
        "char_buf: the charset {charset:?} names no characters"
    );
    result
}

/// Generate a deterministic string of a given length from a
/// seed and character set.
#[polydat::polydat_node(category = String)]
fn char_buf(
    seed: u64,
    charset: polydat::derive_support::Const<&str>,
    length: u64,
    #[poly_const(expand_charset, from = charset)] chars: &Vec<char>,
) -> String {
    let n = chars.len();
    if length == 0 {
        return String::new();
    }
    // `length` is a wire: a size the machine cannot hold is a failure
    // of this node, not an abort of the host (`string_for`).
    let mut result = polydat::derive_support::string_for(length, "char_buf");
    let mut h = seed;
    for _ in 0..length {
        h = xxhash_rust::xxh3::xxh3_64(&h.to_le_bytes());
        result.push(chars[(h as usize) % n]);
    }
    result
}

// =================================================================
// FileLineAt: index into a file of lines at cycle time
// =================================================================

/// Read `filename` and split it into lines. Panics on file
/// I/O failure; the macro's build-closure `catch_unwind`
/// surfaces it as a clean compile error.
fn read_file_lines(filename: &str) -> Vec<String> {
    let content = std::fs::read_to_string(filename)
        .unwrap_or_else(|e| panic!("failed to read file '{filename}': {e}"));
    let lines: Vec<String> = content.lines().map(|l| l.to_string()).collect();
    if lines.is_empty() {
        panic!("file '{filename}' has no lines");
    }
    lines
}

/// Cycle-time line lookup over a pre-loaded text file. `filename`
/// is read at construction time via `#[poly_const]`; the cycle
/// input selects a line modulo the total count.
#[polydat::polydat_node(category = String)]
fn file_line_at(
    index: u64,
    filename: polydat::derive_support::Const<&str>,
    #[poly_const(read_file_lines, from = filename)] lines: &Vec<String>,
) -> String {
    let _ = filename;
    let idx = index as usize;
    lines[idx % lines.len()].clone()
}

// =================================================================
// StrConcat: variadic string concatenation
// =================================================================

/// Concatenate N wire inputs into a single Str output.
///
/// Each input is written in its text form (type_system.md §3.5), the
/// one interpolation, `printf`, `as str` and every emitted row write:
/// a string as it is, an integer in decimal, a float as the shortest
/// text that reads back as it with `.0` on a whole number (`1.0`), a
/// `bool` as `true`/`false`, bytes as lowercase hex, JSON as its
/// compact text. Mixed-type inputs are accepted — the assembler skips
/// type checking for str_concat (like printf), so any upstream wire
/// type composes.
///
/// Used by the DSL desugar of `+` between Str-typed operands; also
/// callable directly as `str_concat(a, b, c, ...)`.
///
/// Signature: `str_concat(in_0, in_1, ...) -> (str)`
#[polydat::polydat_node(category = String)]
fn str_concat(parts: &[polydat::derive_support::DeclaredValue]) -> String {
    use polydat::ast::{PortType, Value};
    use polydat::library::support::float_text;
    let mut out = String::new();
    for part in parts {
        // The scalars are written straight into the text, each in its
        // one form, a narrow float at its own width; every other value
        // through its display form.
        match (part.declared_type(), part.value()) {
            (PortType::F32, Value::U64(bits)) => {
                let _ = float_text::write_shortest_f32(f32::from_bits(*bits as u32), &mut out);
                continue;
            }
            (PortType::F16, Value::U64(bits)) => {
                let _ = float_text::write_shortest_f16(
                    polydat::half::f16::from_bits(*bits as u16),
                    &mut out,
                );
                continue;
            }
            _ => {}
        }
        match part.value() {
            Value::Str(s) => out.push_str(s),
            Value::U64(n) => out.push_str(&n.to_string()),
            Value::I64(n) => out.push_str(&n.to_string()),
            Value::F64(f) => {
                let _ = polydat::library::support::float_text::write_shortest(*f, &mut out);
            }
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            other => out.push_str(&other.to_display_string()),
        }
    }
    out
}

// =================================================================
// StrLower / StrUpper: Unicode case-folding helpers
// =================================================================

/// Fold a string to lowercase (`str.to_lowercase()` semantics).
///
/// Signature: `str_lower(input: str) -> (str)`
///
/// Takes `String`; non-Str upstream wires reach it through
/// assembler-inserted Str adapters (e.g. polyfill U64ToStr), not
/// through value coercion.
#[polydat::polydat_node(category = String)]
fn str_lower(input: String) -> String {
    input.to_lowercase()
}

/// Fold a string to uppercase (`str.to_uppercase()` semantics).
///
/// Signature: `str_upper(input: str) -> (str)`
#[polydat::polydat_node(category = String)]
fn str_upper(input: String) -> String {
    input.to_uppercase()
}
/// `str_to_u64(s)` — the unsigned integer a string names, or `None`
/// when it names none.
///
/// The whole string must be digits: `"4242"` is `4242`, and `"4242x"`
/// is `None` rather than a partial read, because a partial read of a
/// malformed value is worse than a plain miss. The miss is `None`, not
/// `0`, since `0` is a number a string can name (none_semantics.md,
/// "Nodes that answer None"); `default_or(str_to_u64(s), 0)` reads a
/// miss as `0` where a caller wants that. The `as` cast (`s as u64`)
/// is the same parse in expression position and is a hard error on a
/// malformed value; this node exists for the case where a caller wants
/// the miss, and composes with `str_digit_suffix`.
#[polydat::polydat_node(category = Conversions)]
fn str_to_u64(s: &str) -> Option<u64> {
    s.trim().parse::<u64>().ok()
}

/// `str_digit_suffix(s)` — the run of digits ending the string, as a
/// number, or `None` when it does not end in one.
///
/// `"label-17"` is `17`, `"profile_8"` is `8`, and `"sift1m"` and
/// `"label"` are `None`: `sift1m` ends in `m`, so no run of digits ends
/// it. Names that carry an index in their tail are
/// common enough as a host convention to be worth a node; reading the
/// tail with string arithmetic in a program would be several nodes and
/// one off-by-one.
///
/// A run too long for a `u64` answers `None`, on the same principle as
/// `str_to_u64`: a wrong number is worse than no number.
#[polydat::polydat_node(category = Conversions)]
fn str_digit_suffix(s: &str) -> Option<u64> {
    let s = s.trim_end();
    let start = s
        .char_indices()
        .rev()
        .take_while(|(_, c)| c.is_ascii_digit())
        .last()
        .map(|(i, _)| i)?;
    s[start..].parse::<u64>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use polydat::ast::{PolydatNode, Value};

    // --- Combinations tests ---

    #[test]
    fn combinations_digits() {
        let node = Combinations::new("0-9;0-9;0-9".to_string());
        let mut out = [Value::None];
        node.eval(&[Value::U64(123)], &mut out);
        let s = out[0].as_str();
        assert_eq!(s.len(), 3);
        assert!(s.chars().all(|c| c.is_ascii_digit()));
    }

    #[test]
    fn combinations_with_separator() {
        let node = Combinations::new("0-9;0-9;0-9;-;0-9;0-9;0-9".to_string());
        let mut out = [Value::None];
        node.eval(&[Value::U64(0)], &mut out);
        let s = out[0].as_str();
        assert_eq!(s.len(), 7); // 3 digits + dash + 3 digits
        assert_eq!(&s[3..4], "-");
    }

    #[test]
    fn combinations_alpha() {
        let node = Combinations::new("A-Z;A-Z;A-Z".to_string());
        let mut out = [Value::None];
        node.eval(&[Value::U64(0)], &mut out);
        assert_eq!(out[0].as_str(), "AAA");
        node.eval(&[Value::U64(1)], &mut out);
        assert_eq!(out[0].as_str(), "BAA");
    }

    #[test]
    fn combinations_cardinality() {
        let node = Combinations::new("0-9;0-9;-;A-Z".to_string());
        // 10 * 10 * 26 = 2600 (separator doesn't count)
        assert_eq!(node.cardinality(), 2600);
    }

    #[test]
    fn combinations_deterministic() {
        let node = Combinations::new("A-Z;0-9".to_string());
        let mut out1 = [Value::None];
        let mut out2 = [Value::None];
        node.eval(&[Value::U64(42)], &mut out1);
        node.eval(&[Value::U64(42)], &mut out2);
        assert_eq!(out1[0].as_str(), out2[0].as_str());
    }

    #[test]
    fn combinations_wraps() {
        let node = Combinations::new("0-9".to_string());
        let mut out = [Value::None];
        node.eval(&[Value::U64(0)], &mut out);
        let a = out[0].as_str().to_string();
        node.eval(&[Value::U64(10)], &mut out);
        assert_eq!(out[0].as_str(), &a, "should wrap at cardinality");
    }

    // --- NumberToWords tests ---

    #[test]
    fn number_to_words_zero() {
        assert_eq!(u64_to_words(0), "zero");
    }

    #[test]
    fn number_to_words_teens() {
        assert_eq!(u64_to_words(1), "one");
        assert_eq!(u64_to_words(11), "eleven");
        assert_eq!(u64_to_words(19), "nineteen");
    }

    #[test]
    fn number_to_words_tens() {
        assert_eq!(u64_to_words(20), "twenty");
        assert_eq!(u64_to_words(42), "forty-two");
        assert_eq!(u64_to_words(99), "ninety-nine");
    }

    #[test]
    fn number_to_words_hundreds() {
        assert_eq!(u64_to_words(100), "one hundred");
        assert_eq!(u64_to_words(123), "one hundred twenty-three");
        assert_eq!(u64_to_words(500), "five hundred");
    }

    #[test]
    fn number_to_words_thousands() {
        assert_eq!(u64_to_words(1000), "one thousand");
        assert_eq!(u64_to_words(1001), "one thousand one");
        assert_eq!(
            u64_to_words(12345),
            "twelve thousand three hundred forty-five"
        );
    }

    #[test]
    fn number_to_words_millions() {
        assert_eq!(u64_to_words(1_000_000), "one million");
        assert_eq!(
            u64_to_words(1_234_567),
            "one million two hundred thirty-four thousand five hundred sixty-seven"
        );
    }

    #[test]
    fn number_to_words_large() {
        let s = u64_to_words(1_000_000_000_000);
        assert!(s.starts_with("one trillion"), "got: {s}");
    }

    #[test]
    fn number_to_words_node() {
        let node = NumberToWords::new();
        let mut out = [Value::None];
        node.eval(&[Value::U64(42)], &mut out);
        assert_eq!(out[0].as_str(), "forty-two");
    }

    // --- StrConcat tests ---

    #[test]
    fn str_concat_basic() {
        let node = StrConcat::new(vec![polydat::ast::PortType::Dyn; 2], 2);
        let mut out = [Value::None];
        node.eval(
            &[Value::Str("hello ".into()), Value::Str("world".into())],
            &mut out,
        );
        assert_eq!(out[0].as_str(), "hello world");
    }

    #[test]
    fn str_concat_renders_extension_values_by_display() {
        #[derive(Debug, Clone)]
        struct Tag(u64);
        impl polydat::ast::ReflectedValue for Tag {
            fn type_name(&self) -> &str {
                "Tag"
            }
            fn display(&self) -> String {
                format!("tag#{}", self.0)
            }
            fn clone_reflected(&self) -> Box<dyn polydat::ast::ReflectedValue> {
                Box::new(self.clone())
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }
        let node = StrConcat::new(vec![polydat::ast::PortType::Dyn; 2], 2);
        let mut out = [Value::None];
        node.eval(
            &[Value::Str("x".into()), Value::Ext(Box::new(Tag(7)))],
            &mut out,
        );
        assert_eq!(out[0].as_str(), "xtag#7");
    }

    #[test]
    fn str_concat_mixed_types() {
        let node = StrConcat::new(vec![polydat::ast::PortType::Dyn; 4], 4);
        let mut out = [Value::None];
        node.eval(
            &[
                Value::Str("id=".into()),
                Value::U64(42),
                Value::Str(" v=".into()),
                Value::F64(3.14),
            ],
            &mut out,
        );
        assert_eq!(out[0].as_str(), "id=42 v=3.14");
    }

    #[test]
    fn str_concat_empty() {
        let node = StrConcat::new(vec![polydat::ast::PortType::Dyn; 0], 0);
        let mut out = [Value::None];
        node.eval(&[], &mut out);
        assert_eq!(out[0].as_str(), "");
    }

    #[test]
    fn str_lower_ascii_and_unicode() {
        let node = StrLower::new();
        let mut out = [Value::None];
        node.eval(&[Value::Str("OTHER_M8".into())], &mut out);
        assert_eq!(out[0].as_str(), "other_m8");
        // Unicode folding (Rust's str::to_lowercase is full Unicode).
        node.eval(&[Value::Str("ÄPFEL".into())], &mut out);
        assert_eq!(out[0].as_str(), "äpfel");
    }

    #[test]
    fn str_lower_idempotent_on_already_lowercase() {
        let node = StrLower::new();
        let mut out = [Value::None];
        node.eval(&[Value::Str("fknn_oat_other".into())], &mut out);
        assert_eq!(out[0].as_str(), "fknn_oat_other");
    }

    #[test]
    fn str_upper_ascii_and_unicode() {
        let node = StrUpper::new();
        let mut out = [Value::None];
        node.eval(&[Value::Str("other_m8".into())], &mut out);
        assert_eq!(out[0].as_str(), "OTHER_M8");
        node.eval(&[Value::Str("äpfel".into())], &mut out);
        assert_eq!(out[0].as_str(), "ÄPFEL");
    }

    // `str_lower` does not display-coerce a non-string: `Wire` trait
    // dispatch panics on a shape mismatch. Workload-level support for
    // chained `str_lower(format_u64(...))` flows through assembler-
    // inserted Str adapters (e.g. polyfill U64ToStr), not through
    // a lying Wire impl. Tests that want to exercise the coercion
    // path should construct a Str via `format_u64` upstream and
    // feed that into str_lower's eval.
}
