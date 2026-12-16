// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The stream type, `stream(T, keep: N, distributed: B)`, as an
//! `extern` declares it (carried_folds.md §3.1).
//!
//! An extern's type is held as text ([`crate::ast::ExternPort::typ`]);
//! a stream type's text is its canonical form, which [`StreamType::parse`]
//! reads back and [`StreamType::to_text`] writes, so a projection of the
//! program round-trips.

/// A stream type: the element type's name, how many elements the stream
/// keeps, and whether it is distributed over the scopes built under it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamType {
    /// The element type: a type keyword, or the name of a record type.
    pub element: String,
    /// How many of its newest elements the stream keeps, at least 1.
    pub keep: u64,
    /// Whether every scope built under the declaring one has its own
    /// instance of the stream and its folds (carried_folds.md §3.12).
    pub distributed: bool,
}

impl StreamType {
    /// The canonical text: `stream(T, keep: N)`, with
    /// `, distributed: true` when it is distributed.
    pub fn to_text(&self) -> String {
        if self.distributed {
            format!(
                "stream({}, keep: {}, distributed: true)",
                self.element, self.keep
            )
        } else {
            format!("stream({}, keep: {})", self.element, self.keep)
        }
    }

    /// Read the canonical text back; `None` for a type that is not a
    /// stream type.
    pub fn parse(text: &str) -> Option<Self> {
        let inner = text.strip_prefix("stream(")?.strip_suffix(')')?;
        let mut parts = inner.split(',').map(str::trim);
        let element = parts.next()?.to_string();
        let mut keep = 1;
        let mut distributed = false;
        for part in parts {
            let (name, value) = part.split_once(':')?;
            match (name.trim(), value.trim()) {
                ("keep", v) => keep = v.parse().ok()?,
                ("distributed", v) => distributed = v == "true",
                _ => return None,
            }
        }
        Some(Self {
            element,
            keep,
            distributed,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_canonical_text_reads_back() {
        for t in [
            StreamType {
                element: "f64".into(),
                keep: 150,
                distributed: false,
            },
            StreamType {
                element: "Sample".into(),
                keep: 1,
                distributed: true,
            },
        ] {
            assert_eq!(StreamType::parse(&t.to_text()), Some(t));
        }
        assert_eq!(StreamType::parse("vec_f64"), None);
    }
}
