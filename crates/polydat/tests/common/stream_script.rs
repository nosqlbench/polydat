// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The host's script of a stream example (`examples/streams_*.polydat`):
//! the lines that begin `//: ` are the writes a host makes and the
//! values the example says each output holds after them, so the test
//! that replays them keeps the comments honest.
//!
//! ```text
//! //: append rates [1.0, 2.0]
//! //: append_columns samples ts=[0, 2000] rate=[1.0, 2.0] phase=[1, 1]
//! //: append_streams rates=[1.0] times=[10]
//! //: close rounds
//! //: end samples
//! //: reset
//! //: expect total = 3.0
//! ```
//!
//! An expected value is written as [`render`] writes the value the
//! kernel answers: `3.0`, `7`, `true`, `[1.5, 3.0]`, `none`.

use polydat::ast::{PortType, SliceArc, Value};
use polydat::kernel::Kernel;

/// One line of a script.
#[derive(Debug, Clone)]
pub enum Step {
    /// Append to a stream of one value.
    Append(String, String),
    /// Append to a stream of records, `member=list` per member.
    Columns(String, Vec<(String, String)>),
    /// Append to several streams as one write.
    Streams(Vec<(String, String)>),
    /// Close a product stream's open segment.
    Close(String),
    /// End an input stream.
    End(String),
    /// Reset the kernel's inputs.
    Reset,
    /// The output holds the value written.
    Expect(String, String),
}

/// The script of `source`, in order.
pub fn script(source: &str) -> Vec<Step> {
    let mut steps = Vec::new();
    for line in source.lines() {
        let Some(rest) = line.trim_start().strip_prefix("//: ") else {
            continue;
        };
        let rest = rest.trim();
        let (verb, args) = rest.split_once(' ').unwrap_or((rest, ""));
        let pairs = |args: &str| -> Vec<(String, String)> {
            split_top(args)
                .into_iter()
                .map(|p| {
                    let (k, v) = p.split_once('=').expect("member=list");
                    (k.trim().to_string(), v.trim().to_string())
                })
                .collect()
        };
        steps.push(match verb {
            "append" => {
                let (name, list) = args.split_once(' ').expect("append <stream> <list>");
                Step::Append(name.to_string(), list.trim().to_string())
            }
            "append_columns" => {
                let (name, rest) = args.split_once(' ').expect("append_columns <stream> …");
                Step::Columns(name.to_string(), pairs(rest))
            }
            "append_streams" => Step::Streams(pairs(args)),
            "close" => Step::Close(args.trim().to_string()),
            "end" => Step::End(args.trim().to_string()),
            "reset" => Step::Reset,
            "expect" => {
                let (name, value) = args.split_once('=').expect("expect <output> = <value>");
                Step::Expect(name.trim().to_string(), value.trim().to_string())
            }
            other => panic!("unknown script step `{other}` in `{line}`"),
        });
    }
    steps
}

/// `text` split at the spaces outside brackets.
fn split_top(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0;
    let mut cur = String::new();
    for ch in text.chars() {
        match ch {
            '[' => depth += 1,
            ']' => depth -= 1,
            _ => {}
        }
        if ch == ' ' && depth == 0 {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// A list of `ty`'s elements, as the script writes it.
fn list(text: &str, ty: PortType) -> Value {
    let inner = text
        .trim()
        .strip_prefix('[')
        .and_then(|t| t.strip_suffix(']'))
        .unwrap_or_else(|| panic!("`{text}` is no list"));
    let items: Vec<&str> = inner
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    match ty {
        PortType::F64 => Value::VecF64(SliceArc::from_vec(
            items.iter().map(|s| s.parse().expect("f64")).collect(),
        )),
        PortType::I64 => Value::VecI64(SliceArc::from_vec(
            items.iter().map(|s| s.parse().expect("i64")).collect(),
        )),
        PortType::U64 => Value::VecU64(SliceArc::from_vec(
            items.iter().map(|s| s.parse().expect("u64")).collect(),
        )),
        PortType::Bool => Value::VecBool(SliceArc::from_vec(
            items.iter().map(|s| *s == "true").collect(),
        )),
        other => panic!("a script writes no list of {other}"),
    }
}

/// The element type of the stream `name`'s `member` (`""` for a
/// stream of one value).
fn member_type(k: &dyn Kernel, name: &str, member: &str) -> PortType {
    let info = k
        .streams()
        .into_iter()
        .find(|s| s.name == name)
        .unwrap_or_else(|| panic!("no stream `{name}`"));
    info.members
        .iter()
        .find(|(m, _)| m == member || member.is_empty())
        .map(|(_, t)| *t)
        .unwrap_or_else(|| panic!("stream `{name}` has no member `{member}`"))
}

/// A value as a script writes it.
pub fn render(value: &Value) -> String {
    fn f(x: f64) -> String {
        format!("{x:?}")
    }
    match value {
        Value::None => "none".into(),
        Value::U64(x) => x.to_string(),
        Value::I64(x) => x.to_string(),
        Value::F64(x) => f(*x),
        Value::Bool(b) => b.to_string(),
        Value::VecF64(v) => format!(
            "[{}]",
            v.iter().map(|x| f(*x)).collect::<Vec<_>>().join(", ")
        ),
        Value::VecU64(v) => format!(
            "[{}]",
            v.iter().map(u64::to_string).collect::<Vec<_>>().join(", ")
        ),
        Value::VecI64(v) => format!(
            "[{}]",
            v.iter().map(i64::to_string).collect::<Vec<_>>().join(", ")
        ),
        Value::VecBool(v) => format!(
            "[{}]",
            v.iter().map(bool::to_string).collect::<Vec<_>>().join(", ")
        ),
        other => format!("{other:?}"),
    }
}

/// Replay `steps` on `k`: every write, and, when `check`, every
/// expectation, which `skip_none` leaves out where it expects `none`
/// (pure native code carries no `None`). Panics naming `what` at the
/// first that does not hold.
pub fn replay(k: &mut dyn Kernel, steps: &[Step], check: bool, skip_none: bool, what: &str) {
    for (i, step) in steps.iter().enumerate() {
        let at = format!("{what}: step {} ({step:?})", i + 1);
        match step {
            Step::Append(name, text) => {
                let ty = member_type(k, name, "");
                k.append(name, list(text, ty))
                    .unwrap_or_else(|e| panic!("{at}: {e}"));
            }
            Step::Columns(name, pairs) => {
                let values: Vec<(String, Value)> = pairs
                    .iter()
                    .map(|(m, t)| (m.clone(), list(t, member_type(k, name, m))))
                    .collect();
                let columns: Vec<(&str, Value)> = values
                    .iter()
                    .map(|(m, v)| (m.as_str(), v.clone()))
                    .collect();
                k.append_columns(name, &columns)
                    .unwrap_or_else(|e| panic!("{at}: {e}"));
            }
            Step::Streams(pairs) => {
                let values: Vec<(String, Value)> = pairs
                    .iter()
                    .map(|(n, t)| (n.clone(), list(t, member_type(k, n, ""))))
                    .collect();
                let batches: Vec<(&str, Value)> = values
                    .iter()
                    .map(|(n, v)| (n.as_str(), v.clone()))
                    .collect();
                k.append_streams(&batches)
                    .unwrap_or_else(|e| panic!("{at}: {e}"));
            }
            Step::Close(name) => {
                k.close_segment(name)
                    .unwrap_or_else(|e| panic!("{at}: {e}"));
            }
            Step::End(name) => k.end_stream(name).unwrap_or_else(|e| panic!("{at}: {e}")),
            Step::Reset => k.reset_inputs(),
            Step::Expect(name, want) => {
                if !check || (skip_none && want == "none") {
                    continue;
                }
                if skip_none {
                    // Pure native code carries no `None`: a read whose
                    // cone holds one is refused, naming it, and is the
                    // one answer that may differ (engines.md §3.3).
                    let read =
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| k.pull(name)));
                    match read {
                        Ok(v) => assert_eq!(&render(&v), want, "{at}"),
                        Err(payload) => {
                            let message = payload
                                .downcast_ref::<String>()
                                .cloned()
                                .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                                .unwrap_or_default();
                            assert!(message.contains("None"), "{at}: {message}");
                        }
                    }
                    continue;
                }
                let got = render(&k.pull(name));
                assert_eq!(&got, want, "{at}");
            }
        }
    }
}
