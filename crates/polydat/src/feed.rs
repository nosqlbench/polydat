// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! `polydat run --append`: the input streams a run feeds from files as
//! it proceeds (carried_folds.md §2.1, §3.5, §3.10), the product
//! streams it closes, and the end of its streams.
//!
//! Each file is read and parsed when the run starts, against the
//! stream's element type, so a value that is not one is refused with
//! its file and line before the first cycle. Before each cycle's pull
//! the run appends the next elements of each file, one write per
//! stream, closes the product streams whose period that cycle ends,
//! and, once every file is spent, ends every input stream once.

use polydat::Kernel;
use polydat::ast::{PortType, SliceArc, Value};
use polydat::kernel::StreamRef;

/// One input stream the run appends to: the elements of its file, per
/// line, one value per member, and how many it has appended.
struct Fed {
    stream: StreamRef,
    members: Vec<(String, PortType)>,
    rows: Vec<Vec<Value>>,
    next: usize,
}

/// What a run writes to its kernel's streams before each cycle's pull.
pub(crate) struct StreamFeed {
    fed: Vec<Fed>,
    per_cycle: usize,
    closes: Vec<(StreamRef, u64)>,
    end: bool,
    ended: bool,
}

/// `NAME=VALUE` split at its first `=`, or a refusal naming the option.
fn pair<'a>(option: &str, text: &'a str) -> Result<(&'a str, &'a str), String> {
    text.split_once('=')
        .map(|(n, v)| (n.trim(), v.trim()))
        .filter(|(n, v)| !n.is_empty() && !v.is_empty())
        .ok_or_else(|| format!("{option} takes NAME=VALUE, and `{text}` is not one"))
}

/// The value of type `ty` that `token` writes, or why it is none.
fn parse_token(token: &str, ty: PortType) -> Result<Value, String> {
    let bad = || format!("`{token}` is no {ty}");
    Ok(match ty {
        PortType::U64 => Value::U64(token.parse().map_err(|_| bad())?),
        PortType::I64 => Value::I64(token.parse().map_err(|_| bad())?),
        PortType::F64 => Value::F64(token.parse().map_err(|_| bad())?),
        PortType::Bool => Value::Bool(token.parse().map_err(|_| bad())?),
        PortType::Str => Value::Str(token.into()),
        other => return Err(format!("a stream of {other} is not fed from a file")),
    })
}

/// The list of element type `ty` holding `values`, each of that type.
fn list_of(values: Vec<Value>, ty: PortType) -> Value {
    macro_rules! list {
        ($variant:ident, $elem:ident) => {
            Value::$variant(SliceArc::from_vec(
                values
                    .into_iter()
                    .map(|v| match v {
                        Value::$elem(x) => x,
                        _ => unreachable!("parsed as the member's type"),
                    })
                    .collect(),
            ))
        };
    }
    match ty {
        PortType::U64 => list!(VecU64, U64),
        PortType::I64 => list!(VecI64, I64),
        PortType::F64 => list!(VecF64, F64),
        PortType::Bool => list!(VecBool, Bool),
        _ => list!(VecStr, Str),
    }
}

impl StreamFeed {
    /// The feed `appends` (`NAME=FILE`), `closes` (`NAME=K`) and
    /// `end` ask for, of `kernel`'s streams, each file parsed; `None`
    /// when none is asked for.
    pub(crate) fn plan(
        kernel: &dyn Kernel,
        appends: &[String],
        per_cycle: usize,
        closes: &[String],
        end: bool,
    ) -> Result<Option<Self>, String> {
        if appends.is_empty() && closes.is_empty() && !end {
            return Ok(None);
        }
        let streams = kernel.streams();
        let names = || {
            streams
                .iter()
                .map(|s| s.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        };
        let mut fed = Vec::new();
        for text in appends {
            let (name, file) = pair("--append", text)?;
            let Some(info) = streams.iter().find(|s| s.name == name) else {
                return Err(format!(
                    "--append {text}: `{name}` is no stream of the program; its streams are: {}",
                    names()
                ));
            };
            if info.product {
                return Err(format!(
                    "--append {text}: `{name}` is the product stream of a fold with `split:`, \
                     which its segments fill; append to the stream the fold reads"
                ));
            }
            let source = std::fs::read_to_string(file)
                .map_err(|e| format!("--append {text}: cannot read {file}: {e}"))?;
            let mut rows = Vec::new();
            for (line_no, line) in source.lines().enumerate() {
                let line = line.trim();
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                let tokens: Vec<&str> = line
                    .split(|c: char| c == ',' || c.is_whitespace())
                    .filter(|t| !t.is_empty())
                    .collect();
                let at = format!("{file} line {}", line_no + 1);
                if tokens.len() != info.members.len() {
                    return Err(format!(
                        "{at}: `{name}` takes {} value{} per element ({}), and the line has {}",
                        info.members.len(),
                        if info.members.len() == 1 { "" } else { "s" },
                        info.members
                            .iter()
                            .map(|(m, t)| if m.is_empty() {
                                t.to_string()
                            } else {
                                format!("{m}: {t}")
                            })
                            .collect::<Vec<_>>()
                            .join(", "),
                        tokens.len()
                    ));
                }
                let row = tokens
                    .iter()
                    .zip(&info.members)
                    .map(|(t, (_, ty))| parse_token(t, *ty))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| format!("{at}: {e}"))?;
                rows.push(row);
            }
            fed.push(Fed {
                stream: kernel.stream_ref(name).map_err(|e| e.to_string())?,
                members: info.members.clone(),
                rows,
                next: 0,
            });
        }
        let mut close_plan = Vec::new();
        for text in closes {
            let (name, every) = pair("--close", text)?;
            let every: u64 = every.parse().ok().filter(|k| *k > 0).ok_or_else(|| {
                format!("--close {text}: `{every}` is no count of cycles above 0")
            })?;
            let stream = kernel
                .stream_ref(name)
                .map_err(|e| format!("--close {text}: {e}"))?;
            if !stream.is_product() {
                return Err(format!(
                    "--close {text}: `{name}` is an input stream, which has no segments; close \
                     the product stream of a fold with `split:`"
                ));
            }
            close_plan.push((stream, every));
        }
        Ok(Some(StreamFeed {
            fed,
            per_cycle: per_cycle.max(1),
            closes: close_plan,
            end,
            ended: false,
        }))
    }

    /// What the run writes before the pull of its `cycle`-th cycle,
    /// counted from 0: each file's next elements, the closes whose
    /// period ends there, and the end of the streams once every file is
    /// spent.
    pub(crate) fn before_cycle(
        &mut self,
        kernel: &mut dyn Kernel,
        cycle: u64,
    ) -> Result<(), String> {
        let mut appended = false;
        for fed in &mut self.fed {
            let take = self.per_cycle.min(fed.rows.len() - fed.next);
            if take == 0 {
                continue;
            }
            appended = true;
            let rows = &fed.rows[fed.next..fed.next + take];
            fed.next += take;
            let columns: Vec<(&str, Value)> = fed
                .members
                .iter()
                .enumerate()
                .map(|(m, (name, ty))| {
                    let values = rows.iter().map(|r| r[m].clone()).collect();
                    (name.as_str(), list_of(values, *ty))
                })
                .collect();
            kernel
                .append_columns_at(&fed.stream, &columns)
                .map_err(|e| format!("cycle {cycle}: {e}"))?;
        }
        for (stream, every) in &self.closes {
            if !self.ended && (cycle + 1).is_multiple_of(*every) {
                kernel
                    .close_segment_at(stream)
                    .map_err(|e| format!("cycle {cycle}: {e}"))?;
            }
        }
        if self.end && !self.ended && !appended {
            kernel
                .end_streams()
                .map_err(|e| format!("cycle {cycle}: {e}"))?;
            self.ended = true;
        }
        Ok(())
    }
}
