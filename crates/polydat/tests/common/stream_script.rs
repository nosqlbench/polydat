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
//!
//! A script may hold a tree of kernels (carried_folds.md §3.11 to
//! §3.13). The program's own kernel is `scope`; each step acts on it
//! unless it is prefixed with `on <kernel>`. The kernels a script makes:
//!
//! ```text
//! //: fork f1                         // a fork of `scope`
//! //: fork f2 of f1                   // a fork of `f1`
//! //: child c1 of f1                  // `bind_under(f1, …)` of a program of a coordinate
//! //: child c2 of f1 with seen := xs  // … whose program also binds `seen := xs`
//! //: module m1 of c1                 // a scope module of a coordinate, instantiated under `c1`
//! //: on c1 append xs [1.0]
//! //: commit c1                       // `commit_write_throughs`, which succeeds
//! //: commit c1 refused               // … which is refused
//! //: drop c1
//! //: on f1 expect total = 3.0
//! ```

use std::collections::HashMap;

use polydat::ast::{PortType, SliceArc, Value};
use polydat::dsl::CompileOptions;
use polydat::kernel::Kernel;
use polydat::kernel::subcontext::{BodyFragment, SourceContext, SubcontextBuilder};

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
    /// The step, on the kernel named.
    On(String, Box<Step>),
    /// A fork of the second kernel, named by the first.
    Fork(String, String),
    /// A kernel bound under the second (`bind_under`), named by the
    /// first, of a program of a coordinate and the bindings given.
    Child(String, String, String),
    /// A scope module of a coordinate, instantiated under the second
    /// kernel, named by the first.
    Module(String, String),
    /// `commit_write_throughs` on the kernel, and whether it is refused.
    Commit(String, bool),
    /// Drop the kernel.
    Drop(String),
}

/// The script of `source`, in order.
pub fn script(source: &str) -> Vec<Step> {
    let mut steps = Vec::new();
    for line in source.lines() {
        let Some(rest) = line.trim_start().strip_prefix("//: ") else {
            continue;
        };
        steps.push(step(rest.trim(), line));
    }
    steps
}

/// One step of a script, `rest` with its `//: ` taken off.
fn step(rest: &str, line: &str) -> Step {
    {
        let (verb, args) = rest.split_once(' ').unwrap_or((rest, ""));
        // `<new>` or `<new> of <parent>`, the parent `scope` by default.
        let made = |args: &str| -> (String, String, String) {
            let (head, with) = match args.split_once(" with ") {
                Some((h, w)) => (h, w.trim().to_string()),
                None => (args, String::new()),
            };
            let words: Vec<&str> = head.split_whitespace().collect();
            match words.as_slice() {
                [name] => (name.to_string(), "scope".to_string(), with),
                [name, "of", parent] => (name.to_string(), parent.to_string(), with),
                _ => panic!("`{line}`: write `<name> [of <kernel>]`"),
            }
        };
        let pairs = |args: &str| -> Vec<(String, String)> {
            split_top(args)
                .into_iter()
                .map(|p| {
                    let (k, v) = p.split_once('=').expect("member=list");
                    (k.trim().to_string(), v.trim().to_string())
                })
                .collect()
        };
        match verb {
            "on" => {
                let (kernel, rest) = args.split_once(' ').expect("on <kernel> <step>");
                Step::On(kernel.to_string(), Box::new(step(rest.trim(), line)))
            }
            "fork" => {
                let (name, of, _) = made(args);
                Step::Fork(name, of)
            }
            "child" => {
                let (name, of, with) = made(args);
                Step::Child(name, of, with)
            }
            "module" => {
                let (name, of, _) = made(args);
                Step::Module(name, of)
            }
            "commit" => {
                let words: Vec<&str> = args.split_whitespace().collect();
                match words.as_slice() {
                    [name] => Step::Commit(name.to_string(), false),
                    [name, "refused"] => Step::Commit(name.to_string(), true),
                    _ => panic!("`{line}`: write `commit <kernel> [refused]`"),
                }
            }
            "drop" => Step::Drop(args.trim().to_string()),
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
        }
    }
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

/// The kernels of a script: `scope`, the program's, and the ones the
/// script made, by name.
struct Tree<'a> {
    scope: &'a mut dyn Kernel,
    made: HashMap<String, Box<dyn Kernel>>,
}

impl Tree<'_> {
    fn get(&mut self, name: &str) -> &mut dyn Kernel {
        if name == "scope" {
            return &mut *self.scope;
        }
        match self.made.get_mut(name) {
            Some(k) => k.as_mut(),
            None => panic!("the script made no kernel `{name}`"),
        }
    }

    fn get_ref(&self, name: &str) -> &dyn Kernel {
        if name == "scope" {
            return &*self.scope;
        }
        match self.made.get(name) {
            Some(k) => k.as_ref(),
            None => panic!("the script made no kernel `{name}`"),
        }
    }
}

/// Replay `steps` on `k`: every write, and, when `check`, every
/// expectation. With `pure_native`, the kernel is pure native's, which
/// carries no `None`: an expected `none` is a read that fails naming
/// the `None`, and every other expected value is answered (engines.md
/// §3.3). Panics naming `what` at the first that does not hold.
pub fn replay(k: &mut dyn Kernel, steps: &[Step], check: bool, pure_native: bool, what: &str) {
    let mut tree = Tree {
        scope: k,
        made: HashMap::new(),
    };
    for (i, step) in steps.iter().enumerate() {
        let at = format!("{what}: step {} ({step:?})", i + 1);
        play(&mut tree, "scope", step, check, pure_native, &at);
    }
}

/// Play one step on the kernel `on` of `tree`.
fn play(tree: &mut Tree<'_>, on: &str, step: &Step, check: bool, pure_native: bool, at: &str) {
    {
        match step {
            Step::On(name, inner) => play(tree, name, inner, check, pure_native, at),
            Step::Fork(name, of) => {
                let fork = tree.get_ref(of).fork();
                tree.made.insert(name.clone(), fork);
            }
            Step::Child(name, of, with) => {
                let parent = tree.get_ref(of);
                let mut source = String::from("input cycle: u64\n");
                for statement in with.split(';').map(str::trim).filter(|s| !s.is_empty()) {
                    source.push_str(statement);
                    source.push('\n');
                }
                let options = CompileOptions::default().engine(parent.engine());
                let program = polydat::dsl::compile(&source, &options)
                    .unwrap_or_else(|e| panic!("{at}: {e}"))
                    .into_program();
                let child = polydat::kernel::bind_under(parent, program, &[])
                    .unwrap_or_else(|e| panic!("{at}: {e}"));
                tree.made.insert(name.clone(), child);
            }
            Step::Module(name, of) => {
                let parent = tree.get_ref(of);
                let mut b = SubcontextBuilder::under(parent);
                b.context(SourceContext::new(name.clone()));
                b.body(BodyFragment::PolydatSource(
                    "input cycle: u64\n".to_string(),
                ));
                let module = b.finalize().unwrap_or_else(|e| panic!("{at}: {e:?}"));
                let child = module
                    .instantiate_under(parent, parent.engine(), &[])
                    .unwrap_or_else(|e| panic!("{at}: {e:?}"));
                tree.made.insert(name.clone(), child);
            }
            Step::Commit(name, refused) => {
                let result = tree.get(name).commit_write_throughs();
                assert_eq!(result.is_err(), *refused, "{at}: {result:?}");
            }
            Step::Drop(name) => {
                tree.made
                    .remove(name)
                    .unwrap_or_else(|| panic!("{at}: no kernel `{name}` to drop"));
            }
            other => play_on(tree.get(on), other, check, pure_native, at),
        }
    }
}

/// Play one step of a single kernel's on `k`.
fn play_on(k: &mut dyn Kernel, step: &Step, check: bool, pure_native: bool, at: &str) {
    {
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
                if !check {
                    return;
                }
                if pure_native && want == "none" {
                    // Pure native code carries no `None`: the read of
                    // one is refused, naming it, and is the one answer
                    // that differs (engines.md §3.3).
                    let read =
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| k.pull(name)));
                    let Err(payload) = read else {
                        panic!("{at}: pure native answered {read:?} where the others answer none");
                    };
                    let message = payload
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                        .unwrap_or_default();
                    assert!(message.contains("None"), "{at}: {message}");
                    return;
                }
                let got = render(&k.pull(name));
                assert_eq!(&got, want, "{at}");
            }
            other => panic!("{at}: {other:?} is no step of one kernel"),
        }
    }
}
