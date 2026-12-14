// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Comparison, logic and selection nodes.
//!
//! - **Comparison** (`u64_eq`, `u64_lt`, `i64_lt`, `f64_lt`, `str_eq`,
//!   …): two-input nodes that answer a `bool`. The DSL's `==`, `!=`,
//!   `<`, `>`, `<=`, `>=` infix operators desugar to these, the `str_*`,
//!   `f64_*`, `i64_*` or `u64_*` form by the operands' types
//!   (polydat_grammar.md §6.2, §7). A `bool` is carried as the word `0` or
//!   `1`, so native code compares exactly as it would for an integer
//!   answer, and a `bool` reaches a number's port through the catalog's
//!   exact widening (type_system.md §1.4).
//!
//! - **Truth** (`truth`): a value of any type read by the language's
//!   one truth rule (polydat_grammar.md §7.2), as a `bool`. `if`, `&&`,
//!   `||` and `!` read an operand that is not an integer, a `bool` or a
//!   float through it.
//!
//! - **Logic** (`bool_and`, `bool_or`, `bool_xor`, `bool_eq`,
//!   `bool_not`): the logical operators over `bool`s. `&&`, `||`, and
//!   `!` over a `bool` desugar to them, as do `&`, `|`, `^`, `==` and
//!   `!=` between two `bool`s. Native code runs each as the one
//!   integer instruction it is on the words `0` and `1`.
//!
//! - **Selection** (`select_u64`, `select_i64`, `select_f64`,
//!   `select_str`, `select_bool`): three input nodes that pick between
//!   two values by a condition, the desugaring of `if(cond, a, b)` once
//!   the compiler knows the result type; `select_i64` when the branches
//!   are signed integers, `select_bool` when both branches are
//!   `bool`s, so `if(c, x > 1, y > 2)` is a `bool`. Each name is overloaded on its condition's type: the form
//!   `*_on_u64` takes an unsigned integer and picks `a` when it is not
//!   zero, the form `*_on_bool` takes a `bool`; a call builds the form
//!   its condition's type reaches without an adapter, so a comparison
//!   and an integer both reach their form as written. Both branches
//!   always evaluate — no short-circuit. JIT level: P3
//!   (`JitOp::SelectU64` / `SelectF64`, a native conditional select)
//!   for the `u64`, `i64`, `bool` and `f64` forms; a `bool` branch is
//!   the word `0` or `1`, and an `i64` one its two's complement word, so
//!   the `bool` and `i64` forms are the `u64` select.

use polydat::ast::PortType;
use polydat::dsl::registry::{Overload, OverloadForm};
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Comparison nodes
// ---------------------------------------------------------------------------

#[polydat::polydat_node(category = Comparison)]
fn u64_eq(a: u64, b: u64) -> bool {
    a == b
}

#[polydat::polydat_node(category = Comparison)]
fn u64_ne(a: u64, b: u64) -> bool {
    a != b
}

#[polydat::polydat_node(category = Comparison)]
fn u64_lt(a: u64, b: u64) -> bool {
    a < b
}

#[polydat::polydat_node(category = Comparison)]
fn u64_gt(a: u64, b: u64) -> bool {
    a > b
}

#[polydat::polydat_node(category = Comparison)]
fn u64_le(a: u64, b: u64) -> bool {
    a <= b
}

#[polydat::polydat_node(category = Comparison)]
fn u64_ge(a: u64, b: u64) -> bool {
    a >= b
}

// The signed comparisons: the operators over signed integers, and over
// a signed integer beside an unsigned one of at most 32 bits or a
// `bool`, which `i64` holds (polydat_grammar.md §7). Native code
// compares the words with the signed condition codes.

/// `a == b` over two signed integers.
#[polydat::polydat_node(category = Comparison)]
fn i64_eq(a: i64, b: i64) -> bool {
    a == b
}

/// `a != b` over two signed integers.
#[polydat::polydat_node(category = Comparison)]
fn i64_ne(a: i64, b: i64) -> bool {
    a != b
}

/// `a < b` over two signed integers.
#[polydat::polydat_node(category = Comparison)]
fn i64_lt(a: i64, b: i64) -> bool {
    a < b
}

/// `a > b` over two signed integers.
#[polydat::polydat_node(category = Comparison)]
fn i64_gt(a: i64, b: i64) -> bool {
    a > b
}

/// `a <= b` over two signed integers.
#[polydat::polydat_node(category = Comparison)]
fn i64_le(a: i64, b: i64) -> bool {
    a <= b
}

/// `a >= b` over two signed integers.
#[polydat::polydat_node(category = Comparison)]
fn i64_ge(a: i64, b: i64) -> bool {
    a >= b
}

// f64 comparisons follow IEEE 754 — NaN compares unequal to
// itself and is neither <, >, <=, nor >=. Tests for NaN should
// use `a != a`.

#[polydat::polydat_node(category = Comparison)]
fn f64_eq(a: f64, b: f64) -> bool {
    a == b
}

#[polydat::polydat_node(category = Comparison)]
fn f64_ne(a: f64, b: f64) -> bool {
    a != b
}

#[polydat::polydat_node(category = Comparison)]
fn f64_lt(a: f64, b: f64) -> bool {
    a < b
}

#[polydat::polydat_node(category = Comparison)]
fn f64_gt(a: f64, b: f64) -> bool {
    a > b
}

#[polydat::polydat_node(category = Comparison)]
fn f64_le(a: f64, b: f64) -> bool {
    a <= b
}

#[polydat::polydat_node(category = Comparison)]
fn f64_ge(a: f64, b: f64) -> bool {
    a >= b
}

// ---------------------------------------------------------------------------
// Selection nodes (the desugar target for `if(cond, a, b)`)
// ---------------------------------------------------------------------------

/// `select_u64(cond, a, b)` over an unsigned integer condition: `a`
/// when `cond` is not zero, else `b`. The first form of `select_u64`.
#[polydat::polydat_node(category = Comparison)]
fn select_u64_on_u64(cond: u64, a: u64, b: u64) -> u64 {
    if cond != 0 { a } else { b }
}

/// `select_u64(cond, a, b)` over a `bool` condition: `a` when `cond`
/// is true, else `b`.
#[polydat::polydat_node(category = Comparison)]
fn select_u64_on_bool(cond: bool, a: u64, b: u64) -> u64 {
    if cond { a } else { b }
}

/// `select_bool(cond, a, b)` over an unsigned integer condition: `a`
/// when `cond` is not zero, else `b`. The first form of `select_bool`,
/// the select `if` builds when both branches are `bool`s.
#[polydat::polydat_node(category = Comparison)]
fn select_bool_on_u64(cond: u64, a: bool, b: bool) -> bool {
    if cond != 0 { a } else { b }
}

/// `select_bool(cond, a, b)` over a `bool` condition: `a` when `cond`
/// is true, else `b`.
#[polydat::polydat_node(category = Comparison)]
fn select_bool_on_bool(cond: bool, a: bool, b: bool) -> bool {
    if cond { a } else { b }
}

/// `truth(value)` — the truth of a value of any type, as a `bool`, by
/// the language's one rule (polydat_grammar.md §7.2): `false`, a zero
/// number of any width (`-0.0` among them), `""`, `"0"`, `"false"`,
/// and an empty byte string, JSON array, JSON object or vector are
/// `false`; a JSON value is read as the value it holds (`null` is
/// `false`); every other value is `true`, `NaN` among them. A narrow
/// float is read as the number it holds, by the type its wire declares.
/// `None` is `None` (Rule 1).
///
/// `if(…)`, `&&`, `||` and `!` read an operand that is not an integer,
/// a `bool` or a float through this node; those they read in native
/// code.
#[polydat::polydat_node(category = Comparison, propagates_none)]
fn truth(value: polydat::derive_support::DeclaredValue) -> bool {
    value.value().is_truthy_as(value.declared_type())
}

// ---------------------------------------------------------------------------
// Logic over bools
// ---------------------------------------------------------------------------

/// `a && b` over two `bool`s. `&&` reads each operand for its truth
/// and combines the two here; `&` between two `bool`s is this too.
#[polydat::polydat_node(category = Comparison)]
fn bool_and(a: bool, b: bool) -> bool {
    a && b
}

/// `a || b` over two `bool`s. `||` reads each operand for its truth
/// and combines the two here; `|` between two `bool`s is this too.
#[polydat::polydat_node(category = Comparison)]
fn bool_or(a: bool, b: bool) -> bool {
    a || b
}

/// `a ^ b` over two `bool`s: true when exactly one is. `^` and `!=`
/// between two `bool`s are this.
#[polydat::polydat_node(category = Comparison)]
fn bool_xor(a: bool, b: bool) -> bool {
    a ^ b
}

/// `a == b` over two `bool`s.
#[polydat::polydat_node(category = Comparison)]
fn bool_eq(a: bool, b: bool) -> bool {
    a == b
}

/// `!a` over a `bool`: logical negation. `!` over a `bool` operand is
/// this, and `!` over a value that is not a number reads its truth
/// first (polydat_grammar.md §6.3).
#[polydat::polydat_node(category = Comparison)]
fn bool_not(a: bool) -> bool {
    !a
}

// ---------------------------------------------------------------------------
// String comparisons
// ---------------------------------------------------------------------------
//
// Strings ride (ptr, len) pairs: these nodes have no inline lowering
// and run through their slot kit, called from native code on P3.
// The DSL desugar
// in `binding.rs` picks `str_eq` / `str_ne` over the u64 / f64
// variants when either operand has `PortType::Str`.

/// Equality of two String wires.
///
/// Signature: `str_eq(a: str, b: str) -> (bool)`
#[polydat::polydat_node(category = Comparison)]
fn str_eq(a: &str, b: &str) -> bool {
    a == b
}

/// Inequality of two String wires.
///
/// Signature: `str_ne(a: str, b: str) -> (bool)`
#[polydat::polydat_node(category = Comparison)]
fn str_ne(a: &str, b: &str) -> bool {
    a != b
}

// Strings are ordered by their bytes, as `vec_min_str` orders them and
// a comprehension predicate does (polydat_grammar.md §7).

/// `a < b` over two strings, by their bytes.
///
/// Signature: `str_lt(a: str, b: str) -> (bool)`
#[polydat::polydat_node(category = Comparison)]
fn str_lt(a: &str, b: &str) -> bool {
    a.as_bytes() < b.as_bytes()
}

/// `a <= b` over two strings, by their bytes.
///
/// Signature: `str_le(a: str, b: str) -> (bool)`
#[polydat::polydat_node(category = Comparison)]
fn str_le(a: &str, b: &str) -> bool {
    a.as_bytes() <= b.as_bytes()
}

/// `a > b` over two strings, by their bytes.
///
/// Signature: `str_gt(a: str, b: str) -> (bool)`
#[polydat::polydat_node(category = Comparison)]
fn str_gt(a: &str, b: &str) -> bool {
    a.as_bytes() > b.as_bytes()
}

/// `a >= b` over two strings, by their bytes.
///
/// Signature: `str_ge(a: str, b: str) -> (bool)`
#[polydat::polydat_node(category = Comparison)]
fn str_ge(a: &str, b: &str) -> bool {
    a.as_bytes() >= b.as_bytes()
}

/// Whether two JSON values are equal by value: numbers as numbers
/// (`1` equals `1.0`), strings, booleans and `null` as themselves,
/// arrays element by element in order, objects key by key in any order.
fn json_value_eq(a: &serde_json::Value, b: &serde_json::Value) -> bool {
    use serde_json::Value as J;
    match (a, b) {
        (J::Number(x), J::Number(y)) => match (x.as_i64(), y.as_i64(), x.as_u64(), y.as_u64()) {
            (Some(p), Some(q), _, _) => p == q,
            (_, _, Some(p), Some(q)) => p == q,
            _ => x.as_f64() == y.as_f64(),
        },
        (J::Array(x), J::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| json_value_eq(p, q))
        }
        (J::Object(x), J::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, p)| y.get(k).is_some_and(|q| json_value_eq(p, q)))
        }
        _ => a == b,
    }
}

/// `a == b` over two JSON values, by value: numbers compare as numbers,
/// so `1` equals `1.0`, arrays element by element and objects key by
/// key whatever their order. `!=` is its negation.
///
/// Signature: `json_eq(a: json, b: json) -> (bool)`
#[polydat::polydat_node(category = Comparison)]
fn json_eq(a: &serde_json::Value, b: &serde_json::Value) -> bool {
    json_value_eq(a, b)
}

/// `a == b` over two byte strings, by their bytes. `!=` is its
/// negation.
///
/// Signature: `bytes_eq(a: bytes, b: bytes) -> (bool)`
#[polydat::polydat_node(category = Comparison)]
fn bytes_eq(a: &[u8], b: &[u8]) -> bool {
    a == b
}

/// The compiled form of a select whose branches are of the type its
/// output is: the chosen branch copied in place
/// ([`select_slot_kit`](polydat::derive_support::select_slot_kit)), so a
/// select allocates nothing per call on a compiled engine.
fn select_compiled<N: polydat::ast::PolydatNode>(
    node: &N,
    _wire_types: &[PortType],
    _engine: polydat::Engine,
) -> polydat::ast::CompiledSlotKit {
    polydat::derive_support::select_slot_kit(node.meta().outs[0].typ)
}

/// `select_value(cond, a, b)`: `a` when `cond` is true, else `b`, for
/// branches of one type with no number: JSON, bytes, a list of any
/// type. `if(c, a, b)` over two such branches builds it, its condition
/// read for its truth (polydat_grammar.md §7). Its ports are of the
/// branches' type, and a `None` input makes it `None` (Rule 1).
///
/// Neither form allocates per call: the interpreter's answers the
/// chosen branch's value, a shared buffer, and a compiled engine's
/// copies the chosen branch's elements into its own scratch.
#[polydat::polydat_node(
    category = Comparison,
    same_type(a, b),
    propagates_none,
    compiled_slot = select_compiled
)]
fn select_value(cond: bool, a: polydat::ast::Value, b: polydat::ast::Value) -> polydat::ast::Value {
    if cond { a } else { b }
}

/// `select_i64(cond, a, b)` over an unsigned integer condition: `a`
/// when `cond` is not zero, else `b`. The first form of `select_i64`,
/// the select `if` builds when its branches are signed integers.
#[polydat::polydat_node(category = Comparison)]
fn select_i64_on_u64(cond: u64, a: i64, b: i64) -> i64 {
    if cond != 0 { a } else { b }
}

/// `select_i64(cond, a, b)` over a `bool` condition: `a` when `cond`
/// is true, else `b`.
#[polydat::polydat_node(category = Comparison)]
fn select_i64_on_bool(cond: bool, a: i64, b: i64) -> i64 {
    if cond { a } else { b }
}

/// `select_f64(cond, a, b)` over an unsigned integer condition: `a`
/// when `cond` is not zero, else `b`. The first form of `select_f64`.
/// f64s travel as raw u64 bit patterns through the compiled buffer.
#[polydat::polydat_node(category = Comparison)]
fn select_f64_on_u64(cond: u64, a: f64, b: f64) -> f64 {
    if cond != 0 { a } else { b }
}

/// `select_f64(cond, a, b)` over a `bool` condition: `a` when `cond`
/// is true, else `b`.
#[polydat::polydat_node(category = Comparison)]
fn select_f64_on_bool(cond: bool, a: f64, b: f64) -> f64 {
    if cond { a } else { b }
}

/// `select_str(cond, a, b)` over an unsigned integer condition: `a`
/// when `cond` is not zero, else `b`. The first form of `select_str`.
///
/// It allocates nothing per call: the interpreter's form answers the
/// chosen branch's shared string, and a compiled engine's copies the
/// chosen branch's bytes into its own scratch
/// (`derive_support::select_slot_kit`).
#[polydat::polydat_node(category = Comparison, compiled_slot = select_compiled)]
fn select_str_on_u64(cond: u64, a: Arc<str>, b: Arc<str>) -> Arc<str> {
    if cond != 0 { a } else { b }
}

/// `select_str(cond, a, b)` over a `bool` condition: `a` when `cond`
/// is true, else `b`.
///
/// It allocates nothing per call, as the `u64` form does not.
#[polydat::polydat_node(category = Comparison, compiled_slot = select_compiled)]
fn select_str_on_bool(cond: bool, a: Arc<str>, b: Arc<str>) -> Arc<str> {
    if cond { a } else { b }
}

/// The overload `name` of a form over an unsigned integer condition,
/// the first, and a form over a `bool` condition, each with branches of
/// type `branch`.
macro_rules! select_overload {
    ($name:literal: $branch:ident => $on_u64:literal, $on_bool:literal) => {
        polydat::inventory::submit! {
            Overload::new(
                $name,
                &[
                    OverloadForm::new(
                        &[PortType::U64, PortType::$branch, PortType::$branch],
                        $on_u64,
                    ),
                    OverloadForm::new(
                        &[PortType::Bool, PortType::$branch, PortType::$branch],
                        $on_bool,
                    ),
                ],
            )
        }
    };
}

select_overload!("select_u64": U64 => "select_u64_on_u64", "select_u64_on_bool");
select_overload!("select_i64": I64 => "select_i64_on_u64", "select_i64_on_bool");
select_overload!("select_f64": F64 =>"select_f64_on_u64", "select_f64_on_bool");
select_overload!("select_str": Str => "select_str_on_u64", "select_str_on_bool");
select_overload!("select_bool": Bool => "select_bool_on_u64", "select_bool_on_bool");

#[cfg(test)]
mod tests {
    use super::*;
    use polydat::ast::{PolydatNode, Value};

    fn run(node: &dyn PolydatNode, ins: Vec<Value>) -> Value {
        let mut outs = vec![Value::Bool(false)];
        node.eval(&ins, &mut outs);
        outs.into_iter().next().unwrap()
    }

    #[test]
    fn u64_lt_gt_eq_basics() {
        let u = Value::U64;
        assert!(run(&U64Lt::new(), vec![u(1), u(2)]).as_bool());
        assert!(!run(&U64Lt::new(), vec![u(2), u(2)]).as_bool());
        assert!(run(&U64Gt::new(), vec![u(3), u(2)]).as_bool());
        assert!(run(&U64Eq::new(), vec![u(5), u(5)]).as_bool());
        assert!(!run(&U64Ne::new(), vec![u(5), u(5)]).as_bool());
        assert!(run(&U64Le::new(), vec![u(2), u(2)]).as_bool());
        assert!(run(&U64Ge::new(), vec![u(2), u(2)]).as_bool());
    }

    #[test]
    fn f64_comparisons_basics() {
        let f = Value::F64;
        assert!(run(&F64Lt::new(), vec![f(0.1), f(0.2)]).as_bool());
        assert!(run(&F64Gt::new(), vec![f(0.2), f(0.1)]).as_bool());
        assert!(run(&F64Eq::new(), vec![f(0.1), f(0.1)]).as_bool());
        // NaN: f64_eq of NaN with itself is false (IEEE 754).
        assert!(!run(&F64Eq::new(), vec![f(f64::NAN), f(f64::NAN)]).as_bool());
    }

    #[test]
    fn select_u64_picks_by_cond() {
        let mut outs = vec![Value::U64(0)];
        SelectU64OnU64::new().eval(&[Value::U64(1), Value::U64(10), Value::U64(20)], &mut outs);
        assert_eq!(outs[0].as_u64(), 10);
        SelectU64OnU64::new().eval(&[Value::U64(0), Value::U64(10), Value::U64(20)], &mut outs);
        assert_eq!(outs[0].as_u64(), 20);
    }

    #[test]
    fn select_f64_picks_by_cond() {
        let mut outs = vec![Value::F64(0.0)];
        SelectF64OnU64::new().eval(
            &[Value::U64(1), Value::F64(0.5), Value::F64(1.05)],
            &mut outs,
        );
        assert_eq!(outs[0].as_f64(), 0.5);
        SelectF64OnU64::new().eval(
            &[Value::U64(0), Value::F64(0.5), Value::F64(1.05)],
            &mut outs,
        );
        assert_eq!(outs[0].as_f64(), 1.05);
    }

    #[test]
    fn str_eq_ne_basics() {
        let mut out = vec![Value::Bool(false)];
        StrEq::new().eval(
            &[Value::Str("LATENCY".into()), Value::Str("LATENCY".into())],
            &mut out,
        );
        assert!(out[0].as_bool());
        StrEq::new().eval(
            &[Value::Str("LATENCY".into()), Value::Str("RECALL".into())],
            &mut out,
        );
        assert!(!out[0].as_bool());
        StrNe::new().eval(
            &[Value::Str("LATENCY".into()), Value::Str("RECALL".into())],
            &mut out,
        );
        assert!(out[0].as_bool());
        StrNe::new().eval(&[Value::Str("a".into()), Value::Str("a".into())], &mut out);
        assert!(!out[0].as_bool());
    }

    #[test]
    fn select_str_picks_by_cond() {
        let mut out = vec![Value::Str(String::new().into())];
        SelectStrOnU64::default().eval(
            &[
                Value::U64(1),
                Value::Str("yes".into()),
                Value::Str("no".into()),
            ],
            &mut out,
        );
        assert_eq!(out[0].as_str(), "yes");
        SelectStrOnU64::default().eval(
            &[
                Value::U64(0),
                Value::Str("yes".into()),
                Value::Str("no".into()),
            ],
            &mut out,
        );
        assert_eq!(out[0].as_str(), "no");
    }

    #[test]
    fn the_bool_forms_select_by_a_bool() {
        let mut outs = vec![Value::U64(0)];
        SelectU64OnBool::new().eval(
            &[Value::Bool(true), Value::U64(10), Value::U64(20)],
            &mut outs,
        );
        assert_eq!(outs[0].as_u64(), 10);
        SelectU64OnBool::new().eval(
            &[Value::Bool(false), Value::U64(10), Value::U64(20)],
            &mut outs,
        );
        assert_eq!(outs[0].as_u64(), 20);
        let mut outs = vec![Value::F64(0.0)];
        SelectF64OnBool::new().eval(
            &[Value::Bool(false), Value::F64(0.5), Value::F64(1.5)],
            &mut outs,
        );
        assert_eq!(outs[0].as_f64(), 1.5);
        let mut outs = vec![Value::Str(String::new().into())];
        SelectStrOnBool::default().eval(
            &[
                Value::Bool(true),
                Value::Str("yes".into()),
                Value::Str("no".into()),
            ],
            &mut outs,
        );
        assert_eq!(outs[0].as_str(), "yes");
    }

    /// `select_bool` picks between two `bool`s, over either condition,
    /// and answers a `bool`.
    #[test]
    fn select_bool_picks_a_bool() {
        let b = Value::Bool;
        for (cond_u64, cond_bool) in [(0u64, false), (1, true), (7, true)] {
            for (x, y) in [(false, true), (true, false)] {
                let want = if cond_bool { x } else { y };
                let mut outs = vec![Value::None];
                SelectBoolOnU64::new().eval(&[Value::U64(cond_u64), b(x), b(y)], &mut outs);
                assert_eq!(outs[0], b(want));
                SelectBoolOnBool::new().eval(&[b(cond_bool), b(x), b(y)], &mut outs);
                assert_eq!(outs[0], b(want));
            }
        }
    }

    #[test]
    fn the_logic_nodes_are_their_operators() {
        let b = Value::Bool;
        for x in [false, true] {
            assert_eq!(run(&BoolNot::new(), vec![b(x)]).as_bool(), !x);
            for y in [false, true] {
                let ins = || vec![b(x), b(y)];
                assert_eq!(run(&BoolAnd::new(), ins()).as_bool(), x && y);
                assert_eq!(run(&BoolOr::new(), ins()).as_bool(), x || y);
                assert_eq!(run(&BoolXor::new(), ins()).as_bool(), x ^ y);
                assert_eq!(run(&BoolEq::new(), ins()).as_bool(), x == y);
            }
        }
    }

    /// Each overloaded select builds the form its condition's type
    /// reaches as written: an unsigned integer the `_on_u64` form, a
    /// `bool` the `_on_bool` form.
    #[test]
    fn a_select_resolves_by_its_condition() {
        use polydat::dsl::registry::resolve_call;
        for (name, branch) in [
            ("select_u64", PortType::U64),
            ("select_f64", PortType::F64),
            ("select_str", PortType::Str),
            ("select_bool", PortType::Bool),
        ] {
            assert_eq!(
                resolve_call(name, &[PortType::U64, branch, branch]).as_deref(),
                Ok(format!("{name}_on_u64").as_str())
            );
            assert_eq!(
                resolve_call(name, &[PortType::U32, branch, branch]).as_deref(),
                Ok(format!("{name}_on_u64").as_str())
            );
            assert_eq!(
                resolve_call(name, &[PortType::Bool, branch, branch]).as_deref(),
                Ok(format!("{name}_on_bool").as_str())
            );
        }
    }
}
