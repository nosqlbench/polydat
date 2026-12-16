// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Compile-time evaluation of the sources a compile can evaluate
//! (comprehension_forms.md §10.7.0, §10.7.7). Whether a generator call
//! can be evaluated before traversal is a property of its expression,
//! not of its name: a call that references no name is evaluated once
//! here, and its clause becomes a literal of the values it produced, or,
//! for an integer range, the range of its evaluated bounds. The values
//! are then what the runtime binds, computed once instead of on every
//! activation, and the clause's cardinality is exact, so the V-axioms
//! that need a bound (V4, V6) fire at compile with the real shape.
//!
//! A call whose values are not literal-representable (a partition
//! list, for one) keeps its call and gains the evaluated count as its
//! cardinality hint. A call the compile cannot evaluate (a node call
//! the const evaluator does not fold, or a function of the program the
//! evaluator does not have, which a tile binds through its kernel) is
//! kept as well. A call that references a coordinate the comprehension
//! binds, or a name `scope` does not resolve, is left for the
//! traversal, where the runtime's scope binds those names.
//!
//! A call or a placeholder (`{name}`) that reads only names `scope`
//! resolves (the constants a compile knows, or whatever a host's scope
//! resolves, its externs among them) is evaluated here too, to be
//! refused if it fails, and keeps its expression with the evaluated
//! count as its cardinality hint: the traversal evaluates it again in the scope it opens in,
//! which types it by the wires it reads, and addresses it by the values
//! it opens with. The count makes the clause a bounded axis for the
//! validation (V4, V6); it is never what the traversal selects from, so
//! a name a host sets after this evaluation (an extern written with
//! `Kernel::set_input`) is traversed with the value it then has.
//!
//! A source the compile evaluates whose evaluation fails, by its value
//! (`to_i64(18446744073709551615)`, a dataset that is not there) or by
//! its form (a step of zero), fails the same way at every traversal, so
//! [`flatten_static_sources`] returns that failure for the compile to
//! report. A named generator's values depend on its arguments alone, so
//! a call of one that refuses its arguments fails at every evaluation
//! too; [`first_refused_generator`] finds such a call, for the compile
//! to report in the generator's own words (comprehension_forms.md
//! §3.1.3).
//!
//! An integer range is evaluated by its bounds alone, as the traversal
//! holds it (`eval::evaluate_spec_int_range`), so a range of any length
//! costs its bounds here and is never listed.

use std::collections::BTreeSet;

use crate::ast::Value;
use crate::dsl::compile::EmbeddingError;
use crate::iteration::comprehension::ast::Comprehension;
use crate::iteration::comprehension::eval::{
    BuildEvaluation, IntRangeBounds, SpecError, evaluate_spec_at_build, spec_error,
};
use crate::iteration::comprehension::eval_source::EvalError;
use crate::iteration::comprehension::source::{LiteralValue, Source, int_range_len};
use crate::kernel::interp::Lookup;

/// Flatten the context-free sources of `ast` against `scope`, and
/// evaluate those that read only names `scope` resolves, which keep
/// their expression and gain the evaluated count as their
/// `cardinality_hint`. Every clause the compile cannot evaluate is kept
/// as written, for the traversal to evaluate.
///
/// # Errors
///
/// [`EvalError::EvalFailed`] for the first source, in clause order,
/// that the compile evaluates and that fails. Its `message` is the one
/// the traversal reports for it (`RuntimeError::SourceEval`), so the
/// compile refuses it in the traversal's words.
pub fn flatten_static_sources(
    ast: &Comprehension,
    scope: &dyn Lookup,
) -> Result<Comprehension, EvalError> {
    let bound: BTreeSet<String> = ast.coordinate_names().into_iter().collect();
    flatten_node(ast, scope, &bound)
}

fn flatten_node(
    c: &Comprehension,
    scope: &dyn Lookup,
    bound: &BTreeSet<String>,
) -> Result<Comprehension, EvalError> {
    Ok(match c {
        Comprehension::Clause { name, source } => Comprehension::Clause {
            name: name.clone(),
            source: flatten_source(name, source, scope, bound)?,
        },
        Comprehension::Cartesian { children } => Comprehension::Cartesian {
            children: flatten_all(children, scope, bound)?,
        },
        Comprehension::Zip { children, mode } => Comprehension::Zip {
            children: flatten_all(children, scope, bound)?,
            mode: *mode,
        },
        Comprehension::Union { children } => Comprehension::Union {
            children: flatten_all(children, scope, bound)?,
        },
        Comprehension::Filter { child, predicate } => Comprehension::Filter {
            child: Box::new(flatten_node(child, scope, bound)?),
            predicate: predicate.clone(),
        },
        Comprehension::Order {
            child,
            strategy,
            truncation,
            seed,
        } => Comprehension::Order {
            child: Box::new(flatten_node(child, scope, bound)?),
            strategy: *strategy,
            truncation: *truncation,
            seed: *seed,
        },
    })
}

fn flatten_all(
    children: &[Comprehension],
    scope: &dyn Lookup,
    bound: &BTreeSet<String>,
) -> Result<Vec<Comprehension>, EvalError> {
    children
        .iter()
        .map(|c| flatten_node(c, scope, bound))
        .collect()
}

/// What the compile's evaluation of a generator's text gave.
enum Evaluated {
    /// An integer range, by its bounds.
    Range(IntRangeBounds),
    /// The values, listed.
    Values(Vec<Value>),
    /// Nothing the compile can judge: the text read None, or the
    /// compile cannot evaluate it ([`left_to_traversal`]).
    Unknown,
}

/// The compile's evaluation of the generator `expr` of the clause
/// `name` in `scope`: an integer range by its bounds, as the traversal
/// holds it, and any other text by its values, as the traversal lists
/// them.
///
/// # Errors
///
/// [`EvalError::EvalFailed`], with the message the traversal reports,
/// when the evaluation fails and the failure is not one the compile
/// leaves to the traversal.
fn evaluate_at_build(name: &str, expr: &str, scope: &dyn Lookup) -> Result<Evaluated, EvalError> {
    match evaluate_spec_at_build(expr, scope) {
        Ok(BuildEvaluation::Range(range)) => Ok(Evaluated::Range(range)),
        Ok(BuildEvaluation::Values(values)) => Ok(Evaluated::Values(values)),
        Err(SpecError::ReadsNone { .. }) => Ok(Evaluated::Unknown),
        Err(SpecError::Expression(error)) if left_to_traversal(&error) => Ok(Evaluated::Unknown),
        Err(failure) => Err(EvalError::EvalFailed {
            var: name.to_string(),
            source: expr.to_string(),
            message: spec_error(expr, failure).to_string(),
        }),
    }
}

/// Whether `error`, an expression's failure at compile, is one the
/// compile cannot judge, so the traversal evaluates the source and
/// reports what it finds: an expression that compiled and does not fold
/// ([`EmbeddingError::LifecycleMismatch`]), a call of a function the
/// compile's evaluator does not have, such as a function the program
/// defines, which a tile binds through its kernel
/// ([`EmbeddingError::UnknownNode`]), and a placeholder it cannot
/// resolve ([`EmbeddingError::UnresolvedPlaceholder`]). Every other
/// failure is of the value or the text, the same at every evaluation.
fn left_to_traversal(error: &EmbeddingError) -> bool {
    matches!(
        error,
        EmbeddingError::LifecycleMismatch { .. }
            | EmbeddingError::UnknownNode { .. }
            | EmbeddingError::UnresolvedPlaceholder { .. }
    )
}

/// The source as the compile leaves it: a generator that reads no name
/// is evaluated and replaced by what it evaluated to, a generator or a
/// placeholder (`{name}`, [`Source::WorkloadParamList`]) that reads
/// only names `scope` resolves is evaluated and kept with the count it
/// evaluated to as its `cardinality_hint` or `len_hint`, and everything
/// else is kept unevaluated.
fn flatten_source(
    name: &str,
    source: &Source,
    scope: &dyn Lookup,
    bound: &BTreeSet<String>,
) -> Result<Source, EvalError> {
    let expr = match source {
        Source::Generator { expr, .. } => expr.clone(),
        Source::WorkloadParamList { name, .. } => format!("{{{name}}}"),
        _ => return Ok(source.clone()),
    };
    if context_required(source, scope, bound) {
        return Ok(source.clone());
    }
    let evaluated = evaluate_at_build(name, &expr, scope)?;
    let counted = |count: u64| match source {
        Source::WorkloadParamList { name, .. } => Source::WorkloadParamList {
            name: name.clone(),
            len_hint: Some(count),
        },
        _ => Source::Generator {
            expr: expr.clone(),
            cardinality_hint: Some(count),
        },
    };
    // A source over the scope's names is typed by the wires it reads and
    // evaluated again by the traversal in the scope it opens in, so it
    // keeps its expression; the count it has here makes it a bounded
    // axis for the validation (V4, V6). The traversal addresses it by
    // the values it opens with, never by this count, so a name whose
    // value changes after the build (an extern a host sets) is traversed
    // as it then is.
    if !source.names_read().is_empty() {
        return Ok(match evaluated {
            Evaluated::Unknown => source.clone(),
            Evaluated::Range(range) => counted(range.count),
            Evaluated::Values(values) => counted(values.len() as u64),
        });
    }
    Ok(match evaluated {
        Evaluated::Unknown => source.clone(),
        // An empty result is the traversal's empty-clause policy to
        // decide, not a literal with nothing in it.
        Evaluated::Range(IntRangeBounds { count: 0, .. }) => counted(0),
        Evaluated::Range(range) => int_range_of(range).unwrap_or_else(|| counted(range.count)),
        Evaluated::Values(values) if values.is_empty() => counted(0),
        Evaluated::Values(values) => {
            let literals: Option<Vec<LiteralValue>> = values.iter().map(literal_of).collect();
            match literals {
                Some(literals) => Source::Literal { values: literals },
                None => counted(values.len() as u64),
            }
        }
    })
}

/// The [`Source::IntRange`] of the values of `range`, a range of at
/// least one value: the values the literal of them would be, of the
/// type it would have, since a range and a literal are both `i64` when a
/// value is negative and `u64` otherwise. `None` for a range with a
/// value past `i64::MAX`, which no `IntRange` holds.
fn int_range_of(range: IntRangeBounds) -> Option<Source> {
    let IntRangeBounds {
        start, step, count, ..
    } = range;
    let last = i64::try_from(i128::from(start) + i128::from(count - 1) * i128::from(step)).ok()?;
    let hi = last.checked_add(step.signum())?;
    (int_range_len(start, hi, step) == count).then_some(Source::IntRange {
        lo: start,
        hi,
        step,
    })
}

/// Whether `source` reads a coordinate the comprehension binds or a
/// name `scope` does not resolve ([`Source::names_read`]).
fn context_required(source: &Source, scope: &dyn Lookup, bound: &BTreeSet<String>) -> bool {
    source
        .names_read()
        .iter()
        .any(|n| bound.contains(n) || scope.lookup(n).is_none())
}

/// The first clause of `ast` whose source calls a named generator that
/// refuses its arguments, with the refusal, when every name the source
/// references resolves in `scope` (comprehension_forms.md §3.1.3). Such
/// a call fails wherever it is evaluated, so a compile reports it as its
/// own error, in the generator's words, rather than keeping the call for
/// the traversal. A source that references a coordinate the
/// comprehension binds, or a name `scope` does not resolve, is checked
/// when the traversal evaluates it.
pub fn first_refused_generator(
    ast: &Comprehension,
    scope: &dyn Lookup,
) -> Option<(String, String)> {
    let bound: BTreeSet<String> = ast.coordinate_names().into_iter().collect();
    refused_in(ast, scope, &bound)
}

fn refused_in(
    c: &Comprehension,
    scope: &dyn Lookup,
    bound: &BTreeSet<String>,
) -> Option<(String, String)> {
    match c {
        Comprehension::Clause { name, source } => match source {
            Source::Generator { expr, .. } if !context_required(source, scope, bound) => {
                crate::iteration::comprehension::eval::refused_generator_call(expr, scope)
                    .map(|message| (name.clone(), message))
            }
            _ => None,
        },
        Comprehension::Cartesian { children }
        | Comprehension::Zip { children, .. }
        | Comprehension::Union { children } => {
            children.iter().find_map(|c| refused_in(c, scope, bound))
        }
        Comprehension::Filter { child, .. } | Comprehension::Order { child, .. } => {
            refused_in(child, scope, bound)
        }
    }
}

/// The literal a value binds as, when it has a literal form.
fn literal_of(v: &Value) -> Option<LiteralValue> {
    Some(match v {
        Value::U64(n) => LiteralValue::unsigned(*n),
        Value::I64(n) => LiteralValue::Int(*n),
        Value::F64(x) => LiteralValue::Float(*x),
        Value::Bool(b) => LiteralValue::Bool(*b),
        Value::Str(s) => LiteralValue::String(s.to_string()),
        Value::Json(j) => LiteralValue::Json(j.as_ref().clone()),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iteration::comprehension::source::Source;
    use crate::kernel::interp::NoScope;

    fn generator(name: &str, expr: &str) -> Comprehension {
        Comprehension::clause(
            name,
            Source::Generator {
                expr: expr.into(),
                cardinality_hint: None,
            },
        )
    }

    fn flatten(ast: &Comprehension) -> Comprehension {
        flatten_static_sources(ast, &NoScope::new()).expect("the sources evaluate")
    }

    #[test]
    fn a_context_free_generator_becomes_a_literal_of_its_values() {
        let out = flatten(&generator("k", "fib(6)"));
        let Comprehension::Clause {
            source: Source::Literal { values },
            ..
        } = out
        else {
            panic!("expected a literal clause, got {out:?}");
        };
        assert_eq!(
            values,
            vec![
                LiteralValue::Int(1),
                LiteralValue::Int(1),
                LiteralValue::Int(2),
                LiteralValue::Int(3),
                LiteralValue::Int(5),
                LiteralValue::Int(8),
            ]
        );
    }

    #[test]
    fn a_generator_over_a_bound_coordinate_or_an_unresolved_name_is_kept() {
        // `{k}` is bound by the sibling clause: dependent, evaluated
        // at traversal.
        let ast =
            Comprehension::cartesian(vec![generator("k", "fib(3)"), generator("j", "pow2({k})")]);
        let out = flatten(&ast);
        let Comprehension::Cartesian { children } = &out else {
            panic!("{out:?}");
        };
        assert!(matches!(
            &children[0],
            Comprehension::Clause {
                source: Source::Literal { .. },
                ..
            }
        ));
        assert!(matches!(
            &children[1],
            Comprehension::Clause {
                source: Source::Generator { expr, cardinality_hint: None },
                ..
            } if expr == "pow2({k})"
        ));
        // A name the scope does not resolve: context-required.
        let out = flatten(&generator("k", "pow2(n)"));
        assert!(matches!(
            out,
            Comprehension::Clause {
                source: Source::Generator {
                    cardinality_hint: None,
                    ..
                },
                ..
            }
        ));
    }

    #[test]
    fn values_without_a_literal_form_keep_the_call_and_gain_the_count() {
        let out = flatten(&generator("p", "partitions(\"*/4\", 100)"));
        assert!(
            matches!(
                out,
                Comprehension::Clause {
                    source: Source::Generator {
                        cardinality_hint: Some(4),
                        ..
                    },
                    ..
                }
            ),
            "{out:?}"
        );
    }

    /// A context-free source that fails is the flatten's error, with the
    /// clause, the source and the evaluator's message, as the traversal
    /// reports it; one the compile cannot evaluate, a function it does
    /// not have, is left to the traversal.
    #[test]
    fn a_failing_source_is_an_error_and_an_unknown_call_is_left_to_the_traversal() {
        let failed =
            |expr: &str| match flatten_static_sources(&generator("k", expr), &NoScope::new()) {
                Err(EvalError::EvalFailed {
                    var,
                    source,
                    message,
                }) => (var, source, message),
                other => panic!("expected the failure of `{expr}`, got {other:?}"),
            };
        let (var, source, message) = failed("to_i64(18446744073709551615)");
        assert_eq!(
            (var.as_str(), source.as_str()),
            ("k", "to_i64(18446744073709551615)")
        );
        assert!(
            message.starts_with(
                "'to_i64(18446744073709551615)' could not be computed at build: to_i64: value \
                 18446744073709551615 exceeds i64::MAX"
            ),
            "{message}"
        );
        let (_, _, message) = failed("0..to_i64(18446744073709551615)");
        assert!(
            message.contains("could not be computed at build"),
            "{message}"
        );
        let (_, _, message) = failed("[1, to_i64(18446744073709551615)]");
        assert!(
            message.contains("could not be computed at build"),
            "{message}"
        );
        let (_, _, message) = failed("fib(-1)");
        assert!(message.contains("fib.n"), "{message}");
        let kept = generator("k", "no_such_function(1)");
        assert_eq!(flatten(&kept), kept);
    }

    /// A range is evaluated by its bounds: one of any length is the
    /// range of them, never a list of its values, with the type a
    /// literal of its values would have.
    #[test]
    fn a_computed_range_is_held_by_its_bounds() {
        let range = |expr: &str| match flatten(&generator("k", expr)) {
            Comprehension::Clause { source, .. } => source,
            other => panic!("{other:?}"),
        };
        assert_eq!(
            range("0..(100000000000000 + 0)"),
            Source::IntRange {
                lo: 0,
                hi: 100_000_000_000_000,
                step: 1
            }
        );
        assert_eq!(
            range("-5..=(10 + 0) step 5"),
            Source::IntRange {
                lo: -5,
                hi: 11,
                step: 5
            }
        );
        // Past `i64::MAX`: no `IntRange` holds it, and it keeps its count.
        assert_eq!(
            range("0..(18446744073709551615 + 0)"),
            Source::Generator {
                expr: "0..(18446744073709551615 + 0)".into(),
                cardinality_hint: Some(u64::MAX),
            }
        );
    }

    /// A source that reads only names the scope resolves keeps its
    /// expression and gains the count it evaluates to, on every form:
    /// a list, a range read by its bounds, an empty one, and one whose
    /// values have no literal form. One the compile cannot judge keeps
    /// no count.
    #[test]
    fn a_source_over_resolved_names_keeps_its_expression_and_gains_its_count() {
        let empty = NoScope::new();
        let bindings = [
            ("n".to_string(), Value::U64(3)),
            ("list".to_string(), Value::Str("1, 2".into())),
            ("zero".to_string(), Value::U64(0)),
        ];
        let scope = crate::kernel::interp::Layered::new(&bindings, &empty);
        let flat = |expr: &str| match flatten_static_sources(&generator("k", expr), &scope) {
            Ok(Comprehension::Clause { source, .. }) => source,
            other => panic!("{expr}: {other:?}"),
        };
        let counted = |expr: &str, count: u64| Source::Generator {
            expr: expr.into(),
            cardinality_hint: Some(count),
        };
        for (expr, count) in [
            ("fib({n})", 3),
            ("fib(n)", 3),
            ("list", 2),
            ("{list}", 2),
            ("0..{n}", 3),
            ("0..(n + 2)", 5),
            ("0..{zero}", 0),
            ("partitions(\"*/4\", 100 + n)", 4),
        ] {
            assert_eq!(flat(expr), counted(expr, count), "{expr}");
        }
        let placeholder = |len_hint: Option<u64>| {
            Comprehension::clause(
                "k",
                Source::WorkloadParamList {
                    name: "list".into(),
                    len_hint,
                },
            )
        };
        assert_eq!(
            flatten_static_sources(&placeholder(None), &scope).expect("the placeholder evaluates"),
            placeholder(Some(2))
        );
        let unknown = generator("k", "no_such_function(n)");
        assert_eq!(
            flatten_static_sources(&unknown, &scope).expect("left to the traversal"),
            unknown
        );
    }

    /// A generator value above `i64::MAX` keeps its value as an
    /// unsigned literal, so the clause is a literal like any other.
    #[test]
    fn a_value_above_i64_max_flattens_to_an_unsigned_literal() {
        let out = flatten(&generator("k", "pow2(64)"));
        let Comprehension::Clause {
            source: Source::Literal { values },
            ..
        } = out
        else {
            panic!("expected a literal clause, got {out:?}");
        };
        assert_eq!(values.len(), 64);
        assert_eq!(values[62], LiteralValue::Int(1 << 62));
        assert_eq!(values[63], LiteralValue::UInt(1 << 63));
    }

    /// A named generator that refuses its arguments is found, by clause,
    /// when its arguments resolve; one that references a bound
    /// coordinate or an unresolved name is left for the traversal.
    #[test]
    fn a_refused_generator_is_found_when_its_arguments_resolve() {
        let scope = NoScope::new();
        let ast = Comprehension::cartesian(vec![
            generator("a", "fib(3)"),
            generator("b", "binomial(70)"),
        ]);
        let (name, message) = first_refused_generator(&ast, &scope).unwrap();
        assert_eq!(name, "b");
        assert!(
            message.starts_with("binomial(70): term C(70, "),
            "{message}"
        );
        let dependent =
            Comprehension::cartesian(vec![generator("k", "fib(3)"), generator("j", "fib({k})")]);
        assert_eq!(first_refused_generator(&dependent, &scope), None);
        assert_eq!(
            first_refused_generator(&generator("k", "fib(n)"), &scope),
            None
        );
    }
}
