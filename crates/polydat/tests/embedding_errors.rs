// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! What class of [`EmbeddingError`] an embedded evaluation reports, and
//! what it says, read from where the failure happened rather than from
//! its message (expression_engine.md §6): text that does not parse is
//! `Parse`, a value the build could not compute is `BuildValue`, and a
//! call the compiler refuses is `Refused`. A comprehension source that
//! is an expression reports its expression's error the same way, with
//! no word of literal lists unless the text did not parse and has a
//! comma at its top level (comprehension_forms.md §3.1.1).

use polydat::ast::Value;
use polydat::dsl::compile::{CompileOptions, EmbeddingError, compile_interpreter, eval_const_expr};
use polydat::iteration::comprehension::{evaluate_spec, pre_evaluate_clause};

/// The reason `to_i64` gives for a value past `i64::MAX`, with the node
/// and its input, as the build reports it.
const TO_I64_REASON: &str = "to_i64: value 18446744073709551615 exceeds i64::MAX \
     (9223372036854775807)\n  ↳ in 'out' (to_i64) while evaluating (polydat)\n  ↳ inputs: \
     [[0]=u64 18446744073709551615]";

/// A kernel with nothing a source reads.
fn scope() -> polydat::kernel::PolydatKernel {
    compile_interpreter("const unrelated := 1\n", &CompileOptions::default()).expect("compiles")
}

/// The refusal of compiling `src`, whose traversal's source reads no
/// name and fails, so the build refuses it (comprehension_forms.md
/// §10.7.7).
fn build_failure(src: &str) -> String {
    match polydat::dsl::compile(src, &CompileOptions::default()) {
        Ok(_) => panic!("the build accepts a source that cannot be evaluated:\n{src}"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn a_constant_expression_still_evaluates() {
    assert_eq!(eval_const_expr("4 * 4"), Ok(Value::U64(16)));
}

/// A call whose value is computed at build and fails there is
/// `BuildValue`, naming the text and keeping the node's reason whole;
/// the text parsed, so it is not `Parse`.
#[test]
fn a_value_the_build_cannot_compute_is_a_build_value_error() {
    let err = eval_const_expr("to_i64(18446744073709551615)").unwrap_err();
    assert_eq!(
        err,
        EmbeddingError::BuildValue {
            source: "to_i64(18446744073709551615)".into(),
            message: TO_I64_REASON.into(),
        }
    );
    assert_eq!(
        err.to_string(),
        format!("'to_i64(18446744073709551615)' could not be computed at build: {TO_I64_REASON}")
    );
}

/// Text the parser refuses is `Parse`, and only that.
#[test]
fn text_that_does_not_parse_is_a_parse_error() {
    let err = eval_const_expr("1 +").unwrap_err();
    assert_eq!(
        err,
        EmbeddingError::Parse {
            source: "1 +".into(),
            message: "expected expression, got the end of the input at line 2, col 11".into(),
            position: None,
        }
    );
    assert_eq!(
        err.to_string(),
        "parse error in '1 +': expected expression, got the end of the input at line 2, col 11"
    );
}

/// A call that parses and that the compiler refuses, for its arguments
/// or for a constant its node refuses, is `Refused`, with the
/// compiler's message.
#[test]
fn a_call_the_compiler_refuses_is_refused() {
    let err = eval_const_expr("hash(1, 2, 3)").unwrap_err();
    assert_eq!(
        err,
        EmbeddingError::Refused {
            source: "hash(1, 2, 3)".into(),
            message: "line 2, col 8: `hash` takes 1 argument (`input`), and got 3".into(),
        }
    );
    assert_eq!(
        err.to_string(),
        "'hash(1, 2, 3)' is refused: line 2, col 8: `hash` takes 1 argument (`input`), and got 3"
    );
    let err = eval_const_expr("clamp(5, 10, 1)").unwrap_err();
    assert_eq!(
        err,
        EmbeddingError::Refused {
            source: "clamp(5, 10, 1)".into(),
            message: "bad constant clamp_u64: min (10) must be <= max (1)".into(),
        }
    );
}

/// A source that is an expression whose value the build cannot compute
/// reports that error, naming the expression with each operand's value
/// written in, and says nothing of literal lists: the bound program
/// (`{n}` an operand) classifies as the constant one does.
#[test]
fn a_source_whose_build_value_fails_reports_it_and_no_list_hint() {
    let kernel = compile_interpreter(
        "const n := 18446744073709551615\n",
        &CompileOptions::default(),
    )
    .expect("compiles");
    let err = evaluate_spec("to_i64({n})", &kernel).unwrap_err();
    assert_eq!(
        err,
        EmbeddingError::BuildValue {
            source: "to_i64(18446744073709551615)".into(),
            message: TO_I64_REASON.into(),
        }
    );
    let err = pre_evaluate_clause(
        "to_i64(18446744073709551615)",
        &scope(),
        &Default::default(),
        &Default::default(),
    )
    .unwrap_err();
    assert_eq!(
        err,
        format!(
            "for_each clause expression failed to evaluate: 'to_i64(18446744073709551615)' \
             could not be computed at build: {TO_I64_REASON}\nspec: to_i64(18446744073709551615)"
        )
    );
}

/// The same failure in a program's `for` clause reads as the
/// expression's error, under the clause, with no "parse error" and no
/// list hint, and the build reports it.
#[test]
fn a_for_clause_whose_build_value_fails_names_it() {
    let src = "input cycle: u64\nfor p in to_i64(18446744073709551615) {\n    v := u64_add(cycle, 1)\n}\n";
    let err = build_failure(src);
    assert_eq!(
        err,
        format!(
            "`for p in to_i64(18446744073709551615)` at line 2, col 1: for_each clause 'p in \
             to_i64(18446744073709551615)': 'to_i64(18446744073709551615)' could not be computed \
             at build: {TO_I64_REASON}"
        )
    );
}

/// Text that does not parse and has a comma at its top level is a list
/// its author may have meant, and its `Parse` error says what a literal
/// list holds; one with no such comma says only what did not parse.
#[test]
fn a_malformed_near_list_keeps_the_list_hint() {
    const HINT: &str = "If this was meant as a literal list (e.g. `1, 10, 100`), it should \
                        contain only literal values separated by commas; as an expression, it \
                        does not parse.";
    let err = evaluate_spec("1, 2 +", &scope()).unwrap_err();
    assert_eq!(
        err,
        EmbeddingError::Parse {
            source: "1, 2 +".into(),
            message: format!("unexpected token `,` at line 2, col 9\n{HINT}"),
            position: None,
        }
    );
    let err = pre_evaluate_clause("1, 2 +", &scope(), &Default::default(), &Default::default())
        .unwrap_err();
    assert_eq!(
        err,
        format!(
            "for_each clause expression failed to evaluate: parse error in '1, 2 +': unexpected \
             token `,` at line 2, col 9\n{HINT}\nspec: 1, 2 +"
        )
    );
    let err = evaluate_spec("1 +", &scope()).unwrap_err();
    assert_eq!(
        err,
        EmbeddingError::Parse {
            source: "1 +".into(),
            message: "expected expression, got the end of the input at line 2, col 11".into(),
            position: None,
        }
    );
}

#[cfg(feature = "vectordata")]
mod datasets {
    use super::*;

    /// The head and the node of a failed resolve of the dataset `nope`,
    /// apart from the catalog's own words between them.
    fn assert_missing_dataset(err: &EmbeddingError, source: &str, node: &str) {
        let EmbeddingError::BuildValue {
            source: got,
            message,
        } = err
        else {
            panic!("expected BuildValue, got {err:?}");
        };
        assert_eq!(got, source);
        assert!(
            message.starts_with("dataset_group_open: failed to resolve 'nope': "),
            "{message}"
        );
        assert!(message.contains("dataset 'nope' not found"), "{message}");
        assert!(
            message.ends_with(&format!(
                "\n  ↳ in {node} while evaluating (polydat)\n  ↳ inputs: [[0]=str \"nope\"]"
            )),
            "{message}"
        );
        assert_eq!(
            err.to_string(),
            format!("'{source}' could not be computed at build: {message}")
        );
    }

    /// A dataset that is not there is a value the build could not
    /// compute, not text that did not parse.
    #[test]
    fn a_missing_dataset_is_a_build_value_error() {
        let src = "dataset_group_open('nope')";
        let err = eval_const_expr(src).unwrap_err();
        assert_missing_dataset(&err, src, "'out' (dataset_group_open)");
        let src = "matching_profiles('nope', '')";
        let err = eval_const_expr(src).unwrap_err();
        assert_missing_dataset(&err, src, "a `dataset_group_open` with no declared output");
    }

    /// A comprehension source over a dataset that is not there reports
    /// the same error, with no list hint, and the build reports it.
    #[test]
    fn a_source_over_a_missing_dataset_reports_it_and_no_list_hint() {
        let src = "matching_profiles('nope', '')";
        let err = evaluate_spec(src, &scope()).unwrap_err();
        assert_missing_dataset(&err, src, "a `dataset_group_open` with no declared output");
        let program = "input cycle: u64\nfor p in matching_profiles('nope', '') {\n    v := u64_add(cycle, 1)\n}\n";
        let err = build_failure(program);
        let head = "`for p in matching_profiles('nope', '')` at line 2, col 1: for_each clause \
                    'p in matching_profiles('nope', '')': 'matching_profiles('nope', '')' could \
                    not be computed at build: dataset_group_open: failed to resolve 'nope': ";
        assert!(err.starts_with(head), "{err}");
        assert!(!err.contains("parse error"), "{err}");
        assert!(!err.contains("literal list"), "{err}");
    }
}
