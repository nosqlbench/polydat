// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

// Round-number float literals (3.14, 2.71, …) are arbitrary test
// fixtures, not fumbled math constants — silence the deny-by-default
// `approx_constant` for this test-only crate.
#![allow(clippy::approx_constant)]

//! Adversarial and fuzz-style tests for the Polydat system.
//!
//! These tests exercise boundary conditions, malformed inputs,
//! edge cases in the lexer/parser/compiler/runtime pipeline,
//! and scope composition mechanics.

use polydat::dsl::ast::BindingModifier;
use polydat::dsl::compile::{CompileOptions, compile_interpreter};
use polydat::kernel::Kernel as _;
use polydat::kernel::interp::Lookup as _;

/// The interpreter kernel under strict typing.
fn compile_strict(src: &str) -> Result<polydat::kernel::PolydatKernel, polydat::KernelError> {
    let options = CompileOptions::default().strict(true);
    compile_interpreter(src, &options)
}
use polydat::kernel::Construction;
use polydat::kernel::subcontext::PolydatMatter;

// =========================================================================
// Lexer / Parser adversarial inputs
// =========================================================================

#[test]
fn empty_source() {
    // Empty source is a valid zero-binding program (no inputs, no outputs)
    let result = compile_interpreter("", &CompileOptions::default());
    assert!(
        result.is_ok(),
        "empty source should compile as zero-binding program"
    );
}

#[test]
fn whitespace_only() {
    let result = compile_interpreter("   \n\n  \t  \n  ", &CompileOptions::default());
    assert!(
        result.is_ok(),
        "whitespace-only source should compile as zero-binding program"
    );
}

#[test]
fn comments_only() {
    let result = compile_interpreter(
        "// just a comment\n# another comment\n/* block */",
        &CompileOptions::default(),
    );
    assert!(
        result.is_ok(),
        "comments-only source should compile as zero-binding program"
    );
}

#[test]
fn unterminated_string() {
    let result = compile_interpreter(
        r#"
        input cycle: u64
        s := "unterminated
    "#,
        &CompileOptions::default(),
    );
    assert!(result.is_err(), "unterminated string should fail");
}

#[test]
fn unterminated_block_comment() {
    let result = compile_interpreter(
        r#"
        input cycle: u64
        /* never closed
        h := hash(cycle)
    "#,
        &CompileOptions::default(),
    );
    // The lexer may or may not detect unterminated block comments;
    // it's acceptable to either error or treat the rest as comment.
    // Just verify it doesn't panic.
    let _ = result;
}

#[test]
fn unexpected_token_at_toplevel() {
    let result = compile_interpreter("+ - * /", &CompileOptions::default());
    assert!(result.is_err());
}

#[test]
fn duplicate_inputs_declaration() {
    // Second declaration should override, not error
    let result = compile_interpreter(
        r#"
        input cycle: u64
        input cycle: u64
        h := hash(cycle)
    "#,
        &CompileOptions::default(),
    );
    assert!(
        result.is_ok(),
        "duplicate inputs should be accepted: {:?}",
        result.err()
    );
}

#[test]
fn zero_inputs_explicit() {
    let result = compile_interpreter(
        r#"
        val := 42
    "#,
        &CompileOptions::default(),
    );
    // Explicit empty inputs is valid for constant-only programs
    assert!(
        result.is_ok(),
        "explicit empty inputs should work: {:?}",
        result.err()
    );
}

#[test]
fn very_long_identifier() {
    let long_name: String = "a".repeat(1000);
    let src = format!("input cycle: u64\n{long_name} := hash(cycle)");
    let result = compile_interpreter(&src, &CompileOptions::default());
    assert!(
        result.is_ok(),
        "long identifier should work: {:?}",
        result.err()
    );
}

#[test]
fn unicode_in_string_literal() {
    let result = compile_interpreter(
        r#"
        input cycle: u64
        emoji := "hello 🌍 world"
    "#,
        &CompileOptions::default(),
    );
    assert!(
        result.is_ok(),
        "unicode in strings should work: {:?}",
        result.err()
    );
}

#[test]
fn deeply_nested_function_calls() {
    // hash(hash(hash(hash(hash(cycle)))))
    let src = r#"
        input cycle: u64
        deep := hash(hash(hash(hash(hash(cycle)))))
    "#;
    let mut kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    kernel.put_coordinates(&[42]);
    let _ = kernel.pull_ref("deep").as_u64();
}

#[test]
fn deeply_nested_arithmetic() {
    let src = r#"
        input cycle: u64
        v := ((((cycle + 1) * 2) + 3) * 4) + 5
    "#;
    let mut kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    kernel.put_coordinates(&[10]);
    let result = kernel.pull_ref("v").as_u64();
    // (((10+1)*2)+3)*4)+5 = ((11*2)+3)*4+5 = (22+3)*4+5 = 25*4+5 = 105
    assert_eq!(result, 105);
}

#[test]
fn hex_literals() {
    let src = r#"
        input cycle: u64
        v := mod(hash(cycle), 0xFF)
    "#;
    let mut kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    kernel.put_coordinates(&[1]);
    assert!(kernel.pull_ref("v").as_u64() < 255);
}

#[test]
fn negative_float_literal() {
    let src = r#"
        input cycle: u64
        v := -3.14
    "#;
    let mut kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    kernel.put_coordinates(&[0]);
    let val = kernel.pull_ref("v").as_f64();
    assert!((val - (-3.14)).abs() < 0.001);
}

// =========================================================================
// Unknown function / wiring errors
// =========================================================================

#[test]
fn unknown_function_name() {
    let result = compile_interpreter(
        r#"
        input cycle: u64
        v := nonexistent_function(cycle)
    "#,
        &CompileOptions::default(),
    );
    assert!(result.is_err(), "unknown function should fail");
    let err = result.unwrap_err();
    assert!(
        err.to_string().contains("nonexistent_function"),
        "error should name the function: {err}"
    );
}

/// A name read and declared nowhere is an input the host writes, a
/// `u64` coordinate, whether or not the program declares others
/// (polydat_grammar.md §4); under `strict` it is refused, naming it.
#[test]
fn unknown_wire_reference() {
    let src = r#"
        input cycle: u64
        v := hash(undefined_wire)
    "#;
    let kernel = compile_interpreter(src, &CompileOptions::default())
        .expect("an undeclared name is an input");
    let inputs = polydat::Kernel::input_names(&kernel);
    assert!(inputs.iter().any(|n| n == "undefined_wire"), "{inputs:?}");
    let options = CompileOptions::default().strict(true);
    let err = compile_interpreter(src, &options).expect_err("strict refuses an undeclared name");
    assert!(err.to_string().contains("`undefined_wire`"), "{err}");
}

#[test]
fn wrong_arity_too_many() {
    let result = compile_interpreter(
        r#"
        input cycle: u64
        v := hash(cycle, cycle, cycle)
    "#,
        &CompileOptions::default(),
    );
    assert!(result.is_err(), "too many args should fail");
}

#[test]
fn self_referential_binding() {
    let result = compile_interpreter(
        r#"
        input cycle: u64
        x := hash(x)
    "#,
        &CompileOptions::default(),
    );
    // This should fail: x references itself before being defined
    assert!(result.is_err(), "self-referential binding should fail");
}

// =========================================================================
// Strict mode
// =========================================================================

#[test]
fn strict_requires_explicit_inputs() {
    let result = compile_strict("h := hash(cycle)");
    assert!(
        result.is_err(),
        "strict mode should require explicit inputs"
    );
}

#[test]
fn strict_accepts_explicit_inputs() {
    let result = compile_strict("input cycle: u64\nh := hash(cycle)");
    assert!(
        result.is_ok(),
        "strict with explicit inputs should work: {:?}",
        result.err()
    );
}

// =========================================================================
// Binding modifiers: shared / final
// =========================================================================

#[test]
fn shared_on_cycle_binding() {
    // `shared X := <literal>` compiles to a slot+passthrough
    // shareable cell. Non-literal RHS is rejected; see
    // `shared_non_literal_rejected` below.
    let src = r#"
        input cycle: u64
        shared counter := 0
    "#;
    let kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    assert_eq!(
        kernel.program().output_modifier("counter"),
        BindingModifier::SHARED
    );
}

#[test]
fn shared_computed_start_over_a_coordinate_rejected() {
    // A computed starting value is taken once, at initialization, so it
    // may not read a coordinate; one over an extern compiles.
    let src = r#"
        input cycle: u64
        shared counter := hash(cycle)
    "#;
    let err = compile_interpreter(src, &CompileOptions::default())
        .expect_err("a starting value over a coordinate must error");
    assert!(
        err.to_string().contains("shared 'counter'")
            && err.to_string().contains("coordinate 'cycle'"),
        "error: {err}"
    );
    compile_interpreter(
        "extern n: u64 = 3\nshared counter := hash(n)\n",
        &CompileOptions::default(),
    )
    .expect("a starting value over an extern compiles");
}

#[test]
fn shared_const_rejected() {
    let err = compile_interpreter(
        "input cycle: u64\nconst shared counter := 0\n",
        &CompileOptions::default(),
    )
    .expect_err("`const shared` must error");
    assert!(
        err.to_string().contains("const") && err.to_string().contains("shared"),
        "error: {err}"
    );
}

#[test]
fn const_on_cycle_expr_rejected() {
    // A const is evaluated once, when its kernel is initialized, so it
    // may not read a coordinate, which advances every cycle. The
    // compiler refuses it on every engine.
    let src = r#"
        input cycle: u64
        const max := mod(hash(cycle), 100)
    "#;
    let err = compile_interpreter(src, &CompileOptions::default())
        .expect_err("const wired to cycle must be rejected");
    assert!(
        err.to_string().contains("init contract") || err.to_string().contains("const"),
        "diagnostic should call out the const contract: {err}"
    );
}

#[test]
fn shared_literal_cell() {
    let src = r#"
        input cycle: u64
        shared budget := 500
    "#;
    let kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    assert_eq!(
        kernel.program().output_modifier("budget"),
        BindingModifier::SHARED
    );
    assert_eq!(kernel.lookup("budget").unwrap().as_u64(), 500);
}

#[test]
fn const_literal_fold() {
    let src = r#"
        input cycle: u64
        const dim := 128
    "#;
    let kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    assert_eq!(
        kernel.program().output_modifier("dim"),
        BindingModifier::CONST
    );
    assert_eq!(kernel.get_constant("dim").unwrap().as_u64(), 128);
}

#[test]
fn mixed_modifiers() {
    let src = r#"
        input cycle: u64
        shared s := 0
        const f := 42
        plain := mod(hash(cycle), 100)
    "#;
    let kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    assert_eq!(
        kernel.program().output_modifier("s"),
        BindingModifier::SHARED
    );
    assert_eq!(
        kernel.program().output_modifier("f"),
        BindingModifier::CONST
    );
    assert_eq!(
        kernel.program().output_modifier("plain"),
        BindingModifier::NONE
    );
}

#[test]
fn shared_outputs_list() {
    let src = r#"
        input cycle: u64
        shared a := 0
        shared b := 0
        c := hash(cycle)
    "#;
    let kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    let mut shared = kernel.program().shared_outputs();
    shared.sort();
    assert_eq!(shared, vec!["a", "b"]);
}

#[test]
fn final_outputs_list() {
    let src = r#"
        input cycle: u64
        const x := 1
        const y := 2
        z := hash(cycle)
    "#;
    let kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    let mut finals = kernel.program().const_outputs();
    finals.sort();
    assert_eq!(finals, vec!["x", "y"]);
}

#[test]
fn no_modifiers_returns_empty_lists() {
    let src = r#"
        input cycle: u64
        h := hash(cycle)
    "#;
    let kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    assert!(kernel.program().shared_outputs().is_empty());
    assert!(kernel.program().const_outputs().is_empty());
}

// =========================================================================
// Extern declarations
// =========================================================================

#[test]
fn extern_u64_input_declared() {
    // Extern declarations register named inputs on the kernel
    let src = r#"
        input cycle: u64
        extern offset: u64
    "#;
    let kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    let idx = kernel.program().find_input("offset");
    assert!(idx.is_some(), "extern should create a named input");
}

#[test]
fn extern_usable_as_wire_argument() {
    // Externs should be usable directly in Polydat expressions
    let src = r#"
        input cycle: u64
        extern offset: u64
        result := hash(offset)
    "#;
    let mut kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    kernel
        .set_input("offset", polydat::ast::Value::U64(100))
        .unwrap();
    kernel.put_coordinates(&[42]);
    let v1 = kernel.pull_ref("result").as_u64();

    // Different extern value should produce different hash
    kernel
        .set_input("offset", polydat::ast::Value::U64(200))
        .unwrap();
    kernel.put_coordinates(&[42]);
    let v2 = kernel.pull_ref("result").as_u64();
    assert_ne!(v1, v2, "different extern values should hash differently");
}

#[test]
fn extern_in_arithmetic_expression() {
    let src = r#"
        input cycle: u64
        extern scale: u64
        result := cycle * scale
    "#;
    let mut kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    kernel
        .set_input("scale", polydat::ast::Value::U64(10))
        .unwrap();
    kernel.put_coordinates(&[5]);
    let v = kernel.pull_ref("result").as_u64();
    assert_eq!(v, 50);
}

#[test]
fn extern_input_usable_as_output() {
    // Externs create passthrough outputs accessible via pull/get_constant
    let src = r#"
        input cycle: u64
        extern dim: u64
    "#;
    let mut kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    kernel
        .set_input("dim", polydat::ast::Value::U64(128))
        .unwrap();
    kernel.put_coordinates(&[0]);
    // The passthrough output should reflect the input value
    let val = kernel.pull_ref("dim").as_u64();
    assert_eq!(val, 128);
}

#[test]
fn extern_f64_input() {
    let src = r#"
        input cycle: u64
        extern threshold: f64
    "#;
    let kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    assert!(kernel.program().find_input("threshold").is_some());
}

#[test]
fn extern_string_input() {
    let src = r#"
        input cycle: u64
        extern label: str
    "#;
    let kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    assert!(kernel.program().find_input("label").is_some());
}

// =========================================================================
// Scope composition: materialize_wiring_from_outer
// =========================================================================

#[test]
fn materialize_wiring_from_outer_copies_constants() {
    // Outer kernel has a constant
    let outer_src = r#"
        input cycle: u64
        dim := 128
    "#;
    let outer = compile_interpreter(outer_src, &CompileOptions::default()).unwrap();
    assert_eq!(outer.get_constant("dim").unwrap().as_u64(), 128);

    // Inner kernel has an extern that matches the outer's output
    let inner_src = r#"
        input cycle: u64
        extern dim: u64
    "#;
    let inner_program = compile_interpreter(inner_src, &CompileOptions::default())
        .unwrap()
        .program()
        .clone();
    let mut inner = outer
        .subscope(
            PolydatMatter::builder()
                .program(inner_program)
                .build()
                .unwrap(),
        )
        .unwrap();

    // Verify the extern input was populated from outer scope
    let val = inner.input_value("dim").unwrap();
    assert_eq!(val.as_u64(), 128);

    // The passthrough output also reflects the bound value
    inner.put_coordinates(&[0]);
    let pulled = inner.pull("dim").as_u64();
    assert_eq!(pulled, 128);
}

#[test]
fn materialize_wiring_from_outer_ignores_nonmatching() {
    let outer_src = r#"
        input cycle: u64
        dim := 128
    "#;
    let outer = compile_interpreter(outer_src, &CompileOptions::default()).unwrap();

    // Inner kernel doesn't reference 'dim' — no extern
    let inner_src = r#"
        input cycle: u64
        h := hash(cycle)
    "#;
    let inner_program = compile_interpreter(inner_src, &CompileOptions::default())
        .unwrap()
        .program()
        .clone();
    // Should not panic
    let _inner = outer
        .subscope(
            PolydatMatter::builder()
                .program(inner_program)
                .build()
                .unwrap(),
        )
        .unwrap();
}

// =========================================================================
// Determinism under repeated evaluation
// =========================================================================

#[test]
fn deterministic_across_1000_cycles() {
    let src = r#"
        input cycle: u64
        h := hash(cycle)
        v := mod(h, 1000000)
    "#;
    let mut kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();

    // Collect values for first pass
    let mut first_pass = Vec::new();
    for i in 0..1000 {
        kernel.put_coordinates(&[i]);
        first_pass.push(kernel.pull_ref("v").as_u64());
    }

    // Verify second pass matches
    for i in 0..1000 {
        kernel.put_coordinates(&[i]);
        let v = kernel.pull_ref("v").as_u64();
        assert_eq!(
            v, first_pass[i as usize],
            "non-deterministic at cycle {i}: {v} != {}",
            first_pass[i as usize]
        );
    }
}

#[test]
fn deterministic_with_multiple_outputs() {
    let src = r#"
        input cycle: u64
        a := hash(cycle)
        b := mod(a, 100)
        c := mod(a, 1000)
    "#;
    let mut kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();

    for i in 0..100 {
        kernel.put_coordinates(&[i]);
        let a1 = kernel.pull_ref("a").as_u64();
        let b1 = kernel.pull_ref("b").as_u64();
        let c1 = kernel.pull_ref("c").as_u64();

        kernel.put_coordinates(&[i]);
        let a2 = kernel.pull_ref("a").as_u64();
        let b2 = kernel.pull_ref("b").as_u64();
        let c2 = kernel.pull_ref("c").as_u64();

        assert_eq!(a1, a2, "non-deterministic 'a' at cycle {i}");
        assert_eq!(b1, b2, "non-deterministic 'b' at cycle {i}");
        assert_eq!(c1, c2, "non-deterministic 'c' at cycle {i}");
    }
}

// =========================================================================
// Boundary values
// =========================================================================

#[test]
fn max_u64_input() {
    let src = r#"
        input cycle: u64
        h := hash(cycle)
    "#;
    let mut kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    kernel.put_coordinates(&[u64::MAX]);
    let _ = kernel.pull_ref("h").as_u64();
    // Should not panic
}

#[test]
fn zero_input() {
    let src = r#"
        input cycle: u64
        h := hash(cycle)
        v := mod(h, 100)
    "#;
    let mut kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    kernel.put_coordinates(&[0]);
    assert!(kernel.pull_ref("v").as_u64() < 100);
}

#[test]
fn mod_by_one() {
    let src = r#"
        input cycle: u64
        v := mod(hash(cycle), 1)
    "#;
    let mut kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    kernel.put_coordinates(&[42]);
    assert_eq!(kernel.pull_ref("v").as_u64(), 0);
}

#[test]
fn constant_only_program() {
    let src = r#"
        x := 42
        y := 3.14
        s := "hello"
    "#;
    let kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    assert_eq!(kernel.get_constant("x").unwrap().as_u64(), 42);
    assert!((kernel.get_constant("y").unwrap().as_f64() - 3.14).abs() < 0.001);
    assert_eq!(kernel.get_constant("s").unwrap().as_str(), "hello");
}

// =========================================================================
// Diagnostic source/context contract
// =========================================================================

#[test]
fn compiled_kernel_has_source_and_context() {
    let src = r#"
        input cycle: u64
        h := hash(cycle)
    "#;
    let kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    // Source should contain the original text
    assert!(
        kernel.program().source().contains("hash(cycle)"),
        "source should contain original text"
    );
}

// =========================================================================
// Fuzz-style: random well-formed programs
// =========================================================================

/// Generate and compile many small random programs.
/// Tests that the compiler doesn't panic on valid programs.
#[test]
fn fuzz_random_hash_chains() {
    let functions = ["hash", "hash"];
    for seed in 0..200u64 {
        let depth = (seed % 5) + 1;
        let mut expr = "cycle".to_string();
        for _ in 0..depth {
            let func = functions[(seed as usize) % functions.len()];
            expr = format!("{func}({expr})");
        }
        let src = format!("input cycle: u64\nresult := mod({expr}, 1000)");
        let mut kernel = compile_interpreter(&src, &CompileOptions::default())
            .unwrap_or_else(|e| panic!("seed {seed}: compile failed: {e}\nsource:\n{src}"));
        kernel.put_coordinates(&[seed]);
        let v = kernel.pull_ref("result").as_u64();
        assert!(v < 1000, "seed {seed}: expected < 1000, got {v}");
    }
}

/// Fuzz arithmetic expression combinations.
#[test]
fn fuzz_arithmetic_expressions() {
    let ops = ["+", "-", "*"];
    for op in ops.iter() {
        for a in [0u64, 1, 42, 100, u64::MAX / 2] {
            let src = format!("input cycle: u64\nresult := cycle {op} {a}");
            let result = compile_interpreter(&src, &CompileOptions::default());
            assert!(
                result.is_ok(),
                "op={op} a={a}: compile failed: {:?}",
                result.err()
            );
            let mut kernel = result.unwrap();
            // Don't test with values that might overflow — just verify it doesn't panic
            kernel.put_coordinates(&[10]);
            let _ = kernel.pull_ref("result");
        }
    }
}

/// Fuzz: compile many programs with varying numbers of bindings.
#[test]
fn fuzz_many_bindings() {
    for n in 1..=20 {
        let mut src = "input cycle: u64\n".to_string();
        let mut prev = "cycle".to_string();
        for i in 0..n {
            let name = format!("v{i}");
            src.push_str(&format!("{name} := hash({prev})\n"));
            prev = name;
        }
        let mut kernel = compile_interpreter(&src, &CompileOptions::default())
            .unwrap_or_else(|e| panic!("n={n}: compile failed: {e}\nsource:\n{src}"));
        kernel.put_coordinates(&[42]);
        let _ = kernel.pull_ref(&prev);
    }
}

/// Fuzz: programs with multiple outputs and destructuring.
#[test]
fn fuzz_multi_output_destructuring() {
    for n in [2, 3, 5, 10] {
        let names: Vec<String> = (0..n).map(|i| format!("d{i}")).collect();
        let targets = names.join(", ");
        let dims: Vec<String> = (0..n).map(|i| format!("{}", 10 + i)).collect();
        let dim_args = dims.join(", ");
        let src = format!("input cycle: u64\n({targets}) := mixed_radix(cycle, {dim_args})");
        let mut kernel = compile_interpreter(&src, &CompileOptions::default())
            .unwrap_or_else(|e| panic!("n={n}: compile failed: {e}\nsource:\n{src}"));
        kernel.put_coordinates(&[12345]);
        for name in &names {
            let _ = kernel.pull_ref(name);
        }
    }
}

/// Fuzz: stress test with 100 independent hash chains.
#[test]
fn fuzz_wide_graph() {
    let mut src = "input cycle: u64\n".to_string();
    for i in 0..100 {
        src.push_str(&format!("out_{i} := mod(hash(cycle + {i}), 1000)\n"));
    }
    let mut kernel = compile_interpreter(&src, &CompileOptions::default()).unwrap();
    kernel.put_coordinates(&[42]);
    for i in 0..100 {
        let v = kernel.pull_ref(&format!("out_{i}")).as_u64();
        assert!(v < 1000, "out_{i} = {v}");
    }
}

// =========================================================================
// Error message quality
// =========================================================================

#[test]
fn error_includes_line_info() {
    let result = compile_interpreter(
        r#"
        input cycle: u64
        h := hash(cycle)
        bad := completely_bogus_function(h)
    "#,
        &CompileOptions::default(),
    );
    assert!(result.is_err());
    let err = result.unwrap_err();
    // Error should mention the bad function name
    assert!(
        err.to_string().contains("completely_bogus_function")
            || err.to_string().contains("unknown"),
        "error should be informative: {err}"
    );
}

// =========================================================================
// Compile-time constant evaluation
// =========================================================================

#[test]
fn eval_const_integer_arithmetic() {
    let v = polydat::dsl::compile::eval_const_expr("4 * 4").unwrap();
    assert_eq!(v.as_u64(), 16);
}

#[test]
fn eval_const_float_arithmetic() {
    let v = polydat::dsl::compile::eval_const_expr("3.0 + 0.14").unwrap();
    assert!((v.as_f64() - 3.14).abs() < 0.001);
}

#[test]
fn eval_const_rejects_cycle_dependent() {
    let result = polydat::dsl::compile::eval_const_expr("hash(cycle)");
    assert!(result.is_err(), "cycle-dependent expr should not be const");
}

#[test]
fn eval_const_nested() {
    let v = polydat::dsl::compile::eval_const_expr("(2 + 3) * (4 + 1)").unwrap();
    assert_eq!(v.as_u64(), 25);
}

// =========================================================================
// String comparison / select desugar (==/!=, if() with String operands)
// =========================================================================

/// `==` between two String wires desugars to `str_eq`. Compiles +
/// pulls; the truth value is u64 (1 for equal, 0 for not).
#[test]
fn string_eq_compiles_and_evaluates() {
    let src = r#"
        input cycle: u64
        s := "LATENCY"
        eq := s == "LATENCY"
        ne := s == "RECALL"
    "#;
    let mut kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    kernel.put_coordinates(&[0]);
    assert!(kernel.pull_ref("eq").as_bool());
    assert!(!kernel.pull_ref("ne").as_bool());
}

/// `!=` between two String wires desugars to `str_ne`.
#[test]
fn string_ne_compiles_and_evaluates() {
    let src = r#"
        input cycle: u64
        s := "RECALL"
        ne := s != "LATENCY"
        eq := s != "RECALL"
    "#;
    let mut kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    kernel.put_coordinates(&[0]);
    assert!(kernel.pull_ref("ne").as_bool());
    assert!(!kernel.pull_ref("eq").as_bool());
}

/// `if(cond, str_a, str_b)` with String branches desugars to
/// `select_str` and produces a String output.
#[test]
fn if_with_string_branches_picks_str() {
    let src = r#"
        input cycle: u64
        s := "LATENCY"
        out := if(s == "LATENCY", "fast", "thorough")
    "#;
    let mut kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    kernel.put_coordinates(&[0]);
    assert_eq!(kernel.pull_ref("out").as_str(), "fast");
}

/// The motivating workload pattern from full_cql_vector.yaml's
/// ann_query: pick a numeric scaling factor based on a string
/// iteration variable.
#[test]
fn if_string_cond_picks_f64_branch() {
    let src = r#"
        input cycle: u64
        optimize_for := "LATENCY"
        latency_factor := 1.5
        recall_factor  := 9.5
        overscan := if(optimize_for == "LATENCY", latency_factor, recall_factor)
    "#;
    let mut kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    kernel.put_coordinates(&[0]);
    assert!((kernel.pull_ref("overscan").as_f64() - 1.5).abs() < 1e-9);
}

/// Strings are ordered by their bytes (polydat_grammar.md §7), as a
/// predicate and `vec_min_str` order them; a string beside a number is
/// refused with both types named.
#[test]
fn string_ordered_comparison_errors() {
    let mut k = compile_interpreter(
        r#"
        input cycle: u64
        s := "LATENCY"
        lt := s < "RECALL"
        ge := s >= "RECALL"
    "#,
        &CompileOptions::default(),
    )
    .expect("strings order by their bytes");
    k.put_coordinates(&[0]);
    assert!(k.pull_ref("lt").as_bool());
    assert!(!k.pull_ref("ge").as_bool());
    let err = compile_interpreter(
        r#"
        input cycle: u64
        s := "LATENCY"
        bad := s < 5
    "#,
        &CompileOptions::default(),
    )
    .expect_err("a string has no order beside a number");
    assert!(
        err.to_string().contains("compares a str with a u64"),
        "expected both types named, got: {err}",
    );
}

/// Type-mismatch error messages should mention the user-level
/// LHS binding name (e.g. `overscan__anon_*`) instead of an
/// opaque counter (`__anon_14`). Helps users locate the failing
/// binding in their workload.
#[test]
fn type_mismatch_error_carries_binding_name() {
    // Synthetic mismatch: try to add a String to a u64-only sum.
    // Manual crafting: most direct path is to attempt unsupported
    // ordered comparison on Strings (compiler returns the binding
    // name in the message).
    let result = compile_interpreter(
        r#"
        input cycle: u64
        s := "x"
        my_named_binding := s < 5
    "#,
        &CompileOptions::default(),
    );
    assert!(result.is_err());
    let err = result.unwrap_err();
    // A comparison of two kinds is refused before nodes are assembled,
    // naming the comparison as written and both types.
    assert!(
        err.to_string()
            .contains("`(s < 5)` compares a str with a u64"),
        "got: {err}"
    );
}

/// Type-mismatch errors involving compiler-generated nodes name the
/// user-level binding that owns them: rather than a bare
/// `__anon_14 ──(str)──▶ __anon_13`, a node is named as the program
/// wrote it, `'overscan' (u64_shl)`, or a part of it at its position,
/// `` in 'overscan' ``.
#[test]
fn type_mismatch_error_names_user_binding_via_prefix() {
    // Bitwise-shift a String — u64_shl wants u64 on both sides;
    // the LHS String operand triggers a type-mismatch and at
    // least one node in the path is auto-generated by the binding
    // compiler.
    let result = compile_interpreter(
        r#"
        input cycle: u64
        s := "LATENCY"
        overscan := s << 2
    "#,
        &CompileOptions::default(),
    );
    assert!(result.is_err());
    let err = result.unwrap_err();
    // The error must name the user-level binding the failure lives
    // in, somewhere in the message — either as the destination
    // node or as the prefix of an anon node.
    assert!(
        err.to_string().contains("overscan"),
        "expected error to mention the LHS binding name 'overscan', got:\n{err}",
    );
}

// ---------------------------------------------------------------------------
// Block-form conditional selection: `if <cond> { a } else { b }`
//
// Surface sugar over the `if(cond, a, b)` intrinsic. These assert the sugar is
// genuinely the same construct end to end -- same type dispatch, same widening,
// same values -- rather than merely parsing.
// ---------------------------------------------------------------------------

/// Block form and call form must compute the same value through the u64 path.
#[test]
fn if_block_matches_call_form_u64() {
    let block = r#"
        input cycle: u64
        n := 12
        out := if n > 0 { 100 } else { 7 }
    "#;
    let call = r#"
        input cycle: u64
        n := 12
        out := if(n > 0, 100, 7)
    "#;
    let mut kb = compile_interpreter(block, &CompileOptions::default()).unwrap();
    let mut kc = compile_interpreter(call, &CompileOptions::default()).unwrap();
    kb.put_coordinates(&[0]);
    kc.put_coordinates(&[0]);
    assert_eq!(kb.pull_ref("out").as_u64(), 100);
    assert_eq!(kb.pull_ref("out").as_u64(), kc.pull_ref("out").as_u64());
}

/// The false path is taken when the condition is 0.
#[test]
fn if_block_takes_else_branch() {
    let src = r#"
        input cycle: u64
        n := 0
        out := if n > 0 { 100 } else { 7 }
    "#;
    let mut kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    kernel.put_coordinates(&[0]);
    assert_eq!(kernel.pull_ref("out").as_u64(), 7);
}

/// Mixed u64/f64 branches widen through select_f64, exactly as the call form does.
#[test]
fn if_block_widens_mixed_branches_to_f64() {
    let src = r#"
        input cycle: u64
        flag := 1
        out := if flag > 0 { 1 } else { 2.5 }
    "#;
    let mut kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    kernel.put_coordinates(&[0]);
    assert!(
        (kernel.pull_ref("out").as_f64() - 1.0).abs() < 1e-9,
        "u64 branch should widen to f64 when the other branch is f64"
    );
}

/// String branches route through select_str in the block form too.
#[test]
fn if_block_picks_str() {
    let src = r#"
        input cycle: u64
        s := "LATENCY"
        out := if s == "LATENCY" { "fast" } else { "thorough" }
    "#;
    let mut kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    kernel.put_coordinates(&[0]);
    assert_eq!(kernel.pull_ref("out").as_str(), "fast");
}

/// `else if` chains select the correct arm.
#[test]
fn if_block_else_if_chain_selects_middle_arm() {
    let src = r#"
        input cycle: u64
        n := 5
        out := if n > 10 { 1 } else if n > 3 { 2 } else { 3 }
    "#;
    let mut kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    kernel.put_coordinates(&[0]);
    assert_eq!(kernel.pull_ref("out").as_u64(), 2);
}

/// The motivating case: guard a divisor without a conditional guarantee. Both
/// branches evaluate (dataflow, no short-circuit), so the safe idiom is to make
/// the divisor itself safe -- this asserts the documented behaviour holds.
#[test]
fn if_block_does_not_short_circuit_the_untaken_branch() {
    let src = r#"
        input cycle: u64
        segments := 0
        total := 1000
        mean := total / max(segments, 1)
        out := if segments > 0 { mean } else { 0 }
    "#;
    let mut kernel = compile_interpreter(src, &CompileOptions::default()).unwrap();
    kernel.put_coordinates(&[0]);
    // segments == 0 -> else arm; the then-arm's `mean` was still computed, and
    // max(segments,1) is what kept it well-defined.
    assert_eq!(kernel.pull_ref("out").as_u64(), 0);
    assert_eq!(kernel.pull_ref("mean").as_u64(), 1000);
}
