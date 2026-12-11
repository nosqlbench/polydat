// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The examples in the crate's rustdoc, as tests. The crate does not
//! run doctests (`doctest = false`: the suite runs under nextest,
//! which has none), so each example that rustdoc shows is mirrored
//! here, in the same words, and a change to one is a change to both.

use polydat::dsl::CompileOptions;
/// `src/lib.rs`, "From DSL source".
use polydat::kernel::Kernel as _;

#[test]
fn from_dsl_source() {
    use polydat::dsl::compile;

    let mut kernel = compile(
        r#"
        input cycle: u64
        hashed := hash(cycle)
        user_id := mod(hashed, 1000000)
    "#,
        &CompileOptions::default(),
    )
    .unwrap();

    kernel.put_coordinates(&[42]);
    let user_id = kernel.pull("user_id").as_u64();
    assert!(user_id < 1_000_000);
}

/// `src/lib.rs`, "From the assembler API".
#[test]
fn from_the_assembler_api() {
    use polydat::compile::assembly::{PolydatAssembler, WireRef};
    use polydat::library::arithmetic::Mod;
    use polydat::library::hash::Hash;

    let mut asm = PolydatAssembler::new(vec!["cycle".into()]);
    asm.add_node(
        "hashed",
        Box::new(Hash::new()),
        vec![WireRef::input("cycle")],
    );
    asm.add_node(
        "user_id",
        Box::new(Mod::new(1_000_000)),
        vec![WireRef::node("hashed")],
    );
    asm.add_output("user_id", WireRef::node("user_id"));

    let mut kernel = asm.compile_interpreter().unwrap();
    kernel.put_coordinates(&[42]);
    assert!(kernel.pull_ref("user_id").as_u64() < 1_000_000);
}

/// `dsl::compile::eval_const_expr`, "Examples".
#[test]
fn eval_const_expr_examples() {
    use polydat::dsl::compile::eval_const_expr;
    let v = eval_const_expr("4 * 4").unwrap();
    assert_eq!(v.as_u64(), 16); // both int literals → u64_mul
    let v = eval_const_expr("4.0 * 4.0").unwrap();
    assert_eq!(v.as_f64(), 16.0); // both float literals → f64_mul
}

/// `kernel::Assigner`, through the facade's paths.
#[test]
fn assigner_example() {
    use polydat::ast::Value;
    use polydat::kernel::Assigner;

    let mut kernel = polydat::dsl::compile(
        r#"
        input cycle: u64
        input shard: u64
        extern region: str = "us-east"
        label := "{region}/{shard}"
        key   := "{label}/row-{cycle}"
    "#,
        &polydat::dsl::CompileOptions::default(),
    )
    .unwrap();
    let mut drive = Assigner::bind(kernel.as_mut(), &["cycle", "shard"], &[], &["region"])
        .unwrap()
        .reading(&["key"])
        .unwrap();
    drive.set_at(0, Value::Str("eu-west".into())).unwrap();
    let mut row: Vec<Value> = Vec::new();
    for cycle in 0..3u64 {
        drive.put(&[cycle, 7]);
        drive.pull_into(&mut row);
        assert_eq!(row[0].as_str(), format!("eu-west/7/row-{cycle}"));
    }
    drive.put_at(0, 9);
    assert_eq!(drive.pull_at(0).as_str(), "eu-west/7/row-9");
    assert_eq!(drive.kernel().pull("label").as_str(), "eu-west/7");
    let mut fork = drive.fork();
    fork.put_at(0, 10);
    assert_eq!(fork.pull_at(0).as_str(), "eu-west/7/row-10");
    assert_eq!(drive.pull_at(0).as_str(), "eu-west/7/row-9");
    assert!(Assigner::bind(kernel.as_mut(), &["region"], &[], &[]).is_err());
}

/// `kernel::Accessor`, through the facade's paths.
#[test]
fn accessor_example() {
    use polydat::ast::Value;
    use polydat::kernel::Accessor;

    let mut kernel = polydat::dsl::compile(
        r#"
        input cycle: u64
        input shard: u64
        label := "row-{cycle}"
        key   := "{shard}/{label}"
        other := "shard-{shard}"
    "#,
        &polydat::dsl::CompileOptions::default(),
    )
    .unwrap();
    let mut reads = Accessor::bind(kernel.as_mut(), &["key", "cycle", "label"]).unwrap();
    let mut row: Vec<Value> = Vec::new();
    for cycle in 0..3u64 {
        reads.kernel().put_coordinates(&[cycle, 7]);
        reads.pull_into(&mut row);
        assert_eq!(row[0].as_str(), format!("7/row-{cycle}"));
        assert_eq!(row[1].as_u64(), cycle);
        assert_eq!(row[2].as_str(), format!("row-{cycle}"));
    }
    // One output of the set, by its position in it.
    assert_eq!(reads.pull_at(1), row[1]);
    // The set on a fork, which owns its kernel: nothing resolved again.
    let mut fork = reads.fork();
    fork.kernel().put_coordinates(&[40, 7]);
    fork.pull_into(&mut row);
    assert_eq!(row[0].as_str(), "7/row-40");
    // Between reads the kernel is driven through the accessor.
    assert_eq!(reads.kernel().pull("other").as_str(), "shard-7");
    // A name the kernel does not bind is refused when the set is bound.
    assert!(Accessor::bind(kernel.as_mut(), &["nope"]).is_err());
}
