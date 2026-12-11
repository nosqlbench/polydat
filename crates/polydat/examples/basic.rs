// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Basic usage: compile a Polydat kernel from DSL source and pull values.

fn main() {
    let mut kernel = polydat::dsl::compile(
        r#"
        input cycle: u64
        hashed := hash(cycle)
        user_id := mod(hashed, 1000000)
        bucket := mod(hashed, 64)
    "#,
        &polydat::dsl::CompileOptions::default(),
    )
    .expect("compile failed");

    println!("cycle  user_id  bucket");
    println!("-----  -------  ------");
    for cycle in 0..10 {
        kernel.put_coordinates(&[cycle]);
        let uid = kernel.pull("user_id").as_u64();
        let bucket = kernel.pull("bucket").as_u64();
        println!("{cycle:>5}  {uid:>7}  {bucket:>6}");
    }
}
