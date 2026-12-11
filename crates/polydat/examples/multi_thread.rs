// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Multi-threaded usage: one shared program, one kernel per thread.

fn main() {
    let kernel = polydat::dsl::compile(
        r#"
        input cycle: u64
        user_id := mod(hash(cycle), 1000000)
    "#,
        &polydat::dsl::CompileOptions::default(),
    )
    .expect("compile failed");

    // The program is immutable and shared via Arc.
    let program = kernel.into_program();
    let threads = 4;
    let cycles_per_thread = 1_000_000;

    let start = std::time::Instant::now();

    std::thread::scope(|s| {
        for tid in 0..threads {
            let program = program.clone();
            s.spawn(move || {
                // Each thread creates its own kernel over the program: no locks.
                let mut kernel = program.create_kernel();
                let base = tid as u64 * cycles_per_thread;
                for c in base..base + cycles_per_thread {
                    kernel.put_coordinates(&[c]);
                    kernel.pull("user_id");
                }
            });
        }
    });

    let elapsed = start.elapsed();
    let total = threads * cycles_per_thread as usize;
    let per_cycle = elapsed.as_nanos() as f64 / total as f64;
    println!("{total} cycles across {threads} threads in {elapsed:.2?} ({per_cycle:.1} ns/cycle)");
}
