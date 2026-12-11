// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Cross-engine semantic gate for the graph used by `engine_ladder` benchmark.

use polydat::JitMode;
use polydat::SlotReader;
use polydat::dsl::compile::{CompileOptions, compile_to_assembler};
use polydat::kernel::Accessor;

const GRAPH: &str = include_str!("../examples/engine_ladder.polydat");
const OUTPUTS: [&str; 4] = ["account_id", "shard", "payload_class", "event_token"];

#[test]
fn engine_ladder_has_identical_results_at_each_level() {
    let mut p1_asm =
        compile_to_assembler(GRAPH, &CompileOptions::default()).expect("assemble P1 graph");
    p1_asm.set_jit_mode(JitMode::Off);
    let mut p1 = p1_asm.compile_interpreter().expect("compile P1 graph");
    let mut p1 =
        Accessor::bind(&mut p1 as &mut dyn polydat::Kernel, &OUTPUTS).expect("resolve P1 output");

    let mut p2 = match compile_to_assembler(GRAPH, &CompileOptions::default())
        .expect("assemble P2 graph")
        .compile_slots(polydat::Engine::Closures(polydat::Provenance::Raw))
    {
        Ok(kernel) => kernel,
        Err(_) => panic!("engine-ladder graph must be entirely P2-compatible"),
    };
    let mut p2 = SlotReader::bind(p2.as_mut(), &OUTPUTS).expect("resolve P2 output");

    #[cfg(feature = "jit")]
    let mut p3 = compile_to_assembler(GRAPH, &CompileOptions::default())
        .expect("assemble P3 graph")
        .compile_slots(polydat::Engine::Native(polydat::Provenance::Raw))
        .expect("engine-ladder graph must be entirely P3-compatible");
    #[cfg(feature = "jit")]
    let mut p3 = SlotReader::bind(p3.as_mut(), &OUTPUTS).expect("resolve P3 output");
    #[cfg(feature = "jit")]
    let mut pure = compile_to_assembler(GRAPH, &CompileOptions::default())
        .expect("assemble pure native graph")
        .compile_slots(polydat::Engine::PureNative(polydat::Provenance::Raw))
        .expect("engine-ladder graph must lower entirely to native code");
    #[cfg(feature = "jit")]
    let mut pure = SlotReader::bind(pure.as_mut(), &OUTPUTS).expect("resolve pure native output");

    let cases = [
        [0, 0, 0],
        [1, 0x5445_4e41_4e54, 0x4f50_4552_4154_494f],
        [42, 7, 11],
        [1_000_000, u32::MAX as u64, 17],
        [u64::MAX, u64::MAX - 1, u64::MAX - 2],
    ];

    for inputs in cases {
        p1.kernel().put_coordinates(&inputs);
        let p1_values: [u64; 4] = std::array::from_fn(|position| p1.pull_at(position).as_u64());

        p2.eval_coords(&inputs);
        let p2_values: [u64; 4] = std::array::from_fn(|position| p2.word_at(position));
        assert_eq!(p2_values, p1_values, "P2 differs for inputs {inputs:?}");

        #[cfg(feature = "jit")]
        {
            p3.eval_coords(&inputs);
            let p3_values: [u64; 4] = std::array::from_fn(|position| p3.word_at(position));
            assert_eq!(p3_values, p1_values, "P3 differs for inputs {inputs:?}");
            pure.eval_coords(&inputs);
            let pure_values: [u64; 4] = std::array::from_fn(|position| pure.word_at(position));
            assert_eq!(
                pure_values, p1_values,
                "pure native code differs for inputs {inputs:?}"
            );
        }

        assert!(p1_values[0] < 10_000_000, "account_id bound");
        assert!(p1_values[1] < 64, "shard bound");
        assert!(p1_values[2] < 8, "payload_class bound");
    }
}
