// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The nodes that inspect `Value` variants at P1 (`printf`, the JSON
//! constructors, `to_json`, `json_text`, the tile nodes) agree with the
//! interpreter on every engine tier, whatever the types of their wires.
//!
//! Their string and JSON ports are `Ref2` values (jit_boundary.md,
//! axioms S1–S10), which the native tier carries through slot calls of
//! the nodes' kits (compiled_handles.md §6), so these nodes join the
//! native segments and cones; `REF_NATIVE` names the fusion assertions
//! that rest on it.

#![cfg(feature = "jit")]

use polydat::JitMode;
use polydat::ast::Value;
use polydat::dsl::compile::{CompileOptions, compile_to_assembler};
use polydat::kernel::Kernel as _;
use polydat::kernel::PolydatKernel;

/// Whether the native tier lowers steps with reference-pair ports.
const REF_NATIVE: bool = true;

fn kernel(src: &str, mode: JitMode) -> PolydatKernel {
    let mut asm = compile_to_assembler(src, &CompileOptions::default())
        .unwrap_or_else(|e| panic!("{e}\n{src}"));
    asm.set_jit_mode(mode);
    asm.compile_interpreter()
        .unwrap_or_else(|e| panic!("{e}\n{src}"))
}

fn cones(k: &PolydatKernel) -> Vec<String> {
    let p = k.program();
    (0..p.node_count())
        .map(|i| p.node_meta(i).name.clone())
        .filter(|n| n.starts_with("jit_cone["))
        .collect()
}

/// True when a node of this name still stands in the program on its
/// own, that is, was not taken into a cone.
fn standalone(k: &PolydatKernel, name: &str) -> bool {
    let p = k.program();
    (0..p.node_count()).any(|i| p.node_meta(i).name == name)
}

/// P1 and the fused kernel agree on every output over `cycles`; every
/// name in `fused` sits inside a cone and every name in `not_fused`
/// does not.
fn agree(
    src: &str,
    outputs: &[&str],
    cycles: u64,
    fused: &[&str],
    not_fused: &[&str],
) -> PolydatKernel {
    let mut p1 = kernel(src, JitMode::Off);
    let mut p3 = kernel(src, JitMode::Force);
    let names = cones(&p3);
    for member in fused {
        assert!(
            !REF_NATIVE || !standalone(&p3, member),
            "`{member}` was not fused; cones: {names:?}\n{src}"
        );
    }
    for member in not_fused {
        assert!(
            standalone(&p3, member),
            "`{member}` was fused; cones: {names:?}\n{src}"
        );
    }
    for c in 0..cycles {
        p1.put_coordinates(&[c]);
        p3.put_coordinates(&[c]);
        for out in outputs {
            let a = p1.pull_ref(out).clone();
            let b = p3.pull_ref(out).clone();
            assert_eq!(
                a.port_type(),
                b.port_type(),
                "{out} at cycle {c}: type\n{src}"
            );
            assert_eq!(
                a.to_display_string(),
                b.to_display_string(),
                "{out} at cycle {c}\n{src}"
            );
        }
    }
    p3
}

/// P1 and pure native, both provenance modes, agree on every output
/// over `cycles`, through the `Kernel` trait: each node, the tile render
/// included, runs as a slot call inside the one native function.
fn pure_agrees(src: &str, outputs: &[&str], cycles: u64) {
    use polydat::{Engine, Kernel, Provenance};
    let mut p1 = kernel(src, JitMode::Off);
    for mode in [Provenance::PushPull, Provenance::Raw] {
        let engine = Engine::PureNative(mode);
        let mut pure = polydat::dsl::compile::compile(
            src,
            &polydat::dsl::compile::CompileOptions::default().engine(engine),
        )
        .unwrap_or_else(|e| panic!("{engine}: {e}\n{src}"));
        for c in 0..cycles {
            p1.put_coordinates(&[c]);
            pure.put_coordinates(&[c]);
            for out in outputs {
                assert_eq!(
                    Kernel::pull(pure.as_mut(), out).to_display_string(),
                    p1.pull_ref(out).to_display_string(),
                    "{engine}: {out} at cycle {c}\n{src}"
                );
            }
        }
    }
}

const WIRES: &str = "input cycle: u64\nh := hash(cycle)\nf := to_f64(h) / 7.0\nb := u64_gt(h, 5)\ns := __u64_to_string(h)\n";

#[test]
fn printf_lowers_with_its_wire_types_and_every_spec_agrees() {
    let src = format!(
        "{WIRES}out := printf(\"id={{:05}} hex={{:x}} HEX={{:X}} bin={{:b}} oct={{:o}} f={{:.3}} f2={{}} b={{}} s={{:>24}}|{{}} w={{:8}} lit={{{{}}}}\", cycle, h, h, h, h, f, f, b, s, h, cycle)\n"
    );
    agree(&src, &["out"], 8, &["printf"], &[]);
}

#[test]
fn printf_on_a_produced_string_reads_its_pair_inside_the_cone() {
    // `str_concat` over a u64 wire lowers with that wire type, and
    // its Str output reaches `printf` as the pair into its own scratch
    // entry, inside one cone.
    let src = "input cycle: u64\nh := hash(cycle)\nc := str_concat(h, \"-x\")\nout := printf(\"[{:>30}]\", c)\n";
    agree(src, &["out"], 5, &["printf", "str_concat"], &[]);
}

#[test]
fn a_string_from_an_interpreted_node_enters_a_cone_as_a_boundary_input() {
    // `default_or` tolerates a `None` input and reads a kernel input
    // here, so it may not sit inside a cone (engines.md §3.3) and stays
    // interpreted; the string it produces enters the printf cone
    // borrowed into its pair for the call.
    let src = "input cycle: u64\nextern label: str = \"abc\"\nh := hash(cycle)\nc := default_or(label, \"x\")\nout := printf(\"[{:>30}] {}\", c, h)\n";
    agree(src, &["out"], 5, &["printf"], &["default_or"]);
}

#[test]
fn json_constructors_lower_and_agree() {
    let src = format!("{WIRES}arr := json_array(h, f, b, s, cycle)\ntxt := json_to_str(arr)\n");
    agree(
        &src,
        &["arr", "txt"],
        6,
        &["json_array", "json_to_str"],
        &[],
    );
    // `json_with` lowers as a slot call of its kit, so its Json
    // outputs reach `json_object` inside the cone as pairs into its
    // own scratch entries.
    let src = format!(
        "{WIRES}obj := json_object(json_with(\"id\", h), json_with(\"name\", s), json_with(\"ok\", b))\nt := json_to_str(obj)\n"
    );
    let mut p3 = agree(&src, &["obj", "t"], 6, &["json_object", "json_with"], &[]);
    p3.put_coordinates(&[3]);
    let obj = p3.pull_ref("obj").clone();
    assert!(matches!(obj, Value::Json(_)));
    assert!(obj.to_display_string().contains("\"name\""));
}

#[test]
fn value_port_nodes_join_a_cone_only_behind_a_member() {
    // `to_json` and `json_text` take a polymorphic `Value` and tolerate
    // None. Fed by a member (`hash`), no None can reach them and they
    // fuse; fed by an extern, which may hold none, they stay on P1
    // (engines.md §3.3) and agree.
    let src = "input cycle: u64\nj := to_json(hash(cycle))\nt := json_text(j)\n";
    agree(src, &["j", "t"], 6, &["to_json", "json_text"], &[]);
    let src =
        "input cycle: u64\nextern e: u64 = 4\nj := to_json(e + cycle)\nk := default_or(e, cycle)\n";
    agree(src, &["j", "k"], 4, &["to_json"], &["default_or"]);
    let src = "input cycle: u64\nj := to_json(__u64_to_string(hash(cycle)))\n";
    agree(src, &["j"], 4, &["to_json"], &[]);
}

#[test]
fn value_port_nodes_agree_on_the_hybrid_kernel() {
    let src = "input cycle: u64\nh := hash(cycle)\nj := to_json(h)\nt := json_text(j)\ns := printf(\"{}/{:x}\", h, h)\n";
    let mut k = compile_to_assembler(src, &CompileOptions::default())
        .unwrap()
        .compile_slots(polydat::Engine::Native(polydat::Provenance::PushPull))
        .expect("hybrid");
    let mut p1 = kernel(src, JitMode::Off);
    for c in 0..20u64 {
        k.eval_coords(&[c]);
        p1.put_coordinates(&[c]);
        assert_eq!(
            k.output_value("j").to_display_string(),
            p1.pull_ref("j").to_display_string()
        );
        assert_eq!(
            k.output_value("t").to_display_string(),
            p1.pull_ref("t").to_display_string()
        );
        assert_eq!(k.output_value("s").as_str(), p1.pull_ref("s").as_str());
    }
}

#[test]
fn tiles_without_projections_render_natively_and_agree() {
    let json = format!(
        "{WIRES}tile d : json := {{\"n\": ${{h}}, \"f\": ${{f | .2}}, \"s\": ${{s}}, \"t\": ${{b}}, \"in\": \"x-${{h}}-${{s}}\", \"hex\": ${{h | x}}}}\n"
    );
    agree(&json, &["d"], 6, &["tile_render"], &[]);
    pure_agrees(&json, &["d"], 6);
    let csv = format!(
        "{WIRES}c := \"x,y\"\ntile r : csv := \"${{h}},${{f | .1}},${{s}},${{c}},${{b: bool}}\"\n"
    );
    agree(&csv, &["r"], 6, &["tile_render"], &[]);
    pure_agrees(&csv, &["r"], 6);
    let text = format!(
        "{WIRES}tile t : text := \"hello ${{s}} #${{h | 06}} @if b {{yes}} @else {{no}}\"\n"
    );
    agree(&text, &["t"], 6, &["tile_render"], &[]);
    pure_agrees(&text, &["t"], 6);
}

#[test]
fn a_hole_that_names_a_kernel_input_still_renders_natively() {
    // A hole naming a kernel input reads it through the input
    // passthrough, a node of the graph, so the render node (which
    // tolerates None and so may not sit on a cone boundary) still
    // fuses with the hash beside it.
    let src = "input cycle: u64\ntile d : json := {\"c\": ${cycle}, \"h\": ${hash(cycle)}}\n";
    let p3 = agree(src, &["d"], 5, &["tile_render"], &[]);
    let n = cones(&p3).len();
    assert!(n >= 1, "{:?}", cones(&p3));
    pure_agrees(src, &["d"], 5);
}

#[test]
fn a_tile_with_a_projection_renders_natively_and_agrees() {
    // The tile depends on `cycle` so it is per-cycle work rather than a
    // constant the fold passes take. The projection re-runs its body
    // program per tuple through nested kernels inside the helper.
    let src =
        "input cycle: u64\ntile t : text := \"${cycle}: @for k in 1..4 sep \\\",\\\" {${k}}\"\n";
    agree(src, &["t"], 3, &["tile_render"], &[]);
    pure_agrees(src, &["t"], 3);
}

/// A projection body with its own fusable work: the body program's
/// cone evaluates inside the render, in a body kernel the rendering
/// state owns, and the render agrees with the interpreter.
#[test]
fn a_projection_body_with_cones_renders_inside_a_render() {
    let src = "input cycle: u64\nh := hash(cycle)\ns := __u64_to_string(h)\ntile t : json := {\"h\": ${h}, \"xs\": [@for k in 1..4 sep \",\" { {\"k\": ${k}, \"hk\": ${hash(k)}, \"s\": ${__u64_to_string(hash(k))}, \"outer\": ${s}} }]}\n";
    let mut p3 = agree(src, &["t"], 5, &["tile_render"], &[]);
    p3.put_coordinates(&[2]);
    let text = p3.pull_ref("t").to_display_string();
    assert!(text.contains("\"hk\":"), "{text}");
    pure_agrees(src, &["t"], 5);
}

/// The same tile on the hybrid kernel: the render node runs as a
/// closure step beside the native ones, and its body kernels are the
/// step's own.
#[test]
fn a_projection_tile_renders_on_the_hybrid_kernel() {
    let src = "input cycle: u64\nh := hash(cycle)\ntile t : text := \"${h}: @for k in 1..3 sep \\\"-\\\" {${hash(k)}}\"\n";
    let mut k = compile_to_assembler(src, &CompileOptions::default())
        .unwrap()
        .compile_slots(polydat::Engine::Native(polydat::Provenance::PushPull))
        .expect("hybrid");
    let mut p1 = kernel(src, JitMode::Off);
    for c in 0..6u64 {
        k.eval_coords(&[c]);
        p1.put_coordinates(&[c]);
        assert_eq!(k.output_value("t").as_str(), p1.pull_ref("t").as_str());
    }
}

/// A pure native kernel carries a reference output: the producing
/// node runs as a slot call inside the one native function, its pair
/// names the state's own scratch, and the typed read copies it out.
#[test]
fn a_pure_native_kernel_carries_a_reference_output() {
    let src = "input cycle: u64\nh := hash(cycle)\ns := __u64_to_string(h)\n";
    let mut pure = compile_to_assembler(src, &CompileOptions::default())
        .unwrap()
        .compile_slots(polydat::Engine::PureNative(polydat::Provenance::PushPull))
        .expect("a string output runs as a slot call in native code");
    let mut p1 = kernel(src, JitMode::Off);
    for c in [3u64, 4, 4, 5] {
        pure.eval_coords(&[c]);
        p1.put_coordinates(&[c]);
        assert_eq!(pure.output_value("s").as_str(), p1.pull_ref("s").as_str());
    }
}

/// A hybrid kernel's string output is owned by its step: it stands
/// until the step's input is written, every typed read copies it out,
/// and the raw reader refuses the slot (axiom S2).
#[test]
fn a_hybrid_kernels_string_output_is_owned_by_its_step() {
    let src = "input cycle: u64\nh := hash(cycle)\ns := __u64_to_string(h)\nn := __str_to_u64(s)\n";
    let mut hy = compile_to_assembler(src, &CompileOptions::default())
        .unwrap()
        .compile_slots(polydat::Engine::Native(polydat::Provenance::PushPull))
        .expect("hybrid");
    let mut p1 = kernel(src, JitMode::Off);
    let want: Vec<u64> = (1..500u64)
        .map(|c| {
            p1.put_coordinates(&[c]);
            p1.pull_ref("n").as_u64()
        })
        .collect();
    let mut kept = None;
    for c in 1..500u64 {
        let mut n = polydat::SlotReader::bind(hy.as_mut(), &["n"]).unwrap();
        n.eval_coords(&[c]);
        assert_eq!(n.word_at(0), want[(c - 1) as usize]);
        let s = hy.output_value("s");
        assert_eq!(s.as_str(), want[(c - 1) as usize].to_string());
        if c == 100 {
            kept = Some(s);
        }
    }
    assert_eq!(
        kept.expect("read at 100").as_str(),
        want[99].to_string(),
        "a value read earlier is the reader's own"
    );
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| hy.output_word("s"))).is_err()
    );
}
