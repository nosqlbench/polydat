// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A late node whose kit keeps scratch of another layout than the node
//! the program was typed with (engines.md §3.7): a host's node whose
//! closure keeps a state entry only for some values of its constant.
//! The step's own entries hold the by-reference output wherever the
//! node keeps it, so a fork's pairs name the fork's storage from its
//! first read, before any step runs again, on every engine.
//!
//! The factory is linked into the process's registry, so this file is a
//! test binary of its own.

use polydat::ast::{
    CompiledMembersKit, CompiledSlotKit, NodeMeta, PolydatNode, Port, PortType, ScratchBuf,
    ScratchElem, Slot, SlotType, Value,
};
use polydat::compile::assembly::WireRef;
use polydat::dsl::compile::{CompileOptions, compile};
use polydat::dsl::factories::NodeFactory;
use polydat::dsl::factory::{BuildContext, ConstArg};
use polydat::dsl::registry::{FactoryRegistration, FuncCategory, FuncSig, ParamSpec};
use polydat::{Engine, JitMode, Provenance};

/// `late_pad(x, width)`: `x` in decimal, zero-padded to `width` digits.
/// Its closure keeps a state entry before its text when `width` is over
/// 8, and only the text otherwise: the layout its constant chooses.
struct LatePad {
    meta: NodeMeta,
    width: usize,
}

impl LatePad {
    fn text(&self, x: u64) -> String {
        format!("{x:0width$}", width = self.width)
    }
}

impl PolydatNode for LatePad {
    fn meta(&self) -> &NodeMeta {
        &self.meta
    }

    fn eval(&self, inputs: &[Value], outputs: &mut [Value]) {
        outputs[0] = Value::Str(self.text(inputs[0].as_u64()).into());
    }

    fn compiled_slot(&self, _wire_types: &[PortType], _engine: Engine) -> Option<CompiledSlotKit> {
        let mut layout = Vec::new();
        if self.width > 8 {
            layout.push(ScratchElem::State);
        }
        layout.push(ScratchElem::Str);
        let width = self.width;
        Some(CompiledSlotKit::new(
            layout,
            move |inputs: &[u64], outputs: &mut [u64], scratch: &mut [ScratchBuf]| {
                let Some(ScratchBuf::Str(text)) = scratch.last_mut() else {
                    unreachable!("the text is the last entry");
                };
                text.clear();
                text.extend_from_slice(format!("{:0width$}", inputs[0]).as_bytes());
                let (ptr, len) = scratch[scratch.len() - 1].ptr_len();
                outputs[0] = ptr;
                outputs[1] = len;
            },
        ))
    }
}

/// `late_halves(x, width)`: the record `{text, half}` of `x` padded to
/// `width` digits and half of `x`, whose `half` alone is `None` for an
/// odd `x`. It may answer `None` on one output alone, which its slot kit
/// cannot say, so a compiled step runs its members kit; both keep a
/// state entry before the text when `width` is over 8, as
/// [`LatePad`]'s does.
struct LateHalves {
    meta: NodeMeta,
    width: usize,
}

impl LateHalves {
    fn layout(&self) -> Vec<ScratchElem> {
        let mut layout = Vec::new();
        if self.width > 8 {
            layout.push(ScratchElem::State);
        }
        layout.push(ScratchElem::Str);
        layout
    }

    /// The text into the last entry, its pair into the first two
    /// outputs, and the half into the third where `x` is even; `false`
    /// for an odd `x`.
    fn run(width: usize, inputs: &[u64], outputs: &mut [u64], scratch: &mut [ScratchBuf]) -> bool {
        let Some(ScratchBuf::Str(text)) = scratch.last_mut() else {
            unreachable!("the text is the last entry");
        };
        text.clear();
        text.extend_from_slice(format!("{:0width$}", inputs[0]).as_bytes());
        let (ptr, len) = scratch[scratch.len() - 1].ptr_len();
        outputs[0] = ptr;
        outputs[1] = len;
        let even = inputs[0].is_multiple_of(2);
        if even {
            outputs[2] = inputs[0] / 2;
        }
        even
    }
}

impl PolydatNode for LateHalves {
    fn meta(&self) -> &NodeMeta {
        &self.meta
    }

    fn eval(&self, inputs: &[Value], outputs: &mut [Value]) {
        let x = inputs[0].as_u64();
        outputs[0] = Value::Str(format!("{x:0width$}", width = self.width).into());
        outputs[1] = if x.is_multiple_of(2) {
            Value::U64(x / 2)
        } else {
            Value::None
        };
    }

    fn may_answer_none(&self) -> bool {
        true
    }

    fn compiled_slot(&self, _wire_types: &[PortType], _engine: Engine) -> Option<CompiledSlotKit> {
        let width = self.width;
        Some(CompiledSlotKit::new(
            self.layout(),
            move |inputs: &[u64], outputs: &mut [u64], scratch: &mut [ScratchBuf]| {
                assert!(
                    LateHalves::run(width, inputs, outputs, scratch),
                    "late_halves answered None on its half alone"
                );
            },
        ))
    }

    fn compiled_slot_members(
        &self,
        _wire_types: &[PortType],
        _engine: Engine,
    ) -> Option<CompiledMembersKit> {
        let width = self.width;
        Some(CompiledMembersKit::new(
            self.layout(),
            move |inputs: &[u64],
                  outputs: &mut [u64],
                  scratch: &mut [ScratchBuf],
                  none: &mut [bool]| {
                none[1] = !LateHalves::run(width, inputs, outputs, scratch);
            },
        ))
    }
}

/// The layout of [`LatePad`]'s kit for `width`, which [`LateOdd`] and
/// [`LateJoin`] keep too: a state entry before the text when `width` is
/// over 8.
fn padded_layout(width: usize) -> Vec<ScratchElem> {
    let mut layout = Vec::new();
    if width > 8 {
        layout.push(ScratchElem::State);
    }
    layout.push(ScratchElem::Str);
    layout
}

/// `text` into the last of `scratch`'s entries, and its pair into the
/// first two of `outputs`.
fn write_text(text: &str, outputs: &mut [u64], scratch: &mut [ScratchBuf]) {
    let Some(ScratchBuf::Str(bytes)) = scratch.last_mut() else {
        unreachable!("the text is the last entry");
    };
    bytes.clear();
    bytes.extend_from_slice(text.as_bytes());
    let (ptr, len) = scratch[scratch.len() - 1].ptr_len();
    outputs[0] = ptr;
    outputs[1] = len;
}

/// `late_odd(x, width)`: `x` zero-padded to `width` digits, `None` for
/// an odd `x`. Its kit says so ([`CompiledSlotKit::may_answer_none`]),
/// and keeps [`LatePad`]'s layout.
struct LateOdd {
    meta: NodeMeta,
    width: usize,
}

impl PolydatNode for LateOdd {
    fn meta(&self) -> &NodeMeta {
        &self.meta
    }

    fn eval(&self, inputs: &[Value], outputs: &mut [Value]) {
        let x = inputs[0].as_u64();
        outputs[0] = if x.is_multiple_of(2) {
            Value::Str(format!("{x:0width$}", width = self.width).into())
        } else {
            Value::None
        };
    }

    fn may_answer_none(&self) -> bool {
        true
    }

    fn compiled_slot(&self, _wire_types: &[PortType], _engine: Engine) -> Option<CompiledSlotKit> {
        let width = self.width;
        Some(CompiledSlotKit::may_answer_none(
            padded_layout(width),
            move |inputs: &[u64], outputs: &mut [u64], scratch: &mut [ScratchBuf]| -> bool {
                if !inputs[0].is_multiple_of(2) {
                    return false;
                }
                write_text(&format!("{:0width$}", inputs[0]), outputs, scratch);
                true
            },
        ))
    }
}

/// `late_join(a, b, c, width)`: the three zero-padded to `width` digits
/// and joined by `-`: a kit over three wires, which keeps [`LatePad`]'s
/// layout.
struct LateJoin {
    meta: NodeMeta,
    width: usize,
}

impl LateJoin {
    fn text(width: usize, a: u64, b: u64, c: u64) -> String {
        format!("{a:0width$}-{b:0width$}-{c:0width$}")
    }
}

impl PolydatNode for LateJoin {
    fn meta(&self) -> &NodeMeta {
        &self.meta
    }

    fn eval(&self, inputs: &[Value], outputs: &mut [Value]) {
        let [a, b, c] = [0, 1, 2].map(|i| inputs[i].as_u64());
        outputs[0] = Value::Str(LateJoin::text(self.width, a, b, c).into());
    }

    fn compiled_slot(&self, _wire_types: &[PortType], _engine: Engine) -> Option<CompiledSlotKit> {
        let width = self.width;
        Some(CompiledSlotKit::new(
            padded_layout(width),
            move |inputs: &[u64], outputs: &mut [u64], scratch: &mut [ScratchBuf]| {
                let text = LateJoin::text(width, inputs[0], inputs[1], inputs[2]);
                write_text(&text, outputs, scratch);
            },
        ))
    }
}

struct LatePadFactory;

static SIGS: &[FuncSig] = &[
    FuncSig::new(
        "late_pad",
        FuncCategory::Arithmetic,
        &[
            ParamSpec::wire("x"),
            ParamSpec::new("width", SlotType::ConstU64).with_example("4"),
        ],
    )
    .with_description("x zero-padded to width digits, keeping state for a wide width")
    .with_output_port(PortType::Str),
    FuncSig::new(
        "late_halves",
        FuncCategory::Arithmetic,
        &[
            ParamSpec::wire("x"),
            ParamSpec::new("width", SlotType::ConstU64).with_example("4"),
        ],
    )
    .with_description("x zero-padded to width digits, and half of x where x is even")
    .with_output_members(&[("text", PortType::Str), ("half", PortType::U64)]),
    FuncSig::new(
        "late_odd",
        FuncCategory::Arithmetic,
        &[
            ParamSpec::wire("x"),
            ParamSpec::new("width", SlotType::ConstU64).with_example("4"),
        ],
    )
    .with_description("x zero-padded to width digits, None for an odd x")
    .with_output_port(PortType::Str),
    FuncSig::new(
        "late_join",
        FuncCategory::Arithmetic,
        &[
            ParamSpec::wire("a"),
            ParamSpec::wire("b"),
            ParamSpec::wire("c"),
            ParamSpec::new("width", SlotType::ConstU64).with_example("4"),
        ],
    )
    .with_description("a, b and c zero-padded to width digits, joined by -")
    .with_output_port(PortType::Str),
];

impl NodeFactory for LatePadFactory {
    fn signatures(&self) -> &[FuncSig] {
        SIGS
    }

    fn build(
        &self,
        _ctx: &BuildContext,
        name: &str,
        _wires: &[WireRef],
        _wire_types: &[PortType],
        consts: &[ConstArg],
    ) -> Result<Box<dyn PolydatNode>, String> {
        let width = consts
            .first()
            .and_then(ConstArg::as_u64)
            .ok_or("width is a u64")?;
        let port = |name: &str| Slot::Wire(Port::new(name, PortType::U64));
        if name == "late_odd" {
            return Ok(Box::new(LateOdd {
                meta: NodeMeta {
                    name: "late_odd".into(),
                    ins: vec![port("x"), Slot::const_u64("width", width)],
                    outs: vec![Port::new("output", PortType::Str)],
                },
                width: width as usize,
            }));
        }
        if name == "late_join" {
            return Ok(Box::new(LateJoin {
                meta: NodeMeta {
                    name: "late_join".into(),
                    ins: vec![
                        port("a"),
                        port("b"),
                        port("c"),
                        Slot::const_u64("width", width),
                    ],
                    outs: vec![Port::new("output", PortType::Str)],
                },
                width: width as usize,
            }));
        }
        if name == "late_halves" {
            return Ok(Box::new(LateHalves {
                meta: NodeMeta {
                    name: "late_halves".into(),
                    ins: vec![
                        Slot::Wire(Port::new("x", PortType::U64)),
                        Slot::const_u64("width", width),
                    ],
                    outs: vec![
                        Port::new("text", PortType::Str),
                        Port::new("half", PortType::U64),
                    ],
                },
                width: width as usize,
            }));
        }
        Ok(Box::new(LatePad {
            meta: NodeMeta {
                name: "late_pad".into(),
                ins: vec![
                    Slot::Wire(Port::new("x", PortType::U64)),
                    Slot::const_u64("width", width),
                ],
                outs: vec![Port::new("output", PortType::Str)],
            },
            width: width as usize,
        }))
    }
}

static FACTORY: LatePadFactory = LatePadFactory;

polydat::inventory::submit! {
    FactoryRegistration { factory: &FACTORY }
}

fn every_engine() -> Vec<Engine> {
    let mut all = vec![
        Engine::Interpreter(JitMode::Off),
        Engine::Interpreter(JitMode::Auto),
    ];
    all.extend(
        [
            Provenance::Raw,
            Provenance::Push,
            Provenance::Pull,
            Provenance::PushPull,
        ]
        .iter()
        .map(|&p| Engine::Closures(p)),
    );
    if cfg!(feature = "jit") {
        all.extend(
            [Provenance::Raw, Provenance::Pull, Provenance::PushPull]
                .iter()
                .map(|&p| Engine::Native(p)),
        );
        all.push(Engine::PureNative(Provenance::Raw));
        all.push(Engine::PureNative(Provenance::PushPull));
    }
    all
}

/// A fork of a kernel whose late node keeps scratch of a layout of its
/// own (`width` 12, typed with 4) reads its own text first, before any
/// step runs again: the text the original wrote before the fork, not the
/// one the original writes after it, and still that text once the
/// original is gone.
#[test]
fn a_fork_reads_its_own_text_before_its_late_node_runs_again() {
    let source = "input cycle: u64\nextern width: u64 = 4\nconst w := width\n\
                  o := late_pad(cycle, w)\n";
    for engine in every_engine() {
        let program = compile(source, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"))
            .into_program();
        let mut kernel = program.clone().create_uninitialized();
        kernel
            .set_input("width", Value::U64(12))
            .expect("width is an extern");
        kernel.init().unwrap_or_else(|e| panic!("{engine}: {e}"));
        kernel.put_coordinates(&[1]);
        assert_eq!(
            kernel.pull("o"),
            Value::Str("000000000001".into()),
            "{engine}"
        );
        let mut fork = kernel.fork();
        kernel.put_coordinates(&[2]);
        assert_eq!(
            kernel.pull("o"),
            Value::Str("000000000002".into()),
            "{engine}"
        );
        assert_eq!(
            fork.pull("o"),
            Value::Str("000000000001".into()),
            "{engine}: the fork's first read"
        );
        drop(kernel);
        assert_eq!(
            fork.pull("o"),
            Value::Str("000000000001".into()),
            "{engine}: the fork after the original is gone"
        );
        fork.put_coordinates(&[3]);
        assert_eq!(
            fork.pull("o"),
            Value::Str("000000000003".into()),
            "{engine}"
        );
        // Initialized at the default, the layout the program was typed
        // with.
        let mut narrow = program.create_kernel();
        narrow.put_coordinates(&[7]);
        assert_eq!(narrow.pull("o"), Value::Str("0007".into()), "{engine}");
    }
}

/// Engines that keep a `None`: every one of [`every_engine`] but pure
/// native.
fn engines_with_none() -> Vec<Engine> {
    every_engine()
        .into_iter()
        .filter(|e| !matches!(e, Engine::PureNative(_)))
        .collect()
}

/// A late node that may answer `None` on one output alone runs its
/// members kit for the kernel's value, whether that kit keeps the
/// layout the program was typed with (`width` 4) or one of its own
/// (`width` 12): each output answers as the node does, the half `None`
/// for an odd position, on every engine that keeps a `None`, and a
/// fork reads its own text.
#[test]
fn a_late_members_kit_answers_each_output_for_the_kernels_value() {
    let source = "input cycle: u64\nextern width: u64 = 4\nconst w := width\n\
                  r := late_halves(cycle, w)\nt := r.text\nh := r.half\n";
    for engine in engines_with_none() {
        let program = compile(source, &CompileOptions::default().engine(engine))
            .unwrap_or_else(|e| panic!("{engine}: {e}"))
            .into_program();
        for width in [4u64, 12] {
            let mut kernel = program.clone().create_uninitialized();
            kernel
                .set_input("width", Value::U64(width))
                .expect("width is an extern");
            kernel.init().unwrap_or_else(|e| panic!("{engine}: {e}"));
            let padded =
                |x: u64| Value::Str(format!("{x:0w$}", w = width as usize).as_str().into());
            for x in [3u64, 4, 7, 10] {
                kernel.put_coordinates(&[x]);
                assert_eq!(
                    kernel.pull("t"),
                    padded(x),
                    "{engine}: width {width}, x {x}"
                );
                let half = if x.is_multiple_of(2) {
                    Value::U64(x / 2)
                } else {
                    Value::None
                };
                assert_eq!(kernel.pull("h"), half, "{engine}: width {width}, x {x}");
            }
            let mut fork = kernel.fork();
            kernel.put_coordinates(&[20]);
            assert_eq!(kernel.pull("h"), Value::U64(10), "{engine}");
            assert_eq!(
                fork.pull("t"),
                padded(10),
                "{engine}: the fork's first read"
            );
        }
    }
}

/// What a node answers for a width and a position.
type Answer = fn(usize, u64) -> Value;

/// A late node runs its own kit through the stand-in's, on every engine
/// and in every provenance mode, for each form the stand-in calls it in
/// (engines.md §3.7): a kit that says `None` (`late_odd`, on every
/// engine that keeps a `None`) and one over three wires (`late_join`),
/// each for a value whose kit keeps the layout the program was typed
/// with (`width` 4) and one that keeps its own (`width` 12). Each answer
/// is the node's own, and a fork reads its own text.
#[test]
fn a_late_kit_answers_as_its_node_in_each_form() {
    let odd = "input cycle: u64\nextern width: u64 = 4\nconst w := width\n\
               o := late_odd(cycle, w)\n";
    let join = "input cycle: u64\nextern width: u64 = 4\nconst w := width\n\
                o := late_join(cycle, cycle * 3, cycle + 7, w)\n";
    let cases: [(&str, Vec<Engine>, Answer); 2] = [
        (odd, engines_with_none(), |w, x| {
            if x.is_multiple_of(2) {
                Value::Str(format!("{x:0w$}").as_str().into())
            } else {
                Value::None
            }
        }),
        (join, every_engine(), |w, x| {
            Value::Str(LateJoin::text(w, x, x * 3, x + 7).as_str().into())
        }),
    ];
    for (source, engines, want) in cases {
        for engine in engines {
            let program = compile(source, &CompileOptions::default().engine(engine))
                .unwrap_or_else(|e| panic!("{engine}: {e}"))
                .into_program();
            for width in [4u64, 12] {
                let mut kernel = program.clone().create_uninitialized();
                kernel
                    .set_input("width", Value::U64(width))
                    .expect("width is an extern");
                kernel.init().unwrap_or_else(|e| panic!("{engine}: {e}"));
                let w = width as usize;
                for x in [3u64, 4, 7, 10] {
                    kernel.put_coordinates(&[x]);
                    assert_eq!(
                        kernel.pull("o"),
                        want(w, x),
                        "{engine}: width {width}, x {x}"
                    );
                }
                let mut fork = kernel.fork();
                kernel.put_coordinates(&[20]);
                assert_eq!(kernel.pull("o"), want(w, 20), "{engine}: width {width}");
                assert_eq!(
                    fork.pull("o"),
                    want(w, 10),
                    "{engine}: width {width}, the fork's first read"
                );
            }
        }
    }
}
