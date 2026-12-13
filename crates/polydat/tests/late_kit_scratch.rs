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
    CompiledSlotKit, NodeMeta, PolydatNode, Port, PortType, ScratchBuf, ScratchElem, Slot,
    SlotType, Value,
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

struct LatePadFactory;

static SIGS: &[FuncSig] = &[FuncSig::new(
    "late_pad",
    FuncCategory::Arithmetic,
    &[
        ParamSpec::wire("x"),
        ParamSpec::new("width", SlotType::ConstU64).with_example("4"),
    ],
)
.with_description("x zero-padded to width digits, keeping state for a wide width")
.with_output_port(PortType::Str)];

impl NodeFactory for LatePadFactory {
    fn signatures(&self) -> &[FuncSig] {
        SIGS
    }

    fn build(
        &self,
        _ctx: &BuildContext,
        _name: &str,
        _wires: &[WireRef],
        _wire_types: &[PortType],
        consts: &[ConstArg],
    ) -> Result<Box<dyn PolydatNode>, String> {
        let width = consts
            .first()
            .and_then(ConstArg::as_u64)
            .ok_or("width is a u64")?;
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
