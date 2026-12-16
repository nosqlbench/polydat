// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A compiled build's compile-constant fold (engines.md §3.1).
//!
//! Every engine folds a compile-constant node through its node's
//! `eval`, once per source, and keeps the values as typed `Value`s,
//! `None` included. The interpreter does so in its own fold
//! (`PolydatProgram::fold_init_constants`). The three compiled engines
//! fold over one layout, a buffer of slots, a scratch arena and the
//! table of which scratch entry backs which by-reference output, so one
//! type, [`FoldSites`], does it for all three:
//!
//! - **fold**: each compile-constant node, in graph order, takes the
//!   values its source's [`FoldRecord`](crate::kernel::FoldRecord)
//!   holds for it, or, when the record holds none, is evaluated through
//!   its `eval` over the values of the constant nodes it reads, by the
//!   kernel's `None` rule (none_semantics.md Rule 1), and its values are
//!   written to the record. A node's compiled form, its closure or its
//!   kit, is never run for a constant, so a node whose compiled form
//!   disagreed with its `eval` would still fold to the same value on
//!   every engine.
//! - **seed**: each output value is written the way a step would have
//!   written it: a carrier as its slot bits, a 128-bit value as its two
//!   limbs, and a by-reference value into a scratch entry this
//!   program's state owns (axiom S3 of compiled_handles.md), the
//!   output's own entry or, for an output no entry backs, one added to
//!   the arena for it, with the entry's pair published in the slots. A
//!   `None` writes nothing, and the caller is told its slots: the
//!   closure tier and native set their `None` mask, and pure native,
//!   which keeps none, refuses the program when a step that runs or the
//!   host reads one.
//!
//! A folded step is current for good in every kernel of the program,
//! so no build of the source runs a constant step, and a constant side
//! channel fires once per source on every engine, whatever its value.

use std::sync::Arc;

use crate::ast::{PolydatNode, PortType, ScratchBuf, SlotColor, SlotShape, Value};
use crate::kernel::{FoldKey, FoldRecord, WireSource};

/// One compile-constant node of a compiled build.
struct FoldSite {
    /// Its name in the source's record, where the source keeps one.
    key: Option<FoldKey>,
    /// The first slot and declared type of each output port.
    ports: Vec<(usize, PortType)>,
    /// Where each of its inputs comes from: a constant node's output.
    wiring: Vec<WireSource>,
    /// Its output values, in port order, once folded.
    values: Option<Arc<[Value]>>,
}

/// The compile-constant nodes of one compiled build, the record of the
/// source it is built from, and, once [`FoldSites::fold`] has run, the
/// value of every output of every one of them.
#[derive(Default)]
pub(crate) struct FoldSites {
    /// The source's record, when it keeps values (a `for` body, a scope
    /// module, a projection body); `None` for a source built once.
    record: Option<Arc<FoldRecord>>,
    /// Per node of the resolved graph; `None` for a node that is not
    /// compile-constant.
    sites: Vec<Option<FoldSite>>,
}

impl FoldSites {
    /// The sites of a build: `constant` marks the compile-constant
    /// nodes, `keys` names each in `record` (given when the record
    /// keeps values), `wiring` is the resolved graph's, and `ports`
    /// gives a node's output ports as the first slot and type of each.
    pub(crate) fn new(
        record: Option<Arc<FoldRecord>>,
        constant: &[bool],
        keys: Option<Vec<Option<FoldKey>>>,
        wiring: &[Vec<WireSource>],
        ports: impl Fn(usize) -> Vec<(usize, PortType)>,
    ) -> Self {
        let record = record.filter(|r| r.keeps());
        let keys = keys.filter(|_| record.is_some());
        let sites = constant
            .iter()
            .enumerate()
            .map(|(node, &constant)| {
                constant.then(|| FoldSite {
                    key: keys.as_ref().and_then(|k| k.get(node).copied().flatten()),
                    ports: ports(node),
                    wiring: wiring.get(node).cloned().unwrap_or_default(),
                    values: None,
                })
            })
            .collect();
        FoldSites { record, sites }
    }

    /// Fold every compile-constant node of `nodes`, in graph order: take
    /// the values the record holds for it, or evaluate it through its
    /// `eval` and write its values to the record. A node that fails, or
    /// answers a value its output's declared type does not carry, is
    /// the build's [`KernelError::ConstantFold`](crate::KernelError),
    /// reported under the node's name as `attribution` reports a step's
    /// failure.
    pub(crate) fn fold(
        &mut self,
        nodes: &[Box<dyn PolydatNode>],
        attribution: &crate::compile::Attribution,
    ) -> Result<(), crate::KernelError> {
        for node in 0..self.sites.len() {
            let Some(site) = &self.sites[node] else {
                continue;
            };
            if let (Some(record), Some(key)) = (&self.record, &site.key)
                && let Some(recorded) = record.get(key)
                && recorded.len() == site.ports.len()
            {
                self.sites[node].as_mut().expect("a site").values = Some(recorded);
                continue;
            }
            // Each input as the node reads it: a free widening's wire as
            // its port's type (`assembly::read_type`).
            let inputs: Vec<Value> = crate::compile::assembly::read_values(
                nodes[node].as_ref(),
                site.wiring.iter().map(|source| match source {
                    WireSource::NodeOutput(upstream, port) => self.sites[*upstream]
                        .as_ref()
                        .and_then(|s| Some((s.values.as_ref()?[*port].clone(), s.ports[*port].1)))
                        .expect("a compile-constant node reads compile-constant nodes alone"),
                    WireSource::Input(_) => {
                        unreachable!("a compile-constant node reads no input")
                    }
                }),
            );
            let values = evaluate(
                nodes[node].as_ref(),
                node,
                &inputs,
                &site.ports,
                attribution,
            )?;
            if let (Some(record), Some(key)) = (&self.record, site.key) {
                record.put(key, values.clone());
            }
            self.sites[node].as_mut().expect("a site").values = Some(values);
        }
        Ok(())
    }

    /// Seed the step made of `nodes` with their folded values: write
    /// every output value into `buffer`, and a by-reference one into
    /// `scratch`, where `ref_scratch` maps the first slot of a
    /// scratch-backed by-reference output to its arena index. An output
    /// no entry backs is given one, added to `scratch` and
    /// `ref_scratch`. Returns the slots of the outputs whose value is
    /// `None`, which nothing is written for.
    pub(crate) fn seed(
        &self,
        nodes: &[usize],
        buffer: &mut [u64],
        scratch: &mut crate::kernel::lines::Lines<ScratchBuf>,
        ref_scratch: &mut Vec<(usize, usize)>,
    ) -> Vec<usize> {
        let mut none = Vec::new();
        for &node in nodes {
            let Some(Some(site)) = self.sites.get(node) else {
                continue;
            };
            let values = site
                .values
                .as_ref()
                .expect("the build folds before it seeds");
            for (value, &(slot, ty)) in values.iter().zip(&site.ports) {
                if matches!(value, Value::None) {
                    none.extend(slot..slot + ty.slot_width());
                    continue;
                }
                place(value, slot, ty, buffer, scratch, ref_scratch);
            }
        }
        none
    }

    /// The constant node and output `slot` belongs to, as a refusal
    /// names them: the node as the program wrote it, from `shown`'s
    /// label ([`Attribution`](crate::compile::Attribution): the binding
    /// `'m' (vec_max_i32)`, or the call at its position), and, for a
    /// node of several outputs, the output's name. Never by a catalog
    /// port's name alone.
    #[cfg(feature = "jit")]
    pub(crate) fn port_of_slot(
        &self,
        nodes: &[Box<dyn PolydatNode>],
        shown: &crate::compile::Attribution,
        slot: usize,
    ) -> String {
        for (node, site) in self.sites.iter().enumerate() {
            let Some(site) = site else { continue };
            for (port, &(first, ty)) in site.ports.iter().enumerate() {
                if (first..first + ty.slot_width()).contains(&slot) {
                    let meta = nodes[node].meta();
                    let label = shown.sites.get(node).map_or_else(
                        || {
                            if crate::kernel::is_written_name(&meta.name) {
                                format!("a `{}` the compiler placed", meta.name)
                            } else {
                                "a value the compiler placed".to_string()
                            }
                        },
                        |s| s.shown.clone(),
                    );
                    return if meta.outs.len() > 1 {
                        format!("{label}, output '{}',", meta.outs[port].name)
                    } else {
                        label
                    };
                }
            }
        }
        format!("the constant at slot {slot}")
    }
}

/// Evaluate the compile-constant `node` (graph index `at`) through its
/// `eval` over `inputs`, by the kernel's `None` rule: a node that does
/// not take a `None` answers `None` on every output for one without
/// running (none_semantics.md Rule 1). Each answer must be of its
/// output's declared type (`ports`), as a compiled step writes it.
fn evaluate(
    node: &dyn PolydatNode,
    at: usize,
    inputs: &[Value],
    ports: &[(usize, PortType)],
    attribution: &crate::compile::Attribution,
) -> Result<Arc<[Value]>, crate::KernelError> {
    let mut outputs = vec![Value::None; ports.len()];
    if !node.accepts_none_inputs() && inputs.iter().any(|v| matches!(v, Value::None)) {
        return Ok(outputs.into());
    }
    let mut scratch: Vec<ScratchBuf> = node
        .scratch_layout()
        .into_iter()
        .map(ScratchBuf::new)
        .collect();
    let capture = crate::kernel::engines::EvalPanicCaptureGuard::arm();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        node.eval_in(&mut scratch, inputs, &mut outputs);
        for (port, (value, &(_, ty))) in outputs.iter().zip(ports).enumerate() {
            if !fits(ty, value) {
                let meta = node.meta();
                panic!(
                    "node '{}' answered a {} on its output '{}', which declares {}",
                    meta.name,
                    value.type_name(),
                    meta.outs[port].name,
                    ty
                );
            }
        }
    }));
    drop(capture);
    match outcome {
        Ok(()) => Ok(outputs.into()),
        // The same report the interpreter's fold makes.
        Err(payload) => Err(crate::KernelError::ConstantFold {
            reason: attribution.describe_values(payload, at, inputs),
        }),
    }
}

/// Write the present `value` as the output at `slot` of a port of type
/// `ty`, which [`fits`] it.
fn place(
    value: &Value,
    slot: usize,
    ty: PortType,
    buffer: &mut [u64],
    scratch: &mut crate::kernel::lines::Lines<ScratchBuf>,
    ref_scratch: &mut Vec<(usize, usize)>,
) {
    match ty.slot_color() {
        SlotColor::Imm1 => {
            buffer[slot] = carrier_bits(ty, value).expect("the fold checked the value's type");
        }
        SlotColor::Imm2 => {
            let limbs = limbs_of(ty, value).expect("the fold checked the value's type");
            buffer[slot] = limbs[0];
            buffer[slot + 1] = limbs[1];
        }
        SlotColor::Ref2 => {
            let mapped = ref_scratch.iter().position(|(first, _)| *first == slot);
            let entry = match mapped.map(|at| ref_scratch[at].1) {
                Some(entry) if scratch_holds(&scratch[entry], ty, value) => entry,
                // No entry of the step's own holds the value: one is
                // added for it, which this state owns as it owns every
                // other, so a clone of the state publishes it again.
                _ => {
                    scratch.push(entry_for(value));
                    let entry = scratch.len() - 1;
                    match mapped {
                        Some(at) => ref_scratch[at].1 = entry,
                        None => ref_scratch.push((slot, entry)),
                    }
                    entry
                }
            };
            scratch[entry].set_from_value(value);
            (buffer[slot], buffer[slot + 1]) = scratch[entry].ptr_len();
        }
    }
}

/// An empty scratch entry of the kind that holds `value`: typed storage
/// for a string, a byte string, a vector or a list of strings, and a `Value` entry for
/// every other by-reference value.
fn entry_for(value: &Value) -> ScratchBuf {
    match value {
        Value::Str(_) => ScratchBuf::Str(Vec::new()),
        Value::Bytes(_) => ScratchBuf::Bytes(Vec::new()),
        Value::VecF32(_) => ScratchBuf::F32(Vec::new()),
        Value::VecF64(_) => ScratchBuf::F64(Vec::new()),
        Value::VecF16(_) => ScratchBuf::F16(Vec::new()),
        Value::VecI8(_) => ScratchBuf::I8(Vec::new()),
        Value::VecI16(_) => ScratchBuf::I16(Vec::new()),
        Value::VecI32(_) => ScratchBuf::I32(Vec::new()),
        Value::VecI64(_) => ScratchBuf::I64(Vec::new()),
        Value::VecU64(_) => ScratchBuf::U64(Vec::new()),
        Value::VecBool(_) => ScratchBuf::Bool(Vec::new()),
        Value::VecStr(_) => ScratchBuf::VecStr(Vec::new()),
        _ => ScratchBuf::Value(Vec::new()),
    }
}

/// Whether `value` is a value an output of type `ty` carries: `None`,
/// or a value of the variant the port's slots decode to
/// ([`decode_slot`](crate::compile::marshal::decode_slot)), so no value
/// of one type is ever written as the slots of another.
pub(crate) fn fits(ty: PortType, value: &Value) -> bool {
    if matches!(value, Value::None) {
        return true;
    }
    match ty.slot_color() {
        SlotColor::Imm1 => carrier_bits(ty, value).is_some(),
        SlotColor::Imm2 => limbs_of(ty, value).is_some(),
        SlotColor::Ref2 => match (ty, value) {
            (PortType::Str, Value::Str(_))
            | (PortType::Bytes, Value::Bytes(_))
            | (PortType::VecF32, Value::VecF32(_))
            | (PortType::VecF64, Value::VecF64(_))
            | (PortType::VecF16, Value::VecF16(_))
            | (PortType::VecI8, Value::VecI8(_))
            | (PortType::VecI16, Value::VecI16(_))
            | (PortType::VecI32, Value::VecI32(_))
            | (PortType::VecI64, Value::VecI64(_))
            | (PortType::VecU64, Value::VecU64(_))
            | (PortType::VecBool, Value::VecBool(_))
            | (PortType::VecStr, Value::VecStr(_))
            | (PortType::Json, Value::Json(_))
            | (PortType::Ext, Value::Ext(_))
            | (PortType::Handle, Value::Handle(_))
            | (PortType::Dyn, _) => true,
            (PortType::Forms | PortType::Fragment | PortType::AdmittedRows, Value::Dataset(d)) => {
                d.port_type() == ty
            }
            _ => false,
        },
    }
}

/// Per slot, whether a `None` that the steps `sources` hold reaches it:
/// the output slots of those steps and of every step downstream of one.
/// `inputs` and `outputs` are each step's slots, in run order, which is
/// topological. What a kernel keeps in its `None` mask for a `None` the
/// fold seeded, which no step writes again.
pub(crate) fn downstream_slots(
    inputs: &[&[usize]],
    outputs: &[&[usize]],
    sources: &[bool],
    total_slots: usize,
) -> Vec<bool> {
    let mut reached = vec![false; total_slots];
    for (i, (ins, outs)) in inputs.iter().zip(outputs).enumerate() {
        if sources.get(i).copied().unwrap_or(false)
            || ins
                .iter()
                .any(|&s| reached.get(s).copied().unwrap_or(false))
        {
            for &s in outs.iter() {
                reached[s] = true;
            }
        }
    }
    reached
}

/// The slot bits of `value` as the value of a one-slot port of type
/// `ty`, or `None` when `value` is not of the variant that type's slot
/// decodes to ([`decode_slot`](crate::compile::marshal::decode_slot)):
/// an `f64` port takes a `Value::F64` and nothing else, so no value of
/// one type is ever written as the bits of another.
pub(crate) fn carrier_bits(ty: PortType, value: &Value) -> Option<u64> {
    match (ty, value) {
        (PortType::F64, Value::F64(f)) => Some(f.to_bits()),
        (PortType::Bool, Value::Bool(b)) => Some(u64::from(*b)),
        (PortType::I64 | PortType::I8 | PortType::I16 | PortType::I32, Value::I64(n)) => {
            Some(*n as u64)
        }
        (
            PortType::U64
            | PortType::U32
            | PortType::U16
            | PortType::U8
            | PortType::F32
            | PortType::F16,
            Value::U64(n),
        ) => Some(*n),
        _ => None,
    }
}

/// The two limbs of `value` as the value of a two-slot port of type
/// `ty`, low word first, or `None` when `value` is not of that type's
/// variant: a `u128` port takes a `Value::U128`, an `i128` port a
/// `Value::I128`, and a register port a `Value::Reg128`.
pub(crate) fn limbs_of(ty: PortType, value: &Value) -> Option<[u64; 2]> {
    match (ty, value) {
        (PortType::U128, Value::U128(limbs)) | (PortType::I128, Value::I128(limbs)) => {
            Some(limbs.0)
        }
        (PortType::U128 | PortType::I128, _) => None,
        (_, Value::Reg128(limbs, _)) if ty.slot_color() == SlotColor::Imm2 => Some(limbs.0),
        _ => None,
    }
}

/// Whether the scratch entry `buf`, which backs a by-reference port of
/// type `ty`, holds `value`: a string entry a `Value::Str`, a vector
/// entry a vector of its element type, a list-of-strings entry a
/// `Value::VecStr`, and a `Value` entry, which backs
/// the types with no typed storage of their own, a value of the port's
/// type (`Json`, `Ext`, `Handle`, a dataset value of the port's kind, or
/// any value for `Dyn`).
pub(crate) fn scratch_holds(buf: &ScratchBuf, ty: PortType, value: &Value) -> bool {
    match (buf, value) {
        (_, Value::None) => false,
        (ScratchBuf::Str(_), Value::Str(_))
        | (ScratchBuf::Bytes(_), Value::Bytes(_))
        | (ScratchBuf::F32(_), Value::VecF32(_))
        | (ScratchBuf::F64(_), Value::VecF64(_))
        | (ScratchBuf::F16(_), Value::VecF16(_))
        | (ScratchBuf::I8(_), Value::VecI8(_))
        | (ScratchBuf::I16(_), Value::VecI16(_))
        | (ScratchBuf::I32(_), Value::VecI32(_))
        | (ScratchBuf::I64(_), Value::VecI64(_))
        | (ScratchBuf::U64(_), Value::VecU64(_))
        | (ScratchBuf::Bool(_), Value::VecBool(_))
        | (ScratchBuf::VecStr(_), Value::VecStr(_)) => true,
        (ScratchBuf::Value(_), value) => match ty {
            PortType::Json => matches!(value, Value::Json(_)),
            PortType::Ext => matches!(value, Value::Ext(_)),
            PortType::Handle => matches!(value, Value::Handle(_)),
            PortType::Forms | PortType::Fragment | PortType::AdmittedRows => {
                matches!(value, Value::Dataset(d) if d.port_type() == ty)
            }
            PortType::Dyn => true,
            _ => false,
        },
        _ => false,
    }
}

/// Write `value` into the scratch entry `buf`, which backs a
/// by-reference port of type `ty`, when the entry holds it (as
/// [`scratch_holds`] says): `false`, and the entry untouched, when it
/// does not.
///
/// One match over the entry and the value both checks and writes, so
/// a step evaluated over typed values (`none_path::NonePath`) makes one
/// dispatch per output, not one to check and two more to write
/// (`ScratchBuf::set_from_value`, then `set_vector`), each of which
/// the inliner leaves out of line once enough carriers are listed.
#[inline]
pub(crate) fn write_held(buf: &mut ScratchBuf, ty: PortType, value: &Value) -> bool {
    macro_rules! fill {
        ($v:expr, $src:expr) => {{
            $v.clear();
            $v.extend_from_slice($src);
        }};
    }
    match (buf, value) {
        (_, Value::None) => return false,
        (ScratchBuf::Str(v), Value::Str(s)) => fill!(v, s.as_bytes()),
        (ScratchBuf::Bytes(v), Value::Bytes(b)) => fill!(v, b),
        (ScratchBuf::F32(v), Value::VecF32(s)) => fill!(v, s.as_slice()),
        (ScratchBuf::F64(v), Value::VecF64(s)) => fill!(v, s.as_slice()),
        (ScratchBuf::F16(v), Value::VecF16(s)) => fill!(v, s.as_slice()),
        (ScratchBuf::I8(v), Value::VecI8(s)) => fill!(v, s.as_slice()),
        (ScratchBuf::I16(v), Value::VecI16(s)) => fill!(v, s.as_slice()),
        (ScratchBuf::I32(v), Value::VecI32(s)) => fill!(v, s.as_slice()),
        (ScratchBuf::I64(v), Value::VecI64(s)) => fill!(v, s.as_slice()),
        (ScratchBuf::U64(v), Value::VecU64(s)) => fill!(v, s.as_slice()),
        (ScratchBuf::Bool(v), Value::VecBool(s)) => fill!(v, s.as_slice()),
        (ScratchBuf::VecStr(v), Value::VecStr(s)) => {
            v.clear();
            v.extend(s.iter().cloned());
        }
        (entry @ ScratchBuf::Value(_), value) => {
            if !scratch_holds(entry, ty, value) {
                return false;
            }
            entry.set_value(value.clone());
        }
        _ => return false,
    }
    true
}
