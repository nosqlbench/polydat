// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A compiled build's side of a source's fold record
//! ([`FoldRecord`](crate::kernel::FoldRecord), engines.md §3.1).
//!
//! The three compiled engines fold their compile-constant steps at
//! build over one layout: a buffer of slots, a scratch arena, and the
//! table of which scratch entry backs which by-reference output. So
//! one type, [`FoldSites`], does for all three what the record asks of
//! a build:
//!
//! - **seed**: a step whose nodes the record holds is not run. Each
//!   output value is written the way the step itself would have
//!   written it: a carrier as its slot bits, a 128-bit value as its two
//!   limbs, and a by-reference value into the scratch entry that output
//!   is published from, which this program's state owns (axiom S3 of
//!   compiled_handles.md), with the entry's pair published in the
//!   slots. A string output no scratch entry backs is a literal's, and
//!   is published as the pair of the interned text, as the literal's
//!   own step publishes it (axiom S7).
//! - **record**: a step the build did run has each node's output
//!   values read back from the slots and written to the record, so a
//!   later build of the same source on another engine is seeded with
//!   them.
//!
//! A step is seeded whole or not at all: when any output of any of its
//! nodes has no recorded value, or a value this layout has no place
//! for, the step is run as it would have been with no record.

use std::sync::Arc;

use crate::ast::{PortType, ScratchBuf, SlotColor, SlotShape, Value};
use crate::kernel::{FoldKey, FoldRecord};

/// One compile-constant node of a compiled build: its name in the
/// record, and the first slot and type of each output port.
struct FoldSite {
    key: FoldKey,
    ports: Vec<(usize, PortType)>,
}

/// Where one recorded output value goes in a compiled state.
enum Place<'a> {
    /// One slot of carrier bits.
    Bits(usize, u64),
    /// Two slots of limbs, low word first.
    Limbs(usize, [u64; 2]),
    /// The scratch entry at this arena index, published as its pair at
    /// the slot.
    Scratch(usize, usize, &'a Value),
    /// A pair into interned text, published at the slot.
    Interned(usize, (u64, u64)),
}

/// The compile-constant nodes of one compiled build, and the record of
/// the source it is built from.
pub(crate) struct FoldSites {
    record: Arc<FoldRecord>,
    /// Per node of the resolved graph; `None` for a node that is not
    /// compile-constant.
    sites: Vec<Option<FoldSite>>,
}

impl FoldSites {
    /// The sites of a build over `record`: `keys` names each
    /// compile-constant node, and `ports` gives a node's output ports
    /// as the first slot and type of each.
    pub(crate) fn new(
        record: Arc<FoldRecord>,
        keys: Vec<Option<FoldKey>>,
        ports: impl Fn(usize) -> Vec<(usize, PortType)>,
    ) -> Self {
        let sites = keys
            .into_iter()
            .enumerate()
            .map(|(node, key)| {
                key.map(|key| FoldSite {
                    key,
                    ports: ports(node),
                })
            })
            .collect();
        FoldSites { record, sites }
    }

    /// Seed the step made of `nodes` from the record: write every
    /// output value of every node into `buffer` and `scratch`, where
    /// `ref_scratch` maps the first slot of a scratch-backed
    /// by-reference output to its arena index. Returns whether the step
    /// was seeded; when it was not, nothing was written and the caller
    /// runs the step.
    pub(crate) fn seed(
        &self,
        nodes: &[usize],
        buffer: &mut [u64],
        scratch: &mut [ScratchBuf],
        ref_scratch: &[(usize, usize)],
    ) -> bool {
        let mut recorded: Vec<(&FoldSite, Arc<[Value]>)> = Vec::with_capacity(nodes.len());
        for &node in nodes {
            let Some(Some(site)) = self.sites.get(node) else {
                return false;
            };
            let Some(values) = self.record.get(&site.key) else {
                return false;
            };
            if values.len() != site.ports.len() {
                return false;
            }
            recorded.push((site, values));
        }
        let mut places: Vec<Place<'_>> = Vec::new();
        for (site, values) in &recorded {
            for (value, &(slot, ty)) in values.iter().zip(&site.ports) {
                let Some(place) = place_of(value, slot, ty, scratch, ref_scratch) else {
                    return false;
                };
                places.push(place);
            }
        }
        for place in places {
            match place {
                Place::Bits(slot, bits) => buffer[slot] = bits,
                Place::Limbs(slot, limbs) => {
                    buffer[slot] = limbs[0];
                    buffer[slot + 1] = limbs[1];
                }
                Place::Scratch(slot, entry, value) => {
                    scratch[entry].set_from_value(value);
                    (buffer[slot], buffer[slot + 1]) = scratch[entry].ptr_len();
                }
                Place::Interned(slot, (ptr, len)) => {
                    buffer[slot] = ptr;
                    buffer[slot + 1] = len;
                }
            }
        }
        true
    }

    /// Record the output values of `node`, which the build ran, as
    /// `buffer` holds them. `none` is the kernel's `None` mask where it
    /// keeps one. A node with an output that holds `None` is not
    /// recorded: a later build runs it, as this one did.
    pub(crate) fn record(&self, node: usize, buffer: &[u64], none: Option<&[bool]>) {
        let Some(Some(site)) = self.sites.get(node) else {
            return;
        };
        let mut values = Vec::with_capacity(site.ports.len());
        for &(slot, ty) in &site.ports {
            if none.is_some_and(|mask| mask.get(slot).copied().unwrap_or(false)) {
                return;
            }
            let value = crate::compile::marshal::decode_output(buffer, slot, ty);
            if matches!(value, Value::None) {
                return;
            }
            values.push(value);
        }
        self.record.put(site.key, values.into());
    }
}

/// Where `value` goes as the output at `slot` of a port of type `ty`,
/// or `None` when this layout has no place for it: the value is not of
/// the variant the port's slots decode to
/// ([`decode_slot`](crate::compile::marshal::decode_slot)), or it is a
/// by-reference value with no scratch entry of the kind that holds it.
fn place_of<'a>(
    value: &'a Value,
    slot: usize,
    ty: PortType,
    scratch: &[ScratchBuf],
    ref_scratch: &[(usize, usize)],
) -> Option<Place<'a>> {
    match ty.slot_color() {
        SlotColor::Imm1 => carrier_bits(ty, value).map(|bits| Place::Bits(slot, bits)),
        SlotColor::Imm2 => limbs_of(ty, value).map(|limbs| Place::Limbs(slot, limbs)),
        SlotColor::Ref2 => {
            let entry = ref_scratch
                .iter()
                .find(|(first, _)| *first == slot)
                .map(|&(_, entry)| entry);
            match (entry, value) {
                (_, Value::None) => None,
                (Some(entry), value) => scratch_holds(&scratch[entry], ty, value)
                    .then_some(Place::Scratch(slot, entry, value)),
                (None, Value::Str(text)) if ty == PortType::Str => Some(Place::Interned(
                    slot,
                    crate::kernel::static_pair(crate::kernel::StaticInterner::intern(text)),
                )),
                (None, _) => None,
            }
        }
    }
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
/// entry a vector of its element type, and a `Value` entry, which backs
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
        | (ScratchBuf::I64(_), Value::VecI64(_)) => true,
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
