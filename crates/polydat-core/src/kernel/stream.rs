// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Streams and carried folds inside one kernel (carried_folds.md §2 to
//! §3.10).
//!
//! A stream is an input the host appends to. The compiler lowers each
//! `extern x: stream(T, keep: N)` to slots of its own (the kept list of
//! each member, the count, the ended flag) and each `fold` over a stream
//! to a `CarryDef`: its accumulator rides in slots of its own too, so
//! a read of a stream or of a carry is a read of externs, on every
//! engine and in every provenance mode, and a read advances nothing.
//!
//! Every append, close and end is one write
//! ([`Kernel::append`], [`Kernel::close_segment`],
//! [`Kernel::end_stream`]): it runs the carries
//! over the stream's new elements, in the program's cascade order, on
//! a copy of the state, and only when every carry succeeds commits the
//! state and puts every slot the write reached. A failure writes
//! nothing.

use std::sync::Arc;

use crate::ast::{PortType, SliceArc, Value};
use crate::kernel::{Kernel, SEAL, WriteError};
use crate::library::fold::FoldProgram;
use crate::library::tile_render::BodyKernels;

/// Why a stream write was refused ([`WriteError::Stream`]).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum StreamRefusal {
    /// The name is no stream of the kernel.
    Unknown {
        /// The streams the kernel has.
        known: Vec<String>,
    },
    /// The stream has ended (carried_folds.md §3.10.1).
    Ended,
    /// The write's columns are not the stream's: a member missing or
    /// unknown, lists of unequal length, or a list of another type.
    Columns {
        /// What is wrong.
        reason: String,
    },
    /// A carry's step failed, or met a `None` pure native code cannot
    /// carry, while the write folded an element: nothing was written.
    Advance {
        /// The fold, and the failure as the fold reports it.
        reason: String,
    },
    /// A zip of streams would lose an element it has not folded: the
    /// stream keeps fewer than the zip lags behind (§3.8).
    ZipBehind {
        /// The stream whose kept elements are too few.
        lagging: String,
    },
    /// The write closes or ends what it cannot: a host close of a
    /// stream that is no product stream, an end of a product stream.
    NotClosable {
        /// What the host may do instead.
        reason: String,
    },
    /// The slot is one a stream owns, which only its writes put.
    OwnedSlot,
    /// The write names the stream by a [`StreamRef`] resolved on a
    /// kernel of another program.
    OtherProgram,
}

impl std::fmt::Display for StreamRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StreamRefusal::Unknown { known } => {
                write!(
                    f,
                    "it is no stream of this kernel; its streams are {known:?}"
                )
            }
            StreamRefusal::Ended => write!(
                f,
                "it has ended; reset the kernel's inputs (`Kernel::reset_inputs`) to start it again"
            ),
            StreamRefusal::Columns { reason } => write!(f, "{reason}"),
            StreamRefusal::Advance { reason } => {
                write!(
                    f,
                    "a fold over it failed, and nothing was written: {reason}"
                )
            }
            StreamRefusal::ZipBehind { lagging } => write!(
                f,
                "a zip over it would lose elements of `{lagging}` it has not folded; append to the \
                 streams of the zip together (`Kernel::append_streams`), or keep more of `{lagging}`"
            ),
            StreamRefusal::NotClosable { reason } => write!(f, "{reason}"),
            StreamRefusal::OwnedSlot => write!(
                f,
                "it is a slot a stream owns, which only the stream's writes put; append to the \
                 stream with `Kernel::append`"
            ),
            StreamRefusal::OtherProgram => write!(
                f,
                "the reference was resolved on a kernel of another program; resolve it on this \
                 kernel (`Kernel::stream_ref`)"
            ),
        }
    }
}

fn refused(stream: &str, reason: StreamRefusal) -> WriteError {
    WriteError::Stream {
        stream: stream.to_string(),
        reason,
    }
}

/// One member of a stream's elements: a column of the kept elements.
#[derive(Debug, Clone)]
pub(crate) struct ColumnDef {
    /// The member's name, `""` for a stream of one value.
    pub(crate) member: String,
    /// The element type of the column.
    pub(crate) ty: PortType,
    /// The input that holds the column's kept list.
    pub(crate) kept_input: String,
    /// The wire a program reads the kept list by: the input itself for
    /// an input stream, the binding's member for a product stream.
    pub(crate) read_name: String,
}

/// A stream as the program declares it: an input stream, or the
/// product stream of a segmented carry.
#[derive(Debug, Clone)]
pub(crate) struct StreamDef {
    pub(crate) name: String,
    pub(crate) columns: Vec<ColumnDef>,
    pub(crate) keep: usize,
    pub(crate) count_input: String,
    pub(crate) ended_input: String,
    /// The carry whose segments make it, for a product stream.
    pub(crate) producer: Option<usize>,
}

/// The program a split is evaluated by: the body's inputs it fills per
/// element, and its one output.
pub(crate) struct SplitProgram {
    pub(crate) label: String,
    pub(crate) body: Arc<crate::dsl::traversal::BodySource>,
    pub(crate) interpreted: Arc<dyn crate::kernel::KernelProgram>,
    /// Per source column, the input the arriving element is written to.
    pub(crate) cur: Vec<String>,
    /// Per source column, the previous element's input, when read.
    pub(crate) prev: Option<Vec<String>>,
    /// Per source column, the open segment's first element's input.
    pub(crate) first: Option<Vec<String>>,
    /// The accumulator's leaves' inputs, when read.
    pub(crate) acc: Option<Vec<String>>,
    pub(crate) n: Option<String>,
    pub(crate) pos: Option<String>,
    pub(crate) output: String,
    /// The `const`s the split reads, each written to the body's input
    /// of the same name from the kernel's output of that name.
    pub(crate) consts: Vec<String>,
}

impl std::fmt::Debug for SplitProgram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SplitProgram")
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

/// How a segmented carry closes a segment on its data.
#[derive(Debug)]
pub(crate) enum Split {
    /// A constant split: `true` makes every element a segment, `false`
    /// leaves every close to the host.
    Constant(bool),
    /// A function of the element, evaluated per element.
    Program(Box<SplitProgram>),
}

/// What a carry computes over its source.
#[derive(Debug)]
pub(crate) enum CarryForm {
    /// The fold of the whole history.
    Growing,
    /// The fold of the last `n` elements: re-folded at each write, or
    /// carried with an inverse step and re-anchored every `n` elements.
    Sliding {
        n: usize,
        unstep: Option<Arc<FoldProgram>>,
    },
    /// Segments, each closed by the split or the host, each one product
    /// of the product stream.
    Segmented { product: usize, split: Split },
}

/// A fold over a stream, as the compiler lowered it.
pub(crate) struct CarryDef {
    pub(crate) label: String,
    /// Per read of the fold's comprehension, the stream and column it
    /// takes.
    pub(crate) sources: Vec<(usize, usize)>,
    pub(crate) fold: Arc<FoldProgram>,
    /// The outputs the starting accumulator's leaves are pulled from.
    pub(crate) init_outputs: Vec<String>,
    /// The outputs each of the fold's filled arguments is pulled from.
    pub(crate) cascade_outputs: Vec<String>,
    /// The inputs that hold the accumulator (growing and sliding), or
    /// the open segment's (segmented).
    pub(crate) acc_inputs: Vec<String>,
    pub(crate) form: CarryForm,
    /// Whether its start or a filled argument reads a `const`, which
    /// `Kernel::init` may change, so initialization restarts it.
    pub(crate) reads_const: bool,
}

impl std::fmt::Debug for CarryDef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CarryDef")
            .field("label", &self.label)
            .field("form", &self.form)
            .finish_non_exhaustive()
    }
}

/// Every stream and carry of a program, in the cascade's order: a carry
/// comes after the carry that makes a stream it reads.
#[derive(Debug, Default)]
pub struct StreamDefs {
    pub(crate) streams: Vec<StreamDef>,
    pub(crate) carries: Vec<CarryDef>,
}

impl StreamDefs {
    /// The input names the streams own: a host write to one is refused.
    pub(crate) fn owns(&self, input: &str) -> bool {
        self.streams.iter().any(|s| {
            s.count_input == input
                || s.ended_input == input
                || s.columns.iter().any(|c| c.kept_input == input)
        }) || self
            .carries
            .iter()
            .any(|c| c.acc_inputs.iter().any(|a| a == input))
    }

    fn index_of(&self, name: &str) -> Option<usize> {
        self.streams.iter().position(|s| s.name == name)
    }

    fn names(&self) -> Vec<String> {
        self.streams.iter().map(|s| s.name.clone()).collect()
    }
}

/// One stream's state in one kernel.
#[derive(Debug, Clone, Default)]
struct StreamData {
    count: u64,
    ended: bool,
    /// Per column, the kept elements and those a write has not trimmed
    /// yet, oldest first: positions `count - kept.len() .. count`.
    kept: Vec<Vec<Value>>,
}

impl StreamData {
    fn first_kept(&self) -> u64 {
        self.count - self.kept.first().map_or(0, |c| c.len()) as u64
    }
}

/// One carry's state in one kernel.
#[derive(Debug, Clone, Default)]
struct CarryData {
    /// The accumulator's leaves; `None` before the kernel seeded it.
    acc: Option<Vec<Value>>,
    /// The starting accumulator it was seeded with, which each segment
    /// and each re-fold starts from.
    start: Vec<Value>,
    /// How many tuples of its source it has folded.
    folded: u64,
    /// The previous element, per source column.
    prev: Option<Vec<Value>>,
    /// The open segment's first element, per source column.
    first: Option<Vec<Value>>,
    /// How many elements the open segment holds.
    n: u64,
    /// Whether the end flushed it.
    flushed: bool,
}

/// The streams of one kernel: the program's definitions and this
/// state's data. A clone is a copy of the data (a fork's), with body
/// kernels of its own.
#[derive(Debug, Clone)]
pub struct StreamsState {
    defs: Arc<StreamDefs>,
    streams: Vec<StreamData>,
    carries: Vec<CarryData>,
    bodies: BodyKernels,
    /// The input positions of the slots the streams and carries own,
    /// resolved on the kernel at its first write: a program's, so a fork
    /// and a reset keep them.
    slots: Option<Arc<Slots>>,
}

/// The input positions of the owned slots, per stream and per carry.
#[derive(Debug)]
struct Slots {
    kept: Vec<Vec<usize>>,
    count: Vec<usize>,
    ended: Vec<usize>,
    acc: Vec<Vec<usize>>,
}

impl Slots {
    fn of(k: &(impl Kernel + ?Sized), defs: &StreamDefs) -> Result<Self, WriteError> {
        let at = |name: &str| {
            crate::kernel::KernelInternals::input_index(k, SEAL, name).ok_or_else(|| {
                WriteError::UnknownWire {
                    name: name.to_string(),
                    known: Vec::new(),
                }
            })
        };
        let mut slots = Slots {
            kept: Vec::new(),
            count: Vec::new(),
            ended: Vec::new(),
            acc: Vec::new(),
        };
        for s in &defs.streams {
            slots.kept.push(
                s.columns
                    .iter()
                    .map(|c| at(&c.kept_input))
                    .collect::<Result<_, _>>()?,
            );
            slots.count.push(at(&s.count_input)?);
            slots.ended.push(at(&s.ended_input)?);
        }
        for c in &defs.carries {
            slots.acc.push(
                c.acc_inputs
                    .iter()
                    .map(|a| at(a))
                    .collect::<Result<_, _>>()?,
            );
        }
        Ok(slots)
    }
}

impl StreamsState {
    /// A new state over `defs`: every stream empty, every carry unseeded.
    pub(crate) fn new(defs: Arc<StreamDefs>) -> Self {
        let streams = defs
            .streams
            .iter()
            .map(|s| StreamData {
                count: 0,
                ended: false,
                kept: vec![Vec::new(); s.columns.len()],
            })
            .collect();
        let carries = vec![CarryData::default(); defs.carries.len()];
        Self {
            defs,
            streams,
            carries,
            bodies: BodyKernels::default(),
            slots: None,
        }
    }

    /// The program's definitions.
    pub(crate) fn defs(&self) -> &Arc<StreamDefs> {
        &self.defs
    }

    /// Back to a new state: what `reset_inputs` and `reset_to_program`
    /// leave.
    pub(crate) fn clear(&mut self) {
        let slots = self.slots.take();
        *self = Self::new(self.defs.clone());
        self.slots = slots;
    }
}

/// A description of one stream, as [`Kernel::streams`] lists them.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamInfo {
    /// The stream's name.
    pub name: String,
    /// Its members and their element types; one member named `""` for a
    /// stream of one value.
    pub members: Vec<(String, PortType)>,
    /// How many elements it keeps.
    pub keep: usize,
    /// Whether it is the product stream of a segmented fold, which the
    /// host closes and never appends to.
    pub product: bool,
    /// How many elements were appended since the last reset.
    pub count: u64,
    /// Whether it has ended.
    pub ended: bool,
}

/// The list type whose elements are of `ty`.
pub(crate) fn list_of(ty: PortType) -> Option<PortType> {
    Some(match ty {
        PortType::U64 => PortType::VecU64,
        PortType::I64 => PortType::VecI64,
        PortType::F64 => PortType::VecF64,
        PortType::Bool => PortType::VecBool,
        PortType::Str => PortType::VecStr,
        _ => return None,
    })
}

/// The elements of `list`, a list of element type `ty`, as values.
fn elements_of(list: &Value, ty: PortType) -> Option<Vec<Value>> {
    Some(match (list, ty) {
        (Value::VecU64(v), PortType::U64) => v.iter().map(|x| Value::U64(*x)).collect(),
        (Value::VecI64(v), PortType::I64) => v.iter().map(|x| Value::I64(*x)).collect(),
        (Value::VecF64(v), PortType::F64) => v.iter().map(|x| Value::F64(*x)).collect(),
        (Value::VecBool(v), PortType::Bool) => v.iter().map(|x| Value::Bool(*x)).collect(),
        (Value::VecStr(v), PortType::Str) => v.iter().map(|x| Value::Str(x.clone())).collect(),
        (Value::U64(_), PortType::U64)
        | (Value::I64(_), PortType::I64)
        | (Value::F64(_), PortType::F64)
        | (Value::Bool(_), PortType::Bool)
        | (Value::Str(_), PortType::Str) => vec![list.clone()],
        _ => return None,
    })
}

/// The list of element type `ty` of `values`. A value that is not of
/// `ty` (a product with no value) is kept as the type's zero.
fn list_value(values: &[Value], ty: PortType) -> Value {
    match ty {
        PortType::U64 => Value::VecU64(SliceArc::from_vec(
            values
                .iter()
                .map(|v| match v {
                    Value::U64(x) => *x,
                    _ => 0,
                })
                .collect(),
        )),
        PortType::I64 => Value::VecI64(SliceArc::from_vec(
            values
                .iter()
                .map(|v| match v {
                    Value::I64(x) => *x,
                    _ => 0,
                })
                .collect(),
        )),
        PortType::F64 => Value::VecF64(SliceArc::from_vec(
            values
                .iter()
                .map(|v| match v {
                    Value::F64(x) => *x,
                    _ => 0.0,
                })
                .collect(),
        )),
        PortType::Bool => Value::VecBool(SliceArc::from_vec(
            values
                .iter()
                .map(|v| matches!(v, Value::Bool(true)))
                .collect(),
        )),
        _ => Value::VecStr(SliceArc::from_vec(
            values
                .iter()
                .map(|v| match v {
                    Value::Str(s) => s.clone(),
                    _ => Arc::from(""),
                })
                .collect(),
        )),
    }
}

/// What one write does to the streams.
enum Write<'a> {
    /// Append the batches, each `(stream, columns)` with one list per
    /// member of the stream, in member order.
    Append(Vec<(usize, Vec<Vec<Value>>)>),
    /// Close the open segment of the carry that makes this stream.
    Close(usize),
    /// End these input streams.
    End(&'a [usize]),
}

/// What a write left to put.
#[derive(Default)]
struct Touched {
    streams: Vec<bool>,
    carries: Vec<bool>,
}

fn take(k: &mut (impl Kernel + ?Sized)) -> Option<Box<StreamsState>> {
    crate::kernel::KernelInternals::take_streams(k, SEAL)
}

fn put_back(k: &mut (impl Kernel + ?Sized), state: Box<StreamsState>) {
    crate::kernel::KernelInternals::put_streams(k, SEAL, state)
}

fn pull_named(k: &mut (impl Kernel + ?Sized), name: &str) -> Value {
    match crate::kernel::KernelInternals::output_index(k, SEAL, name) {
        Some(i) => crate::kernel::KernelInternals::pull_at(k, SEAL, i),
        None => Value::None,
    }
}

fn put_named(k: &mut (impl Kernel + ?Sized), name: &str, value: Value) -> Result<(), WriteError> {
    let index = crate::kernel::KernelInternals::input_index(k, SEAL, name).ok_or_else(|| {
        WriteError::UnknownWire {
            name: name.to_string(),
            known: Vec::new(),
        }
    })?;
    crate::kernel::KernelInternals::set_input_at(k, SEAL, index, value)
}

/// The streams `k` declares, listed.
pub(crate) fn streams(k: &(impl Kernel + ?Sized)) -> Vec<StreamInfo> {
    let Some(state) = crate::kernel::KernelInternals::streams_ref(k, SEAL) else {
        return Vec::new();
    };
    state
        .defs
        .streams
        .iter()
        .zip(&state.streams)
        .map(|(def, data)| StreamInfo {
            name: def.name.clone(),
            members: def
                .columns
                .iter()
                .map(|c| (c.member.clone(), c.ty))
                .collect(),
            keep: def.keep,
            product: def.producer.is_some(),
            count: data.count,
            ended: data.ended,
        })
        .collect()
}

/// Whether `input` is a slot a stream of `k` owns.
pub(crate) fn owns(k: &(impl Kernel + ?Sized), input: &str) -> bool {
    crate::kernel::KernelInternals::streams_ref(k, SEAL).is_some_and(|s| s.defs.owns(input))
}

fn resolve(k: &(impl Kernel + ?Sized), name: &str) -> Result<usize, WriteError> {
    let Some(state) = crate::kernel::KernelInternals::streams_ref(k, SEAL) else {
        return Err(refused(name, StreamRefusal::Unknown { known: Vec::new() }));
    };
    state.defs.index_of(name).ok_or_else(|| {
        refused(
            name,
            StreamRefusal::Unknown {
                known: state.defs.names(),
            },
        )
    })
}

/// A stream of a kernel, resolved once by its name
/// ([`Kernel::stream_ref`]), which the `_at` writes take
/// ([`Kernel::append_at`], [`Kernel::append_columns_at`],
/// [`Kernel::close_segment_at`], [`Kernel::end_stream_at`],
/// carried_folds.md §5.5).
///
/// A reference describes a stream of the kernel that resolved it and
/// carries that kernel's program's identity ([`crate::ProgramId`]): it
/// writes on every kernel of the program, a fork or another kernel
/// created from it, and a write through it on a kernel of another
/// program is refused ([`StreamRefusal::OtherProgram`]) and writes
/// nothing. Only a kernel makes one: it has no public constructor and
/// no public field.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StreamRef {
    index: u32,
    program: crate::kernel::ProgramId,
    name: Arc<str>,
    product: bool,
}

impl StreamRef {
    /// The stream's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether it is the product stream of a segmented fold, which the
    /// host closes and never appends to.
    pub fn is_product(&self) -> bool {
        self.product
    }

    /// The identity of the program of the kernel that resolved it.
    pub fn program_id(&self) -> crate::kernel::ProgramId {
        self.program
    }
}

/// The reference to the stream `name` of `k`.
pub(crate) fn stream_ref(k: &(impl Kernel + ?Sized), name: &str) -> Result<StreamRef, WriteError> {
    let index = resolve(k, name)?;
    let state = crate::kernel::KernelInternals::streams_ref(k, SEAL).expect("resolved");
    let def = &state.defs.streams[index];
    Ok(StreamRef {
        index: index as u32,
        program: k.program_id(),
        name: Arc::from(def.name.as_str()),
        product: def.producer.is_some(),
    })
}

/// The stream `r` names on `k`, refused when `r` was resolved on a
/// kernel of another program.
fn resolve_ref(k: &(impl Kernel + ?Sized), r: &StreamRef) -> Result<usize, WriteError> {
    if r.program != k.program_id() {
        return Err(refused(&r.name, StreamRefusal::OtherProgram));
    }
    Ok(r.index as usize)
}

/// Append `columns`, one list per member by name (`""` for a stream of
/// one value), to the stream `name`, as one write.
pub(crate) fn append(
    k: &mut (impl Kernel + ?Sized),
    batches: &[(&str, &[(&str, Value)])],
) -> Result<(), WriteError> {
    let mut indices = Vec::with_capacity(batches.len());
    for (name, _) in batches {
        indices.push(resolve(k, name)?);
    }
    append_resolved(
        k,
        &indices
            .iter()
            .zip(batches)
            .map(|(&i, (_, columns))| (i, *columns))
            .collect::<Vec<_>>(),
    )
}

/// [`append`] to the stream `r` names.
pub(crate) fn append_at(
    k: &mut (impl Kernel + ?Sized),
    r: &StreamRef,
    columns: &[(&str, Value)],
) -> Result<(), WriteError> {
    let index = resolve_ref(k, r)?;
    append_resolved(k, &[(index, columns)])
}

/// Append each batch `(stream, columns)` to the stream of that index, as
/// one write.
fn append_resolved(
    k: &mut (impl Kernel + ?Sized),
    batches: &[(usize, &[(&str, Value)])],
) -> Result<(), WriteError> {
    let mut resolved = Vec::with_capacity(batches.len());
    {
        let Some(state) = crate::kernel::KernelInternals::streams_ref(k, SEAL) else {
            return Err(refused("", StreamRefusal::Unknown { known: Vec::new() }));
        };
        for &(index, columns) in batches {
            let def = &state.defs.streams[index];
            let name = def.name.as_str();
            if def.producer.is_some() {
                return Err(refused(
                    name,
                    StreamRefusal::NotClosable {
                        reason: "it is the product stream of a segmented fold, which its segments \
                                 fill; append to the stream the fold reads"
                            .into(),
                    },
                ));
            }
            if state.streams[index].ended {
                return Err(refused(name, StreamRefusal::Ended));
            }
            let mut lists: Vec<Vec<Value>> = Vec::with_capacity(def.columns.len());
            for column in &def.columns {
                let given = columns
                    .iter()
                    .find(|(m, _)| *m == column.member || (def.columns.len() == 1 && m.is_empty()));
                let Some((_, value)) = given else {
                    return Err(refused(
                        name,
                        StreamRefusal::Columns {
                            reason: format!(
                                "the write has no list for its member `{}`",
                                column.member
                            ),
                        },
                    ));
                };
                let Some(values) = elements_of(value, column.ty) else {
                    let what = if column.member.is_empty() {
                        "its elements".to_string()
                    } else {
                        format!("its member `{}`", column.member)
                    };
                    return Err(refused(
                        name,
                        StreamRefusal::Columns {
                            reason: format!(
                                "{what} are of type {}, and the write gives {}; give a {} or one {}",
                                column.ty,
                                value
                                    .port_type()
                                    .map_or("no value".to_string(), |t| t.to_string()),
                                list_of(column.ty).map_or("list".into(), |t| t.to_string()),
                                column.ty
                            ),
                        },
                    ));
                };
                lists.push(values);
            }
            for (m, _) in columns.iter() {
                if !def
                    .columns
                    .iter()
                    .any(|c| c.member == *m || (def.columns.len() == 1 && m.is_empty()))
                {
                    return Err(refused(
                        name,
                        StreamRefusal::Columns {
                            reason: format!(
                                "it has no member `{m}`; its members are {:?}",
                                def.columns.iter().map(|c| &c.member).collect::<Vec<_>>()
                            ),
                        },
                    ));
                }
            }
            if lists.windows(2).any(|w| w[0].len() != w[1].len()) {
                return Err(refused(
                    name,
                    StreamRefusal::Columns {
                        reason: "the write's member lists are of unequal lengths".into(),
                    },
                ));
            }
            resolved.push((index, lists));
        }
    }
    write(k, Write::Append(resolved)).map(|_| ())
}

/// Close the open segment of the product stream `name`, as one write.
pub(crate) fn close_segment(k: &mut (impl Kernel + ?Sized), name: &str) -> Result<u64, WriteError> {
    let index = resolve(k, name)?;
    close_resolved(k, index)
}

/// [`close_segment`] of the stream `r` names.
pub(crate) fn close_segment_at(
    k: &mut (impl Kernel + ?Sized),
    r: &StreamRef,
) -> Result<u64, WriteError> {
    let index = resolve_ref(k, r)?;
    close_resolved(k, index)
}

/// Close the open segment of the product stream of that index.
fn close_resolved(k: &mut (impl Kernel + ?Sized), index: usize) -> Result<u64, WriteError> {
    let state = crate::kernel::KernelInternals::streams_ref(k, SEAL).expect("resolved");
    let name = state.defs.streams[index].name.as_str();
    if state.defs.streams[index].producer.is_none() {
        return Err(refused(
            name,
            StreamRefusal::NotClosable {
                reason: "it is an input stream, which has no segments; a host closes the product \
                         stream of a fold with `split:`"
                    .into(),
            },
        ));
    }
    if state.streams[index].ended {
        return Err(refused(name, StreamRefusal::Ended));
    }
    write(k, Write::Close(index))?;
    let state = crate::kernel::KernelInternals::streams_ref(k, SEAL).expect("resolved");
    Ok(state.streams[index].count)
}

/// End the input streams `names` (every input stream not yet ended,
/// for `None`), as one write.
pub(crate) fn end_stream(
    k: &mut (impl Kernel + ?Sized),
    name: Option<&str>,
) -> Result<(), WriteError> {
    let index = match name {
        Some(name) => Some(resolve(k, name)?),
        None => None,
    };
    end_resolved(k, index)
}

/// [`end_stream`] of the stream `r` names.
pub(crate) fn end_stream_at(
    k: &mut (impl Kernel + ?Sized),
    r: &StreamRef,
) -> Result<(), WriteError> {
    let index = resolve_ref(k, r)?;
    end_resolved(k, Some(index))
}

/// End the input stream of that index (every input stream not yet
/// ended, for `None`), as one write.
fn end_resolved(k: &mut (impl Kernel + ?Sized), index: Option<usize>) -> Result<(), WriteError> {
    let indices: Vec<usize> = match index {
        Some(index) => {
            let state = crate::kernel::KernelInternals::streams_ref(k, SEAL).expect("resolved");
            let name = state.defs.streams[index].name.as_str();
            if state.defs.streams[index].producer.is_some() {
                return Err(refused(
                    name,
                    StreamRefusal::NotClosable {
                        reason: "it is a product stream, which ends when the streams its fold \
                                 reads end"
                            .into(),
                    },
                ));
            }
            if state.streams[index].ended {
                return Err(refused(name, StreamRefusal::Ended));
            }
            vec![index]
        }
        None => match crate::kernel::KernelInternals::streams_ref(k, SEAL) {
            Some(state) => state
                .defs
                .streams
                .iter()
                .zip(&state.streams)
                .enumerate()
                .filter(|(_, (d, s))| d.producer.is_none() && !s.ended)
                .map(|(i, _)| i)
                .collect(),
            None => return Ok(()),
        },
    };
    if indices.is_empty() {
        return Ok(());
    }
    write(k, Write::End(&indices)).map(|_| ())
}

/// Seed every carry not yet seeded, and with `restart` every carry
/// whose start or filled arguments read a `const`, from its starting
/// accumulator, and put its slots: what initialization does
/// (carried_folds.md §5.1).
pub(crate) fn seed(k: &mut (impl Kernel + ?Sized), restart: bool) -> Result<(), WriteError> {
    let Some(mut state) = take(k) else {
        return Ok(());
    };
    let defs = state.defs.clone();
    let mut seeded = Vec::new();
    for (c, def) in defs.carries.iter().enumerate() {
        if state.carries[c].acc.is_some() && !(restart && def.reads_const) {
            continue;
        }
        let init: Vec<Value> = def.init_outputs.iter().map(|o| pull_named(k, o)).collect();
        let data = &mut state.carries[c];
        if data.acc.is_some() {
            // A restart folds the elements appended from now on.
            data.folded = match def.sources.first() {
                Some(&(s, _)) => state.streams[s].count,
                None => 0,
            };
        }
        data.acc = Some(init.clone());
        data.start = init;
        data.prev = None;
        data.first = None;
        data.n = 0;
        seeded.push(c);
    }
    let writes: Vec<(String, Value)> = seeded
        .iter()
        .flat_map(|&c| acc_writes(&defs.carries[c], &state.carries[c]))
        .collect();
    put_back(k, state);
    for (name, value) in writes {
        put_named(k, &name, value)?;
    }
    Ok(())
}

/// Empty every stream and seed every carry again: `reset_inputs`, after
/// it put every default.
pub(crate) fn after_reset(k: &mut (impl Kernel + ?Sized)) {
    let Some(mut state) = take(k) else {
        return;
    };
    state.clear();
    put_back(k, state);
    let _ = seed(k, false);
}

/// The accumulator slots' writes of a carry: its leaves, or `None` on
/// every leaf when one has no value, as `fold` answers.
fn acc_writes(def: &CarryDef, data: &CarryData) -> Vec<(String, Value)> {
    let acc = data.acc.clone().unwrap_or_default();
    let none = acc.iter().any(|v| matches!(v, Value::None)) || acc.len() != def.acc_inputs.len();
    def.acc_inputs
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let v = if none { Value::None } else { acc[i].clone() };
            (name.clone(), v)
        })
        .collect()
}

/// Run one write over a copy of the state, and commit and put it only
/// when every carry succeeded.
fn write(k: &mut (impl Kernel + ?Sized), op: Write<'_>) -> Result<(), WriteError> {
    let Some(mut state) = take(k) else {
        return Err(refused("", StreamRefusal::Unknown { known: Vec::new() }));
    };
    if state.slots.is_none() {
        match Slots::of(k, &state.defs) {
            Ok(slots) => state.slots = Some(Arc::new(slots)),
            Err(e) => {
                put_back(k, state);
                return Err(e);
            }
        }
    }
    // What a failing write restores: a write only appends to the kept
    // columns, so each column's length, each stream's count and ended
    // flag, and the carries' states, which are a few values each.
    let saved_streams: Vec<(u64, bool, Vec<usize>)> = state
        .streams
        .iter()
        .map(|d| (d.count, d.ended, d.kept.iter().map(Vec::len).collect()))
        .collect();
    let saved_carries = state.carries.clone();
    let engine = k.engine();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        apply(k, &mut state, engine, op)
    }));
    let restore = |state: &mut StreamsState| {
        for (data, (count, ended, lens)) in state.streams.iter_mut().zip(&saved_streams) {
            data.count = *count;
            data.ended = *ended;
            for (column, &len) in data.kept.iter_mut().zip(lens) {
                column.truncate(len);
            }
        }
    };
    let touched = match outcome {
        Ok(Ok(touched)) => touched,
        Ok(Err(e)) => {
            restore(&mut state);
            state.carries = saved_carries;
            put_back(k, state);
            return Err(e);
        }
        Err(payload) => {
            restore(&mut state);
            state.carries = saved_carries;
            let name = state
                .defs
                .streams
                .first()
                .map(|s| s.name.clone())
                .unwrap_or_default();
            put_back(k, state);
            return Err(refused(
                &name,
                StreamRefusal::Advance {
                    reason: crate::kernel::panic_message(&payload),
                },
            ));
        }
    };
    // Trim each stream to what it keeps, once a column holds twice that,
    // so a trim moves each element once.
    for (def, data) in state.defs.streams.iter().zip(state.streams.iter_mut()) {
        for column in &mut data.kept {
            if column.len() >= 2 * def.keep + 8 {
                column.drain(..column.len() - def.keep);
            }
        }
    }
    let defs = state.defs.clone();
    let slots = state.slots.clone().expect("resolved above");
    let mut writes: Vec<(usize, Value)> = Vec::new();
    for (s, def) in defs.streams.iter().enumerate() {
        if !touched.streams[s] {
            continue;
        }
        let data = &state.streams[s];
        for ((column, values), &at) in def.columns.iter().zip(&data.kept).zip(&slots.kept[s]) {
            let lo = values.len().saturating_sub(def.keep);
            writes.push((at, list_value(&values[lo..], column.ty)));
        }
        writes.push((slots.count[s], Value::U64(data.count)));
        writes.push((slots.ended[s], Value::Bool(data.ended)));
    }
    for (c, def) in defs.carries.iter().enumerate() {
        if touched.carries[c] {
            let values = acc_writes(def, &state.carries[c]);
            writes.extend(
                slots.acc[c]
                    .iter()
                    .copied()
                    .zip(values.into_iter().map(|(_, v)| v)),
            );
        }
    }
    put_back(k, state);
    for (at, value) in writes {
        crate::kernel::KernelInternals::set_input_at(k, SEAL, at, value)?;
    }
    Ok(())
}

/// The write's effect on `state`: the new elements, every carry over
/// them in the cascade's order, the closes and the ends.
fn apply(
    k: &mut (impl Kernel + ?Sized),
    state: &mut StreamsState,
    engine: crate::Engine,
    op: Write<'_>,
) -> Result<Touched, WriteError> {
    let defs = state.defs.clone();
    let mut touched = Touched {
        streams: vec![false; defs.streams.len()],
        carries: vec![false; defs.carries.len()],
    };
    match op {
        Write::Append(batches) => {
            for (s, lists) in batches {
                let data = &mut state.streams[s];
                let added = lists.first().map_or(0, |l| l.len()) as u64;
                for (column, values) in data.kept.iter_mut().zip(lists) {
                    column.extend(values);
                }
                data.count += added;
                touched.streams[s] = true;
            }
        }
        Write::Close(s) => {
            let c = defs.streams[s].producer.expect("a product stream");
            close_open(state, &defs, c, s);
            touched.streams[s] = true;
            touched.carries[c] = true;
        }
        Write::End(indices) => {
            for &s in indices {
                state.streams[s].ended = true;
                touched.streams[s] = true;
            }
        }
    }
    // Every carry, in the cascade's order: a carry over a product stream
    // comes after the carry that fills it.
    for (c, def) in defs.carries.iter().enumerate() {
        let sources: Vec<usize> = {
            let mut s: Vec<usize> = def.sources.iter().map(|&(s, _)| s).collect();
            s.dedup();
            s
        };
        if !sources.iter().any(|&s| touched.streams[s]) {
            continue;
        }
        touched.carries[c] = true;
        let available = sources
            .iter()
            .map(|&s| state.streams[s].count)
            .min()
            .unwrap_or(0);
        let from = state.carries[c].folded;
        if available > from {
            // Every tuple from `from` must still be kept.
            for &s in &sources {
                if state.streams[s].first_kept() > from {
                    return Err(refused(
                        &defs.streams[s].name,
                        StreamRefusal::ZipBehind {
                            lagging: defs.streams[s].name.clone(),
                        },
                    ));
                }
            }
            let cascade: Vec<Value> = def
                .cascade_outputs
                .iter()
                .map(|o| pull_named(k, o))
                .collect();
            if state.carries[c].acc.is_none() {
                let init: Vec<Value> = def.init_outputs.iter().map(|o| pull_named(k, o)).collect();
                state.carries[c].acc = Some(init.clone());
                state.carries[c].start = init;
            }
            advance(k, state, &defs, c, from, available, &cascade, engine)?;
            if let CarryForm::Segmented { product, .. } = def.form {
                touched.streams[product] = true;
            }
        }
        // The end: once every source has ended, a segmented carry
        // flushes its open segment, and its product stream ends.
        let ended = sources.iter().all(|&s| state.streams[s].ended);
        if ended && !state.carries[c].flushed {
            state.carries[c].flushed = true;
            if let CarryForm::Segmented { product, .. } = def.form {
                if state.carries[c].n > 0 {
                    close_open(state, &defs, c, product);
                }
                state.streams[product].ended = true;
                touched.streams[product] = true;
            }
        }
    }
    Ok(touched)
}

/// Append the open segment's accumulator to the product stream `s` and
/// start the next segment at the starting accumulator.
fn close_open(state: &mut StreamsState, defs: &StreamDefs, c: usize, s: usize) {
    let data = &mut state.carries[c];
    let acc = data.acc.clone().unwrap_or_default();
    let none = acc.iter().any(|v| matches!(v, Value::None));
    let product = &mut state.streams[s];
    for (i, column) in product.kept.iter_mut().enumerate() {
        column.push(if none {
            Value::None
        } else {
            acc.get(i).cloned().unwrap_or(Value::None)
        });
    }
    product.count += 1;
    let _ = defs;
    data.acc = Some(data.start.clone());
    data.n = 0;
    data.first = None;
}

/// The lists of the fold's reads, for the source tuples `positions`.
fn read_lists(
    state: &StreamsState,
    defs: &StreamDefs,
    c: usize,
    positions: std::ops::Range<u64>,
) -> Vec<Value> {
    let def = &defs.carries[c];
    def.sources
        .iter()
        .map(|&(s, col)| {
            let data = &state.streams[s];
            let first = data.first_kept();
            let column = &data.kept[col];
            let lo = (positions.start - first) as usize;
            let hi = (positions.end - first) as usize;
            list_value(&column[lo..hi], defs.streams[s].columns[col].ty)
        })
        .collect()
}

/// Fold the source tuples `positions` into the accumulator `acc`.
fn fold_into(
    fold: &FoldProgram,
    acc: &mut Vec<Value>,
    reads: Vec<Value>,
    cascade: &[Value],
    engine: crate::Engine,
    bodies: &mut BodyKernels,
) {
    let mut inputs: Vec<Value> = acc.clone();
    inputs.extend(reads);
    inputs.extend(cascade.iter().cloned());
    let mut out = vec![Value::None; acc.len()];
    fold.fold_from(&inputs, engine, bodies, &mut out);
    *acc = out;
}

/// Advance carry `c` over its source tuples `from .. to`.
#[allow(clippy::too_many_arguments)]
fn advance(
    k: &mut (impl Kernel + ?Sized),
    state: &mut StreamsState,
    defs: &StreamDefs,
    c: usize,
    from: u64,
    to: u64,
    cascade: &[Value],
    engine: crate::Engine,
) -> Result<(), WriteError> {
    let def = &defs.carries[c];
    match &def.form {
        CarryForm::Growing => {
            let reads = read_lists(state, defs, c, from..to);
            let mut acc = state.carries[c].acc.take().unwrap_or_default();
            fold_into(
                &def.fold,
                &mut acc,
                reads,
                cascade,
                engine,
                &mut state.bodies,
            );
            state.carries[c].acc = Some(acc);
        }
        CarryForm::Sliding { n, unstep } => {
            let n = *n as u64;
            match unstep {
                None => {
                    // Re-fold the last `n` from the start: exact.
                    let lo = to.saturating_sub(n);
                    let reads = read_lists(state, defs, c, lo..to);
                    let mut acc = state.carries[c].start.clone();
                    fold_into(
                        &def.fold,
                        &mut acc,
                        reads,
                        cascade,
                        engine,
                        &mut state.bodies,
                    );
                    state.carries[c].acc = Some(acc);
                }
                Some(unstep) => {
                    for i in from..to {
                        let mut acc = state.carries[c].acc.take().unwrap_or_default();
                        let reads = read_lists(state, defs, c, i..i + 1);
                        fold_into(
                            &def.fold,
                            &mut acc,
                            reads,
                            cascade,
                            engine,
                            &mut state.bodies,
                        );
                        if i >= n {
                            let reads = read_lists(state, defs, c, i - n..i - n + 1);
                            fold_into(unstep, &mut acc, reads, cascade, engine, &mut state.bodies);
                        }
                        if (i + 1) % n == 0 {
                            // Re-anchor: the last `n`, folded from the start.
                            let lo = (i + 1).saturating_sub(n);
                            let reads = read_lists(state, defs, c, lo..i + 1);
                            acc = state.carries[c].start.clone();
                            fold_into(
                                &def.fold,
                                &mut acc,
                                reads,
                                cascade,
                                engine,
                                &mut state.bodies,
                            );
                        }
                        state.carries[c].acc = Some(acc);
                    }
                }
            }
        }
        CarryForm::Segmented { product, split } => {
            let product = *product;
            let consts: Vec<Value> = match split {
                Split::Program(p) => p.consts.iter().map(|o| pull_named(k, o)).collect(),
                Split::Constant(_) => Vec::new(),
            };
            let mut run_from = from;
            for i in from..to {
                let closes = match split {
                    Split::Constant(b) => *b && state.carries[c].prev.is_some(),
                    Split::Program(p) => match &state.carries[c].prev {
                        None => false,
                        Some(_) => evaluate_split(p, state, c, i, engine, &consts)?,
                    },
                };
                if closes {
                    // Fold the run before the boundary, then close.
                    if i > run_from {
                        let reads = read_lists(state, defs, c, run_from..i);
                        let mut acc = state.carries[c].acc.take().unwrap_or_default();
                        fold_into(
                            &def.fold,
                            &mut acc,
                            reads,
                            cascade,
                            engine,
                            &mut state.bodies,
                        );
                        state.carries[c].acc = Some(acc);
                    }
                    run_from = i;
                    close_open(state, defs, c, product);
                }
                let tuple = tuple_of(state, defs, c, i);
                let data = &mut state.carries[c];
                if data.first.is_none() {
                    data.first = Some(tuple.clone());
                }
                data.n += 1;
                data.prev = Some(tuple);
                // A split that reads the accumulator sees it after each
                // element, so the run is folded one element at a time.
                if matches!(split, Split::Program(p) if p.acc.is_some()) {
                    let reads = read_lists(state, defs, c, i..i + 1);
                    let mut acc = state.carries[c].acc.take().unwrap_or_default();
                    fold_into(
                        &def.fold,
                        &mut acc,
                        reads,
                        cascade,
                        engine,
                        &mut state.bodies,
                    );
                    state.carries[c].acc = Some(acc);
                    run_from = i + 1;
                }
            }
            if to > run_from {
                let reads = read_lists(state, defs, c, run_from..to);
                let mut acc = state.carries[c].acc.take().unwrap_or_default();
                fold_into(
                    &def.fold,
                    &mut acc,
                    reads,
                    cascade,
                    engine,
                    &mut state.bodies,
                );
                state.carries[c].acc = Some(acc);
            }
        }
    }
    state.carries[c].folded = to;
    Ok(())
}

/// The carry's source tuple at `position`, per source column.
fn tuple_of(state: &StreamsState, defs: &StreamDefs, c: usize, position: u64) -> Vec<Value> {
    defs.carries[c]
        .sources
        .iter()
        .map(|&(s, col)| {
            let data = &state.streams[s];
            data.kept[col][(position - data.first_kept()) as usize].clone()
        })
        .collect()
}

/// Whether the split answers `true` for the element at `position`.
fn evaluate_split(
    p: &SplitProgram,
    state: &mut StreamsState,
    c: usize,
    position: u64,
    engine: crate::Engine,
    consts: &[Value],
) -> Result<bool, WriteError> {
    let defs = state.defs.clone();
    let cur = tuple_of(state, &defs, c, position);
    let data = state.carries[c].clone();
    let program = p
        .body
        .program_on(engine)
        .unwrap_or_else(|_| p.interpreted.clone());
    let answer = state.bodies.with_indexed(&program, engine, |kernel, _| {
        let set = |kernel: &mut dyn Kernel, name: &str, v: Value| {
            if let Some(i) = crate::kernel::KernelInternals::input_index(kernel, SEAL, name) {
                crate::kernel::KernelInternals::set_input_at(kernel, SEAL, i, v)
                    .unwrap_or_else(|e| panic!("{}: input `{name}`: {e}", p.label));
            }
        };
        for (name, v) in p.cur.iter().zip(&cur) {
            set(kernel, name, v.clone());
        }
        if let (Some(names), Some(prev)) = (&p.prev, &data.prev) {
            for (name, v) in names.iter().zip(prev) {
                set(kernel, name, v.clone());
            }
        }
        if let Some(names) = &p.first {
            let first = data.first.clone().unwrap_or_else(|| cur.clone());
            for (name, v) in names.iter().zip(first) {
                set(kernel, name, v);
            }
        }
        if let (Some(names), Some(acc)) = (&p.acc, &data.acc) {
            for (name, v) in names.iter().zip(acc) {
                set(kernel, name, v.clone());
            }
        }
        if let Some(n) = &p.n {
            set(kernel, n, Value::U64(data.n));
        }
        if let Some(pos) = &p.pos {
            set(kernel, pos, Value::U64(position));
        }
        for (name, v) in p.consts.iter().zip(consts) {
            set(kernel, name, v.clone());
        }
        if !kernel.const_inits().is_empty() {
            kernel.init().unwrap_or_else(|e| panic!("{}: {e}", p.label));
        }
        match crate::kernel::KernelInternals::output_index(kernel, SEAL, &p.output) {
            Some(i) => crate::kernel::KernelInternals::pull_at(kernel, SEAL, i),
            None => Value::None,
        }
    });
    Ok(matches!(answer, Value::Bool(true)))
}

/// The refusal of a host write to a slot a stream owns.
pub(crate) fn owned_slot(name: &str) -> WriteError {
    refused(name, StreamRefusal::OwnedSlot)
}
