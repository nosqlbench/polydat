// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Streams and carried folds (carried_folds.md §2 to §3.11).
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
//!
//! # Shared streams
//!
//! A `shared x: stream(T, …) := []` is a register the scope that
//! declares it owns (§3.11). Its state, with the carries over it and
//! the product streams they make, lives in one `StreamCell`, and every
//! slot it owns is bound to a `shared` cell the stream cell publishes,
//! so every fork of the scope and every kernel built under it reads that
//! one state, live, through the cell revision check every engine makes
//! for any `shared` register.
//!
//! The kernel that declares the stream writes it directly. Every other
//! kernel attached to the cell, a fork or a kernel built under the
//! scope on any path, is a writer: its appends go to an `Outbox` of
//! its own, which holds the elements as they were appended. Publishing
//! hands the outbox to the cell's inbox under the cell's lock and runs
//! no program code; it has two triggers, [`Kernel::commit_write_throughs`]
//! and the outbox's `Drop`. A published contribution is applied, once,
//! as one write through the owner's cascade, by whichever of the
//! publishing commit or a reader's cell check takes the lock first.
//!
//! [`Kernel::commit_write_throughs`]: crate::kernel::Kernel::commit_write_throughs

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use crate::ast::{PortType, SliceArc, Value};
use crate::iteration::comprehension::runtime::IndexedTuples;
use crate::kernel::{Kernel, SEAL, SharedCell, WriteError};
use crate::library::fold::{FoldProgram, FoldSession};
use crate::library::tile_render::BodyKernels;

mod kept;
use kept::KeptColumn;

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
    /// The stream is a `shared` stream of the scope that declares it
    /// (§3.11), and only the kernel that declares it ends it or closes
    /// its segments: a fork of the scope, or a kernel built under it,
    /// contributes by appending.
    NotOwner,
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
                    "it is no stream of this kernel, nor a `shared` stream of a scope around it; \
                     its streams are {known:?}"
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
            StreamRefusal::NotOwner => write!(
                f,
                "it is a `shared` stream of the scope that declares it, which only the kernel \
                 that declares it ends or closes; a fork of the scope or a kernel built under it \
                 appends, and its appends reach the stream when it commits \
                 (`Kernel::commit_write_throughs`) or is dropped (carried_folds.md §3.11)"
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
    /// Whether its state lives in the scope's [`StreamCell`]: a `shared`
    /// input stream, or the product stream of a carry over one.
    pub(crate) shared: bool,
    /// The slot that counts the contributions a `shared` input stream
    /// discarded after its end (`stream_dropped`).
    pub(crate) dropped_input: Option<String>,
    /// Whether it is a distributed `shared` stream (§3.12): every kernel
    /// built under the scope folds its own elements, and the scope
    /// combines the accumulators each sends.
    pub(crate) distributed: bool,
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
    /// For a fold over a distributed stream, its combine (§3.12).
    pub(crate) combine: Option<Combine>,
}

/// The combine of a fold over a distributed stream: its step over two
/// accumulators, whose source is the leaves of one accumulator a writer
/// sends.
pub(crate) struct Combine {
    pub(crate) fold: Arc<FoldProgram>,
    /// The outputs its filled arguments are pulled from.
    pub(crate) cascade_outputs: Vec<String>,
    /// The hidden list inputs its source reads, one per leaf, by name:
    /// what the fold's reads are matched to.
    pub(crate) inputs: Vec<String>,
    /// The outputs the fold's value is read by, one per leaf: the names a
    /// kernel built under the scope reads its own instance's value by.
    pub(crate) value_outputs: Vec<String>,
}

impl CarryDef {
    /// The outputs a write pulls for this carry: its start's leaves, its
    /// filled arguments, and the `const`s its split reads. Each is a
    /// constant (§3.7), which a [`StreamCell`] takes once from the
    /// kernel that declares it.
    fn constant_outputs(&self) -> impl Iterator<Item = &String> {
        let split: &[String] = match &self.form {
            CarryForm::Segmented {
                split: Split::Program(p),
                ..
            } => &p.consts,
            _ => &[],
        };
        let combine: &[String] = match &self.combine {
            Some(c) => &c.cascade_outputs,
            None => &[],
        };
        self.init_outputs
            .iter()
            .chain(&self.cascade_outputs)
            .chain(split)
            .chain(combine)
    }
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
                || s.dropped_input.as_deref() == Some(input)
                || s.columns.iter().any(|c| c.kept_input == input)
        }) || self.carries.iter().any(|c| {
            c.acc_inputs.iter().any(|a| a == input)
                || c.combine
                    .as_ref()
                    .is_some_and(|m| m.inputs.iter().any(|a| a == input))
        })
    }

    /// Every input the streams and carries own.
    pub(crate) fn owned_inputs(&self) -> Vec<&str> {
        let mut out: Vec<&str> = Vec::new();
        for s in &self.streams {
            out.extend(s.columns.iter().map(|c| c.kept_input.as_str()));
            out.push(&s.count_input);
            out.push(&s.ended_input);
            out.extend(s.dropped_input.as_deref());
        }
        for c in &self.carries {
            out.extend(c.acc_inputs.iter().map(String::as_str));
            if let Some(m) = &c.combine {
                out.extend(m.inputs.iter().map(String::as_str));
            }
        }
        out
    }

    fn index_of(&self, name: &str) -> Option<usize> {
        self.streams.iter().position(|s| s.name == name)
    }

    fn names(&self) -> Vec<String> {
        self.streams.iter().map(|s| s.name.clone()).collect()
    }

    /// Whether carry `c` reads a `shared` stream, so its state is the
    /// scope's cell's.
    fn carry_shared(&self, c: usize) -> bool {
        self.carries[c]
            .sources
            .first()
            .is_some_and(|&(s, _)| self.streams[s].shared)
    }

    /// The carries whose source is stream `s`, in cascade order.
    fn carries_over(&self, s: usize) -> Vec<usize> {
        (0..self.carries.len())
            .filter(|&c| {
                self.carries[c]
                    .sources
                    .first()
                    .is_some_and(|&(t, _)| t == s)
            })
            .collect()
    }

    /// Whether any stream of the program is `shared`.
    fn has_shared(&self) -> bool {
        self.streams.iter().any(|s| s.shared)
    }
}

/// One stream's state in one kernel.
#[derive(Debug, Clone)]
struct StreamData {
    count: u64,
    ended: bool,
    /// Per column, the kept elements and those a write has not trimmed
    /// yet, oldest first: positions `count - len .. count`, in a buffer
    /// the stream appends to in place and publishes views of
    /// (carried_folds.md §4.1).
    kept: Vec<KeptColumn>,
}

impl StreamData {
    fn first_kept(&self) -> u64 {
        self.count - self.kept.first().map_or(0, KeptColumn::len) as u64
    }
}

/// One carry's state in one kernel.
#[derive(Debug, Default)]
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

impl Clone for CarryData {
    fn clone(&self) -> Self {
        CarryData {
            acc: self.acc.clone(),
            start: self.start.clone(),
            folded: self.folded,
            prev: self.prev.clone(),
            first: self.first.clone(),
            n: self.n,
            flushed: self.flushed,
        }
    }
}

impl CarryData {
    /// Copy into `self`, in its own storage, what a write may change of
    /// `source`: all but the start, which a write sets only for a carry
    /// it seeds, whose accumulator it leaves unset on a failure. What a
    /// write saves before it reaches the carry ([`save_carry`]), so a warm
    /// write allocates nothing for it.
    fn save_from(&mut self, source: &Self) {
        self.acc.clone_from(&source.acc);
        self.folded = source.folded;
        self.prev.clone_from(&source.prev);
        self.first.clone_from(&source.first);
        self.n = source.n;
        self.flushed = source.flushed;
    }

    /// Put back what [`Self::save_from`] saved in `saved`.
    fn restore_from(&mut self, saved: &mut Self) {
        std::mem::swap(&mut self.acc, &mut saved.acc);
        self.folded = saved.folded;
        std::mem::swap(&mut self.prev, &mut saved.prev);
        std::mem::swap(&mut self.first, &mut saved.first);
        self.n = saved.n;
        self.flushed = saved.flushed;
    }
}

/// What one carry keeps open across writes, beside its state: its
/// functions' body kernels, resolved once, and the constants and tuple
/// shape its writes read, so a write looks nothing up by name or hash.
/// None of it is state: a clone is empty, and each part is made again
/// on first use.
#[derive(Debug, Default)]
struct CarryRun {
    /// The step's, the inverse step's and the split's body kernels.
    fold: FoldSession,
    unstep: FoldSession,
    split: Option<SplitRun>,
    /// The values of the fold's filled arguments and of the `const`s its
    /// split reads: constants (§3.7), pulled at the first write after the
    /// state was made or seeded, which is when a `const` may change.
    cascade: Option<Vec<Value>>,
    split_consts: Option<Vec<Value>>,
    /// Per element of the fold's tuple, the index of its source among
    /// the carry's `sources`, when the comprehension is a read of one
    /// list or a zip of reads of lists, whose tuples are made from the
    /// kept columns directly ([`IndexedTuples::of_lists`]); `Some(None)`
    /// for any other comprehension, which is evaluated over the lists.
    /// One for the step and one for the inverse step ([`Step`]).
    clauses: [Option<Option<Vec<usize>>>; 2],
    /// The tuple the split reads, refilled per element.
    tuple: Vec<Value>,
}

impl Clone for CarryRun {
    fn clone(&self) -> Self {
        Self::default()
    }
}

/// A split's body kernel and its ports on it, found once.
struct SplitRun {
    kernel: Box<dyn Kernel>,
    cur: Vec<Option<usize>>,
    prev: Option<Vec<Option<usize>>>,
    first: Option<Vec<Option<usize>>>,
    acc: Option<Vec<Option<usize>>>,
    n: Option<usize>,
    pos: Option<usize>,
    consts: Vec<Option<usize>>,
    output: Option<usize>,
    /// Whether the body initializes (a `const` of its own), which it
    /// does before each element.
    initializes: bool,
}

impl std::fmt::Debug for SplitRun {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SplitRun").finish_non_exhaustive()
    }
}

/// What a write reuses from one write to the next: what it saves to
/// undo a failure, what it reached, and the slot writes it makes. None
/// of it is state: a clone is empty.
#[derive(Debug, Default)]
struct Scratch {
    saved_streams: Vec<(u64, bool)>,
    /// Per carry, its state before the write, saved when the write first
    /// reaches it (`saved_mask`).
    saved_carries: Vec<CarryData>,
    saved_mask: Vec<bool>,
    touched_streams: Vec<bool>,
    touched_carries: Vec<bool>,
    writes: Vec<(Owned, Value)>,
}

impl Clone for Scratch {
    fn clone(&self) -> Self {
        Self::default()
    }
}

/// The data of a set of streams and carries: a kernel's own, or a
/// [`StreamCell`]'s. A clone copies it, with body kernels of its own.
#[derive(Debug, Clone)]
struct Data {
    streams: Vec<StreamData>,
    carries: Vec<CarryData>,
    runs: Vec<CarryRun>,
    bodies: BodyKernels,
    scratch: Scratch,
}

impl Data {
    /// Every stream empty, every carry unseeded.
    fn new(defs: &StreamDefs) -> Self {
        Self {
            streams: defs
                .streams
                .iter()
                .map(|s| StreamData {
                    count: 0,
                    ended: false,
                    kept: s
                        .columns
                        .iter()
                        .map(|c| KeptColumn::new(c.ty, s.keep))
                        .collect(),
                })
                .collect(),
            carries: vec![CarryData::default(); defs.carries.len()],
            runs: vec![CarryRun::default(); defs.carries.len()],
            bodies: BodyKernels::default(),
            scratch: Scratch::default(),
        }
    }

    /// Forget the constants every carry pulled: a seed, which a `const`
    /// may have changed before.
    fn forget_constants(&mut self) {
        for run in &mut self.runs {
            run.cascade = None;
            run.split_consts = None;
        }
    }
}

/// The streams of one kernel: the program's definitions, this state's
/// data, the cell of the `shared` streams it declares, and the outboxes
/// of the `shared` streams it writes as a writer.
///
/// A clone is a fork's (carried_folds.md §5.3, §3.11.2): a copy of the
/// kernel's own streams, with body kernels of its own; the same cell,
/// which the fork reads and writes as a writer, not as the declaring
/// kernel; and no outbox, so nothing the original had appended is
/// delivered twice.
#[derive(Debug)]
pub struct StreamsState {
    defs: Arc<StreamDefs>,
    data: Data,
    /// The input positions of the slots the streams and carries own,
    /// resolved on the kernel at its first write: a program's, so a fork
    /// and a reset keep them.
    slots: Option<Arc<Slots>>,
    /// The cell of the `shared` streams the program declares.
    cell: Option<Arc<StreamCell>>,
    /// Whether this kernel is the one that declares them, which writes
    /// the cell directly, seeds it and ends its streams, rather than a
    /// fork of it, which writes through an outbox.
    owner: bool,
    /// The contributions this kernel has appended and not yet published,
    /// one per `shared` stream it writes.
    outboxes: Vec<Outbox>,
    /// The kernel's instance of each distributed stream of a scope it is
    /// built under, or of its own scope's for a fork (§3.12).
    instances: Vec<Instance>,
    /// The product streams of the kernel's own program that feed a
    /// `shared` stream of a scope around it (§3.11.6).
    feeds: Vec<Feed>,
}

/// A product stream of a kernel's own program named as a `shared` input
/// stream of a scope around the kernel (carried_folds.md §3.11.6): the
/// products its segmented fold closes are the elements the kernel
/// contributes to that stream, each to the kernel's outbox for it at the
/// write that closes it; the end of the kernel's scope (its drop, or
/// `release_child`) contributes the open segment, if it holds an
/// element.
#[derive(Debug, Clone)]
struct Feed {
    /// The product stream, of the kernel's own streams.
    product: usize,
    /// The carry that makes it.
    carry: usize,
    /// The scope's stream: its cell, and its index there.
    cell: Arc<StreamCell>,
    stream: usize,
    /// Whether the open segment is another kernel's to contribute: a
    /// fork's, which copies the open segment of the kernel it was forked
    /// from, until its first write starts its own (§3.11.6).
    inherited: bool,
}

impl Clone for StreamsState {
    fn clone(&self) -> Self {
        Self {
            defs: self.defs.clone(),
            data: self.data.clone(),
            slots: self.slots.clone(),
            cell: self.cell.clone(),
            owner: false,
            outboxes: Vec::new(),
            instances: self.instances.iter().map(Instance::fork).collect(),
            feeds: self
                .feeds
                .iter()
                .map(|f| Feed {
                    inherited: true,
                    ..f.clone()
                })
                .collect(),
        }
    }
}

impl Drop for StreamsState {
    /// The end of the kernel's scope: the open segment of each fold that
    /// feeds a scope's stream, when it holds an element, goes to the
    /// kernel's outbox as a final product, an append of the accumulator
    /// already computed, which runs no step; then each outbox's own drop
    /// publishes it (§3.10.2, §3.11.5).
    fn drop(&mut self) {
        self.flush_feeds();
    }
}

/// The outbox among `outboxes` for stream `stream` of `cell`, made when
/// there is none.
fn outbox_for<'a>(
    outboxes: &'a mut Vec<Outbox>,
    cell: &Arc<StreamCell>,
    stream: usize,
) -> &'a mut Outbox {
    let at = match outboxes
        .iter()
        .position(|o| Arc::ptr_eq(&o.cell, cell) && o.stream == stream)
    {
        Some(at) => at,
        None => {
            outboxes.push(Outbox::new(cell.clone(), stream));
            outboxes.len() - 1
        }
    };
    &mut outboxes[at]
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
    /// The input position of `owned`.
    #[inline]
    fn at(&self, owned: Owned) -> usize {
        match owned {
            Owned::Kept(s, col) => self.kept[s][col],
            Owned::Count(s) => self.count[s],
            Owned::Ended(s) => self.ended[s],
            Owned::Acc(c, j) => self.acc[c][j],
        }
    }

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
    /// A new state over `defs`: every stream empty, every carry unseeded,
    /// declared by this kernel. The cell of its `shared` streams is
    /// made by [`own_cell`], once the kernel's slots have their cells.
    pub(crate) fn new(defs: Arc<StreamDefs>) -> Self {
        Self {
            data: Data::new(&defs),
            defs,
            slots: None,
            cell: None,
            owner: true,
            outboxes: Vec::new(),
            instances: Vec::new(),
            feeds: Vec::new(),
        }
    }

    /// Put each feeding fold's open segment, when it holds an element and
    /// is this kernel's to contribute, into the outbox for the scope's
    /// stream as a final product: the accumulator as it stands, with no
    /// step run. Answers the carries whose open segment it took, which
    /// the caller starts again or drops with the kernel.
    fn flush_feeds(&mut self) -> Vec<usize> {
        let StreamsState {
            data,
            outboxes,
            feeds,
            ..
        } = self;
        let mut flushed = Vec::new();
        for feed in feeds.iter() {
            let carry = &data.carries[feed.carry];
            if feed.inherited || carry.n == 0 {
                continue;
            }
            let Some(acc) = &carry.acc else {
                continue;
            };
            let none = acc.iter().any(|v| matches!(v, Value::None));
            outbox_for(outboxes, &feed.cell, feed.stream).push_one(acc, none);
            flushed.push(feed.carry);
        }
        flushed
    }

    /// The state of a kernel whose program declares no stream, which
    /// writes a `shared` stream of a scope around it: outboxes alone.
    fn writer_only() -> Self {
        Self::new(Arc::new(StreamDefs::default()))
    }

    /// The program's definitions.
    pub(crate) fn defs(&self) -> &Arc<StreamDefs> {
        &self.defs
    }

    /// Back to a new state: what `reset_inputs` and `reset_to_program`
    /// leave of the kernel's own streams. The cell, whose register is
    /// the scope's, and the outboxes, which hold contributions to
    /// registers of a scope around this one, are kept.
    pub(crate) fn clear(&mut self) {
        self.data = Data::new(&self.defs);
    }

    /// The same streams as a view of the same scope: the kernel's own
    /// streams empty, the cell shared, no outbox. What a scope snapshot
    /// holds (`PolydatKernel::cell_scope_snapshot`).
    pub(crate) fn scope_view(&self) -> Self {
        Self {
            defs: self.defs.clone(),
            data: Data::new(&self.defs),
            slots: self.slots.clone(),
            cell: self.cell.clone(),
            owner: false,
            outboxes: Vec::new(),
            instances: self.instances.iter().map(Instance::fork).collect(),
            feeds: Vec::new(),
        }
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
    /// Whether it is a `shared` stream of the scope (carried_folds.md
    /// §3.11), or the product stream of a fold over one: its state is
    /// the scope's, which every fork and every kernel built under the
    /// scope reads.
    pub shared: bool,
    /// For a `shared` input stream: how many contributions were applied
    /// to it, each one write through its cascade.
    pub contributions: u64,
    /// For a `shared` input stream: how many contributions failed when
    /// they were applied, and were not.
    pub failed: u64,
    /// For a `shared` input stream: how many contributions arrived after
    /// its end from a writer's drop, and were discarded
    /// (`stream_dropped`).
    pub dropped: u64,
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

/// How many elements `batch`, a list of element type `ty` or one value
/// of it, holds; `None` when it is neither.
fn batch_len(batch: &Value, ty: PortType) -> Option<usize> {
    Some(match (batch, ty) {
        (Value::VecU64(v), PortType::U64) => v.len(),
        (Value::VecI64(v), PortType::I64) => v.len(),
        (Value::VecF64(v), PortType::F64) => v.len(),
        (Value::VecBool(v), PortType::Bool) => v.len(),
        (Value::VecStr(v), PortType::Str) => v.len(),
        (Value::U64(_), PortType::U64)
        | (Value::I64(_), PortType::I64)
        | (Value::F64(_), PortType::F64)
        | (Value::Bool(_), PortType::Bool)
        | (Value::Str(_), PortType::Str) => 1,
        _ => return None,
    })
}

/// How many elements an admitted batch holds ([`batch_len`]).
fn len_of(batch: &Value) -> usize {
    match batch {
        Value::VecU64(v) => v.len(),
        Value::VecI64(v) => v.len(),
        Value::VecF64(v) => v.len(),
        Value::VecBool(v) => v.len(),
        Value::VecStr(v) => v.len(),
        _ => 1,
    }
}

/// An admitted batch as a list: itself, or the list of its one value.
fn as_list(batch: &Value) -> Value {
    match batch {
        Value::U64(x) => Value::VecU64(SliceArc::from_vec(vec![*x])),
        Value::I64(x) => Value::VecI64(SliceArc::from_vec(vec![*x])),
        Value::F64(x) => Value::VecF64(SliceArc::from_vec(vec![*x])),
        Value::Bool(x) => Value::VecBool(SliceArc::from_vec(vec![*x])),
        Value::Str(x) => Value::VecStr(SliceArc::from_vec(vec![x.clone()])),
        list => list.clone(),
    }
}

/// A writer's appends to one column since its last publish, in the
/// column's own type.
#[derive(Debug, Clone)]
enum Elements {
    U64(Vec<u64>),
    I64(Vec<i64>),
    F64(Vec<f64>),
    Bool(Vec<bool>),
    Str(Vec<Arc<str>>),
}

impl Elements {
    fn new(ty: PortType) -> Self {
        match ty {
            PortType::U64 => Elements::U64(Vec::new()),
            PortType::I64 => Elements::I64(Vec::new()),
            PortType::F64 => Elements::F64(Vec::new()),
            PortType::Bool => Elements::Bool(Vec::new()),
            _ => Elements::Str(Vec::new()),
        }
    }

    fn len(&self) -> usize {
        match self {
            Elements::U64(v) => v.len(),
            Elements::I64(v) => v.len(),
            Elements::F64(v) => v.len(),
            Elements::Bool(v) => v.len(),
            Elements::Str(v) => v.len(),
        }
    }

    /// Append an admitted batch of the column's type.
    fn extend(&mut self, batch: &Value) {
        match (self, batch) {
            (Elements::U64(v), Value::VecU64(b)) => v.extend_from_slice(b),
            (Elements::U64(v), Value::U64(x)) => v.push(*x),
            (Elements::I64(v), Value::VecI64(b)) => v.extend_from_slice(b),
            (Elements::I64(v), Value::I64(x)) => v.push(*x),
            (Elements::F64(v), Value::VecF64(b)) => v.extend_from_slice(b),
            (Elements::F64(v), Value::F64(x)) => v.push(*x),
            (Elements::Bool(v), Value::VecBool(b)) => v.extend_from_slice(b),
            (Elements::Bool(v), Value::Bool(x)) => v.push(*x),
            (Elements::Str(v), Value::VecStr(b)) => v.extend_from_slice(b),
            (Elements::Str(v), Value::Str(x)) => v.push(x.clone()),
            _ => debug_assert!(false, "a batch the write admitted"),
        }
    }

    /// Append one element, the type's zero when `leaf` is no value of
    /// it.
    fn push_leaf(&mut self, leaf: &Value) {
        match self {
            Elements::U64(v) => v.push(match leaf {
                Value::U64(x) => *x,
                _ => 0,
            }),
            Elements::I64(v) => v.push(match leaf {
                Value::I64(x) => *x,
                _ => 0,
            }),
            Elements::F64(v) => v.push(match leaf {
                Value::F64(x) => *x,
                _ => 0.0,
            }),
            Elements::Bool(v) => v.push(matches!(leaf, Value::Bool(true))),
            Elements::Str(v) => v.push(match leaf {
                Value::Str(x) => x.clone(),
                _ => Arc::from(""),
            }),
        }
    }

    /// The elements as a list value, leaving `self` empty.
    fn take_list(&mut self) -> Value {
        match self {
            Elements::U64(v) => Value::VecU64(SliceArc::from_vec(std::mem::take(v))),
            Elements::I64(v) => Value::VecI64(SliceArc::from_vec(std::mem::take(v))),
            Elements::F64(v) => Value::VecF64(SliceArc::from_vec(std::mem::take(v))),
            Elements::Bool(v) => Value::VecBool(SliceArc::from_vec(std::mem::take(v))),
            Elements::Str(v) => Value::VecStr(SliceArc::from_vec(std::mem::take(v))),
        }
    }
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
    /// Append the batches, each `(stream, columns)` with one batch per
    /// member of the stream, in member order: a list of the member's
    /// type, or one value of it, all of one length.
    Append(Vec<(usize, Vec<Value>)>),
    /// [`Write::Append`] of one batch to a stream of one member: the
    /// common write, which allocates nothing.
    AppendOne(usize, Value),
    /// Close the open segment of the carry that makes this stream.
    Close(usize),
    /// End these input streams.
    End(&'a [usize]),
}

/// One slot a write puts, by what owns it.
#[derive(Debug, Clone, Copy)]
enum Owned {
    Kept(usize, usize),
    Count(usize),
    Ended(usize),
    Acc(usize, usize),
}

fn take(k: &mut (impl Kernel + ?Sized)) -> Option<Box<StreamsState>> {
    crate::kernel::KernelInternals::take_streams(k, SEAL)
}

fn put_back(k: &mut (impl Kernel + ?Sized), state: Box<StreamsState>) {
    crate::kernel::KernelInternals::put_streams(k, SEAL, state)
}

fn view(k: &(impl Kernel + ?Sized)) -> Option<&StreamsState> {
    crate::kernel::KernelInternals::streams_ref(k, SEAL)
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

/// The info of stream `s` of `defs` over its data `data`.
fn info_of(def: &StreamDef, data: &StreamData) -> StreamInfo {
    StreamInfo {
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
        shared: def.shared,
        contributions: 0,
        failed: 0,
        dropped: 0,
    }
}

/// The info of stream `s` of a cell, from under its lock.
fn cell_info(def: &StreamDef, inner: &CellInner, s: usize) -> StreamInfo {
    let mut info = info_of(def, &inner.data.streams[s]);
    info.contributions = inner.applied[s];
    info.failed = inner.failed[s];
    info.dropped = inner.dropped[s];
    info
}

/// The streams `k` writes, listed: its own from its state, the `shared`
/// ones it declares from their cell, then the `shared` input streams of
/// the scopes around it that it may append to, from theirs.
pub(crate) fn streams(k: &(impl Kernel + ?Sized)) -> Vec<StreamInfo> {
    let mut out: Vec<StreamInfo> = Vec::new();
    if let Some(state) = view(k) {
        let cell = state.cell.as_ref().map(|c| c.lock());
        for (s, def) in state.defs.streams.iter().enumerate() {
            out.push(match (&cell, def.shared) {
                (Some(inner), true) => cell_info(def, inner, s),
                _ => info_of(def, &state.data.streams[s]),
            });
        }
    }
    for entry in k.cells_in_scope() {
        let Some(name) = entry.name.strip_prefix("__stream_count_") else {
            continue;
        };
        if out.iter().any(|i| i.name == name) {
            continue;
        }
        let Some(cell) = entry.cell.stream_cell() else {
            continue;
        };
        if let Some(s) = cell.defs.index_of(name) {
            let inner = cell.lock();
            out.push(cell_info(&cell.defs.streams[s], &inner, s));
        }
    }
    out
}

/// Whether `input` is a slot a stream of `k` owns.
pub(crate) fn owns(k: &(impl Kernel + ?Sized), input: &str) -> bool {
    view(k).is_some_and(|s| s.defs.owns(input))
}

/// The slots the streams of `k` own, by name: what a binder never binds
/// to a cell of a scope around `k`, as it binds no name `k` declares
/// itself.
pub(crate) fn owned_inputs(k: &(impl Kernel + ?Sized)) -> Vec<String> {
    view(k).map_or_else(Vec::new, |s| {
        s.defs
            .owned_inputs()
            .into_iter()
            .map(str::to_string)
            .collect()
    })
}

/// Where a write of the stream `name` goes, as `k` resolves it.
enum Target {
    /// A stream of `k`'s own, by its index.
    Own(usize),
    /// A `shared` stream `k` declares and owns.
    Cell(Arc<StreamCell>, usize),
    /// A `shared` stream `k` writes as a writer through the outbox it
    /// already holds, by its index among `k`'s outboxes.
    Outbox(usize),
    /// A `shared` stream `k` writes as a writer and holds no outbox for
    /// yet: a fork's of its scope's, or one of a scope around `k`.
    Writer(Arc<StreamCell>, usize),
    /// A distributed stream `k` holds an instance of, by its index among
    /// `k`'s instances.
    Instance(usize),
}

/// The anchor slot of a `shared` stream named `name`: the cell a kernel
/// built under its scope finds it by, among the cells in its scope.
fn anchor_name(name: &str) -> String {
    format!("__stream_count_{name}")
}

/// Resolve the stream `name` on `k`: a stream of its own program, or a
/// `shared` stream of a scope around it, found by its count's cell
/// among the cells in `k`'s scope.
fn resolve(k: &(impl Kernel + ?Sized), name: &str) -> Result<Target, WriteError> {
    if let Some(state) = view(k) {
        let own = state.defs.index_of(name);
        if let Some(index) = own
            && (!state.defs.streams[index].shared || state.cell.is_none())
        {
            return Ok(Target::Own(index));
        }
        if let Some(at) = state
            .instances
            .iter()
            .position(|i| i.cell.defs.streams[i.stream].name == name)
        {
            return Ok(Target::Instance(at));
        }
        // A writer's outbox, found with no reference taken to the shared
        // cell: an append of a writer touches its own state alone.
        if let Some(at) = state
            .outboxes
            .iter()
            .position(|o| o.cell.defs.streams[o.stream].name == name)
        {
            return Ok(Target::Outbox(at));
        }
        if let (Some(index), Some(cell)) = (own, &state.cell) {
            return Ok(if state.owner {
                Target::Cell(cell.clone(), index)
            } else {
                Target::Writer(cell.clone(), index)
            });
        }
    }
    let anchor = anchor_name(name);
    for entry in k.cells_in_scope() {
        if entry.name != anchor {
            continue;
        }
        if let Some(cell) = entry.cell.stream_cell()
            && let Some(index) = cell.defs.index_of(name)
        {
            return Ok(Target::Writer(cell, index));
        }
    }
    let known = view(k).map_or_else(Vec::new, |s| s.defs.names());
    Err(refused(name, StreamRefusal::Unknown { known }))
}

/// The batches of one write, one per member of `def` in member order,
/// from the host's `columns` by member name, each the host's list (or
/// one value) as it was given, or a refusal naming what does not fit.
fn columns_for(
    name: &str,
    def: &StreamDef,
    columns: &[(&str, Value)],
) -> Result<Vec<Value>, WriteError> {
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
    let mut lists: Vec<Value> = Vec::with_capacity(def.columns.len());
    let mut lens: Option<usize> = None;
    let mut unequal = false;
    for column in &def.columns {
        let given = columns
            .iter()
            .find(|(m, _)| *m == column.member || (def.columns.len() == 1 && m.is_empty()));
        let Some((_, value)) = given else {
            return Err(refused(
                name,
                StreamRefusal::Columns {
                    reason: format!("the write has no list for its member `{}`", column.member),
                },
            ));
        };
        let Some(len) = batch_len(value, column.ty) else {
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
        unequal |= lens.is_some_and(|l| l != len);
        lens = Some(len);
        lists.push(value.clone());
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
    if unequal {
        return Err(refused(
            name,
            StreamRefusal::Columns {
                reason: "the write's member lists are of unequal lengths".into(),
            },
        ));
    }
    Ok(lists)
}

/// The one batch of `columns` when `def` is an input stream of one
/// member and `columns` one list (or one value) of its type for it: the
/// write [`columns_for`] admits, found with nothing allocated.
fn one_batch<'a>(def: &StreamDef, columns: &'a [(&str, Value)]) -> Option<&'a Value> {
    match (def.columns.as_slice(), columns) {
        ([column], [(member, value)])
            if def.producer.is_none()
                && (member.is_empty() || *member == column.member)
                && batch_len(value, column.ty).is_some() =>
        {
            Some(value)
        }
        _ => None,
    }
}

/// One batch of an append to a `shared` stream: the stream's cell, the
/// stream, its lists, and whether the appending kernel declares the
/// stream, so writes the cell directly.
struct SharedBatch {
    cell: Arc<StreamCell>,
    stream: usize,
    lists: Vec<Value>,
    direct: bool,
}

/// Append `columns`, one list per member by name (`""` for a stream of
/// one value), to each stream of `batches`, as one write.
///
/// A batch over streams of `k`'s own is one write of its state. A batch
/// over a `shared` stream `k` declares is one write of the stream's
/// cell; one over a `shared` stream `k` writes as a writer goes to its
/// outbox, which the next commit or `k`'s drop publishes. One call
/// writes one of these, never two.
pub(crate) fn append(
    k: &mut (impl Kernel + ?Sized),
    batches: &[(&str, &[(&str, Value)])],
) -> Result<(), WriteError> {
    if let [(name, columns)] = batches {
        match resolve(k, name)? {
            // A distributed stream's instance folds the batch at once.
            Target::Instance(at) => {
                let engine = k.engine();
                let mut state = take(k).expect("an instance is held in the state");
                let instance = &mut state.instances[at];
                let result =
                    columns_for(name, &instance.cell.defs.streams[instance.stream], columns)
                        .and_then(|lists| instance.append(&lists, engine));
                put_back(k, state);
                return result;
            }
            // The common write of a writer: one stream, whose outbox it
            // holds.
            Target::Outbox(at) => {
                let mut state = take(k).expect("an outbox is held in the state");
                let outbox = &mut state.outboxes[at];
                let result = columns_for(name, &outbox.cell.defs.streams[outbox.stream], columns)
                    .map(|lists| outbox.push(&lists));
                put_back(k, state);
                return result;
            }
            // The common write of a host: one value of a stream of the
            // kernel's own, or a list of them.
            Target::Own(index) => {
                let state = view(k).expect("resolved to an own stream");
                if let Some(value) = one_batch(&state.defs.streams[index], columns) {
                    if state.data.streams[index].ended {
                        return Err(refused(name, StreamRefusal::Ended));
                    }
                    return write(k, Write::AppendOne(index, value.clone()));
                }
            }
            // The declaring kernel's: one write of the cell.
            Target::Cell(cell, index) => {
                if let Some(value) = one_batch(&cell.defs.streams[index], columns) {
                    return cell.write(Write::AppendOne(index, value.clone()));
                }
            }
            Target::Writer(..) => {}
        }
    }
    let mut own = Vec::new();
    let mut shared: Vec<SharedBatch> = Vec::new();
    for (name, columns) in batches {
        match resolve(k, name)? {
            Target::Instance(_) => {
                return Err(refused(
                    name,
                    StreamRefusal::NotClosable {
                        reason: "it is a distributed stream, which one write appends to alone"
                            .into(),
                    },
                ));
            }
            Target::Outbox(at) => {
                let state = view(k).expect("an outbox is held in the state");
                let outbox = &state.outboxes[at];
                let lists = columns_for(name, &outbox.cell.defs.streams[outbox.stream], columns)?;
                shared.push(SharedBatch {
                    cell: outbox.cell.clone(),
                    stream: outbox.stream,
                    lists,
                    direct: false,
                });
            }
            Target::Own(index) => {
                let state = view(k).expect("resolved to an own stream");
                let def = &state.defs.streams[index];
                let lists = columns_for(name, def, columns)?;
                if state.data.streams[index].ended {
                    return Err(refused(name, StreamRefusal::Ended));
                }
                own.push((index, lists));
            }
            Target::Cell(cell, index) => {
                let lists = columns_for(name, &cell.defs.streams[index], columns)?;
                shared.push(SharedBatch {
                    cell,
                    stream: index,
                    lists,
                    direct: true,
                });
            }
            Target::Writer(cell, index) => {
                let lists = columns_for(name, &cell.defs.streams[index], columns)?;
                shared.push(SharedBatch {
                    cell,
                    stream: index,
                    lists,
                    direct: false,
                });
            }
        }
    }
    if !own.is_empty() && !shared.is_empty()
        || shared
            .windows(2)
            .any(|w| !Arc::ptr_eq(&w[0].cell, &w[1].cell) || w[0].direct != w[1].direct)
    {
        let name = batches.first().map_or("", |b| b.0);
        return Err(refused(
            name,
            StreamRefusal::NotClosable {
                reason: "one write appends to streams of one kernel's state or of one `shared` \
                         stream cell, and this one names both; append to each in a write of its \
                         own"
                .into(),
            },
        ));
    }
    if !own.is_empty() {
        return write(k, Write::Append(own));
    }
    let Some((cell, direct)) = shared.first().map(|b| (b.cell.clone(), b.direct)) else {
        return Ok(());
    };
    if direct {
        let batches: Vec<(usize, Vec<Value>)> =
            shared.into_iter().map(|b| (b.stream, b.lists)).collect();
        return cell.write(Write::Append(batches));
    }
    // A writer's append touches its own outbox alone: no lock, no atomic.
    // Whether the stream has ended is the publish's to say.
    let mut state = take(k).unwrap_or_else(|| Box::new(StreamsState::writer_only()));
    // A first append to a distributed stream makes the kernel's instance
    // of it, whose children publish to the scope (§3.12).
    if let [b] = shared.as_slice()
        && b.cell.defs.streams[b.stream].distributed
    {
        let SharedBatch {
            cell,
            stream,
            lists,
            ..
        } = shared.into_iter().next().expect("one batch");
        let mut instance = Instance::new(cell, stream, None, false);
        let result = instance.append(&lists, k.engine());
        state.instances.push(instance);
        put_back(k, state);
        return result;
    }
    for SharedBatch {
        cell,
        stream,
        lists,
        ..
    } in shared
    {
        let at = match state
            .outboxes
            .iter()
            .position(|o| Arc::ptr_eq(&o.cell, &cell) && o.stream == stream)
        {
            Some(at) => at,
            None => {
                state.outboxes.push(Outbox::new(cell, stream));
                state.outboxes.len() - 1
            }
        };
        state.outboxes[at].push(&lists);
    }
    put_back(k, state);
    Ok(())
}

/// Close the open segment of the product stream `name`, as one write.
pub(crate) fn close_segment(k: &mut (impl Kernel + ?Sized), name: &str) -> Result<u64, WriteError> {
    let (cell, index) = match resolve(k, name)? {
        Target::Own(index) => (None, index),
        Target::Cell(cell, index) => (Some(cell), index),
        Target::Writer(..) | Target::Outbox(_) | Target::Instance(_) => {
            return Err(refused(name, StreamRefusal::NotOwner));
        }
    };
    let defs = match &cell {
        Some(cell) => cell.defs.clone(),
        None => view(k).expect("resolved").defs.clone(),
    };
    if defs.streams[index].producer.is_none() {
        return Err(refused(
            name,
            StreamRefusal::NotClosable {
                reason: "it is an input stream, which has no segments; a host closes the product \
                         stream of a fold with `split:`"
                    .into(),
            },
        ));
    }
    if let Some(cell) = cell {
        cell.write(Write::Close(index))?;
        return Ok(cell.lock().data.streams[index].count);
    }
    if view(k).expect("resolved").data.streams[index].ended {
        return Err(refused(name, StreamRefusal::Ended));
    }
    write(k, Write::Close(index))?;
    Ok(view(k).expect("resolved").data.streams[index].count)
}

/// End the input streams `names` (every input stream not yet ended,
/// for `None`), as one write. With `None`, the streams of `k`'s own
/// end in one write and the `shared` streams `k` declares in another.
pub(crate) fn end_stream(
    k: &mut (impl Kernel + ?Sized),
    name: Option<&str>,
) -> Result<(), WriteError> {
    let Some(name) = name else {
        let Some(state) = view(k) else {
            return Ok(());
        };
        let open = |shared: bool, data: &[StreamData]| -> Vec<usize> {
            state
                .defs
                .streams
                .iter()
                .zip(data)
                .enumerate()
                .filter(|(_, (d, s))| d.producer.is_none() && d.shared == shared && !s.ended)
                .map(|(i, _)| i)
                .collect()
        };
        let own = open(false, &state.data.streams);
        let cell = state.cell.clone().filter(|_| state.owner);
        let shared = match &cell {
            Some(cell) => open(true, &cell.lock().data.streams),
            None => Vec::new(),
        };
        if !own.is_empty() {
            write(k, Write::End(&own))?;
        }
        if let Some(cell) = cell
            && !shared.is_empty()
        {
            cell.write(Write::End(&shared))?;
        }
        return Ok(());
    };
    let (cell, index) = match resolve(k, name)? {
        Target::Own(index) => (None, index),
        Target::Cell(cell, index) => (Some(cell), index),
        Target::Writer(..) | Target::Outbox(_) | Target::Instance(_) => {
            return Err(refused(name, StreamRefusal::NotOwner));
        }
    };
    let defs = match &cell {
        Some(cell) => cell.defs.clone(),
        None => view(k).expect("resolved").defs.clone(),
    };
    if defs.streams[index].producer.is_some() {
        return Err(refused(
            name,
            StreamRefusal::NotClosable {
                reason: "it is a product stream, which ends when the streams its fold \
                         reads end"
                    .into(),
            },
        ));
    }
    match cell {
        Some(cell) => cell.write(Write::End(&[index])),
        None => {
            if view(k).expect("resolved").data.streams[index].ended {
                return Err(refused(name, StreamRefusal::Ended));
            }
            write(k, Write::End(&[index]))
        }
    }
}

/// Seed every carry of `k`'s own not yet seeded, and with `restart`
/// every carry whose start or filled arguments read a `const`, from its
/// starting accumulator, and put its slots: what initialization does
/// (carried_folds.md §5.1). The kernel that declares a `shared` stream
/// gives its cell the constants its carries read, and seeds and
/// restarts those carries there, once the cell holds a contribution
/// that waited for it.
pub(crate) fn seed(k: &mut (impl Kernel + ?Sized), restart: bool) -> Result<(), WriteError> {
    let Some(mut state) = take(k) else {
        return Ok(());
    };
    let defs = state.defs.clone();
    state.data.forget_constants();
    let mut seeded = Vec::new();
    for (c, def) in defs.carries.iter().enumerate() {
        if defs.carry_shared(c) {
            continue;
        }
        if state.data.carries[c].acc.is_some() && !(restart && def.reads_const) {
            continue;
        }
        let init: Vec<Value> = def.init_outputs.iter().map(|o| pull_named(k, o)).collect();
        let data = &mut state.data.carries[c];
        if data.acc.is_some() {
            // A restart folds the elements appended from now on.
            data.folded = match def.sources.first() {
                Some(&(s, _)) => state.data.streams[s].count,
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
        .flat_map(|&c| acc_writes(&defs.carries[c], &state.data.carries[c]))
        .collect();
    let cell = state.cell.clone().filter(|_| state.owner);
    put_back(k, state);
    for (name, value) in writes {
        put_named(k, &name, value)?;
    }
    if let Some(cell) = cell {
        let consts = capture_consts(k, &defs);
        cell.seed(consts, restart)?;
    }
    Ok(())
}

/// The constants the `shared` carries of `defs` read, pulled from `k`,
/// the kernel that declares them.
fn capture_consts(k: &mut (impl Kernel + ?Sized), defs: &StreamDefs) -> HashMap<String, Value> {
    let mut consts = HashMap::new();
    for (c, def) in defs.carries.iter().enumerate() {
        if !defs.carry_shared(c) {
            continue;
        }
        for name in def.constant_outputs() {
            if !consts.contains_key(name) {
                let value = pull_named(k, name);
                consts.insert(name.clone(), value);
            }
        }
    }
    consts
}

/// Make the cell of the `shared` streams `k`'s program declares, over
/// the cells `k`'s slots for them are bound to, and make `k` the kernel
/// that declares them: what a kernel made from the program starts with,
/// as it starts with `shared` cells of its own. With `capture`, the
/// cell takes its constants from `k` now and seeds its carries, as a
/// built kernel's initialization would; otherwise `k`'s initialization
/// does that ([`seed`]). Nothing for a program with no `shared` stream.
pub(crate) fn own_cell(k: &mut (impl Kernel + ?Sized), capture: bool) {
    let Some(state) = view(k) else {
        return;
    };
    if !state.defs.has_shared() {
        return;
    }
    let defs = state.defs.clone();
    let cell_of = |name: &str| -> Option<SharedCell> {
        let index = crate::kernel::KernelInternals::input_index(k, SEAL, name)?;
        crate::kernel::KernelInternals::input_cell_at(k, SEAL, index)
    };
    let mut streams = Vec::with_capacity(defs.streams.len());
    for def in &defs.streams {
        if !def.shared {
            streams.push(None);
            continue;
        }
        let kept: Option<Vec<SharedCell>> =
            def.columns.iter().map(|c| cell_of(&c.kept_input)).collect();
        let members = (|| {
            Some(StreamMembers {
                kept: kept?,
                count: cell_of(&def.count_input)?,
                ended: cell_of(&def.ended_input)?,
                dropped: match &def.dropped_input {
                    Some(d) => Some(cell_of(d)?),
                    None => None,
                },
            })
        })();
        let Some(members) = members else {
            debug_assert!(false, "a shared stream's slots are bound to cells");
            return;
        };
        streams.push(Some(members));
    }
    let mut carries = Vec::with_capacity(defs.carries.len());
    for (c, def) in defs.carries.iter().enumerate() {
        if !defs.carry_shared(c) {
            carries.push(None);
            continue;
        }
        let Some(acc) = def
            .acc_inputs
            .iter()
            .map(|a| cell_of(a))
            .collect::<Option<Vec<_>>>()
        else {
            debug_assert!(false, "a shared carry's slots are bound to cells");
            return;
        };
        carries.push(Some(acc));
    }
    let engine = k.engine();
    let cell = StreamCell::new(defs.clone(), engine, streams, carries);
    let mut state = take(k).expect("viewed above");
    state.cell = Some(cell.clone());
    state.owner = true;
    put_back(k, state);
    if capture {
        let consts = capture_consts(k, &defs);
        // A seed of a new cell writes only its own carries' slots, which
        // the program's constants fill; a failure is the next write's.
        let _ = cell.seed(consts, false);
    }
}

/// Empty every stream of `k`'s own and seed every carry again:
/// `reset_inputs`, after it put every default. A `shared` stream is a
/// register of the scope, which `reset_inputs` leaves as it leaves
/// every slot bound to a cell.
pub(crate) fn after_reset(k: &mut (impl Kernel + ?Sized)) {
    let Some(mut state) = take(k) else {
        return;
    };
    state.clear();
    put_back(k, state);
    let _ = seed_own(k);
}

/// [`seed`] of the carries of `k`'s own alone.
fn seed_own(k: &mut (impl Kernel + ?Sized)) -> Result<(), WriteError> {
    let Some(mut state) = take(k) else {
        return Ok(());
    };
    let owner = std::mem::replace(&mut state.owner, false);
    put_back(k, state);
    let result = seed(k, false);
    if let Some(mut state) = take(k) {
        state.owner = owner;
        put_back(k, state);
    }
    result
}

/// Publish every outbox of `k` and apply what each published, as
/// [`Kernel::commit_write_throughs`] does after its write-throughs
/// (carried_folds.md §3.11.3): the first refusal is returned, naming the
/// stream. A contribution to a stream that has ended is refused and
/// left unpublished; one whose cascade fails is not applied.
///
/// [`Kernel::commit_write_throughs`]: crate::kernel::Kernel::commit_write_throughs
pub(crate) fn commit(k: &mut (impl Kernel + ?Sized)) -> Result<(), WriteError> {
    let Some(state) = view(k) else {
        return Ok(());
    };
    if state.outboxes.iter().all(Outbox::is_empty) && state.instances.is_empty() {
        return Ok(());
    }
    let engine = k.engine();
    let mut state = take(k).expect("viewed above");
    let mut first: Option<WriteError> = None;
    for instance in &mut state.instances {
        if let Some(e) = instance.commit(engine).into_iter().next() {
            first.get_or_insert(e);
        }
    }
    for outbox in &mut state.outboxes {
        let cell = outbox.cell.clone();
        match outbox.publish(Trigger::Commit) {
            Ok(false) => continue,
            Ok(true) => {}
            Err(e) => {
                first.get_or_insert(e);
                continue;
            }
        }
        if let Some(e) = cell.apply_pending().into_iter().next() {
            first.get_or_insert(e);
        }
    }
    put_back(k, state);
    match first {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Publish every outbox of `k` as its drop would, with no step run: what
/// `ScopeKernel::release_child` does to the child it releases. A fold of
/// `k`'s that feeds a scope's stream contributes its open segment, if it
/// holds an element, as its last product, and starts it again (§3.11.6).
pub(crate) fn release(k: &mut (impl Kernel + ?Sized)) {
    if let Some(mut state) = take(k) {
        // The end of the kernel's scope: each feeding fold's open segment
        // is its last product, and the segment starts again, empty, so
        // what the kernel appends after it is contributed once.
        let flushed = state.flush_feeds();
        for &c in &flushed {
            start_segment(&mut state.data.carries[c]);
        }
        for outbox in &mut state.outboxes {
            let _ = outbox.publish(Trigger::Drop);
        }
        state.outboxes.clear();
        for instance in &mut state.instances {
            instance.release();
        }
        let defs = state.defs.clone();
        let writes: Vec<(String, Value)> = flushed
            .iter()
            .flat_map(|&c| acc_writes(&defs.carries[c], &state.data.carries[c]))
            .collect();
        put_back(k, state);
        // The open segment's slots, put as any write puts them; no step
        // runs.
        for (name, value) in writes {
            let _ = put_named(k, &name, value);
        }
    }
}

/// The accumulator slots' writes of a carry: its leaves, or `None` on
/// every leaf when one has no value, as `fold` answers.
fn acc_writes(def: &CarryDef, data: &CarryData) -> Vec<(String, Value)> {
    acc_values(def, data)
        .into_iter()
        .zip(&def.acc_inputs)
        .map(|(v, name)| (name.clone(), v))
        .collect()
}

/// Whether a carry's accumulator slots are put `None`: a leaf has no
/// value, or the carry is not seeded, as `fold` answers.
fn acc_is_none(def: &CarryDef, data: &CarryData) -> bool {
    match &data.acc {
        Some(acc) => {
            acc.len() != def.acc_inputs.len() || acc.iter().any(|v| matches!(v, Value::None))
        }
        None => true,
    }
}

/// The values of a carry's accumulator slots.
fn acc_values(def: &CarryDef, data: &CarryData) -> Vec<Value> {
    let none = acc_is_none(def, data);
    (0..def.acc_inputs.len())
        .map(|i| match &data.acc {
            Some(acc) if !none => acc[i].clone(),
            _ => Value::None,
        })
        .collect()
}

/// Run one write of `data`, through `pull` for the constants a carry
/// reads, and keep it only when every carry succeeded: on a failure the
/// data is as before. What the write reached is left in its scratch
/// (`Scratch::touched_streams`, `Scratch::touched_carries`), and the
/// caller trims the streams ([`trim`]) once it has read what the write
/// appended. Each carry of `restart` starts its open segment again
/// first, as part of the write: a fork's feeding fold (§3.11.6).
///
/// The write runs on the state itself. What a failure undoes is noted
/// in storage the scratch keeps from one write to the next: each
/// stream's count and ended flag and each kept column's window before
/// the write, and each carry's state, a few values, when the write first
/// reaches it ([`save_carry`]). So a write that succeeds copies those and
/// allocates nothing for it, and a failure puts them back.
fn run(
    defs: &Arc<StreamDefs>,
    data: &mut Data,
    op: Write<'_>,
    restart: &[usize],
    pull: &mut dyn FnMut(&str) -> Value,
    engine: crate::Engine,
) -> Result<(), WriteError> {
    {
        let Data {
            streams,
            carries,
            scratch,
            ..
        } = &mut *data;
        scratch.saved_streams.clear();
        scratch
            .saved_streams
            .extend(streams.iter().map(|d| (d.count, d.ended)));
        for d in streams.iter_mut() {
            d.kept.iter_mut().for_each(KeptColumn::begin);
        }
        scratch
            .saved_carries
            .resize_with(carries.len(), CarryData::default);
        scratch.saved_mask.clear();
        scratch.saved_mask.resize(carries.len(), false);
    }
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        apply(defs, data, pull, engine, op, restart)
    }));
    let failure = match outcome {
        Ok(Ok(())) => None,
        Ok(Err(e)) => Some(e),
        Err(payload) => {
            let name = defs
                .streams
                .first()
                .map(|s| s.name.clone())
                .unwrap_or_default();
            Some(refused(
                &name,
                StreamRefusal::Advance {
                    reason: crate::kernel::panic_message(&payload),
                },
            ))
        }
    };
    if let Some(e) = failure {
        let Data {
            streams,
            carries,
            scratch,
            ..
        } = &mut *data;
        for (d, &(count, ended)) in streams.iter_mut().zip(&scratch.saved_streams) {
            d.count = count;
            d.ended = ended;
            d.kept.iter_mut().for_each(KeptColumn::restore);
        }
        for (c, saved) in scratch.saved_mask.iter().enumerate() {
            if *saved {
                carries[c].restore_from(&mut scratch.saved_carries[c]);
            }
        }
        return Err(e);
    }
    Ok(())
}

/// After a write that succeeded: trim each stream to what it keeps, once
/// a column holds twice that, so a trim moves each element once.
fn trim(defs: &StreamDefs, data: &mut Data) {
    for (def, d) in defs.streams.iter().zip(data.streams.iter_mut()) {
        for column in &mut d.kept {
            column.trim(def.keep);
        }
    }
}

/// The slots the last write reached and the value each is put, by what
/// owns it, into the scratch's `writes`. A kept list is a view of the
/// stream's buffer: nothing is copied.
fn owned_writes(defs: &StreamDefs, data: &mut Data) {
    let Data {
        streams,
        carries,
        scratch,
        ..
    } = data;
    scratch.writes.clear();
    for (s, def) in defs.streams.iter().enumerate() {
        if !scratch.touched_streams[s] {
            continue;
        }
        let d = &streams[s];
        for (col, column) in d.kept.iter().enumerate() {
            let len = column.len();
            let lo = len.saturating_sub(def.keep);
            scratch
                .writes
                .push((Owned::Kept(s, col), column.view(lo, len)));
        }
        scratch.writes.push((Owned::Count(s), Value::U64(d.count)));
        scratch.writes.push((Owned::Ended(s), Value::Bool(d.ended)));
    }
    for (c, def) in defs.carries.iter().enumerate() {
        if !scratch.touched_carries[c] {
            continue;
        }
        let data = &carries[c];
        let none = acc_is_none(def, data);
        for j in 0..def.acc_inputs.len() {
            let v = match &data.acc {
                Some(acc) if !none => acc[j].clone(),
                _ => Value::None,
            };
            scratch.writes.push((Owned::Acc(c, j), v));
        }
    }
}

/// Run one write over `k`'s own state, and commit and put it only when
/// every carry succeeded.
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
    let engine = k.engine();
    let defs = state.defs.clone();
    // A fork's feeding fold starts its own open segment at its first
    // write: the one it copied is the kernel's it was forked from.
    let restart: Vec<usize> = state
        .feeds
        .iter()
        .filter(|f| f.inherited)
        .map(|f| f.carry)
        .collect();
    let outcome = run(
        &defs,
        &mut state.data,
        op,
        &restart,
        &mut |name| pull_named(k, name),
        engine,
    );
    if let Err(e) = outcome {
        put_back(k, state);
        return Err(e);
    }
    if !state.feeds.is_empty() {
        feed_products(&mut state);
    }
    trim(&defs, &mut state.data);
    owned_writes(&defs, &mut state.data);
    let mut writes = std::mem::take(&mut state.data.scratch.writes);
    let slots = state.slots.clone().expect("resolved above");
    put_back(k, state);
    let mut result = Ok(());
    for (owned, value) in writes.drain(..) {
        result = crate::kernel::KernelInternals::set_input_at(k, SEAL, slots.at(owned), value);
        if result.is_err() {
            break;
        }
    }
    // The buffer goes back for the next write, keeping its storage.
    writes.clear();
    if let Some(mut state) = take(k) {
        state.data.scratch.writes = writes;
        put_back(k, state);
    }
    result
}

/// The products the last write closed on each product stream that feeds
/// a scope's stream, to the kernel's outbox for it, in the order they
/// closed: views of the product stream's window, which still holds them
/// all before the write's trim.
fn feed_products(state: &mut StreamsState) {
    let StreamsState {
        data,
        outboxes,
        feeds,
        ..
    } = state;
    for feed in feeds.iter_mut() {
        feed.inherited = false;
        let before = data.scratch.saved_streams[feed.product].0;
        let d = &data.streams[feed.product];
        let added = (d.count - before) as usize;
        if added == 0 {
            continue;
        }
        let lists: Vec<Value> = d
            .kept
            .iter()
            .map(|column| column.view(column.len() - added, column.len()))
            .collect();
        outbox_for(outboxes, &feed.cell, feed.stream).push(&lists);
    }
}

/// The write's effect on `data`: the new elements, every carry over
/// them in the cascade's order, the closes and the ends. What it reached
/// is marked in the scratch.
fn apply(
    defs: &Arc<StreamDefs>,
    data: &mut Data,
    pull: &mut dyn FnMut(&str) -> Value,
    engine: crate::Engine,
    op: Write<'_>,
    restart: &[usize],
) -> Result<(), WriteError> {
    {
        let t = &mut data.scratch;
        t.touched_streams.clear();
        t.touched_streams.resize(defs.streams.len(), false);
        t.touched_carries.clear();
        t.touched_carries.resize(defs.carries.len(), false);
    }
    for &c in restart {
        save_carry(data, c);
        start_segment(&mut data.carries[c]);
        data.scratch.touched_carries[c] = true;
    }
    match op {
        Write::Append(batches) => {
            for (s, lists) in batches {
                let d = &mut data.streams[s];
                let added = lists.first().map_or(0, len_of) as u64;
                for (column, batch) in d.kept.iter_mut().zip(&lists) {
                    column.extend(batch);
                }
                d.count += added;
                data.scratch.touched_streams[s] = true;
            }
        }
        Write::AppendOne(s, batch) => {
            let d = &mut data.streams[s];
            d.kept[0].extend(&batch);
            d.count += len_of(&batch) as u64;
            data.scratch.touched_streams[s] = true;
        }
        Write::Close(s) => {
            let c = defs.streams[s].producer.expect("a product stream");
            save_carry(data, c);
            close_open(data, c, s);
            data.scratch.touched_streams[s] = true;
            data.scratch.touched_carries[c] = true;
        }
        Write::End(indices) => {
            for &s in indices {
                data.streams[s].ended = true;
                data.scratch.touched_streams[s] = true;
            }
        }
    }
    // Every carry, in the cascade's order: a carry over a product stream
    // comes after the carry that fills it.
    for (c, def) in defs.carries.iter().enumerate() {
        let Some(&(first_source, _)) = def.sources.first() else {
            continue;
        };
        if !def
            .sources
            .iter()
            .any(|&(s, _)| data.scratch.touched_streams[s])
        {
            continue;
        }
        data.scratch.touched_carries[c] = true;
        // A distributed stream's carries combine accumulators, never its
        // elements (`StreamCell::run_distributed`); its end ends it alone.
        if defs.streams[first_source].distributed {
            continue;
        }
        save_carry(data, c);
        let available = def
            .sources
            .iter()
            .map(|&(s, _)| data.streams[s].count)
            .min()
            .unwrap_or(0);
        let from = data.carries[c].folded;
        if available > from {
            // Every tuple from `from` must still be kept.
            for &(s, _) in &def.sources {
                if data.streams[s].first_kept() > from {
                    return Err(refused(
                        &defs.streams[s].name,
                        StreamRefusal::ZipBehind {
                            lagging: defs.streams[s].name.clone(),
                        },
                    ));
                }
            }
            let cascade = match data.runs[c].cascade.take() {
                Some(cascade) => cascade,
                None => def.cascade_outputs.iter().map(|o| pull(o)).collect(),
            };
            if data.carries[c].acc.is_none() {
                let init: Vec<Value> = def.init_outputs.iter().map(|o| pull(o)).collect();
                data.carries[c].acc = Some(init.clone());
                data.carries[c].start = init;
            }
            let advanced = advance(data, defs, c, from, available, &cascade, pull, engine);
            data.runs[c].cascade = Some(cascade);
            advanced?;
            if let CarryForm::Segmented { product, .. } = def.form {
                data.scratch.touched_streams[product] = true;
            }
        }
        // The end: once every source has ended, a segmented carry
        // flushes its open segment, and its product stream ends.
        let ended = def.sources.iter().all(|&(s, _)| data.streams[s].ended);
        if ended && !data.carries[c].flushed {
            data.carries[c].flushed = true;
            if let CarryForm::Segmented { product, .. } = def.form {
                if data.carries[c].n > 0 {
                    close_open(data, c, product);
                }
                data.streams[product].ended = true;
                data.scratch.touched_streams[product] = true;
            }
        }
    }
    Ok(())
}

/// Save carry `c`'s state for a failure of the write to put back, once
/// per write ([`run`]).
#[inline]
fn save_carry(data: &mut Data, c: usize) {
    let scratch = &mut data.scratch;
    if !scratch.saved_mask[c] {
        scratch.saved_mask[c] = true;
        scratch.saved_carries[c].save_from(&data.carries[c]);
    }
}

/// Append the open segment's accumulator to the product stream `s` and
/// start the next segment at the starting accumulator.
fn close_open(data: &mut Data, c: usize, s: usize) {
    let carry = &mut data.carries[c];
    let acc = carry.acc.as_deref().unwrap_or(&[]);
    let none = acc.iter().any(|v| matches!(v, Value::None));
    let product = &mut data.streams[s];
    for (i, column) in product.kept.iter_mut().enumerate() {
        column.push(if none {
            &Value::None
        } else {
            acc.get(i).unwrap_or(&Value::None)
        });
    }
    product.count += 1;
    match &mut carry.acc {
        Some(acc) => acc.clone_from(&carry.start),
        None => carry.acc = Some(carry.start.clone()),
    }
    carry.n = 0;
    carry.first = None;
}

/// Which of a carry's folds a run of its tuples goes through.
#[derive(Clone, Copy)]
enum Step {
    /// The fold's step.
    Fold = 0,
    /// A sliding carry's inverse step (`unstep:`).
    Unstep = 1,
}

/// The fold program `step` names of carry `def`.
fn step_program(def: &CarryDef, step: Step) -> &FoldProgram {
    match (step, &def.form) {
        (
            Step::Unstep,
            CarryForm::Sliding {
                unstep: Some(unstep),
                ..
            },
        ) => unstep,
        _ => &def.fold,
    }
}

/// Per element of `fold`'s tuple, the index of the read it is, when its
/// comprehension is one clause or a strict zip of clauses, each reading
/// one list by its name, bare or as a placeholder (`for x in xs`, `for (r, t) in (rates, times)`,
/// a record stream's members zipped): the tuples are then those of
/// [`IndexedTuples::of_lists`] over the reads in that order. `None` for
/// any other comprehension.
fn plain_clauses(fold: &FoldProgram) -> Option<Vec<usize>> {
    use crate::iteration::comprehension::ast::Comprehension;
    use crate::iteration::comprehension::source::Source;
    use crate::iteration::comprehension::strategy::ZipMode;
    let read = |c: &Comprehension| -> Option<usize> {
        let Comprehension::Clause { source, .. } = c else {
            return None;
        };
        let name = match source {
            Source::WorkloadParamList { name, .. } => name.trim(),
            // The name alone, or the placeholder of it (`{xs}`).
            Source::Generator { expr, .. } => {
                let e = expr.trim();
                e.strip_prefix('{')
                    .and_then(|r| r.strip_suffix('}'))
                    .map_or(e, str::trim)
            }
            _ => return None,
        };
        fold.reads.iter().position(|(n, _)| n == name)
    };
    match fold.comprehension.tree() {
        clause @ Comprehension::Clause { .. } => Some(vec![read(clause)?]),
        Comprehension::Zip {
            children,
            mode: ZipMode::Strict | ZipMode::Truncate,
        } => children.iter().map(read).collect(),
        _ => None,
    }
}

/// The tuples of carry `c`'s fold `step` over its source positions
/// `positions`: made from views of the kept columns, with no element
/// copied, when its comprehension reads the lists plainly
/// ([`plain_clauses`]); otherwise its comprehension evaluated over those
/// views.
fn carry_tuples(
    data: &mut Data,
    defs: &StreamDefs,
    c: usize,
    step: Step,
    positions: std::ops::Range<u64>,
) -> IndexedTuples {
    let def = &defs.carries[c];
    let fold = step_program(def, step);
    let Data { streams, runs, .. } = data;
    let view = |&(s, col): &(usize, usize)| {
        let d: &StreamData = &streams[s];
        let first = d.first_kept();
        d.kept[col].view(
            (positions.start - first) as usize,
            (positions.end - first) as usize,
        )
    };
    let clauses = runs[c].clauses[step as usize].get_or_insert_with(|| plain_clauses(fold));
    match clauses {
        Some(order) if order.len() == 1 => IndexedTuples::of_list(view(&def.sources[order[0]])),
        Some(order) => {
            IndexedTuples::of_lists(order.iter().map(|&i| view(&def.sources[i])).collect())
        }
        None => fold.tuples_of(&def.sources.iter().map(view).collect::<Vec<_>>()),
    }
}

/// Fold the source tuples `range` of carry `c` into its accumulator,
/// through its fold `step`, in the body kernels the carry holds open.
#[allow(clippy::too_many_arguments)]
fn fold_run(
    data: &mut Data,
    defs: &StreamDefs,
    c: usize,
    step: Step,
    range: std::ops::Range<u64>,
    cascade: &[Value],
    engine: crate::Engine,
) {
    let tuples = carry_tuples(data, defs, c, step, range);
    let fold = step_program(&defs.carries[c], step);
    let mut acc = data.carries[c].acc.take().unwrap_or_default();
    let session = match step {
        Step::Fold => &mut data.runs[c].fold,
        Step::Unstep => &mut data.runs[c].unstep,
    };
    fold.fold_carried(&tuples, cascade, engine, session, &mut acc);
    data.carries[c].acc = Some(acc);
}

/// Advance carry `c` over its source tuples `from .. to`.
#[allow(clippy::too_many_arguments)]
fn advance(
    data: &mut Data,
    defs: &StreamDefs,
    c: usize,
    from: u64,
    to: u64,
    cascade: &[Value],
    pull: &mut dyn FnMut(&str) -> Value,
    engine: crate::Engine,
) -> Result<(), WriteError> {
    let def = &defs.carries[c];
    match &def.form {
        CarryForm::Growing => fold_run(data, defs, c, Step::Fold, from..to, cascade, engine),
        CarryForm::Sliding { n, unstep } => {
            let n = *n as u64;
            match unstep {
                None => {
                    // Re-fold the last `n` from the start: exact.
                    let lo = to.saturating_sub(n);
                    restart(&mut data.carries[c]);
                    fold_run(data, defs, c, Step::Fold, lo..to, cascade, engine);
                }
                Some(_) => {
                    for i in from..to {
                        fold_run(data, defs, c, Step::Fold, i..i + 1, cascade, engine);
                        if i >= n {
                            fold_run(
                                data,
                                defs,
                                c,
                                Step::Unstep,
                                i - n..i - n + 1,
                                cascade,
                                engine,
                            );
                        }
                        if (i + 1) % n == 0 {
                            // Re-anchor: the last `n`, folded from the start.
                            let lo = (i + 1).saturating_sub(n);
                            restart(&mut data.carries[c]);
                            fold_run(data, defs, c, Step::Fold, lo..i + 1, cascade, engine);
                        }
                    }
                }
            }
        }
        CarryForm::Segmented { product, split } => {
            let consts = match split {
                Split::Program(p) => match data.runs[c].split_consts.take() {
                    Some(consts) => consts,
                    None => p.consts.iter().map(|o| pull(o)).collect(),
                },
                Split::Constant(_) => Vec::new(),
            };
            let segmented = advance_segments(
                data, defs, c, *product, split, from, to, cascade, &consts, engine,
            );
            if matches!(split, Split::Program(_)) {
                data.runs[c].split_consts = Some(consts);
            }
            segmented?;
        }
    }
    data.carries[c].folded = to;
    Ok(())
}

/// Start a segmented carry's open segment again, empty: its accumulator
/// at its start, no element, no first. The previous element is the
/// stream's, and stays.
fn start_segment(carry: &mut CarryData) {
    if carry.acc.is_some() {
        restart(carry);
    }
    carry.n = 0;
    carry.first = None;
}

/// Set a carry's accumulator to its start, in the storage it has.
fn restart(carry: &mut CarryData) {
    match &mut carry.acc {
        Some(acc) => acc.clone_from(&carry.start),
        None => carry.acc = Some(carry.start.clone()),
    }
}

/// Advance the segmented carry `c`, whose products go to stream
/// `product`, over its source tuples `from .. to`: per element, the
/// split decides whether the element opens the next segment, and each
/// run of elements between two splits is folded at once.
#[allow(clippy::too_many_arguments)]
fn advance_segments(
    data: &mut Data,
    defs: &StreamDefs,
    c: usize,
    product: usize,
    split: &Split,
    from: u64,
    to: u64,
    cascade: &[Value],
    consts: &[Value],
    engine: crate::Engine,
) -> Result<(), WriteError> {
    let reads_acc = matches!(split, Split::Program(p) if p.acc.is_some());
    let mut run_from = from;
    for i in from..to {
        fill_tuple(data, defs, c, i);
        let closes = data.carries[c].prev.is_some()
            && match split {
                Split::Constant(b) => *b,
                Split::Program(p) => evaluate_split(p, data, c, i, engine, consts)?,
            };
        if closes {
            // Fold the run before the boundary, then close.
            if i > run_from {
                fold_run(data, defs, c, Step::Fold, run_from..i, cascade, engine);
            }
            run_from = i;
            close_open(data, c, product);
        }
        let Data { carries, runs, .. } = &mut *data;
        let carry = &mut carries[c];
        let tuple = &runs[c].tuple;
        if carry.first.is_none() {
            carry.first = Some(tuple.clone());
        }
        carry.n += 1;
        match &mut carry.prev {
            Some(prev) => prev.clone_from(tuple),
            None => carry.prev = Some(tuple.clone()),
        }
        // A split that reads the accumulator sees it after each
        // element, so the run is folded one element at a time.
        if reads_acc {
            fold_run(data, defs, c, Step::Fold, i..i + 1, cascade, engine);
            run_from = i + 1;
        }
    }
    if to > run_from {
        fold_run(data, defs, c, Step::Fold, run_from..to, cascade, engine);
    }
    Ok(())
}

/// The carry's source tuple at `position`, per source column, into its
/// run's `tuple`.
fn fill_tuple(data: &mut Data, defs: &StreamDefs, c: usize, position: u64) {
    let Data { streams, runs, .. } = data;
    let tuple = &mut runs[c].tuple;
    tuple.clear();
    for &(s, col) in &defs.carries[c].sources {
        let d = &streams[s];
        tuple.push(d.kept[col].at((position - d.first_kept()) as usize));
    }
}

impl SplitRun {
    /// The split's kernel on `engine`, the engine's own program or the
    /// interpreter's where the engine refuses it, and its ports.
    fn new(p: &SplitProgram, engine: crate::Engine) -> Self {
        let program = p
            .body
            .program_on(engine)
            .unwrap_or_else(|_| p.interpreted.clone());
        let kernel = program.clone().create_uninitialized();
        let input = |name: &String| kernel.input_index(SEAL, name);
        let inputs = |names: &[String]| names.iter().map(input).collect::<Vec<_>>();
        let cur = inputs(&p.cur);
        let prev = p.prev.as_deref().map(inputs);
        let first = p.first.as_deref().map(inputs);
        let acc = p.acc.as_deref().map(inputs);
        let n = p.n.as_ref().and_then(input);
        let pos = p.pos.as_ref().and_then(input);
        let consts = inputs(&p.consts);
        let output = kernel.output_index(SEAL, &p.output);
        let initializes = !kernel.const_inits().is_empty();
        SplitRun {
            kernel,
            cur,
            prev,
            first,
            acc,
            n,
            pos,
            consts,
            output,
            initializes,
        }
    }
}

/// Whether the split answers `true` for the element at `position`, whose
/// tuple is the carry's run's `tuple` ([`fill_tuple`]).
fn evaluate_split(
    p: &SplitProgram,
    data: &mut Data,
    c: usize,
    position: u64,
    engine: crate::Engine,
    consts: &[Value],
) -> Result<bool, WriteError> {
    let Data { carries, runs, .. } = data;
    let carry = &carries[c];
    let run = &mut runs[c];
    let split = run.split.get_or_insert_with(|| SplitRun::new(p, engine));
    let cur = &run.tuple;
    let kernel = &mut *split.kernel;
    let mut set = |index: Option<usize>, name: &str, v: Value| {
        if let Some(i) = index {
            kernel
                .set_input_at(SEAL, i, v)
                .unwrap_or_else(|e| panic!("{}: input `{name}`: {e}", p.label));
        }
    };
    for ((index, name), v) in split.cur.iter().zip(&p.cur).zip(cur) {
        set(*index, name, v.clone());
    }
    if let (Some(indices), Some(names), Some(prev)) = (&split.prev, &p.prev, &carry.prev) {
        for ((index, name), v) in indices.iter().zip(names).zip(prev) {
            set(*index, name, v.clone());
        }
    }
    if let (Some(indices), Some(names)) = (&split.first, &p.first) {
        let first = carry.first.as_deref().unwrap_or(cur);
        for ((index, name), v) in indices.iter().zip(names).zip(first) {
            set(*index, name, v.clone());
        }
    }
    if let (Some(indices), Some(names), Some(acc)) = (&split.acc, &p.acc, &carry.acc) {
        for ((index, name), v) in indices.iter().zip(names).zip(acc) {
            set(*index, name, v.clone());
        }
    }
    if let Some(n) = &p.n {
        set(split.n, n, Value::U64(carry.n));
    }
    if let Some(pos) = &p.pos {
        set(split.pos, pos, Value::U64(position));
    }
    for ((index, name), v) in split.consts.iter().zip(&p.consts).zip(consts) {
        set(*index, name, v.clone());
    }
    if split.initializes {
        kernel.init().unwrap_or_else(|e| panic!("{}: {e}", p.label));
    }
    let answer = match split.output {
        Some(i) => kernel.pull_at(SEAL, i),
        None => Value::None,
    };
    Ok(matches!(answer, Value::Bool(true)))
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
/// no public field. A write through it takes the path a write by the
/// stream's name takes, so on a `shared` stream it is the declaring
/// kernel's write or a writer's append to its outbox, as the kernel is.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StreamRef {
    /// The stream's index among its program's streams.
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

/// The reference to the stream `name` of `k`'s own program.
pub(crate) fn stream_ref(k: &(impl Kernel + ?Sized), name: &str) -> Result<StreamRef, WriteError> {
    let Some(state) = view(k) else {
        return Err(refused(name, StreamRefusal::Unknown { known: Vec::new() }));
    };
    let Some(index) = state.defs.index_of(name) else {
        return Err(refused(
            name,
            StreamRefusal::Unknown {
                known: state.defs.names(),
            },
        ));
    };
    let def = &state.defs.streams[index];
    Ok(StreamRef {
        index: index as u32,
        program: k.program_id(),
        name: Arc::from(def.name.as_str()),
        product: def.producer.is_some(),
    })
}

/// Refuse `r` on `k` when it was resolved on a kernel of another
/// program.
fn check_ref(k: &(impl Kernel + ?Sized), r: &StreamRef) -> Result<(), WriteError> {
    if r.program != k.program_id() {
        return Err(refused(&r.name, StreamRefusal::OtherProgram));
    }
    debug_assert!(
        view(k).is_some_and(|s| s.defs.index_of(&r.name) == Some(r.index as usize)),
        "a reference of this program names its stream at its index"
    );
    Ok(())
}

/// [`append`] to the stream `r` names.
pub(crate) fn append_at(
    k: &mut (impl Kernel + ?Sized),
    r: &StreamRef,
    columns: &[(&str, Value)],
) -> Result<(), WriteError> {
    check_ref(k, r)?;
    append(k, &[(&r.name, columns)])
}

/// [`close_segment`] of the stream `r` names.
pub(crate) fn close_segment_at(
    k: &mut (impl Kernel + ?Sized),
    r: &StreamRef,
) -> Result<u64, WriteError> {
    check_ref(k, r)?;
    close_segment(k, &r.name)
}

/// [`end_stream`] of the stream `r` names.
pub(crate) fn end_stream_at(
    k: &mut (impl Kernel + ?Sized),
    r: &StreamRef,
) -> Result<(), WriteError> {
    check_ref(k, r)?;
    end_stream(k, Some(&r.name))
}

/// The refusal of a host write to a slot a stream owns.
pub(crate) fn owned_slot(name: &str) -> WriteError {
    refused(name, StreamRefusal::OwnedSlot)
}

// ── The cell of a scope's `shared` streams ──────────────────────────

/// The cells a `shared` stream's slots are bound to, which its cell
/// publishes.
struct StreamMembers {
    kept: Vec<SharedCell>,
    count: SharedCell,
    ended: SharedCell,
    dropped: Option<SharedCell>,
}

/// One contribution of one `shared` stream.
struct Contribution {
    stream: usize,
    body: Body,
}

/// What a contribution holds.
enum Body {
    /// A writer's appends, one list per member.
    Elements(Vec<Value>),
    /// An instance's accumulation of a distributed stream since its last
    /// publish: how many elements, and per carry over the stream, in
    /// cascade order, its accumulator.
    Accs { count: u64, accs: Vec<Vec<Value>> },
}

/// What a [`StreamCell`] holds under its lock.
struct CellInner {
    /// The state of the `shared` streams and their carries (the data of
    /// every other stream of the program is unused here).
    data: Data,
    /// The constants the carries read, taken from the kernel that
    /// declares the streams; `None` until it gave them, and every
    /// contribution waits for them.
    consts: Option<HashMap<String, Value>>,
    /// Contributions published and not yet applied, in publish order.
    inbox: Vec<Contribution>,
    /// The member cells are marked as holding a contribution waiting
    /// ([`SharedCell::mark_pending`]): the inbox holds a contribution
    /// published since it was last taken.
    marked: bool,
    /// Per stream, the contributions applied, each one write.
    applied: Vec<u64>,
    /// Per stream, the contributions that failed when applied.
    failed: Vec<u64>,
    /// Per stream, the contributions a drop published after the end,
    /// discarded.
    dropped: Vec<u64>,
}

/// The register of a scope's `shared` streams (carried_folds.md §3.11):
/// their state, their carries' state, and the contributions published
/// to them and not yet applied, behind one lock.
///
/// The definitions are the declaring program's, behind its `Arc`, and
/// the cell keeps the body kernels its carries run in, so any kernel
/// attached to it applies a contribution, on the engine of the kernel
/// that made the cell. The slots the streams and carries own are bound,
/// in every kernel of the scope, to `shared` cells the stream cell
/// publishes after each write: a read of a shared stream is a read of
/// those cells, through the revision check every engine makes for a
/// `shared` register, and costs what such a read costs.
pub(crate) struct StreamCell {
    defs: Arc<StreamDefs>,
    engine: crate::Engine,
    streams: Vec<Option<StreamMembers>>,
    carries: Vec<Option<Vec<SharedCell>>>,
    /// Every member cell of `streams` and `carries`, in one list: what a
    /// drop's publish marks and touches and the inbox's take clears.
    members: Vec<SharedCell>,
    inner: Mutex<CellInner>,
}

impl std::fmt::Debug for StreamCell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamCell")
            .field("streams", &self.defs.names())
            .finish_non_exhaustive()
    }
}

/// How a member cell reaches its stream cell, which no member cell
/// keeps alive. Whether a contribution waits is marked on each member
/// cell itself ([`SharedCell::mark_pending`]), where its read looks.
pub(crate) struct StreamLink {
    cell: Weak<StreamCell>,
}

impl StreamLink {
    /// The stream cell, while any kernel holds it.
    pub(crate) fn cell(&self) -> Option<Arc<StreamCell>> {
        self.cell.upgrade()
    }
}

/// What triggers a publish.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Trigger {
    /// A commit, which reports a refusal, and applies the inbox at once
    /// where its publish reaches the scope's cell.
    Commit,
    /// A commit's publish passed on past the node of a dropped kernel
    /// (`DistNode::publish`): refused as a commit's is, and applied by
    /// no commit, so the next read or write applies it, as a drop's.
    Passed,
    /// A drop, or a release, which has nowhere to report one.
    Drop,
}

impl StreamCell {
    /// The cell over `streams`' and `carries`' member cells, each linked
    /// back to it.
    fn new(
        defs: Arc<StreamDefs>,
        engine: crate::Engine,
        streams: Vec<Option<StreamMembers>>,
        carries: Vec<Option<Vec<SharedCell>>>,
    ) -> Arc<Self> {
        let n = defs.streams.len();
        let members = streams
            .iter()
            .flatten()
            .flat_map(|m| {
                m.kept
                    .iter()
                    .chain([&m.count, &m.ended])
                    .chain(m.dropped.as_ref())
            })
            .chain(carries.iter().flatten().flatten())
            .cloned()
            .collect();
        let cell = Arc::new(StreamCell {
            inner: Mutex::new(CellInner {
                data: Data::new(&defs),
                consts: None,
                inbox: Vec::new(),
                marked: false,
                applied: vec![0; n],
                failed: vec![0; n],
                dropped: vec![0; n],
            }),
            defs,
            engine,
            streams,
            carries,
            members,
        });
        for member in cell.members() {
            member.link_stream(StreamLink {
                cell: Arc::downgrade(&cell),
            });
        }
        cell
    }

    /// Every member cell.
    fn members(&self) -> &[SharedCell] {
        &self.members
    }

    /// The lock, recovered if a holder panicked: no holder leaves the
    /// state half-written, since a write runs on a copy and restores it
    /// on a failure (`run`).
    fn lock(&self) -> MutexGuard<'_, CellInner> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The member cell of `owned`.
    fn member(&self, owned: Owned) -> Option<&SharedCell> {
        match owned {
            Owned::Kept(s, col) => self.streams[s].as_ref().map(|m| &m.kept[col]),
            Owned::Count(s) => self.streams[s].as_ref().map(|m| &m.count),
            Owned::Ended(s) => self.streams[s].as_ref().map(|m| &m.ended),
            Owned::Acc(c, j) => self.carries[c].as_ref().map(|a| &a[j]),
        }
    }

    /// Publish `writes` to the member cells, each a put whatever it
    /// holds.
    fn publish_members(&self, writes: &mut Vec<(Owned, Value)>) -> Result<(), WriteError> {
        for (owned, value) in writes.drain(..) {
            if let Some(cell) = self.member(owned) {
                cell.publish(&self.defs.streams[0].name, value)?;
            }
        }
        Ok(())
    }

    /// Publish what the last write of `data` reached ([`owned_writes`]),
    /// through the scratch's buffer, which keeps its storage.
    fn publish_written(&self, data: &mut Data) -> Result<(), WriteError> {
        owned_writes(&self.defs, data);
        let mut writes = std::mem::take(&mut data.scratch.writes);
        let published = self.publish_members(&mut writes);
        writes.clear();
        data.scratch.writes = writes;
        published
    }

    /// Run `op` on the cell's state under `inner`, the lock held, and
    /// publish what it reached.
    fn run_locked(&self, inner: &mut CellInner, op: Write<'_>) -> Result<(), WriteError> {
        let CellInner { data, consts, .. } = inner;
        let consts = consts.as_ref();
        let mut pull = |name: &str| {
            consts
                .and_then(|c| c.get(name).cloned())
                .unwrap_or(Value::None)
        };
        run(&self.defs, data, op, &[], &mut pull, self.engine)?;
        trim(&self.defs, data);
        self.publish_written(data)
    }

    /// Apply every contribution in the inbox, in publish order, each one
    /// write; answers the refusals of those that failed, which were not
    /// applied. Contributions wait while the declaring kernel has not
    /// given the cell its constants.
    fn apply_locked(&self, inner: &mut CellInner) -> Vec<WriteError> {
        if inner.consts.is_none() {
            return Vec::new();
        }
        let inbox = std::mem::take(&mut inner.inbox);
        if std::mem::take(&mut inner.marked) {
            for member in self.members() {
                member.mark_pending(false);
            }
        }
        let mut failures = Vec::new();
        for contribution in inbox {
            let s = contribution.stream;
            if inner.data.streams[s].ended {
                // Published before the end and applied after it: the end
                // applies the inbox first, so this is a contribution of a
                // drop that raced it, discarded as one after the end.
                inner.dropped[s] += 1;
                continue;
            }
            let result = match contribution.body {
                Body::Elements(columns) if self.defs.streams[s].distributed => {
                    self.run_distributed(inner, s, Some(&columns), 0, &[])
                }
                Body::Elements(columns) => {
                    self.run_locked(inner, Write::Append(vec![(s, columns)]))
                }
                Body::Accs { count, accs } => self.run_distributed(inner, s, None, count, &accs),
            };
            match result {
                Ok(()) => inner.applied[s] += 1,
                Err(e) => {
                    inner.failed[s] += 1;
                    failures.push(e);
                }
            }
        }
        failures
    }

    /// Apply the inbox ([`Self::apply_locked`]) under the lock.
    pub(crate) fn apply_pending(&self) -> Vec<WriteError> {
        let mut inner = self.lock();
        self.apply_locked(&mut inner)
    }

    /// The declaring kernel's write: the inbox first, then `op`, all
    /// under the lock. A refusal of `op` is returned; the inbox's
    /// failures are recorded, as a reader's are.
    fn write(&self, op: Write<'_>) -> Result<(), WriteError> {
        let mut inner = self.lock();
        let _ = self.apply_locked(&mut inner);
        let ended = |s: &usize| inner.data.streams[*s].ended;
        let refused_at = match &op {
            Write::Append(batches) => batches.iter().map(|(s, _)| s).find(|s| ended(s)),
            Write::AppendOne(s, _) | Write::Close(s) => Some(s).filter(|s| ended(s)),
            Write::End(indices) => indices.iter().find(|s| ended(s)),
        };
        if let Some(&s) = refused_at {
            return Err(refused(&self.defs.streams[s].name, StreamRefusal::Ended));
        }
        // The declaring kernel's append to a distributed stream: its
        // elements lifted and combined, as any instance's are.
        let distributed = match &op {
            Write::Append(batches) => match batches.as_slice() {
                [(s, columns)] => Some((*s, columns.as_slice())),
                _ => None,
            },
            Write::AppendOne(s, batch) => Some((*s, std::slice::from_ref(batch))),
            _ => None,
        }
        .filter(|(s, _)| self.defs.streams[*s].distributed);
        if let Some((s, columns)) = distributed {
            return self.run_distributed(&mut inner, s, Some(columns), 0, &[]);
        }
        self.run_locked(&mut inner, op)
    }

    /// One write of the distributed stream `s` (§3.12) under the lock:
    /// each carry over it combines `accs`, an instance's accumulators of
    /// `count` elements, or with `raw` the accumulator of those elements,
    /// lifted from its start; and the count rises. On a failure the state
    /// is as before it.
    fn run_distributed(
        &self,
        inner: &mut CellInner,
        s: usize,
        raw: Option<&[Value]>,
        count: u64,
        accs: &[Vec<Value>],
    ) -> Result<(), WriteError> {
        let defs = self.defs.clone();
        let carries = defs.carries_over(s);
        let CellInner { data, consts, .. } = inner;
        let consts = consts.as_ref();
        let mut pull = |name: &str| {
            consts
                .and_then(|c| c.get(name).cloned())
                .unwrap_or(Value::None)
        };
        let saved: Vec<CarryData> = carries.iter().map(|&c| data.carries[c].clone()).collect();
        let saved_count = data.streams[s].count;
        let engine = self.engine;
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let added = match raw {
                Some(columns) => columns.first().map_or(0, len_of) as u64,
                None => count,
            };
            for (i, &c) in carries.iter().enumerate() {
                let def = &defs.carries[c];
                if data.carries[c].acc.is_none() {
                    let init: Vec<Value> = def.init_outputs.iter().map(|o| pull(o)).collect();
                    data.carries[c].acc = Some(init.clone());
                    data.carries[c].start = init;
                }
                let delta = match raw {
                    Some(columns) => {
                        let mut d = data.carries[c].start.clone();
                        lift_into(
                            &defs,
                            c,
                            &mut d,
                            columns,
                            &mut pull,
                            engine,
                            &mut data.bodies,
                        );
                        d
                    }
                    None => accs[i].clone(),
                };
                let mut acc = data.carries[c].acc.take().unwrap_or_default();
                combine_into(
                    &defs,
                    c,
                    &mut acc,
                    &delta,
                    &mut pull,
                    engine,
                    &mut data.bodies,
                );
                data.carries[c].acc = Some(acc);
            }
            data.streams[s].count += added;
        }));
        if let Err(payload) = outcome {
            for (&c, d) in carries.iter().zip(saved) {
                data.carries[c] = d;
            }
            data.streams[s].count = saved_count;
            return Err(refused(
                &defs.streams[s].name,
                StreamRefusal::Advance {
                    reason: crate::kernel::panic_message(&payload),
                },
            ));
        }
        let t = &mut data.scratch;
        t.touched_streams.clear();
        t.touched_streams.resize(defs.streams.len(), false);
        t.touched_carries.clear();
        t.touched_carries.resize(defs.carries.len(), false);
        t.touched_streams[s] = true;
        for &c in &carries {
            t.touched_carries[c] = true;
        }
        self.publish_written(data)
    }

    /// Take the declaring kernel's constants, and seed each carry not yet
    /// seeded, or with `restart` each that reads a `const`, from its
    /// start; then apply what waited for them.
    fn seed(&self, consts: HashMap<String, Value>, restart: bool) -> Result<(), WriteError> {
        let mut inner = self.lock();
        let mut writes = Vec::new();
        for (c, def) in self.defs.carries.iter().enumerate() {
            if !self.defs.carry_shared(c) {
                continue;
            }
            let carry = &inner.data.carries[c];
            if carry.acc.is_some() && !(restart && def.reads_const) {
                continue;
            }
            let init: Vec<Value> = def
                .init_outputs
                .iter()
                .map(|o| consts.get(o).cloned().unwrap_or(Value::None))
                .collect();
            let folded = match def.sources.first() {
                Some(&(s, _)) if carry.acc.is_some() => inner.data.streams[s].count,
                _ => carry.folded,
            };
            let carry = &mut inner.data.carries[c];
            carry.folded = folded;
            carry.acc = Some(init.clone());
            carry.start = init;
            carry.prev = None;
            carry.first = None;
            carry.n = 0;
            for (j, v) in acc_values(def, carry).into_iter().enumerate() {
                writes.push((Owned::Acc(c, j), v));
            }
        }
        inner.consts = Some(consts);
        inner.data.forget_constants();
        self.publish_members(&mut writes)?;
        let _ = self.apply_locked(&mut inner);
        Ok(())
    }

    /// Hand `columns`, a writer's appends to stream `s`, to the inbox
    /// (carried_folds.md §3.11.5). Runs no program code. After the
    /// stream's end, a commit's publish is refused and a drop's is
    /// discarded and counted (`stream_dropped`). A drop's publish moves
    /// the revision of every member cell, so the next read of any of
    /// them, by any kernel, applies it.
    fn publish(&self, s: usize, body: Body, trigger: Trigger) -> Result<(), (WriteError, Body)> {
        let mut inner = self.lock();
        if inner.data.streams[s].ended {
            match trigger {
                Trigger::Commit | Trigger::Passed => {
                    let e = refused(&self.defs.streams[s].name, StreamRefusal::Ended);
                    return Err((e, body));
                }
                Trigger::Drop => {
                    inner.dropped[s] += 1;
                    if let Some(cell) = self.streams[s].as_ref().and_then(|m| m.dropped.as_ref()) {
                        cell.publish_established(Value::U64(inner.dropped[s]));
                    }
                    return Ok(());
                }
            }
        }
        inner.inbox.push(Contribution { stream: s, body });
        // What no commit applies at once (a drop's, which runs nothing,
        // and a commit's passed on past a dropped kernel) is applied by
        // the next read of a member: the members are marked under the
        // lock, before a drop moves their revisions.
        if trigger != Trigger::Commit && !inner.marked {
            inner.marked = true;
            for member in self.members() {
                member.mark_pending(true);
            }
        }
        drop(inner);
        if trigger == Trigger::Drop {
            for member in self.members() {
                member.touch();
            }
        }
        Ok(())
    }
}

/// A writer's appends to one `shared` stream since its last publish
/// (carried_folds.md §3.11.2): the elements as they were appended, one
/// list per member. Publishing hands them to the stream's cell, and
/// dropping the outbox publishes what it holds, running no program
/// code, during a panic's unwinding as at any other time.
pub(crate) struct Outbox {
    cell: Arc<StreamCell>,
    stream: usize,
    columns: Vec<Elements>,
}

impl std::fmt::Debug for Outbox {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Outbox")
            .field("stream", &self.cell.defs.streams[self.stream].name)
            .field("elements", &self.columns.first().map_or(0, Elements::len))
            .finish()
    }
}

impl Outbox {
    fn new(cell: Arc<StreamCell>, stream: usize) -> Self {
        let columns = cell.defs.streams[stream]
            .columns
            .iter()
            .map(|c| Elements::new(c.ty))
            .collect();
        Self {
            cell,
            stream,
            columns,
        }
    }

    fn is_empty(&self) -> bool {
        self.columns.first().is_none_or(|c| c.len() == 0)
    }

    /// Append an admitted write's batches, one per member.
    fn push(&mut self, lists: &[Value]) {
        for (column, batch) in self.columns.iter_mut().zip(lists) {
            column.extend(batch);
        }
    }

    /// Append one element, a product's leaves, each kept as its type's
    /// zero when it has no value (or when `none`, a product with no
    /// value), as a product stream keeps it (§14).
    fn push_one(&mut self, leaves: &[Value], none: bool) {
        for (i, column) in self.columns.iter_mut().enumerate() {
            let leaf = leaves.get(i).filter(|_| !none).unwrap_or(&Value::None);
            column.push_leaf(leaf);
        }
    }

    /// Publish what the outbox holds, and answer whether it held
    /// anything. On a refusal the outbox keeps it.
    fn publish(&mut self, trigger: Trigger) -> Result<bool, WriteError> {
        if self.is_empty() {
            return Ok(false);
        }
        let columns: Vec<Value> = self.columns.iter_mut().map(Elements::take_list).collect();
        match self
            .cell
            .publish(self.stream, Body::Elements(columns), trigger)
        {
            Ok(()) => Ok(true),
            Err((e, body)) => {
                if let Body::Elements(columns) = body {
                    self.push(&columns);
                }
                Err(e)
            }
        }
    }
}

impl Drop for Outbox {
    /// Publish what the writer appended and did not commit: a hand-off
    /// under the cell's lock, which runs no step, so a drop delivers
    /// what the kernel appended and computes nothing. A contribution
    /// after the stream's end is discarded and counted.
    fn drop(&mut self) {
        let _ = self.publish(Trigger::Drop);
    }
}

// ── Distributed streams (carried_folds.md §3.12) ────────────────────

/// Fold `columns`, a batch of raw elements of the distributed stream
/// carry `c` reads, into `acc` through the carry's fold: the lift
/// (`map:`) and the combine, element by element.
fn lift_into(
    defs: &StreamDefs,
    c: usize,
    acc: &mut Vec<Value>,
    columns: &[Value],
    pull: &mut dyn FnMut(&str) -> Value,
    engine: crate::Engine,
    bodies: &mut BodyKernels,
) {
    let def = &defs.carries[c];
    let reads: Vec<Value> = def
        .sources
        .iter()
        .map(|&(_, col)| as_list(&columns[col]))
        .collect();
    let cascade: Vec<Value> = def.cascade_outputs.iter().map(|o| pull(o)).collect();
    fold_into(&def.fold, acc, reads, &cascade, engine, bodies);
}

/// Fold the comprehension of `fold` over `reads`, its lists, into the
/// accumulator `acc`, in a body kernel of `bodies`.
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

/// Combine `delta`, an accumulator of carry `c`, into `acc` through the
/// carry's combine: its step over two accumulators.
fn combine_into(
    defs: &StreamDefs,
    c: usize,
    acc: &mut Vec<Value>,
    delta: &[Value],
    pull: &mut dyn FnMut(&str) -> Value,
    engine: crate::Engine,
    bodies: &mut BodyKernels,
) {
    let combine = defs.carries[c]
        .combine
        .as_ref()
        .expect("a carry over a distributed stream has a combine");
    let reads: Vec<Value> = combine
        .fold
        .reads
        .iter()
        .map(|(name, _)| {
            let j = combine
                .inputs
                .iter()
                .position(|n| n == name)
                .expect("the combine reads its own lists");
            list_value(std::slice::from_ref(&delta[j]), combine.fold.acc_types[j])
        })
        .collect();
    let cascade: Vec<Value> = combine.cascade_outputs.iter().map(|o| pull(o)).collect();
    fold_into(&combine.fold, acc, reads, &cascade, engine, bodies);
}

/// An accumulation one instance sends: how many elements, and per carry
/// over the stream its accumulator.
type Accs = (u64, Vec<Vec<Value>>);

/// The node a kernel built under a distributed stream's scope keeps for
/// the kernels built under it: they publish their accumulations to its
/// inbox, which the kernel combines into its own at its commit, and
/// forwards unopened when it is dropped (§3.12).
pub(crate) struct DistNode {
    cell: Arc<StreamCell>,
    stream: usize,
    /// Where the kernel publishes: the node of the kernel it was built
    /// under, or the scope's cell for `None`.
    parent: Option<Arc<DistNode>>,
    inner: Mutex<NodeInner>,
}

struct NodeInner {
    inbox: Vec<Accs>,
    /// Whether the kernel was dropped: a publish to it goes on to its
    /// parent.
    closed: bool,
}

impl DistNode {
    fn new(cell: Arc<StreamCell>, stream: usize, parent: Option<Arc<DistNode>>) -> Arc<Self> {
        Arc::new(DistNode {
            cell,
            stream,
            parent,
            inner: Mutex::new(NodeInner {
                inbox: Vec::new(),
                closed: false,
            }),
        })
    }

    fn lock(&self) -> MutexGuard<'_, NodeInner> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Hand `accs` to this node, or past it when its kernel was dropped:
    /// a move under its lock, which runs no program code.
    fn publish(&self, accs: Accs, trigger: Trigger) -> Result<(), (WriteError, Accs)> {
        {
            let mut inner = self.lock();
            if !inner.closed {
                inner.inbox.push(accs);
                return Ok(());
            }
        }
        let passed = match trigger {
            Trigger::Commit => Trigger::Passed,
            other => other,
        };
        forward(&self.parent, &self.cell, self.stream, accs, passed)
    }

    /// Close the node, and answer what waited in it.
    fn close(&self) -> Vec<Accs> {
        let mut inner = self.lock();
        inner.closed = true;
        std::mem::take(&mut inner.inbox)
    }
}

/// Publish `accs` to `parent`, or to the scope's cell for `None`.
fn forward(
    parent: &Option<Arc<DistNode>>,
    cell: &StreamCell,
    stream: usize,
    accs: Accs,
    trigger: Trigger,
) -> Result<(), (WriteError, Accs)> {
    match parent {
        Some(node) => node.publish(accs, trigger),
        None => {
            let (count, accs) = accs;
            cell.publish(stream, Body::Accs { count, accs }, trigger)
                .map_err(|(e, body)| match body {
                    Body::Accs { count, accs } => (e, (count, accs)),
                    Body::Elements(_) => unreachable!("published as accumulators"),
                })
        }
    }
}

/// A kernel's view of its own subtree's accumulation, and the cells its
/// slots for the folds' values are bound to.
struct View {
    accs: Vec<Vec<Value>>,
    cells: Vec<Vec<SharedCell>>,
}

/// A kernel's instance of a distributed stream (§3.12): its own folds of
/// the stream, which accumulate what it appends and what the kernels
/// built under it send, and send their accumulation since the last
/// publish to the kernel it was built under, or to the scope, at its
/// commit and its drop.
pub(crate) struct Instance {
    cell: Arc<StreamCell>,
    stream: usize,
    parent: Option<Arc<DistNode>>,
    /// The node its children publish to; `None` for a fork of the scope,
    /// whose children publish to the scope's cell.
    node: Option<Arc<DistNode>>,
    consts: Option<HashMap<String, Value>>,
    /// Per carry over the stream, the accumulation since the last
    /// publish; `None` when there is none.
    outbox: Option<Vec<Vec<Value>>>,
    count: u64,
    view: Option<View>,
    bodies: BodyKernels,
}

impl std::fmt::Debug for Instance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Instance")
            .field("stream", &self.cell.defs.streams[self.stream].name)
            .field("count", &self.count)
            .finish_non_exhaustive()
    }
}

impl Instance {
    /// An instance publishing to `parent` (the scope for `None`), with a
    /// node of its own and a view when `bound`, a kernel built under it.
    fn new(
        cell: Arc<StreamCell>,
        stream: usize,
        parent: Option<Arc<DistNode>>,
        bound: bool,
    ) -> Self {
        let node = bound.then(|| DistNode::new(cell.clone(), stream, parent.clone()));
        let consts = cell.lock().consts.clone();
        let mut instance = Instance {
            cell,
            stream,
            parent,
            node,
            consts,
            outbox: None,
            count: 0,
            view: None,
            bodies: BodyKernels::default(),
        };
        if bound {
            let carries = instance.carries();
            let accs: Vec<Vec<Value>> = carries.iter().map(|&c| instance.start(c)).collect();
            let word = Arc::new(std::sync::atomic::AtomicU64::new(0));
            let mut bit = 0u8;
            let cells = carries
                .iter()
                .zip(&accs)
                .map(|(&c, acc)| {
                    let def = &instance.cell.defs.carries[c];
                    let values = acc_values(def, &acc_data(acc));
                    def.fold
                        .acc_types
                        .iter()
                        .zip(values)
                        .map(|(&ty, v)| {
                            let cell = SharedCell::broadcast(ty, v, word.clone(), bit);
                            bit = (bit + 1).min(63);
                            cell
                        })
                        .collect()
                })
                .collect();
            instance.view = Some(View { accs, cells });
        }
        instance
    }

    /// A fork's instance: the same parent, a node of its own when the
    /// original has one, no accumulation and no view of its own, so a
    /// fork reads the view of the kernel it was forked from.
    fn fork(&self) -> Self {
        Instance {
            cell: self.cell.clone(),
            stream: self.stream,
            parent: self.parent.clone(),
            node: self
                .node
                .as_ref()
                .map(|_| DistNode::new(self.cell.clone(), self.stream, self.parent.clone())),
            consts: self.consts.clone(),
            outbox: None,
            count: 0,
            view: None,
            bodies: BodyKernels::default(),
        }
    }

    fn carries(&self) -> Vec<usize> {
        self.cell.defs.carries_over(self.stream)
    }

    fn pull(&self, name: &str) -> Value {
        self.consts
            .as_ref()
            .and_then(|c| c.get(name).cloned())
            .unwrap_or(Value::None)
    }

    /// Carry `c`'s start, the accumulator of no element.
    fn start(&self, c: usize) -> Vec<Value> {
        self.cell.defs.carries[c]
            .init_outputs
            .iter()
            .map(|o| self.pull(o))
            .collect()
    }

    /// The constants, taken from the cell once it has them.
    fn ensure_consts(&mut self) {
        if self.consts.is_none() {
            self.consts = self.cell.lock().consts.clone();
        }
    }

    /// Publish the view's accumulators to its cells.
    fn publish_view(&self) {
        let Some(view) = &self.view else {
            return;
        };
        for ((&c, acc), cells) in self.carries().iter().zip(&view.accs).zip(&view.cells) {
            let def = &self.cell.defs.carries[c];
            for (cell, v) in cells.iter().zip(acc_values(def, &acc_data(acc))) {
                cell.publish_established(v);
            }
        }
    }

    /// Fold a batch of raw elements into the accumulation and the view,
    /// on `engine`, all or nothing.
    fn append(&mut self, columns: &[Value], engine: crate::Engine) -> Result<(), WriteError> {
        self.ensure_consts();
        let carries = self.carries();
        let defs = self.cell.defs.clone();
        let saved = (
            self.outbox.clone(),
            self.view.as_ref().map(|v| v.accs.clone()),
        );
        let consts = self.consts.clone();
        let mut pull = |name: &str| {
            consts
                .as_ref()
                .and_then(|c| c.get(name).cloned())
                .unwrap_or(Value::None)
        };
        let starts: Vec<Vec<Value>> = carries.iter().map(|&c| self.start(c)).collect();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let outbox = self.outbox.get_or_insert_with(|| starts.clone());
            for (i, &c) in carries.iter().enumerate() {
                lift_into(
                    &defs,
                    c,
                    &mut outbox[i],
                    columns,
                    &mut pull,
                    engine,
                    &mut self.bodies,
                );
                if let Some(view) = &mut self.view {
                    lift_into(
                        &defs,
                        c,
                        &mut view.accs[i],
                        columns,
                        &mut pull,
                        engine,
                        &mut self.bodies,
                    );
                }
            }
        }));
        if let Err(payload) = outcome {
            self.outbox = saved.0;
            if let (Some(view), Some(accs)) = (&mut self.view, saved.1) {
                view.accs = accs;
            }
            return Err(refused(
                &defs.streams[self.stream].name,
                StreamRefusal::Advance {
                    reason: crate::kernel::panic_message(&payload),
                },
            ));
        }
        self.count += columns.first().map_or(0, len_of) as u64;
        self.publish_view();
        Ok(())
    }

    /// Combine what the kernels built under this one sent into the
    /// accumulation and the view; answers the refusals of those that
    /// failed, which were not combined.
    fn absorb(&mut self, engine: crate::Engine) -> Vec<WriteError> {
        let Some(node) = &self.node else {
            return Vec::new();
        };
        let waiting = std::mem::take(&mut node.lock().inbox);
        if waiting.is_empty() {
            return Vec::new();
        }
        self.ensure_consts();
        let carries = self.carries();
        let defs = self.cell.defs.clone();
        let consts = self.consts.clone();
        let mut pull = |name: &str| {
            consts
                .as_ref()
                .and_then(|c| c.get(name).cloned())
                .unwrap_or(Value::None)
        };
        let starts: Vec<Vec<Value>> = carries.iter().map(|&c| self.start(c)).collect();
        let mut failures = Vec::new();
        for (count, accs) in waiting {
            let saved = (
                self.outbox.clone(),
                self.view.as_ref().map(|v| v.accs.clone()),
            );
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let outbox = self.outbox.get_or_insert_with(|| starts.clone());
                for (i, &c) in carries.iter().enumerate() {
                    combine_into(
                        &defs,
                        c,
                        &mut outbox[i],
                        &accs[i],
                        &mut pull,
                        engine,
                        &mut self.bodies,
                    );
                    if let Some(view) = &mut self.view {
                        combine_into(
                            &defs,
                            c,
                            &mut view.accs[i],
                            &accs[i],
                            &mut pull,
                            engine,
                            &mut self.bodies,
                        );
                    }
                }
            }));
            match outcome {
                Ok(()) => self.count += count,
                Err(payload) => {
                    self.outbox = saved.0;
                    if let (Some(view), Some(a)) = (&mut self.view, saved.1) {
                        view.accs = a;
                    }
                    failures.push(refused(
                        &defs.streams[self.stream].name,
                        StreamRefusal::Advance {
                            reason: crate::kernel::panic_message(&payload),
                        },
                    ));
                }
            }
        }
        self.publish_view();
        failures
    }

    /// Publish the accumulation since the last publish, as it is; on a
    /// refusal the instance keeps it.
    fn publish(&mut self, trigger: Trigger) -> Result<bool, WriteError> {
        let Some(accs) = self.outbox.take() else {
            return Ok(false);
        };
        let count = std::mem::take(&mut self.count);
        match forward(
            &self.parent,
            &self.cell,
            self.stream,
            (count, accs),
            trigger,
        ) {
            Ok(()) => Ok(true),
            Err((e, (count, accs))) => {
                self.outbox = Some(accs);
                self.count = count;
                Err(e)
            }
        }
    }

    /// The commit: what the kernels under it sent combined in, the
    /// accumulation published, and applied at once where it went to the
    /// scope.
    fn commit(&mut self, engine: crate::Engine) -> Vec<WriteError> {
        let mut failures = self.absorb(engine);
        match self.publish(Trigger::Commit) {
            Ok(true) if self.parent.is_none() => failures.extend(self.cell.apply_pending()),
            Ok(_) => {}
            Err(e) => failures.push(e),
        }
        failures
    }

    /// A release's publish, as a drop's, which runs no step: what waits in
    /// the node goes on unopened, and the accumulation is published.
    fn release(&mut self) {
        if let Some(node) = &self.node {
            let waiting = std::mem::take(&mut node.lock().inbox);
            for accs in waiting {
                let _ = forward(&self.parent, &self.cell, self.stream, accs, Trigger::Drop);
            }
        }
        let _ = self.publish(Trigger::Drop);
    }
}

impl Drop for Instance {
    /// Publish the accumulation, and close the node, sending on what
    /// waited in it unopened: moves under locks, which run no step.
    fn drop(&mut self) {
        if let Some(node) = &self.node {
            for accs in node.close() {
                let _ = forward(&self.parent, &self.cell, self.stream, accs, Trigger::Drop);
            }
        }
        let _ = self.publish(Trigger::Drop);
    }
}

/// A carry's data holding the accumulator `acc`, for [`acc_values`].
fn acc_data(acc: &[Value]) -> CarryData {
    CarryData {
        acc: Some(acc.to_vec()),
        ..CarryData::default()
    }
}

/// The `shared` input stream named `name` of a scope around a kernel
/// whose scope holds `cells`, found by its count's cell: its cell and
/// its index there.
fn scope_stream(
    cells: &[crate::kernel::SharedCellEntry],
    name: &str,
) -> Option<(Arc<StreamCell>, usize)> {
    let anchor = anchor_name(name);
    cells.iter().filter(|e| e.name == anchor).find_map(|e| {
        let cell = e.cell.stream_cell()?;
        let s = cell.defs.index_of(name)?;
        Some((cell, s))
    })
}

/// The members of `def`'s elements, as a refusal names them.
fn element_type(def: &StreamDef) -> String {
    match def.columns.as_slice() {
        [c] if c.member.is_empty() => c.ty.to_string(),
        columns => format!(
            "{{{}}}",
            columns
                .iter()
                .map(|c| format!("{}: {}", c.member, c.ty))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Why the product stream `product` of a kernel's own program does not
/// feed `target`, the `shared` stream of the same name of a scope around
/// it (§3.11.6), or `None` when it does: `target` is an input stream,
/// not distributed, whose elements are of the products' type, member by
/// member.
fn feed_refusal(product: &StreamDef, target: &StreamDef) -> Option<String> {
    let name = &product.name;
    if target.producer.is_some() {
        return Some(format!(
            "`{name}` is the product stream of a segmented fold of the scope around this kernel,              which its own segments fill; a fold of this kernel's feeds a `shared` input stream"
        ));
    }
    if target.distributed {
        return Some(format!(
            "`{name}` of the scope around this kernel is a distributed stream, whose folds each              kernel runs at its own appends, and a drop runs no fold, so its open segment could              not be contributed; a segmented fold feeds a `shared` stream that is not distributed              (carried_folds.md §3.11.6)"
        ));
    }
    let same = product.columns.len() == target.columns.len()
        && product
            .columns
            .iter()
            .zip(&target.columns)
            .all(|(p, t)| p.ty == t.ty && (p.member == t.member || target.columns.len() == 1));
    (!same).then(|| {
        format!(
            "this kernel's segmented fold `{name}` makes products of type {}, and the `shared`              stream `{name}` of the scope around it has elements of type {}; a fold that feeds              a scope's stream makes products of its element type (carried_folds.md §3.11.6)",
            element_type(product),
            element_type(target)
        )
    })
}

/// Why a program whose streams are `defs` cannot be built under a scope
/// whose cells are `cells`: a segmented fold of its named as a `shared`
/// stream of the scope, which it would feed, that does not fit that
/// stream ([`feed_refusal`]). What a scope module's build checks
/// (`SubcontextBuilder::finalize`), and a binding checks again.
pub(crate) fn feed_refusals(
    defs: &StreamDefs,
    cells: &[crate::kernel::SharedCellEntry],
) -> Option<String> {
    defs.streams
        .iter()
        .filter(|d| d.producer.is_some() && !d.shared)
        .find_map(|d| {
            let (cell, s) = scope_stream(cells, &d.name)?;
            feed_refusal(d, &cell.defs.streams[s])
        })
}

/// Record on `child`, bound under `outer`, each product stream of its own
/// program named as a `shared` input stream of a scope around it, which
/// its segmented fold feeds (§3.11.6); refused when one does not fit
/// that stream.
fn bind_feeds(
    child: &mut dyn Kernel,
    outer: &dyn Kernel,
) -> Result<(), crate::kernel::SharedCellError> {
    let Some(state) = view(child) else {
        return Ok(());
    };
    let products: Vec<usize> = state
        .defs
        .streams
        .iter()
        .enumerate()
        .filter(|(_, d)| d.producer.is_some() && !d.shared)
        .map(|(i, _)| i)
        .collect();
    if products.is_empty() {
        return Ok(());
    }
    let cells = outer.cells_in_scope();
    let mut feeds = Vec::new();
    for product in products {
        let def = &state.defs.streams[product];
        let Some((cell, stream)) = scope_stream(&cells, &def.name) else {
            continue;
        };
        if let Some(reason) = feed_refusal(def, &cell.defs.streams[stream]) {
            return Err(crate::kernel::SharedCellError::StreamFeed {
                name: def.name.clone(),
                reason,
            });
        }
        feeds.push(Feed {
            product,
            carry: def.producer.expect("a product stream"),
            cell,
            stream,
            inherited: false,
        });
    }
    if feeds.is_empty() {
        return Ok(());
    }
    let mut state = take(child).expect("viewed above");
    state.feeds.extend(feeds);
    put_back(child, state);
    Ok(())
}

/// Give `child`, bound under `outer`, its instance of every distributed
/// stream visible at `outer` that `child`'s program does not declare
/// (§3.12): of `outer`'s own program's, publishing to the scope, and of
/// each `outer` holds an instance of with a node, publishing to that
/// node. Each instance's view cells are bound to `child`'s inputs named
/// as the folds' values, so `child` reads its own subtree's.
pub(crate) fn bind_child(
    child: &mut dyn Kernel,
    outer: &dyn Kernel,
) -> Result<(), crate::kernel::SharedCellError> {
    bind_feeds(child, outer)?;
    let Some(o) = view(outer) else {
        return Ok(());
    };
    let own: Vec<String> = view(child).map_or_else(Vec::new, |s| s.defs.names());
    let mut made: Vec<(Arc<StreamCell>, usize, Option<Arc<DistNode>>)> = Vec::new();
    if let Some(cell) = &o.cell {
        for (s, def) in o.defs.streams.iter().enumerate() {
            if def.distributed && !own.contains(&def.name) {
                made.push((cell.clone(), s, None));
            }
        }
    }
    for instance in &o.instances {
        let name = &instance.cell.defs.streams[instance.stream].name;
        if let Some(node) = &instance.node
            && !own.contains(name)
        {
            made.push((instance.cell.clone(), instance.stream, Some(node.clone())));
        }
    }
    if made.is_empty() {
        return Ok(());
    }
    let instances: Vec<Instance> = made
        .into_iter()
        .map(|(cell, s, parent)| Instance::new(cell, s, parent, true))
        .collect();
    for instance in &instances {
        let Some(v) = &instance.view else { continue };
        for (&c, cells) in instance.carries().iter().zip(&v.cells) {
            let Some(combine) = &instance.cell.defs.carries[c].combine else {
                continue;
            };
            for (name, cell) in combine.value_outputs.iter().zip(cells) {
                if crate::kernel::KernelInternals::input_index(child, SEAL, name).is_some() {
                    child.bind_input_cell(name, cell.clone())?;
                }
            }
        }
    }
    let mut state = take(child).unwrap_or_else(|| Box::new(StreamsState::writer_only()));
    state.instances.extend(instances);
    put_back(child, state);
    Ok(())
}
