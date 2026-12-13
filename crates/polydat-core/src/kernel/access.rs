// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! References to a kernel's outputs, and the forms that read through
//! them: the read side of [`assign`](super::assign).
//!
//! An output is referred to by an [`OutputRef`], resolved once from its
//! name ([`Kernel::output`]). It is a type of its own, so it is not an
//! input's reference and not a bare index a caller could compute. It
//! describes an output of the kernel that resolved it and reads nothing
//! by itself: no public method of a kernel takes one, and a read
//! through references is a binding's, which resolves them on the
//! kernel it holds.
//!
//! A host that reads the same few outputs every cycle binds them as a
//! set. Reading a set is **one read** in the runtime model's sense
//! (runtime_model.md, Terms, "Read"), on every engine: the volatile
//! steps are made not current once, at its start, and each step the
//! outputs reach between them runs at most once, whichever of them it
//! serves. Reading the same outputs one by one is one read per output,
//! so a volatile step two of them share runs once for each.
//!
//! - An [`Accessor`] is bound to one kernel and to a fixed set of its
//!   outputs, for a host that only reads through it.
//! - An [`Assigner`](super::Assigner) carries a set of outputs beside
//!   its inputs ([`Assigner::reading`](super::Assigner::reading)), for
//!   a host that puts and then reads through one bound object.
//!
//! Each holds the kernel, resolves its own references on it, and has
//! the kernel's engine work out a plan for reading the set when it is
//! bound, so neither can read another kernel, and no reference or plan
//! is checked against a kernel when it is used: a reference resolved on
//! a kernel of another program has no way in, which the types settle at
//! compile time. A binding carries to a fork of its kernel, a kernel of
//! the same program, whole ([`Accessor::fork`]). The plan is the
//! engine's own: the kernel's hooks that make and read one take a seal
//! only this crate can make (`kernel::Seal`), so a host neither names a
//! plan nor applies one kernel's plan to another.

use crate::ast::{PortType, Value};
use crate::kernel::{HeldKernel, Kernel};

/// An output of a kernel: a named wire a host reads.
///
/// Resolved once by [`Kernel::output`], which is the only way to make
/// one. It describes the output (its index and type) and reads nothing
/// by itself: a host reads through an [`Accessor`] or an
/// [`Assigner`](super::Assigner) bound to the kernel, which resolve
/// their own references.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OutputRef {
    index: u32,
    port_type: PortType,
}

impl OutputRef {
    /// The output at `index` among a kernel's outputs, of the type the
    /// kernel reports for it. For the kernel, which knows the index is
    /// an output's.
    pub(crate) fn at(index: usize, port_type: PortType) -> Self {
        OutputRef {
            index: index as u32,
            port_type,
        }
    }

    /// The output's position among all of the kernel's outputs, in
    /// declaration order, the ones the compiler made for parts of
    /// expressions included, which [`Kernel::output_names`] does not
    /// list (`PolydatProgram::output_names` lists them all). It describes
    /// the output; no public method of a kernel takes it.
    #[inline]
    pub fn index(self) -> usize {
        self.index as usize
    }

    /// The output's declared type, as [`Kernel::output_type`] reports
    /// it.
    #[inline]
    pub fn port_type(self) -> PortType {
        self.port_type
    }
}

/// One member of a record output (type_system.md §8): its name within
/// the record and the output that holds its value.
///
/// A record is a bundle of outputs, one per member that is one value,
/// each reported under its dotted name (`p.level`), so a member is an
/// output like any other and is read through its [`OutputRef`]. Listed
/// by [`Kernel::output_record`], in the record's order; a member that is
/// itself a record contributes its own members, under their paths
/// (`a.b`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MemberRef {
    path: String,
    output: OutputRef,
}

impl MemberRef {
    /// The member's path within the record: `level`, or `a.b` for a
    /// member of a member that is itself a record.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// The output that holds the member's value, as
    /// [`Kernel::output`] resolves the member's dotted name.
    pub fn output(&self) -> OutputRef {
        self.output
    }

    /// For the kernel, which knows the output is the member's.
    pub(crate) fn new(path: String, output: OutputRef) -> Self {
        MemberRef { path, output }
    }
}

/// Why an output could not be resolved for reading.
///
/// A read itself does not return an error: a node that fails while an
/// output is read fails as it does under `pull`, attributed
/// (engines.md §3.4). What can be refused is the name.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadError {
    /// The kernel has no output of that name.
    UnknownOutput {
        /// The name asked for.
        name: String,
        /// The kernel's outputs, as [`Kernel::output_names`] lists
        /// them.
        known: Vec<String>,
    },
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReadError::UnknownOutput { name, known } => write!(
                f,
                "unknown output '{name}': no output by this name; this kernel's are {known:?}"
            ),
        }
    }
}

impl std::error::Error for ReadError {}

/// The panic of [`Kernel::put_coordinates`] given more values than the
/// kernel has coordinate slots, on every engine.
#[cold]
#[inline(never)]
#[track_caller]
pub(crate) fn too_many_coordinates(given: usize, slots: usize) -> ! {
    panic!(
        "put_coordinates: {given} values for {slots} coordinate slot(s); a value past the \
         coordinates has no register to go to"
    )
}

/// The panic of a read by name of an output the kernel does not have:
/// the text of [`ReadError::UnknownOutput`], which every engine's
/// [`Kernel::pull`] raises alike. `known` is the outputs the kernel
/// lists ([`Kernel::output_names`]).
#[cold]
#[inline(never)]
#[track_caller]
pub(crate) fn unknown_output(name: &str, known: Vec<String>) -> ! {
    panic!(
        "{}",
        ReadError::UnknownOutput {
            name: name.to_string(),
            known,
        }
    )
}

impl From<ReadError> for String {
    fn from(e: ReadError) -> Self {
        e.to_string()
    }
}

/// One output of a [`ReadPlan`], as the engine that made the plan
/// reaches it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlannedOutput {
    /// The output's position among the kernel's output names.
    pub(crate) index: usize,
    /// Where the value is: the buffer slot on a compiled engine, the
    /// node on the interpreter.
    pub(crate) slot: usize,
    /// The node's output port, on the interpreter; unused elsewhere.
    pub(crate) port: usize,
    /// The type the engine decodes the slot by.
    pub(crate) port_type: PortType,
}

/// What an engine works out once for reading a fixed set of outputs
/// together, so that a read of the set looks nothing up and enters the
/// engine once:
///
/// - every engine: each output's place (its buffer slot and decode
///   type, or its node and port on the interpreter), in the order the
///   outputs were named;
/// - the closure tier and native: the union of the outputs' cones as
///   one step order, each step once, in run order, and whether any
///   step of it can fail, so a read walks one order under one failure
///   guard where reading the outputs one by one walks each cone and
///   tests the shared steps once per output;
/// - pure native: the union of the outputs' fusion-unit cones as one
///   unit list, so the program's function is entered once for the set,
///   and the union of the inputs those units read, for the refusal of
///   an unset extern (engines.md §3.3);
/// - the interpreter: nothing more. Its pull recurses from an output's
///   node through clean flags, which already visits a shared node once
///   per read, so a combined order would add a list and save nothing.
///
/// A plan is made by a kernel for itself (`KernelInternals::plan_read`)
/// and held by the [`Accessor`] or [`Assigner`](super::Assigner) bound
/// to that kernel, so it is never applied to another. Neither the type
/// nor the hooks that make and read it are reachable outside this
/// crate: each hook takes a [`Seal`](crate::kernel::Seal). On pure
/// native the plan's unit list is handed to native code as it is, which
/// is why it must be this kernel's.
#[derive(Clone, Debug, Default)]
pub struct ReadPlan {
    /// The outputs, in the order named.
    pub(crate) outputs: Vec<PlannedOutput>,
    /// The closure tier and native: the steps of the outputs' cones,
    /// each once, in run order.
    pub(crate) steps: Vec<usize>,
    /// The closure tier and native: some step of `steps` can fail while
    /// no slot holds `None`.
    pub(crate) fallible: bool,
    /// The closure tier and native: some step of `steps` can fail while
    /// a slot holds `None`, when a native segment may evaluate its
    /// members over typed values.
    pub(crate) fallible_with_none: bool,
    /// Pure native: the fusion units of the outputs' cones, each once,
    /// in run order.
    #[cfg(feature = "jit")]
    pub(crate) units: Vec<u32>,
    /// Pure native: the slots no step writes that those units read,
    /// sorted.
    #[cfg(feature = "jit")]
    pub(crate) unit_reads: Vec<usize>,
}

impl ReadPlan {
    /// The interpreter's plan: the outputs, each with its node and
    /// port.
    pub(crate) fn of_outputs(outputs: Vec<PlannedOutput>) -> Self {
        ReadPlan {
            outputs,
            ..Default::default()
        }
    }

    /// The plan of a kernel that runs a step list: the outputs, the
    /// union of their cones as one order, and whether a step of it can
    /// fail without and with a `None` in the kernel.
    pub(crate) fn over_steps(
        outputs: Vec<PlannedOutput>,
        steps: Vec<usize>,
        fallible: bool,
        fallible_with_none: bool,
    ) -> Self {
        let mut plan = Self::of_outputs(outputs);
        plan.steps = steps;
        plan.fallible = fallible;
        plan.fallible_with_none = fallible_with_none;
        plan
    }

    /// Pure native's plan: the outputs, the union of their cones as
    /// one unit list, and the inputs those units read.
    #[cfg(feature = "jit")]
    pub(crate) fn over_units(
        outputs: Vec<PlannedOutput>,
        units: Vec<u32>,
        unit_reads: Vec<usize>,
    ) -> Self {
        let mut plan = Self::of_outputs(outputs);
        plan.units = units;
        plan.unit_reads = unit_reads;
        plan
    }
}

/// A fixed set of a program's outputs, in the order named, with what a
/// kernel's engine worked out for reading them together. It is bound to
/// nothing by itself: an [`Accessor`] or an
/// [`Assigner`](super::Assigner) carries one beside the kernel it was
/// resolved on, and reads it on that kernel alone.
#[derive(Clone, Debug, Default)]
pub(crate) struct ReadSet {
    outputs: Vec<OutputRef>,
    plan: ReadPlan,
}

impl ReadSet {
    /// The outputs named, resolved on `kernel` and planned by its
    /// engine. The first name that is not an output of the kernel is
    /// the error.
    pub(crate) fn resolve(kernel: &dyn Kernel, names: &[&str]) -> Result<Self, ReadError> {
        let outputs: Vec<OutputRef> = names
            .iter()
            .map(|name| kernel.output(name))
            .collect::<Result<_, _>>()?;
        let plan = kernel.plan_read(crate::kernel::SEAL, &outputs);
        Ok(ReadSet { outputs, plan })
    }

    /// The outputs, in the order named.
    #[inline]
    pub(crate) fn outputs(&self) -> &[OutputRef] {
        &self.outputs
    }

    /// Read the set on `kernel`, as one read, into `into`. `kernel` is
    /// the one the set was resolved on, which its holder guarantees by
    /// holding both.
    #[inline]
    pub(crate) fn pull_into(&self, kernel: &mut dyn Kernel, into: &mut Vec<Value>) {
        kernel.read_planned(crate::kernel::SEAL, &self.plan, into);
    }

    /// Read the output at `position` alone on `kernel`: a pull of that
    /// one output, by its index.
    #[inline]
    pub(crate) fn pull_at(&self, kernel: &mut dyn Kernel, position: usize) -> Value {
        kernel.pull_at(crate::kernel::SEAL, self.outputs[position].index())
    }
}

/// A fixed set of one kernel's outputs, bound to that kernel: the
/// outputs named when it was made, each resolved once, read together.
///
/// It holds the kernel (`K`, borrowed or owned:
/// [`HeldKernel`](super::HeldKernel)), so it reads no other, and what it
/// reads through are references and a plan the kernel itself made; no
/// reference enters it from outside. While it lives the kernel is
/// reached through it ([`Self::kernel`]), to write between reads. A host that also puts a fixed set of inputs every cycle binds
/// an [`Assigner`](super::Assigner) and gives it the outputs with
/// [`Assigner::reading`](super::Assigner::reading).
///
/// [`Self::pull_into`] is one read of the whole set: a step two of the
/// outputs share runs once, a volatile step included, and an output
/// that is not in the set is not evaluated.
///
/// The example names the crate it is in, and uses only the nodes that
/// crate keeps; through the `polydat` facade the paths are
/// `polydat::kernel::Accessor` and the like, and a program calls the
/// whole node library.
///
/// ```
/// use polydat_core::ast::Value;
/// use polydat_core::kernel::Accessor;
///
/// let mut kernel = polydat_core::dsl::compile(
///     r#"
///     input cycle: u64
///     input shard: u64
///     label := "row-{cycle}"
///     key   := "{shard}/{label}"
///     other := "shard-{shard}"
/// "#,
///     &polydat_core::dsl::CompileOptions::default(),
/// )?;
/// let mut reads = Accessor::bind(kernel.as_mut(), &["key", "cycle", "label"])?;
/// let mut row: Vec<Value> = Vec::new();
/// for cycle in 0..3u64 {
///     reads.kernel().put_coordinates(&[cycle, 7]);
///     reads.pull_into(&mut row);
///     assert_eq!(row[0].as_str(), format!("7/row-{cycle}"));
///     assert_eq!(row[1].as_u64(), cycle);
///     assert_eq!(row[2].as_str(), format!("row-{cycle}"));
/// }
/// // One output of the set, by its position in it.
/// assert_eq!(reads.pull_at(1), row[1]);
/// // The set on a fork, which owns its kernel: nothing resolved again.
/// let mut fork = reads.fork();
/// fork.kernel().put_coordinates(&[40, 7]);
/// fork.pull_into(&mut row);
/// assert_eq!(row[0].as_str(), "7/row-40");
/// // Between reads the kernel is driven through the accessor.
/// assert_eq!(reads.kernel().pull("other").as_str(), "shard-7");
/// // A name the kernel does not bind is refused when the set is bound.
/// assert!(Accessor::bind(kernel.as_mut(), &["nope"]).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct Accessor<K: HeldKernel> {
    kernel: K,
    set: ReadSet,
}

impl<K: HeldKernel> Accessor<K> {
    /// Bind `kernel`'s outputs named, in the order given, which is the
    /// order [`Self::pull_into`] returns their values in. A name may be
    /// given more than once, and is then read into each of its
    /// positions. `kernel` is borrowed (`kernel.as_mut()`) or owned
    /// (the `Box<dyn Kernel>` itself, given back by
    /// [`Self::into_kernel`]). A name that is not an output of the
    /// kernel is refused with [`ReadError::UnknownOutput`], which lists
    /// the kernel's outputs.
    pub fn bind(kernel: K, outputs: &[&str]) -> Result<Self, ReadError> {
        let set = ReadSet::resolve(kernel.kernel_ref(), outputs)?;
        Ok(Accessor { kernel, set })
    }

    /// Read every bound output, as one read, into `into`: it is
    /// cleared, then holds one owned value per bound output, in the
    /// order they were bound. Its storage is kept, so a vector reused
    /// across reads is not allocated again.
    ///
    /// The values are those [`Kernel::pull`] returns for the same
    /// outputs, and each is published through its output's broadcast
    /// cell as a pull publishes it. The coordinates put since the last
    /// read are applied once, before any step runs. A cell another
    /// holder published to is taken as a pull takes it: once, before
    /// any step runs, on a compiled engine, and on the interpreter
    /// where a node that reads the cell is reached.
    ///
    /// # Panics
    ///
    /// When a node an output of the set depends on fails, with the
    /// attributed message a pull of that output raises
    /// (engines.md §3.4). The kernel and the accessor stay usable, and
    /// `into` holds no value of the failed read to rely on. Where nodes
    /// in the cones of two outputs would both fail, which one is
    /// reported is the engine's order, as it is for `eval`.
    #[inline]
    pub fn pull_into(&mut self, into: &mut Vec<Value>) {
        self.set.pull_into(self.kernel.kernel_mut(), into);
    }

    /// Read the bound output at `position` alone: [`Kernel::pull`] of
    /// that one output, by the index resolved when it was bound.
    ///
    /// # Panics
    ///
    /// If `position` is past the bound outputs.
    #[inline]
    pub fn pull_at(&mut self, position: usize) -> Value {
        self.set.pull_at(self.kernel.kernel_mut(), position)
    }

    /// The bound outputs, in order.
    pub fn outputs(&self) -> &[OutputRef] {
        self.set.outputs()
    }

    /// How many outputs are bound: the length [`Self::pull_into`]
    /// leaves its vector at.
    pub fn len(&self) -> usize {
        self.set.outputs().len()
    }

    /// Whether no output is bound.
    pub fn is_empty(&self) -> bool {
        self.set.outputs().is_empty()
    }

    /// The kernel this accessor is bound to, to write to or otherwise
    /// drive between reads.
    #[inline]
    pub fn kernel(&mut self) -> &mut dyn Kernel {
        self.kernel.kernel_mut()
    }

    /// The kernel, given back: the binding ends.
    pub fn into_kernel(self) -> K {
        self.kernel
    }

    /// This binding on a fork of its kernel ([`Kernel::fork`]): the
    /// same outputs, with the references and plan this one holds, on a
    /// new kernel it owns. A fork is a kernel of the same program, so
    /// what was resolved and planned here is the fork's as well, and
    /// nothing is resolved again.
    pub fn fork(&self) -> Accessor<Box<dyn Kernel>> {
        Accessor {
            kernel: self.kernel.kernel_ref().fork(),
            set: self.set.clone(),
        }
    }

    /// This accessor as a closure that reads the bound outputs into a
    /// vector ([`Self::pull_into`]): for a caller that wants a function
    /// and nothing else, as
    /// [`Assigner::into_put`](super::Assigner::into_put) is for the
    /// write side.
    pub fn into_pull(mut self) -> impl FnMut(&mut Vec<Value>) {
        move |into| self.pull_into(into)
    }
}

impl<K: HeldKernel> std::fmt::Debug for Accessor<K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Accessor")
            .field("engine", &self.kernel.kernel_ref().engine())
            .field("outputs", &self.set.outputs())
            .finish()
    }
}
