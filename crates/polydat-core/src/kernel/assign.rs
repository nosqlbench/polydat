// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! References to a kernel's input slots, and the binding that writes
//! through them.
//!
//! An input is a coordinate or an extern, and a coordinate is one of
//! two kinds: a `u64`, or a register word of 128 bits (an `input`
//! declared `reg128` or one of the `reg_*` lane views). The three are
//! written differently: a `u64` coordinate takes a `u64`, a register
//! coordinate takes its word as a [`Bits128`], and an extern takes a
//! typed [`Value`]. The kinds are therefore three types,
//! [`CoordinateRef`], [`RegisterCoordinateRef`] and [`ExternRef`], none
//! of them a bare index a caller could compute or confuse with an
//! output's. A kernel resolves a name to a reference once
//! ([`Kernel::coordinate`], [`Kernel::register_coordinate`],
//! [`Kernel::extern_ref`]).
//!
//! A reference describes an input of the kernel that resolved it, and
//! writes nothing by itself: no public method of a kernel takes one.
//! Writing through references is what an [`Assigner`] does. It holds
//! the kernel, resolves its references on that kernel when it is bound,
//! and keeps them, so a reference it writes through is always its own
//! kernel's: a reference resolved on a kernel of another program cannot
//! be handed to it, and that is a property of the types, checked at
//! compile time, with nothing compared when a value is put. A host
//! that drives several kernels of one program binds an assigner on each,
//! or forks a bound assigner ([`Assigner::fork`]), which carries its
//! references and plans to the fork, a kernel of the same program.
//!
//! A coordinate has two positions. Its *index* is its place among
//! [`Kernel::input_names`], where every coordinate counts once. Its
//! *slot* is its place in the flat form [`Kernel::put_coordinates`] takes,
//! where a `u64` coordinate is one value and a register coordinate is
//! two, low limb first. The two agree in a program with no register
//! coordinate.
//!
//! Putting a value is a change of that register and of no other,
//! whatever the value (runtime_model.md, Terms, "Change"): the steps
//! that read it are not current, and every step that reads none of the
//! inputs put keeps its value and is not recomputed. So a host puts
//! what moved, and nothing else, through an [`Assigner`]: all its bound
//! coordinates together ([`Assigner::put`]), or one alone
//! ([`Assigner::put_at`]).

use crate::ast::{Bits128, PortType, RegLanes, Value};
use crate::kernel::{Kernel, WriteError};

/// A `u64` coordinate of a kernel: an `input` declared with no type or
/// with `u64`, which a host puts a `u64` into through an [`Assigner`].
/// It describes the coordinate and writes nothing by itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CoordinateRef {
    index: u32,
    slot: u32,
}

impl CoordinateRef {
    /// The `u64` coordinate at `index` among a kernel's input names,
    /// whose value is at `slot` of the flat coordinate form. For the
    /// kernel, which knows the index is such a coordinate's.
    pub(crate) fn at(index: usize, slot: usize) -> Self {
        CoordinateRef {
            index: index as u32,
            slot: slot as u32,
        }
    }

    /// The coordinate's position among [`Kernel::input_names`].
    #[inline]
    pub fn index(self) -> usize {
        self.index as usize
    }

    /// The coordinate's position in the flat form
    /// [`Kernel::put_coordinates`] takes: [`Self::index`], plus one for
    /// every register coordinate declared before it.
    #[inline]
    pub fn slot(self) -> usize {
        self.slot as usize
    }
}

/// A register-word coordinate of a kernel: an `input` declared with a
/// register type (`reg128`, `reg_i32x4`, and the other `reg_*` views),
/// which a host puts a 128-bit word into through an [`Assigner`]. It
/// describes the coordinate and writes nothing by itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RegisterCoordinateRef {
    index: u32,
    slot: u32,
    lanes: RegLanes,
}

impl RegisterCoordinateRef {
    /// The register coordinate at `index` among a kernel's input
    /// names, whose low limb is at `slot` of the flat coordinate form
    /// and whose declared lane view is `lanes`. For the kernel, which
    /// knows the index is such a coordinate's.
    pub(crate) fn at(index: usize, slot: usize, lanes: RegLanes) -> Self {
        RegisterCoordinateRef {
            index: index as u32,
            slot: slot as u32,
            lanes,
        }
    }

    /// The coordinate's position among [`Kernel::input_names`].
    #[inline]
    pub fn index(self) -> usize {
        self.index as usize
    }

    /// The position of the word's low limb in the flat form
    /// [`Kernel::put_coordinates`] takes; its high limb is the next.
    #[inline]
    pub fn slot(self) -> usize {
        self.slot as usize
    }

    /// The lane view the coordinate was declared with, which every
    /// value it holds carries.
    #[inline]
    pub fn lanes(self) -> RegLanes {
        self.lanes
    }

    /// The register type the coordinate was declared with.
    #[inline]
    pub fn port_type(self) -> PortType {
        self.lanes.port_type()
    }
}

/// An extern of a kernel: an `extern` declaration, which a host sets a
/// typed value into, through an [`Assigner`] or by name
/// ([`Kernel::set_input`]). It describes the extern and writes nothing
/// by itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExternRef {
    index: u32,
    port_type: PortType,
}

impl ExternRef {
    /// The extern at `index` among a kernel's input names, of the type
    /// the kernel reports for it. For the kernel, which knows the index
    /// is an extern's.
    pub(crate) fn at(index: usize, port_type: PortType) -> Self {
        ExternRef {
            index: index as u32,
            port_type,
        }
    }

    /// The extern's position among [`Kernel::input_names`].
    #[inline]
    pub fn index(self) -> usize {
        self.index as usize
    }

    /// The type a value set into this extern must satisfy.
    #[inline]
    pub fn port_type(self) -> PortType {
        self.port_type
    }
}

/// What an engine works out once for putting a fixed set of `u64`
/// coordinates together: their registers, and the union of everything
/// those registers invalidate, in the engine's own unit (a node on the
/// interpreter, a step on the closure tier and native, a fusion unit
/// on pure native), each listed once however many of the coordinates
/// it reads. Putting through a plan writes the registers and marks
/// that union in one pass, where putting the coordinates one by one
/// walks each one's list and marks a shared reader once per
/// coordinate.
///
/// A plan is made by a kernel for itself
/// (`KernelInternals::plan_put`) and held by the [`Assigner`] bound to
/// that kernel, so it is never applied to another. Neither the type nor
/// the methods that make and apply it are reachable outside this crate:
/// each method takes a [`Seal`](crate::kernel::Seal) only the crate can
/// make.
#[derive(Clone)]
pub struct PutPlan {
    /// Where the engine keeps each coordinate, in the order their
    /// values are given: its input index on the interpreter, its
    /// buffer slot on a compiled engine.
    pub(crate) slots: Vec<usize>,
    /// The engine's invalidation units that read any of them.
    pub(crate) dependents: Vec<usize>,
}

/// The engine's invalidation units that read any of `places`, each
/// once, given each place's dependents by the engine's own list.
fn union_of<'a>(
    places: impl Iterator<Item = usize>,
    dependents: impl Fn(usize) -> &'a [usize],
) -> Vec<usize> {
    let mut union: Vec<usize> = places
        .flat_map(|place| dependents(place).iter().copied())
        .collect();
    union.sort_unstable();
    union.dedup();
    union
}

impl PutPlan {
    /// The plan for the coordinates the engine keeps at `slots`, given
    /// each one's dependents by the engine's own list.
    pub(crate) fn over<'a>(slots: &[usize], dependents: impl Fn(usize) -> &'a [usize]) -> Self {
        PutPlan {
            slots: slots.to_vec(),
            dependents: union_of(slots.iter().copied(), dependents),
        }
    }
}

/// [`PutPlan`] for register coordinates: where the engine keeps each
/// word, the lane view each was declared with, and the union of
/// everything the words invalidate, each unit listed once.
///
/// A plan is made by a kernel for itself
/// (`KernelInternals::plan_put_registers`) and held by the
/// [`Assigner`] bound to that kernel, so it is never applied to
/// another; like [`PutPlan`], it is not reachable outside this crate.
#[derive(Clone)]
pub struct RegisterPutPlan {
    /// Where the engine keeps each word, in the order the words are
    /// given, with the lane view it was declared with: the word's
    /// input index on the interpreter, and on a compiled engine the
    /// buffer slot of its low limb, whose high limb is the next slot.
    pub(crate) registers: Vec<(usize, RegLanes)>,
    /// The engine's invalidation units that read any of them.
    pub(crate) dependents: Vec<usize>,
}

impl RegisterPutPlan {
    /// The interpreter's plan: each word is one typed input, at its
    /// input index, with the dependents the engine lists for it.
    pub(crate) fn over_inputs<'a>(
        registers: &[RegisterCoordinateRef],
        dependents: impl Fn(usize) -> &'a [usize],
    ) -> Self {
        RegisterPutPlan {
            registers: registers.iter().map(|r| (r.index(), r.lanes())).collect(),
            dependents: union_of(registers.iter().map(|r| r.index()), dependents),
        }
    }

    /// A compiled engine's plan: each word is two buffer slots from
    /// its low limb's. The engine lists one set of dependents for both
    /// slots of a word, so the low limb's list is the word's.
    pub(crate) fn over_slot_pairs<'a>(
        registers: &[RegisterCoordinateRef],
        dependents: impl Fn(usize) -> &'a [usize],
    ) -> Self {
        RegisterPutPlan {
            registers: registers.iter().map(|r| (r.slot(), r.lanes())).collect(),
            dependents: union_of(registers.iter().map(|r| r.slot()), dependents),
        }
    }
}

/// How a binding ([`Assigner`], [`Accessor`](crate::kernel::Accessor))
/// holds its kernel: borrowed, as `&mut dyn Kernel`, for a host that
/// binds around a loop and keeps the kernel afterwards; or owned, as
/// `Box<dyn Kernel>`, for a host that keeps the binding in a struct or
/// moves it to another thread, as it would keep the kernel.
///
/// Sealed: a binding resolves its references on the kernel it holds and
/// applies them to that kernel every cycle, unchecked, so what holds the
/// kernel must give back the same kernel each time. The two forms
/// polydat implements do, and nothing outside polydat implements it.
pub trait HeldKernel: held::Form {
    /// The kernel held.
    fn kernel_ref(&self) -> &dyn Kernel;

    /// The kernel held, mutably.
    fn kernel_mut(&mut self) -> &mut dyn Kernel;
}

mod held {
    /// What keeps [`HeldKernel`](super::HeldKernel) to polydat's own
    /// forms.
    pub trait Form {}
}

impl<'k, 'o> held::Form for &'k mut (dyn Kernel + 'o) {}

impl<'k, 'o> HeldKernel for &'k mut (dyn Kernel + 'o) {
    #[inline]
    fn kernel_ref(&self) -> &dyn Kernel {
        &**self
    }

    #[inline]
    fn kernel_mut(&mut self) -> &mut dyn Kernel {
        &mut **self
    }
}

impl held::Form for Box<dyn Kernel> {}

impl HeldKernel for Box<dyn Kernel> {
    #[inline]
    fn kernel_ref(&self) -> &dyn Kernel {
        &**self
    }

    #[inline]
    fn kernel_mut(&mut self) -> &mut dyn Kernel {
        &mut **self
    }
}

/// The panic of a write through a binding given another count of values
/// than it bound of `kind`: made before anything is written, out of line
/// so the per-cycle write carries only the comparison.
#[cold]
#[inline(never)]
#[track_caller]
fn wrong_count(kind: &str, given: usize, bound: usize) -> ! {
    panic!("one value per bound {kind}: {given} given for {bound} bound")
}

/// A fixed set of one kernel's inputs, bound to that kernel: the `u64`
/// coordinates, register coordinates and externs named when it was
/// made, each resolved once.
///
/// It holds the kernel (`K`, borrowed or owned: [`HeldKernel`]), so it
/// can write to no other, and what it writes through are references the
/// kernel itself resolved. No reference enters it from outside: it is
/// bound by name, and the references it reports ([`Self::coordinates`]
/// and the like) are copies that describe its inputs and write nothing.
/// So a reference resolved on a kernel of another program cannot reach
/// a write, by type, and a put checks nothing. While it lives the kernel
/// is reached through it ([`Self::kernel`]), to pull between writes.
///
/// The example names the crate it is in, and uses only the nodes that
/// crate keeps; through the `polydat` facade the paths are
/// `polydat::kernel::Assigner` and the like, and a program calls the
/// whole node library.
///
/// ```
/// use polydat_core::ast::Value;
/// use polydat_core::kernel::Assigner;
///
/// let mut kernel = polydat_core::dsl::compile(
///     r#"
///     input cycle: u64
///     input shard: u64
///     extern region: str = "us-east"
///     label := "{region}/{shard}"
///     key   := "{label}/row-{cycle}"
/// "#,
///     &polydat_core::dsl::CompileOptions::default(),
/// )?;
/// // The coordinates to put together, no register coordinates, one
/// // extern; then the outputs to read with them.
/// let mut drive =
///     Assigner::bind(kernel.as_mut(), &["cycle", "shard"], &[], &["region"])?
///         .reading(&["key"])?;
/// drive.set_at(0, Value::Str("eu-west".into()))?;
/// let mut row: Vec<Value> = Vec::new();
/// for cycle in 0..3u64 {
///     drive.put(&[cycle, 7]);
///     drive.pull_into(&mut row);
///     assert_eq!(row[0].as_str(), format!("eu-west/7/row-{cycle}"));
/// }
/// // One coordinate alone: `shard` is not written, and `label`, which
/// // reads only `shard` and `region`, is not computed again.
/// drive.put_at(0, 9);
/// assert_eq!(drive.pull_at(0).as_str(), "eu-west/7/row-9");
/// // Between writes the kernel is driven through the assigner.
/// assert_eq!(drive.kernel().pull("label").as_str(), "eu-west/7");
/// // A fork is a kernel of the same program, so the binding carries to
/// // it whole: an owned assigner on the fork, nothing resolved again,
/// // and the original left as it was.
/// let mut fork = drive.fork();
/// fork.put_at(0, 10);
/// assert_eq!(fork.pull_at(0).as_str(), "eu-west/7/row-10");
/// assert_eq!(drive.pull_at(0).as_str(), "eu-west/7/row-9");
/// // A name of the wrong kind binds nothing.
/// assert!(Assigner::bind(kernel.as_mut(), &["region"], &[], &[]).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct Assigner<K: HeldKernel> {
    kernel: K,
    coordinates: Vec<CoordinateRef>,
    registers: Vec<RegisterCoordinateRef>,
    externs: Vec<ExternRef>,
    /// What the kernel's engine worked out for putting the bound `u64`
    /// coordinates together.
    plan: PutPlan,
    /// The same for the bound register coordinates. The two kinds are
    /// put apart, so each plan marks only what its own coordinates
    /// invalidate.
    register_plan: RegisterPutPlan,
    /// The outputs this assigner reads, with the engine's plan for
    /// reading them together: none until [`Self::reading`] names them.
    reads: crate::kernel::ReadSet,
}

impl<K: HeldKernel> Assigner<K> {
    /// Bind `kernel`'s inputs: the `u64` coordinates named, then the
    /// register coordinates named, then the externs named, each in the
    /// order given, which is the order [`Self::put`],
    /// [`Self::put_registers`] and [`Self::set`] take their values in.
    /// `kernel` is borrowed (`kernel.as_mut()`) or owned (the
    /// `Box<dyn Kernel>` itself, given back by [`Self::into_kernel`]).
    /// A name that is not an input of the kind asked for is refused:
    /// [`WriteError::UnknownWire`] for no such input,
    /// [`WriteError::CoordinateSlot`] for a coordinate named as an
    /// extern, [`WriteError::ExternSlot`] for an extern named as a
    /// coordinate, [`WriteError::RegisterCoordinate`] for a register
    /// coordinate named as a `u64` one, and
    /// [`WriteError::U64Coordinate`] for the reverse.
    pub fn bind(
        kernel: K,
        coordinates: &[&str],
        registers: &[&str],
        externs: &[&str],
    ) -> Result<Self, WriteError> {
        let held = kernel.kernel_ref();
        let coordinates: Vec<CoordinateRef> = coordinates
            .iter()
            .map(|name| held.coordinate(name))
            .collect::<Result<_, _>>()?;
        let plan = held.plan_put(crate::kernel::SEAL, &coordinates);
        let registers: Vec<RegisterCoordinateRef> = registers
            .iter()
            .map(|name| held.register_coordinate(name))
            .collect::<Result<_, _>>()?;
        let register_plan = held.plan_put_registers(crate::kernel::SEAL, &registers);
        let externs = externs
            .iter()
            .map(|name| held.extern_ref(name))
            .collect::<Result<_, _>>()?;
        Ok(Assigner {
            kernel,
            coordinates,
            registers,
            externs,
            plan,
            register_plan,
            reads: crate::kernel::ReadSet::default(),
        })
    }

    /// Put every bound `u64` coordinate, in the order they were bound.
    /// The registers are written and everything that reads any of them
    /// is marked once, from the union the engine worked out when the
    /// assigner was bound, a plan of the engine's own that nothing
    /// outside polydat names or applies. The bound register coordinates
    /// are not written.
    ///
    /// # Panics
    ///
    /// If `values` does not hold one value per bound `u64` coordinate.
    #[inline]
    pub fn put(&mut self, values: &[u64]) {
        assert_eq!(
            values.len(),
            self.coordinates.len(),
            "one value per bound coordinate"
        );
        self.kernel
            .kernel_mut()
            .put_planned(crate::kernel::SEAL, &self.plan, values);
    }

    /// Put the bound `u64` coordinate at `position` alone; the others
    /// are not written. It is the change [`Kernel::put_coordinates`] makes
    /// to that one register: the steps that read it are not current,
    /// and the steps that read only the others keep their values and
    /// are not recomputed. Puts made before a read all take effect at
    /// that read, the later of two puts to one coordinate being the
    /// value it holds.
    ///
    /// # Panics
    ///
    /// If `position` is past the bound `u64` coordinates.
    #[inline]
    pub fn put_at(&mut self, position: usize, value: u64) {
        let coordinate = self.coordinates[position];
        self.kernel
            .kernel_mut()
            .put_resolved(crate::kernel::SEAL, coordinate, value);
    }

    /// Put every bound register coordinate, in the order they were
    /// bound. The words are written and everything that reads any of
    /// them is marked once, from the engine's plan for them. The bound
    /// `u64` coordinates are not written.
    ///
    /// # Panics
    ///
    /// If `words` does not hold one word per bound register
    /// coordinate.
    #[inline]
    pub fn put_registers(&mut self, words: &[Bits128]) {
        assert_eq!(
            words.len(),
            self.registers.len(),
            "one word per bound register coordinate"
        );
        self.kernel.kernel_mut().put_registers_planned(
            crate::kernel::SEAL,
            &self.register_plan,
            words,
        );
    }

    /// Put the bound register coordinate at `position` alone, both
    /// limbs of `word` under the lane view it was declared with; the
    /// others are not written.
    ///
    /// # Panics
    ///
    /// If `position` is past the bound register coordinates.
    #[inline]
    pub fn put_register_at(&mut self, position: usize, word: Bits128) {
        let coordinate = self.registers[position];
        self.kernel
            .kernel_mut()
            .put_register_resolved(crate::kernel::SEAL, coordinate, word);
    }

    /// Set every bound extern, in the order they were bound, under the
    /// rule of [`Kernel::set_input`]. The first value its extern
    /// refuses is returned as the error, and the externs before it are
    /// written.
    ///
    /// # Panics
    ///
    /// If `values` does not hold one value per bound extern, before any
    /// is written, as every write of several values through a binding
    /// checks the count first ([`Self::put`], [`Self::put_registers`]).
    pub fn set<I>(&mut self, values: I) -> Result<(), WriteError>
    where
        I: IntoIterator<Item = Value>,
        I::IntoIter: ExactSizeIterator,
    {
        let values = values.into_iter();
        let externs = self.externs.as_slice();
        if values.len() != externs.len() {
            wrong_count("extern", values.len(), externs.len());
        }
        let kernel = self.kernel.kernel_mut();
        for (ext, value) in externs.iter().zip(values) {
            kernel.set_input_at(crate::kernel::SEAL, ext.index(), value)?;
        }
        Ok(())
    }

    /// Set the bound extern at `position` alone, under the rule of
    /// [`Kernel::set_input`].
    ///
    /// # Panics
    ///
    /// If `position` is past the bound externs.
    pub fn set_at(&mut self, position: usize, value: Value) -> Result<(), WriteError> {
        let index = self.externs[position].index();
        self.kernel
            .kernel_mut()
            .set_input_at(crate::kernel::SEAL, index, value)
    }

    /// The bound `u64` coordinates, in order: what each is, not a way
    /// to write it.
    pub fn coordinates(&self) -> &[CoordinateRef] {
        &self.coordinates
    }

    /// The bound register coordinates, in order.
    pub fn registers(&self) -> &[RegisterCoordinateRef] {
        &self.registers
    }

    /// The bound externs, in order.
    pub fn externs(&self) -> &[ExternRef] {
        &self.externs
    }

    /// The kernel this assigner is bound to, to pull from or otherwise
    /// drive between writes.
    #[inline]
    pub fn kernel(&mut self) -> &mut dyn Kernel {
        self.kernel.kernel_mut()
    }

    /// The kernel, given back: the binding ends.
    pub fn into_kernel(self) -> K {
        self.kernel
    }

    /// This binding on a fork of its kernel ([`Kernel::fork`]): the
    /// same inputs and outputs, with the references and plans this one
    /// holds, on a new kernel it owns. A fork is a kernel of the same
    /// program, so what was resolved and planned here is the fork's as
    /// well, and nothing is resolved again. A write to either does not
    /// reach the other's inputs.
    pub fn fork(&self) -> Assigner<Box<dyn Kernel>> {
        Assigner {
            kernel: self.kernel.kernel_ref().fork(),
            coordinates: self.coordinates.clone(),
            registers: self.registers.clone(),
            externs: self.externs.clone(),
            plan: self.plan.clone(),
            register_plan: self.register_plan.clone(),
            reads: self.reads.clone(),
        }
    }

    /// This assigner as a closure that puts the bound `u64`
    /// coordinates: for a caller that wants a function of the values
    /// and nothing else.
    pub fn into_put(mut self) -> impl FnMut(&[u64]) {
        move |values| self.put(values)
    }

    /// This assigner, also bound to the outputs named, in the order
    /// given: a host then puts and reads through one object, which
    /// holds the kernel for both. The outputs are resolved on the
    /// kernel this assigner holds and its engine plans their read, as
    /// for an [`Accessor`](crate::kernel::Accessor); a set named
    /// earlier is replaced. A name that is not an output is refused
    /// with
    /// [`ReadError::UnknownOutput`](crate::kernel::ReadError::UnknownOutput).
    pub fn reading(mut self, outputs: &[&str]) -> Result<Self, crate::kernel::ReadError> {
        self.reads = crate::kernel::ReadSet::resolve(self.kernel.kernel_ref(), outputs)?;
        Ok(self)
    }

    /// Read every output named to [`Self::reading`], as one read, into
    /// `into`: [`Accessor::pull_into`](crate::kernel::Accessor::pull_into)
    /// on this assigner's kernel. With no outputs named, `into` is left
    /// empty.
    #[inline]
    pub fn pull_into(&mut self, into: &mut Vec<Value>) {
        self.reads.pull_into(self.kernel.kernel_mut(), into);
    }

    /// Read the output at `position` among those named to
    /// [`Self::reading`], alone.
    ///
    /// # Panics
    ///
    /// If `position` is past the outputs named.
    #[inline]
    pub fn pull_at(&mut self, position: usize) -> Value {
        self.reads.pull_at(self.kernel.kernel_mut(), position)
    }

    /// The outputs named to [`Self::reading`], in order.
    pub fn outputs(&self) -> &[crate::kernel::OutputRef] {
        self.reads.outputs()
    }

    /// How many outputs are named to [`Self::reading`]: the positions
    /// [`Self::pull_at`] takes, and the length [`Self::pull_into`] leaves
    /// its vector at, as for an [`Accessor`](crate::kernel::Accessor).
    pub fn len(&self) -> usize {
        self.reads.outputs().len()
    }

    /// Whether no output is named to [`Self::reading`].
    pub fn is_empty(&self) -> bool {
        self.reads.outputs().is_empty()
    }
}

impl<K: HeldKernel> std::fmt::Debug for Assigner<K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Assigner")
            .field("engine", &self.kernel.kernel_ref().engine())
            .field("coordinates", &self.coordinates)
            .field("registers", &self.registers)
            .field("externs", &self.externs)
            .field("outputs", &self.reads.outputs())
            .finish()
    }
}
