// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! References to a kernel's input slots, and the forms that assign
//! through them.
//!
//! An input is a coordinate or an extern, and the two are written
//! differently: a coordinate takes a `u64`, an extern a typed
//! [`Value`]. The kinds are therefore two types, [`CoordinateRef`] and
//! [`ExternRef`], so a write of the wrong kind does not compile, and
//! neither is a bare index a caller could compute or confuse with an
//! output's. A kernel resolves a name to a reference once
//! ([`Kernel::coordinate`], [`Kernel::extern_ref`]); a write through
//! the reference looks nothing up.
//!
//! Putting a value is a change of that register and of no other,
//! whatever the value (runtime_model.md, Terms, "Change"): the steps
//! that read it are not current, and every step that reads none of the
//! inputs put keeps its value and is not recomputed. So a host puts
//! what moved, and nothing else:
//!
//! - one at a time, with [`Kernel::put`] and [`Kernel::set`];
//! - as a list of [`Assignment`]s, each a reference with its value
//!   ([`Kernel::assign`]);
//! - through an [`Assigner`], which is bound to one kernel and to a
//!   fixed set of its inputs.
//!
//! A reference is a property of a program: it is good for every kernel
//! of the program it was resolved on (a fork, a kernel the program
//! creates), and means nothing to a kernel of another. Nothing in a
//! reference's type says which program it belongs to, so the forms
//! that take one from the caller trust it; an [`Assigner`] needs no
//! such trust, since it resolves its references on the kernel it
//! holds and can be applied to no other.

use crate::ast::{PortType, Value};
use crate::kernel::{Kernel, WriteError};

/// A coordinate of a program: an `input` declaration, which a host
/// puts a `u64` into.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CoordinateRef {
    index: u32,
}

impl CoordinateRef {
    /// The coordinate at `index` among a kernel's input names. For the
    /// kernel, which knows the index is a coordinate's.
    pub(crate) fn at(index: usize) -> Self {
        CoordinateRef {
            index: index as u32,
        }
    }

    /// The coordinate's position among [`Kernel::input_names`].
    #[inline]
    pub fn index(self) -> usize {
        self.index as usize
    }

    /// This coordinate, assigned `value`.
    #[inline]
    pub fn to(self, value: u64) -> Assignment {
        Assignment::Coordinate(self, value)
    }
}

/// An extern of a program: an `extern` declaration, which a host sets
/// a typed value into.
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

    /// This extern, assigned `value`.
    #[inline]
    pub fn to(self, value: Value) -> Assignment {
        Assignment::Extern(self, value)
    }
}

/// One input and the value to write into it: a coordinate with a
/// `u64`, or an extern with a typed value. Built with
/// [`CoordinateRef::to`] and [`ExternRef::to`], so the value is of the
/// kind its input takes.
#[derive(Clone, Debug, PartialEq)]
pub enum Assignment {
    /// Put a coordinate.
    Coordinate(CoordinateRef, u64),
    /// Set an extern.
    Extern(ExternRef, Value),
}

/// What an engine works out once for putting a fixed set of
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
/// that kernel, so it is never applied to another.
pub struct PutPlan {
    /// The coordinates' input indices, in the order their values are
    /// given.
    pub(crate) slots: Vec<usize>,
    /// The engine's invalidation units that read any of them.
    pub(crate) dependents: Vec<usize>,
    /// The coordinates as a changed-input mask, for an engine that
    /// keeps one.
    pub(crate) mask: crate::kernel::ProvMask,
}

impl PutPlan {
    /// The plan for `slots`, given each one's dependents by the
    /// engine's own list.
    pub(crate) fn over<'a>(slots: &[usize], dependents: impl Fn(usize) -> &'a [usize]) -> Self {
        let mut union: Vec<usize> = slots
            .iter()
            .flat_map(|&slot| dependents(slot).iter().copied())
            .collect();
        union.sort_unstable();
        union.dedup();
        let mut mask = crate::kernel::ProvMask::empty();
        for &slot in slots {
            mask.set(slot);
        }
        PutPlan {
            slots: slots.to_vec(),
            dependents: union,
            mask,
        }
    }
}

/// A fixed set of one kernel's inputs, bound to that kernel: the
/// coordinates and externs named when it was made, each resolved once.
///
/// It holds the kernel, so it can write to no other, and what it
/// writes through are references the kernel itself resolved. While it
/// lives the kernel is reached through it ([`Self::kernel`]), to pull
/// between writes.
///
/// ```ignore
/// let mut drive = Assigner::bind(kernel.as_mut(), &["cycle"], &["region"])?;
/// drive.set_at(0, Value::Str("eu-west".into()))?;
/// for cycle in 0..3 {
///     drive.put(&[cycle]);
///     let id = drive.kernel().pull("user_id");
/// }
/// ```
pub struct Assigner<'k> {
    kernel: &'k mut dyn Kernel,
    coordinates: Vec<CoordinateRef>,
    externs: Vec<ExternRef>,
    /// What the kernel's engine worked out for putting the bound
    /// coordinates together.
    plan: PutPlan,
}

impl<'k> Assigner<'k> {
    /// Bind `kernel`'s inputs: the coordinates named, then the externs
    /// named, each in the order given, which is the order
    /// [`Self::put`] and [`Self::set`] take their values in. A name
    /// that is not an input of the kind asked for is refused:
    /// [`WriteError::UnknownWire`] for no such input,
    /// [`WriteError::CoordinateSlot`] for a coordinate named as an
    /// extern, and [`WriteError::ExternSlot`] for an extern named as a
    /// coordinate.
    pub fn bind(
        kernel: &'k mut dyn Kernel,
        coordinates: &[&str],
        externs: &[&str],
    ) -> Result<Self, WriteError> {
        let coordinates: Vec<CoordinateRef> = coordinates
            .iter()
            .map(|name| kernel.coordinate(name))
            .collect::<Result<_, _>>()?;
        let slots: Vec<usize> = coordinates.iter().map(|c| c.index()).collect();
        let plan = kernel.plan_put(&slots);
        let externs = externs
            .iter()
            .map(|name| kernel.extern_ref(name))
            .collect::<Result<_, _>>()?;
        Ok(Assigner {
            kernel,
            coordinates,
            externs,
            plan,
        })
    }

    /// Put every bound coordinate, in the order they were bound. The
    /// registers are written and everything that reads any of them is
    /// marked once, from the union the engine worked out when the
    /// assigner was bound ([`PutPlan`]).
    ///
    /// # Panics
    ///
    /// If `values` does not hold one value per bound coordinate.
    #[inline]
    pub fn put(&mut self, values: &[u64]) {
        assert_eq!(
            values.len(),
            self.coordinates.len(),
            "one value per bound coordinate"
        );
        self.kernel.put_planned(&self.plan, values);
    }

    /// Put the bound coordinate at `position` alone; the others are
    /// not written.
    ///
    /// # Panics
    ///
    /// If `position` is past the bound coordinates.
    #[inline]
    pub fn put_at(&mut self, position: usize, value: u64) {
        self.kernel.put(self.coordinates[position], value);
    }

    /// Set every bound extern, in the order they were bound. The first
    /// value its extern refuses is returned as the error, and the
    /// externs before it are written.
    ///
    /// # Panics
    ///
    /// If `values` does not hold one value per bound extern.
    pub fn set(&mut self, values: impl IntoIterator<Item = Value>) -> Result<(), WriteError> {
        let mut written = 0;
        for (value, &ext) in values.into_iter().zip(&self.externs) {
            self.kernel.set(ext, value)?;
            written += 1;
        }
        assert_eq!(written, self.externs.len(), "one value per bound extern");
        Ok(())
    }

    /// Set the bound extern at `position` alone.
    ///
    /// # Panics
    ///
    /// If `position` is past the bound externs.
    pub fn set_at(&mut self, position: usize, value: Value) -> Result<(), WriteError> {
        self.kernel.set(self.externs[position], value)
    }

    /// The bound coordinates, in order.
    pub fn coordinates(&self) -> &[CoordinateRef] {
        &self.coordinates
    }

    /// The bound externs, in order.
    pub fn externs(&self) -> &[ExternRef] {
        &self.externs
    }

    /// The kernel this assigner is bound to, to pull from or otherwise
    /// drive between writes.
    #[inline]
    pub fn kernel(&mut self) -> &mut dyn Kernel {
        self.kernel
    }

    /// This assigner as a closure that puts the bound coordinates: for
    /// a caller that wants a function of the values and nothing else.
    pub fn into_put(mut self) -> impl FnMut(&[u64]) + 'k {
        move |values| self.put(values)
    }
}
