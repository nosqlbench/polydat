// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Binding a child kernel under a parent, on any engine
//! (native_scope_trees.md §5).
//!
//! A scope tree is built by binding each child under its parent: the
//! parent's cells attached, its values copied in, the child's scope-init
//! constants materialized. The wiring is over `dyn Kernel` on both sides,
//! so a child of any engine binds under a parent of any engine, and a
//! parent shared across threads may have children bound under it from
//! several at once (`Kernel: Sync`).

use std::sync::Arc;

use crate::ast::Value;
use crate::kernel::{Kernel, KernelProgram, PolydatKernel, WriteError};

/// A kernel of `program` bound under `parent`: `iter_bindings` written
/// first, so the child's own scope coordinates see them, then the
/// parent's cells attached and its values copied in.
///
/// What the child holds when this returns is what its scope knows at
/// construction. A parent `const`, and anything else fixed when the
/// parent was initialized, is in the child's input of the same name,
/// by value, and [`Kernel::input_value`] reads it. A value the parent
/// computes per cycle is attached as a cell and holds nothing until
/// the parent computes it. So a child that needs a fact at
/// construction declares an `extern` for the constant, not for a
/// per-cycle value made from it ([host questions guide], and
/// scope_model.md §4 for the rule form by form).
///
/// [host questions guide]: https://github.com/nosqlbench/polydat/blob/main/crates/polydat/docs/guides/host_questions.md
///
/// The kernel's [`Kernel::program_id`] is `program`'s, whichever engine
/// `program` is on, so a host that sealed a plan of indices against the
/// program can use it on every kernel bound from it.
pub fn bind_under(
    parent: &dyn Kernel,
    program: Arc<dyn KernelProgram>,
    iter_bindings: &[(String, Value)],
) -> Result<Box<dyn Kernel>, crate::KernelError> {
    let mut child = program.create_uninitialized();
    for (var, value) in iter_bindings {
        child
            .set_input(var, value.clone())
            .map_err(crate::KernelError::Write)?;
    }
    // Binding initializes the child once the parent's values are in.
    PolydatKernel::wire_child_under(child.as_mut(), parent)?;
    Ok(child)
}

/// Write `value`, which a binder took from the parent scope, into
/// `child`'s input `index`, named `name`: the one rule of every binder
/// copy (input_variance.md §7), whichever binder makes it.
///
/// The copy is written under the host-write rule, so the child's slot
/// decides what it accepts:
///
/// - A slot that takes the value holds it as the parent does. That is a
///   declared or inferred input the value already satisfies, and an
///   open, converted input, whose `Dyn` slot takes any value and whose
///   converter converts it at the pull.
/// - A slot that refuses the value takes it converted through the
///   boundary adapter catalog, when the input's type was inferred.
/// - Otherwise the copy is refused.
///
/// A refused copy is [`WriteError::FromParent`], naming the input, the
/// slot's type, and the type of the parent's value: a declared input of
/// another type, and an inferred one the catalog cannot convert the
/// value into, whether it has no adapter for the pair or the adapter
/// fails on this value. A number outside the range of the input's type
/// is [`WriteError::OutOfRange`], in the form the parent holds it: a
/// carrier past a narrow type's range, and a value the conversion into
/// an inferred input refuses for its range (`convert::to_port`).
pub(crate) fn copy_from_parent(
    child: &mut dyn Kernel,
    index: usize,
    name: &str,
    value: Value,
) -> Result<(), WriteError> {
    // `None` is taken by every input, so a refused value has a type.
    let got = value.port_type().unwrap_or(crate::ast::PortType::Dyn);
    let from_parent = |e: WriteError| match e {
        WriteError::TypeMismatch { slot, expected, .. } => WriteError::FromParent {
            slot,
            expected,
            got,
        },
        other => other,
    };
    if child.input_type_origin(name) != Some(crate::kernel::TypeOrigin::Inferred) {
        return child
            .set_input_at(crate::kernel::SEAL, index, value)
            .map_err(from_parent);
    }
    // The slot is asked first, so a `Dyn` slot gets the value as
    // written, and the type a refusal names is the slot's own.
    match child.set_input_at(crate::kernel::SEAL, index, value.clone()) {
        Err(WriteError::TypeMismatch { slot, expected, .. }) => {
            // The conversion a host makes with `to_port`, so a number
            // outside the slot's range is refused as one, in the form
            // the parent holds it.
            let refusal = match crate::convert::to_port(value.clone(), expected) {
                Ok(converted) => {
                    return child
                        .set_input_at(crate::kernel::SEAL, index, converted)
                        .map_err(from_parent);
                }
                Err(e) => e.refusal,
            };
            if let crate::convert::ConvertRefusal::OutOfRange(given) = refusal {
                return Err(WriteError::OutOfRange {
                    slot,
                    expected,
                    value: given,
                });
            }
            // The catalog's own account of any other refusal, which logs
            // what the author can do about a pair it has no adapter for.
            match crate::kernel::state::adapt_boundary_value(name, expected, value) {
                Ok(converted) => child
                    .set_input_at(crate::kernel::SEAL, index, converted)
                    .map_err(from_parent),
                Err(_) => Err(WriteError::FromParent {
                    slot,
                    expected,
                    got,
                }),
            }
        }
        other => other,
    }
}

/// Copy `parent`'s input values into `child`'s inputs of the same name:
/// what carries a cascade of externs down a scope tree past what the
/// child imports as outputs.
///
/// Coordinates are not copied; a host positions a child with
/// `put_coordinates`. An input with no value on the parent is skipped. Each
/// copy is the binder's (input_variance.md §7): a converted input takes
/// the value as written, an inferred one takes it converted through the
/// boundary adapter catalog, and a value the child's input refuses is
/// [`WriteError::FromParent`] naming both, not a skip.
pub fn propagate_inputs(parent: &dyn Kernel, child: &mut dyn Kernel) -> Result<(), WriteError> {
    let child_coords = child.coord_count();
    for (index, name) in parent.input_names().iter().enumerate() {
        let Some(value) = parent.input_value_at(crate::kernel::SEAL, index) else {
            continue;
        };
        if matches!(value, Value::None) {
            continue;
        }
        let Some(child_index) = child.input_index(crate::kernel::SEAL, name) else {
            continue;
        };
        // A coordinate is positioned with `put_coordinates`; a cell-bound slot
        // reads its cell, and writing it would publish into a register
        // the whole scope shares.
        if child_index < child_coords
            || child.input_is_cell_bound_at(crate::kernel::SEAL, child_index)
        {
            continue;
        }
        copy_from_parent(child, child_index, name, value)?;
    }
    Ok(())
}
