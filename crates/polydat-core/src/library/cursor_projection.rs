// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The nodes behind a cursor's `partitions` projection
//! (for_traversal.md §3.3, cursor_partitions.md §7.2).
//!
//! The compiler wires one of these as `<cursor>__partitions` for every
//! fixed-extent cursor: [`CursorPartitions`] for a cursor declared
//! `over` a value, and [`CursorWholePartitions`] for one with no `over`
//! clause. Each takes the cursor's range bounds as wires, so the list
//! follows an extent the program computes, and carries the cursor limit
//! as a constant. Both compute [`cursor_partition_list`], which is what
//! a host gets from `cursor_over_partitions_on` for the same cursor.
//!
//! A node here panics on a clause that denotes no partition list, as
//! the `partitions` node does on a bad spec; a literal spec over a
//! literal extent is refused when the cursor is compiled, before either
//! of them runs.

use crate::ast::Value;
use crate::derive_support::Ext;
use crate::iteration::cursor_partition::{PartitionList, cursor_partition_list};

/// The partition list of a cursor with no `over` clause: one partition,
/// the whole of the cursor's extent.
///
/// The compiler wires this node as the `partitions` projection of such
/// a cursor. `start` and `end` are the cursor's range bounds and
/// `limit` its cursor limit, `u64::MAX` when it has none.
///
/// Signature: `cursor_whole_partitions(start: u64, end: u64, limit: u64) -> PartitionList`
#[crate::polydat_node(category = Arithmetic)]
fn cursor_whole_partitions(
    start: u64,
    end: u64,
    limit: crate::derive_support::Const<u64>,
) -> Ext<PartitionList> {
    let parts = cursor_partition_list(None, start, end, *limit)
        .unwrap_or_else(|e| panic!("cursor partitions: {e}"));
    Ext(PartitionList::new(parts))
}

/// The partition list of a cursor declared `over` a value: a spec
/// string resolved against the cursor's extent, or a `Partition`, a
/// `PartitionSpec` or a `PartitionList` resolved or re-projected onto
/// it.
///
/// The compiler wires this node as the `partitions` projection of such
/// a cursor, with the `over` clause's wire, a string or an extension
/// value, as `over`. `start` and `end` are the cursor's range bounds
/// and `limit` its cursor limit, `u64::MAX` when it has none. Panics
/// when the value denotes no partition list: a spec that does not parse
/// or does not fit the extent, or a value of another type.
///
/// Signature: `cursor_partitions(over: str | ext, start: u64, end: u64, limit: u64) -> PartitionList`
#[crate::polydat_node(category = Arithmetic)]
fn cursor_partitions(
    over: Value,
    start: u64,
    end: u64,
    limit: crate::derive_support::Const<u64>,
) -> Ext<PartitionList> {
    let parts = cursor_partition_list(Some(&over), start, end, *limit)
        .unwrap_or_else(|e| panic!("cursor partitions over {}: {e}", over.to_display_string()));
    Ext(PartitionList::new(parts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{PolydatNode, PortType};
    use crate::iteration::cursor_partition::{parse, resolve};

    fn bounds(v: &Value) -> Vec<(u64, u64)> {
        v.as_partition_list()
            .expect("a partition list")
            .as_slice()
            .iter()
            .map(|p| (p.start_ord, p.end_ord))
            .collect()
    }

    #[test]
    fn a_cursor_with_no_over_clause_has_one_partition_its_whole_extent() {
        let node = CursorWholePartitions::new(u64::MAX);
        let mut out = [Value::None];
        node.eval(&[Value::U64(5), Value::U64(25)], &mut out);
        assert_eq!(bounds(&out[0]), vec![(0, 20)]);
    }

    #[test]
    fn a_spec_resolves_against_the_limited_extent() {
        let node = CursorPartitions::new(PortType::Str, 8);
        let mut out = [Value::None];
        node.eval(
            &[Value::Str("*/4".into()), Value::U64(0), Value::U64(100)],
            &mut out,
        );
        assert_eq!(bounds(&out[0]), vec![(0, 2), (2, 4), (4, 6), (6, 8)]);
    }

    #[test]
    fn a_partition_value_is_reprojected_onto_the_extent() {
        let half = resolve(&parse("50%..100%").unwrap(), 0, 100).unwrap()[0];
        let node = CursorPartitions::new(PortType::Ext, u64::MAX);
        let mut out = [Value::None];
        node.eval(
            &[Value::from_partition(half), Value::U64(0), Value::U64(1000)],
            &mut out,
        );
        assert_eq!(bounds(&out[0]), vec![(500, 1000)]);
    }
}
