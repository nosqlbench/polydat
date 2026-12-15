// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! `log_debug` / `log_info` / `log_warn` / `log_error` — pass-through
//! logging node functions (composition_substrate.md §8.5).
//!
//! Each takes one wire input, emits a single diag line at the named
//! level containing the value's display form read by the type its wire
//! declares (an `f32` 1.5 is `1.5`, not the integer its bit pattern
//! is), and returns the input unchanged. Each accepts `None`: a value
//! that is not there, an unset extern or an interpolation over one, is
//! logged as `None` and passed on as `None` (none_semantics.md, "Side
//! channels"). The pass-through return value lets workloads insert
//! logging into a binding chain without restructuring:
//!
//! ```yaml
//! result: |
//!   has_sai := log_info(regex_match(body, "..."))
//! ```
//!
//! Probe phases run rarely and gate downstream dispatch — surfacing
//! the detected facts at session start without a custom readout is
//! the load-bearing use case.
//!
//! Diag emission routes through [`crate::library::support::audit`] so the
//! host's installed audit sink forwards every line to its own logger
//! alongside the rest of the run trace. With no sink installed (unit
//! tests, dryrun, pre-init) each line is a `log` crate record at its
//! level, which the host's `log` logger shows or drops.

use crate::ast::Value;
use crate::derive_support::DeclaredValue;

/// Log `<fn_name>: <value>` at `level`, the value written as
/// [`DeclaredValue::to_display_string`] writes it, and a value that is
/// not there written `None`.
///
/// A log node accepts `None` (none_semantics.md, "Side channels"): it
/// is how a program shows that a value is absent, so it runs over one,
/// writes `None`, never the empty text a present empty string writes,
/// and passes the `None` on.
fn log_at(level: crate::library::support::audit::LogLevel, fn_name: &str, value: &DeclaredValue) {
    let msg = match value.value() {
        Value::None => format!("{fn_name}: None"),
        _ => format!("{fn_name}: {}", value.to_display_string()),
    };
    crate::library::support::audit::log(level, &msg);
}

#[crate::polydat_node(category = Diagnostic, purity = SideChannel(LogBuffer))]
fn log_debug(value: DeclaredValue) -> Value {
    log_at(
        crate::library::support::audit::LogLevel::Debug,
        "log_debug",
        &value,
    );
    value.into_value()
}

#[crate::polydat_node(category = Diagnostic, purity = SideChannel(LogBuffer))]
fn log_info(value: DeclaredValue) -> Value {
    log_at(
        crate::library::support::audit::LogLevel::Info,
        "log_info",
        &value,
    );
    value.into_value()
}

#[crate::polydat_node(category = Diagnostic, purity = SideChannel(LogBuffer))]
fn log_warn(value: DeclaredValue) -> Value {
    log_at(
        crate::library::support::audit::LogLevel::Warn,
        "log_warn",
        &value,
    );
    value.into_value()
}

#[crate::polydat_node(category = Diagnostic, purity = SideChannel(LogBuffer))]
fn log_error(value: DeclaredValue) -> Value {
    log_at(
        crate::library::support::audit::LogLevel::Error,
        "log_error",
        &value,
    );
    value.into_value()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{PolydatNode, PortType, Slot};

    #[test]
    fn log_debug_passthrough() {
        let node = LogDebug::new(PortType::Str);
        let mut out = [Value::None];
        node.eval(&[Value::Str("hello".into())], &mut out);
        assert_eq!(out[0].as_str(), "hello");
    }

    #[test]
    fn log_info_passthrough() {
        let node = LogInfo::new(PortType::Bool);
        let mut out = [Value::None];
        node.eval(&[Value::Bool(true)], &mut out);
        assert!(out[0].as_bool());
    }

    #[test]
    fn log_warn_passthrough() {
        let node = LogWarn::new(PortType::U64);
        let mut out = [Value::None];
        node.eval(&[Value::U64(42)], &mut out);
        assert_eq!(out[0].as_u64(), 42);
    }

    #[test]
    fn log_error_passthrough() {
        let node = LogError::new(PortType::F64);
        let mut out = [Value::None];
        node.eval(&[Value::F64(1.5)], &mut out);
        assert_eq!(out[0].as_f64(), 1.5);
    }

    #[test]
    fn log_node_meta_has_one_input_one_output() {
        let node = LogInfo::new(PortType::Str);
        assert_eq!(node.meta().ins.len(), 1);
        assert_eq!(node.meta().outs.len(), 1);
        assert_eq!(node.meta().name, "log_info");
    }

    #[test]
    fn log_info_meta_tracks_constructor_port_type() {
        let node = LogInfo::new(PortType::Bool);
        assert_eq!(node.meta().outs[0].typ, PortType::Bool);
        if let Slot::Wire(p) = &node.meta().ins[0] {
            assert_eq!(p.typ, PortType::Bool);
        } else {
            panic!("expected Slot::Wire");
        }
    }

    #[test]
    fn log_purity_is_side_channel() {
        use crate::ast::{Purity, SideChannelSink};
        let node = LogInfo::new(PortType::U64);
        let p = node.purity();
        assert!(matches!(
            p,
            Purity::SideChannel {
                sink: SideChannelSink::LogBuffer
            }
        ));
    }
}
