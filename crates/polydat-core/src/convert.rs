// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Converting a value to a port type, the one way polydat does it
//! (input_variance.md).
//!
//! A write into a kernel is never converted: a value that does not
//! satisfy the input's declared type is refused. Where a host's values
//! legitimately vary in type, the conversion is either the host's, made
//! with [`to_port`] before the write, or a converter node in the
//! program, which applies the same function when its input changes.
//! Both use the boundary adapter catalog, so a value converts the same
//! way on either side.

use crate::ast::{NodeMeta, PolydatNode, Port, PortType, Slot, Value};

/// Why a value could not be converted.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvertError {
    /// The value's type.
    pub from: PortType,
    /// The type asked for.
    pub to: PortType,
    /// What the conversion said, or that there is none.
    pub reason: String,
}

impl std::fmt::Display for ConvertError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "cannot convert {} to {}: {}",
            self.from, self.to, self.reason
        )
    }
}

impl std::error::Error for ConvertError {}

/// `value` as a value of type `to`, by the boundary adapter catalog.
///
/// The result is always the carrier of `to` (type_system.md §2), the
/// one `Value` variant a port of that type holds on every engine, so a
/// converter's readers are handed the same value whichever engine runs
/// them:
///
/// - `None`, and any value when `to` is `dyn`, are returned unchanged.
/// - A value that is already the carrier of `to` is returned unchanged
///   when it fits `to`. A `u64` is the carrier of every narrower
///   unsigned type and of the `f32` and `f16` bit patterns, and an
///   `i64` of every narrower signed type.
/// - A value stored under another tag with the same bits is returned
///   under the carrier's tag (`recarried`) when it fits `to`: `u64`
///   storage for a signed type, and a register word under another lane
///   view.
/// - A carrier that does not fit `to` is an error
///   ([`Value::out_of_range`]), in the words of the catalog's narrowing
///   adapter: a `u64` of 256 for a `u8` "exceeds u8::MAX (255)". It is
///   never wrapped and never passed on, so a narrow port holds a value
///   of its type whichever way the value reached it.
/// - Any other value goes through the catalog's adapter from its type
///   to `to`. One that fails, such as a text that is not a number, is
///   an error, as is a pair of types the catalog has no adapter for.
///   An `f64` for an `f32` or `f16` target is converted this way: its
///   bits are not the target's. A finite number (an `f64`, an integer,
///   or text) that the narrow float type would round to an infinity is
///   an error, `value 1e300 is outside the range of f32`, as a number
///   past a narrow integer's range is; an infinity or NaN, as an `f64`
///   or spelled `inf`, `infinity` or `nan`, converts to the same, and a
///   finite number that rounds to a finite one (`0.1`) converts to the
///   nearest value of the type.
pub fn to_port(value: Value, to: PortType) -> Result<Value, ConvertError> {
    if to == PortType::Dyn || matches!(value, Value::None) {
        return Ok(value);
    }
    let from = value.port_type();
    let value = match recarried(value, to) {
        Ok(carried) => {
            return match carried.out_of_range(to) {
                None => Ok(carried),
                Some(reason) => Err(ConvertError { from, to, reason }),
            };
        }
        Err(value) => value,
    };
    let Some(adapter) = crate::compile::assembly::boundary_adapter(from, to) else {
        return Err(ConvertError {
            from,
            to,
            reason: "no conversion between these types".into(),
        });
    };
    let overflow = narrow_float_overflow(&value, to);
    let converted = apply_adapter(adapter.as_ref(), value).map_err(|reason| ConvertError {
        from,
        to,
        reason,
    })?;
    match overflow {
        Some(number) if narrow_float_is_infinite(&converted, to) => Err(ConvertError {
            from,
            to,
            reason: format!("value {number} is outside the range of {to}"),
        }),
        _ => Ok(converted),
    }
}

/// For a conversion to `f32` or `f16`, the number `value` is, as text,
/// when it is finite: a number the narrow type rounds to an infinity is
/// out of its range, as `256` is out of a `u8`'s, and never becomes
/// that infinity. `None` for every other target, and for a value that
/// is itself an infinity or NaN (an `f64` infinity, or text that spells
/// `inf`, `infinity` or `nan`), which converts to the same.
///
/// A finite number that rounds to a finite one (`0.1` for an `f32`) is
/// not refused: a float is approximate by nature.
fn narrow_float_overflow(value: &Value, to: PortType) -> Option<String> {
    if !matches!(to, PortType::F32 | PortType::F16) {
        return None;
    }
    match value {
        Value::F64(x) if x.is_finite() => Some(value.to_display_string()),
        Value::F64(_) => None,
        Value::Str(s) => {
            let text = s.trim();
            let spelled = text.trim_start_matches(['+', '-']).to_ascii_lowercase();
            if matches!(spelled.as_str(), "inf" | "infinity" | "nan") {
                None
            } else {
                Some(text.to_string())
            }
        }
        other => Some(other.to_display_string()),
    }
}

/// Whether `converted`, a value of the narrow float type `to` in its
/// `u64` bit-pattern carrier, is an infinity.
fn narrow_float_is_infinite(converted: &Value, to: PortType) -> bool {
    let Value::U64(bits) = converted else {
        return false;
    };
    match to {
        PortType::F32 => f32::from_bits(*bits as u32).is_infinite(),
        PortType::F16 => half::f16::from_bits(*bits as u16).is_infinite(),
        _ => false,
    }
}

/// `value` as the carrier of `to`, where it is one of the stored forms
/// of `to` and the carrier has the same bits; `Err` hands the value
/// back where it is not.
///
/// These are the forms [`Value::satisfies_slot`] admits to a slot of
/// type `to`. Whether the carrier fits `to` is the caller's question
/// ([`Value::out_of_range`]):
///
/// - the carrier itself, returned as it is;
/// - `u64` storage for a signed integer type, read as the `i64` with
///   those bits, which is how a signed port reads it (`Value::as_i64`);
/// - a register word under any lane view for a register type, whose
///   view is a free retag of the same sixteen bytes.
///
/// The compiled engines write a converter's output by its type and
/// refuse a value that is not the type's carrier
/// (`derive_support::write_poly`), so a value left under another tag
/// would be carried by the interpreter and refused by the rest.
fn recarried(value: Value, to: PortType) -> Result<Value, Value> {
    use crate::compile::marshal::{carrier_port, decode_slot};
    let carrier = carrier_port(to);
    if value.port_type() == carrier {
        return Ok(value);
    }
    match (&value, carrier) {
        (Value::U64(bits), PortType::I64) => Ok(Value::I64(*bits as i64)),
        (Value::Reg128(limbs, _), _) if crate::library::register_view::is_reg_port(carrier) => {
            Ok(decode_slot(&limbs.0, to))
        }
        _ => Err(value),
    }
}

/// `value` through `adapter`, a one-input, one-output node of the
/// boundary adapter catalog, or what the adapter said when it failed.
///
/// A failing adapter panics, as every node's failure does: text that is
/// not a number, a value out of the target's range. The panic is caught
/// here quietly and returned as the error it is, so a conversion made
/// outside a pull ([`to_port`], a binder's copy) fails as a value, not
/// as an unwind through its caller.
pub(crate) fn apply_adapter(adapter: &dyn PolydatNode, value: Value) -> Result<Value, String> {
    let capture = crate::kernel::engines::EvalPanicCaptureGuard::arm();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut outputs = vec![Value::None];
        adapter.eval(&[value], &mut outputs);
        outputs.remove(0)
    }));
    drop(capture);
    outcome.map_err(|payload| crate::kernel::panic_payload_text(payload.as_ref()))
}

/// The converter the compiler places in front of an input whose type
/// may vary (input_variance.md §5): a `Dyn` input, the value as the
/// host wrote it, and an output of the type its consumers read.
pub(crate) struct InputConverter {
    meta: NodeMeta,
    input: String,
    to: PortType,
}

impl InputConverter {
    /// The converter of input `input` to `to`, named for both.
    pub(crate) fn new(input: &str, to: PortType) -> Self {
        Self {
            meta: NodeMeta {
                name: converter_name(input, to),
                outs: vec![Port::new("output", to)],
                ins: vec![Slot::Wire(Port::new("input", PortType::Dyn))],
            },
            input: input.to_string(),
            to,
        }
    }
}

/// The node name of input `input`'s converter to `to`.
pub(crate) fn converter_name(input: &str, to: PortType) -> String {
    format!("__convert_{input}_{}", to.to_keyword())
}

/// Convert, or fail as the converter node, naming the input.
fn convert_input(input: &str, value: Value, to: PortType) -> Value {
    match to_port(value, to) {
        Ok(v) => v,
        Err(e) => panic!("input '{input}': {e}"),
    }
}

impl PolydatNode for InputConverter {
    fn meta(&self) -> &NodeMeta {
        &self.meta
    }

    fn eval(&self, inputs: &[Value], outputs: &mut [Value]) {
        outputs[0] = convert_input(&self.input, inputs[0].clone(), self.to);
    }

    /// The same conversion over slots: the input's pair names the value
    /// the kernel stores for it, and the output is written by its type,
    /// a scalar as its bits and a by-reference value into the step's
    /// scratch.
    fn compiled_slot(
        &self,
        _wire_types: &[PortType],
        _engine: crate::compile::select::Engine,
    ) -> Option<crate::ast::CompiledSlotKit> {
        use crate::ast::SlotShape;
        let (input, to) = (self.input.clone(), self.to);
        Some(crate::ast::CompiledSlotKit::new(
            to.scratch_elem().into_iter().collect(),
            move |inputs: &[u64], outputs: &mut [u64], scratch: &mut [crate::ast::ScratchBuf]| {
                let value = crate::derive_support::read_poly(PortType::Dyn, inputs);
                let converted = convert_input(&input, value, to);
                crate::derive_support::write_poly(to, converted, scratch, outputs);
            },
        ))
    }
}
