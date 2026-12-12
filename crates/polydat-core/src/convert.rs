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
use crate::kernel::RefusedValue;

/// Why a value could not be converted.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvertError {
    /// The value's type.
    pub from: PortType,
    /// The type asked for.
    pub to: PortType,
    /// Why it was refused.
    pub refusal: ConvertRefusal,
}

/// Why [`to_port`] refused a value.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum ConvertRefusal {
    /// The value is a number outside the range of the type asked for,
    /// in the form it was given: the refusal a write of it would be
    /// ([`WriteError::OutOfRange`](crate::kernel::WriteError::OutOfRange)),
    /// in the same words ([`RefusedValue::reason`]).
    OutOfRange(RefusedValue),
    /// The catalog has no conversion between the two types, or its
    /// adapter failed on the value, as text that spells no number does:
    /// what the adapter said, or that there is no conversion.
    Failed(String),
}

impl ConvertError {
    /// The refusal's text, without the types: the range refusal's words
    /// ([`RefusedValue::reason`]), or what the adapter said.
    pub fn reason(&self) -> String {
        match &self.refusal {
            ConvertRefusal::OutOfRange(value) => value.reason(self.to),
            ConvertRefusal::Failed(reason) => reason.clone(),
        }
    }
}

impl std::fmt::Display for ConvertError {
    /// `out of range converting u64 to u8: value 256 exceeds u8::MAX
    /// (255)` for a number outside the range, in the words a write's
    /// refusal of it uses, and `cannot convert str to u8: ...` for any
    /// other refusal.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (from, to, reason) = (self.from, self.to, self.reason());
        match self.refusal {
            ConvertRefusal::OutOfRange(_) => {
                write!(f, "out of range converting {from} to {to}: {reason}")
            }
            ConvertRefusal::Failed(_) => write!(f, "cannot convert {from} to {to}: {reason}"),
        }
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
/// - A carrier that does not fit `to` is refused
///   ([`ConvertRefusal::OutOfRange`]), in the words of the catalog's
///   narrowing adapter: a `u64` of 256 for a `u8` "exceeds u8::MAX
///   (255)". It is never wrapped and never passed on, so a narrow port
///   holds a value of its type whichever way the value reached it.
/// - Any other value goes through the catalog's adapter from its type
///   to `to`. An `f64` for an `f32` or `f16` target is converted this
///   way: its bits are not the target's.
/// - A number outside the range of `to` is refused as one outside it
///   ([`ConvertRefusal::OutOfRange`]), in the form it was given: an
///   integer past an integer type's bounds (`I64(-1)` for a `u64`), a
///   float past them, text that spells such a number (`"256"` for a
///   `u8`), and a finite number that the narrow float type would round
///   to an infinity (`F64(1e300)` or `"1e300"` for an `f32`), which
///   never becomes that infinity. An infinity or NaN, as an `f64` or
///   spelled `inf`, `infinity` or `nan`, converts to the same, and a
///   finite number that rounds to a finite one (`0.1`) converts to the
///   nearest value of the type: a float is approximate by nature.
/// - Any other value the adapter fails on, such as text that is not a
///   number, is [`ConvertRefusal::Failed`] with what the adapter said,
///   as is a pair of types the catalog has no adapter for.
pub fn to_port(value: Value, to: PortType) -> Result<Value, ConvertError> {
    let Some(from) = value.port_type().filter(|_| to != PortType::Dyn) else {
        // `None`, and any value for a `dyn` port, unchanged.
        return Ok(value);
    };
    let refused = |refusal| ConvertError { from, to, refusal };
    let value = match recarried(value, to) {
        Ok(carried) if carried.fits_range(to) => return Ok(carried),
        Ok(carried) => {
            return Err(refused(ConvertRefusal::OutOfRange(
                RefusedValue::of_carrier(&carried, to),
            )));
        }
        Err(value) => value,
    };
    let Some(adapter) = crate::compile::assembly::boundary_adapter(from, to) else {
        return Err(refused(ConvertRefusal::Failed(
            "no conversion between these types".into(),
        )));
    };
    match apply_adapter(adapter.as_ref(), &value) {
        Ok(converted) if narrow_float_is_infinite(&converted, to) => {
            match RefusedValue::outside(&value, to) {
                Some(given) => Err(refused(ConvertRefusal::OutOfRange(given))),
                None => Ok(converted),
            }
        }
        Ok(converted) => Ok(converted),
        // An adapter's failure names the adapter (`__str_to_u8: cannot
        // parse …`), a node no program writes; the refusal names the
        // two types instead, so the adapter's name is left out.
        Err(reason) => Err(refused(match RefusedValue::outside(&value, to) {
            Some(given) => ConvertRefusal::OutOfRange(given),
            None => {
                let named = format!("{}: ", adapter.meta().name);
                ConvertRefusal::Failed(match reason.strip_prefix(&named) {
                    Some(rest) => rest.to_string(),
                    None => reason,
                })
            }
        })),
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
    if value.port_type() == Some(carrier) {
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
/// as an unwind through its caller. The value is borrowed, so a caller
/// can say what it was when the adapter refuses it.
pub(crate) fn apply_adapter(adapter: &dyn PolydatNode, value: &Value) -> Result<Value, String> {
    let capture = crate::kernel::engines::EvalPanicCaptureGuard::arm();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut outputs = vec![Value::None];
        adapter.eval(std::slice::from_ref(value), &mut outputs);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::Bits128;

    /// A range refusal reads the same for every form a number is given
    /// in, in the words of the catalog's narrowing adapters.
    #[test]
    fn a_range_refusal_has_one_text_for_every_form() {
        use RefusedValue as R;
        for (value, ty, text) in [
            (
                R::Integer(256),
                PortType::U8,
                "value 256 exceeds u8::MAX (255)",
            ),
            (
                R::Text("256".into()),
                PortType::U8,
                "value 256 exceeds u8::MAX (255)",
            ),
            (
                R::Integer(-1),
                PortType::U8,
                "value -1 out of u8 range [0, 255]",
            ),
            (
                R::Text("-1".into()),
                PortType::U64,
                "value -1 out of u64 range [0, 18446744073709551615]",
            ),
            (
                R::Integer(-129),
                PortType::I8,
                "value -129 out of i8 range [-128, 127]",
            ),
            (
                R::Float(300.5),
                PortType::U8,
                "value 300.5 exceeds u8::MAX (255)",
            ),
            (
                R::Float(1e300),
                PortType::F32,
                "value 1e300 out of f32 range [-3.4028235e38, 3.4028235e38]",
            ),
            (
                R::Integer(70000),
                PortType::F16,
                "value 70000 out of f16 range [-65504.0, 65504.0]",
            ),
            (
                R::Bits(1 << 32),
                PortType::F32,
                "value 4294967296 is not an f32 bit pattern: it exceeds u32::MAX (4294967295)",
            ),
            (
                R::WideInteger(u128::MAX),
                PortType::U64,
                "value 340282366920938463463374607431768211455 exceeds u64::MAX \
                 (18446744073709551615)",
            ),
        ] {
            assert_eq!(value.reason(ty), text, "{value:?} for {ty}");
        }
    }

    /// `RefusedValue::outside` holds a number to its type's exact bounds,
    /// whatever form it is in, and names it as it was given.
    #[test]
    fn a_number_outside_its_type_is_named_as_given() {
        use RefusedValue as R;
        let outside = |v: Value, ty: PortType| R::outside(&v, ty);
        // Integer bounds, exact.
        assert_eq!(outside(Value::I64(255), PortType::U8), None);
        assert_eq!(
            outside(Value::I64(256), PortType::U8),
            Some(R::Integer(256))
        );
        assert_eq!(outside(Value::I64(-1), PortType::U64), Some(R::Integer(-1)));
        let widest = Value::U128(Bits128::from_u128(u128::MAX));
        assert_eq!(outside(widest.clone(), PortType::U128), None);
        assert_eq!(
            outside(widest, PortType::I128),
            Some(R::WideInteger(u128::MAX))
        );
        // A float past an integer type's bounds, from the first integer
        // past them.
        assert_eq!(outside(Value::F64(255.5), PortType::U8), None);
        assert_eq!(
            outside(Value::F64(256.0), PortType::U8),
            Some(R::Float(256.0))
        );
        let two_to_64 = 18_446_744_073_709_551_616.0;
        assert_eq!(
            outside(Value::F64(two_to_64), PortType::U64),
            Some(R::Float(two_to_64))
        );
        assert_eq!(outside(Value::F64(f64::NAN), PortType::U8), None);
        // A float type: what it rounds to an infinity.
        assert_eq!(
            outside(Value::F64(f64::from(f32::MAX)), PortType::F32),
            None
        );
        assert_eq!(
            outside(Value::F64(1e39), PortType::F32),
            Some(R::Float(1e39))
        );
        assert_eq!(outside(Value::F64(f64::INFINITY), PortType::F32), None);
        assert_eq!(
            outside(Value::U64(70000), PortType::F16),
            Some(R::Integer(70000))
        );
        // Text, read as the number it spells, and named as written.
        assert_eq!(
            outside(Value::Str(" 256".into()), PortType::U8),
            Some(R::Text(" 256".into()))
        );
        assert_eq!(outside(Value::Str("+255".into()), PortType::U8), None);
        let past_u128 = "340282366920938463463374607431768211456";
        assert_eq!(
            outside(Value::Str(past_u128.into()), PortType::U128),
            Some(R::Text(past_u128.into()))
        );
        assert_eq!(outside(Value::Str("1e300".into()), PortType::F64), None);
        assert_eq!(
            outside(Value::Str("1e300".into()), PortType::F32),
            Some(R::Text("1e300".into()))
        );
        assert_eq!(outside(Value::Str("inf".into()), PortType::F32), None);
        assert_eq!(outside(Value::Str("soon".into()), PortType::U8), None);
        // No number, and no range.
        assert_eq!(outside(Value::Bool(true), PortType::U8), None);
        assert_eq!(outside(Value::I64(-1), PortType::Str), None);
    }
}
