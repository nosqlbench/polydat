// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Literals as values of a type (polydat_grammar.md §2, §8, §12).
//!
//! A literal is a value of a type by one rule, wherever it is written:
//!
//! - as a **starting value** (an `extern` default, a typed `shared`
//!   initializer, a `name=value` assignment), [`SlotLiteral::value_of`],
//!   where a string literal is text a host wrote and converts to the
//!   declared type by the catalog's adapter from `str`;
//! - as an **argument**, of a call's wire parameter or a module's
//!   parameter, [`SlotLiteral::value_as`], where the literal takes the
//!   type of the port or parameter it reaches when it is a value of that
//!   type, and a string literal is a `str` and nothing else.
//!
//! An integer literal is a value of every integer and float type its
//! number is in the range of, a float literal of every float type, a
//! string literal of `str`, and `true` and `false` of `bool`. A literal
//! that reaches no typed port has its own type: an integer literal a
//! `u64`, a negated one an `i64` (T-Neg), a float literal an `f64`, a
//! string a `str`, `true` and `false` a `bool`.
//!
//! A list literal `[…]` of literals is a constant typed list
//! ([`ListLiteral`]): a `vec_f64` when an element is a float, a
//! `vec_i64` of integers, a `vec_str` of strings, or the list type of
//! the port or slot it reaches. One with an element computed per cycle
//! is no literal: the binding lowers it to the `vec_of_<t>` node over
//! its elements' wires (`Compiler::computed_list`), and a place that
//! takes only a constant (a starting value, a constant parameter)
//! refuses it here.

use crate::ast::{PortType, Value};
use crate::compile::assembly::{PolydatAssembler, WireRef};
use crate::dsl::ast::{BinOpKind, Expr};
use crate::dsl::lexer::Span;

use super::compile::Compiler;

/// A literal a typed slot's starting value or an argument is written
/// as: an integer or a float literal, either possibly negated, a string
/// literal, or `true` or `false`.
#[derive(Debug, Clone, Copy)]
pub(super) enum SlotLiteral<'a> {
    /// An integer literal, negated where it is written `-n`. Its
    /// magnitude is a `u64`, so an `i128` holds it either way.
    Int(i128),
    /// A float literal, negated where it is written `-x`.
    Float(f64),
    /// A string literal.
    Str(&'a str),
    /// `true` or `false`.
    Bool(bool),
}

impl<'a> SlotLiteral<'a> {
    /// `expr` as a literal, or `None` for any other expression. A
    /// string holding a placeholder is interpolation, not a literal.
    pub(super) fn of(expr: &'a Expr) -> Option<Self> {
        match expr {
            Expr::IntLit(v, _) => Some(Self::Int(i128::from(*v))),
            Expr::FloatLit(v, _) => Some(Self::Float(*v)),
            Expr::UnaryNeg(inner, _) => match Self::of(inner)? {
                Self::Int(n) => Some(Self::Int(-n)),
                Self::Float(x) => Some(Self::Float(-x)),
                Self::Str(_) | Self::Bool(_) => None,
            },
            Expr::StringLit(s, _) => Some(Self::Str(s)),
            Expr::BoolLit(b, _) => Some(Self::Bool(*b)),
            _ => None,
        }
    }

    /// What kind of literal this is, for a refusal.
    pub(super) fn kind(self) -> &'static str {
        match self {
            Self::Int(_) => "an integer literal",
            Self::Float(_) => "a float literal",
            Self::Str(_) => "a string literal",
            Self::Bool(_) => "a boolean literal",
        }
    }

    /// The literal as written, for a message.
    pub(super) fn shown(self) -> String {
        match self {
            Self::Int(n) => n.to_string(),
            Self::Float(x) => format!("{x:?}"),
            Self::Str(s) => format!("{s:?}"),
            Self::Bool(b) => b.to_string(),
        }
    }

    /// The type the literal has where nothing types it: an integer
    /// literal a `u64`, a negated one an `i64` (T-Neg), a float an
    /// `f64`, a string a `str`, `true` and `false` a `bool`.
    pub(super) fn natural_type(self, negated: bool) -> PortType {
        match self {
            Self::Int(_) if negated => PortType::I64,
            Self::Int(_) => PortType::U64,
            Self::Float(_) => PortType::F64,
            Self::Str(_) => PortType::Str,
            Self::Bool(_) => PortType::Bool,
        }
    }

    /// This literal as a value of `ty`, in the type's carrier
    /// (type_system.md §2.1), for a slot declaring `ty` to start with:
    /// the one rule of a starting value written as a literal, for an
    /// `extern` default, a `shared` initializer and a `name=value`
    /// assignment (which the CLI writes as a string literal default).
    ///
    /// It is [`Self::value_as`], but for a string literal, which is text
    /// a host wrote and is converted to any type other than `str` by the
    /// catalog's adapter from `str` (`convert::to_port`), as text a host
    /// writes is: `"5"` for a `u64` is `5`, `"true"` and `"1"` for a
    /// `bool` are `true` (the adapter reads `true`/`false` in any case
    /// and `1`/`0`), and text that spells no value of the type is
    /// refused in the adapter's words.
    pub(super) fn value_of(self, ty: PortType) -> Result<Value, StartRefusal> {
        match (self, ty) {
            (Self::Str(s), _) if !matches!(ty, PortType::Str | PortType::Dyn) => {
                crate::convert::to_port(Value::Str(s.into()), ty).map_err(|e| match e.refusal {
                    crate::convert::ConvertRefusal::OutOfRange(given) => {
                        StartRefusal::OutOfRange(given)
                    }
                    crate::convert::ConvertRefusal::Failed(_) => StartRefusal::Other(e.to_string()),
                })
            }
            _ => self.value_as(ty),
        }
    }

    /// This literal as a value of `ty`, in the type's carrier, where it
    /// is an argument: of a call's wire parameter, a module's parameter,
    /// or an element of a list literal.
    ///
    /// - An integer literal is a value of every integer type its number
    ///   is in the range of: `u64` storage for an unsigned one up to
    ///   `u64`, `i64` storage for a signed one up to `i64`, and the
    ///   128-bit carriers for `u128` and `i128`.
    /// - An integer or a float literal is a value of every float type:
    ///   an `f64` as written, converted to an `f32` or `f16` as
    ///   `convert::to_port` converts an `f64`, to the nearest value of
    ///   the type, a float being approximate by nature.
    /// - A string literal is a `str`, and of no other type.
    /// - `true` and `false` are a `bool`, and of no other type; no
    ///   number is a `bool`.
    /// - A `dyn` slot takes the literal in its own type: a non-negative
    ///   integer as a `u64`, a float as an `f64`, text as a `str`.
    ///
    /// A number outside the type's range is
    /// [`StartRefusal::OutOfRange`], in the form it was written: `256`
    /// for a `u8`, `-1` for a `u64`, `1e300` for an `f32`. Any other
    /// pairing is [`StartRefusal::Other`]: the literal is no value of
    /// the type.
    pub(super) fn value_as(self, ty: PortType) -> Result<Value, StartRefusal> {
        use crate::ast::{Bits128, PortType as P};
        use crate::kernel::RefusedValue;
        let other = |text: String| Err(StartRefusal::Other(text));
        // A number outside the type's range, as written.
        let outside = match self {
            Self::Int(n) => RefusedValue::outside(&Value::I128(Bits128::from_i128(n)), ty)
                .map(|_| RefusedValue::Integer(n)),
            Self::Float(x) if matches!(ty, P::F64 | P::F32 | P::F16) => {
                RefusedValue::outside(&Value::F64(x), ty)
            }
            _ => None,
        };
        if let Some(given) = outside {
            return Err(StartRefusal::OutOfRange(given));
        }
        let float = |x: f64| {
            crate::convert::to_port(Value::F64(x), ty).map_err(|e| StartRefusal::Other(e.reason()))
        };
        match (self, ty) {
            // Each in the type's range, as the test above holds.
            (Self::Int(n), P::U8 | P::U16 | P::U32 | P::U64) => Ok(Value::U64(n as u64)),
            (Self::Int(n), P::I8 | P::I16 | P::I32 | P::I64) => Ok(Value::I64(n as i64)),
            (Self::Int(n), P::U128) => Ok(Value::U128(Bits128::from_u128(n as u128))),
            (Self::Int(n), P::I128) => Ok(Value::I128(Bits128::from_i128(n))),
            (Self::Int(n), P::F64 | P::F32 | P::F16) => float(n as f64),
            (Self::Float(x), P::F64 | P::F32 | P::F16) => float(x),
            (Self::Str(s), P::Str | P::Dyn) => Ok(Value::Str(s.into())),
            (Self::Bool(b), P::Bool | P::Dyn) => Ok(Value::Bool(b)),
            (Self::Int(n), P::Dyn) => u64::try_from(n).map(Value::U64).or_else(|_| {
                other(format!(
                    "a `dyn` slot takes a literal in its own type, and {n} is no `u64`; \
                     declare the slot `i64` for a negative integer"
                ))
            }),
            (Self::Float(x), P::Dyn) => Ok(Value::F64(x)),
            _ => other(format!(
                "{} is not a value of type {}",
                self.kind(),
                ty.to_keyword()
            )),
        }
    }
}

/// Why a literal is no value of a slot's type ([`SlotLiteral::value_of`],
/// [`SlotLiteral::value_as`]).
#[derive(Debug)]
pub(super) enum StartRefusal {
    /// A number outside the type's range, in the form it was written.
    /// A starting value is refused at the build as a default the write
    /// rule does not admit is: `AssemblyError::InputDefault` holding
    /// `WriteError::OutOfRange`, in the same words
    /// (`PolydatAssembler::refuse_input_default`); an argument is
    /// refused when the program is built, in the words of
    /// `RefusedValue::reason`.
    OutOfRange(crate::kernel::RefusedValue),
    /// Any other refusal, as text for the declaration's error.
    Other(String),
}

/// The element type of a list type, `None` for any other type.
pub(super) fn element_type(list: PortType) -> Option<PortType> {
    Some(match list {
        PortType::VecI8 => PortType::I8,
        PortType::VecI16 => PortType::I16,
        PortType::VecI32 => PortType::I32,
        PortType::VecI64 => PortType::I64,
        PortType::VecF16 => PortType::F16,
        PortType::VecF32 => PortType::F32,
        PortType::VecF64 => PortType::F64,
        PortType::VecU64 => PortType::U64,
        PortType::VecBool => PortType::Bool,
        PortType::VecStr => PortType::Str,
        _ => return None,
    })
}

/// A list literal `[e_1, …, e_n]`, each element a literal: a number,
/// possibly negated, a string, or `true` or `false` (polydat_grammar.md
/// §2.5).
pub(super) struct ListLiteral<'a> {
    elements: Vec<SlotLiteral<'a>>,
}

impl<'a> ListLiteral<'a> {
    /// The list literal of `elements`, written at `span`: refused when
    /// an element is not a literal number, string or bool, naming it.
    pub(super) fn of(elements: &'a [Expr], span: Span) -> Result<Self, String> {
        let mut out = Vec::with_capacity(elements.len());
        for element in elements {
            let literal = SlotLiteral::of(element);
            match literal {
                Some(literal) => out.push(literal),
                None => {
                    return Err(format!(
                        "{}: a list literal here is a constant, fixed when the program is \
                         built, and its element `{}` is not a literal; a list of values \
                         computed per cycle is a wire, which a binding, an argument of a \
                         wire parameter or an operand takes (polydat_grammar.md §2.5)",
                        span,
                        super::pprint::pp_expr(element)
                    ));
                }
            }
        }
        Ok(Self { elements: out })
    }

    /// The list type the literal has where nothing types it: `vec_str`
    /// when its elements are strings, `vec_bool` when they are bools,
    /// `vec_f64` when one is a float, `vec_i64` when they are integers
    /// one of them negative, and `vec_u64` when they are integers none of
    /// them negative, as an integer literal is a `u64` and a negated one
    /// an `i64`. `None` for an empty list, which has no element to say its type,
    /// and for one mixing strings, bools and numbers.
    pub(super) fn natural_type(&self) -> Option<PortType> {
        let count =
            |kind: fn(&SlotLiteral<'_>) -> bool| self.elements.iter().filter(|e| kind(e)).count();
        let strings = count(|e| matches!(e, SlotLiteral::Str(_)));
        let bools = count(|e| matches!(e, SlotLiteral::Bool(_)));
        let numbers = self.elements.len() - strings - bools;
        let kinds = [strings, bools, numbers]
            .iter()
            .filter(|&&n| n != 0)
            .count();
        if kinds != 1 {
            return None;
        }
        Some(if strings != 0 {
            PortType::VecStr
        } else if bools != 0 {
            PortType::VecBool
        } else if self
            .elements
            .iter()
            .any(|e| matches!(e, SlotLiteral::Float(_)))
        {
            PortType::VecF64
        } else if self
            .elements
            .iter()
            .any(|e| matches!(e, SlotLiteral::Int(n) if *n < 0))
        {
            PortType::VecI64
        } else {
            PortType::VecU64
        })
    }

    /// Why the list has no type of its own ([`Self::natural_type`]).
    pub(super) fn untyped(&self, span: Span) -> String {
        if self.elements.is_empty() {
            format!(
                "{}: an empty list literal has no element to say its type; \
                 write it where a list type is declared (an extern's default, a typed \
                 `shared` cell), or convert its text: `str_to_vec_i64(\"[]\")`",
                span,
            )
        } else {
            format!(
                "{}: a list literal holds numbers, strings or bools, one kind",
                span,
            )
        }
    }

    /// The list as the JSON array text of its elements, each a value of
    /// the element type of `list`, which the catalog's adapter from
    /// `str` reads into the list. Refused when `list` is no list type,
    /// or an element is no value of its element type, the element's
    /// refusal naming it.
    pub(super) fn json_as(&self, list: PortType) -> Result<String, ListRefusal> {
        let Some(element) = element_type(list) else {
            return Err(ListRefusal::Other(format!(
                "a list literal is no value of type {}",
                list.to_keyword()
            )));
        };
        let mut items = Vec::with_capacity(self.elements.len());
        for literal in &self.elements {
            match literal.value_as(element) {
                Ok(_) => {}
                Err(StartRefusal::OutOfRange(given)) => {
                    return Err(ListRefusal::OutOfRange(format!(
                        "element {} of the list: {}",
                        literal.shown(),
                        given.reason(element)
                    )));
                }
                Err(StartRefusal::Other(why)) => {
                    return Err(ListRefusal::Other(format!(
                        "element {} of the list: {why}",
                        literal.shown()
                    )));
                }
            }
            items.push(match *literal {
                SlotLiteral::Int(n) => match i64::try_from(n) {
                    Ok(v) => serde_json::Value::from(v),
                    Err(_) => serde_json::Value::from(n as u64),
                },
                SlotLiteral::Float(x) => match serde_json::Number::from_f64(x) {
                    Some(n) => serde_json::Value::Number(n),
                    None => {
                        return Err(ListRefusal::Other(format!(
                            "element {} of the list: a list literal holds finite numbers",
                            literal.shown()
                        )));
                    }
                },
                SlotLiteral::Str(s) => serde_json::Value::String(s.to_string()),
                SlotLiteral::Bool(b) => serde_json::Value::Bool(b),
            });
        }
        Ok(serde_json::Value::Array(items).to_string())
    }

    /// The list's elements, for a constant list parameter, which takes
    /// them one constant at a time.
    pub(super) fn elements(&self) -> &[SlotLiteral<'a>] {
        &self.elements
    }
}

/// Why a list literal is no value of a list type
/// ([`ListLiteral::json_as`]).
#[derive(Debug)]
pub(super) enum ListRefusal {
    /// An element outside its element type's range.
    OutOfRange(String),
    /// Any other refusal.
    Other(String),
}

impl ListRefusal {
    /// The refusal's text.
    pub(super) fn text(self) -> String {
        match self {
            Self::OutOfRange(t) | Self::Other(t) => t,
        }
    }
}

impl Compiler {
    /// The wire of the literal `literal`, a value of `ty` (the caller
    /// has checked it with [`SlotLiteral::value_as`]): a constant the
    /// build folds, of type `ty`. It is built from the literal's own
    /// constant, a `u64`, an `i64`, an `f64`, a `str` or a `bool`, and
    /// the catalog's conversion to `ty` where that is another type,
    /// which cannot fail for a value in `ty`'s range; the build folds
    /// the conversion with the constant, so a read pays nothing for it.
    pub(super) fn literal_wire(
        &mut self,
        asm: &mut PolydatAssembler,
        literal: SlotLiteral<'_>,
        ty: PortType,
        span: Span,
    ) -> Result<WireRef, String> {
        use crate::library::fixed::{ConstBool, ConstF64};
        use crate::library::identity::{ConstStr, ConstU64};
        let is_float = matches!(ty, PortType::F64 | PortType::F32 | PortType::F16);
        let signed = matches!(
            ty,
            PortType::I8 | PortType::I16 | PortType::I32 | PortType::I64 | PortType::I128
        );
        let (wire, wide) = match literal {
            SlotLiteral::Bool(b) => {
                let anon = self.anon_name();
                asm.add_node(&anon, Box::new(ConstBool::new(b)), vec![]);
                (WireRef::node(anon), PortType::Bool)
            }
            SlotLiteral::Str(s) => {
                let anon = self.anon_name();
                asm.add_node(&anon, Box::new(ConstStr::new(s.to_string())), vec![]);
                (WireRef::node(anon), PortType::Str)
            }
            SlotLiteral::Float(x) => {
                let anon = self.anon_name();
                asm.add_node(&anon, Box::new(ConstF64::new(x)), vec![]);
                (WireRef::node(anon), PortType::F64)
            }
            SlotLiteral::Int(n) if is_float => {
                let anon = self.anon_name();
                asm.add_node(&anon, Box::new(ConstF64::new(n as f64)), vec![]);
                (WireRef::node(anon), PortType::F64)
            }
            SlotLiteral::Int(n) if signed || n < 0 => {
                // The signed literal as the operators build it: a
                // folded `i64` (T-Neg).
                let magnitude = |m: i128| Expr::IntLit(m as u64, span);
                let expr = if n == i128::from(i64::MIN) {
                    Expr::BinOp(
                        Box::new(Expr::UnaryNeg(
                            Box::new(magnitude(i128::from(i64::MAX))),
                            span,
                        )),
                        BinOpKind::Sub,
                        Box::new(magnitude(1)),
                    )
                } else if n < 0 {
                    Expr::UnaryNeg(Box::new(magnitude(-n)), span)
                } else {
                    Expr::Call(crate::dsl::ast::CallExpr {
                        func: "to_i64".to_string(),
                        args: vec![crate::dsl::ast::Arg::Positional(magnitude(n))],
                        span,
                    })
                };
                let anon = self.anon_name();
                self.compile_binding(asm, std::slice::from_ref(&anon), &expr)?;
                (WireRef::node(anon), PortType::I64)
            }
            SlotLiteral::Int(n) => {
                let anon = self.anon_name();
                asm.add_node(&anon, Box::new(ConstU64::new(n as u64)), vec![]);
                (WireRef::node(anon), PortType::U64)
            }
        };
        if wide == ty || ty == PortType::Dyn {
            return Ok(wire);
        }
        self.converted(asm, wire, wide, ty)
    }

    /// `wire`, of type `from`, converted to `to` by the catalog's adapter
    /// as a node of its own: the class-A adapter where there is one, the
    /// boundary's otherwise (for a value the caller knows is in `to`'s
    /// range).
    fn converted(
        &mut self,
        asm: &mut PolydatAssembler,
        wire: WireRef,
        from: PortType,
        to: PortType,
    ) -> Result<WireRef, String> {
        let adapter = crate::compile::assembly::auto_adapter(from, to)
            .or_else(|| crate::compile::assembly::boundary_adapter(from, to))
            .ok_or_else(|| {
                format!(
                    "no conversion from {} to {}",
                    from.to_keyword(),
                    to.to_keyword()
                )
            })?;
        let anon = self.anon_name();
        asm.add_node(&anon, adapter, vec![wire]);
        Ok(WireRef::node(anon))
    }

    /// The wire of the list literal `list`, written at `span`, as a
    /// constant of type `ty` (a list type): the JSON array text of its
    /// elements read into the list by the catalog's adapter from `str`,
    /// which the build folds.
    pub(super) fn list_wire(
        &mut self,
        asm: &mut PolydatAssembler,
        list: &ListLiteral<'_>,
        ty: PortType,
        span: Span,
    ) -> Result<WireRef, String> {
        let text = list
            .json_as(ty)
            .map_err(|e| format!("{}: {}", span, e.text()))?;
        let anon = self.anon_name();
        asm.add_node(
            &anon,
            Box::new(crate::library::identity::ConstStr::new(text)),
            vec![],
        );
        self.converted(asm, WireRef::node(anon), PortType::Str, ty)
    }
}
