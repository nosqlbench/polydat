// Copyright (c) nosqlbench
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
// implied. See the License for the specific language governing
// permissions and limitations under the License.

//! Caller-native, typed polydat expression stubs.
//!
//! Lets Rust code build a polydat binding from an expression and emit
//! it as a [`Statement`] for a grammar-safe
//! `crate::kernel::subcontext::module::BodyFragment::Statements`
//! (subcontext_construction.md §2.1) — **without** concatenating source
//! strings. The return type is bound at the call site via the [`Wire`]
//! trait, so the Rust generic and the polydat target type are one and
//! the same.
//!
//! Synthesizers (metrics, poll, stop conditions) build stubs; only
//! user-authored predicate *text* is parsed, once, at the boundary
//! ([`ExprStub::parse`]).

use crate::ast::{PortType, Value};
use crate::derive_support::Wire;
use crate::dsl::ast::{Binding, BindingModifier, Expr, ExternPort, Statement, WireModifier};
use crate::dsl::lexer::Span;

/// A caller-native expression stub: a named binding over a polydat
/// expression, optionally type-coerced (via the `as` cast,
/// polydat_grammar.md §10) and `volatile`.
pub struct ExprStub {
    name: String,
    expr: Expr,
    modifier: BindingModifier,
}

impl ExprStub {
    /// Build a stub from an already-constructed expression.
    pub fn new(name: impl Into<String>, expr: Expr) -> Self {
        Self {
            name: name.into(),
            expr,
            modifier: BindingModifier::default(),
        }
    }

    /// Build a stub by parsing a single expression from source — the
    /// *boundary parse* for user-authored predicate text. Thereafter
    /// the stub is grammar-safe (it flows as AST, never re-rendered to
    /// a string).
    pub fn parse(name: impl Into<String>, source: &str) -> Result<Self, String> {
        let tokens = crate::dsl::lexer::lex(source)?;
        let expr = crate::dsl::parser::parse_expression(tokens)?;
        Ok(Self::new(name, expr))
    }

    /// Coerce the stub's value to `T`'s polydat type via the
    /// `as <type>` cast (polydat_grammar.md §10) — alignment-only, a no-op when the
    /// expression is already `T::PORT`. The Rust generic *is* the
    /// polydat target type.
    pub fn returning<T: Wire>(mut self) -> Self {
        self.expr = Expr::Cast(Box::new(self.expr), T::PORT, Span { line: 0, col: 0 });
        self
    }

    /// Mark the binding `volatile` — re-evaluated on every pull (e.g. a
    /// stop-condition predicate evaluated per trigger).
    pub fn volatile(mut self) -> Self {
        self.modifier.insert(WireModifier::Volatile);
        self
    }

    /// The binding statement this stub becomes — drop it into a
    /// `BodyFragment::Statements` and the kernel builder consumes it
    /// directly, no re-parse.
    pub fn into_statement(self) -> Statement {
        Statement::Binding(Binding {
            targets: vec![self.name],
            value: self.expr,
            modifier: self.modifier,
            type_annotation: None,
            span: Span { line: 0, col: 0 },
        })
    }
}

/// **Shape 1** — grammar-safe *graph matter*: a bundle of
/// statements the polydat kernel compiler turns into a kernel. Built
/// programmatically (typed externs + `ExprStub` bindings), never from a
/// source string. Feeds `PolydatMatter` / `BodyFragment::Statements`.
#[derive(Default)]
pub struct GraphMatter {
    statements: Vec<Statement>,
}

impl GraphMatter {
    /// An empty statement list.
    pub fn new() -> Self {
        Self::default()
    }

    /// Declare a typed `extern` wire (a runtime input the kernel reads),
    /// **constructed** from the `Wire` type — not string-parsed. The
    /// Rust generic *is* the polydat port type.
    pub fn extern_wire<T: Wire>(&mut self, name: impl Into<String>) -> &mut Self {
        self.extern_wire_typed(name, T::PORT)
    }

    /// [`Self::extern_wire`] with the port type as a runtime value, for
    /// callers whose type comes from inspection (e.g. a parent scope's
    /// [`SharedCellEntry`](crate::kernel::SharedCellEntry)
    /// `port_type`) rather than a compile-time generic. The type must be
    /// faithful: an extern that names an in-scope shared cell attaches to
    /// it at subscope build, and the cell's own port type is the contract.
    ///
    /// The extern's default is its own type's zero value: `0` for
    /// `u64`, `0.0` for `f64`, `""` for `str`, and `false` for `bool`.
    /// A type with no literal form declares no default, so the extern
    /// reads `None` until a value is set.
    pub fn extern_wire_typed(&mut self, name: impl Into<String>, port: PortType) -> &mut Self {
        let span = Span { line: 0, col: 0 };
        let default = match port {
            PortType::U64 => Some(Expr::IntLit(0, span)),
            PortType::F64 => Some(Expr::FloatLit(0.0, span)),
            PortType::Str => Some(Expr::StringLit(String::new(), span)),
            PortType::Bool => Some(Expr::Ident("false".into(), span)),
            _ => None,
        };
        self.statements.push(Statement::ExternPort(ExternPort {
            name: name.into(),
            typ: port.to_keyword().to_string(),
            default,
            span,
        }));
        self
    }

    /// Append an [`ExprStub`]'s binding statement.
    pub fn bind(&mut self, stub: ExprStub) -> &mut Self {
        self.statements.push(stub.into_statement());
        self
    }

    /// The statements, for `PolydatMatter::builder().statements(...)` or
    /// a `BodyFragment::Statements`.
    pub fn into_statements(self) -> Vec<Statement> {
        self.statements
    }
}

/// **Shape 2** — a polydat expression *bound to a parent
/// kernel's lexical scope*. Compiled into a sub-context whose named
/// output is the expression, evaluable many times against injected
/// inputs. The return is whatever `Wire` type the bound stub was
/// qualified with (`ExprStub::returning::<T>`), or its natural
/// truthiness (`is_true`). A general-purpose, scope-bound, callable
/// expression holder.
pub struct ScopedExpr {
    kernel: Box<dyn crate::kernel::Kernel>,
    output: String,
}

impl ScopedExpr {
    /// Bind `matter` — which must define the named `output` (plus any
    /// extern wires it reads) — into a sub-context of `parent`, on
    /// `parent`'s engine. The expression is compiled once; call it
    /// repeatedly via `eval` / `is_true` after `set`-ing its inputs.
    pub fn bind(
        parent: &dyn crate::kernel::Kernel,
        output: impl Into<String>,
        matter: GraphMatter,
    ) -> Result<Self, String> {
        let pm = crate::kernel::subcontext::PolydatMatter::builder()
            .statements(matter.into_statements())
            .build()
            .map_err(|e| format!("scoped-expr matter: {e:?}"))?;
        let kernel = pm
            .build_under(parent)
            .map_err(|e| format!("scoped-expr subscope: {e:?}"))?;
        Ok(Self {
            kernel,
            output: output.into(),
        })
    }

    /// Set a runtime input wire by name before evaluating, converted to
    /// the wire's type by the one conversion rule
    /// ([`crate::convert::to_port`]).
    ///
    /// Refused with the error [`Kernel::set_input`](crate::Kernel::set_input)
    /// gives: [`WriteError::UnknownWire`](crate::kernel::WriteError) for a
    /// name the expression has no input for,
    /// [`WriteError::CoordinateSlot`](crate::kernel::WriteError) for a
    /// coordinate, [`WriteError::TypeMismatch`](crate::kernel::WriteError)
    /// for a value that does not convert to the wire's type,
    /// [`WriteError::OutOfRange`](crate::kernel::WriteError) for a number
    /// outside its range, in the form it was given (a carrier of the
    /// wire's type, an `f64` the wire's `f32` rounds to an infinity, a
    /// text spelling a number past a `u8`), and
    /// [`WriteError::ConstSlot`](crate::kernel::WriteError) for a const.
    pub fn set(
        &mut self,
        name: &str,
        value: Value,
    ) -> Result<&mut Self, crate::kernel::WriteError> {
        use crate::convert::ConvertRefusal;
        use crate::kernel::WriteError;
        let Some(idx) = self.kernel.input_index(crate::kernel::SEAL, name) else {
            return Err(WriteError::UnknownWire {
                key: name.to_string(),
                known: self.kernel.input_names(),
            });
        };
        if idx < self.kernel.coord_count() {
            return Err(WriteError::CoordinateSlot {
                slot: name.to_string(),
            });
        }
        let value = match self.kernel.input_port_type(name) {
            Some(ty) => crate::convert::to_port(value, ty).map_err(|e| match e.refusal {
                ConvertRefusal::OutOfRange(value) => WriteError::OutOfRange {
                    slot: name.to_string(),
                    expected: ty,
                    value,
                },
                ConvertRefusal::Failed(_) => WriteError::TypeMismatch {
                    slot: name.to_string(),
                    expected: ty,
                    got: e.from,
                },
            })?,
            None => value,
        };
        self.kernel.set_input_at(crate::kernel::SEAL, idx, value)?;
        Ok(self)
    }

    /// The bound sub-context, for callers that write a batch of inputs
    /// into it (e.g. a runtime-state snapshot) before evaluating.
    pub fn kernel(&mut self) -> &mut dyn crate::kernel::Kernel {
        self.kernel.as_mut()
    }

    /// Evaluate (pull) the bound expression's output.
    pub fn eval(&mut self) -> Value {
        self.kernel.pull(&self.output)
    }

    /// Evaluate as a truth value, by the language's one truth rule
    /// ([`crate::ast::ValueRef::is_truthy`], polydat_grammar.md §7.2),
    /// the rule `if(…)`, `&&`, `||`, a tile's branch and a predicate
    /// decide by: `None`, `false`, a zero number of any width, `""`,
    /// `"0"`, `"false"`, and an empty byte string, JSON array, JSON
    /// object or vector are false; a JSON value is read as the value it
    /// holds; everything else is true. Comparisons and `&&` / `||`
    /// yield `U64` `0` or `1`, which this reads directly. The value is
    /// read by the output's declared type, so an `f32` `-0.0` is false.
    pub fn is_true(&mut self) -> bool {
        let value = self.eval();
        match self.kernel.output_type(&self.output) {
            Some(declared) => value.is_truthy_as(declared),
            None => value.is_truthy(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::PortType;

    #[test]
    fn parse_stub_builds_typed_volatile_binding() {
        // A predicate parsed at the boundary, its `bool` cast to a u64,
        // marked volatile — the stop-condition stub shape.
        let stmt = ExprStub::parse("__pred", "op_count > 50")
            .expect("parse")
            .returning::<u64>()
            .volatile()
            .into_statement();
        match stmt {
            Statement::Binding(b) => {
                assert_eq!(b.targets, vec!["__pred".to_string()]);
                assert!(b.modifier.has(WireModifier::Volatile), "must be volatile");
                // The value is `(<comparison>) as u64` — a grammar-safe
                // Cast wrapping the parsed comparison, no string round-trip.
                assert!(
                    matches!(b.value, Expr::Cast(_, PortType::U64, _)),
                    "value must be a Cast to U64, got {:?}",
                    b.value
                );
            }
            other => panic!("expected a Binding statement, got {other:?}"),
        }
    }

    #[test]
    fn returning_binds_the_rust_generic_as_the_polydat_type() {
        // The Rust generic and the polydat target are the same: f64 here.
        let stmt = ExprStub::parse("__m", "elapsed_ms")
            .expect("parse")
            .returning::<f64>()
            .into_statement();
        let Statement::Binding(b) = stmt else {
            panic!("expected Binding")
        };
        assert!(matches!(b.value, Expr::Cast(_, PortType::F64, _)));
        assert!(
            !b.modifier.has(WireModifier::Volatile),
            "no volatile unless requested"
        );
    }
}
