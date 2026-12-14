// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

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
use crate::dsl::ast::{
    Binding, BindingAuthor, BindingModifier, Expr, ExternPort, Statement, WireModifier,
};
use crate::dsl::lexer::Span;

/// A caller-native expression stub: a named binding over a polydat
/// expression, optionally type-coerced (via the `as` cast,
/// polydat_grammar.md §10) and `volatile`.
#[derive(Debug, Clone)]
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
    ///
    /// Text the lexer or the parser refuses is
    /// [`EmbeddingError::Parse`](crate::dsl::compile::EmbeddingError::Parse),
    /// naming the text and the front end's message.
    pub fn parse(
        name: impl Into<String>,
        source: &str,
    ) -> Result<Self, crate::dsl::compile::EmbeddingError> {
        let refused = |message: String| crate::dsl::compile::EmbeddingError::Parse {
            source: source.to_string(),
            message,
            position: None,
        };
        let tokens = crate::dsl::lexer::lex(source).map_err(refused)?;
        let expr = crate::dsl::parser::parse_expression(tokens).map_err(refused)?;
        Ok(Self::new(name, expr))
    }

    /// Coerce the stub's value to `T`'s polydat type via the
    /// `as <type>` cast (polydat_grammar.md §10) — alignment-only, a no-op when the
    /// expression is already `T::PORT`. The Rust generic *is* the
    /// polydat target type.
    pub fn returning<T: Wire>(mut self) -> Self {
        self.expr = Expr::Cast(Box::new(self.expr), T::PORT, Span::new(0, 0));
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
            span: Span::new(0, 0),
            author: BindingAuthor::Program,
        })
    }
}

/// **Shape 1** — grammar-safe *graph matter*: a bundle of
/// statements the polydat kernel compiler turns into a kernel. Built
/// programmatically (typed externs + `ExprStub` bindings), never from a
/// source string. Feeds `PolydatMatter` / `BodyFragment::Statements`.
#[derive(Debug, Clone, Default)]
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
        let span = Span::new(0, 0);
        let default = match port {
            PortType::U64 => Some(Expr::IntLit(0, span)),
            PortType::F64 => Some(Expr::FloatLit(0.0, span)),
            PortType::Str => Some(Expr::StringLit(String::new(), span)),
            PortType::Bool => Some(Expr::BoolLit(false, span)),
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
///
/// The bound expression may be a record (type_system.md §8), such as
/// `__r := stability(xs, 0.1, 8)`: [`Self::member`] reads each member,
/// and [`Self::pull`] and [`Self::is_true`], which read one value, refuse
/// it, naming its members.
///
/// Its inputs are written as a kernel's are: [`Self::set`] is the typed
/// write of [`Kernel::set_input`](crate::Kernel::set_input), which
/// refuses a value of another type, and [`Self::set_converted`] converts
/// the value first, by the one conversion rule.
pub struct ScopedExpr {
    kernel: Box<dyn crate::kernel::Kernel>,
    /// What was bound, resolved on `kernel` when it was bound.
    bound: Bound,
    /// The output's name, for `Debug` and for its members' names.
    name: String,
}

/// What a [`ScopedExpr`] holds: one output, or a record's members.
enum Bound {
    /// An expression of one value, at this output.
    One(crate::kernel::OutputRef),
    /// A record, its members in order (type_system.md §8).
    Record(Vec<crate::kernel::MemberRef>),
}

impl std::fmt::Debug for ScopedExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("ScopedExpr");
        s.field("output", &self.name);
        match &self.bound {
            Bound::One(output) => s.field("port_type", &output.port_type()),
            Bound::Record(members) => s.field(
                "members",
                &members.iter().map(|m| m.path()).collect::<Vec<_>>(),
            ),
        };
        s.field("engine", &self.kernel.engine()).finish()
    }
}

/// Why a [`ScopedExpr`] bound or read nothing.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum ScopedExprError {
    /// The matter is no matter a subscope is built from.
    Matter(crate::kernel::subcontext::MatterError),
    /// The subscope did not compile or bind under the parent.
    Bind(crate::kernel::subcontext::ContractViolation),
    /// The matter defines no output of the name given, or the record has
    /// no member of the name given; the error lists the outputs it
    /// defines.
    Output(crate::kernel::ReadError),
    /// The bound expression is a record, which is no one value to pull
    /// or read the truth of (type_system.md §8): read its members with
    /// [`ScopedExpr::member`].
    Record {
        /// The bound output's name.
        output: String,
        /// The record's members, by path, in order.
        members: Vec<String>,
    },
}

impl std::fmt::Display for ScopedExprError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ScopedExprError::Matter(e) => write!(f, "scoped-expr matter: {e}"),
            ScopedExprError::Bind(e) => write!(f, "scoped-expr subscope: {e}"),
            ScopedExprError::Output(e) => write!(f, "scoped-expr output: {e}"),
            ScopedExprError::Record { output, members } => write!(
                f,
                "scoped-expr output: `{output}` is a record with members {}, which is no one \
                 value: read one of its members with `member`",
                members
                    .iter()
                    .map(|m| format!("`{m}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }
}

impl std::error::Error for ScopedExprError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ScopedExprError::Matter(e) => Some(e),
            ScopedExprError::Bind(e) => Some(e),
            ScopedExprError::Output(e) => Some(e),
            ScopedExprError::Record { .. } => None,
        }
    }
}

impl ScopedExpr {
    /// Bind `matter` — which must define the named `output` (plus any
    /// extern wires it reads) — into a sub-context of `parent`, on
    /// `parent`'s engine. The expression is compiled once; call it
    /// repeatedly via `pull` / `is_true` / `member` after `set`-ing its
    /// inputs.
    ///
    /// `output` is resolved on the bound sub-context here: an output of
    /// one value ([`Kernel::output`](crate::Kernel::output)), or a record
    /// ([`Kernel::output_record`](crate::Kernel::output_record)), whose
    /// members [`Self::member`] reads. A name the matter defines neither
    /// way is refused now ([`ScopedExprError::Output`]) rather than at
    /// the first read.
    pub fn bind(
        parent: &dyn crate::kernel::Kernel,
        output: impl Into<String>,
        matter: GraphMatter,
    ) -> Result<Self, ScopedExprError> {
        let pm = crate::kernel::subcontext::PolydatMatter::builder()
            .statements(matter.into_statements())
            .build()
            .map_err(ScopedExprError::Matter)?;
        let kernel = pm.build_under(parent).map_err(ScopedExprError::Bind)?;
        let name = output.into();
        let bound = match kernel.output(&name) {
            Ok(output) => Bound::One(output),
            Err(e) => Bound::Record(
                kernel
                    .output_record(&name)
                    .ok_or(ScopedExprError::Output(e))?,
            ),
        };
        Ok(Self {
            kernel,
            bound,
            name,
        })
    }

    /// Set a runtime input wire by name before evaluating: the typed
    /// write of [`Kernel::set_input`](crate::Kernel::set_input), with
    /// its errors. A value of another type than the wire's is refused
    /// ([`WriteError::TypeMismatch`](crate::kernel::WriteError::TypeMismatch)),
    /// as is a carrier outside a narrow type's range
    /// ([`WriteError::OutOfRange`](crate::kernel::WriteError::OutOfRange));
    /// [`Self::set_converted`] converts it first.
    pub fn set(
        &mut self,
        name: &str,
        value: Value,
    ) -> Result<&mut Self, crate::kernel::WriteError> {
        self.kernel.set_input(name, value)?;
        Ok(self)
    }

    /// [`Self::set`], with `value` converted to the wire's type first by
    /// the one conversion rule ([`crate::convert::to_port`]).
    ///
    /// Refused with the error [`Kernel::set_input`](crate::Kernel::set_input)
    /// gives: [`WriteError::UnknownWire`](crate::kernel::WriteError) for a
    /// name the expression has no input for,
    /// [`WriteError::CoordinateSlot`](crate::kernel::WriteError) for a
    /// coordinate, and [`WriteError::ConstSlot`](crate::kernel::WriteError)
    /// for a const. A value that does not convert is
    /// [`WriteError::OutOfRange`](crate::kernel::WriteError) for a number
    /// outside the wire's range, in the form it was given (a carrier of
    /// the wire's type, an `f64` the wire's `f32` rounds to an infinity,
    /// a text spelling a number past a `u8`), and
    /// [`WriteError::Conversion`](crate::kernel::WriteError::Conversion)
    /// otherwise, carrying the converter's error with its reason.
    pub fn set_converted(
        &mut self,
        name: &str,
        value: Value,
    ) -> Result<&mut Self, crate::kernel::WriteError> {
        use crate::convert::ConvertRefusal;
        use crate::kernel::WriteError;
        let Some(idx) = self.kernel.input_index(crate::kernel::SEAL, name) else {
            return Err(WriteError::UnknownWire {
                name: name.to_string(),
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
                _ => WriteError::Conversion {
                    slot: name.to_string(),
                    error: Box::new(e),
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

    /// Read the bound expression's one output, evaluating what it needs:
    /// [`Kernel::pull`](crate::Kernel::pull) of that output, by the index
    /// [`Self::bind`] resolved. A record has no one output, and is
    /// refused ([`ScopedExprError::Record`]), naming its members.
    pub fn pull(&mut self) -> Result<Value, ScopedExprError> {
        match &self.bound {
            Bound::One(output) => Ok(self.kernel.pull_at(crate::kernel::SEAL, output.index())),
            Bound::Record(members) => Err(ScopedExprError::Record {
                output: self.name.clone(),
                members: members.iter().map(|m| m.path().to_string()).collect(),
            }),
        }
    }

    /// Read the member `member` of the bound record (type_system.md §8),
    /// evaluating what it needs: the output `name.member`, by the same
    /// resolution as [`Kernel::output`](crate::Kernel::output), which a
    /// member of a member that is a record reads by its path
    /// (`member("a.b")`). The members of one record are one evaluation's
    /// answers, so they agree. A name that is no member is
    /// [`ScopedExprError::Output`], listing the outputs there are.
    pub fn member(&mut self, member: &str) -> Result<Value, ScopedExprError> {
        let output = self
            .kernel
            .output(&format!("{}.{member}", self.name))
            .map_err(ScopedExprError::Output)?;
        Ok(self.kernel.pull_at(crate::kernel::SEAL, output.index()))
    }

    /// Evaluate as a truth value, by the language's one truth rule
    /// ([`crate::ast::ValueRef::is_truthy`], polydat_grammar.md §7.2),
    /// the rule `if(…)`, `&&`, `||`, a tile's branch and a predicate
    /// decide by: `None`, `false`, a zero number of any width, `""`,
    /// `"0"`, `"false"`, and an empty byte string, JSON array, JSON
    /// object or vector are false; a JSON value is read as the value it
    /// holds; everything else is true. Comparisons and `&&` / `||`
    /// yield a `Bool`, which this reads directly. The value is read by
    /// the output's declared type, so an `f32` `-0.0` is false. A record
    /// has no truth, and is refused as [`Self::pull`] refuses it.
    pub fn is_true(&mut self) -> Result<bool, ScopedExprError> {
        let declared = match &self.bound {
            Bound::One(output) => output.port_type(),
            Bound::Record(_) => PortType::Dyn,
        };
        Ok(self.pull()?.is_truthy_as(declared))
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
