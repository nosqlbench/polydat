// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Records (type_system.md §8): structured values, compiled as bundles
//! of wires.
//!
//! A record is a fixed, ordered set of named members, each of its own
//! type. It is never one value: each member is an ordinary wire, named by
//! the flattening convention every dotted name follows (`p.cv` is the
//! wire `p__cv`), so a record adds no `Value` or `PortType`, and every
//! engine runs its members as it runs any wire. What this module holds
//! is the compile-time view of that bundle:
//!
//! - [`RecordType`] and [`Shape`]: the structural types, as the scope's
//!   `type` declarations, a module signature or a node's outputs give
//!   them;
//! - [`RecordValue`]: a record expression compiled, the wire each
//!   member's value is on;
//! - the compiler's handling of record expressions: their types, their
//!   members, binding one to a name, and refusing one where a single
//!   value is wanted.

use std::collections::HashMap;

use crate::ast::PortType;
use crate::compile::assembly::{PolydatAssembler, WireRef};
use crate::dsl::ast::{Arg, Expr, RecordMember, Statement, TypeExpr, record_text};
use crate::dsl::lexer::Span;

use super::compile::Compiler;

/// A record type (type_system.md §8): named members, in order, each of
/// its own type. Structural: two record types are one when their members
/// have the same names, in the same order, with the same types.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RecordType {
    members: Vec<(String, Shape)>,
}

/// What a declared type is once its names are resolved: one value of a
/// port type, a record, or a function type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Shape {
    /// One value of a port type.
    Value(PortType),
    /// A record of members.
    Record(RecordType),
    /// A function type (type_system.md §9): only a module parameter has
    /// one, and it takes a function at build.
    Function(FnType),
    /// The comprehension type `for` (module_system.md §8): only a module
    /// parameter has it, and it takes a comprehension at build, a `for`
    /// expression or a producer's name, which the body passes to a
    /// `fold` or on to another module.
    Source,
}

/// A function type resolved (type_system.md §9): its parameters' types,
/// in order, and its result's. Each is a value or a record, never a
/// function: functions are second class. `fn() -> T` has none: it
/// takes a function of no parameters, called `f()`. A variadic type,
/// `fn(...) -> T`, has no parameter types: it takes a function of any
/// parameters, whose calls its own holes check, or a variadic library
/// node by name, whose calls its compile checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FnType {
    /// The parameters' types, in order; empty for a variadic type and
    /// for `fn() -> T`.
    pub(crate) params: Vec<Shape>,
    /// Whether the type is `fn(...) -> T`.
    pub(crate) variadic: bool,
    /// The result's type.
    pub(crate) result: Box<Shape>,
}

impl FnType {
    /// The type as source text: `fn(f64, f64) -> f64`, or
    /// `fn(...) -> f64`.
    pub(crate) fn to_text(&self) -> String {
        if self.variadic {
            return format!("fn(...) -> {}", self.result.text());
        }
        format!(
            "fn({}) -> {}",
            self.params
                .iter()
                .map(Shape::text)
                .collect::<Vec<_>>()
                .join(", "),
            self.result.text()
        )
    }
}

impl Shape {
    /// The type as source text: a keyword, `{name: type, …}`, or
    /// `fn(T, …) -> T`.
    pub(crate) fn text(&self) -> String {
        match self {
            Shape::Value(t) => t.to_keyword().to_string(),
            Shape::Record(r) => r.to_text(),
            Shape::Function(f) => f.to_text(),
            Shape::Source => "for".to_string(),
        }
    }

    /// The type as a refusal names it: `a u64`, `a record {a: u64}`, `a
    /// function fn(f64) -> f64`.
    pub(crate) fn described(&self) -> String {
        match self {
            Shape::Value(t) => format!("a {}", t.to_keyword()),
            Shape::Record(r) => format!("a record {}", r.to_text()),
            Shape::Function(f) => format!("a function {}", f.to_text()),
            Shape::Source => "a comprehension".to_string(),
        }
    }

    /// Whether a value of type `self` reaches type `to` (type_system.md
    /// §9): a value by the language's one widening relation
    /// ([`super::family::widens`]), a record when the two are one record
    /// type. No function reaches anything: none is a value.
    pub(crate) fn reaches(&self, to: &Shape) -> bool {
        match (self, to) {
            (Shape::Value(a), Shape::Value(b)) => super::family::widens(*a, *b),
            (Shape::Record(a), Shape::Record(b)) => a == b,
            _ => false,
        }
    }
}

impl RecordType {
    /// The record type of `members`, in order.
    pub(crate) fn new(members: Vec<(String, Shape)>) -> Self {
        RecordType { members }
    }

    /// The members, in order.
    pub(crate) fn members(&self) -> &[(String, Shape)] {
        &self.members
    }

    /// The member `name`'s type, when the record has one of that name.
    pub(crate) fn member(&self, name: &str) -> Option<&Shape> {
        self.members
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, shape)| shape)
    }

    /// The member names as a refusal lists them: `` `level`, `stable` ``.
    pub(crate) fn listed(&self) -> String {
        self.members
            .iter()
            .map(|(n, _)| format!("`{n}`"))
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// The type as source text: `{level: f64, stable: bool}`.
    pub(crate) fn to_text(&self) -> String {
        let parts: Vec<String> = self
            .members
            .iter()
            .map(|(n, shape)| format!("{n}: {}", shape.text()))
            .collect();
        format!("{{{}}}", parts.join(", "))
    }

    /// Every member that is one value, nested records' included, in
    /// order, as `(path, type)`: the path is the member's levels joined
    /// by `__`, the flattening convention (`a__b`).
    pub(crate) fn leaves(&self) -> Vec<(String, PortType)> {
        let mut out = Vec::new();
        for (name, shape) in &self.members {
            match shape {
                Shape::Value(t) => out.push((name.clone(), *t)),
                Shape::Record(inner) => {
                    for (path, t) in inner.leaves() {
                        out.push((format!("{name}__{path}"), t));
                    }
                }
                // A member is never a function or a comprehension
                // (type_system.md §9).
                Shape::Function(_) | Shape::Source => {}
            }
        }
        out
    }
}

/// A record expression compiled (type_system.md §8): its type, and where
/// each member's value is.
#[derive(Debug, Clone)]
pub(crate) struct RecordValue {
    /// The record's type.
    pub(crate) ty: RecordType,
    /// Each member's value, in the type's order.
    pub(crate) members: Vec<MemberValue>,
}

/// One member of a compiled record: a wire, or a record of its own.
#[derive(Debug, Clone)]
pub(crate) enum MemberValue {
    /// A member that is one value, on this wire.
    Wire(WireRef),
    /// A member that is itself a record.
    Record(RecordValue),
}

impl RecordValue {
    /// The record bound to `base`, of type `ty`: each member the node of
    /// its flattened name (`base__m`), as a record binding builds them.
    pub(crate) fn of_named(base: &str, ty: &RecordType) -> RecordValue {
        let members = ty
            .members()
            .iter()
            .map(|(name, shape)| {
                let wire = format!("{base}__{name}");
                match shape {
                    Shape::Record(inner) => {
                        MemberValue::Record(RecordValue::of_named(&wire, inner))
                    }
                    // A member is never a function or a comprehension
                    // (type_system.md §9).
                    Shape::Value(_) | Shape::Function(_) | Shape::Source => {
                        MemberValue::Wire(WireRef::node(wire))
                    }
                }
            })
            .collect();
        RecordValue {
            ty: ty.clone(),
            members,
        }
    }

    /// The record `base` of the scope a body is built under, of type
    /// `ty`, as the body reads it: each member the body's input that
    /// `input` names for the member's flattened name (`base__m`), the
    /// name the scope has the member's wire by, which the binder fills
    /// from the scope (type_system.md §8.5).
    pub(crate) fn of_inputs(
        base: &str,
        ty: &RecordType,
        input: &dyn Fn(&str) -> String,
    ) -> RecordValue {
        let members = ty
            .members()
            .iter()
            .map(|(name, shape)| {
                let wire = format!("{base}__{name}");
                match shape {
                    Shape::Record(inner) => {
                        MemberValue::Record(RecordValue::of_inputs(&wire, inner, input))
                    }
                    // A member is never a function or a comprehension
                    // (type_system.md §9).
                    Shape::Value(_) | Shape::Function(_) | Shape::Source => {
                        MemberValue::Wire(WireRef::input(input(&wire)))
                    }
                }
            })
            .collect();
        RecordValue {
            ty: ty.clone(),
            members,
        }
    }

    /// The member `name`, when the record has one of that name.
    pub(crate) fn member(&self, name: &str) -> Option<&MemberValue> {
        let index = self.ty.members().iter().position(|(n, _)| n == name)?;
        self.members.get(index)
    }

    /// Every member that is one value, in order, as `(path, wire, type)`,
    /// the path as [`RecordType::leaves`] gives it.
    pub(crate) fn leaves(&self) -> Vec<(String, WireRef, PortType)> {
        let mut out = Vec::new();
        for ((name, shape), member) in self.ty.members().iter().zip(&self.members) {
            match (shape, member) {
                (Shape::Value(t), MemberValue::Wire(w)) => out.push((name.clone(), w.clone(), *t)),
                (Shape::Record(_), MemberValue::Record(inner)) => {
                    for (path, w, t) in inner.leaves() {
                        out.push((format!("{name}__{path}"), w, t));
                    }
                }
                // A value is built from its type, so the two agree.
                _ => {}
            }
        }
        out
    }
}

/// The `type` declarations among `statements`, by name: each one's
/// type, a record or a function type. A name declared twice in one scope
/// is refused, naming both lines.
pub(crate) fn declared_types(
    statements: &[Statement],
) -> Result<HashMap<String, (TypeExpr, Span)>, String> {
    let mut out: HashMap<String, (TypeExpr, Span)> = HashMap::new();
    for stmt in statements {
        if let Statement::TypeDef(t) = stmt {
            if let Some((_, first)) = out.get(&t.name) {
                return Err(format!(
                    "`type {}` at {}: `{}` is declared at line {} as well; a type \
                     is declared once in a scope",
                    t.name, t.span, t.name, first.line
                ));
            }
            out.insert(t.name.clone(), (t.ty.clone(), t.span));
        }
    }
    Ok(out)
}

/// The type of the `type` alias `name` that a library file declares:
/// the program's directory and library paths, then the embedded standard
/// library, in module-resolution order. A standard-library module exports
/// the record and function types it declares this way (type_system.md
/// §8, §9). The program's own file, `program_file`, is not a library
/// file of the program: its types are the scope's own.
pub(crate) fn library_type(
    dirs: &[std::path::PathBuf],
    program_file: Option<&std::path::Path>,
    name: &str,
) -> Option<TypeExpr> {
    let from = |statements: &[Statement]| {
        statements.iter().find_map(|s| match s {
            Statement::TypeDef(t) if t.name == name => Some(t.ty.clone()),
            _ => None,
        })
    };
    for dir in dirs {
        for path in super::modules::polydat_files_in(dir) {
            if super::modules::is_program_file(&path, program_file) {
                continue;
            }
            if let Some(Ok(ast)) = super::modules::parsed_file(&path)
                && let Some(found) = from(&ast.statements)
            {
                return Some(found);
            }
        }
    }
    for (_file, source) in super::compile::STDLIB_MODULES {
        let Ok(ast) = super::lexer::lex(source).and_then(super::parser::parse) else {
            continue;
        };
        if let Some(found) = from(&ast.statements) {
            return Some(found);
        }
    }
    None
}

/// Resolve `ty` to its [`Shape`]: a keyword is a value of its port type,
/// a record its members resolved, a function type its parameters and
/// result resolved, and any other name the alias `aliases` gives it. A
/// name that is neither a keyword nor an alias is refused, and so is a
/// function type where a value is (type_system.md §9): as a record's
/// member, or as a function type's parameter or result, since functions
/// are second class.
pub(crate) fn resolve_type(
    ty: &TypeExpr,
    aliases: &dyn Fn(&str) -> Option<TypeExpr>,
) -> Result<Shape, String> {
    resolve_at(ty, aliases, 0)
}

fn resolve_at(
    ty: &TypeExpr,
    aliases: &dyn Fn(&str) -> Option<TypeExpr>,
    depth: usize,
) -> Result<Shape, String> {
    // Deeper than this, an alias names itself through others.
    const DEPTH: usize = 32;
    if depth > DEPTH {
        return Err(format!(
            "`{}`: the type names itself through its members, so it has no end",
            ty.to_text()
        ));
    }
    match ty {
        TypeExpr::Named(name) => {
            if let Some(t) = PortType::from_keyword(name) {
                return Ok(Shape::Value(t));
            }
            if name == "for" {
                return Ok(Shape::Source);
            }
            let Some(aliased) = aliases(name) else {
                return Err(format!(
                    "`{name}` is not a type: neither a type keyword nor a `type` declared in \
                     this scope or exported by a library module"
                ));
            };
            resolve_at(&aliased, aliases, depth + 1)
        }
        TypeExpr::Record(members) => resolve_members(members, aliases, depth + 1),
        TypeExpr::Function {
            params,
            variadic,
            result,
        } => {
            let value = |t: &TypeExpr, role: &str| match resolve_at(t, aliases, depth + 1)? {
                Shape::Function(f) => Err(format!(
                    "`{}`: its {role} is the function type `{}`; a function type's parameters \
                     and result are values, since a function is passed only to a module \
                     parameter (type_system.md §9)",
                    ty.to_text(),
                    f.to_text()
                )),
                Shape::Source => Err(format!(
                    "`{}`: its {role} is the comprehension type `for`; a function type's \
                     parameters and result are values (module_system.md §8)",
                    ty.to_text()
                )),
                shape => Ok(shape),
            };
            let params = params
                .iter()
                .map(|p| value(p, "parameter"))
                .collect::<Result<Vec<_>, String>>()?;
            let result = value(result, "result")?;
            Ok(Shape::Function(FnType {
                params,
                variadic: *variadic,
                result: Box::new(result),
            }))
        }
    }
}

fn resolve_members(
    members: &[RecordMember],
    aliases: &dyn Fn(&str) -> Option<TypeExpr>,
    depth: usize,
) -> Result<Shape, String> {
    let resolved = members
        .iter()
        .map(|m| match resolve_at(&m.ty, aliases, depth)? {
            Shape::Function(f) => Err(format!(
                "`{}`: its member `{}` is the function type `{}`; a record's members are \
                 values, and a function is never stored (type_system.md §9)",
                record_text(members),
                m.name,
                f.to_text()
            )),
            Shape::Source => Err(format!(
                "`{}`: its member `{}` is the comprehension type `for`; a record's members \
                 are values (module_system.md §8)",
                record_text(members),
                m.name
            )),
            shape => Ok((m.name.clone(), shape)),
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(Shape::Record(RecordType::new(resolved)))
}

/// The record bindings of a parsed program, read without compiling it:
/// for each statement list of `scopes`, in order, the names its bindings
/// bind to a record, with each one's type (type_system.md §8). Each
/// scope sees the records of the ones before it, as a traversal body
/// sees its root's. The types are the compiler's own
/// ([`Compiler::record_type_of`]) over the program's modules and `type`
/// declarations, so a host that names a program's outputs before it is
/// compiled names the members the compiled program reports.
pub(crate) fn scope_records(
    file: &crate::dsl::ast::PolydatFile,
    scopes: &[&[Statement]],
) -> Vec<Vec<(String, RecordType)>> {
    let mut compiler = Compiler::with_lib_paths(None, Vec::new(), false);
    let _ = compiler.declare_types(&file.statements);
    let _ = compiler.register_local_modules(file);
    scopes
        .iter()
        .map(|statements| {
            let mut found = Vec::new();
            for stmt in *statements {
                let Statement::Binding(b) = stmt else {
                    continue;
                };
                // A library module the value calls, the standard
                // library's among them, is resolved first, so that what
                // it answers is known: `w := welford_init()`, and a fold
                // whose start is `kahan(0.0, 0.0)`.
                resolve_called_modules(&mut compiler, &b.value);
                let Some(ty) = compiler.record_type_of(&b.value) else {
                    continue;
                };
                let bound: Vec<(String, RecordType)> = match b.targets.as_slice() {
                    [one] => vec![(one.clone(), ty)],
                    many => many
                        .iter()
                        .zip(ty.members())
                        .filter_map(|(t, (_, shape))| match shape {
                            Shape::Record(r) => Some((t.clone(), r.clone())),
                            Shape::Value(_) | Shape::Function(_) | Shape::Source => None,
                        })
                        .collect(),
                };
                for (name, ty) in bound {
                    compiler.register_record(&name, RecordValue::of_named(&name, &ty));
                    found.push((name, ty));
                }
            }
            found
        })
        .collect()
}

/// Resolve every module `expr` and its arguments call that `compiler`
/// has not met yet ([`Compiler::resolve_called_module`]). A module that
/// does not resolve is left for the compile to refuse.
fn resolve_called_modules(compiler: &mut Compiler, expr: &Expr) {
    let _ = compiler.resolve_called_module(expr);
    match expr {
        Expr::Call(call) => {
            for arg in &call.args {
                let (Arg::Positional(e) | Arg::Named(_, e)) = arg;
                resolve_called_modules(compiler, e);
            }
        }
        Expr::Member { base, .. } => resolve_called_modules(compiler, base),
        _ => {}
    }
}

/// The record type of a library node's outputs, for a node with several
/// (type_system.md §8): `stability → {level: f64, stable: bool}`. `None`
/// for a node with one output, or whose outputs are counted when it is
/// built.
pub(crate) fn node_record_type(sig: &super::registry::FuncSig) -> Option<RecordType> {
    (sig.output_members.len() > 1).then(|| {
        RecordType::new(
            sig.output_members
                .iter()
                .map(|(n, t)| (n.to_string(), Shape::Value(*t)))
                .collect(),
        )
    })
}

/// A role in which an expression must be one value, for the refusal of
/// a record there (type_system.md §8).
pub(crate) enum ScalarRole<'a> {
    /// An operand of the binary operator written `op`.
    Operand(&'a str),
    /// An operand of a comparison written `op`.
    Compared(&'a str),
    /// An operand of `&&` or `||`, read for its truth.
    Logic(&'a str),
    /// The operand of a unary operator written `op` (`!`, `-`).
    Unary(&'a str),
    /// The condition of `if`.
    Condition,
    /// The argument for the parameter `param` of `func`.
    Argument { func: &'a str, param: &'a str },
    /// The operand of `as <type>`.
    Cast(&'a str),
    /// A tile's hole.
    Hole,
    /// Any other place one value is read.
    Value,
}

impl ScalarRole<'_> {
    /// Why the role takes one value, as the clause a refusal gives.
    fn text(&self) -> String {
        match self {
            ScalarRole::Operand(op) => format!("an operand of `{op}` is one value"),
            ScalarRole::Compared(op) => format!("records are not compared with `{op}`"),
            ScalarRole::Logic(op) => format!("`{op}` reads a truth, and a record has none"),
            ScalarRole::Unary(op) if *op == "!" => {
                "`!` negates a truth, and a record has none".to_string()
            }
            ScalarRole::Unary(op) => format!("the operand of `{op}` is one value"),
            ScalarRole::Condition => {
                "the condition of `if` is a truth, and a record has none".to_string()
            }
            ScalarRole::Argument { func, param } => {
                format!("the parameter `{param}` of `{func}` takes one value")
            }
            ScalarRole::Cast(ty) => format!("`as {ty}` converts one value"),
            ScalarRole::Hole => "a tile's hole writes one value".to_string(),
            ScalarRole::Value => "one value is read here".to_string(),
        }
    }
}

impl Compiler {
    /// The type of the `type` alias `name` as this scope sees it: one
    /// the scope declares, else one a library file exports
    /// ([`library_type`]).
    pub(super) fn alias_type(&self, name: &str) -> Option<TypeExpr> {
        if let Some(ty) = self.type_aliases.get(name) {
            return Some(ty.clone());
        }
        let mut dirs: Vec<std::path::PathBuf> = self.source_dir.iter().cloned().collect();
        dirs.extend(self.polydat_lib_paths.iter().cloned());
        library_type(&dirs, self.program_file.as_deref(), name)
    }

    /// Resolve a declared type against this scope's aliases
    /// ([`resolve_type`]).
    pub(super) fn resolve_scope_type(&self, ty: &TypeExpr) -> Result<Shape, String> {
        resolve_type(ty, &|name| self.alias_type(name))
    }

    /// Record this scope's `type` declarations, refusing a name declared
    /// twice ([`declared_types`]). An inner scope's declaration shadows an
    /// outer one of the same name.
    pub(super) fn declare_types(&mut self, statements: &[Statement]) -> Result<(), String> {
        for (name, (ty, _)) in declared_types(statements)? {
            self.type_aliases.insert(name, ty);
        }
        Ok(())
    }

    /// The record bound to the flattened name `name` (`p`, or `p__a` for
    /// the member `a` of `p` that is itself a record), when `name` is one.
    pub(super) fn record_named(&self, name: &str) -> Option<&RecordValue> {
        self.records.get(name)
    }

    /// The wire and type of the member of one value whose flattened name
    /// is `name` (`m_0_b__lo` for the member `lo` of the record `m_0_b`,
    /// `d__inner__a` for a nested one), when a record of this scope has
    /// it: how a comprehension reads the member of a record that has no
    /// node of its own per member, as a module's record parameter has
    /// none (type_system.md §8).
    pub(super) fn record_member_leaf(&self, name: &str) -> Option<(WireRef, PortType)> {
        let (base, member) = name.rsplit_once("__")?;
        let record = self.records.get(base)?;
        match (record.ty.member(member)?, record.member(member)?) {
            (Shape::Value(ty), MemberValue::Wire(wire)) => Some((wire.clone(), *ty)),
            _ => None,
        }
    }

    /// The record type `expr` has, when it is a record expression
    /// (type_system.md §8): a record binding, a member that is a record,
    /// a call of a node or module whose answer is one, or an `if` over
    /// records. `None` for an expression of one value.
    pub(super) fn record_type_of(&self, expr: &Expr) -> Option<RecordType> {
        match expr {
            Expr::Ident(name, _) => self.records.get(name).map(|r| r.ty.clone()),
            Expr::FieldAccess { source, field, .. } => self
                .records
                .get(&format!("{source}__{field}"))
                .map(|r| r.ty.clone()),
            Expr::Member { base, member, .. } => match self.record_type_of(base)?.member(member)? {
                Shape::Record(inner) => Some(inner.clone()),
                Shape::Value(_) | Shape::Function(_) | Shape::Source => None,
            },
            Expr::Call(call) if call.func == "if" && call.args.len() == 3 => {
                let branch = |i: usize| match &call.args[i] {
                    Arg::Positional(e) | Arg::Named(_, e) => self.record_type_of(e),
                };
                branch(1).or_else(|| branch(2))
            }
            // A fold answers its accumulator (comprehension_forms.md
            // §9.5.5).
            Expr::Call(call) if self.stream_open_record(call).is_some() => {
                self.stream_open_record(call)
            }
            Expr::Call(call) if self.is_fold(call) => self.fold_record_type(call),
            // A call of a function parameter answers its declared result
            // (module_system.md §8).
            Expr::Call(call) if self.is_function(&call.func) => {
                match self.function_result(&call.func)? {
                    Shape::Record(r) => Some(r.clone()),
                    Shape::Value(_) | Shape::Function(_) | Shape::Source => None,
                }
            }
            Expr::Call(call) if self.has_known_module(&call.func) => {
                match self.module_result_shape(&call.func)? {
                    Shape::Record(r) => Some(r),
                    Shape::Value(_) | Shape::Function(_) | Shape::Source => None,
                }
            }
            Expr::Call(call) => node_record_type(super::registry::lookup(&call.func)?),
            _ => None,
        }
    }

    /// Resolve the module `expr` calls, when it calls one this compile
    /// has not met yet, a library file's or the standard library's, so
    /// [`Self::record_type_of`] knows what it answers: a record read
    /// before the module is first inlined (`welford_init().n`).
    pub(super) fn resolve_called_module(&mut self, expr: &Expr) -> Result<(), String> {
        if let Expr::Call(call) = expr
            && call.func != "if"
            && !self.is_function(&call.func)
            && !self.is_fold(call)
            && !self.has_known_module(&call.func)
            && super::registry::lookup(&call.func).is_none()
        {
            self.resolve_module(&call.func)?;
        }
        Ok(())
    }

    /// The type a member read `source.field` has, when `source` is a
    /// record and the member is one value: the type of the wire it is
    /// on.
    pub(super) fn record_member_type(
        &self,
        source: &str,
        field: &str,
        asm: &PolydatAssembler,
    ) -> Option<PortType> {
        match self.records.get(source)?.member(field)? {
            MemberValue::Wire(w) => asm.wire_type(w),
            MemberValue::Record(_) => None,
        }
    }

    /// The refusal of the record expression `expr`, of type `ty`, where
    /// one value is wanted, in `role` (type_system.md §8): it names the
    /// expression and its members, and the member read to write instead.
    pub(super) fn record_refusal(&self, expr: &Expr, ty: &RecordType, role: ScalarRole) -> String {
        let at = super::binding::expr_span(expr);
        let shown = super::pprint::pp_expr(expr);
        let example = ty
            .members()
            .first()
            .map(|(m, _)| super::pprint::pp_expr(&Expr::member(expr.clone(), m.clone(), at)))
            .unwrap_or_default();
        format!(
            "{}: `{shown}` is a record with members {}, and {}; read one of its \
             members, such as `{example}`",
            at,
            ty.listed(),
            role.text()
        )
    }

    /// The names `expr` reads bare, as a whole value: every
    /// [`Expr::Ident`] outside a callee, never the base of a member read
    /// (`p` of `p.day`), which reads one member.
    pub(super) fn bare_names(expr: &Expr, out: &mut std::collections::BTreeSet<String>) {
        match expr {
            Expr::Ident(name, _) => {
                out.insert(name.clone());
            }
            Expr::Call(call) => {
                for arg in &call.args {
                    let (Arg::Positional(e) | Arg::Named(_, e)) = arg;
                    Self::bare_names(e, out);
                }
            }
            Expr::BinOp(l, _, r) => {
                Self::bare_names(l, out);
                Self::bare_names(r, out);
            }
            Expr::UnaryNeg(e, _) | Expr::UnaryBitNot(e, _) | Expr::Cast(e, _, _) => {
                Self::bare_names(e, out)
            }
            Expr::ArrayLit(items, _) => items.iter().for_each(|e| Self::bare_names(e, out)),
            _ => {}
        }
    }

    /// The refusal of a body's read `base.path`, at `at`, where `base`
    /// is a record of the scope around the body and `path` names no
    /// member of it, or reads into a member that is one value: the
    /// refusal the same read gets in the scope itself, rather than the
    /// body's, which knows `base` by its members only. `None` when
    /// `base` is no record of this scope or `path` reads a member.
    pub(super) fn outer_member_refusal(&self, base: &str, path: &str, at: Span) -> Option<String> {
        let mut ty = self.records.get(base)?.ty.clone();
        let mut shown = base.to_string();
        let mut value: Option<PortType> = None;
        for member in path.split('.') {
            if let Some(what) = value {
                return Some(self.member_refusal(&shown, member, None, Some(what), at));
            }
            match ty.member(member) {
                Some(Shape::Record(inner)) => ty = inner.clone(),
                Some(Shape::Value(t)) => value = Some(*t),
                Some(Shape::Function(_) | Shape::Source) => return None,
                None => return Some(self.member_refusal(&shown, member, Some(&ty), None, at)),
            }
            shown = format!("{shown}.{member}");
        }
        None
    }

    /// The refusal of a body, a `for` statement's or a tile
    /// projection's, that reads `name` whole where `name` is a record of
    /// the scope around it: a body receives an outer record by its
    /// members, each under its dotted name (§8.5). `None` when `name` is
    /// no record of this scope.
    pub(super) fn outer_record_refusal(&self, name: &str) -> Option<String> {
        let record = self.records.get(name)?;
        let example = record
            .ty
            .members()
            .first()
            .map(|(m, _)| format!("`{name}.{m}`"))
            .unwrap_or_default();
        Some(format!(
            "`{name}` is a record of the scope around the body, with members {}, and a body \
             receives such a record by its members; read one of its members, such as {example}",
            record.ty.listed()
        ))
    }

    /// Refuse `expr` in `role` when it is a record expression
    /// ([`Self::record_refusal`]); `Ok` for an expression of one value.
    pub(super) fn one_value(&self, expr: &Expr, role: ScalarRole) -> Result<(), String> {
        match self.record_type_of(expr) {
            Some(ty) => Err(self.record_refusal(expr, &ty, role)),
            None => Ok(()),
        }
    }

    /// The refusal of `.member` on `base`, which has no member of that
    /// name: a record names the members it has, and any other value says
    /// what it is.
    fn member_refusal(
        &self,
        base: &str,
        member: &str,
        record: Option<&RecordType>,
        what: Option<PortType>,
        at: Span,
    ) -> String {
        match record {
            Some(ty) => format!(
                "`{base}.{member}` at {}: `{base}` has members {}, and no member \
                 `{member}`",
                at,
                ty.listed()
            ),
            None => format!(
                "`{base}.{member}` at {}: `{base}` is {}, not a record, so it has no \
                 member `{member}`",
                at,
                what.map_or_else(
                    || "one value".to_string(),
                    |t| format!("a {}", t.to_keyword())
                )
            ),
        }
    }

    /// The wire a dotted name `source.field` reads where one value is
    /// wanted (type_system.md §8): a member of a record binding, refused
    /// when the record has no such member or the member is a record; a
    /// read of a member of a binding that is one value is refused; and any
    /// other dotted name is a cursor's projection
    /// ([`Self::projection_wire`]).
    pub(super) fn member_wire(
        &mut self,
        asm: &PolydatAssembler,
        source: &str,
        field: &str,
        span: Span,
    ) -> Result<WireRef, String> {
        // The name the member is read of, as written: `p`, or `p.a` for
        // the source `p__a`, and `t` for a module body's binding
        // `__f_0_t` ([`Self::as_written`]).
        let base = || self.as_written(source).replace("__", ".");
        if let Some(record) = self.records.get(source) {
            return match record.member(field) {
                Some(MemberValue::Wire(w)) => Ok(w.clone()),
                Some(MemberValue::Record(inner)) => {
                    let expr = Expr::FieldAccess {
                        source: source.to_string(),
                        field: field.to_string(),
                        span,
                    };
                    Err(self.record_refusal(&expr, &inner.ty, ScalarRole::Value))
                }
                None => Err(self.member_refusal(&base(), field, Some(&record.ty), None, span)),
            };
        }
        let wire = super::refs::projection_wire_name(source, field);
        let exists = asm.output_type(&wire).is_some() || asm.input_type(&wire).is_some();
        let is_cursor = self.cursor_schemas.iter().any(|c| {
            source
                .strip_prefix(c.name.as_str())
                .is_some_and(|rest| rest.is_empty() || rest.starts_with("__"))
        });
        if !exists && !is_cursor {
            let what = if self.input_names.iter().any(|n| n == source) {
                asm.input_type(source)
            } else {
                asm.output_type(source)
            };
            if what.is_some() {
                return Err(self.member_refusal(&base(), field, None, what, span));
            }
        }
        Ok(self.projection_wire(asm, source, field, span))
    }

    /// Compile the record expression `expr` (type_system.md §8) to where
    /// its members' values are. A record binding and a member that is a
    /// record add nothing; a library call is its node, shared with any
    /// identical pure call of the scope; a module call and an `if` are
    /// bound to a fresh name first.
    pub(super) fn compile_record(
        &mut self,
        asm: &mut PolydatAssembler,
        expr: &Expr,
    ) -> Result<RecordValue, String> {
        match expr {
            Expr::Ident(name, span) => {
                self.records.get(name).cloned().ok_or_else(|| {
                    format!("{}: `{name}` is not a record (type_system.md §8)", span)
                })
            }
            Expr::FieldAccess {
                source,
                field,
                span,
            } => {
                if let Some(found) = self.records.get(&format!("{source}__{field}")) {
                    return Ok(found.clone());
                }
                Err(self
                    .member_wire(asm, source, field, *span)
                    .err()
                    .unwrap_or_else(|| {
                        format!(
                            "{}: `{}` is not a record (type_system.md §8)",
                            span,
                            super::pprint::pp_expr(expr)
                        )
                    }))
            }
            Expr::Member { base, member, span } => {
                let record = self.compile_member_base(asm, base, member, *span)?;
                match record.member(member) {
                    Some(MemberValue::Record(inner)) => Ok(inner.clone()),
                    _ => Err(format!(
                        "{}: `{}` is not a record (type_system.md §8)",
                        span,
                        super::pprint::pp_expr(expr)
                    )),
                }
            }
            Expr::Call(call)
                if call.func != "if"
                    && !self.has_known_module(&call.func)
                    && super::registry::lookup(&call.func).is_some() =>
            {
                self.call_record(asm, call)
            }
            _ => {
                let anon = self.anon_name();
                self.compile_binding(asm, std::slice::from_ref(&anon), expr)?;
                self.records.get(&anon).cloned().ok_or_else(|| {
                    format!(
                        "{}: `{}` is not a record (type_system.md §8)",
                        super::binding::expr_span(expr),
                        super::pprint::pp_expr(expr)
                    )
                })
            }
        }
    }

    /// The record `base` is, compiled, for reading its member `member`;
    /// refused, naming `base`, when it is not a record or has no such
    /// member. A base that is a call or a member read, and is no record,
    /// is compiled first, so a refusal of its own (a call of an unknown
    /// function, with the name it may be meant for) is the one given.
    fn compile_member_base(
        &mut self,
        asm: &mut PolydatAssembler,
        base: &Expr,
        member: &str,
        span: Span,
    ) -> Result<RecordValue, String> {
        let shown = super::pprint::pp_expr(base);
        self.resolve_called_module(base)?;
        let Some(ty) = self.record_type_of(base) else {
            if matches!(base, Expr::Call(_) | Expr::Member { .. }) {
                let anon = self.anon_name();
                self.compile_binding(asm, std::slice::from_ref(&anon), base)?;
            }
            let what = super::binding::infer_expr_type(base, asm, self);
            return Err(self.member_refusal(&shown, member, None, Some(what), span));
        };
        if ty.member(member).is_none() {
            return Err(self.member_refusal(&shown, member, Some(&ty), None, span));
        }
        self.compile_record(asm, base)
    }

    /// The wire of the member read `base.member` where one value is
    /// wanted (type_system.md §8): refused when `base` is not a record,
    /// has no such member, or the member is itself a record.
    pub(super) fn member_value_wire(
        &mut self,
        asm: &mut PolydatAssembler,
        expr: &Expr,
    ) -> Result<WireRef, String> {
        let Expr::Member { base, member, span } = expr else {
            return Err(format!(
                "internal error: `{}` is not a member read",
                super::pprint::pp_expr(expr)
            ));
        };
        let record = self.compile_member_base(asm, base, member, *span)?;
        match record.member(member) {
            Some(MemberValue::Wire(w)) => Ok(w.clone()),
            Some(MemberValue::Record(inner)) => {
                Err(self.record_refusal(expr, &inner.ty, ScalarRole::Value))
            }
            None => Err(self.member_refusal(
                &super::pprint::pp_expr(base),
                member,
                Some(&record.ty),
                None,
                *span,
            )),
        }
    }

    /// Bind the record `value` to `target` (type_system.md §8): one node
    /// per member that is one value, named by the flattening convention
    /// (`target__level`), reading the member's wire, and reported at the
    /// host as the output `target.level`. The record and each member that
    /// is a record are recorded under their flattened names, so `target`,
    /// `target.a` and `target.a.b` read as the record they are.
    pub(super) fn bind_record(
        &mut self,
        asm: &mut PolydatAssembler,
        target: &str,
        value: &RecordValue,
    ) -> Result<(), String> {
        for (path, wire, ty) in value.leaves() {
            let node = format!("{target}__{path}");
            asm.add_node(
                &node,
                Box::new(crate::library::identity::Identity::new(ty)),
                vec![wire],
            );
            // A record the compiler names for a value nested in an
            // expression (a fold's start, `k__anon_2`) is read through
            // its wires and is no output of the program.
            if !target.contains("__anon_") {
                self.all_names.push(node.clone());
                self.record_outputs
                    .insert(node, format!("{target}.{}", path.replace("__", ".")));
            }
        }
        self.register_record(target, RecordValue::of_named(target, &value.ty));
        Ok(())
    }

    /// Record `value` as the record named `name`, and each member that is
    /// a record under its flattened name, without adding a node: how a
    /// record binding, and a module's record parameter, are read.
    pub(super) fn register_record(&mut self, name: &str, value: RecordValue) {
        for ((member, _), m) in value.ty.members().iter().zip(&value.members) {
            if let MemberValue::Record(inner) = m {
                self.register_record(&format!("{name}__{member}"), inner.clone());
            }
        }
        self.records.insert(name.to_string(), value);
    }

    /// The outputs the binding target `name` is, as `(output name, node)`:
    /// each member of a record target under its dotted name (`p.level`
    /// reading the node `p__level`), and any other target itself, a
    /// record's member by its dotted name (type_system.md §8).
    pub(super) fn binding_outputs(&self, name: &str) -> Vec<(String, String)> {
        match self.records.get(name) {
            Some(record) => record
                .ty
                .leaves()
                .into_iter()
                .map(|(path, _)| {
                    let node = format!("{name}__{path}");
                    let output = self
                        .record_outputs
                        .get(&node)
                        .cloned()
                        .unwrap_or_else(|| format!("{name}.{}", path.replace("__", ".")));
                    (output, node)
                })
                .collect(),
            None => vec![(
                self.record_outputs
                    .get(name)
                    .cloned()
                    .unwrap_or_else(|| name.to_string()),
                name.to_string(),
            )],
        }
    }

    /// Lower the `shared` binding `b` when it is a record (type_system.md
    /// §8): its annotation is a record type, or its starting value is a
    /// record expression. A record `shared` binding is one cell per
    /// member, each a `shared` binding of the member's type named by the
    /// flattening convention (`w__n`, reported as `w.n`), starting at that
    /// member of the starting value, which is compiled once. `Ok(false)`
    /// for a binding of one value, which the caller lowers. Refused when
    /// the annotation and the starting value disagree.
    pub(super) fn shared_record(
        &mut self,
        asm: &mut PolydatAssembler,
        b: &crate::dsl::ast::Binding,
        index: usize,
        tiles: &mut super::tile_lower::TileOrder,
    ) -> Result<bool, String> {
        let name = &b.targets[0];
        let annotated = b
            .type_annotation
            .as_ref()
            .map(|t| {
                self.resolve_scope_type(t)
                    .map_err(|e| format!("shared binding '{name}: {}': {e}", t.to_text()))
            })
            .transpose()?;
        if let Some(Shape::Function(f)) = &annotated {
            return Err(format!(
                "shared binding '{name}: {}': a cell holds a value, and a function is never \
                 stored (module_system.md §8)",
                f.to_text()
            ));
        }
        let given = self.record_type_of(&b.value);
        let shown = super::pprint::pp_expr(&b.value);
        let ty = match (annotated, given) {
            (Some(Shape::Record(declared)), Some(given)) if declared == given => declared,
            (None, Some(given)) => given,
            (Some(declared), given) if matches!(declared, Shape::Record(_)) || given.is_some() => {
                let given = match given {
                    Some(r) => Shape::Record(r).described(),
                    None => format!(
                        "a {}",
                        super::binding::infer_expr_type(&b.value, asm, self).to_keyword()
                    ),
                };
                return Err(format!(
                    "shared binding '{name}: {}': the starting value `{shown}` is {given}, and \
                     a cell of {} starts from a value of its type",
                    declared.text(),
                    declared.described()
                ));
            }
            _ => return Ok(false),
        };
        let shares = self.share_calls;
        self.share_calls = false;
        let start = self.compile_record(asm, &b.value);
        self.share_calls = shares;
        let start_name = self.anon_name();
        self.register_record(&start_name, start?);
        let at = b.span;
        for (path, leaf) in ty.leaves() {
            let member = format!("{name}__{path}");
            self.record_outputs.insert(
                member.clone(),
                format!("{name}.{}", path.replace("__", ".")),
            );
            let value = path
                .split("__")
                .fold(Expr::Ident(start_name.clone(), at), |e, m| {
                    Expr::member(e, m.to_string(), at)
                });
            let cell = Statement::Binding(crate::dsl::ast::Binding {
                targets: vec![member],
                value,
                modifier: b.modifier,
                type_annotation: Some(TypeExpr::Named(leaf.to_keyword().to_string())),
                span: at,
                author: b.author,
            });
            self.lower_statement(asm, &cell, index, tiles)?;
        }
        // Each member reads its cell, as a `shared` binding of one value
        // is read.
        fn cells(base: &str, ty: &RecordType) -> RecordValue {
            RecordValue {
                ty: ty.clone(),
                members: ty
                    .members()
                    .iter()
                    .map(|(m, shape)| {
                        let name = format!("{base}__{m}");
                        match shape {
                            Shape::Record(inner) => MemberValue::Record(cells(&name, inner)),
                            // A member is never a function (type_system.md §9).
                            Shape::Value(_) | Shape::Function(_) | Shape::Source => {
                                MemberValue::Wire(WireRef::node(format!("__port_{name}")))
                            }
                        }
                    })
                    .collect(),
            }
        }
        self.register_record(name, cells(name, &ty));
        Ok(true)
    }

    /// `if(cond, a, b)` over two records of one type (type_system.md §8):
    /// one select per member, each the `if` of that member of either
    /// branch, so a member is typed and widened as an `if` over its two
    /// values is, and the condition is read once for all of them. One
    /// target binds the record, several destructure it. Refused, naming
    /// the `if` and both branches' types, when a branch is not a record or
    /// the two are records of different types.
    pub(super) fn compile_record_select(
        &mut self,
        asm: &mut PolydatAssembler,
        targets: &[String],
        value: &Expr,
        [cond, a, b]: [&Expr; 3],
        types: (Option<RecordType>, Option<RecordType>),
    ) -> Result<(), String> {
        let at = super::binding::expr_span(value);
        let ty = match types {
            (Some(x), Some(y)) if x == y => x,
            (x, y) => {
                let describe = |t: Option<RecordType>, e: &Expr| match t {
                    Some(r) => Shape::Record(r).described(),
                    None => format!(
                        "a {}",
                        super::binding::infer_expr_type(e, asm, self).to_keyword()
                    ),
                };
                return Err(format!(
                    "{}: `{}`: its branches are {} and {}; an `if` over records \
                     takes two records of one type",
                    at,
                    super::pprint::pp_expr(value),
                    describe(x, a),
                    describe(y, b)
                ));
            }
        };
        // The condition, once, under a name the members' selects read.
        let cond_name = self.anon_name();
        self.compile_binding(asm, std::slice::from_ref(&cond_name), cond)?;
        let branch = |compiler: &mut Self, asm: &mut PolydatAssembler, e: &Expr| {
            let record = compiler.compile_record(asm, e)?;
            let name = compiler.anon_name();
            compiler.register_record(&name, record);
            Ok::<String, String>(name)
        };
        let a_name = branch(self, asm, a)?;
        let b_name = branch(self, asm, b)?;
        let base = match targets {
            [target] => target.clone(),
            _ => self.anon_name(),
        };
        let member = |name: &str, path: &str| {
            path.split("__")
                .fold(Expr::Ident(name.to_string(), at), |e, m| {
                    Expr::member(e, m.to_string(), at)
                })
        };
        for (path, _) in ty.leaves() {
            let node = format!("{base}__{path}");
            let select = Expr::Call(crate::dsl::ast::CallExpr {
                func: "if".into(),
                args: vec![
                    Arg::Positional(Expr::Ident(cond_name.clone(), at)),
                    Arg::Positional(member(&a_name, &path)),
                    Arg::Positional(member(&b_name, &path)),
                ],
                span: at,
            });
            self.compile_binding(asm, std::slice::from_ref(&node), &select)?;
            // A record destructured on the spot is the compiler's, and a
            // host reads it by the targets, not by its members.
            if !base.contains("__anon_") {
                self.record_outputs
                    .insert(node, format!("{base}.{}", path.replace("__", ".")));
            }
        }
        let record = RecordValue::of_named(&base, &ty);
        self.register_record(&base, record.clone());
        if targets.len() > 1 {
            let shown = super::pprint::pp_expr(value);
            return self.destructure_record(asm, targets, &record, &shown, at);
        }
        Ok(())
    }

    /// Destructure the record `value` into `targets` by position
    /// (type_system.md §8): each target binds the member at its position,
    /// a member that is one value as a node of its type, a record as a
    /// record. A target list shorter than the record binds its leading
    /// members; a longer one is refused, naming `shown` and its members.
    pub(super) fn destructure_record(
        &mut self,
        asm: &mut PolydatAssembler,
        targets: &[String],
        value: &RecordValue,
        shown: &str,
        at: Span,
    ) -> Result<(), String> {
        if targets.len() > value.members.len() {
            return Err(format!(
                "{}: `{shown}` has {} member{} ({}), and {} targets bind it",
                at,
                value.members.len(),
                if value.members.len() == 1 { "" } else { "s" },
                value.ty.listed(),
                targets.len()
            ));
        }
        for (target, ((_, shape), member)) in targets
            .iter()
            .zip(value.ty.members().iter().zip(&value.members))
        {
            match (shape, member) {
                (Shape::Value(ty), MemberValue::Wire(w)) => {
                    asm.add_node(
                        target,
                        Box::new(crate::library::identity::Identity::new(*ty)),
                        vec![w.clone()],
                    );
                    self.all_names.push(target.clone());
                }
                (_, MemberValue::Record(inner)) => self.bind_record(asm, target, inner)?,
                _ => {}
            }
        }
        Ok(())
    }
}
