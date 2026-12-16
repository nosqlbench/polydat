// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Lowering streams and the folds over them (carried_folds.md §3).
//!
//! An `extern x: stream(T, keep: N)` is lowered, before the program is
//! assembled, to slots the stream owns: the kept list of each member
//! (`x`, or `x__m` for a member `m` of a record element), the count
//! and the ended flag ([`Compiler::desugar_streams`]). A `fold` whose
//! comprehension reads a stream is a carry
//! ([`Compiler::lower_carry`]): its accumulator, or a segmented fold's
//! product stream and open segment, rides in slots of its own, which
//! each write of the stream puts (`kernel::stream`).

use std::collections::BTreeSet;
use std::sync::Arc;

use crate::ast::{PortType, Value};
use crate::compile::assembly::{PolydatAssembler, WireRef};
use crate::dsl::ast::{Arg, CallExpr, Expr, ExternPort, Statement};
use crate::dsl::lexer::Span;
use crate::kernel::stream::{
    CarryDef, CarryForm, ColumnDef, Split, SplitProgram, StreamDef, list_of,
};

use super::compile::Compiler;
use super::records::{MemberValue, RecordType, RecordValue, Shape};

/// A fold's source, and, for a clause over a stream of records, the
/// element's name and its members' element names.
type RecordClause = (crate::dsl::ast::ForSource, Option<(String, Vec<String>)>);

/// The intrinsics that read a stream by name.
pub(super) const INTRINSICS: [&str; 3] = ["stream_count", "stream_ended", "stream_open"];

/// The value a slot of `ty` starts with before a write puts it.
fn zero_of(ty: PortType) -> Value {
    match ty {
        PortType::U64 => Value::U64(0),
        PortType::I64 => Value::I64(0),
        PortType::F64 => Value::F64(0.0),
        PortType::Bool => Value::Bool(false),
        PortType::Str => Value::Str(Arc::from("")),
        PortType::VecU64 => Value::VecU64(crate::ast::SliceArc::from_vec(Vec::new())),
        PortType::VecI64 => Value::VecI64(crate::ast::SliceArc::from_vec(Vec::new())),
        PortType::VecF64 => Value::VecF64(crate::ast::SliceArc::from_vec(Vec::new())),
        PortType::VecBool => Value::VecBool(crate::ast::SliceArc::from_vec(Vec::new())),
        PortType::VecStr => Value::VecStr(crate::ast::SliceArc::from_vec(Vec::new())),
        _ => Value::None,
    }
}

/// What a fold over a stream adds to `fold`'s own arguments.
pub(super) struct StreamArgs<'a> {
    pub(super) split: Option<&'a Expr>,
    pub(super) keep: Option<&'a Expr>,
    pub(super) last: Option<&'a Expr>,
    pub(super) unstep: Option<&'a Expr>,
}

impl StreamArgs<'_> {
    pub(super) fn any(&self) -> bool {
        self.split.is_some() || self.keep.is_some() || self.last.is_some() || self.unstep.is_some()
    }
}

/// Whether `call` is a `fold` with a `split:` argument: a segmented
/// fold, whose value is a product stream.
pub(super) fn is_segmented(call: &CallExpr) -> bool {
    call.args
        .iter()
        .any(|a| matches!(a, Arg::Named(n, _) if n == "split"))
}

impl Compiler {
    /// An integer argument the build knows (`keep:`, `last:`): a literal,
    /// or a `const` or a module's parameter given one; or a refusal
    /// naming it.
    fn int_arg(
        &self,
        expr: &Expr,
        what: &str,
        refuse: &dyn Fn(String) -> String,
    ) -> Result<u64, String> {
        match self.constant_value(expr) {
            Some(Value::U64(v)) => Ok(v),
            Some(Value::I64(v)) if v >= 0 => Ok(v as u64),
            _ => Err(refuse(format!(
                "its `{what}:` is `{}`, and it is an integer the build knows: a literal, or a \
                 constant of one",
                super::pprint::pp_expr(expr)
            ))),
        }
    }

    /// The stream `name` names, by its index among the program's
    /// streams.
    pub(super) fn stream_named(&self, name: &str) -> Option<usize> {
        self.stream_defs.streams.iter().position(|s| s.name == name)
    }

    /// The stream and column a comprehension's read of `name` takes: a
    /// stream of one value by its name, a member of a record stream as
    /// `x.m` or `x__m`.
    pub(super) fn stream_column(&self, name: &str) -> Option<(usize, usize)> {
        let flat = name.replace('.', "__");
        for (s, def) in self.stream_defs.streams.iter().enumerate() {
            for (c, col) in def.columns.iter().enumerate() {
                if col.read_name == flat {
                    return Some((s, c));
                }
            }
        }
        None
    }

    /// Record the program's streams on `kernel`, its program: every
    /// kernel of it starts with them empty. Nothing for a program with
    /// none.
    pub(super) fn mark_streams<K: crate::Kernel + ?Sized>(&mut self, kernel: &mut K) {
        if self.stream_defs.streams.is_empty() {
            return;
        }
        let defs = std::mem::take(&mut self.stream_defs);
        crate::kernel::KernelInternals::set_stream_defs(
            kernel,
            crate::kernel::SEAL,
            Arc::new(defs),
        );
    }

    /// Declare an input a stream owns: an extern of `ty` starting at
    /// `default`, read by its name.
    fn declare_owned(&mut self, out: &mut Vec<Statement>, name: &str, ty: PortType, span: Span) {
        let default = match ty {
            PortType::U64 => Expr::IntLit(0, span),
            PortType::Bool => Expr::BoolLit(false, span),
            _ => Expr::ArrayLit(Vec::new(), span),
        };
        out.push(Statement::ExternPort(ExternPort {
            name: name.to_string(),
            typ: ty.to_keyword().to_string(),
            default: Some(default),
            span,
        }));
    }

    /// Lower every `extern x: stream(T, …)` in `statements` to the
    /// externs the stream owns, and record the stream.
    pub(super) fn desugar_streams(
        &mut self,
        statements: Vec<Statement>,
    ) -> Result<Vec<Statement>, String> {
        let mut out = Vec::with_capacity(statements.len());
        for stmt in statements {
            let Statement::ExternPort(port) = &stmt else {
                out.push(stmt);
                continue;
            };
            let Some(st) = polydat_grammar::StreamType::parse(&port.typ) else {
                out.push(stmt);
                continue;
            };
            let at = port.span;
            let refuse = |what: String| {
                format!(
                    "{at}: stream `{}`: {what} (carried_folds.md §3.1)",
                    port.name
                )
            };
            if port.default.is_some() {
                return Err(refuse(
                    "a stream takes no default: it starts empty, and `reset_inputs` empties it"
                        .into(),
                ));
            }
            if st.distributed {
                return Err(refuse(
                    "`distributed: true` is a stream shared over the scopes built under it \
                     (carried_folds.md §3.12), which is not built yet"
                        .into(),
                ));
            }
            if st.keep == 0 || st.keep > 1 << 24 {
                return Err(refuse(format!(
                    "its `keep: {}` is outside 1 to 2^24",
                    st.keep
                )));
            }
            if self.nested {
                return Err(refuse(
                    "a stream is declared in a program or a scope module, never in a `for` body \
                     or a fold's or a tile's body, which no host appends to"
                        .into(),
                ));
            }
            let members: Vec<(String, PortType)> = match PortType::from_keyword(&st.element) {
                Some(ty) => vec![(String::new(), ty)],
                None => match self
                    .alias_type(&st.element)
                    .map(|t| self.resolve_scope_type(&t))
                {
                    Some(Ok(Shape::Record(r))) => r.leaves(),
                    _ => {
                        return Err(refuse(format!(
                            "its element type `{}` is neither a type keyword nor a record type",
                            st.element
                        )));
                    }
                },
            };
            let mut columns = Vec::new();
            for (member, ty) in &members {
                let Some(list) = list_of(*ty).filter(|_| !member.contains("__")) else {
                    return Err(refuse(format!(
                        "its element member `{}` is of type {ty}; a stream's elements are u64, \
                         i64, f64, bool or str, or a record of those",
                        if member.is_empty() {
                            &st.element
                        } else {
                            member
                        }
                    )));
                };
                let kept_input = if member.is_empty() {
                    port.name.clone()
                } else {
                    format!("{}__{member}", port.name)
                };
                self.declare_owned(&mut out, &kept_input, list, at);
                columns.push(ColumnDef {
                    member: member.clone(),
                    ty: *ty,
                    read_name: kept_input.clone(),
                    kept_input,
                });
            }
            let count_input = format!("__stream_count_{}", port.name);
            let ended_input = format!("__stream_ended_{}", port.name);
            self.declare_owned(&mut out, &count_input, PortType::U64, at);
            self.declare_owned(&mut out, &ended_input, PortType::Bool, at);
            if !members[0].0.is_empty() {
                let ty = RecordType::new(
                    columns
                        .iter()
                        .map(|c| {
                            (
                                c.member.clone(),
                                Shape::Value(list_of(c.ty).expect("checked")),
                            )
                        })
                        .collect(),
                );
                let members = columns
                    .iter()
                    .map(|c| MemberValue::Wire(WireRef::input(&c.kept_input)))
                    .collect();
                self.register_record(&port.name, RecordValue { ty, members });
            }
            self.stream_defs.streams.push(StreamDef {
                name: port.name.clone(),
                columns,
                keep: st.keep as usize,
                count_input,
                ended_input,
                producer: None,
            });
        }
        Ok(out)
    }

    /// The type a stream intrinsic answers, for type inference.
    pub(super) fn stream_intrinsic_type(&self, call: &CallExpr) -> Option<PortType> {
        if !INTRINSICS.contains(&call.func.as_str()) || self.has_known_module(&call.func) {
            return None;
        }
        Some(match call.func.as_str() {
            "stream_count" => PortType::U64,
            "stream_ended" => PortType::Bool,
            _ => {
                let name = match call.args.first() {
                    Some(Arg::Positional(Expr::Ident(n, _))) => n,
                    _ => return Some(PortType::U64),
                };
                let s = self.stream_named(name)?;
                let carry = self.stream_defs.streams[s].producer?;
                let input = self.stream_defs.carries[carry].acc_inputs.first()?;
                return self.open_types.get(input).copied().or(Some(PortType::U64));
            }
        })
    }

    /// The record a `stream_open` of a product stream of records answers.
    pub(super) fn stream_open_record(&self, call: &CallExpr) -> Option<RecordType> {
        if call.func != "stream_open" || self.has_known_module(&call.func) {
            return None;
        }
        let Some(Arg::Positional(Expr::Ident(name, _))) = call.args.first() else {
            return None;
        };
        self.record_named(&format!("__open_{name}"))
            .map(|r| r.ty.clone())
    }

    /// Lower `stream_count(x)`, `stream_ended(x)` or `stream_open(x)`
    /// to a read of the slot it names; `None` for any other call.
    pub(super) fn compile_stream_intrinsic(
        &mut self,
        asm: &mut PolydatAssembler,
        targets: &[String],
        call: &CallExpr,
    ) -> Option<Result<(), String>> {
        if !INTRINSICS.contains(&call.func.as_str()) || self.has_known_module(&call.func) {
            return None;
        }
        let refuse = |what: String| {
            format!(
                "{}: `{}`: {what} (carried_folds.md §3.2)",
                call.span, call.func
            )
        };
        let name = match call.args.as_slice() {
            [Arg::Positional(Expr::Ident(n, _))] => n.clone(),
            _ => {
                return Some(Err(refuse("it takes one argument, a stream's name".into())));
            }
        };
        let Some(s) = self.stream_named(&name) else {
            return Some(Err(refuse(format!("`{name}` is no stream of this scope"))));
        };
        let def = &self.stream_defs.streams[s];
        let (input, ty) = match call.func.as_str() {
            "stream_count" => (def.count_input.clone(), PortType::U64),
            "stream_ended" => (def.ended_input.clone(), PortType::Bool),
            _ => {
                let Some(carry) = def.producer else {
                    return Some(Err(refuse(format!(
                        "`{name}` is an input stream, which has no open segment; `stream_open` \
                         reads a fold with `split:`"
                    ))));
                };
                if let Some(record) = self.record_named(&format!("__open_{name}")).cloned() {
                    if let [target] = targets {
                        return Some(self.bind_record(asm, target, &record));
                    }
                    return Some(self.destructure_record(
                        asm,
                        targets,
                        &record,
                        "stream_open",
                        call.span,
                    ));
                }
                let input = self.stream_defs.carries[carry].acc_inputs[0].clone();
                let ty = self
                    .open_types
                    .get(&input)
                    .copied()
                    .unwrap_or(PortType::U64);
                (input, ty)
            }
        };
        let [target] = targets else {
            return Some(Err(refuse("it answers one value".into())));
        };
        asm.add_node(
            target,
            Box::new(crate::library::identity::PortPassthrough::new(target, ty)),
            vec![WireRef::input(&input)],
        );
        self.all_names.push(target.clone());
        Some(Ok(()))
    }

    /// An input the carry owns, declared on the assembler as an extern
    /// lowers: its slot, its passthrough, and its output.
    pub(super) fn add_owned_input(&mut self, asm: &mut PolydatAssembler, name: &str, ty: PortType) {
        asm.add_input(
            name,
            zero_of(ty),
            ty,
            crate::kernel::InputKind::ExternalWrite,
        );
        self.input_names.push(name.to_string());
        let passthrough = format!("__port_{name}");
        asm.add_node(
            &passthrough,
            Box::new(crate::library::identity::PortPassthrough::new(name, ty)),
            vec![WireRef::input(name)],
        );
        asm.add_output(name, WireRef::node(&passthrough));
    }

    /// Whether every name `expr` reads is a `const` or a constant known
    /// when the program is built: what a carry's start and its
    /// functions' filled arguments may read (carried_folds.md §3.7).
    /// Answers the first name that is neither.
    pub(super) fn first_non_constant(&self, expr: &Expr) -> Option<String> {
        let mut reads = BTreeSet::new();
        polydat_grammar::refs::collect_expr_refs(expr, &mut reads);
        reads.into_iter().find(|r| {
            !(self.const_exprs.contains_key(r)
                || self.known_const_expr(r).is_some()
                || self.has_known_module(r)
                || self.is_function(r)
                || r == "true"
                || r == "false")
        })
    }

    /// Lower a fold over a stream (carried_folds.md §3.3 to §3.6): the
    /// fold's program `fold` is advanced by each write of the stream,
    /// and its value is read from slots the carry owns.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_carry(
        &mut self,
        asm: &mut PolydatAssembler,
        targets: &[String],
        call: &CallExpr,
        parts: super::fold::FoldParts,
        args: &StreamArgs<'_>,
        refuse: &dyn Fn(String) -> String,
    ) -> Result<(), String> {
        let span = call.span;
        let k = self.stream_defs.carries.len();
        let fold = parts.program.clone();
        // The reads, each a stream's column.
        let mut sources = Vec::new();
        for (name, _) in &fold.reads {
            match self.stream_column(name) {
                Some(column) => sources.push(column),
                None => {
                    return Err(refuse(format!(
                        "its source reads the stream `{}` and `{name}`, which is no stream; a \
                         fold over a stream reads only streams",
                        self.stream_defs.streams[parts.first_stream].name
                    )));
                }
            }
        }
        let source_streams: BTreeSet<usize> = sources.iter().map(|&(s, _)| s).collect();
        // The start: each leaf onto an output the writes pull.
        let mut init_outputs = Vec::new();
        for (j, (wire, ty)) in parts.init_wires.iter().zip(&parts.acc_types).enumerate() {
            let out = format!("__carry_init_{k}_{j}");
            asm.add_node(
                &out,
                Box::new(crate::library::identity::PortPassthrough::new(&out, *ty)),
                vec![wire.clone()],
            );
            asm.add_output(&out, WireRef::node(&out));
            init_outputs.push(out);
        }
        let mut split_reads_const = false;
        let form = match (args.split, args.last) {
            (Some(_), Some(_)) => {
                return Err(refuse(
                    "it takes `split:` or `last:`, not both: segments and a sliding window are two \
                     folds"
                        .into(),
                ));
            }
            (None, Some(last)) => {
                let n = self.int_arg(last, "last", refuse)? as usize;
                if n == 0 {
                    return Err(refuse("its `last: 0` holds no element".into()));
                }
                for &s in &source_streams {
                    let keep = self.stream_defs.streams[s].keep;
                    if n > keep {
                        return Err(refuse(format!(
                            "its `last: {n}` is more than the stream `{}` keeps ({keep}); keep at \
                             least {n}",
                            self.stream_defs.streams[s].name
                        )));
                    }
                }
                let unstep = match args.unstep {
                    Some(_) => Some(parts.unstep.clone().expect("lowered with the fold")),
                    None => None,
                };
                CarryForm::Sliding { n, unstep }
            }
            (split, None) => {
                if args.unstep.is_some() {
                    return Err(refuse(
                        "its `unstep:` removes the element that leaves a window of `last:` \
                         elements, and it has no `last:`"
                            .into(),
                    ));
                }
                match split {
                    None => {
                        if args.keep.is_some() {
                            return Err(refuse(
                                "its `keep:` is how many products a fold with `split:` keeps, \
                                 and it has no `split:`"
                                    .into(),
                            ));
                        }
                        CarryForm::Growing
                    }
                    Some(split) => {
                        let keep = match args.keep {
                            Some(e) => self.int_arg(e, "keep", refuse)? as usize,
                            None => 1,
                        };
                        if keep == 0 || keep > 1 << 24 {
                            return Err(refuse(format!("its `keep: {keep}` is outside 1 to 2^24")));
                        }
                        let split = self.lower_split(asm, split, &parts, refuse)?;
                        if matches!(&split, Split::Program(p) if !p.consts.is_empty()) {
                            split_reads_const = true;
                        }
                        let product = self.declare_product(asm, targets, &parts, keep, refuse)?;
                        CarryForm::Segmented { product, split }
                    }
                }
            }
        };
        // The slots the value is read from: the accumulator's, or the
        // open segment's.
        let segmented = matches!(form, CarryForm::Segmented { .. });
        let mut acc_inputs = Vec::new();
        for (j, ty) in parts.acc_types.iter().enumerate() {
            let name = if segmented {
                format!("__open_{}_{j}", targets[0])
            } else {
                format!("__carry_{k}_{j}")
            };
            self.add_owned_input(asm, &name, *ty);
            self.open_types.insert(name.clone(), *ty);
            acc_inputs.push(name);
        }
        match &parts.acc {
            Shape::Record(r) => {
                let mut next = 0;
                let value = record_of_inputs(r, &acc_inputs, &mut next);
                if segmented {
                    self.register_record(&format!("__open_{}", targets[0]), value);
                } else if let [target] = targets {
                    self.bind_record(asm, target, &value)?;
                } else {
                    self.destructure_record(asm, targets, &value, "fold", span)?;
                }
            }
            _ => {
                if !segmented {
                    let [target] = targets else {
                        return Err(refuse(format!(
                            "its accumulator is one value, and {} targets bind it",
                            targets.len()
                        )));
                    };
                    asm.add_node(
                        target,
                        Box::new(crate::library::identity::PortPassthrough::new(
                            target,
                            parts.acc_types[0],
                        )),
                        vec![WireRef::input(&acc_inputs[0])],
                    );
                    self.all_names.push(target.clone());
                }
            }
        }
        if let CarryForm::Segmented { product, .. } = &form {
            self.stream_defs.streams[*product].producer = Some(k);
        }
        self.stream_defs.carries.push(CarryDef {
            label: fold.label.clone(),
            sources,
            fold,
            init_outputs,
            cascade_outputs: parts.cascade.clone(),
            acc_inputs,
            form,
            reads_const: parts.reads_const || split_reads_const,
        });
        Ok(())
    }

    /// Declare the product stream a segmented fold bound to `targets`
    /// fills: its kept lists (the target itself for an accumulator of
    /// one value, `target__m` for each leaf of a record), its count and
    /// its ended flag.
    fn declare_product(
        &mut self,
        asm: &mut PolydatAssembler,
        targets: &[String],
        parts: &super::fold::FoldParts,
        keep: usize,
        refuse: &dyn Fn(String) -> String,
    ) -> Result<usize, String> {
        let [target] = targets else {
            return Err(refuse(format!(
                "a fold with `split:` answers a stream of its products, which one target binds; \
                 it has {}",
                targets.len()
            )));
        };
        let leaves: Vec<(String, PortType)> = match &parts.acc {
            Shape::Record(r) => r.leaves(),
            _ => vec![(String::new(), parts.acc_types[0])],
        };
        let mut columns = Vec::new();
        for (path, ty) in &leaves {
            let Some(list) = list_of(*ty) else {
                return Err(refuse(format!(
                    "its accumulator's member `{path}` is of type {ty}, and a product stream keeps \
                     members of u64, i64, f64, bool or str"
                )));
            };
            let k = columns.len();
            let kept_input = format!("__kept_{target}_{k}");
            let read_name = if path.is_empty() {
                target.clone()
            } else {
                format!("{target}__{path}")
            };
            self.add_owned_input(asm, &kept_input, list);
            columns.push(ColumnDef {
                member: path.replace("__", "."),
                ty: *ty,
                kept_input,
                read_name,
            });
        }
        let count_input = format!("__stream_count_{target}");
        let ended_input = format!("__stream_ended_{target}");
        self.add_owned_input(asm, &count_input, PortType::U64);
        self.add_owned_input(asm, &ended_input, PortType::Bool);
        // The binding reads the kept lists: a record of lists, member by
        // member, or the one list.
        match &parts.acc {
            Shape::Record(r) => {
                let listed = listed_record(r);
                let mut next = 0;
                let inputs: Vec<String> = columns.iter().map(|c| c.kept_input.clone()).collect();
                let value = record_of_inputs(&listed, &inputs, &mut next);
                self.bind_record(asm, target, &value)?;
            }
            _ => {
                let list = list_of(parts.acc_types[0]).expect("checked");
                asm.add_node(
                    target,
                    Box::new(crate::library::identity::PortPassthrough::new(target, list)),
                    vec![WireRef::input(&columns[0].kept_input)],
                );
                self.all_names.push(target.clone());
            }
        }
        self.stream_defs.streams.push(StreamDef {
            name: target.clone(),
            columns,
            keep,
            count_input,
            ended_input,
            producer: None,
        });
        Ok(self.stream_defs.streams.len() - 1)
    }

    /// The split of a segmented fold, as its program evaluates it per
    /// element (carried_folds.md §3.4.1): a `bool` constant, a function
    /// whose open parameters are names of the split's set, or the short
    /// form, an expression over those names.
    fn lower_split(
        &mut self,
        asm: &mut PolydatAssembler,
        split: &Expr,
        parts: &super::fold::FoldParts,
        refuse: &dyn Fn(String) -> String,
    ) -> Result<Split, String> {
        if let Expr::BoolLit(b, _) = split {
            return Ok(Split::Constant(*b));
        }
        let span = super::binding::expr_span(split);
        let elements = &parts.element_names;
        let one = elements.len() == 1;
        // The names of the split's set, and what each is.
        let record_base = parts.record_element.as_ref().map(|(base, _)| base.clone());
        let mut set: Vec<String> = Vec::new();
        set.extend(elements.iter().cloned());
        if let Some(base) = &record_base {
            set.push(base.clone());
        }
        for n in ["cur", "prev", "first", "acc", "n", "pos"] {
            set.push(n.to_string());
        }
        // The expression the split's body computes.
        let applied: Expr = match split {
            Expr::Ident(name, _) if !set.contains(name) => {
                let fun = self.split_function(asm, split, refuse)?;
                self.apply_split(&fun, &set, span, refuse)?
            }
            Expr::Call(c) if super::functions::has_hole(c) => {
                let fun = self.split_function(asm, split, refuse)?;
                self.apply_split(&fun, &set, span, refuse)?
            }
            other => other.clone(),
        };
        // A name the split reads that is none of its own is a `const`
        // of the scope, or a constant known at build; a per-cycle wire
        // would make the segments depend on when it was written
        // (carried_folds.md §3.7).
        let mut consts: Vec<(String, PortType)> = Vec::new();
        {
            let mut reads = BTreeSet::new();
            polydat_grammar::refs::collect_expr_refs(&applied, &mut reads);
            for r in reads {
                if set.contains(&r)
                    || self.known_const_expr(&r).is_some()
                    || self.has_known_module(&r)
                    || r == "true"
                    || r == "false"
                {
                    continue;
                }
                if !self.const_exprs.contains_key(&r) {
                    return Err(refuse(format!(
                        "its split reads `{r}`, which is neither a name of the split (the \
                         element's names, `cur`, `prev`, `first`, `acc`, `n`, `pos`) nor a \
                         constant; read a per-cycle value through a `const`, fixed at \
                         initialization (carried_folds.md §3.4.1, §3.7)"
                    )));
                }
                let ty = asm
                    .output_type(&r)
                    .or_else(|| asm.input_type(&r))
                    .unwrap_or(PortType::U64);
                consts.push((r, ty));
            }
        }
        let mut reads = BTreeSet::new();
        polydat_grammar::refs::collect_expr_refs(&applied, &mut reads);
        let reads_name = |n: &str| reads.contains(n);
        // The body's source.
        let types: Vec<PortType> = parts.element_types.clone();
        let mut src = String::from("input __split_tuple: u64\n");
        for (name, ty) in elements.iter().zip(&types) {
            src.push_str(&format!("extern {name}: {}\n", ty.to_keyword()));
        }
        let mut packs = super::fold::Packs {
            defs: Vec::new(),
            prefix: format!("__stream_pack_{}_", self.anon_counter),
        };
        self.anon_counter += 1;
        let mut statements: Vec<String> = Vec::new();
        // The element as a record: a record element's base, and for a
        // tuple clause `cur`, `prev` and `first` too.
        let member_names: Vec<String> = match &parts.record_element {
            Some((base, _)) => elements
                .iter()
                .map(|e| {
                    e.strip_prefix(&format!("{base}__"))
                        .unwrap_or(e)
                        .to_string()
                })
                .collect(),
            None => elements.clone(),
        };
        let element_record = (!one || parts.record_element.is_some()).then(|| {
            RecordType::new(
                member_names
                    .iter()
                    .zip(&types)
                    .map(|(m, t)| (m.clone(), Shape::Value(*t)))
                    .collect(),
            )
        });
        let leaf_names = |prefix: &str| -> Vec<String> {
            match &element_record {
                Some(_) => member_names
                    .iter()
                    .map(|m| format!("{prefix}__{m}"))
                    .collect(),
                None => vec![prefix.to_string()],
            }
        };
        let pack_into = |packs: &mut super::fold::Packs,
                         statements: &mut Vec<String>,
                         name: &str,
                         leaves: &[String]|
         -> Result<(), String> {
            if let Some(r) = &element_record {
                let expr = packs.build(r, leaves, &mut 0, refuse)?;
                statements.push(format!("{name} := {expr}"));
            }
            Ok(())
        };
        if let Some(base) = &record_base {
            pack_into(&mut packs, &mut statements, base, elements)?;
        }
        if reads_name("cur") {
            match &element_record {
                Some(_) => pack_into(&mut packs, &mut statements, "cur", elements)?,
                None => statements.push(format!("cur := {}", elements[0])),
            }
        }
        let side = |name: &str,
                    src: &mut String,
                    packs: &mut super::fold::Packs,
                    statements: &mut Vec<String>|
         -> Result<Option<Vec<String>>, String> {
            if !reads_name(name) {
                return Ok(None);
            }
            let leaves = leaf_names(name);
            for (leaf, ty) in leaves.iter().zip(&types) {
                src.push_str(&format!("extern {leaf}: {}\n", ty.to_keyword()));
            }
            if element_record.is_some() {
                pack_into(packs, statements, name, &leaves)?;
            }
            Ok(Some(leaves))
        };
        let prev = side("prev", &mut src, &mut packs, &mut statements)?;
        let first = side("first", &mut src, &mut packs, &mut statements)?;
        let acc = if reads_name("acc") {
            let leaves: Vec<String> = (0..parts.acc_types.len())
                .map(|j| format!("__split_acc_{j}"))
                .collect();
            for (leaf, ty) in leaves.iter().zip(&parts.acc_types) {
                src.push_str(&format!("extern {leaf}: {}\n", ty.to_keyword()));
            }
            match &parts.acc {
                Shape::Record(r) => {
                    let expr = packs.build(r, &leaves, &mut 0, refuse)?;
                    statements.push(format!("acc := {expr}"));
                }
                _ => statements.push(format!("acc := {}", leaves[0])),
            }
            Some(leaves)
        } else {
            None
        };
        let n = reads_name("n").then(|| {
            src.push_str("extern n: u64\n");
            "n".to_string()
        });
        let pos = reads_name("pos").then(|| {
            src.push_str("extern pos: u64\n");
            "pos".to_string()
        });
        for (name, ty) in &consts {
            src.push_str(&format!("extern {name}: {}\n", ty.to_keyword()));
        }
        for name in &reads {
            if let Some(expr) = self.known_const_expr(name) {
                src.push_str(&format!(
                    "const {name} := {}\n",
                    super::pprint::pp_expr(&expr)
                ));
            }
        }
        for def in &packs.defs {
            src.push_str(def);
        }
        for s in &statements {
            src.push_str(s);
            src.push('\n');
        }
        src.push_str(&format!(
            "__split := {}\n",
            super::pprint::pp_expr(&applied)
        ));
        let label = format!("split at {span}");
        let body = self
            .body_source_for(
                &src,
                &label,
                &format!("{label} ({})", self.anon_counter),
                super::compile::WarningSite {
                    site: self.wrap_site(),
                    at: format!("{span}, in the fold's split"),
                },
            )
            .map_err(|e| refuse(format!("its split: {e}")))?;
        self.anon_counter += 1;
        let interpreted = body
            .program_on(crate::Engine::Interpreter(crate::JitMode::Auto))
            .map_err(|e| refuse(format!("its split does not compile: {e}")))?;
        let out_type = interpreted
            .clone()
            .create_uninitialized()
            .output_type("__split");
        if out_type != Some(PortType::Bool) {
            return Err(refuse(format!(
                "its split answers {}, and a split answers a bool",
                out_type.map_or("no value".to_string(), |t| t.to_string())
            )));
        }
        Ok(Split::Program(Box::new(SplitProgram {
            label,
            body: Arc::new(body),
            interpreted,
            cur: elements.clone(),
            prev,
            first,
            acc,
            n,
            pos,
            output: "__split".into(),
            consts: consts.into_iter().map(|(n, _)| n).collect(),
        })))
    }

    /// The function a split names: a module or library node by name,
    /// or a partial application.
    fn split_function(
        &mut self,
        asm: &PolydatAssembler,
        split: &Expr,
        refuse: &dyn Fn(String) -> String,
    ) -> Result<super::functions::FnArg, String> {
        let declared = super::records::FnType {
            params: Vec::new(),
            variadic: false,
            result: Box::new(Shape::Value(PortType::Bool)),
        };
        self.fold_function_pub(asm, split, &declared, "split", refuse)
    }

    /// `fun` applied to the names of the split's set its open
    /// parameters are named by.
    fn apply_split(
        &self,
        fun: &super::functions::FnArg,
        set: &[String],
        span: Span,
        refuse: &dyn Fn(String) -> String,
    ) -> Result<Expr, String> {
        for open in &fun.open {
            if !set.contains(&open.name) {
                return Err(refuse(format!(
                    "its split `{}` leaves open `{}`, which is no name of the split; a split's \
                     open parameters are named by the element's names, `cur`, `prev`, `first`, \
                     `acc`, `n` or `pos`, and are filled by name (carried_folds.md §3.4.1)",
                    fun.text, open.name
                )));
            }
        }
        let values: Vec<Expr> = fun
            .open
            .iter()
            .map(|o| Expr::Ident(o.name.clone(), span))
            .collect();
        Ok(super::functions::apply_function(fun, &values, span))
    }
}

/// The record of type `ty` whose leaves are the inputs `inputs`, in leaf
/// order from `next`.
fn record_of_inputs(ty: &RecordType, inputs: &[String], next: &mut usize) -> RecordValue {
    let members = ty
        .members()
        .iter()
        .map(|(_, shape)| match shape {
            Shape::Record(inner) => MemberValue::Record(record_of_inputs(inner, inputs, next)),
            _ => {
                let wire = WireRef::input(&inputs[*next]);
                *next += 1;
                MemberValue::Wire(wire)
            }
        })
        .collect();
    RecordValue {
        ty: ty.clone(),
        members,
    }
}

/// `ty` with each leaf a list of its type: the record a product stream
/// of records is read as.
fn listed_record(ty: &RecordType) -> RecordType {
    RecordType::new(
        ty.members()
            .iter()
            .map(|(name, shape)| {
                let shape = match shape {
                    Shape::Record(inner) => Shape::Record(listed_record(inner)),
                    Shape::Value(t) => Shape::Value(list_of(*t).unwrap_or(*t)),
                    other => other.clone(),
                };
                (name.clone(), shape)
            })
            .collect(),
    )
}

/// The type a segmented fold of an accumulator of `ty` answers: the
/// list of `ty`.
pub(super) fn listed_value(ty: PortType) -> PortType {
    list_of(ty).unwrap_or(ty)
}

/// The record a segmented fold of a record accumulator answers.
pub(super) fn listed(ty: &RecordType) -> RecordType {
    listed_record(ty)
}

impl Compiler {
    /// A clause over a stream of records, `s in x`, as the zip of the
    /// stream's member columns, `(s__a, s__b) in (x.a, x.b)`, and the
    /// element's name with its members' element names; the source as it
    /// is for any other.
    pub(super) fn record_stream_clause(
        &self,
        source: crate::dsl::ast::ForSource,
        refuse: &dyn Fn(String) -> String,
    ) -> Result<RecordClause, String> {
        use crate::iteration::comprehension::ast::Comprehension;
        let crate::dsl::ast::ForSourceKind::Comprehension(Comprehension::Clause {
            name,
            source: src,
        }) = &source.kind
        else {
            return Ok((source, None));
        };
        let reads: Vec<String> = src.names_read().into_iter().collect();
        let [stream] = reads.as_slice() else {
            return Ok((source, None));
        };
        if src.to_text().as_deref() != Some(stream.as_str()) {
            return Ok((source, None));
        }
        let Some(s) = self.stream_named(stream) else {
            return Ok((source, None));
        };
        let def = &self.stream_defs.streams[s];
        if def.columns.len() == 1 && def.columns[0].member.is_empty() {
            return Ok((source, None));
        }
        let elements: Vec<String> = def
            .columns
            .iter()
            .map(|c| format!("{name}__{}", c.member.replace('.', "__")))
            .collect();
        let lists: Vec<String> = def
            .columns
            .iter()
            .map(|c| format!("{stream}.{}", c.member))
            .collect();
        let text = format!("({}) in ({})", elements.join(", "), lists.join(", "));
        let tree = crate::iteration::comprehension::spec::parse_comprehension_algebra(&text)
            .map_err(|e| refuse(format!("its source `{text}`: {e}")))?;
        let rewritten = crate::dsl::ast::ForSource::comprehension(tree, source.span)
            .ok_or_else(|| refuse(format!("its source `{text}` has no text form")))?;
        Ok((rewritten, Some((name.clone(), elements))))
    }

    /// A `fold`'s map (`skip` 0) or step (`skip` 1, its first open
    /// parameter the accumulator) written as a function, applied to the
    /// clause's element as a record, when the clause's element is one
    /// and the function takes it (carried_folds.md §3.4.1, §3.8): the
    /// short form of that call, which [`Self::short_form`] makes the
    /// function of the element. The element is a record over a stream of
    /// records (`for s in samples`), where a function of one open
    /// parameter takes `s`, by any name; and over a tuple clause, where
    /// one open parameter named `cur`, or of a record type, takes `cur`,
    /// the record of the clause's elements by their names. `None` for any
    /// other argument, which `fold` fills as it fills every function.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_element_call(
        &mut self,
        asm: &PolydatAssembler,
        expr: &Expr,
        skip: usize,
        names: &[String],
        record: Option<&(String, Vec<String>)>,
        role: &str,
        refuse: &dyn Fn(String) -> String,
    ) -> Result<Option<Expr>, String> {
        if record.is_none() && names.len() < 2 {
            return Ok(None);
        }
        let written_as_function = match expr {
            Expr::Ident(name, _) => {
                !names.contains(name)
                    && record.is_none_or(|(base, _)| base != name)
                    && name != "cur"
                    && (self.is_function(name)
                        || self.has_known_module(name)
                        || super::registry::lookup(name).is_some())
            }
            Expr::Call(c) => super::functions::has_hole(c),
            _ => false,
        };
        if !written_as_function {
            return Ok(None);
        }
        let declared = super::records::FnType {
            params: Vec::new(),
            variadic: false,
            result: Box::new(Shape::Value(PortType::Dyn)),
        };
        let fun = self.fold_function_pub(asm, expr, &declared, role, refuse)?;
        let [open] = &fun.open[skip.min(fun.open.len())..] else {
            return Ok(None);
        };
        if fun.open.len() != skip + 1 {
            return Ok(None);
        }
        let element = match record {
            Some((base, _)) => base.clone(),
            None if open.name == "cur" || matches!(open.shape, Shape::Record(_)) => "cur".into(),
            None => return Ok(None),
        };
        let span = super::binding::expr_span(expr);
        let mut values = Vec::new();
        if skip == 1 {
            values.push(Expr::Ident("acc".into(), span));
        }
        values.push(Expr::Ident(element, span));
        Ok(Some(super::functions::apply_function(&fun, &values, span)))
    }

    /// The function a short form of a `fold`'s function argument is
    /// (carried_folds.md §3.4.1, §3.8): an expression with no hole over
    /// the element names (and `acc`, for a step) is the module whose
    /// parameters are those names, defined here and named in its place.
    /// `None` for an argument that is a function as written.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn short_form(
        &mut self,
        asm: &PolydatAssembler,
        expr: &Expr,
        names: &[String],
        types: &[PortType],
        record: Option<&(String, Vec<String>)>,
        acc: Option<&Shape>,
        refuse: &dyn Fn(String) -> String,
    ) -> Result<Option<Expr>, String> {
        let mut set: Vec<String> = names.to_vec();
        if let Some((base, _)) = record {
            set.push(base.clone());
        }
        // `cur`, the arriving element under a fixed name, for a clause
        // whose element is a record: a record element, or the record of
        // a tuple clause's elements by their names (§3.4.1).
        let has_cur = (record.is_some() || names.len() > 1) && !names.iter().any(|n| n == "cur");
        if has_cur {
            set.push("cur".into());
        }
        if acc.is_some() {
            set.push("acc".into());
        }
        let mut reads = BTreeSet::new();
        polydat_grammar::refs::collect_expr_refs(expr, &mut reads);
        let reads_set = reads.iter().any(|r| set.contains(r));
        let short = match expr {
            Expr::Ident(n, _) => set.contains(n),
            Expr::Call(c) => !super::functions::has_hole(c) && reads_set,
            Expr::Hole { .. } => false,
            _ => reads_set,
        };
        if !short {
            return Ok(None);
        }
        // The other names it reads are this scope's wires, which the
        // function takes as filled arguments, so a fold lifts them as it
        // lifts any (a carry's, only constants).
        let mut extras: Vec<(String, PortType)> = Vec::new();
        for r in &reads {
            if set.contains(r)
                || self.known_const_expr(r).is_some()
                || self.has_known_module(r)
                || r == "true"
                || r == "false"
            {
                continue;
            }
            match asm.output_type(r).or_else(|| asm.input_type(r)) {
                Some(ty) => extras.push((r.clone(), ty)),
                None => {
                    return Err(refuse(format!(
                        "its function `{}` reads `{r}`, which is neither one of the tuple's \
                         elements ({}) nor a wire of this scope; a function written as an \
                         expression reads the elements by name (carried_folds.md §3.8)",
                        super::pprint::pp_expr(expr),
                        names.join(", ")
                    )));
                }
            }
        }
        let span = super::binding::expr_span(expr);
        let n = self.anon_counter;
        self.anon_counter += 1;
        let fname = format!("__fold_fn_{n}");
        let mut packs = super::fold::Packs {
            defs: Vec::new(),
            prefix: format!("__stream_pack_{}_", self.anon_counter),
        };
        self.anon_counter += 1;
        let mut prelude = String::new();
        if let Some((base, elements)) = record {
            let members: Vec<(String, Shape)> = elements
                .iter()
                .zip(types)
                .map(|(e, t)| {
                    (
                        e.strip_prefix(&format!("{base}__"))
                            .unwrap_or(e)
                            .to_string(),
                        Shape::Value(*t),
                    )
                })
                .collect();
            let ty = RecordType::new(members);
            let packed = packs.build(&ty, elements, &mut 0, refuse)?;
            prelude.push_str(&format!("    {base} := {packed}\n"));
            if has_cur && reads.contains("cur") {
                prelude.push_str(&format!("    cur := {packed}\n"));
            }
        } else if has_cur && reads.contains("cur") {
            let ty = RecordType::new(
                names
                    .iter()
                    .zip(types)
                    .map(|(n, t)| (n.clone(), Shape::Value(*t)))
                    .collect(),
            );
            let packed = packs.build(&ty, names, &mut 0, refuse)?;
            prelude.push_str(&format!("    cur := {packed}\n"));
        }
        let mut params: Vec<String> = Vec::new();
        if let Some(acc) = acc {
            params.push(format!("acc: {}", acc.text()));
        }
        for (name, ty) in names.iter().zip(types) {
            params.push(format!("{name}: {}", ty.to_keyword()));
        }
        for (name, ty) in &extras {
            params.push(format!("{name}: {}", ty.to_keyword()));
        }
        let text = super::pprint::pp_expr(expr);
        let result = match acc {
            Some(acc) => acc.text(),
            None => {
                let mut probe = String::from("input cycle: u64\n");
                for (name, ty) in names
                    .iter()
                    .zip(types)
                    .chain(extras.iter().map(|(n, t)| (n, t)))
                {
                    probe.push_str(&format!("extern {name}: {}\n", ty.to_keyword()));
                }
                for def in &packs.defs {
                    probe.push_str(def);
                }
                probe.push_str(&prelude);
                probe.push_str(&format!("__probe := {text}\n"));
                self.probe_source_type(&probe, span)
                    .map_err(|e| refuse(format!("its function `{text}`: {e}")))?
                    .to_keyword()
                    .to_string()
            }
        };
        let mut src = String::new();
        for def in &packs.defs {
            src.push_str(def);
        }
        src.push_str(&format!(
            "{fname}({}) -> (__fold_fn_r: {result}) := {{\n{prelude}    __fold_fn_r := {text}\n}}\n",
            params.join(", ")
        ));
        let file = super::lexer::lex(&src)
            .and_then(super::parser::parse)
            .map_err(|e| refuse(format!("its function `{text}`: {e}")))?;
        self.register_local_modules(&file)
            .map_err(|e| refuse(format!("its function `{text}`: {e}")))?;
        if extras.is_empty() {
            return Ok(Some(Expr::Ident(fname, span)));
        }
        // A partial application: a hole for each open parameter, by
        // name, and each scope wire filled.
        let mut args: Vec<Arg> = Vec::new();
        if acc.is_some() {
            args.push(Arg::Named("acc".into(), Expr::Hole { alias: None, span }));
        }
        for name in names {
            args.push(Arg::Named(name.clone(), Expr::Hole { alias: None, span }));
        }
        for (name, _) in &extras {
            args.push(Arg::Named(name.clone(), Expr::Ident(name.clone(), span)));
        }
        Ok(Some(Expr::Call(CallExpr {
            func: fname,
            args,
            span,
        })))
    }
}
