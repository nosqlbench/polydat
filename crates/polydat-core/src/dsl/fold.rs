// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Lowering `fold` over a comprehension (comprehension_forms.md §9.5.5).
//!
//! `fold(source, step, init)` and `fold(source, step, init, map: f)`
//! fold a comprehension's tuples into an accumulator: `acc := step(acc,
//! tuple…)`, or `acc := step(acc, f(tuple…))`, per tuple in the
//! comprehension's order, starting at `init`. The source is a `for`
//! expression or the name of a producer; the step and the map are
//! functions as a module's function parameter takes them
//! (module_system.md §8); the accumulator is a value or a record.
//!
//! The lowering builds the per-tuple body as a body program, through the
//! carrier a `for` body and a tile's projection body use
//! ([`BodySource`](super::traversal::BodySource)), and the node that
//! runs it ([`FoldNode`](crate::library::fold::FoldNode)). The body's
//! inputs are the tuple's elements, the accumulator's members, and the
//! wires of this scope that the functions' filled arguments read; its
//! outputs are the new accumulator's members.

use std::collections::BTreeSet;

use crate::ast::PortType;
use crate::compile::assembly::{PolydatAssembler, WireRef};
use crate::dsl::ast::{Arg, CallExpr, Expr, ForSource};

use super::call_args::Param;
use super::compile::Compiler;
use super::functions::{FnArg, apply_function, has_hole};
use super::records::{FnType, MemberValue, RecordType, RecordValue, Shape};

/// `fold`'s parameters, as a call's arguments are matched to them: the
/// source, the step and the starting accumulator, then the optional map.
pub(super) fn fold_params() -> Vec<Param<'static>> {
    let param = |name, required| Param {
        name,
        required,
        default: None,
    };
    vec![
        param("source", true),
        param("step", true),
        param("init", true),
        param("map", false),
    ]
}

/// A record type as the body's pack modules build it: the module that
/// answers it from its members, and the record types nested in it.
struct Packs {
    /// The pack modules' definitions, as source text.
    defs: Vec<String>,
}

impl Packs {
    /// The expression that builds a record of type `ty` in the body from
    /// the body inputs `leaves` (in `ty`'s leaf order, from `next`),
    /// defining the pack modules it needs. A record of one member has no
    /// pack: a module of one output answers that output, not a record.
    fn build(
        &mut self,
        ty: &RecordType,
        leaves: &[String],
        next: &mut usize,
        refuse: &dyn Fn(String) -> String,
    ) -> Result<String, String> {
        if ty.members().len() < 2 {
            return Err(refuse(format!(
                "its accumulator holds the record {}, of one member, which a fold does not \
                 carry; make the accumulator that member's value, or a record of two members \
                 or more",
                ty.to_text()
            )));
        }
        let mut args = Vec::new();
        for (name, shape) in ty.members() {
            let value = match shape {
                Shape::Record(inner) => self.build(inner, leaves, next, refuse)?,
                _ => {
                    let leaf = leaves[*next].clone();
                    *next += 1;
                    leaf
                }
            };
            args.push(format!("{name}: {value}"));
        }
        let pack = format!("__fold_pack_{}", self.defs.len());
        let signature: Vec<String> = ty
            .members()
            .iter()
            .map(|(n, s)| format!("{n}: {}", s.text()))
            .collect();
        let body: Vec<String> = ty
            .members()
            .iter()
            .map(|(n, _)| format!("    {n} := {n}\n"))
            .collect();
        self.defs.push(format!(
            "{pack}({sig}) -> ({sig}) := {{\n{}}}\n",
            body.concat(),
            sig = signature.join(", ")
        ));
        Ok(format!("{pack}({})", args.join(", ")))
    }
}

/// The record a node's outputs are, from `first` on, as a value of type
/// `ty`: each member that is one value the next output, in leaf order.
fn record_of_ports(node: &str, ty: &RecordType, next: &mut usize) -> RecordValue {
    let members = ty
        .members()
        .iter()
        .map(|(_, shape)| match shape {
            Shape::Record(inner) => MemberValue::Record(record_of_ports(node, inner, next)),
            _ => {
                let port = *next;
                *next += 1;
                MemberValue::Wire(WireRef::node_port(node, port))
            }
        })
        .collect();
    RecordValue {
        ty: ty.clone(),
        members,
    }
}

impl Compiler {
    /// Whether `call` is a `fold`: the name, where no module of this
    /// compile takes it.
    pub(super) fn is_fold(&self, call: &CallExpr) -> bool {
        call.func == "fold" && !self.has_known_module("fold")
    }

    /// The record a `fold` answers, when its accumulator is one: the
    /// type of its starting accumulator, which the step's result is
    /// (comprehension_forms.md §9.5.5).
    pub(super) fn fold_record_type(&self, call: &CallExpr) -> Option<RecordType> {
        let matched = super::call_args::match_args(
            "fold",
            call.span,
            &fold_params(),
            false,
            false,
            &call.args,
        )
        .ok()?;
        self.record_type_of(matched[2]?)
    }

    /// The type a `fold` of one value answers, for type inference: the
    /// result its step declares, when that is a module of a typed
    /// output, and its starting accumulator's otherwise.
    pub(super) fn fold_value_type(&self, call: &CallExpr, asm: &PolydatAssembler) -> PortType {
        let Ok(matched) = super::call_args::match_args(
            "fold",
            call.span,
            &fold_params(),
            false,
            false,
            &call.args,
        ) else {
            return PortType::U64;
        };
        let step = matched[1].and_then(|e| match e {
            Expr::Ident(name, _) => Some(name.as_str()),
            Expr::Call(c) => Some(c.func.as_str()),
            _ => None,
        });
        if let Some(t) = step.and_then(|s| self.module_output_type(s)) {
            return t;
        }
        match matched[2] {
            Some(init) => super::binding::infer_expr_type(init, asm, self),
            None => PortType::U64,
        }
    }

    /// The function a `fold` argument is (module_system.md §8): a
    /// function parameter of an enclosing inlining by name, a module or
    /// library node by name, or a partial application, its open
    /// parameters typed by `declared` where its callee does not type
    /// them, and a variadic node `declared`'s function of its fixed
    /// parameters. `role` names the argument in a refusal.
    fn fold_function(
        &mut self,
        asm: &PolydatAssembler,
        expr: &Expr,
        declared: &FnType,
        role: &str,
        refuse: &dyn Fn(String) -> String,
    ) -> Result<FnArg, String> {
        let span = super::binding::expr_span(expr);
        match expr {
            Expr::Ident(name, _) if self.is_function(name) => {
                let bound = self.functions[name].fun.clone();
                self.fixed_shape(asm, declared, bound)
            }
            Expr::Ident(name, _) => match self.function_by_name(name, span) {
                Some(Expr::Call(call)) => self.partial_application(asm, declared, &call),
                _ => Err(refuse(format!(
                    "its {role} `{name}` is neither a module nor a library node; the {role} is \
                     a function: a module or a library node by name, or a partial application \
                     with a hole `_` for each open parameter"
                ))),
            },
            Expr::Call(call) if has_hole(call) => self.partial_application(asm, declared, call),
            other => Err(refuse(format!(
                "its {role} `{}` is a value, not a function; pass a module or a library node by \
                 name, or a partial application with a hole `_` for each open parameter",
                super::pprint::pp_expr(other)
            ))),
        }
    }

    /// Check what a `fold` passes its function `fun`, the argument
    /// `expr` in the role `role` (`map` or `step`), against the types of
    /// the parameters it fills (module_system.md §8): `values`, each as a
    /// refusal names it and of its type, fill the open parameters in
    /// order, and the last `names.len()` of them, the tuple's elements,
    /// fill them by name where every element names one, as the body
    /// passes them. A function parameter of an enclosing inlining is
    /// checked against its declared type, so the refusal names the
    /// parameter; a module, or a function parameter declared
    /// `fn(...)` that is bound to one, against the module's parameter
    /// types. A library node's parameter is left to its call in the
    /// body, which converts what it can.
    fn check_fold_arguments(
        &self,
        expr: &Expr,
        fun: &FnArg,
        role: &str,
        values: &[(String, Shape)],
        names: &[String],
        refuse: &dyn Fn(String) -> String,
    ) -> Result<(), String> {
        let bound = match expr {
            Expr::Ident(name, _) if self.is_function(name) => Some(&self.functions[name]),
            _ => None,
        };
        let declared = bound.filter(|b| !b.ty.variadic).map(|b| &b.ty);
        if declared.is_none() && !self.has_known_module(&fun.callee) {
            return Ok(());
        }
        if fun.open.len() != values.len() {
            return Ok(());
        }
        let skip = values.len() - names.len();
        let tail = &fun.open[skip..];
        let by_name = names.iter().all(|n| tail.iter().any(|o| o.name == *n));
        for (k, open) in fun.open.iter().enumerate() {
            let value = if k < skip || !by_name {
                &values[k]
            } else {
                let j = names
                    .iter()
                    .position(|n| *n == open.name)
                    .expect("every element names an open parameter");
                &values[skip + j]
            };
            let want = declared
                .and_then(|d| d.params.get(k))
                .unwrap_or(&open.shape);
            if matches!(want, Shape::Value(PortType::Dyn))
                || matches!(value.1, Shape::Value(PortType::Dyn))
                || value.1.reaches(want)
            {
                continue;
            }
            let whose = match bound {
                Some(b) => format!(
                    "its {role}: `{}` is the function parameter {} of `{}`, passed `{}`, and",
                    b.param,
                    b.ty.to_text(),
                    b.module,
                    fun.text
                ),
                None => format!("its {role} `{}`:", fun.text),
            };
            return Err(refuse(format!(
                "{whose} its parameter `{}` takes {}, {}, which does not reach {}",
                open.name,
                value.0,
                value.1.described(),
                want.text()
            )));
        }
        Ok(())
    }

    /// `call` with each filled argument of a value that this scope
    /// computes evaluated here, onto a wire the body reads
    /// (module_system.md §8: a function's filled arguments are evaluated
    /// in the scope that writes them). A literal, and an expression of
    /// constants known when the program is built, stays in the call,
    /// its constants declared in the body as themselves (`consts`), so
    /// a constant parameter the argument reaches takes it. An argument a
    /// function parameter of the callee takes is a function, whose own
    /// filled arguments are treated the same way.
    pub(super) fn lift_arguments(
        &mut self,
        asm: &mut PolydatAssembler,
        call: &CallExpr,
        consts: &mut Vec<(String, String)>,
        cascade: &mut Vec<(String, PortType)>,
        refuse: &dyn Fn(String) -> String,
    ) -> Result<CallExpr, String> {
        let functions = self.function_positions(call);
        let mut call = call.clone();
        for (i, arg) in call.args.iter_mut().enumerate() {
            let inner = match arg {
                Arg::Positional(e) | Arg::Named(_, e) => e,
            };
            if matches!(inner, Expr::Hole { .. }) {
                continue;
            }
            if functions.contains(&i) {
                let resolved = self.resolve_functions(asm, inner)?;
                if let Expr::Call(c) = &resolved {
                    *inner = Expr::Call(self.lift_arguments(asm, c, consts, cascade, refuse)?);
                } else {
                    *inner = resolved;
                }
                continue;
            }
            let mut reads = BTreeSet::new();
            super::refs::collect_expr_refs(inner, &mut reads);
            let known: Option<Vec<(String, String)>> = reads
                .iter()
                .map(|r| {
                    self.known_const_expr(r)
                        .map(|e| (r.clone(), super::pprint::pp_expr(&e)))
                })
                .collect();
            if let Some(known) = known
                && !matches!(inner, Expr::Call(c) if self.is_function(&c.func))
            {
                for (name, text) in known {
                    if !consts.iter().any(|(n, _)| *n == name) {
                        consts.push((name, text));
                    }
                }
                continue;
            }
            if let Some(ty) = self.record_type_of(inner) {
                return Err(refuse(format!(
                    "the argument `{}` of `{}` is a record {}, and a fold's functions take a \
                     record of this scope member by member; pass each member it reads",
                    super::pprint::pp_expr(inner),
                    call.func,
                    ty.to_text()
                )));
            }
            let wire = format!("__fold_arg_{}", self.anon_counter);
            self.anon_counter += 1;
            self.compile_binding(asm, std::slice::from_ref(&wire), inner)?;
            let ty = asm.output_type(&wire).unwrap_or(PortType::U64);
            cascade.push((wire.clone(), ty));
            *inner = Expr::Ident(wire, super::binding::expr_span(inner));
        }
        Ok(call)
    }

    /// Lower `fold(…)` (comprehension_forms.md §9.5.5) to its node,
    /// bound to `targets`: one target binds its answer, a value or a
    /// record, and several destructure a record by position.
    ///
    /// Refused, each naming the fold: a source that is no comprehension,
    /// a comprehension with no finite tuple set, a step or map that is
    /// no function or whose open parameters the tuple does not fill, a
    /// step or map with a hole on a node's constant, which the fold
    /// would fill with a value of each tuple, a starting accumulator
    /// that does not reach the step's result, and an accumulator record
    /// of one member.
    pub(super) fn compile_fold(
        &mut self,
        asm: &mut PolydatAssembler,
        targets: &[String],
        call: &CallExpr,
    ) -> Result<(), String> {
        let span = call.span;
        let refuse = |what: String| {
            format!(
                "line {}, col {}: `fold`: {what} (comprehension_forms.md §9.5.5)",
                span.line, span.col
            )
        };
        let matched =
            super::call_args::match_args("fold", span, &fold_params(), false, false, &call.args)?;
        let (source_expr, step_expr, init) = (
            matched[0].expect("a required parameter is matched"),
            matched[1].expect("a required parameter is matched"),
            matched[2].expect("a required parameter is matched"),
        );
        let map_expr = matched[3];

        // The source: a comprehension, or the producer a name binds.
        let source: ForSource = match source_expr {
            Expr::For(source) => (**source).clone(),
            Expr::Ident(name, at) if self.producers_seen.iter().any(|p| p.name == *name) => {
                ForSource::producer(name.clone(), *at)
            }
            other => {
                return Err(refuse(format!(
                    "its source `{}` is no comprehension; write a `for` expression \
                     (`for i in 0..{{n}}`) or the name of a producer",
                    super::pprint::pp_expr(other)
                )));
            }
        };
        let (comprehension, warnings) = super::traversal::resolve_source_with(
            &source,
            &self.producers_seen,
            self.validation_mode(),
            &self.source_scope(),
        )?;
        self.pending_events
            .extend(super::traversal::warning_events(&source, &warnings));
        let type_of =
            |asm: &PolydatAssembler, n: &str| asm.output_type(n).or_else(|| asm.input_type(n));
        let statement = format!("fold(for {}, …)", source.to_text());
        self.check_source_projections(&statement, span, comprehension.tree(), &|n| {
            type_of(asm, n).is_some()
        })?;
        let unresolved = crate::iteration::comprehension::unresolved_names(
            comprehension.tree(),
            crate::iteration::comprehension::Surface::Traversal(&|n| type_of(asm, n).is_some()),
        );
        let warning = self.check_statement_names(&statement, span, unresolved)?;
        self.pending_events.extend(warning);
        fold_bounded(comprehension.tree(), &source.to_text(), &refuse)?;
        let elements = {
            let lookup = |n: &str| type_of(asm, n);
            let mut probe = |expr: &str| self.probe_element_type_in(expr, &lookup);
            let reference = |n: &str| lookup(n).and_then(super::traversal::reference_element);
            super::traversal::element_types(comprehension.tree(), &mut probe, &reference)
                .map_err(|e| refuse(format!("its source `for {}`: {e}", source.to_text())))?
        };
        let names: Vec<String> = elements.iter().map(|(n, _)| n.clone()).collect();
        let listed = names
            .iter()
            .map(|n| format!("`{n}`"))
            .collect::<Vec<_>>()
            .join(", ");
        let element_shapes: Vec<Shape> = elements.iter().map(|(_, t)| Shape::Value(*t)).collect();

        // The map, when there is one, takes the tuple; the step takes
        // the accumulator and what the map answers, or the tuple.
        let map = match map_expr {
            Some(expr) => {
                let declared = FnType {
                    params: element_shapes.clone(),
                    variadic: false,
                    result: Box::new(Shape::Value(PortType::Dyn)),
                };
                let fun = self.fold_function(asm, expr, &declared, "map", &refuse)?;
                if fun.open.len() != names.len() {
                    return Err(refuse(format!(
                        "its map `{}` has {} open parameter{}, and the source's tuples have {} \
                         element{} ({listed}); the map takes the tuple's elements, one per open \
                         parameter",
                        fun.text,
                        fun.open.len(),
                        if fun.open.len() == 1 { "" } else { "s" },
                        names.len(),
                        if names.len() == 1 { "" } else { "s" },
                    )));
                }
                Some(fun)
            }
            None => None,
        };
        self.resolve_called_module(init)?;
        let start = match self.record_type_of(init) {
            Some(r) => Shape::Record(r),
            None => Shape::Value(super::binding::infer_expr_type(init, asm, self)),
        };
        let taken: Vec<Shape> = match &map {
            Some(m) => vec![m.result.clone()],
            None => element_shapes.clone(),
        };
        let declared = FnType {
            params: std::iter::once(start.clone())
                .chain(taken.iter().cloned())
                .collect(),
            variadic: false,
            result: Box::new(start.clone()),
        };
        let step = self.fold_function(asm, step_expr, &declared, "step", &refuse)?;
        if step.open.len() != 1 + taken.len() {
            let takes = match &map {
                Some(_) => "the accumulator and what the map answers".to_string(),
                None => format!(
                    "the accumulator and the tuple's {} element{} ({listed})",
                    names.len(),
                    if names.len() == 1 { "" } else { "s" }
                ),
            };
            return Err(refuse(format!(
                "its step `{}` has {} open parameter{}, and it takes {takes}, one per open \
                 parameter in the order the holes are written",
                step.text,
                step.open.len(),
                if step.open.len() == 1 { "" } else { "s" },
            )));
        }
        // A hole on a node's constant takes a value fixed for the
        // kernel's life, and the fold fills each open parameter with a
        // value of each tuple.
        for (role, fun, skip) in map
            .iter()
            .map(|m| ("map", m, 0))
            .chain(std::iter::once(("step", &step, 1)))
        {
            let tail = &fun.open[skip.min(fun.open.len())..];
            let by_name = names.iter().all(|n| tail.iter().any(|o| o.name == *n));
            for (k, open) in fun.open.iter().enumerate() {
                let Some(constant) = &open.constant else {
                    continue;
                };
                let filler = if k < skip {
                    "the accumulator".to_string()
                } else if role == "step" && map.is_some() {
                    "what the map answers".to_string()
                } else if by_name {
                    format!("the element `{}`", open.name)
                } else {
                    format!("the element `{}`", names[k - skip])
                };
                return Err(refuse(format!(
                    "{}: {constant} takes a value fixed for the kernel's life; its {role} `{}` \
                     leaves it open, and the fold fills it with {filler}, which changes every \
                     tuple",
                    fun.callee, fun.text
                )));
            }
        }
        // The accumulator is what the step answers, which it takes back.
        let acc = step.result.clone();
        if let Shape::Value(PortType::Dyn) = acc {
            return Err(refuse(format!(
                "its step `{}` answers no one type, and the accumulator is of the type the step \
                 answers",
                step.text
            )));
        }
        if !(acc.reaches(&step.open[0].shape)
            || matches!(step.open[0].shape, Shape::Value(PortType::Dyn)))
        {
            return Err(refuse(format!(
                "its step `{}` answers {}, and its first open parameter `{}`, the accumulator, \
                 takes {}; a step takes back what it answers",
                step.text,
                acc.described(),
                step.open[0].name,
                step.open[0].shape.described()
            )));
        }
        let init_reaches = match (&acc, &start) {
            (Shape::Record(a), Shape::Record(s)) => a == s,
            (Shape::Value(t), Shape::Value(given)) => match super::literal::SlotLiteral::of(init) {
                Some(literal) => literal.value_as(*t).is_ok(),
                None => super::family::widens(*given, *t),
            },
            _ => false,
        };
        if !init_reaches {
            return Err(refuse(format!(
                "its starting accumulator `{}` is {}, and its step `{}` answers {}; the start is \
                 a value of the type the step answers",
                super::pprint::pp_expr(init),
                start.described(),
                step.text,
                acc.described()
            )));
        }

        // What the map and the step are passed, each checked against the
        // type of the parameter it fills where that is the program's to
        // say: a function parameter's declared type, or a module's
        // parameter, so the refusal names the function the program
        // passed and not the body the fold compiles.
        let tuple: Vec<(String, Shape)> = names
            .iter()
            .zip(&element_shapes)
            .map(|(n, s)| (format!("the element `{n}`"), s.clone()))
            .collect();
        if let (Some(expr), Some(m)) = (map_expr, &map) {
            self.check_fold_arguments(expr, m, "map", &tuple, &names, &refuse)?;
        }
        let step_takes: Vec<(String, Shape)> =
            std::iter::once(("the accumulator".into(), acc.clone()))
                .chain(match &map {
                    Some(m) => vec![("what the map answers".to_string(), m.result.clone())],
                    None => tuple.clone(),
                })
                .collect();
        let step_names: Vec<String> = match &map {
            Some(_) => Vec::new(),
            None => names.clone(),
        };
        self.check_fold_arguments(step_expr, &step, "step", &step_takes, &step_names, &refuse)?;

        // The tuple fills the open parameters by name when every element
        // is named by one, by position otherwise.
        let fill = |fun: &FnArg, skip: usize| -> Vec<Expr> {
            let open = &fun.open[skip..];
            let by_name = names.iter().all(|n| open.iter().any(|o| o.name == *n));
            if by_name {
                open.iter()
                    .map(|o| Expr::Ident(o.name.clone(), span))
                    .collect()
            } else {
                names.iter().map(|n| Expr::Ident(n.clone(), span)).collect()
            }
        };

        // The body.
        let mut consts: Vec<(String, String)> = Vec::new();
        let mut cascade: Vec<(String, PortType)> = Vec::new();
        let call_of = |fun: &FnArg| CallExpr {
            func: fun.callee.clone(),
            args: fun.args.clone(),
            span,
        };
        let map_call = match &map {
            Some(m) => {
                Some(self.lift_arguments(asm, &call_of(m), &mut consts, &mut cascade, &refuse)?)
            }
            None => None,
        };
        let step_call =
            self.lift_arguments(asm, &call_of(&step), &mut consts, &mut cascade, &refuse)?;
        let with_args = |fun: &FnArg, call: CallExpr| FnArg {
            args: call.args,
            ..fun.clone()
        };
        let acc_leaves: Vec<(String, PortType)> = match &acc {
            Shape::Record(r) => r.leaves(),
            Shape::Value(t) => vec![(String::new(), *t)],
            _ => Vec::new(),
        };
        let acc_inputs: Vec<String> = (0..acc_leaves.len())
            .map(|k| format!("__fold_in_{k}"))
            .collect();
        let acc_outputs: Vec<String> = (0..acc_leaves.len())
            .map(|k| format!("__fold_out_{k}"))
            .collect();
        let mut packs = Packs { defs: Vec::new() };
        let acc_expr = match &acc {
            Shape::Record(r) => packs.build(r, &acc_inputs, &mut 0, &refuse)?,
            _ => acc_inputs[0].clone(),
        };
        let mut statements: Vec<String> = Vec::new();
        statements.push(format!("__fold_acc := {acc_expr}"));
        let x_values: Vec<Expr> = match (&map, map_call) {
            (Some(m), Some(c)) => {
                let fun = with_args(m, c);
                let applied = apply_function(&fun, &fill(&fun, 0), span);
                statements.push(format!("__fold_x := {}", super::pprint::pp_expr(&applied)));
                vec![Expr::Ident("__fold_x".into(), span)]
            }
            _ => {
                let fun = with_args(&step, step_call.clone());
                fill(&fun, 1)
            }
        };
        let step_fun = with_args(&step, step_call);
        let values: Vec<Expr> = std::iter::once(Expr::Ident("__fold_acc".into(), span))
            .chain(x_values)
            .collect();
        let applied = apply_function(&step_fun, &values, span);
        let applied = match (&step_fun.result, &acc) {
            (Shape::Value(given), Shape::Value(want)) if given != want => {
                Expr::Cast(Box::new(applied), *want, span)
            }
            _ => applied,
        };
        statements.push(format!(
            "__fold_next := {}",
            super::pprint::pp_expr(&applied)
        ));
        for (k, (path, _)) in acc_leaves.iter().enumerate() {
            let read = if path.is_empty() {
                "__fold_next".to_string()
            } else {
                format!("__fold_next.{}", path.replace("__", "."))
            };
            statements.push(format!("{} := {read}", acc_outputs[k]));
        }
        let mut src = String::from("input __fold_tuple: u64\n");
        for (name, ty) in &elements {
            src.push_str(&format!("extern {name}: {}\n", ty.to_keyword()));
        }
        for (name, (_, ty)) in acc_inputs.iter().zip(&acc_leaves) {
            src.push_str(&format!("extern {name}: {}\n", ty.to_keyword()));
        }
        for (name, ty) in &cascade {
            src.push_str(&format!("extern {name}: {}\n", ty.to_keyword()));
        }
        for (name, text) in &consts {
            src.push_str(&format!("const {name} := {text}\n"));
        }
        for def in &packs.defs {
            src.push_str(def);
        }
        for s in &statements {
            src.push_str(s);
            src.push('\n');
        }
        let label = format!("fold at line {}, col {}", span.line, span.col);
        let body = self
            .body_source_for(&src, &label, &format!("{label} ({})", self.anon_counter))
            .map_err(|e| refuse(format!("its body: {e}")))?;
        let interpreted = body
            .program_on(crate::Engine::Interpreter(crate::JitMode::Auto))
            .map_err(|e| refuse(format!("its body does not compile: {e}")))?;

        // The node's inputs: the starting accumulator's members, the
        // names the comprehension reads, the wires the body reads.
        let mut wires: Vec<WireRef> = Vec::new();
        let mut wire_types: Vec<PortType> = Vec::new();
        match &acc {
            Shape::Record(_) => {
                let start = self.compile_record(asm, init)?;
                for (_, wire, ty) in start.leaves() {
                    wires.push(wire);
                    wire_types.push(ty);
                }
            }
            Shape::Value(t) => {
                let wire = match super::literal::SlotLiteral::of(init) {
                    Some(literal) => self.literal_wire(asm, literal, *t, span)?,
                    None => self.compile_binop_operand(asm, init)?,
                };
                wires.push(wire);
                wire_types.push(*t);
            }
            _ => {}
        }
        let wire_of = |compiler: &Compiler, name: &str| {
            if compiler.input_names.iter().any(|n| n == name) {
                WireRef::input(name)
            } else {
                WireRef::node(name)
            }
        };
        let mut reads: Vec<(String, PortType)> = Vec::new();
        for read in crate::iteration::comprehension::outer_reads(comprehension.tree()) {
            if read.bare || reads.iter().any(|(n, _)| *n == read.name) {
                continue;
            }
            if let Some(ty) = type_of(asm, &read.name) {
                wires.push(wire_of(self, &read.name));
                wire_types.push(ty);
                reads.push((read.name, ty));
            }
        }
        for (name, ty) in &cascade {
            wires.push(WireRef::node(name));
            wire_types.push(*ty);
        }
        let identity = format!("fold(for {})\n{src}", source.to_text());
        let written: Vec<String> = names.iter().chain(&acc_inputs).cloned().collect();
        let init_per_tuple = interpreted
            .clone()
            .as_interpreter()
            .is_none_or(|p| crate::library::fold::FoldProgram::init_reads_tuple(&p, &written));
        let program = std::sync::Arc::new(crate::library::fold::FoldProgram {
            label,
            comprehension,
            elements: names.clone(),
            element_types: elements.iter().map(|(_, t)| *t).collect(),
            acc_inputs,
            acc_outputs: acc_outputs.clone(),
            acc_types: acc_leaves.iter().map(|(_, t)| *t).collect(),
            reads,
            cascade: cascade.iter().map(|(n, _)| n.clone()).collect(),
            init_per_tuple,
            body: std::sync::Arc::new(body),
            interpreted,
            programs: std::sync::Mutex::new(std::collections::HashMap::new()),
            rounds: std::sync::Mutex::new(std::collections::HashMap::new()),
        });
        let out_names: Vec<String> = acc_leaves
            .iter()
            .map(|(path, _)| {
                if path.is_empty() {
                    "acc".to_string()
                } else {
                    path.clone()
                }
            })
            .collect();
        let node = crate::library::fold::FoldNode::new(program, &wire_types, &out_names, identity);
        match &acc {
            Shape::Record(r) => {
                let anon = self.anon_name();
                asm.add_node(&anon, Box::new(node), wires);
                let value = record_of_ports(&anon, r, &mut 0);
                if let [target] = targets {
                    self.bind_record(asm, target, &value)
                } else {
                    self.destructure_record(asm, targets, &value, "fold", span)
                }
            }
            _ => {
                if targets.len() != 1 {
                    return Err(refuse(format!(
                        "its accumulator is one value, {}, and {} targets bind it",
                        acc.described(),
                        targets.len()
                    )));
                }
                asm.add_node(&targets[0], Box::new(node), wires);
                self.all_names.push(targets[0].clone());
                Ok(())
            }
        }
    }
}

/// Refuse a fold's comprehension with no finite tuple set
/// (comprehension_forms.md §9.5.5): a fold visits every tuple, so its
/// source is bounded, as a tile's projection is.
fn fold_bounded(
    c: &crate::iteration::comprehension::Comprehension,
    text: &str,
    refuse: &dyn Fn(String) -> String,
) -> Result<(), String> {
    use crate::iteration::comprehension::cardinality::CardinalityClass as C;
    match c.metadata().cardinality {
        C::Bounded(_) | C::BoundedAtMost(_) | C::Unbounded => Ok(()),
        C::Continuous { .. } | C::ContinuousAtMost { .. } | C::Hybrid(_) => Err(refuse(format!(
            "its source `for {text}` ranges over a continuous source, which has no finite tuple \
             set; add `order <strategy>/<count>` (halton, sobol, lhs, or shuffle) to sample that \
             many points"
        ))),
    }
}
