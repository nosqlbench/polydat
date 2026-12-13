// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Function parameters and partial application (module_system.md §8),
//! resolved at build.
//!
//! A module parameter of a function type, `f: fn(f64) -> f64`, takes a
//! function when the program is built: a formal module or a library node
//! by name, or a partial application, a call that leaves each open
//! parameter as the hole `_`. It is never a value. Inlining the module
//! binds the parameter to the function ([`BoundFn`]), and each call of
//! the parameter in the body is the call of the function with the
//! body's arguments in its holes, which then inlines or builds as any
//! call does. Nothing is dispatched at run time, so a function argument
//! runs where its body would, native code included.
//!
//! A variadic library node is a function too, which takes the shape of
//! the type it is passed to, or, under `fn(...) -> T`, any arguments; a
//! function of no parameters is passed by name to `fn() -> T`; and a
//! hole may leave a node's constant open, the constant then passed by
//! each call of the function.
//!
//! What this module holds:
//!
//! - [`FnArg`]: a function argument resolved: its callee, its arguments
//!   with their holes, and its shape, the open parameters and the
//!   result;
//! - the checks of the boundary that keeps functions second class: a
//!   call with a hole only where a function-typed parameter takes it,
//!   the argument's shape against the parameter's type, a function
//!   parameter called or passed on and never read as a value, and no
//!   module that reaches itself, through a call or a function argument;
//! - the substitution of a call of a function parameter.

use std::collections::BTreeSet;

use crate::ast::PortType;
use crate::compile::assembly::{PolydatAssembler, WireRef};
use crate::dsl::ast::{Arg, CallExpr, Expr, Statement, TilePiece};
use crate::dsl::lexer::Span;

use super::compile::Compiler;
use super::records::{FnType, Shape};

/// A function argument resolved (module_system.md §8): the call it is,
/// with its holes, and its shape.
#[derive(Debug, Clone)]
pub(crate) struct FnArg {
    /// The module or library node the function calls.
    pub(crate) callee: String,
    /// The call's arguments as written, holes included; each filled one
    /// an expression of the scope that wrote it.
    pub(crate) args: Vec<Arg>,
    /// The open parameters, in the order their holes are written.
    pub(crate) open: Vec<OpenParam>,
    /// What the callee answers; `dyn` for a function whose answer is
    /// known only where it is called ([`Self::answers_per_call`]).
    pub(crate) result: Shape,
    /// The function as a refusal shows it: the callee's name for a
    /// function by name, the call for a partial application.
    pub(crate) text: String,
    /// Whether this is a variadic library node passed by name to a
    /// parameter of the variadic type `fn(...) -> T`: such a function
    /// takes any number of arguments, so it has no open parameters and
    /// no result of its own. A call of it is the node's call with the
    /// call's arguments, its answer checked against `T` there; passed on
    /// to a type of fixed parameters, it takes that type's shape
    /// ([`Compiler::fixed_shape`]).
    pub(crate) variadic: bool,
    /// Where the function is written.
    pub(crate) span: Span,
}

/// One open parameter of a [`FnArg`]: a hole.
#[derive(Debug, Clone)]
pub(crate) struct OpenParam {
    /// The name the function's parameter is called by: the hole's
    /// alias, else the callee's parameter it leaves open.
    pub(crate) name: String,
    /// The type the callee's parameter takes.
    pub(crate) shape: Shape,
    /// The hole's index among [`FnArg::args`].
    pub(crate) arg: usize,
    /// For a hole on a library node's constant parameter, the
    /// parameter's name: the value a call of the function passes there
    /// is the constant the node is built with, so it is known when the
    /// program is built or fixed when the kernel is initialized, as any
    /// constant's is. `None` for a hole on a wire or a module's
    /// parameter.
    pub(crate) constant: Option<String>,
}

impl FnArg {
    /// The function's own type: its open parameters' and its result's,
    /// `fn(...) -> dyn` for a variadic node by name.
    fn shape_text(&self) -> String {
        FnType {
            params: self.open.iter().map(|o| o.shape.clone()).collect(),
            variadic: self.variadic,
            result: Box::new(self.result.clone()),
        }
        .to_text()
    }

    /// Whether the function's answer is known only where it is called:
    /// a variadic node by name, and an overloaded node (`sum`, `max`)
    /// with a hole that a variadic type leaves untyped, whose call builds
    /// the form of the call's arguments.
    pub(crate) fn answers_per_call(&self) -> bool {
        self.result == Shape::Value(PortType::Dyn)
    }

    /// Whether the function fits the function type `declared`
    /// (module_system.md §8): a variadic node by name fits only a
    /// variadic type, and any other function has the type's number of
    /// open parameters, or any number for a variadic type, each of the
    /// type's parameter types reaching its open parameter's, and a
    /// result that reaches the type's, or one checked where it is
    /// called.
    fn fits(&self, declared: &FnType) -> bool {
        if self.variadic {
            return declared.variadic;
        }
        (declared.variadic || self.open.len() == declared.params.len())
            && declared
                .params
                .iter()
                .zip(&self.open)
                .all(|(given, open)| given.reaches(&open.shape))
            && (self.answers_per_call() || self.result.reaches(&declared.result))
    }

    /// The first open parameter that is a library node's constant, as
    /// `(constant, open parameter)`.
    fn open_constant(&self) -> Option<(&str, &OpenParam)> {
        self.open
            .iter()
            .find_map(|o| o.constant.as_deref().map(|c| (c, o)))
    }
}

/// The name of the one argument of the canonical call of a function by
/// name that has no wire to leave open, a variadic library node or a
/// function of no parameters ([`Compiler::function_by_name`]): a hole
/// under a name no program can write, which makes the call a function
/// that [`Compiler::partial_application`] gives the shape of the type
/// that takes it.
const BY_NAME: &str = "...";

/// The canonical call of the function named `name` that has no wire to
/// leave open: one hole, named [`BY_NAME`].
fn by_name_call(name: &str, span: Span) -> CallExpr {
    CallExpr {
        func: name.to_string(),
        args: vec![Arg::Named(
            BY_NAME.to_string(),
            Expr::Hole { alias: None, span },
        )],
        span,
    }
}

/// Whether `call` is the canonical call of a function by name with no
/// wire to leave open ([`by_name_call`]).
fn is_by_name(call: &CallExpr) -> bool {
    matches!(call.args.as_slice(), [Arg::Named(n, Expr::Hole { alias: None, .. })] if n == BY_NAME)
}

/// A function parameter of a module being inlined, bound to the function
/// its call passes (module_system.md §8).
#[derive(Debug, Clone)]
pub(crate) struct BoundFn {
    /// The function.
    pub(crate) fun: FnArg,
    /// The parameter's declared type, which the body's calls are checked
    /// against.
    pub(crate) ty: FnType,
    /// The parameter's name, as the body writes it.
    pub(crate) param: String,
    /// The module whose parameter it is.
    pub(crate) module: String,
}

/// Whether `call` has a hole among its arguments, which makes it a
/// partial application.
pub(crate) fn has_hole(call: &CallExpr) -> bool {
    call.args.iter().any(|a| {
        matches!(
            a,
            Arg::Positional(Expr::Hole { .. }) | Arg::Named(_, Expr::Hole { .. })
        )
    })
}

/// The expression of an argument, named or not.
fn arg_expr(arg: &Arg) -> &Expr {
    match arg {
        Arg::Positional(e) | Arg::Named(_, e) => e,
    }
}

/// The text a function argument is shown by: the callee's name for one
/// whose arguments are all named holes with no alias, as a function by
/// name is canonically written ([`Compiler::canonical_function_args`]),
/// and the call as written otherwise.
fn function_text(call: &CallExpr) -> String {
    let by_name = !call.args.is_empty()
        && call
            .args
            .iter()
            .all(|a| matches!(a, Arg::Named(_, Expr::Hole { alias: None, .. })));
    if by_name {
        call.func.clone()
    } else {
        super::pprint::pp_expr(&Expr::Call(call.clone()))
    }
}

impl Compiler {
    /// Refuse `call` when it has a hole (module_system.md §8): a call
    /// with a hole is a function, which only a function-typed module
    /// parameter takes, and a call compiled here is a value.
    pub(super) fn refuse_hole_call(&self, call: &CallExpr) -> Result<(), String> {
        if !has_hole(call) {
            return Ok(());
        }
        Err(format!(
            "line {}, col {}: `{}` has a hole `_`, so it is a function, and only a \
             function-typed module parameter takes one; fill every parameter to call it here \
             (module_system.md §8)",
            call.span.line,
            call.span.col,
            super::pprint::pp_expr(&Expr::Call(call.clone()))
        ))
    }

    /// The function the constant parameter `param` of the library node
    /// `func` takes when `expr` is one (module_system.md §8,
    /// `ParamSpec::function`), compiled with the program, as the constant
    /// the node is built with: a module or a library node by name, a
    /// partial application, or a function parameter of an enclosing
    /// inlining, checked against `fn_type`, the function type the
    /// parameter declares. `None` when `expr` is no function, a literal
    /// or a binding of this scope, which the parameter takes as a
    /// constant.
    ///
    /// The function's body is a body program, as a `fold`'s step is
    /// ([`super::fold`]): its inputs are the function's parameters, its
    /// output the result, and its filled arguments the constants they
    /// are when the program is built. Refused, each naming the node, the
    /// parameter and its type: a function whose shape does not fit the
    /// type, one that leaves a node's constant open, which the node would
    /// fill with a value it computes, a filled argument computed per
    /// cycle, which a library node has no wire for, and a function type
    /// whose parameters or result are not values.
    pub(super) fn node_function_argument(
        &mut self,
        asm: &mut PolydatAssembler,
        func: &str,
        param: &str,
        fn_type: &str,
        expr: &Expr,
        at: Span,
    ) -> Result<Option<crate::dsl::factory::ConstArg>, String> {
        let refuse = |what: String| {
            format!(
                "line {}, col {}: `{func}`: its parameter `{param}` takes the function type \
                 {fn_type}, and {what} (module_system.md §8)",
                at.line, at.col
            )
        };
        let fun = match expr {
            Expr::Ident(name, _) if self.is_function(name) => None,
            // A binding of this scope is a value, which the parameter
            // takes as a constant, whatever library node shares its name.
            Expr::Ident(name, _) if asm.output_type(name).is_some() => return Ok(None),
            Expr::Ident(name, span) => match self.function_by_name(name, *span) {
                Some(Expr::Call(call)) => Some(call),
                _ => return Ok(None),
            },
            Expr::Call(call) if has_hole(call) => Some(call.clone()),
            _ => return Ok(None),
        };
        let declared = {
            let ty = super::lexer::lex(fn_type)
                .and_then(super::parser::parse_type)
                .map_err(|e| format!("`{func}`: the type of `{param}`, {fn_type}: {e}"))?;
            match super::records::resolve_type(&ty, &|n| self.alias_type(n))
                .map_err(|e| format!("`{func}`: the type of `{param}`, {fn_type}: {e}"))?
            {
                Shape::Function(f) => f,
                other => {
                    return Err(format!(
                        "`{func}`: the type of `{param}`, {fn_type}, is {}, not a function type",
                        other.described()
                    ));
                }
            }
        };
        let fun = match (fun, expr) {
            (Some(call), _) => self.partial_application(asm, &declared, &call)?,
            (None, Expr::Ident(name, _)) => {
                let bound = self.functions[name].fun.clone();
                self.fixed_shape(asm, &declared, bound)?
            }
            (None, _) => unreachable!("a function by name or a partial application"),
        };
        if !fun.fits(&declared) {
            return Err(refuse(format!(
                "`{}` is {}; a function argument takes the parameter's arguments in order, each \
                 widening to its open parameter's type, and answers a result that widens to the \
                 parameter's",
                fun.text,
                fun.shape_text()
            )));
        }
        // The node fills every open parameter with a value it computes,
        // which no constant takes.
        if let Some((constant, _)) = fun.open_constant() {
            return Err(refuse(format!(
                "{}: {constant} takes a value fixed for the kernel's life; `{}` leaves it open, \
                 and `{func}` fills it with a value it computes on each call",
                fun.callee, fun.text
            )));
        }
        let value_of = |shape: &Shape, role: &str| match shape {
            Shape::Value(t) if *t != PortType::Dyn => Ok(*t),
            other => Err(refuse(format!(
                "its {role} is {}, and a library node calls a function with values and reads a \
                 value back",
                other.described()
            ))),
        };
        let mut params: Vec<(String, PortType)> = Vec::new();
        for (k, shape) in declared.params.iter().enumerate() {
            params.push((format!("__fn_arg_{k}"), value_of(shape, "parameter")?));
        }
        let result = value_of(&declared.result, "result")?;

        // The body: the function applied to the body's inputs, its
        // filled arguments the constants they are.
        let mut consts: Vec<(String, String)> = Vec::new();
        let mut cascade: Vec<(String, PortType)> = Vec::new();
        let written = CallExpr {
            func: fun.callee.clone(),
            args: fun.args.clone(),
            span: at,
        };
        let lifted = self.lift_arguments(asm, &written, &mut consts, &mut cascade, &refuse)?;
        if !cascade.is_empty() {
            return Err(refuse(format!(
                "`{}` fills a parameter with a value computed per cycle; the function is \
                 compiled with the program, so its filled arguments are constants",
                fun.text
            )));
        }
        let fun = FnArg {
            args: lifted.args,
            ..fun
        };
        let values: Vec<Expr> = params
            .iter()
            .map(|(name, _)| Expr::Ident(name.clone(), at))
            .collect();
        let applied = apply_function(&fun, &values, at);
        let applied = match &fun.result {
            Shape::Value(given) if *given != result => Expr::Cast(Box::new(applied), result, at),
            _ => applied,
        };
        let mut src = String::from("input __fn_call: u64\n");
        for (name, ty) in &params {
            src.push_str(&format!("extern {name}: {}\n", ty.to_keyword()));
        }
        for (name, text) in &consts {
            src.push_str(&format!("const {name} := {text}\n"));
        }
        src.push_str(&format!(
            "__fn_result := {}\n",
            super::pprint::pp_expr(&applied)
        ));
        let label = format!(
            "`{}`, the {param} of `{func}` at line {}, col {}",
            fun.text, at.line, at.col
        );
        let body = self
            .body_source_for(&src, &label, &format!("{label} ({})", self.anon_counter))
            .map_err(|e| refuse(format!("its body: {e}")))?;
        let program = body
            .program_on(crate::Engine::Interpreter(crate::JitMode::Auto))
            .map_err(|e| refuse(format!("`{}` does not compile: {e}", fun.text)))?;
        let compiled = crate::library::function::CompiledFunction::new(
            label,
            src,
            params,
            ("__fn_result".to_string(), result),
            program,
        );
        Ok(Some(crate::dsl::factory::ConstArg::Opaque(
            std::sync::Arc::new(compiled),
        )))
    }

    /// Bind the function parameter named `name` (the inlining's name for
    /// it) to `bound`, so the body's calls of it are calls of its
    /// function.
    pub(super) fn bind_function(&mut self, name: String, bound: BoundFn) {
        self.functions.insert(name, bound);
    }

    /// The declared result of the function parameter `name`, when `name`
    /// is one: what a call of it answers.
    pub(super) fn function_result(&self, name: &str) -> Option<&Shape> {
        self.functions.get(name).map(|b| b.ty.result.as_ref())
    }

    /// Whether `name` is a function parameter of a module being inlined.
    pub(super) fn is_function(&self, name: &str) -> bool {
        self.functions.contains_key(name)
    }

    /// Resolve the argument `expr` of the function parameter `param` of
    /// `module`, declared `declared`, and check its shape
    /// (module_system.md §8). The argument is a function parameter of an
    /// enclosing inlining passed on by name, or a call with holes: a
    /// partial application, or a module or library node by name, which
    /// [`Self::canonical_function_args`] writes as a call with a hole
    /// for each parameter. A function parameter passed on takes
    /// `declared`'s shape ([`Self::fixed_shape`]). Anything else is a
    /// value, and refused.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn function_argument(
        &mut self,
        asm: &PolydatAssembler,
        module: &str,
        param: &str,
        span: Span,
        declared: &FnType,
        expr: &Expr,
    ) -> Result<FnArg, String> {
        let at = match super::binding::expr_span(expr) {
            Span { line: 0, .. } => span,
            s => s,
        };
        let fun = match expr {
            Expr::Ident(name, _) if self.is_function(name) => {
                let bound = self.functions[name].fun.clone();
                self.fixed_shape(asm, declared, bound)?
            }
            Expr::Call(call) if has_hole(call) => self.partial_application(asm, declared, call)?,
            other => {
                let what = match other {
                    Expr::Call(_) => "a call with no hole, so it is a value".to_string(),
                    _ => format!(
                        "a {}",
                        super::binding::infer_expr_type(other, asm, self).to_keyword()
                    ),
                };
                return Err(format!(
                    "line {}, col {}: module `{module}`: its parameter `{param}` is the function \
                     type {}, and `{}` is {what}; pass a module or a library node by name, or a \
                     partial application with a hole `_` for each open parameter \
                     (module_system.md §8)",
                    at.line,
                    at.col,
                    declared.to_text(),
                    super::pprint::pp_expr(other)
                ));
            }
        };
        // A variadic type, `fn(...) -> T`, takes a function of any
        // parameters: its body's calls are checked by the function's own
        // holes.
        if !fun.fits(declared) {
            return Err(format!(
                "line {}, col {}: module `{module}`: its parameter `{param}` is {}, and `{}` is {}; \
                 a function argument takes the parameter's arguments in order, each widening to \
                 its open parameter's type, and answers a result that widens to the parameter's \
                 (module_system.md §8)",
                at.line,
                at.col,
                declared.to_text(),
                fun.text,
                fun.shape_text()
            ));
        }
        Ok(fun)
    }

    /// `fun` in the shape of `declared` (module_system.md §8): a function
    /// whose answer is known only where it is called
    /// ([`FnArg::answers_per_call`]), bound to a parameter of the type
    /// `fn(...) -> T` and passed on to a type of fixed parameters, is
    /// resolved again against that type, which types its holes: a
    /// variadic node by name is the function of the type's parameters,
    /// and a partial application of an overloaded node builds the form
    /// of the type's parameters. Any other function is itself.
    pub(super) fn fixed_shape(
        &mut self,
        asm: &PolydatAssembler,
        declared: &FnType,
        fun: FnArg,
    ) -> Result<FnArg, String> {
        if declared.variadic || !fun.answers_per_call() {
            return Ok(fun);
        }
        let call = if fun.variadic {
            by_name_call(&fun.callee, fun.span)
        } else {
            CallExpr {
                func: fun.callee.clone(),
                args: fun.args.clone(),
                span: fun.span,
            }
        };
        let resolved = self.partial_application(asm, declared, &call)?;
        Ok(FnArg {
            text: fun.text,
            ..resolved
        })
    }

    /// The function a call with holes is (module_system.md §8): its
    /// callee, a formal module or a library node; its open parameters,
    /// one per hole in the order written, each named by its alias or its
    /// parameter; and its result.
    ///
    /// A hole on a library node's constant parameter leaves it open: the
    /// function's parameter is of the constant's type, the node is typed
    /// with a placeholder for it, and a call of the function passes the
    /// constant there, which its compile takes or refuses as any call's
    /// constant. A hole on a repeating parameter of a variadic node is
    /// named by the parameter and its place among the repeats,
    /// `values_1`, `values_2`.
    ///
    /// The canonical call of a function by name with no wire to leave
    /// open ([`by_name_call`]) takes `declared`'s shape: a function of no
    /// parameters is itself; a variadic node is the function of
    /// `declared`'s parameters, its first arguments in order, each
    /// declared type reaching the node's parameter it fills, or, for the
    /// type `fn(...) -> T`, the function of any arguments
    /// ([`FnArg::variadic`]).
    ///
    /// Refused: a hole whose alias is a type, two holes of one name, a
    /// hole on a parameter that is itself a function or on a node's list
    /// constant, and a callee that is no formal module or library node.
    pub(super) fn partial_application(
        &mut self,
        asm: &PolydatAssembler,
        declared: &FnType,
        call: &CallExpr,
    ) -> Result<FnArg, String> {
        let text = function_text(call);
        let found = super::registry::lookup(&call.func);
        let node = found.filter(|_| !self.has_known_module(&call.func));
        let expanded;
        let call = if is_by_name(call) {
            let variadic_node = node.is_some_and(|sig| sig.is_variadic());
            if variadic_node && declared.variadic {
                return Ok(FnArg {
                    callee: call.func.clone(),
                    args: Vec::new(),
                    open: Vec::new(),
                    result: Shape::Value(PortType::Dyn),
                    text,
                    variadic: true,
                    span: call.span,
                });
            }
            let holes = if variadic_node {
                declared.params.len()
            } else {
                0
            };
            expanded = CallExpr {
                func: call.func.clone(),
                args: (0..holes)
                    .map(|_| {
                        Arg::Positional(Expr::Hole {
                            alias: None,
                            span: call.span,
                        })
                    })
                    .collect(),
                span: call.span,
            };
            &expanded
        } else {
            call
        };
        let at = |what: String| {
            format!(
                "line {}, col {}: `{text}`: {what} (module_system.md §8)",
                call.span.line, call.span.col
            )
        };
        let mut names: Vec<(String, Span)> = Vec::new();
        let mut open: Vec<OpenParam> = Vec::new();
        let mut hole_name = |arg: usize,
                             param: &str,
                             shape: Shape,
                             constant: Option<String>|
         -> Result<(), String> {
            let Expr::Hole { alias, span } = arg_expr(&call.args[arg]) else {
                return Ok(());
            };
            let name = alias.clone().unwrap_or_else(|| param.to_string());
            if let Some((_, first)) = names.iter().find(|(n, _)| *n == name) {
                return Err(at(format!(
                    "two holes are named `{name}`, at line {}, col {} and at line {}, col {}; \
                     each open parameter of a partial application has a name of its own",
                    first.line, first.col, span.line, span.col
                )));
            }
            names.push((name.clone(), *span));
            open.push(OpenParam {
                name,
                shape,
                arg,
                constant,
            });
            Ok(())
        };
        for a in &call.args {
            if let Expr::Hole {
                alias: Some(alias),
                span,
            } = arg_expr(a)
                && (PortType::from_keyword(alias).is_some() || self.alias_type(alias).is_some())
            {
                return Err(at(format!(
                    "the hole `_ as {alias}` at line {}, col {} is named `{alias}`, which is a \
                     type; `as` after `_` names the open parameter and never casts, so its name \
                     is no type",
                    span.line, span.col
                )));
            }
        }
        let holes = |matched: &[Option<&Expr>]| -> Vec<(usize, usize)> {
            // (arg index, parameter index) of each hole, in written order.
            call.args
                .iter()
                .enumerate()
                .filter(|(_, a)| matches!(arg_expr(a), Expr::Hole { .. }))
                .filter_map(|(i, a)| {
                    let e = arg_expr(a);
                    matched
                        .iter()
                        .position(|m| m.is_some_and(|m| std::ptr::eq(m, e)))
                        .map(|p| (i, p))
                })
                .collect()
        };
        if let Some(sig) = node {
            let params: Vec<super::call_args::Param<'_>> = sig
                .params
                .iter()
                .map(|p| super::call_args::Param {
                    name: p.name,
                    required: p.required,
                    default: if p.slot_type.is_const() {
                        (!p.required && !p.example.is_empty()).then_some(p.example)
                    } else {
                        p.wire_default
                    },
                })
                .collect();
            let matched = super::call_args::match_args(
                &call.func,
                call.span,
                &params,
                sig.is_variadic(),
                false,
                &call.args,
            )?;
            let hole_params = holes(&matched);
            // Past the declared parameters a variadic signature repeats
            // its last one, or its group (`Arity`), as a call's
            // arguments do (`place_call`).
            let group: &[crate::ast::SlotType] = match sig.arity {
                super::registry::Arity::VariadicGroup { group, .. } => group,
                _ => &[],
            };
            let repeats_from = match sig.arity {
                super::registry::Arity::Fixed => usize::MAX,
                super::registry::Arity::VariadicGroup { .. } => sig.params.len(),
                _ => sig.params.len().saturating_sub(1),
            };
            let slot_of = |p: usize| match sig.params.get(p) {
                Some(spec) => spec.slot_type,
                None if !group.is_empty() => group[(p - sig.params.len()) % group.len()],
                None if matches!(sig.arity, super::registry::Arity::VariadicWires { .. }) => {
                    crate::ast::SlotType::Wire
                }
                None => sig
                    .params
                    .last()
                    .map_or(crate::ast::SlotType::Wire, |s| s.slot_type),
            };
            let param_name = |p: usize| -> String {
                let base = sig
                    .params
                    .get(p)
                    .or(sig.params.last())
                    .map_or("value", |s| s.name);
                if p >= repeats_from {
                    format!("{base}_{}", p - repeats_from + 1)
                } else {
                    base.to_string()
                }
            };
            // The types the node's wires take, with each hole of the type
            // the function parameter's argument has.
            let mut wire_types: Vec<PortType> = Vec::new();
            let mut wire_of: Vec<Option<usize>> = vec![None; matched.len()];
            // The type of each hole on a constant, by parameter.
            let mut constant_of: Vec<Option<PortType>> = vec![None; matched.len()];
            let mut consts: Vec<super::factory::ConstArg> = Vec::new();
            let mut late: Vec<super::late::LateConst> = Vec::new();
            // The placeholders each hole on a constant types the node
            // with, by its index among the constants.
            let mut open_consts: Vec<(usize, Vec<super::factory::ConstArg>)> = Vec::new();
            let last_given = matched.iter().rposition(Option::is_some);
            for (p, given) in matched.iter().copied().enumerate() {
                let spec = sig.params.get(p);
                let slot = slot_of(p);
                let example = spec.map_or("", |s| s.example);
                let hole = hole_params.iter().position(|(_, hp)| *hp == p);
                let takes_list =
                    matches!(
                        slot,
                        crate::ast::SlotType::ConstVec
                            | crate::ast::SlotType::ConstVecU64
                            | crate::ast::SlotType::ConstVecF64
                    ) || (matches!(sig.arity, super::registry::Arity::VariadicConsts { .. })
                        && p + 1 >= sig.params.len());
                if slot.is_const() {
                    if hole.is_some() {
                        // The constant is open: of its type, its node
                        // typed with a placeholder.
                        let ty = match slot {
                            crate::ast::SlotType::ConstU64 => Some(PortType::U64),
                            crate::ast::SlotType::ConstF64 => Some(PortType::F64),
                            crate::ast::SlotType::ConstStr => Some(PortType::Str),
                            crate::ast::SlotType::ConstBool => Some(PortType::Bool),
                            _ => None,
                        };
                        let tries = super::late::placeholders(slot, example);
                        let (Some(ty), Some(first), false) =
                            (ty, tries.first().cloned(), takes_list)
                        else {
                            return Err(at(format!(
                                "the hole leaves the list constant `{}` of `{}` open, and a list \
                                 constant is filled where the function is written; fill it",
                                spec.or(sig.params.last()).map_or("value", |s| s.name),
                                call.func
                            )));
                        };
                        constant_of[p] = Some(ty);
                        open_consts.push((consts.len(), tries));
                        consts.push(first);
                        continue;
                    }
                    let text;
                    let expr = match given {
                        Some(e) => e,
                        None if last_given.is_some_and(|l| l > p) && !example.is_empty() => {
                            text = super::lexer::lex(example)
                                .and_then(super::parser::parse_expression)?;
                            &text
                        }
                        None => continue,
                    };
                    let at_span = match super::binding::expr_span(expr) {
                        Span { line: 0, .. } => call.span,
                        s => s,
                    };
                    // A constant's own name, as a call names it.
                    let name = spec.or(sig.params.last()).map_or("value", |s| s.name);
                    let const_kind = spec
                        .or(sig.params.last())
                        .map_or(super::registry::ConstKind::State, |s| s.const_kind);
                    // A value fixed only when the kernel is initialized
                    // (polydat_grammar.md §8) types the probe with its
                    // placeholder; the call the body makes of the
                    // function takes it as a late state constant, or
                    // refuses it for a build-only parameter, as any call
                    // does.
                    if let Some((constants, taken)) = self.late_constant(
                        asm,
                        &call.func,
                        name,
                        slot,
                        takes_list,
                        const_kind,
                        example,
                        expr,
                        at_span,
                        consts.len(),
                    )? {
                        consts.extend(constants);
                        late.push(taken);
                        continue;
                    }
                    self.const_argument(
                        &call.func,
                        name,
                        slot,
                        takes_list,
                        expr,
                        at_span,
                        &mut consts,
                    )?;
                    continue;
                }
                let ty = match (hole, given) {
                    (Some(k), _) => match declared.params.get(k) {
                        Some(Shape::Value(t)) => *t,
                        Some(other) => {
                            return Err(at(format!(
                                "the hole on `{}` of `{}` takes {}, and a node's wire takes one \
                                 value",
                                param_name(p),
                                call.func,
                                other.described()
                            )));
                        }
                        None => PortType::Dyn,
                    },
                    (None, Some(e)) => super::binding::infer_expr_type(e, asm, self),
                    // A wire left out takes its default, of its own type.
                    (None, None) => match spec.and_then(|s| s.wire_default) {
                        Some(text) => {
                            let default = super::lexer::lex(text)
                                .and_then(super::parser::parse_expression)?;
                            super::binding::infer_expr_type(&default, asm, self)
                        }
                        None => continue,
                    },
                };
                wire_of[p] = Some(wire_types.len());
                wire_types.push(ty);
            }
            let wires: Vec<WireRef> = (0..wire_types.len())
                .map(|i| WireRef::node(format!("__probe_{i}")))
                .collect();
            let context = self.build_context();
            let probe = self
                .build_with_placeholders(&mut consts, &late, &open_consts, |consts| {
                    super::factory::build_node(&context, &call.func, &wires, &wire_types, consts)
                })
                .map_err(|e| {
                    at(format!(
                        "`{}` does not build over these types: {e}",
                        call.func
                    ))
                })?;
            let meta = probe.meta();
            let ports: Vec<PortType> = meta
                .ins
                .iter()
                .filter_map(|s| match s {
                    crate::ast::Slot::Wire(port) => Some(port.typ),
                    crate::ast::Slot::Const { .. } => None,
                })
                .collect();
            // An overloaded node with a hole the type does not type, a
            // hole of `fn(...) -> T`, has no one form: a call of it builds
            // the form of the call's arguments, and its answer is checked
            // there.
            let per_call = super::registry::overload(&call.func).is_some()
                && hole_params
                    .iter()
                    .any(|(_, p)| wire_of[*p].is_some_and(|w| wire_types[w] == PortType::Dyn));
            for (arg, p) in hole_params {
                if let Some(ty) = constant_of[p] {
                    let constant = sig.params.get(p).or(sig.params.last()).map(|s| s.name);
                    hole_name(
                        arg,
                        &param_name(p),
                        Shape::Value(ty),
                        constant.map(str::to_string),
                    )?;
                    continue;
                }
                let ty = match wire_of[p] {
                    Some(w) if per_call && wire_types[w] == PortType::Dyn => PortType::Dyn,
                    Some(w) => ports.get(w).copied().unwrap_or(wire_types[w]),
                    None => PortType::Dyn,
                };
                hole_name(arg, &param_name(p), Shape::Value(ty), None)?;
            }
            let result = match meta.outs.as_slice() {
                _ if per_call => Shape::Value(PortType::Dyn),
                [one] => Shape::Value(one.typ),
                many => Shape::Record(super::records::RecordType::new(
                    many.iter()
                        .map(|o| (o.name.clone(), Shape::Value(o.typ)))
                        .collect(),
                )),
            };
            return Ok(FnArg {
                callee: call.func.clone(),
                args: call.args.clone(),
                open,
                result,
                text,
                variadic: false,
                span: call.span,
            });
        }
        let Some(module) = self.resolve_module(&call.func)?.cloned() else {
            return Err(match found {
                Some(_) => at(format!("`{}` is not a function", call.func)),
                None => at(format!(
                    "`{}` is neither a module nor a library node",
                    call.func
                )),
            });
        };
        if !module.is_formal {
            return Err(at(format!(
                "`{}` has no typed signature, and a function argument is a formal module \
                 (`{}(x: u64) -> (y: u64) := {{ … }}`) or a library node",
                call.func, call.func
            )));
        }
        let shapes = self
            .module_shapes(&module)
            .map_err(|e| format!("module '{}': {e}", call.func))?;
        let params: Vec<super::call_args::Param<'_>> = module
            .inputs
            .iter()
            .map(|name| super::call_args::Param {
                name,
                required: true,
                default: None,
            })
            .collect();
        let matched =
            super::call_args::match_args(&call.func, call.span, &params, false, true, &call.args)?;
        for (arg, p) in holes(&matched) {
            let shape = shapes.inputs[p]
                .clone()
                .unwrap_or(Shape::Value(PortType::Dyn));
            if let Shape::Function(f) = &shape {
                return Err(at(format!(
                    "the hole leaves the function parameter `{}` of `{}` ({}) open; a function \
                     argument's parameters are values, so fill it",
                    module.inputs[p],
                    call.func,
                    f.to_text()
                )));
            }
            hole_name(arg, &module.inputs[p], shape, None)?;
        }
        let result = self.module_result_shape(&call.func).ok_or_else(|| {
            at(format!(
                "`{}` answers no typed result, and a function answers one",
                call.func
            ))
        })?;
        Ok(FnArg {
            callee: call.func.clone(),
            args: call.args.clone(),
            open,
            result,
            text,
            variadic: false,
            span: call.span,
        })
    }

    /// Compile `call`, a call of the function parameter `call.func`, to
    /// `targets` (module_system.md §8): the body's arguments fill the
    /// function's holes, by position in the order the holes are written
    /// and by the holes' names, aliases included; each is checked
    /// against the parameter's declared type; and the call of the
    /// function's callee is compiled as any call is, its answer reaching
    /// the declared result's type. Refused, naming the parameter's type:
    /// the wrong number of arguments, a name no hole has, and an argument
    /// that does not reach its parameter's type.
    ///
    /// A variadic node by name ([`FnArg::variadic`]) has no holes: the
    /// call is the node's call with the body's arguments as written,
    /// which its compile checks. Its answer, and that of any function
    /// whose answer is known only where it is called
    /// ([`FnArg::answers_per_call`]), reaches the declared result or is
    /// refused ([`Self::answer_per_call`]).
    pub(super) fn compile_function_call(
        &mut self,
        asm: &mut PolydatAssembler,
        targets: &[String],
        call: &CallExpr,
    ) -> Result<(), String> {
        let bound = self.functions[&call.func].clone();
        if bound.fun.variadic {
            let substituted = CallExpr {
                func: bound.fun.callee.clone(),
                args: call.args.clone(),
                span: call.span,
            };
            let value = self.answer_per_call(asm, &bound, substituted, false)?;
            return self.compile_binding(asm, targets, &value);
        }
        let whose = || {
            format!(
                "`{}` is the function parameter {} of `{}`",
                bound.param,
                bound.ty.to_text(),
                bound.module
            )
        };
        let params: Vec<super::call_args::Param<'_>> = bound
            .fun
            .open
            .iter()
            .map(|o| super::call_args::Param {
                name: &o.name,
                required: true,
                default: None,
            })
            .collect();
        let matched = super::call_args::match_args(
            &bound.param,
            call.span,
            &params,
            false,
            false,
            &call.args,
        )
        .map_err(|e| format!("{e}; {} (module_system.md §8)", whose()))?;
        let mut args = bound.fun.args.clone();
        for (k, (open, given)) in bound.fun.open.iter().zip(&matched).enumerate() {
            let Some(value) = *given else { continue };
            self.check_function_argument(asm, &bound, call, k, value, false)?;
            args[open.arg] = match &args[open.arg] {
                Arg::Named(name, _) => Arg::Named(name.clone(), value.clone()),
                Arg::Positional(_) => Arg::Positional(value.clone()),
            };
        }
        let substituted = CallExpr {
            func: bound.fun.callee.clone(),
            args,
            span: call.span,
        };
        if bound.fun.answers_per_call() {
            let value = self.answer_per_call(asm, &bound, substituted, false)?;
            return self.compile_binding(asm, targets, &value);
        }
        let substituted = Expr::Call(substituted);
        let value = match (&bound.fun.result, bound.ty.result.as_ref()) {
            (Shape::Value(given), Shape::Value(declared)) if given != declared => {
                Expr::Cast(Box::new(substituted), *declared, call.span)
            }
            _ => substituted,
        };
        self.compile_binding(asm, targets, &value)
    }

    /// The call `substituted` of the function the function parameter
    /// `bound` is bound to, a function whose answer is known only where
    /// it is called ([`FnArg::answers_per_call`]), as the value of the
    /// parameter type's result (module_system.md §8): cast to the
    /// result's type where its answer is another type that widens to
    /// it, and refused, naming the parameter, the call and both types,
    /// where its answer does not reach it. Where `known_only`, a call
    /// that reads a name this scope does not hold, a name a tile's
    /// projection or a `fold`'s body binds, is cast unchecked, as
    /// [`Self::check_function_argument`] leaves its argument to the
    /// callee.
    fn answer_per_call(
        &self,
        asm: &PolydatAssembler,
        bound: &BoundFn,
        substituted: CallExpr,
        known_only: bool,
    ) -> Result<Expr, String> {
        let span = substituted.span;
        let value = Expr::Call(substituted);
        let declared = bound.ty.result.as_ref();
        if known_only && !self.holds_every_read(asm, &value, span) {
            return Ok(match declared {
                Shape::Value(t) => Expr::Cast(Box::new(value), *t, span),
                _ => value,
            });
        }
        let given = match self.record_type_of(&value) {
            Some(r) => Shape::Record(r),
            None => Shape::Value(super::binding::infer_expr_type(&value, asm, self)),
        };
        if !given.reaches(declared) {
            return Err(format!(
                "line {}, col {}: `{}` is the function parameter {} of `{}`, bound to `{}`, and \
                 `{}` answers {}, which does not reach {} (module_system.md §8)",
                span.line,
                span.col,
                bound.param,
                bound.ty.to_text(),
                bound.module,
                bound.fun.text,
                super::pprint::pp_expr(&value),
                given.described(),
                declared.text()
            ));
        }
        Ok(match (&given, declared) {
            (Shape::Value(g), Shape::Value(t)) if g != t => Expr::Cast(Box::new(value), *t, span),
            _ => value,
        })
    }

    /// Whether this scope holds every name `expr` reads: an input, a
    /// binding or a record of its own, and none that only a tile's
    /// projection or a `fold`'s body binds.
    fn holds_every_read(&self, asm: &PolydatAssembler, expr: &Expr, span: Span) -> bool {
        let mut reads = BTreeSet::new();
        super::refs::collect_expr_refs(expr, &mut reads);
        reads.iter().all(|r| {
            self.input_names.contains(r)
                || asm.output_type(r).is_some()
                || asm.input_type(r).is_some()
                || self.record_type_of(&Expr::Ident(r.clone(), span)).is_some()
        })
    }

    /// Check the argument `value` that a call `call` of the function
    /// parameter `bound` passes its `k`th open parameter against the
    /// parameter's declared type (module_system.md §8). A variadic type
    /// declares no parameter types, and the argument then reaches the
    /// hole's own, which its callee checks. Refused, naming the
    /// parameter, the argument and both types.
    ///
    /// Where `known_only`, an argument that reads a name this scope does
    /// not hold, a name a tile's projection or a `fold`'s body binds,
    /// is left to the callee: its type is not known here.
    fn check_function_argument(
        &self,
        asm: &PolydatAssembler,
        bound: &BoundFn,
        call: &CallExpr,
        k: usize,
        value: &Expr,
        known_only: bool,
    ) -> Result<(), String> {
        let open = &bound.fun.open[k];
        let declared = bound.ty.params.get(k).unwrap_or(&open.shape);
        if known_only && !self.holds_every_read(asm, value, call.span) {
            return Ok(());
        }
        let reaches = match declared {
            Shape::Value(PortType::Dyn) => true,
            Shape::Value(t) => match super::literal::SlotLiteral::of(value) {
                Some(literal) => literal.value_as(*t).is_ok(),
                None => {
                    super::family::widens(super::binding::infer_expr_type(value, asm, self), *t)
                }
            },
            Shape::Record(r) => self.record_type_of(value).as_ref() == Some(r),
            Shape::Function(_) | Shape::Source => false,
        };
        if reaches {
            return Ok(());
        }
        let given = match self.record_type_of(value) {
            Some(r) => Shape::Record(r).described(),
            None => format!(
                "a {}",
                super::binding::infer_expr_type(value, asm, self).to_keyword()
            ),
        };
        let at = match super::binding::expr_span(value) {
            Span { line: 0, .. } => call.span,
            s => s,
        };
        Err(format!(
            "line {}, col {}: `{}` is the function parameter {} of `{}`, and its parameter `{}` \
             takes `{}`, {given}, which does not reach {} (module_system.md §8)",
            at.line,
            at.col,
            bound.param,
            bound.ty.to_text(),
            bound.module,
            open.name,
            super::pprint::pp_expr(value),
            declared.text()
        ))
    }

    /// The indices among `call`'s arguments of those a function-typed
    /// parameter of its callee takes, when the callee is a formal module
    /// with one, or a library node with a parameter that takes a function
    /// (`ParamSpec::function`), or `fold` (module_system.md §8). Empty for
    /// any other callee, and for a call whose arguments do not match,
    /// which its compile refuses.
    pub(super) fn function_positions(&mut self, call: &CallExpr) -> Vec<usize> {
        // `fold`'s step and map are functions (comprehension_forms.md
        // §9.5.5).
        if self.is_fold(call) {
            let params = super::fold::fold_params();
            let Ok(matched) =
                super::call_args::match_args("fold", call.span, &params, false, true, &call.args)
            else {
                return Vec::new();
            };
            return call
                .args
                .iter()
                .enumerate()
                .filter(|(_, a)| {
                    let e = arg_expr(a);
                    [1, 3]
                        .iter()
                        .any(|&p| matched[p].is_some_and(|m| std::ptr::eq(m, e)))
                })
                .map(|(i, _)| i)
                .collect();
        }
        // A library node's parameters that take a function
        // (`ParamSpec::function`).
        if !self.has_known_module(&call.func)
            && !self.is_function(&call.func)
            && let Some(sig) = super::registry::lookup(&call.func)
            && sig.params.iter().any(|p| p.function.is_some())
        {
            let params: Vec<super::call_args::Param<'_>> = sig
                .params
                .iter()
                .map(|p| super::call_args::Param {
                    name: p.name,
                    required: false,
                    default: None,
                })
                .collect();
            let Ok(matched) = super::call_args::match_args(
                &call.func,
                call.span,
                &params,
                sig.is_variadic(),
                true,
                &call.args,
            ) else {
                return Vec::new();
            };
            return call
                .args
                .iter()
                .enumerate()
                .filter(|(_, a)| {
                    let e = arg_expr(a);
                    matched.iter().enumerate().any(|(p, m)| {
                        m.is_some_and(|m| std::ptr::eq(m, e))
                            && sig
                                .params
                                .get(p)
                                .is_some_and(|spec| spec.function.is_some())
                    })
                })
                .map(|(i, _)| i)
                .collect();
        }
        if call.func == "if"
            || self.is_function(&call.func)
            || (!self.has_known_module(&call.func) && super::registry::lookup(&call.func).is_some())
        {
            return Vec::new();
        }
        let Ok(Some(module)) = self.resolve_module(&call.func).map(|m| m.cloned()) else {
            return Vec::new();
        };
        if !module.is_formal
            || !module
                .input_types
                .iter()
                .any(|t| matches!(t, Some(t) if t.keyword().is_none()))
        {
            return Vec::new();
        }
        let Ok(shapes) = self.module_shapes(&module) else {
            return Vec::new();
        };
        let params: Vec<super::call_args::Param<'_>> = module
            .inputs
            .iter()
            .map(|name| super::call_args::Param {
                name,
                required: false,
                default: None,
            })
            .collect();
        let Ok(matched) =
            super::call_args::match_args(&call.func, call.span, &params, false, true, &call.args)
        else {
            return Vec::new();
        };
        call.args
            .iter()
            .enumerate()
            .filter(|(_, a)| {
                let e = arg_expr(a);
                matched.iter().enumerate().any(|(p, m)| {
                    m.is_some_and(|m| std::ptr::eq(m, e))
                        && matches!(shapes.inputs.get(p), Some(Some(Shape::Function(_))))
                })
            })
            .map(|(i, _)| i)
            .collect()
    }

    /// `expr` with every function parameter of an enclosing inlining
    /// resolved to its function (module_system.md §8): each call of one
    /// is the call of its callee with the call's arguments in its holes,
    /// as [`Self::compile_function_call`] compiles it, and each one passed
    /// on by name is the partial application it is bound to, or, for a
    /// function with no argument written (a variadic node or a function
    /// of no parameters by name, [`by_name_call`] included), its
    /// callee's name, which the body's compile resolves again. The body
    /// of a tile's projection or of a `fold` is compiled as a program of
    /// its own, which knows nothing of the inlining around it, so its
    /// expressions are written in these terms before it is. The filled
    /// arguments are expressions of the scope that wrote them, which the
    /// body reads as it reads any name of the enclosing scope.
    pub(super) fn resolve_functions(
        &self,
        asm: &PolydatAssembler,
        expr: &Expr,
    ) -> Result<Expr, String> {
        let walk = |e: &Expr| self.resolve_functions(asm, e);
        Ok(match expr {
            // A function with no argument written, a variadic node or a
            // function of no parameters by name, is passed on by its
            // name, which the body's compile resolves as the program's
            // does.
            Expr::Ident(name, span)
                if self.is_function(name) && self.functions[name].fun.args.is_empty() =>
            {
                Expr::Ident(self.functions[name].fun.callee.clone(), *span)
            }
            Expr::Ident(name, _) if self.is_function(name) => {
                let fun = &self.functions[name].fun;
                self.resolve_functions(
                    asm,
                    &Expr::Call(CallExpr {
                        func: fun.callee.clone(),
                        args: fun.args.clone(),
                        span: super::binding::expr_span(expr),
                    }),
                )?
            }
            Expr::Call(call) if is_by_name(call) => Expr::Ident(call.func.clone(), call.span),
            Expr::Call(call)
                if self.is_function(&call.func) && self.functions[&call.func].fun.variadic =>
            {
                let bound = &self.functions[&call.func];
                let mut call = call.clone();
                call.func = bound.fun.callee.clone();
                for a in call.args.iter_mut() {
                    let inner = match a {
                        Arg::Positional(e) | Arg::Named(_, e) => e,
                    };
                    *inner = walk(inner)?;
                }
                self.answer_per_call(asm, bound, call, true)?
            }
            Expr::Call(call) if self.is_function(&call.func) => {
                let bound = &self.functions[&call.func];
                let params: Vec<super::call_args::Param<'_>> = bound
                    .fun
                    .open
                    .iter()
                    .map(|o| super::call_args::Param {
                        name: &o.name,
                        required: true,
                        default: None,
                    })
                    .collect();
                let matched = super::call_args::match_args(
                    &bound.param,
                    call.span,
                    &params,
                    false,
                    false,
                    &call.args,
                )
                .map_err(|e| {
                    format!(
                        "{e}; `{}` is the function parameter {} of `{}` (module_system.md §8)",
                        bound.param,
                        bound.ty.to_text(),
                        bound.module
                    )
                })?;
                for (k, value) in matched.iter().enumerate() {
                    if let Some(value) = value {
                        self.check_function_argument(asm, bound, call, k, value, true)?;
                    }
                }
                let values: Vec<Expr> = matched.iter().map(|m| m.cloned().unwrap()).collect();
                let applied = apply_function(&bound.fun, &values, call.span);
                if bound.fun.answers_per_call()
                    && let Expr::Call(resolved) = self.resolve_functions(asm, &applied)?
                {
                    return self.answer_per_call(asm, bound, resolved, true);
                }
                let applied = match (&bound.fun.result, bound.ty.result.as_ref()) {
                    (Shape::Value(given), Shape::Value(declared)) if given != declared => {
                        Expr::Cast(Box::new(applied), *declared, call.span)
                    }
                    _ => applied,
                };
                self.resolve_functions(asm, &applied)?
            }
            Expr::Call(call) => {
                let mut call = call.clone();
                for a in call.args.iter_mut() {
                    let inner = match a {
                        Arg::Positional(e) | Arg::Named(_, e) => e,
                    };
                    *inner = walk(inner)?;
                }
                Expr::Call(call)
            }
            Expr::BinOp(l, op, r) => Expr::BinOp(Box::new(walk(l)?), *op, Box::new(walk(r)?)),
            Expr::UnaryNeg(e, s) => Expr::UnaryNeg(Box::new(walk(e)?), *s),
            Expr::UnaryBitNot(e, s) => Expr::UnaryBitNot(Box::new(walk(e)?), *s),
            Expr::Cast(e, t, s) => Expr::Cast(Box::new(walk(e)?), *t, *s),
            Expr::ArrayLit(items, s) => {
                Expr::ArrayLit(items.iter().map(walk).collect::<Result<Vec<_>, _>>()?, *s)
            }
            Expr::Member { base, member, span } => Expr::member(walk(base)?, member.clone(), *span),
            other => other.clone(),
        })
    }

    /// `statements` with each function argument written by name in the
    /// canonical form of a call with a hole for each parameter
    /// (module_system.md §8): `twice(scale, v)` is `twice(scale(k: _, x:
    /// _), v)`, the function of all of `scale`'s parameters in order, and
    /// a library node's are its wire parameters, so one with a constant
    /// is a partial application that fills it. A variadic node, and a
    /// function with no such parameter, is the call [`by_name_call`]
    /// writes ([`Self::function_by_name`]). A name in a function
    /// position is a function, not a wire the scope reads, so the
    /// canonical form reads nothing of the scope. A name among `params`,
    /// a function parameter of the module whose body this is, is passed
    /// on as written, and so is any other name the scope declares, a
    /// value its compile refuses there.
    pub(super) fn canonical_function_args(
        &mut self,
        statements: &[Statement],
        params: &[String],
    ) -> Vec<Statement> {
        let mut own: Vec<String> = params.to_vec();
        for s in statements {
            match s {
                Statement::Binding(b) => own.extend(b.targets.iter().cloned()),
                Statement::InputDecl(d) => own.push(d.name.clone()),
                Statement::ExternPort(p) => own.push(p.name.clone()),
                Statement::Tile(t) => own.push(t.name.clone()),
                Statement::Cursor(c) => own.push(c.name.clone()),
                _ => {}
            }
        }
        let params = own.as_slice();
        statements
            .iter()
            .map(|s| match s {
                Statement::Binding(b) => {
                    let mut b = b.clone();
                    b.value = self.canonical_expr(&b.value, params);
                    Statement::Binding(b)
                }
                // A tile's holes and branch conditions are expressions of
                // the scope the tile stands in, so a function argument
                // there is written the same way (polytile.md §4).
                Statement::Tile(t) => {
                    let mut t = t.clone();
                    t.pieces = self.canonical_pieces(&t.pieces, params);
                    Statement::Tile(t)
                }
                other => other.clone(),
            })
            .collect()
    }

    /// `pieces` with each hole's expression and each branch's condition
    /// in the tile's own scope written as [`Self::canonical_expr`]
    /// writes a binding's value. A projection body is a program of its
    /// own, whose compile writes its pieces in its own scope.
    fn canonical_pieces(&mut self, pieces: &[TilePiece], params: &[String]) -> Vec<TilePiece> {
        pieces
            .iter()
            .map(|piece| match piece {
                TilePiece::Hole(h) => {
                    let mut h = h.clone();
                    h.expr = self.canonical_expr(&h.expr, params);
                    TilePiece::Hole(h)
                }
                TilePiece::Branch {
                    cond,
                    then,
                    otherwise,
                    span,
                } => TilePiece::Branch {
                    cond: self.canonical_expr(cond, params),
                    then: self.canonical_pieces(then, params),
                    otherwise: otherwise.as_ref().map(|o| self.canonical_pieces(o, params)),
                    span: *span,
                },
                TilePiece::Static(_) | TilePiece::Projection { .. } => piece.clone(),
            })
            .collect()
    }

    fn canonical_expr(&mut self, expr: &Expr, params: &[String]) -> Expr {
        let mut walk = |e: &Expr| self.canonical_expr(e, params);
        match expr {
            Expr::Call(call) => {
                let mut call = call.clone();
                for a in call.args.iter_mut() {
                    let inner = match a {
                        Arg::Positional(e) | Arg::Named(_, e) => e,
                    };
                    *inner = walk(inner);
                }
                for i in self.function_positions(&call) {
                    let inner = match &mut call.args[i] {
                        Arg::Positional(e) | Arg::Named(_, e) => e,
                    };
                    if let Expr::Ident(name, span) = inner
                        && !params.contains(name)
                        && let Some(canonical) = self.function_by_name(name, *span)
                    {
                        *inner = canonical;
                    }
                }
                Expr::Call(call)
            }
            Expr::BinOp(l, op, r) => {
                let l = walk(l);
                Expr::BinOp(Box::new(l), *op, Box::new(walk(r)))
            }
            Expr::UnaryNeg(e, s) => Expr::UnaryNeg(Box::new(walk(e)), *s),
            Expr::UnaryBitNot(e, s) => Expr::UnaryBitNot(Box::new(walk(e)), *s),
            Expr::Cast(e, t, s) => Expr::Cast(Box::new(walk(e)), *t, *s),
            Expr::ArrayLit(items, s) => Expr::ArrayLit(items.iter().map(&mut walk).collect(), *s),
            Expr::Member { base, member, span } => Expr::Member {
                base: Box::new(walk(base)),
                member: member.clone(),
                span: *span,
            },
            other => other.clone(),
        }
    }

    /// The canonical call of the function named `name`, when it names a
    /// module or a library node (module_system.md §8): a hole, by name,
    /// for each of a formal module's parameters and each of a node's
    /// wire parameters. A variadic node, and a function with no such
    /// parameter, a module of none or a node of constants alone, is the
    /// call [`by_name_call`] writes, which takes the shape of the
    /// function type it is passed to. `None` for a name that is neither.
    pub(super) fn function_by_name(&mut self, name: &str, span: Span) -> Option<Expr> {
        let hole = |p: &str| Arg::Named(p.to_string(), Expr::Hole { alias: None, span });
        let node = super::registry::lookup(name).filter(|_| !self.has_known_module(name));
        if node.is_some_and(|sig| sig.is_variadic()) {
            return Some(Expr::Call(by_name_call(name, span)));
        }
        let args: Vec<Arg> = match node {
            Some(sig) => sig
                .params
                .iter()
                .filter(|p| !p.slot_type.is_const())
                .map(|p| hole(p.name))
                .collect(),
            None => {
                let module = self.resolve_module(name).ok()??.clone();
                if !module.is_formal {
                    return None;
                }
                module.inputs.iter().map(|p| hole(p)).collect()
            }
        };
        if args.is_empty() {
            return Some(Expr::Call(by_name_call(name, span)));
        }
        Some(Expr::Call(CallExpr {
            func: name.to_string(),
            args,
            span,
        }))
    }

    /// Refuse a body of `module` that reads one of its function
    /// parameters `fn_params` as a value (module_system.md §8): a
    /// function parameter is called, or passed by name to a module's
    /// function parameter, and is never stored in a wire, an output, a
    /// list or a cell.
    pub(super) fn refuse_function_values(
        &mut self,
        module: &str,
        line: Option<usize>,
        fn_params: &[String],
        statements: &[Statement],
    ) -> Result<(), String> {
        if fn_params.is_empty() {
            return Ok(());
        }
        let refusal = |param: &str, statement: String, at: Span| {
            let declared = line.map(|l| format!(" (line {l})")).unwrap_or_default();
            format!(
                "line {}, col {}: module `{module}`{declared}: its parameter `{param}` is a \
                 function, and `{statement}` reads it as a value; a function is called, or passed \
                 to a module's function parameter, and is never stored in a wire, an output, a \
                 list or a cell (module_system.md §8)",
                at.line, at.col
            )
        };
        for stmt in statements {
            match stmt {
                Statement::Binding(b) => {
                    if let Some(param) = self.value_use(&b.value, fn_params, false) {
                        let shown = format!(
                            "{} := {}",
                            b.targets.join(", "),
                            super::pprint::pp_expr(&b.value)
                        );
                        return Err(refusal(&param, shown, b.span));
                    }
                }
                Statement::Tile(t) => {
                    let mut reads = BTreeSet::new();
                    tile_names(&t.pieces, &mut reads);
                    if let Some(param) = fn_params.iter().find(|p| reads.contains(*p)) {
                        return Err(refusal(param, format!("tile {}", t.name), t.span));
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// The function parameter among `fn_params` that `expr` reads as a
    /// value, if any: a name anywhere but as the argument of a module's
    /// function parameter (`taken`).
    fn value_use(&mut self, expr: &Expr, fn_params: &[String], taken: bool) -> Option<String> {
        match expr {
            Expr::Ident(name, _) if !taken && fn_params.contains(name) => Some(name.clone()),
            Expr::FieldAccess { source, .. } => {
                let root = source.split("__").next().unwrap_or(source);
                fn_params.iter().find(|p| *p == root).cloned()
            }
            Expr::Call(call) => {
                let positions = self.function_positions(call);
                call.args.iter().enumerate().find_map(|(i, a)| {
                    self.value_use(arg_expr(a), fn_params, positions.contains(&i))
                })
            }
            Expr::BinOp(l, _, r) => self
                .value_use(l, fn_params, false)
                .or_else(|| self.value_use(r, fn_params, false)),
            Expr::UnaryNeg(e, _)
            | Expr::UnaryBitNot(e, _)
            | Expr::Cast(e, _, _)
            | Expr::Member { base: e, .. } => self.value_use(e, fn_params, false),
            Expr::ArrayLit(items, _) => items
                .iter()
                .find_map(|e| self.value_use(e, fn_params, false)),
            Expr::StringLit(..) => {
                let mut reads = BTreeSet::new();
                super::refs::collect_expr_refs(expr, &mut reads);
                fn_params.iter().find(|p| reads.contains(*p)).cloned()
            }
            _ => None,
        }
    }

    /// Refuse the module `module`, called at `span`, when it reaches
    /// itself (module_system.md §8): through the modules its body calls,
    /// or through a module it passes as a function argument, a call with
    /// holes. A module is inlined where it is called, and a function
    /// argument where its parameter is called, so either kind of
    /// recursion has no end. A module found to reach nothing of itself is
    /// remembered, so each is walked once per compile.
    pub(super) fn refuse_recursion(&mut self, module: &str, span: Span) -> Result<(), String> {
        if self.acyclic_modules.contains(module) {
            return Ok(());
        }
        let mut path: Vec<(String, bool)> = vec![(module.to_string(), false)];
        if let Some(cycle) = self.cycle_from(module, module, &mut path, &mut BTreeSet::new()) {
            let through_function = cycle.iter().any(|(_, f)| *f);
            let shown = cycle
                .iter()
                .map(|(m, f)| {
                    if *f {
                        format!("`{m}` (as a function)")
                    } else {
                        format!("`{m}`")
                    }
                })
                .collect::<Vec<_>>()
                .join(" → ");
            let line = self
                .module_cache
                .get(module)
                .and_then(|m| m.line)
                .map(|l| format!(" (line {l})"))
                .unwrap_or_default();
            return Err(if through_function {
                format!(
                    "line {}, col {}: module `{module}`{line} reaches itself through a function \
                     argument: {shown}; a function argument is inlined where its parameter is \
                     called, so recursion through function parameters has no end, as a module's \
                     through its calls has none (module_system.md §8)",
                    span.line, span.col
                )
            } else {
                format!(
                    "line {}, col {}: module `{module}`{line} calls itself: {shown}; a module is \
                     inlined where it is called, so one that reaches itself has no end \
                     (module_system.md §5)",
                    span.line, span.col
                )
            });
        }
        self.acyclic_modules.insert(module.to_string());
        Ok(())
    }

    /// The path from `from` back to `target` through the modules `from`'s
    /// body calls or passes as functions, each step marked whether it is
    /// a function argument; `None` when there is none.
    fn cycle_from(
        &mut self,
        from: &str,
        target: &str,
        path: &mut Vec<(String, bool)>,
        seen: &mut BTreeSet<String>,
    ) -> Option<Vec<(String, bool)>> {
        if !seen.insert(from.to_string()) {
            return None;
        }
        let module = self.resolve_module(from).ok()??.clone();
        let mut callees: Vec<(String, bool)> = Vec::new();
        let own: BTreeSet<String> = module
            .statements
            .iter()
            .flat_map(|s| match s {
                Statement::Binding(b) => b.targets.clone(),
                _ => Vec::new(),
            })
            .chain(module.inputs.iter().cloned())
            .collect();
        for stmt in &module.statements {
            if let Statement::Binding(b) = stmt {
                called_modules(&b.value, &module.inputs, &own, false, &mut callees);
            }
        }
        for (callee, as_function) in callees {
            if self.acyclic_modules.contains(&callee) {
                continue;
            }
            let is_module = self.has_known_module(&callee)
                || (super::registry::lookup(&callee).is_none()
                    && matches!(self.resolve_module(&callee), Ok(Some(_))));
            if !is_module {
                continue;
            }
            path.push((callee.clone(), as_function));
            if callee == target {
                return Some(path.clone());
            }
            if let Some(found) = self.cycle_from(&callee, target, path, seen) {
                return Some(found);
            }
            path.pop();
        }
        None
    }
}

/// The call of `fun` with `values` in its holes, in the order its open
/// parameters are written: each hole's argument keeps its name, or its
/// position, and takes the value.
pub(super) fn apply_function(fun: &FnArg, values: &[Expr], span: Span) -> Expr {
    let mut args = fun.args.clone();
    for (open, value) in fun.open.iter().zip(values) {
        args[open.arg] = match &args[open.arg] {
            Arg::Named(name, _) => Arg::Named(name.clone(), value.clone()),
            Arg::Positional(_) => Arg::Positional(value.clone()),
        };
    }
    Expr::Call(CallExpr {
        func: fun.callee.clone(),
        args,
        span,
    })
}

/// The names `expr` calls, or passes where a function may be taken (a
/// call with holes, or a bare name as a call's argument that is not one
/// of the scope's own `own` names), each marked whether it is passed as
/// a function. `params` are the module's parameters, whose calls are of
/// a function parameter, not of a module.
fn called_modules(
    expr: &Expr,
    params: &[String],
    own: &BTreeSet<String>,
    as_function: bool,
    out: &mut Vec<(String, bool)>,
) {
    match expr {
        Expr::Call(call) => {
            let partial = has_hole(call);
            if !params.contains(&call.func) {
                out.push((call.func.clone(), as_function || partial));
            }
            for a in &call.args {
                match arg_expr(a) {
                    Expr::Ident(name, _) if !own.contains(name) => out.push((name.clone(), true)),
                    // A filled argument is a value of the scope, its
                    // calls ordinary ones.
                    e => called_modules(e, params, own, false, out),
                }
            }
        }
        Expr::BinOp(l, _, r) => {
            called_modules(l, params, own, false, out);
            called_modules(r, params, own, false, out);
        }
        Expr::UnaryNeg(e, _)
        | Expr::UnaryBitNot(e, _)
        | Expr::Cast(e, _, _)
        | Expr::Member { base: e, .. } => called_modules(e, params, own, false, out),
        Expr::ArrayLit(items, _) => {
            for e in items {
                called_modules(e, params, own, false, out);
            }
        }
        _ => {}
    }
}

/// The names a tile's holes, branch conditions and projection sources
/// read, into `out`.
fn tile_names(pieces: &[TilePiece], out: &mut BTreeSet<String>) {
    for piece in pieces {
        match piece {
            TilePiece::Static(_) => {}
            TilePiece::Hole(h) => super::refs::collect_expr_refs(&h.expr, out),
            TilePiece::Branch {
                cond,
                then,
                otherwise,
                ..
            } => {
                super::refs::collect_expr_refs(cond, out);
                tile_names(then, out);
                if let Some(o) = otherwise {
                    tile_names(o, out);
                }
            }
            TilePiece::Projection { body, .. } => tile_names(body, out),
        }
    }
}
