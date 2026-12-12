// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The compiler's half of constants fixed when a kernel is initialized
//! (polydat_grammar.md §8; the runtime's half is [`crate::kernel::late`]).
//!
//! A constant parameter whose argument has no value when the program is
//! built, but one fixed for the kernel's life (a `const` over an
//! `extern`, a `for` body's tuple value or cascaded value), is a late
//! constant.
//! - A **state** parameter, every one a node does not mark, takes it:
//!   the call builds its node from a placeholder for typing only, and
//!   stands a [`LateNode`](crate::library::late::LateNode) in for it, so
//!   one program image serves every value.
//! - A **build-only** parameter ([`ConstKind::Build`]) refuses it,
//!   saying why the value has to be known when the program is built.

use crate::ast::{SlotType, Value};
use crate::dsl::ast::{Arg, CallExpr, Expr};
use crate::dsl::factory::ConstArg;
use crate::dsl::lexer::Span;
use crate::dsl::registry::ConstKind;
use crate::kernel::late::{Site, SiteRead};

use super::compile::Compiler;

/// What [`Compiler::fixed_at_init`] does at a `const` the expression
/// reads whose value is fixed only at initialization.
#[derive(Clone, Copy)]
enum Through<'a> {
    /// Inline its expression, down to the inputs it reads: the value
    /// the inputs' declared defaults give, which types the node.
    Inline,
    /// Read its own slot, which its one evaluation fills when the
    /// kernel is initialized (the enclosing scope's value where it
    /// gives `None`): what the kernel computes the value from. A const
    /// the assembler does not hold as one is inlined.
    Read(&'a crate::compile::assembly::PolydatAssembler),
}

/// Initialize `kernel` when its program has a state constant fixed only
/// at initialization: what a public compile entry point does before it
/// hands a kernel back, as every build of a program with none
/// initializes it. Such a program's build leaves its kernel
/// uninitialized, so the late values are validated and set before any
/// const is evaluated.
pub(crate) fn initialized<K: crate::Kernel + ?Sized>(
    kernel: &mut K,
) -> Result<(), crate::KernelError> {
    if crate::kernel::KernelInternals::late_state(kernel, crate::kernel::SEAL).is_some() {
        kernel.init()?;
    }
    Ok(())
}

/// The constants a node is built from, for typing alone, in place of a
/// value it takes only at initialization: the parameter's declared
/// example first, then values most constraints admit. The first the
/// node accepts is the placeholder; no kernel runs it.
fn placeholders(slot: SlotType, example: &str) -> Vec<ConstArg> {
    let mut out = Vec::new();
    if let Ok(Some(literal)) = super::lexer::lex(example)
        .and_then(super::parser::parse_expression)
        .map(|e| match e {
            Expr::IntLit(v, _) => Some(ConstArg::Int(v)),
            Expr::FloatLit(v, _) => Some(ConstArg::Float(v)),
            Expr::StringLit(s, _) => Some(ConstArg::Str(s)),
            Expr::BoolLit(b, _) => Some(ConstArg::Bool(b)),
            _ => None,
        })
    {
        out.push(literal);
    }
    out.extend([
        ConstArg::Int(1),
        ConstArg::Int(2),
        ConstArg::Int(16),
        ConstArg::Int(1024),
        ConstArg::Int(0),
        ConstArg::Float(0.5),
        ConstArg::Float(1.0),
        ConstArg::Float(0.0),
        ConstArg::Str("a".to_string()),
        ConstArg::Str(String::new()),
        ConstArg::Bool(false),
        ConstArg::Bool(true),
    ]);
    out.retain(|c| c.fits(slot));
    out
}

/// A state constant whose value is fixed only at initialization, as the
/// call that takes it records it.
pub(super) struct LateConst {
    /// Its index among the call's constants.
    pub(super) index: usize,
    /// The parameter it fills.
    pub(super) parameter: String,
    /// The parameter's slot type.
    pub(super) slot: SlotType,
    /// The constants the call tries for it while it builds the node for
    /// typing, in order.
    pub(super) placeholders: Vec<ConstArg>,
    /// How its value is computed from the kernel's inputs.
    pub(super) site: Site,
}

impl Compiler {
    /// The placeholder a constant parameter of `func` takes for `expr`
    /// when `expr` has no value when the program is built but one fixed
    /// for the kernel's life (polydat_grammar.md §8), with how its value
    /// is computed; `None` for an argument with a value at build, or
    /// none fixed for the kernel's life, which
    /// [`Self::known_constant`] takes or refuses.
    ///
    /// A build-only parameter (`kind` [`ConstKind::Build`]) refuses it,
    /// naming why, as does a parameter that takes a list (`takes_list`):
    /// a list slot, or the repeating last constant of a variadic
    /// signature, whose elements are the node's trailing constants.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn late_constant(
        &mut self,
        asm: &crate::compile::assembly::PolydatAssembler,
        func: &str,
        param: &str,
        slot: SlotType,
        takes_list: bool,
        kind: ConstKind,
        example: &str,
        expr: &Expr,
        at: Span,
        index: usize,
    ) -> Result<Option<(ConstArg, LateConst)>, String> {
        if super::binding::is_const_literal(expr)
            || matches!(expr, Expr::ArrayLit(..))
            || self.constant_value(expr).is_some()
        {
            return Ok(None);
        }
        let mut reads = Vec::new();
        let Some(inlined) = self.fixed_at_init(expr, Through::Inline, false, 0, &mut reads) else {
            return Ok(None);
        };
        if reads.is_empty() {
            return Ok(None);
        }
        // What the kernel reads it from: the consts it reads by their
        // own slots, the inputs a binder writes directly.
        let mut site_reads = Vec::new();
        let site_text = self
            .fixed_at_init(expr, Through::Read(asm), false, 0, &mut site_reads)
            .map(|e| super::pprint::pp_expr(&e))
            .ok_or_else(|| {
                format!(
                    "internal error: `{}` is fixed at initialization, but what it reads is not",
                    super::pprint::pp_expr(expr)
                )
            })?;
        let shown = super::pprint::pp_expr(expr);
        let refuse = |why: &str| {
            Err(format!(
                "line {}, col {}: {func}: {param} takes a value known when the program is built \
                 ({why}), and `{shown}` is fixed only when the kernel is initialized",
                at.line, at.col
            ))
        };
        if let ConstKind::Build(why) = kind {
            return refuse(why);
        }
        if takes_list {
            return refuse(
                "a list's elements are the node's trailing constants, so its length is how \
                 many constants the node is built with",
            );
        }
        if !self.late_ok {
            return Err(format!(
                "line {}, col {}: {func}: {param} takes `{shown}`, which is fixed only when a \
                 kernel is initialized, and this program is assembled with no kernel to \
                 initialize; a constant parameter here takes a value known when the program \
                 is built",
                at.line, at.col
            ));
        }
        // The value the inputs' declared defaults give, where they all
        // have one, types the node best: a spec a node parses is one it
        // accepts.
        let mut placeholders = placeholders(slot, example);
        let defaults: Option<Vec<(String, Value)>> = reads
            .iter()
            .enumerate()
            .map(|(i, read)| {
                asm.input_default(read.name())
                    .filter(|v| !matches!(v, Value::None))
                    .map(|v| {
                        (
                            format!("{}{i}", crate::kernel::interp::OPERAND_PREFIX),
                            v.clone(),
                        )
                    })
            })
            .collect();
        if let Some(operands) = defaults {
            let text = super::pprint::pp_expr(&inlined);
            let value = match operands.as_slice() {
                [(name, value)] if text == *name => Some(value.clone()),
                _ => {
                    let bound = crate::kernel::interp::BoundOperands { text, operands };
                    crate::dsl::compile::eval_bound_expr_for(
                        &bound,
                        &crate::kernel::CompileLedger::new(),
                        &crate::dsl::compile::BoundKernels::new(),
                    )
                    .ok()
                }
            };
            if let Some(c) = value.and_then(|v| crate::library::late::const_arg_of(&v, slot).ok())
                && c.fits(slot)
            {
                placeholders.insert(0, c);
            }
        }
        let Some(first) = placeholders.first().cloned() else {
            return Err(format!(
                "line {}, col {}: {func}: {param} takes `{shown}`, which is fixed only when the \
                 kernel is initialized, and a {} parameter has no value to type the node with",
                at.line,
                at.col,
                slot.type_name()
            ));
        };
        Ok(Some((
            first,
            LateConst {
                index,
                parameter: param.to_string(),
                slot,
                placeholders,
                site: Site {
                    node: func.to_string(),
                    parameter: param.to_string(),
                    text: site_text,
                    reads: site_reads,
                },
            },
        )))
    }

    /// Build a node whose constants include `late` ones, for typing,
    /// with `build`: with each placeholder in turn until the node
    /// accepts one.
    pub(super) fn build_with_late<T>(
        &mut self,
        consts: &mut [ConstArg],
        late: &[LateConst],
        mut build: impl FnMut(&[ConstArg]) -> Result<T, String>,
    ) -> Result<T, String> {
        let first = match build(consts) {
            Ok(node) => return Ok(node),
            Err(e) if late.is_empty() => return Err(e),
            Err(e) => e,
        };
        let tries = late.iter().map(|l| l.placeholders.len()).max().unwrap_or(0);
        for k in 1..tries {
            for l in late {
                if let Some(c) = l.placeholders.get(k).or(l.placeholders.last()) {
                    consts[l.index] = c.clone();
                }
            }
            if let Ok(node) = build(consts) {
                return Ok(node);
            }
        }
        Err(first)
    }

    /// `node`, built for typing for the call of `func` whose state
    /// constants `late` are fixed only when the kernel is initialized,
    /// as a [`LateNode`](crate::library::late::LateNode): the node is
    /// built for each kernel's values from a memo the program keeps, and
    /// the kernel's initialization writes the node's number into an
    /// input slot of the kernel's own, and, where the node lowers to
    /// native code on the engine being built, each of its native
    /// constants into a slot after it, which native code reads. The
    /// wires it adds are pushed onto `wire_refs`, and the constants are
    /// recorded for the kernel's initialization.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn wrap_late(
        &mut self,
        asm: &mut crate::compile::assembly::PolydatAssembler,
        func: &str,
        node: Box<dyn crate::ast::PolydatNode>,
        late: &[LateConst],
        wire_refs: &mut Vec<crate::compile::assembly::WireRef>,
        wire_types: &[crate::ast::PortType],
        consts: &[ConstArg],
    ) -> Box<dyn crate::ast::PolydatNode> {
        use crate::ast::PortType;
        use crate::library::late::{LateMemo, LateNode, LateParam, LateRecipe};
        let own = wire_refs.len();
        let memo = LateMemo::new(LateRecipe {
            func: func.to_string(),
            wires: wire_refs.clone(),
            wire_types: wire_types.to_vec(),
            consts: consts.to_vec(),
            late: late
                .iter()
                .map(|l| LateParam {
                    index: l.index,
                    parameter: l.parameter.clone(),
                    slot: l.slot,
                })
                .collect(),
            context: self.build_context(),
        });
        let native = crate::library::late::native_constants(node.as_ref(), self.target_engine);
        let tag = self.anon_counter;
        self.anon_counter += 1;
        // The number of the kernel's node, then each of its native
        // constants: inputs only initialization writes, as a const's
        // captured value is.
        let key = format!("__late_{tag}");
        asm.add_input(
            &key,
            Value::U64(crate::library::late::UNSET),
            PortType::U64,
            crate::kernel::InputKind::Const,
        );
        wire_refs.push(crate::compile::assembly::WireRef::input(&key));
        let mut slots = Vec::with_capacity(native);
        for j in 0..native {
            let name = format!("__late_{tag}_{j}");
            asm.add_input(
                &name,
                Value::U64(0),
                PortType::U64,
                crate::kernel::InputKind::Const,
            );
            wire_refs.push(crate::compile::assembly::WireRef::input(&name));
            slots.push(name);
        }
        let consts: Vec<String> = late
            .iter()
            .flat_map(|l| &l.site.reads)
            .filter_map(|r| match r {
                SiteRead::Const(name) => Some(name.clone()),
                SiteRead::Input(_) => None,
            })
            .collect();
        asm.mark_late_reads(&key, consts);
        self.state_sites.push(crate::kernel::late::StateSite {
            sites: late.iter().map(|l| l.site.clone()).collect(),
            memo: memo.clone(),
            key,
            slots,
        });
        Box::new(LateNode::new(node, memo, own, native))
    }

    /// Record the late state constants the program this compiler built
    /// has on `kernel`, its program, which its kernels then set when
    /// they are initialized; nothing for a program with none.
    pub(super) fn mark_late<K: crate::Kernel + ?Sized>(&self, kernel: &mut K) {
        if self.state_sites.is_empty() {
            return;
        }
        crate::kernel::KernelInternals::set_late_state(
            kernel,
            crate::kernel::SEAL,
            crate::kernel::late::LateState::new(self.state_sites.clone()),
        );
    }

    /// `expr` with every value it reads renamed to the operand
    /// `__operand_<i>`, the `i`th of `reads`, when its value is fixed
    /// for the kernel's life: it reads literals, consts, library nodes of
    /// those, and inputs that are fixed at initialization — any extern a
    /// `const` reads, which the const captures then, and an extern with
    /// no default, the kind a binder or a traversal writes before
    /// initialization (a `for` body's tuple value or cascaded value),
    /// read directly. A const known when the program is built is
    /// inlined; one fixed only at initialization is inlined or read by
    /// its slot as `through` says. `None` for an expression that reads
    /// anything else: an input that moves per cycle, an extern a host
    /// may set at any time, a binding that is not a const, a module, a
    /// projection.
    fn fixed_at_init(
        &self,
        expr: &Expr,
        through: Through<'_>,
        in_const: bool,
        depth: usize,
        reads: &mut Vec<SiteRead>,
    ) -> Option<Expr> {
        // As deep as `with_consts_inlined` follows a chain of consts.
        const DEPTH: usize = 32;
        if depth > DEPTH {
            return None;
        }
        let inline = |e: &Expr, reads: &mut Vec<SiteRead>| {
            self.fixed_at_init(e, through, in_const, depth + 1, reads)
        };
        let operand = |read: SiteRead, reads: &mut Vec<SiteRead>, span| {
            let i = match reads.iter().position(|r| *r == read) {
                Some(i) => i,
                None => {
                    reads.push(read);
                    reads.len() - 1
                }
            };
            Expr::Ident(
                format!("{}{i}", crate::kernel::interp::OPERAND_PREFIX),
                span,
            )
        };
        Some(match expr {
            Expr::IntLit(..) | Expr::FloatLit(..) | Expr::BoolLit(..) => expr.clone(),
            Expr::StringLit(s, _) if !s.contains('{') => expr.clone(),
            Expr::Ident(name, span) => {
                if let Some(bound) = self.const_exprs.get(name) {
                    if let Through::Read(asm) = through {
                        // A const that reads nothing fixed at
                        // initialization is known at build, and inlined.
                        let mut own = Vec::new();
                        self.fixed_at_init(bound, Through::Inline, true, depth + 1, &mut own)?;
                        if !own.is_empty() && asm.is_const_output(name) {
                            return Some(operand(SiteRead::Const(name.clone()), reads, *span));
                        }
                    }
                    return self.fixed_at_init(bound, through, true, depth + 1, reads);
                }
                let fixed = self.scope_externs.contains(name)
                    && !self.cell_externs.contains(name)
                    && (in_const || self.fixed_externs.contains(name));
                if !fixed {
                    return None;
                }
                operand(SiteRead::Input(name.clone()), reads, *span)
            }
            Expr::Call(call)
                if !self.has_known_module(&call.func)
                    && super::registry::lookup(&call.func).is_some() =>
            {
                let mut args = Vec::with_capacity(call.args.len());
                for a in &call.args {
                    args.push(match a {
                        Arg::Positional(e) => Arg::Positional(inline(e, reads)?),
                        Arg::Named(n, e) => Arg::Named(n.clone(), inline(e, reads)?),
                    });
                }
                Expr::Call(CallExpr {
                    func: call.func.clone(),
                    args,
                    span: call.span,
                })
            }
            Expr::BinOp(l, op, r) => {
                let l = inline(l, reads)?;
                let r = inline(r, reads)?;
                Expr::BinOp(Box::new(l), *op, Box::new(r))
            }
            Expr::UnaryNeg(e, span) => Expr::UnaryNeg(Box::new(inline(e, reads)?), *span),
            Expr::UnaryBitNot(e, span) => Expr::UnaryBitNot(Box::new(inline(e, reads)?), *span),
            Expr::Cast(e, ty, span) => Expr::Cast(Box::new(inline(e, reads)?), *ty, *span),
            _ => return None,
        })
    }
}
