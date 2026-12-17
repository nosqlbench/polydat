// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Module resolution subsystem for the Polydat DSL compiler.
//!
//! Handles locating, parsing, and caching `.polydat` module files so the
//! compiler can inline them at call sites.  Resolution order:
//!
//! 1. In-process cache (already-resolved modules)
//! 2. `<name>.polydat` in the workload-local `source_dir`
//! 3. Any `.polydat` file in `source_dir` that exports a binding named `<name>`
//! 4. The same two searches repeated for each library path
//!    (`CompileOptions::lib_paths`, the binary's `--lib`)
//! 5. The embedded standard library

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::compile::assembly::{PolydatAssembler, WireRef};
use crate::dsl::ast::*;
use crate::dsl::lexer;
use crate::dsl::parser;
use crate::dsl::validate::collect_references;

use super::compile::{Compiler, STDLIB_MODULES};
use super::records::{MemberValue, RecordType, RecordValue, Shape};

/// A resolved Polydat module ready for inlining.
#[derive(Clone)]
pub(super) struct ResolvedModule {
    /// Input parameter names (from formal signature or inferred).
    pub(super) inputs: Vec<String>,
    /// Input parameter types, as the signature writes them (a keyword,
    /// an alias, or a record type); `None` for a compatibility module's
    /// inferred inputs.
    pub(super) input_types: Vec<Option<TypeExpr>>,
    /// Output binding names (from formal signature or last binding).
    pub(super) outputs: Vec<String>,
    /// Output types, from a formal signature; `None` for an output
    /// declared with no type (a compatibility module's), which keeps the
    /// type its body answers. A declared type is the module's contract:
    /// the body's answer reaches the caller as it
    /// ([`Compiler::try_inline_module`], module_system.md §4).
    pub(super) output_types: Vec<Option<TypeExpr>>,
    /// The `type` declarations of the file that defines the module, by
    /// name, which its signature's aliases resolve against first
    /// (type_system.md §8).
    pub(super) aliases: std::collections::HashMap<String, TypeExpr>,
    /// Whether this module has a formal typed signature.
    pub(super) is_formal: bool,
    /// The line of the module's definition in the source that defines
    /// it, for a formal module; `None` for a compatibility module.
    pub(super) line: Option<usize>,
    /// The file that defines the module, as a refusal names it
    /// (`reducers.polydat`), when that is not the program's own source:
    /// a module of the embedded library or of a file
    /// [`Compiler::resolve_module`] found. A refusal raised in its body
    /// names the program's call of it ([`Compiler::try_inline_module`]),
    /// since a line of that file is no line of the program. `None` for a
    /// module the program defines.
    pub(super) origin: Option<String>,
    /// The module's AST statements.
    pub(super) statements: Vec<Statement>,
}

/// A module signature's types resolved ([`Compiler::module_shapes`]):
/// each parameter's and each output's, in order, `None` for an untyped
/// one.
pub(super) struct SignatureShapes {
    /// The parameters' types.
    pub(super) inputs: Vec<Option<Shape>>,
    /// The outputs' types.
    pub(super) outputs: Vec<Option<Shape>>,
}

impl Compiler {
    /// Generate a fresh anonymous node name for desugared intermediates.
    ///
    /// When a user-level binding is in scope (set by `compile_binding`),
    /// the name is prefixed with that binding's LHS so type-mismatch
    /// errors point at a recognisable source name
    /// (`overscan__anon_3`) instead of an opaque counter
    /// (`__anon_14`).
    pub(super) fn anon_name(&mut self) -> String {
        let name = match &self.current_binding {
            Some(b) => format!("{b}__anon_{}", self.anon_counter),
            None => format!("__anon_{}", self.anon_counter),
        };
        self.anon_counter += 1;
        name
    }

    /// The [`Shape`]s of a resolved module's signature: each declared
    /// type resolved against the module's own file first and this scope's
    /// aliases after (type_system.md §8); `None` for a compatibility
    /// module's untyped ones.
    pub(super) fn module_shapes(&self, module: &ResolvedModule) -> Result<SignatureShapes, String> {
        let aliases = |name: &str| {
            module
                .aliases
                .get(name)
                .cloned()
                .or_else(|| self.alias_type(name))
        };
        // An output of a stream type has no shape of a value: the call
        // binds the product stream its body's fold makes
        // ([`stream_output`]).
        let resolve = |types: &[Option<TypeExpr>]| {
            types
                .iter()
                .map(|t| {
                    t.as_ref()
                        .filter(|t| stream_output(t).is_none())
                        .map(|t| super::records::resolve_type(t, &aliases))
                        .transpose()
                })
                .collect::<Result<Vec<_>, String>>()
        };
        let outputs = resolve(&module.output_types)?;
        for (name, shape) in module.outputs.iter().zip(&outputs) {
            if let Some(Shape::Function(f)) = shape {
                return Err(format!(
                    "output `{name}` is the function type `{}`; a module answers values, and a \
                     function is never returned (module_system.md §8)",
                    f.to_text()
                ));
            }
            if let Some(Shape::Source) = shape {
                return Err(format!(
                    "output `{name}` is the comprehension type `for`; a module answers values, \
                     and a comprehension is never returned (module_system.md §8)"
                ));
            }
        }
        Ok(SignatureShapes {
            inputs: resolve(&module.input_types)?,
            outputs,
        })
    }

    /// What a call of the known module `name` answers (type_system.md
    /// §8): its one output's type, or a record of its outputs, in order,
    /// when it has several. `None` for a module this compile does not
    /// know, one whose types do not resolve, and an untyped output.
    pub(super) fn module_result_shape(&self, name: &str) -> Option<Shape> {
        let module = self.module_cache.get(name)?;
        let outputs = self.module_shapes(module).ok()?.outputs;
        match outputs.as_slice() {
            [one] => one.clone(),
            many => Some(Shape::Record(RecordType::new(
                module
                    .outputs
                    .iter()
                    .zip(many)
                    .map(|(n, s)| Some((n.clone(), s.clone()?)))
                    .collect::<Option<Vec<_>>>()?,
            ))),
        }
    }

    /// Splice a resolver between any `Str`-producing wire and any
    /// `Handle`-typed input port on a freshly built node, per the
    /// function's `default_resolver` hint (source-string call-site
    /// sugar).
    ///
    /// For each `Handle` input port:
    ///   - if the wire already produces `Handle`, leave it alone;
    ///   - if the wire produces `Str` and the function declares a
    ///     `DefaultResolver`, build the resolver
    ///     (`dataset_open(<wire>, <facet_lit>)` or
    ///     `dataset_group_open(<wire>)`), add it as an anon node, and
    ///     redirect the wire to the resolver's output;
    ///   - if the wire produces something else, leave it — the
    ///     standard type-adapter pass will report the mismatch with a
    ///     standard error.
    ///
    /// No-op if the function isn't in the registry, has no
    /// `default_resolver`, or the node has no Handle inputs.
    pub(super) fn auto_promote_handle_inputs(
        &mut self,
        asm: &mut crate::compile::assembly::PolydatAssembler,
        func_name: &str,
        node: &dyn crate::ast::PolydatNode,
        wire_refs: &mut [crate::compile::assembly::WireRef],
    ) -> Result<(), String> {
        use crate::ast::PortType;
        #[cfg(feature = "vectordata")]
        use crate::compile::assembly::WireRef;
        #[cfg(feature = "vectordata")]
        use crate::dsl::registry::DefaultResolver;
        use crate::dsl::registry::registry;
        #[cfg(feature = "vectordata")]
        use crate::library::identity::ConstStr;

        // Find the FuncSig — only some functions opt into auto-promotion.
        let resolver = registry()
            .into_iter()
            .find(|sig| sig.name == func_name)
            .and_then(|sig| sig.default_resolver);
        let resolver = match resolver {
            Some(r) => r,
            None => return Ok(()),
        };

        let meta = node.meta();
        // Walk this node's input ports. The slot/wire alignment is the
        // same as wire_refs (positional), so we iterate the wire-typed
        // ports in order to match wire_refs[i].
        let mut wire_idx = 0;
        for slot in &meta.ins {
            let port = match slot {
                crate::ast::Slot::Wire(p) => p,
                crate::ast::Slot::Const { .. } => continue,
            };
            if wire_idx >= wire_refs.len() {
                break;
            }
            // Only promote Handle inputs.
            if port.typ == PortType::Handle {
                let src = &wire_refs[wire_idx];
                let src_type = asm.wire_type(src);
                if src_type == Some(PortType::Str) {
                    // Build the resolver call as anonymous nodes.
                    let resolver_name = self.anon_name();
                    // The source-string resolvers are dataset
                    // openers from `library::vectors`, which exists
                    // only with the `vectordata` feature. Without it,
                    // auto-promotion must fail loudly — silently
                    // leaving the Str wire in place would surface as
                    // a confusing type mismatch downstream.
                    #[cfg(not(feature = "vectordata"))]
                    {
                        let _ = &resolver_name;
                        let resolver = match resolver {
                            crate::dsl::registry::DefaultResolver::Facet(facet) => {
                                format!("`dataset_open(…, \"{facet}\")`")
                            }
                            crate::dsl::registry::DefaultResolver::Group => {
                                "`dataset_group_open`".to_string()
                            }
                        };
                        return Err(format!(
                            "input '{}' of '{func_name}' needs the source-string resolver \
                             {resolver}, but polydat was built without the 'vectordata' feature",
                            port.name
                        ));
                    }
                    #[cfg(feature = "vectordata")]
                    match resolver {
                        DefaultResolver::Facet(facet) => {
                            // Anonymous facet const wire.
                            let facet_const = self.anon_name();
                            asm.add_node(
                                &facet_const,
                                Box::new(ConstStr::new(facet.to_string())),
                                vec![],
                            );
                            let resolver_node: Box<dyn crate::ast::PolydatNode> =
                                Box::new(crate::library::vectors::DatasetOpen::new());
                            asm.add_node(
                                &resolver_name,
                                resolver_node,
                                vec![src.clone(), WireRef::node(facet_const)],
                            );
                        }
                        DefaultResolver::Group => {
                            let resolver_node: Box<dyn crate::ast::PolydatNode> =
                                Box::new(crate::library::vectors::DatasetGroupOpen::new());
                            asm.add_node(&resolver_name, resolver_node, vec![src.clone()]);
                        }
                    }
                    #[cfg(feature = "vectordata")]
                    {
                        wire_refs[wire_idx] = WireRef::node(resolver_name);
                    }
                }
            }
            wire_idx += 1;
        }
        Ok(())
    }

    /// Try to resolve a function call as a Polydat module and inline it.
    ///
    /// Returns `Ok(true)` if the module was found and inlined, `Ok(false)`
    /// if no module was found, or `Err` on resolution/inlining failure.
    pub(super) fn try_inline_module(
        &mut self,
        asm: &mut PolydatAssembler,
        func_name: &str,
        caller_args: &[Arg],
        targets: &[String],
        span: crate::dsl::lexer::Span,
    ) -> Result<bool, String> {
        // Resolve the module (load + parse + cache)
        let module = match self.resolve_module(func_name)? {
            Some(m) => m.clone(),
            None => return Ok(false),
        };
        let module = &module;

        let nodes_before = asm.node_count();
        let SignatureShapes {
            inputs: input_shapes,
            outputs: output_shapes,
        } = self
            .module_shapes(module)
            .map_err(|e| format!("module '{func_name}': {e}"))?;
        let module_inputs = module.inputs.clone();
        let module_input_types = module.input_types.clone();
        let module_outputs = module.outputs.clone();
        let module_output_types = module.output_types.clone();
        let module_line = module.line;
        let module_is_formal = module.is_formal;
        // A module that reaches itself, through its calls or a function
        // argument, has no end (module_system.md §8).
        self.refuse_recursion(func_name, span)?;
        // A body binding that reads one declared below it reads it
        // lowered first, as the program's own bindings do. A function
        // argument the body writes by name is a function, not a wire it
        // reads (module_system.md §8).
        let module_stmts = super::compile::in_read_order(&module.statements)
            .map_err(|e| format!("module '{func_name}': {e}"))?;
        let module_stmts = self.canonical_function_args(&module_stmts, &module_inputs);
        // The parameters that take a function, which the body calls or
        // passes on and never reads as a value.
        let fn_params: Vec<String> = module_inputs
            .iter()
            .zip(&input_shapes)
            .filter(|(_, s)| matches!(s, Some(Shape::Function(_))))
            .map(|(n, _)| n.clone())
            .collect();

        // Module inlining is the *flatten* combinator
        // (module_system.md §5): the module's `Statement`s splice into
        // this host's DAG. The module body is still a pragma scope of
        // its own (polydat_grammar.md §14.1): its bindings, and the
        // holes and projection bodies of its tiles, compile under the
        // module's own pragmas, whatever its host declares, and the
        // host's set is restored once they are inlined, so a module's
        // pragma never reaches its host either.
        let module_pragmas = super::pragmas::PragmaSet::default().nested(&module_stmts);
        for pragma in super::pragmas::declared_in(&module_stmts) {
            self.pending_events
                .push(super::compile::pragma_event(&pragma));
        }

        // Strict mode: require all module arguments to be named
        if self.strict {
            for arg in caller_args {
                if matches!(arg, Arg::Positional(_)) {
                    return Err(format!(
                        "{}: strict mode: module `{func_name}` is called with \
                         positional arguments; name each (`param_name: value`)",
                        span,
                    ));
                }
            }
        }

        // The arguments matched to the parameters, by the rule every
        // callee's are (`call_args::match_args`): a formal module's
        // parameters are each required, and a compatibility module's
        // may fall through to a name of the caller's.
        let params: Vec<super::call_args::Param<'_>> = module_inputs
            .iter()
            .map(|name| super::call_args::Param {
                name,
                required: module_is_formal,
                default: None,
            })
            .collect();
        let matched =
            super::call_args::match_args(func_name, span, &params, false, true, caller_args)?;
        let mut arg_map: std::collections::HashMap<String, Arg> = std::collections::HashMap::new();
        for (name, arg) in module_inputs.iter().zip(&matched) {
            if let Some(e) = arg {
                arg_map.insert(name.clone(), Arg::Positional((*e).clone()));
            }
        }

        // Strict mode: require all module inputs to be provided by the caller
        if self.strict {
            for input_name in &module_inputs {
                if !arg_map.contains_key(input_name) {
                    return Err(format!(
                        "{}: strict mode: module `{func_name}`'s parameter \
                         `{input_name}` is not given; add `{input_name}: <value>`",
                        span,
                    ));
                }
            }
        }

        // A formal module is closed (module_system.md §4): its body reads
        // its parameters and its own bindings, and nothing of the scope
        // that calls it.
        if module_is_formal {
            closed_body_check(func_name, module_line, span, &module_inputs, &module_stmts)?;
            self.refuse_function_values(func_name, module_line, &fn_params, &module_stmts)?;
        }
        // A call with a hole is a function, which only a function-typed
        // parameter takes (module_system.md §8).
        for (i, input_name) in module_inputs.iter().enumerate() {
            if let Some(Arg::Positional(Expr::Call(call))) = arg_map.get(input_name)
                && !matches!(input_shapes.get(i), Some(Some(Shape::Function(_))))
            {
                self.refuse_hole_call(call)?;
            }
        }

        // What the call answers: its one output, or a record of its
        // outputs (type_system.md §8). A single output that is a record
        // destructures by its own members.
        let result_record = module_is_formal
            && (module_outputs.len() > 1
                || matches!(output_shapes.first(), Some(Some(Shape::Record(_)))));
        // Output arity check
        if module_is_formal && module_outputs.len() > 1 && targets.len() > module_outputs.len()
            || module_is_formal && !result_record && targets.len() > module_outputs.len()
        {
            return Err(format!(
                "{}: module `{func_name}` has {} output{}, and {} targets bind it",
                span,
                module_outputs.len(),
                if module_outputs.len() == 1 { "" } else { "s" },
                targets.len()
            ));
        }

        // Generate a unique prefix for this module inlining
        let prefix = format!("__{func_name}_{}_", self.anon_counter);
        self.anon_counter += 1;
        asm.mark_module_prefix(&prefix);

        // An output of a stream type (carried_folds.md §3.4.1) is the
        // module's one output, bound by one target: the body's fold
        // binds that target, which is then the product stream.
        let streamed: Vec<(usize, polydat_grammar::StreamType)> = module_output_types
            .iter()
            .enumerate()
            .filter_map(|(i, t)| t.as_ref().and_then(stream_output).map(|s| (i, s)))
            .collect();
        let stream_out = match (streamed.as_slice(), targets) {
            ([], _) => None,
            ([(0, st)], [target]) if module_outputs.len() == 1 => Some((
                format!("{prefix}{}", module_outputs[0]),
                target.clone(),
                st.element.clone(),
            )),
            _ => {
                return Err(format!(
                    "{}: module `{func_name}` answers a stream, `{}: {}`, and a stream is a \
                     module's one output, which one target binds (carried_folds.md §3.4.1)",
                    span,
                    module_outputs[streamed[0].0],
                    module_output_types[streamed[0].0]
                        .as_ref()
                        .map(TypeExpr::to_text)
                        .unwrap_or_default()
                ));
            }
        };

        // A formal module's parameter is a typed slot
        // (module_system.md §4): each argument reaches it as a value of
        // the declared type, or is refused.
        if module_is_formal {
            for (i, input_name) in module_inputs.iter().enumerate() {
                let Some(Arg::Positional(expr)) = arg_map.get(input_name).cloned() else {
                    continue;
                };
                // A function parameter takes a function at build
                // (module_system.md §8): the body's calls of it are calls
                // of the function, under the name the inlining binds it
                // to.
                if let Some(Some(Shape::Function(declared))) = input_shapes.get(i) {
                    // A function written as an expression, the short
                    // form (carried_folds.md §3.4.1), is the function of
                    // the names it reads where the body uses it: a
                    // `fold`'s elements. It is passed on as written, and
                    // the fold makes it a function or refuses it.
                    // It reads a name this scope does not have: an
                    // element's, which only the fold that uses it binds.
                    let mut reads = std::collections::BTreeSet::new();
                    polydat_grammar::refs::collect_expr_refs(&expr, &mut reads);
                    let unbound = reads.iter().any(|n| {
                        asm.output_type(n).is_none()
                            && asm.input_type(n).is_none()
                            && !self.is_function(n)
                            && !self.has_known_module(n)
                            && super::registry::lookup(n).is_none()
                            && !self.const_exprs.contains_key(n)
                    });
                    // A `bool` constant passed for a split is the function
                    // that answers it, which the fold makes it (§3.4.1).
                    let constant_split = matches!(&expr, Expr::BoolLit(..))
                        && matches!(*declared.result, Shape::Value(crate::ast::PortType::Bool));
                    let short = constant_split
                        || unbound
                            && match &expr {
                                Expr::Call(c) => !super::functions::has_hole(c),
                                Expr::Hole { .. } => false,
                                _ => true,
                            };
                    if short {
                        arg_map.insert(input_name.clone(), Arg::Positional(expr.clone()));
                        continue;
                    }
                    let fun =
                        self.function_argument(asm, func_name, input_name, span, declared, &expr)?;
                    let bound = format!("{prefix}{input_name}");
                    self.bind_function(
                        bound.clone(),
                        super::functions::BoundFn {
                            fun,
                            ty: declared.clone(),
                            param: input_name.clone(),
                            module: func_name.to_string(),
                        },
                    );
                    arg_map.insert(
                        input_name.clone(),
                        Arg::Positional(Expr::Ident(bound, span)),
                    );
                    continue;
                }
                // A comprehension parameter takes a comprehension at
                // build (module_system.md §8): a `for` expression or the
                // name of a producer, which the body's uses of the
                // parameter are, as written.
                if let Some(Some(Shape::Source)) = input_shapes.get(i) {
                    if !matches!(expr, Expr::For(_) | Expr::Ident(..)) {
                        let at = match super::binding::expr_span(&expr) {
                            crate::dsl::lexer::Span { line: 0, .. } => span,
                            s => s,
                        };
                        return Err(format!(
                            "{}: module `{func_name}`: its parameter `{input_name}` \
                             is the comprehension type `for`, and `{}` is no comprehension; pass \
                             a `for` expression or the name of a producer (module_system.md §8)",
                            at,
                            super::pprint::pp_expr(&expr)
                        ));
                    }
                    continue;
                }
                // A record parameter is passed as its members: the
                // argument is a record of the same type, which the body
                // reads under the parameter's name (type_system.md §8).
                if let Some(Some(Shape::Record(declared))) = input_shapes.get(i) {
                    let bound = self.record_parameter(
                        asm, func_name, span, &prefix, input_name, declared, &expr,
                    )?;
                    arg_map.insert(input_name.clone(), Arg::Positional(bound));
                    continue;
                }
                let Some(Some(keyword)) = module_input_types
                    .get(i)
                    .map(|t| t.as_ref().and_then(TypeExpr::keyword))
                else {
                    continue;
                };
                self.one_value(
                    &expr,
                    super::records::ScalarRole::Argument {
                        func: func_name,
                        param: input_name,
                    },
                )?;
                if let Some(bound) =
                    self.typed_parameter(asm, func_name, span, &prefix, input_name, keyword, &expr)?
                {
                    arg_map.insert(input_name.clone(), Arg::Positional(bound));
                }
            }
        }

        // A parameter a comprehension of the body reads through a
        // placeholder (`for i in 0..{n}`), or as a range's bare bound
        // (`for i in 0..n`), is read by name when the comprehension is
        // evaluated, so its argument is a wire: one the caller wrote as an
        // expression is computed here, once.
        let mut placeheld = std::collections::BTreeSet::new();
        for stmt in &module_stmts {
            if let Statement::Binding(b) = stmt {
                comprehension_placeholders(&b.value, &mut placeheld);
            }
        }
        for name in placeheld {
            if let Some(Arg::Positional(expr)) = arg_map.get(&name)
                && !matches!(expr, Expr::Ident(..))
                && module_inputs.contains(&name)
            {
                let expr = expr.clone();
                let wire = format!("{prefix}{name}");
                if asm.output_type(&wire).is_none() {
                    self.compile_binding(asm, std::slice::from_ref(&wire), &expr)?;
                }
                let at = super::binding::expr_span(&expr);
                arg_map.insert(name, Arg::Positional(Expr::Ident(wire, at)));
            }
        }

        // The module's own `const` bindings, under the names the
        // inlining gives them and reading the caller's arguments, so a
        // constant parameter or a divisor in the body that names one
        // takes its value when that is known at build, as a `const` of
        // the program does (`Compiler::constant_value`). The caller's
        // consts stay as they are: an argument naming one is the
        // caller's const. The body's names are unique to this inlining,
        // and are dropped once it is done.
        let host_consts = self.const_exprs.clone();
        for (name, bound) in super::compile::scope_consts(&module_stmts) {
            if module_inputs.contains(&name) {
                continue;
            }
            let rewritten = self.rewrite_module_expr(&bound, &prefix, &module_inputs, &arg_map);
            self.const_exprs
                .insert(format!("{prefix}{name}"), rewritten);
        }

        // Inline each statement from the module, rewriting names, under
        // the module's pragma scope.
        let host_pragmas = std::mem::replace(&mut self.pragmas, module_pragmas);
        let host_mark = asm.set_scope_strict_values(Some(self.pragmas.strict_values()));
        // A tile inlines like a binding: its name takes the module
        // prefix and every expression in its pieces is rewritten
        // against the caller's arguments. It is lowered once the wires
        // it reads are bound, as a tile of a program is.
        //
        // A refusal raised in a body of another file than the program's
        // names the program's call ([`in_called_module`]), and so does
        // one of a body inlined while such a body is.
        let caller_origin = std::mem::replace(&mut self.inlining_origin, module.origin.clone());
        let named_call = module.origin.is_some() || caller_origin.is_some();
        let caller_call = self.inlined_call.clone();
        if module.origin.is_some() && caller_origin.is_none() {
            self.inlined_call = Some(format!("`{func_name}` called at {}", span));
        }
        //
        // A refusal of the body, and a label of a node it places, shows
        // the body's names as the body writes them
        // ([`Self::as_written`]).
        self.inlining_prefixes.push(prefix.clone());
        let outer_stream_output = std::mem::replace(
            &mut self.stream_output,
            stream_out
                .as_ref()
                .map(|(prefixed, target, _)| (prefixed.clone(), target.clone())),
        );
        let inlined = self
            .inline_body(
                asm,
                func_name,
                &module_stmts,
                &prefix,
                &module_inputs,
                &arg_map,
            )
            .map_err(|e| self.as_written(&e));
        self.stream_output = outer_stream_output;
        self.inlining_prefixes.pop();
        self.inlining_origin = caller_origin;
        self.inlined_call = caller_call;
        if let Err(e) = inlined {
            return Err(if named_call {
                in_called_module(func_name, span, e)
            } else {
                e
            });
        }

        // The target nodes below are the host's bindings.
        asm.set_scope_strict_values(host_mark);
        self.pragmas = host_pragmas;
        self.const_exprs = host_consts;

        // A call that answers a stream: the target is the product stream
        // of the body's fold, of the declared element type.
        if let Some((_, target, element)) = &stream_out {
            self.check_stream_output(func_name, module, &module_outputs[0], target, element)?;
            self.pending_events
                .push(super::events::CompileEvent::ModuleInlined {
                    name: func_name.to_string(),
                    nodes_added: asm.node_count().saturating_sub(nodes_before),
                });
            return Ok(true);
        }

        // A call that answers a record (type_system.md §8): one target
        // binds it, several destructure it by position.
        if result_record {
            let record = self.module_record(
                asm,
                func_name,
                module_line,
                &prefix,
                &module_outputs,
                &module_output_types,
                &output_shapes,
            )?;
            if let [target] = targets {
                self.bind_record(asm, target, &record)?;
            } else {
                self.destructure_record(asm, targets, &record, func_name, span)?;
            }
            self.pending_events
                .push(super::events::CompileEvent::ModuleInlined {
                    name: func_name.to_string(),
                    nodes_added: asm.node_count().saturating_sub(nodes_before),
                });
            return Ok(true);
        }

        // Wire module outputs to caller's targets via identity nodes.
        // This makes the target name available as both a wire source
        // (for downstream nodes) and an output.
        for (i, target) in targets.iter().enumerate() {
            let output_name = module_outputs
                .get(i)
                .cloned()
                .unwrap_or_else(|| func_name.to_string());
            let prefixed = format!("{prefix}{output_name}");
            // Create a passthrough node named after the target, wired
            // from the module's prefixed output, of the output's
            // declared type ([`declared_output_type`]): the assembler
            // widens a body's answer of a narrower type to it. This
            // makes `target` available as a node name for downstream
            // wiring.
            let body_type = self
                .output_type_of(asm, &prefixed)
                .ok_or_else(|| unbound_output(func_name, module_line, &output_name))?;
            let declared = module_output_types
                .get(i)
                .cloned()
                .flatten()
                .map(|t| t.to_text());
            let out_type =
                declared_output_type(func_name, module_line, &output_name, declared, body_type)?;
            asm.add_node(
                target,
                Box::new(crate::library::identity::PortPassthrough::new(
                    target, out_type,
                )),
                vec![WireRef::node(&prefixed)],
            );
            self.all_names.push(target.clone());
        }

        self.pending_events
            .push(super::events::CompileEvent::ModuleInlined {
                name: func_name.to_string(),
                nodes_added: asm.node_count().saturating_sub(nodes_before),
            });
        Ok(true)
    }

    /// Inline the statements `module_stmts` of the body of the module
    /// `func_name` into the host graph ([`Self::try_inline_module`]):
    /// each binding, producer and tile under the module's `prefix`, its
    /// parameters `module_inputs` read as the caller's arguments
    /// `arg_map`, and each tile lowered once the wires it reads are
    /// bound. A refusal is the body's, in its own words; the caller
    /// names the call ([`in_called_module`]) and restores its state.
    fn inline_body(
        &mut self,
        asm: &mut PolydatAssembler,
        func_name: &str,
        module_stmts: &[Statement],
        prefix: &str,
        module_inputs: &[String],
        arg_map: &std::collections::HashMap<String, Arg>,
    ) -> Result<(), String> {
        let mut tiles = super::tile_lower::TileOrder::of(module_stmts, &self.producers_seen);
        let mut lower_tile =
            |compiler: &mut Compiler, asm: &mut PolydatAssembler, t: &crate::dsl::ast::TileDef| {
                let mut tile = t.clone();
                tile.name = format!("{prefix}{}", t.name);
                tile.pieces = compiler
                    .rewrite_module_pieces(&t.pieces, prefix, module_inputs, arg_map, module_stmts)
                    .map_err(|e| format!("tile '{}' inside module '{}': {e}", t.name, func_name))?;
                compiler.compile_tile(asm, &tile)
            };
        for (index, stmt) in module_stmts.iter().enumerate() {
            self.lower_due_tiles(asm, module_stmts, &mut tiles, index, &mut lower_tile)?;
            match stmt {
                Statement::InputDecl(_) => {} // skip — kernel inputs handled by caller
                Statement::Binding(b) if matches!(b.value, Expr::For(_)) => {
                    // A producer inside the module (for_traversal.md §3.1): bound
                    // under the module prefix as a `streamer` constant and
                    // recorded so this module's tiles can project over it.
                    let Expr::For(source) = &b.value else {
                        unreachable!()
                    };
                    let rewritten = self
                        .rewrite_for_source(source, prefix, module_inputs, arg_map, module_stmts)
                        .map_err(|e| {
                            format!(
                                "producer '{}' inside module '{}': {e}",
                                b.targets.join(","),
                                func_name
                            )
                        })?;
                    let (comprehension, warnings) = super::traversal::resolve_source_with(
                        &rewritten,
                        &self.producers_seen,
                        self.validation_mode(),
                        &self.source_scope(),
                    )
                    .map_err(|e| {
                        format!(
                            "producer '{}' inside module '{}': {e}",
                            b.targets.join(","),
                            func_name
                        )
                    })?;
                    self.pending_warnings.extend(warnings);
                    // V3 (comprehension_forms.md §5) under the module's
                    // pragmas: the module's scope has its inputs, as the
                    // wires the caller passes for them, and its own
                    // bindings, under the module prefix.
                    let internal: Vec<String> = module_stmts
                        .iter()
                        .flat_map(|s| match s {
                            Statement::Binding(b) => b.targets.clone(),
                            Statement::Tile(t) => vec![t.name.clone()],
                            _ => Vec::new(),
                        })
                        .collect();
                    let wires: Vec<String> = module_inputs
                        .iter()
                        .filter_map(|input| match arg_map.get(input) {
                            Some(
                                Arg::Positional(Expr::Ident(w, _))
                                | Arg::Named(_, Expr::Ident(w, _)),
                            ) => Some(w.clone()),
                            _ => None,
                        })
                        .collect();
                    // A record parameter's member (`m_0_b__lo`) is a wire
                    // of the record the caller passed.
                    let has = |n: &str| {
                        module_inputs.iter().any(|i| i == n)
                            || wires.iter().any(|w| w == n)
                            || n.strip_prefix(prefix)
                                .is_some_and(|rest| internal.iter().any(|t| t == rest))
                            || self.record_member_leaf(n).is_some()
                    };
                    // A projection is of a cursor, and a module's scope
                    // has none: one its producer reads is refused.
                    self.check_source_projections(
                        &format!("{} := for {}", b.targets.join(","), rewritten.to_text()),
                        b.span,
                        &comprehension,
                        &has,
                    )
                    .map_err(|e| {
                        format!(
                            "producer '{}' inside module '{}': {e}",
                            b.targets.join(","),
                            func_name
                        )
                    })?;
                    // The names the module's text can be near are its
                    // inputs and its bindings, as the module writes them.
                    let known: Vec<String> =
                        module_inputs.iter().chain(&internal).cloned().collect();
                    self.check_statement_names(
                        &format!("{} := for {}", b.targets.join(","), rewritten.to_text()),
                        b.span,
                        &comprehension,
                        &has,
                        &known,
                    )
                    .map_err(|e| {
                        format!(
                            "producer '{}' inside module '{}': {e}",
                            b.targets.join(","),
                            func_name
                        )
                    })?;
                    let name = format!("{prefix}{}", b.targets.join(","));
                    let value = crate::iteration::comprehension::StreamerValue::in_scope(
                        rewritten.to_text(),
                        comprehension.tree().clone(),
                        &has,
                    );
                    let call = Expr::Call(CallExpr {
                        func: "streamer".into(),
                        args: vec![Arg::Positional(Expr::StringLit(value.to_json(), b.span))],
                        span: b.span,
                    });
                    self.compile_binding(asm, std::slice::from_ref(&name), &call)?;
                    asm.mark_const_output(&name);
                    asm.set_output_modifier(&name, crate::dsl::ast::BindingModifier::CONST);
                    self.producers_seen.push(super::traversal::Producer {
                        name,
                        span: b.span,
                        source_text: rewritten.to_text(),
                        comprehension: comprehension.into_tree(),
                    });
                }
                Statement::Binding(b) => {
                    // The output of a stream type is bound under the
                    // caller's target ([`Compiler::stream_output`]).
                    let prefixed_targets: Vec<String> = b
                        .targets
                        .iter()
                        .map(|t| {
                            let prefixed = format!("{prefix}{t}");
                            match &self.stream_output {
                                Some((output, target)) if *output == prefixed => target.clone(),
                                _ => prefixed,
                            }
                        })
                        .collect();
                    // A comprehension the body writes as a call's argument
                    // (`fold(for i in 0..{n}, …)`) reads the body's names,
                    // rewritten as a producer's are; one a parameter takes
                    // is the caller's, and is left as the caller wrote it.
                    let value = self
                        .rewrite_argument_sources(
                            &b.value,
                            prefix,
                            module_inputs,
                            arg_map,
                            module_stmts,
                        )
                        .map_err(|e| format!("module '{func_name}': {e}"))?;
                    let rewritten =
                        self.rewrite_module_expr(&value, prefix, module_inputs, arg_map);
                    // A call in a `const`, `shared` or `volatile` binding
                    // of the body is its own (type_system.md §8.6).
                    let shares = self.share_calls;
                    self.share_calls = shares && b.modifier == BindingModifier::NONE;
                    let compiled = self.compile_binding(asm, &prefixed_targets, &rewritten);
                    self.share_calls = shares;
                    compiled?;
                }
                // A body's types are its file's, resolved with the module.
                Statement::TypeDef(_) => {}
                Statement::ModuleDef(_) | Statement::ExternPort(_) => {} // nested module defs not inlined
                Statement::Cursor(_) => {}
                Statement::Pragma { .. } => {} // in `module_pragmas`, in force while the body inlines
                Statement::For(f) => {
                    return Err(format!(
                        "`for {}` inside module '{}': {}",
                        f.source.to_text(),
                        func_name,
                        "a `for` traversal statement does not compile inside a module body (for_traversal.md §4)"
                    ));
                }
                Statement::Tile(_) => tiles.reach(index, self.all_names.len()),
            }
        }
        self.lower_due_tiles(
            asm,
            module_stmts,
            &mut tiles,
            module_stmts.len(),
            &mut lower_tile,
        )
    }
}

impl Compiler {
    /// Check the output `output` of the module `module_name`, declared
    /// `stream(element)`, once its body is inlined with the output bound
    /// under the caller's `target` (carried_folds.md §3.4.1): the body
    /// binds it to a fold with `split:`, whose products are of the
    /// element type, a type keyword or a record type the module's file
    /// or this scope names.
    fn check_stream_output(
        &self,
        module_name: &str,
        module: &ResolvedModule,
        output: &str,
        target: &str,
        element: &str,
    ) -> Result<(), String> {
        let at = module
            .line
            .map(|l| format!(" (line {l})"))
            .unwrap_or_default();
        let declared = format!("stream({element})");
        let Some(stream) = self
            .stream_named(target)
            .filter(|&s| self.stream_defs.streams[s].producer.is_some())
        else {
            return Err(format!(
                "module '{module_name}'{at}: output '{output}' is declared {declared}, and its \
                 body binds it to no fold with `split:`; a stream a module answers is the \
                 product stream of a segmented fold (carried_folds.md §3.4.1)"
            ));
        };
        let answered = match self.record_named(&format!("__open_{target}")) {
            Some(open) => Shape::Record(open.ty.clone()),
            None => Shape::Value(self.stream_defs.streams[stream].columns[0].ty),
        };
        let wanted = match crate::ast::PortType::from_keyword(element) {
            Some(ty) => Shape::Value(ty),
            None => {
                let aliases = |name: &str| {
                    module
                        .aliases
                        .get(name)
                        .cloned()
                        .or_else(|| self.alias_type(name))
                };
                super::records::resolve_type(&TypeExpr::Named(element.to_string()), &aliases)
                    .map_err(|e| format!("module '{module_name}'{at}: output '{output}': {e}"))?
            }
        };
        if answered != wanted {
            return Err(format!(
                "module '{module_name}'{at}: output '{output}' is declared {declared}, and its \
                 body's fold answers products of {}",
                answered.described()
            ));
        }
        Ok(())
    }

    /// The argument `expr` of the record parameter `param` of the module
    /// `module`, declared `declared` (type_system.md §8): a record of the
    /// same type, compiled once and read by the body under the name the
    /// inlining gives the parameter. Refused, naming the module, the
    /// parameter and both types, for an argument that is not a record of
    /// that type.
    #[allow(clippy::too_many_arguments)]
    fn record_parameter(
        &mut self,
        asm: &mut PolydatAssembler,
        module: &str,
        span: crate::dsl::lexer::Span,
        prefix: &str,
        param: &str,
        declared: &RecordType,
        expr: &Expr,
    ) -> Result<Expr, String> {
        let at = match super::binding::expr_span(expr) {
            crate::dsl::lexer::Span { line: 0, .. } => span,
            s => s,
        };
        let given = match self.record_type_of(expr) {
            Some(ty) if &ty == declared => None,
            Some(ty) => Some(Shape::Record(ty).described()),
            None => Some(format!(
                "a {}",
                super::binding::infer_expr_type(expr, asm, self).to_keyword()
            )),
        };
        if let Some(given) = given {
            // An argument that does not compile is refused for its own
            // reason (an unknown function, say), not for the type its
            // inference fell back to.
            if self.record_type_of(expr).is_none() {
                let probe = format!("{prefix}{param}__argument");
                self.compile_binding(asm, std::slice::from_ref(&probe), expr)?;
            }
            // Inside an inlined body the argument is written in the
            // inlining's names, which are not the program's: the
            // position names it then.
            let shown = super::pprint::pp_expr(expr);
            let argument = if shown.contains("__") {
                "the argument".to_string()
            } else {
                format!("`{shown}`")
            };
            return Err(format!(
                "{}: module `{module}`: its parameter `{param}` is a record {}, \
                 and {argument} is {given}; a record parameter takes a record of its type",
                at,
                declared.to_text(),
            ));
        }
        let record = self.compile_record(asm, expr)?;
        let name = format!("{prefix}{param}");
        self.register_record(&name, record);
        Ok(Expr::Ident(name, at))
    }

    /// The record a call of a formal module answers once its body is
    /// inlined under `prefix` (type_system.md §8): its one record output,
    /// or a record of its outputs, each of its declared type. A record
    /// output is the body's record binding of that name, which must be of
    /// the declared type; a value output reaches its declared type as a
    /// value output does ([`declared_output_type`]).
    #[allow(clippy::too_many_arguments)]
    fn module_record(
        &mut self,
        asm: &mut PolydatAssembler,
        module: &str,
        line: Option<usize>,
        prefix: &str,
        outputs: &[String],
        output_types: &[Option<TypeExpr>],
        shapes: &[Option<Shape>],
    ) -> Result<RecordValue, String> {
        let at = line.map(|l| format!(" (line {l})")).unwrap_or_default();
        let mut members: Vec<(String, Shape)> = Vec::new();
        let mut values: Vec<MemberValue> = Vec::new();
        for (i, output) in outputs.iter().enumerate() {
            let prefixed = format!("{prefix}{output}");
            match shapes.get(i).cloned().flatten() {
                Some(Shape::Record(declared)) => {
                    let Some(body) = self.record_named(&prefixed).cloned() else {
                        return Err(format!(
                            "module '{module}'{at}: output '{output}' is declared a record {}, \
                 and its body binds no record `{output}`",
                            declared.to_text()
                        ));
                    };
                    if body.ty != declared {
                        return Err(format!(
                            "module '{module}'{at}: output '{output}' is declared a record {}, \
                 and its body answers a record {}",
                            declared.to_text(),
                            body.ty.to_text()
                        ));
                    }
                    members.push((output.clone(), Shape::Record(declared)));
                    values.push(MemberValue::Record(body));
                }
                _ => {
                    let body_type = self
                        .output_type_of(asm, &prefixed)
                        .ok_or_else(|| unbound_output(module, line, output))?;
                    let declared = output_types.get(i).cloned().flatten().map(|t| t.to_text());
                    let ty = declared_output_type(module, line, output, declared, body_type)?;
                    let wire = if ty == body_type {
                        WireRef::node(&prefixed)
                    } else {
                        let typed = format!("{prefixed}__declared");
                        asm.add_node(
                            &typed,
                            Box::new(crate::library::identity::PortPassthrough::new(&typed, ty)),
                            vec![WireRef::node(&prefixed)],
                        );
                        WireRef::node(typed)
                    };
                    members.push((output.clone(), Shape::Value(ty)));
                    values.push(MemberValue::Wire(wire));
                }
            }
        }
        if let ([(_, Shape::Record(_))], [MemberValue::Record(only)]) =
            (members.as_slice(), values.as_slice())
        {
            return Ok(only.clone());
        }
        Ok(RecordValue {
            ty: RecordType::new(members),
            members: values,
        })
    }
}

/// The stream type a module's output is declared, `-> (w: stream(T))`
/// (carried_folds.md §3.4.1); `None` for an output of any other type.
pub(super) fn stream_output(ty: &TypeExpr) -> Option<polydat_grammar::StreamType> {
    match ty {
        TypeExpr::Named(text) => polydat_grammar::StreamType::parse(text),
        _ => None,
    }
}

/// The refusal of a module whose body binds no wire of the output
/// `output` it declares: the body's statements must bind every output by
/// name.
fn unbound_output(module: &str, line: Option<usize>, output: &str) -> String {
    let at = line.map(|l| format!(" (line {l})")).unwrap_or_default();
    format!(
        "module '{module}'{at}: output '{output}' is declared, and its body binds no \
         `{output}`; bind it in the body (`{output} := …`)"
    )
}

/// The type a module's output `output` reaches its caller as, where the
/// module declares it `declared` (its type keyword) and its body answers
/// `body` (module_system.md §4):
///
/// - the declared type, when the body answers it, or a type that
///   reaches it by the language's one widening relation
///   ([`super::family::widens`]: `bool` or `u8` to `u64`, `u32` to
///   `i64`, `f32` to `f64`, `u64` to `f64`, …), which the assembler
///   inserts between the body's wire and the output;
/// - the body's type, for an output declared with no type;
/// - refused, naming the module, its line, the output and both types,
///   for any other answer: a narrowing (an `f64` for a `u64`, an `i64`
///   for a `u64`), a reading of truth (a `u64` for a `bool`), or a
///   conversion that is no widening (a `str` for a `u64`, a `u64` for a
///   `str`).
fn declared_output_type(
    module: &str,
    line: Option<usize>,
    output: &str,
    declared: Option<String>,
    body: crate::ast::PortType,
) -> Result<crate::ast::PortType, String> {
    let Some(keyword) = declared else {
        return Ok(body);
    };
    let at = line.map(|l| format!(" (line {l})")).unwrap_or_default();
    let Some(declared) = crate::ast::PortType::from_keyword(&keyword) else {
        return Err(format!(
            "module '{module}'{at}: output '{output}' is declared `{keyword}`, which is not \
             a type"
        ));
    };
    if super::family::widens(body, declared) {
        return Ok(declared);
    }
    Err(format!(
        "module '{module}'{at}: output '{output}' is declared {} but its body answers {}, \
         which does not widen to {}. Declare the output {}, or convert the answer in the \
         body with the node that says how",
        declared.to_keyword(),
        body.to_keyword(),
        declared.to_keyword(),
        body.to_keyword(),
    ))
}

/// The `type` declarations of a file's top level, by name
/// ([`super::records::declared_types`]).
fn file_aliases(
    statements: &[Statement],
) -> Result<std::collections::HashMap<String, TypeExpr>, String> {
    Ok(super::records::declared_types(statements)?
        .into_iter()
        .map(|(name, (ty, _))| (name, ty))
        .collect())
}

/// Parsed `.polydat` files by path, with the modification time they
/// were read at. Shared across compilers in the process: a for-body or
/// probe compiler resolving the same library module reuses the parse,
/// and a file edited between compiles is re-read because its time moved.
type ParsedFiles = std::collections::HashMap<PathBuf, (std::time::SystemTime, Arc<PolydatFile>)>;
static PARSED_FILES: std::sync::OnceLock<std::sync::Mutex<ParsedFiles>> =
    std::sync::OnceLock::new();

/// The parsed form of a `.polydat` file, from the cache when its
/// modification time is unchanged. `None` when the file cannot be read;
/// `Some(Err)` when it does not parse.
/// The name a refusal gives the file at `path` that defines a module
/// ([`ResolvedModule::origin`]): its file name.
fn file_label(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string())
}

impl Compiler {
    /// `text` with the names the module bodies being inlined are given
    /// shown as each body writes them: an inlining binds a body's own
    /// binding `t` and its function parameter `g` under its prefix
    /// (`__f_0_t`, `__f_0_g`), and a refusal or a node's label names
    /// them `t` and `g`. The innermost body's prefix is taken off first,
    /// so a name of a body inlined in another's is its own.
    pub(super) fn as_written(&self, text: &str) -> String {
        self.inlining_prefixes
            .iter()
            .rev()
            .fold(text.to_string(), |shown, prefix| {
                shown.replace(prefix.as_str(), "")
            })
    }
}

/// A refusal `error` raised in the body of the module `module`, which
/// was called at `call` ([`Compiler::try_inline_module`]), naming the
/// call at its position: in the program, or in the file of the module
/// whose body holds the call. Every position in `error` already names
/// its own file ([`Span`](crate::dsl::lexer::Span)'s origin): one of the
/// body's is a line of the module's file, and one of an argument the
/// caller wrote, which the inlining substituted into the body, is the
/// caller's: ``in `mean_of` called at line 2, col 6: reducers.polydat
/// line 170, col 10: `fold`: …``. A refusal that already names a call of
/// a module inside the body reads as it does after the call.
fn in_called_module(module: &str, call: crate::dsl::lexer::Span, error: String) -> String {
    format!("in `{module}` called at {call}: {error}")
}

pub(super) fn parsed_file(path: &Path) -> Option<Result<Arc<PolydatFile>, String>> {
    let modified = std::fs::metadata(path).ok()?.modified().ok()?;
    let cache =
        PARSED_FILES.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    if let Ok(map) = cache.lock()
        && let Some((seen, ast)) = map.get(path)
        && *seen == modified
    {
        return Some(Ok(ast.clone()));
    }
    let source = std::fs::read_to_string(path).ok()?;
    let origin = lexer::SourceOrigin::named(&file_label(path));
    let parsed = lexer::lex_in(&source, Some(origin)).and_then(parser::parse);
    match parsed {
        Ok(ast) => {
            let ast = Arc::new(ast);
            if let Ok(mut map) = cache.lock() {
                map.insert(path.to_path_buf(), (modified, ast.clone()));
            }
            Some(Ok(ast))
        }
        Err(e) => Some(Err(format!("module file '{}': {e}", path.display()))),
    }
}

/// The embedded standard library's files, each parsed once per process
/// with its positions naming the file; a file that does not parse is
/// left out, as a search of it finds nothing.
fn stdlib_files() -> &'static [(&'static str, PolydatFile)] {
    static FILES: std::sync::OnceLock<Vec<(&'static str, PolydatFile)>> =
        std::sync::OnceLock::new();
    FILES.get_or_init(|| {
        STDLIB_MODULES
            .iter()
            .filter_map(|(filename, source)| {
                let tokens =
                    lexer::lex_in(source, Some(lexer::SourceOrigin::named(filename))).ok()?;
                Some((*filename, parser::parse(tokens).ok()?))
            })
            .collect()
    })
}

/// Whether `path` is `program_file`, the file the program being compiled
/// was read from ([`CompileOptions::source_file`](super::compile::CompileOptions)):
/// the same file, however the two paths spell it. A program is not a
/// module file of its own directory.
pub(super) fn is_program_file(path: &Path, program_file: Option<&Path>) -> bool {
    let Some(program) = program_file else {
        return false;
    };
    if path.file_name() != program.file_name() {
        return false;
    }
    match (path.canonicalize(), program.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => path == program,
    }
}

/// The `.polydat` files directly in `dir`, in name order so resolution
/// is deterministic across platforms.
pub(super) fn polydat_files_in(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("polydat"))
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    files
}

/// `{name}` placeholders in comprehension text.
fn placeholder_names(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '{' {
            let start = i + 1;
            let mut j = start;
            while j < chars.len() && (chars[j].is_ascii_alphanumeric() || chars[j] == '_') {
                j += 1;
            }
            if j > start && chars.get(j) == Some(&'}') {
                out.push(chars[start..j].iter().collect());
                i = j;
            }
        }
        i += 1;
    }
    out
}

impl Compiler {
    /// The argument `expr` of the formal module `module`'s parameter
    /// `param`, declared `keyword`, called at `span`, as the typed slot
    /// the parameter is (module_system.md §4): `None` where the
    /// argument reaches the parameter as written, being of its type,
    /// and otherwise the name of a node of the declared type the
    /// argument reaches it through, under the inlining's `prefix`.
    ///
    /// - A literal is a value of the declared type by the rule of an
    ///   argument's literal ([`SlotLiteral::value_as`]): `5` for a `u8`
    ///   is the `u8` 5, `2` for an `i64` the `i64` 2; one outside the
    ///   type's range, or of another kind (`1.5` for a `u64`, `"[1]"`
    ///   for a `json`), is refused.
    /// - A list literal is a constant list of the declared list type.
    /// - Any other argument reaches the parameter by the language's
    ///   widening relation ([`super::family::widens`]), a `u8` for a
    ///   `u64`, a `u64` for an `f64`, or is refused naming both types.
    ///
    /// A `dyn` parameter takes any argument as it is. An argument whose
    /// value is known when the program is built stays known through the
    /// node, so a constant parameter in the body takes it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn typed_parameter(
        &mut self,
        asm: &mut PolydatAssembler,
        module: &str,
        span: crate::dsl::lexer::Span,
        prefix: &str,
        param: &str,
        keyword: &str,
        expr: &Expr,
    ) -> Result<Option<Expr>, String> {
        use super::literal::{ListLiteral, SlotLiteral, StartRefusal};
        use crate::ast::PortType;
        let Some(declared) = PortType::from_keyword(keyword) else {
            return Ok(None);
        };
        if declared == PortType::Dyn {
            return Ok(None);
        }
        let at = match super::binding::expr_span(expr) {
            crate::dsl::lexer::Span { line: 0, .. } => span,
            s => s,
        };
        let slot = format!("{prefix}{param}");
        let typed = |compiler: &mut Self, asm: &mut PolydatAssembler, wire: WireRef| {
            asm.add_node(
                &slot,
                Box::new(crate::library::identity::PortPassthrough::new(
                    &slot, declared,
                )),
                vec![wire],
            );
            if compiler.constant_value(expr).is_some() {
                compiler.const_exprs.insert(slot.clone(), expr.clone());
            }
            Some(Expr::Ident(slot.clone(), at))
        };
        if let Some(literal) = SlotLiteral::of(expr) {
            let natural = literal.natural_type(matches!(expr, Expr::UnaryNeg(..)));
            return match literal.value_as(declared) {
                Ok(_) if natural == declared => Ok(None),
                Ok(_) => {
                    let wire = self.literal_wire(asm, literal, declared, at)?;
                    Ok(typed(self, asm, wire))
                }
                Err(StartRefusal::OutOfRange(given)) => Err(format!(
                    "{}: module `{module}`: the literal {} is no value of its {} \
                     parameter `{param}`: {}",
                    at,
                    literal.shown(),
                    declared.to_keyword(),
                    given.reason(declared)
                )),
                Err(StartRefusal::Other(why)) => Err(format!(
                    "{}: module `{module}`: its parameter `{param}` is {}, and {why}",
                    at,
                    declared.to_keyword(),
                )),
            };
        }
        // A list literal of literals is a constant of the parameter's
        // type; one with an element computed per cycle is a wire, typed
        // and widened below as any expression is (polydat_grammar.md
        // §2.5).
        if let Expr::ArrayLit(elements, list_span) = expr
            && let Ok(list) = ListLiteral::of(elements, *list_span)
        {
            let wire = self
                .list_wire(asm, &list, declared, *list_span)
                .map_err(|e| {
                    format!("module `{module}`: its parameter `{param}` is {keyword}: {e}")
                })?;
            return Ok(typed(self, asm, wire));
        }
        let given = super::binding::infer_expr_type(expr, asm, self);
        if given == declared {
            return Ok(None);
        }
        if !super::family::widens(given, declared) {
            return Err(format!(
                "{}: module `{module}`: its {} parameter `{param}` takes `{}`, a \
                 {}, which does not widen to {}; convert it with the node that says how",
                at,
                declared.to_keyword(),
                super::pprint::pp_expr(expr),
                given.to_keyword(),
                declared.to_keyword()
            ));
        }
        // The slot is the catalog's widening itself, one node, as an
        // operator's own widening is: no copy of the wire beside it.
        let wire = self.compile_binop_operand(asm, expr)?;
        let carried = asm.wire_type(&wire).unwrap_or(given);
        if carried == declared {
            if let WireRef::Input(name) | WireRef::Node(name, 0) = &wire {
                return Ok(Some(Expr::Ident(name.clone(), at)));
            }
            return Ok(typed(self, asm, wire));
        }
        let Some(widening) = crate::compile::assembly::auto_adapter(carried, declared)
            .filter(|_| super::family::widens(carried, declared))
        else {
            return Err(format!(
                "{}: module `{module}`: its {} parameter `{param}` takes `{}`, a \
                 {}, which does not widen to {}; convert it with the node that says how",
                at,
                declared.to_keyword(),
                super::pprint::pp_expr(expr),
                carried.to_keyword(),
                declared.to_keyword()
            ));
        };
        asm.add_node(&slot, widening, vec![wire]);
        if self.constant_value(expr).is_some() {
            self.const_exprs.insert(slot.clone(), expr.clone());
        }
        Ok(Some(Expr::Ident(slot, at)))
    }
}

impl Compiler {
    /// Query the output type of a named node in the assembler.
    /// Returns `None` when the named node is absent or has no
    /// output ports; the caller surfaces the absence as a loud
    /// diagnostic.
    fn output_type_of(&self, asm: &PolydatAssembler, name: &str) -> Option<crate::ast::PortType> {
        asm.node_output_type(name)
    }

    /// Rewrite a tile's pieces from a module (polytile.md §5.6): hole and
    /// branch expressions go through [`Self::rewrite_module_expr`];
    /// `{name}` placeholders in projection sources are renamed the same
    /// way when they name a module input bound to a caller's wire or a
    /// module-internal binding, and left alone otherwise, since they
    /// then name the comprehension's own elements.
    fn rewrite_module_pieces(
        &self,
        pieces: &[crate::dsl::ast::TilePiece],
        prefix: &str,
        module_inputs: &[String],
        arg_map: &std::collections::HashMap<String, Arg>,
        module_stmts: &[Statement],
    ) -> Result<Vec<crate::dsl::ast::TilePiece>, String> {
        use crate::dsl::ast::{ForSourceKind, TilePiece};
        let mut out = Vec::with_capacity(pieces.len());
        for piece in pieces {
            out.push(match piece {
                TilePiece::Static(s) => TilePiece::Static(s.clone()),
                TilePiece::Hole(h) => {
                    let mut h = h.clone();
                    h.expr = self.rewrite_module_expr(&h.expr, prefix, module_inputs, arg_map);
                    TilePiece::Hole(h)
                }
                TilePiece::Branch {
                    cond,
                    then,
                    otherwise,
                    span,
                } => TilePiece::Branch {
                    cond: self.rewrite_module_expr(cond, prefix, module_inputs, arg_map),
                    then: self.rewrite_module_pieces(
                        then,
                        prefix,
                        module_inputs,
                        arg_map,
                        module_stmts,
                    )?,
                    otherwise: match otherwise {
                        Some(o) => Some(self.rewrite_module_pieces(
                            o,
                            prefix,
                            module_inputs,
                            arg_map,
                            module_stmts,
                        )?),
                        None => None,
                    },
                    span: *span,
                },
                TilePiece::Projection {
                    source,
                    sep,
                    body,
                    span,
                } => {
                    let rewritten = self.rewrite_for_source(
                        source,
                        prefix,
                        module_inputs,
                        arg_map,
                        module_stmts,
                    )?;
                    // Elements shadow module names inside the body.
                    let elements = match &rewritten.kind {
                        ForSourceKind::Comprehension(c) => c.coordinate_names(),
                        _ => super::traversal::resolve_source(&rewritten, &self.producers_seen)
                            .map(|c| c.coordinate_names())
                            .unwrap_or_default(),
                    };
                    // Inside the body the elements shadow module names:
                    // they map to themselves so the rewriter leaves them.
                    let mut body_inputs = module_inputs.to_vec();
                    let mut body_args = arg_map.clone();
                    for e in &elements {
                        body_inputs.push(e.clone());
                        body_args.insert(e.clone(), Arg::Positional(Expr::Ident(e.clone(), *span)));
                    }
                    TilePiece::Projection {
                        source: rewritten,
                        sep: sep.clone(),
                        body: self.rewrite_module_pieces(
                            body,
                            prefix,
                            &body_inputs,
                            &body_args,
                            module_stmts,
                        )?,
                        span: *span,
                    }
                }
            });
        }
        Ok(out)
    }

    /// Rewrite a `for` source from a module against the caller: `{name}`
    /// placeholders that name a module input bound to a caller's wire or
    /// a module-internal binding are renamed (others name the
    /// comprehension's own elements and stay); generator expressions go
    /// through [`Self::rewrite_module_expr`]; a producer the module bound
    /// itself takes the module prefix.
    fn rewrite_for_source(
        &self,
        source: &crate::dsl::ast::ForSource,
        prefix: &str,
        module_inputs: &[String],
        arg_map: &std::collections::HashMap<String, Arg>,
        module_stmts: &[Statement],
    ) -> Result<crate::dsl::ast::ForSource, String> {
        use crate::dsl::ast::{ForSource, ForSourceKind};
        let internal: Vec<String> = module_stmts
            .iter()
            .flat_map(|s| match s {
                Statement::Binding(b) => b.targets.clone(),
                Statement::Tile(t) => vec![t.name.clone()],
                _ => Vec::new(),
            })
            .collect();
        // The placeholders of `text` renamed against the caller, each
        // naming an element of `elements` left as it is.
        let rename = |mut text: String, elements: &[String]| -> Result<String, String> {
            for name in placeholder_names(&text) {
                if elements.contains(&name) {
                    continue;
                }
                let replacement = if module_inputs.contains(&name) {
                    match arg_map.get(&name) {
                        Some(
                            Arg::Positional(Expr::Ident(w, _)) | Arg::Named(_, Expr::Ident(w, _)),
                        ) => Some(w.clone()),
                        Some(_) => {
                            return Err(format!(
                                "`for {}` reads module input `{name}` through a placeholder, so the caller must pass a wire for it",
                                source.to_text()
                            ));
                        }
                        None => None,
                    }
                } else if internal.contains(&name) {
                    Some(format!("{prefix}{name}"))
                } else {
                    None
                };
                if let Some(r) = replacement {
                    text = text.replace(&format!("{{{name}}}"), &format!("{{{r}}}"));
                }
            }
            // A placeholder of a record member's path (`{b.lo}`) reads the
            // member of the record its base names: a record parameter's base
            // is the record the caller passed, bound to a name of its own, and
            // a record the module binds takes the prefix.
            let mut members: Vec<String> =
                polydat_grammar::comprehension::scan::placeholders_at_build(&text)
                    .into_iter()
                    .map(|p| text[p.span.start + 1..p.span.end - 1].trim().to_string())
                    .filter(|body| body.contains('.') && !body.contains(['{', '}']))
                    .collect();
            members.sort();
            members.dedup();
            for body in members {
                let Some((base, rest)) = body.split_once('.') else {
                    continue;
                };
                let replacement = if module_inputs.iter().any(|i| i == base) {
                    match arg_map.get(base) {
                        Some(
                            Arg::Positional(Expr::Ident(w, _)) | Arg::Named(_, Expr::Ident(w, _)),
                        ) => Some(w.clone()),
                        _ => None,
                    }
                } else if internal.iter().any(|i| i == base) {
                    Some(format!("{prefix}{base}"))
                } else {
                    None
                };
                if let Some(r) = replacement {
                    text = text.replace(&format!("{{{body}}}"), &format!("{{{r}.{rest}}}"));
                }
            }
            Ok(text)
        };
        // A producer the module bound takes the prefix, in the kind and
        // at the head of the text.
        let renamed = |n: &str| {
            if internal.contains(&n.to_string()) {
                format!("{prefix}{n}")
            } else {
                n.to_string()
            }
        };
        match &source.kind {
            // Renaming the base is the whole rewrite: the text follows
            // from it, so the base and the text cannot disagree.
            ForSourceKind::Producer(n) => Ok(ForSource::producer(renamed(n), source.span)),
            // A derivation's `where`s read the module's names as an inline
            // comprehension's do, and its producer's elements as its own.
            ForSourceKind::Derived { base, modifiers } => {
                use polydat_grammar::comprehension::spec::Modifier;
                let base = renamed(base);
                let elements = self
                    .producers_seen
                    .iter()
                    .rev()
                    .find(|p| p.name == base)
                    .map(|p| p.comprehension.coordinate_names())
                    .unwrap_or_default();
                let modifiers = modifiers
                    .iter()
                    .map(|m| match m {
                        Modifier::Where(predicate) => {
                            rename(predicate.clone(), &elements).map(Modifier::Where)
                        }
                        other => Ok(other.clone()),
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                Ok(ForSource::derived(base, modifiers, source.span))
            }
            ForSourceKind::Comprehension(_) => {
                let text = rename(source.to_text(), &[])?;
                let rewritten = super::parser::for_source_from_text(&text, source.span, true)?;
                let ForSourceKind::Comprehension(c) = &rewritten.kind else {
                    return Ok(rewritten);
                };
                // The rewrite renames the wires a source references, so
                // the text is the rewritten tree's own, not the one the
                // module body wrote (comprehension_forms.md §8).
                let c = self.rewrite_generators(c, prefix, module_inputs, arg_map, source.span)?;
                ForSource::comprehension(c, source.span).ok_or_else(|| {
                    format!(
                        "producer inside module '{prefix}': the rewritten comprehension \
                         `{text}` is outside the text grammar"
                    )
                })
            }
        }
    }

    /// `expr` with each comprehension written as a call's argument
    /// rewritten against the caller ([`Self::rewrite_for_source`]), at
    /// any depth of calls and operators, before the rest of the
    /// expression is ([`Self::rewrite_module_expr`]), which leaves a
    /// comprehension as it is.
    fn rewrite_argument_sources(
        &self,
        expr: &Expr,
        prefix: &str,
        module_inputs: &[String],
        arg_map: &std::collections::HashMap<String, Arg>,
        module_stmts: &[Statement],
    ) -> Result<Expr, String> {
        let walk = |e: &Expr| {
            self.rewrite_argument_sources(e, prefix, module_inputs, arg_map, module_stmts)
        };
        Ok(match expr {
            Expr::For(source) => Expr::For(Box::new(self.rewrite_for_source(
                source,
                prefix,
                module_inputs,
                arg_map,
                module_stmts,
            )?)),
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
            Expr::Member { base, member, span } => Expr::member(walk(base)?, member.clone(), *span),
            other => other.clone(),
        })
    }

    /// Rewrite the generator-call expressions of a comprehension against
    /// the caller's arguments, as [`Self::rewrite_module_expr`] does for
    /// a binding. `at` is the source's position, which every position
    /// of a generator it reads again takes ([`super::lexer::lex_at`]).
    fn rewrite_generators(
        &self,
        c: &crate::iteration::comprehension::Comprehension,
        prefix: &str,
        module_inputs: &[String],
        arg_map: &std::collections::HashMap<String, Arg>,
        at: crate::dsl::lexer::Span,
    ) -> Result<crate::iteration::comprehension::Comprehension, String> {
        use crate::iteration::comprehension::Comprehension as K;
        use crate::iteration::comprehension::source::Source;
        Ok(match c {
            K::Clause {
                name,
                source:
                    Source::Generator {
                        expr,
                        cardinality_hint,
                    },
            } => {
                // A range with computed bounds is no expression, and each
                // of its operands is one: each is rewritten as an
                // expression, `0..v` reading the caller's argument for
                // `v`. An operand with a placeholder in it (`{n}`) reads
                // the scope through it, which the source's text has
                // already renamed.
                if let Some(spans) =
                    polydat_grammar::comprehension::source::range_operand_spans(expr)
                {
                    let mut text = String::with_capacity(expr.len());
                    let mut end = 0;
                    for span in spans {
                        let operand = &expr[span.clone()];
                        text.push_str(&expr[end..span.start]);
                        if operand.contains('{') {
                            text.push_str(operand);
                        } else {
                            let parsed = super::tile::parse_hole_expr(operand, at).map_err(|e| {
                                format!(
                                    "range operand `{operand}` of `{expr}` in projection element \
                                     '{name}': {e}"
                                )
                            })?;
                            let rewritten =
                                self.rewrite_module_expr(&parsed, prefix, module_inputs, arg_map);
                            // A name or a number is read as itself; any
                            // other expression is kept whole, whatever
                            // its operators.
                            let written = super::pprint::pp_expr(&rewritten);
                            if super::traversal::is_plain_name(&written)
                                || polydat_grammar::comprehension::spec::read_number(&written)
                                    .is_some()
                            {
                                text.push_str(&written);
                            } else {
                                text.push_str(&format!("({written})"));
                            }
                        }
                        end = span.end;
                    }
                    text.push_str(&expr[end..]);
                    return Ok(K::Clause {
                        name: name.clone(),
                        source: Source::Generator {
                            expr: text,
                            cardinality_hint: *cardinality_hint,
                        },
                    });
                }
                // Any other source that is no expression reads the scope
                // only through its placeholders, which the source's text
                // has already renamed.
                let parsed = match super::tile::parse_hole_expr(expr, at) {
                    Ok(parsed) => parsed,
                    Err(_) if expr.contains('{') => return Ok(c.clone()),
                    Err(e) => {
                        return Err(format!(
                            "generator `{expr}` in projection element '{name}': {e}"
                        ));
                    }
                };
                let rewritten = self.rewrite_module_expr(&parsed, prefix, module_inputs, arg_map);
                K::Clause {
                    name: name.clone(),
                    source: Source::Generator {
                        expr: super::pprint::pp_expr(&rewritten),
                        cardinality_hint: *cardinality_hint,
                    },
                }
            }
            K::Clause { .. } => c.clone(),
            K::Cartesian { children } => K::Cartesian {
                children: children
                    .iter()
                    .map(|ch| self.rewrite_generators(ch, prefix, module_inputs, arg_map, at))
                    .collect::<Result<_, _>>()?,
            },
            K::Zip { children, mode } => K::Zip {
                children: children
                    .iter()
                    .map(|ch| self.rewrite_generators(ch, prefix, module_inputs, arg_map, at))
                    .collect::<Result<_, _>>()?,
                mode: *mode,
            },
            K::Union { children } => K::Union {
                children: children
                    .iter()
                    .map(|ch| self.rewrite_generators(ch, prefix, module_inputs, arg_map, at))
                    .collect::<Result<_, _>>()?,
            },
            K::Filter { child, predicate } => K::Filter {
                child: Box::new(self.rewrite_generators(
                    child,
                    prefix,
                    module_inputs,
                    arg_map,
                    at,
                )?),
                predicate: predicate.clone(),
            },
            K::Order {
                child,
                strategy,
                truncation,
                seed,
            } => K::Order {
                child: Box::new(self.rewrite_generators(
                    child,
                    prefix,
                    module_inputs,
                    arg_map,
                    at,
                )?),
                strategy: *strategy,
                truncation: *truncation,
                seed: *seed,
            },
        })
    }

    /// Rewrite an expression from a module, substituting input references
    /// with the caller's arguments and prefixing internal names.
    pub(super) fn rewrite_module_expr(
        &self,
        expr: &Expr,
        prefix: &str,
        module_inputs: &[String],
        arg_map: &std::collections::HashMap<String, Arg>,
    ) -> Expr {
        match expr {
            Expr::Ident(name, span) => {
                if module_inputs.contains(name) {
                    // Replace with caller's argument
                    if let Some(arg) = arg_map.get(name) {
                        match arg {
                            Arg::Positional(e) | Arg::Named(_, e) => e.clone(),
                        }
                    } else {
                        // Unresolved module input — keep as-is (becomes
                        // a coordinate reference in the caller)
                        Expr::Ident(name.clone(), *span)
                    }
                } else {
                    // Internal name — prefix it
                    Expr::Ident(format!("{prefix}{name}"), *span)
                }
            }
            Expr::Call(call) => {
                // A call of a function parameter calls the name the
                // inlining binds it under (module_system.md §8).
                let func = match arg_map.get(&call.func) {
                    Some(Arg::Positional(Expr::Ident(bound, _)))
                        if module_inputs.contains(&call.func) && self.is_function(bound) =>
                    {
                        bound.clone()
                    }
                    _ => call.func.clone(),
                };
                // A `fold`'s function, written in the body as an expression
                // over the split's names, reads them as the fold's own
                // (carried_folds.md §3.4.1): they shadow the body's names
                // and its parameters there, and stay as written.
                let split_names = ["cur", "prev", "first", "acc", "n", "pos"];
                let shadowed = (call.func == "fold" && !self.has_known_module("fold")).then(|| {
                    let inputs: Vec<String> = module_inputs
                        .iter()
                        .cloned()
                        .chain(split_names.iter().map(|n| n.to_string()))
                        .collect();
                    let mut args = arg_map.clone();
                    for n in split_names {
                        args.remove(n);
                    }
                    (inputs, args)
                });
                let rewrite = |name: Option<&str>, e: &Expr| match (&shadowed, name) {
                    (Some((inputs, args)), Some("split" | "map" | "step" | "unstep")) => {
                        self.rewrite_module_expr(e, prefix, inputs, args)
                    }
                    _ => self.rewrite_module_expr(e, prefix, module_inputs, arg_map),
                };
                let rewritten_args: Vec<Arg> = call
                    .args
                    .iter()
                    .map(|arg| match arg {
                        Arg::Positional(e) => Arg::Positional(rewrite(None, e)),
                        Arg::Named(n, e) => Arg::Named(n.clone(), rewrite(Some(n), e)),
                    })
                    .collect();
                Expr::Call(CallExpr {
                    func,
                    args: rewritten_args,
                    span: call.span,
                })
            }
            Expr::ArrayLit(elems, span) => Expr::ArrayLit(
                elems
                    .iter()
                    .map(|e| self.rewrite_module_expr(e, prefix, module_inputs, arg_map))
                    .collect(),
                *span,
            ),
            Expr::BinOp(lhs, op, rhs) => Expr::BinOp(
                Box::new(self.rewrite_module_expr(lhs, prefix, module_inputs, arg_map)),
                *op,
                Box::new(self.rewrite_module_expr(rhs, prefix, module_inputs, arg_map)),
            ),
            Expr::UnaryNeg(inner, span) => Expr::UnaryNeg(
                Box::new(self.rewrite_module_expr(inner, prefix, module_inputs, arg_map)),
                *span,
            ),
            Expr::UnaryBitNot(inner, span) => Expr::UnaryBitNot(
                Box::new(self.rewrite_module_expr(inner, prefix, module_inputs, arg_map)),
                *span,
            ),
            Expr::Cast(inner, ty, span) => Expr::Cast(
                Box::new(self.rewrite_module_expr(inner, prefix, module_inputs, arg_map)),
                *ty,
                *span,
            ),
            // A dotted name whose first level is a parameter, or a record
            // the body has bound, is a member of it (type_system.md §8):
            // the levels after it are read of that name rewritten, the
            // parameter's argument or the record's prefixed name. Any
            // other is a projection, which a module's scope has none of,
            // left as written so its refusal names it so.
            Expr::FieldAccess {
                source,
                field,
                span,
            } => {
                let mut levels = source.split("__");
                let root = levels.next().unwrap_or(source);
                if !module_inputs.iter().any(|i| i == root)
                    && !self.records.contains_key(&format!("{prefix}{root}"))
                {
                    return expr.clone();
                }
                let base = self.rewrite_module_expr(
                    &Expr::Ident(root.to_string(), *span),
                    prefix,
                    module_inputs,
                    arg_map,
                );
                levels
                    .chain(std::iter::once(field.as_str()))
                    .fold(base, |e, m| Expr::member(e, m, *span))
            }
            Expr::Member { base, member, span } => Expr::member(
                self.rewrite_module_expr(base, prefix, module_inputs, arg_map),
                member.clone(),
                *span,
            ),
            other => other.clone(),
        }
    }

    /// Resolve a module by name.
    ///
    /// Resolution order:
    /// 1. Cache (already resolved)
    /// 2. `<name>.polydat` in `source_dir` (workload-local)
    /// 3. Any `.polydat` in `source_dir` containing a matching binding
    /// 4. Same two searches for each library path
    ///    (`CompileOptions::lib_paths`, the binary's `--lib`)
    /// 5. Embedded stdlib
    ///
    /// The program's own file is never searched (`program_file`). A
    /// module a directory gives whose name the embedded standard library
    /// also resolves hides the standard library's, and is recorded on
    /// the tree's compile ledger as a [`ModuleShadow`](crate::kernel::ModuleShadow)
    /// (module_system.md §2).
    pub(super) fn resolve_module(&mut self, name: &str) -> Result<Option<&ResolvedModule>, String> {
        if self.module_cache.contains_key(name) {
            return Ok(self.module_cache.get(name));
        }

        // Strategies 1-3: the program's directory, then each library
        // directory. Files are read and parsed once per process and
        // reused while unmodified, so a cold compile of a large
        // directory pays for each file once, not once per unknown name.
        let mut dirs: Vec<PathBuf> = Vec::new();
        if let Some(source_dir) = &self.source_dir {
            dirs.push(source_dir.clone());
        }
        dirs.extend(self.polydat_lib_paths.iter().cloned());
        let program_file = self.program_file.as_deref();
        let mut found: Option<(PathBuf, ResolvedModule)> = None;
        'dirs: for dir in &dirs {
            // <name>.polydat first: the file named for the module.
            let named = dir.join(format!("{name}.polydat"));
            if named.exists() && !is_program_file(&named, program_file) {
                let ast = parsed_file(&named)
                    .ok_or_else(|| format!("failed to read module '{}'", named.display()))??;
                found = Some((named, Self::module_from_ast(&ast, name)?));
                break;
            }
            // Then any .polydat in the directory that exports the name.
            for path in polydat_files_in(dir) {
                if is_program_file(&path, program_file) {
                    continue;
                }
                let Some(Ok(ast)) = parsed_file(&path) else {
                    continue;
                };
                if let Ok(resolved) = Self::module_from_ast(&ast, name) {
                    found = Some((path, resolved));
                    break 'dirs;
                }
            }
        }
        if let Some((path, mut resolved)) = found {
            if let Some(stdlib) = self.resolve_stdlib(name)? {
                self.ledger
                    .record_module_shadow(crate::kernel::ModuleShadow {
                        module: name.to_string(),
                        file: path.clone(),
                        stdlib_file: stdlib.origin.unwrap_or_default(),
                    });
            }
            resolved.origin = Some(file_label(&path));
            self.module_cache.insert(name.to_string(), resolved);
            return Ok(self.module_cache.get(name));
        }

        // Strategy 4: embedded stdlib
        if let Some(resolved) = self.resolve_stdlib(name)? {
            self.module_cache.insert(name.to_string(), resolved);
            return Ok(self.module_cache.get(name));
        }

        Ok(None)
    }

    /// Search the embedded stdlib for a module, over its files parsed
    /// once per process ([`stdlib_files`]).
    fn resolve_stdlib(&self, name: &str) -> Result<Option<ResolvedModule>, String> {
        for (filename, ast) in stdlib_files() {
            if let Ok(mut resolved) = Self::module_from_ast(ast, name) {
                resolved.origin = Some((*filename).to_string());
                return Ok(Some(resolved));
            }
        }
        Ok(None)
    }

    /// Insert the file's formal module definitions into the cache.
    ///
    /// Make every formal module defined in `file` resolvable by name in
    /// this compile, ahead of the filesystem and the embedded library.
    /// A definition in the program shadows a library node of the same
    /// name, so an author's `pick(...)` is the author's. A signature that
    /// names a type that is neither a keyword nor an alias the scope sees
    /// is refused, naming the module (type_system.md §8.2).
    pub(super) fn register_local_modules(&mut self, file: &PolydatFile) -> Result<(), String> {
        let aliases = file_aliases(&file.statements)?;
        for stmt in &file.statements {
            if let Statement::ModuleDef(mdef) = stmt {
                // A body binds each name once, as a program does; the
                // refusal names the body's binding as written, where the
                // inlined body would name the node it lowers to.
                let mut bound: std::collections::HashMap<&str, super::lexer::Span> =
                    std::collections::HashMap::new();
                for b in mdef.body.iter().filter_map(|s| match s {
                    Statement::Binding(b) => Some(b),
                    _ => None,
                }) {
                    for target in &b.targets {
                        if let Some(first) = bound.insert(target, b.span) {
                            return Err(format!(
                                "module '{}' (line {}): its body binds `{target}` twice, at {first} \
                                 and at {}; a name is bound once in a scope",
                                mdef.name, mdef.span.line, b.span
                            ));
                        }
                    }
                }
                let resolved = Self::resolved_from_def(mdef, aliases.clone());
                // A signature names only types there are, whether or not
                // the program calls the module.
                self.module_shapes(&resolved).map_err(|e| {
                    format!("module '{}' (line {}): {e}", mdef.name, mdef.span.line)
                })?;
                self.module_cache.insert(mdef.name.clone(), resolved);
            }
        }
        Ok(())
    }

    fn resolved_from_def(
        mdef: &crate::dsl::ast::ModuleDef,
        aliases: std::collections::HashMap<String, TypeExpr>,
    ) -> ResolvedModule {
        ResolvedModule {
            inputs: mdef.params.iter().map(|p| p.name.clone()).collect(),
            input_types: mdef.params.iter().map(|p| Some(p.typ.clone())).collect(),
            outputs: mdef.outputs.iter().map(|o| o.name.clone()).collect(),
            output_types: mdef.outputs.iter().map(|o| Some(o.typ.clone())).collect(),
            aliases,
            is_formal: true,
            line: Some(mdef.span.line),
            origin: None,
            statements: mdef.body.clone(),
        }
    }

    /// The type a call to the known module `name` answers, for type
    /// inference: its first output's declared type. `None` for a module
    /// this compile does not know, and for an output declared with no
    /// type, a compatibility module's, which keeps the type its body
    /// answers once it is inlined.
    pub(super) fn module_output_type(&self, name: &str) -> Option<crate::ast::PortType> {
        let module = self.module_cache.get(name)?;
        let declared = module.output_types.first()?.as_ref()?.keyword()?;
        crate::ast::PortType::from_keyword(declared)
    }

    /// Whether `name` is a module this compile already knows: defined in
    /// the program or resolved earlier. Cheap, so callers may consult it
    /// before the function registry.
    pub(super) fn has_known_module(&self, name: &str) -> bool {
        self.module_cache.contains_key(name)
    }

    /// Resolve `target_name` from an already-parsed file: a formal
    /// module definition of that name, else the subgraph that produces
    /// a binding of that name.
    fn module_from_ast(ast: &PolydatFile, target_name: &str) -> Result<ResolvedModule, String> {
        // Strategy 1: look for a formal ModuleDef with matching name
        for stmt in &ast.statements {
            if let Statement::ModuleDef(mdef) = stmt
                && mdef.name == target_name
            {
                return Ok(Self::resolved_from_def(
                    mdef,
                    file_aliases(&ast.statements)?,
                ));
            }
        }

        // Strategy 2: subgraph extraction by binding name
        // Build a map: binding name → (statement index, references)
        let mut name_to_idx: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        let mut stmt_refs: Vec<HashSet<String>> = Vec::new();

        for (i, stmt) in ast.statements.iter().enumerate() {
            let (names, expr) = match stmt {
                Statement::InputDecl(_)
                | Statement::ModuleDef(_)
                | Statement::ExternPort(_)
                | Statement::Cursor(_)
                | Statement::Pragma { .. }
                | Statement::For(_)
                | Statement::Tile(_)
                | Statement::TypeDef(_) => {
                    stmt_refs.push(HashSet::new());
                    continue;
                }
                Statement::Binding(b) => (b.targets.clone(), &b.value),
            };
            for name in &names {
                name_to_idx.insert(name.clone(), i);
            }
            let mut refs = HashSet::new();
            collect_references(expr, &mut refs);
            stmt_refs.push(refs);
        }

        // Check that the target binding exists in this file
        let target_idx = match name_to_idx.get(target_name) {
            Some(&idx) => idx,
            None => return Err(format!("no binding named '{target_name}' in module")),
        };

        // Trace backward from target to find all needed statements
        let mut needed: HashSet<usize> = HashSet::new();
        let mut worklist = vec![target_idx];
        while let Some(idx) = worklist.pop() {
            if !needed.insert(idx) {
                continue;
            }
            if idx < stmt_refs.len() {
                for ref_name in &stmt_refs[idx] {
                    if let Some(&dep_idx) = name_to_idx.get(ref_name) {
                        worklist.push(dep_idx);
                    }
                }
            }
        }

        // Extract only the needed statements, preserving order
        let extracted: Vec<Statement> = ast
            .statements
            .iter()
            .enumerate()
            .filter(|(i, _)| needed.contains(i))
            .map(|(_, s)| s.clone())
            .collect();

        if extracted.is_empty() {
            return Err(format!("empty subgraph for '{target_name}'"));
        }

        // Infer inputs: referenced names not defined within the subgraph
        let mut defined: HashSet<String> = HashSet::new();
        let mut referenced: HashSet<String> = HashSet::new();
        for stmt in &extracted {
            match stmt {
                Statement::InputDecl(d) => {
                    defined.insert(d.name.clone());
                }
                Statement::Binding(b) => {
                    for t in &b.targets {
                        defined.insert(t.clone());
                    }
                }
                Statement::ModuleDef(_) | Statement::ExternPort(_) => {}
                Statement::Cursor(_) => {}
                Statement::Pragma { .. } => {}
                Statement::For(_) => {}
                Statement::Tile(_) => {}
                Statement::TypeDef(_) => {}
            }
        }
        for stmt in &extracted {
            let expr = match stmt {
                Statement::InputDecl(_)
                | Statement::ModuleDef(_)
                | Statement::ExternPort(_)
                | Statement::Cursor(_)
                | Statement::Pragma { .. }
                | Statement::For(_)
                | Statement::Tile(_)
                | Statement::TypeDef(_) => continue,
                Statement::Binding(b) => &b.value,
            };
            collect_references(expr, &mut referenced);
        }

        let mut inputs: Vec<String> = referenced
            .into_iter()
            .filter(|name| !defined.contains(name))
            .collect();
        inputs.sort();

        Ok(ResolvedModule {
            input_types: inputs.iter().map(|_| None).collect(),
            inputs,
            outputs: vec![target_name.to_string()],
            output_types: vec![None],
            aliases: std::collections::HashMap::new(),
            is_formal: false,
            line: None,
            origin: None,
            statements: extracted,
        })
    }
}
/// The names a module tile's holes, branch conditions and projection
/// sources read, less the names a projection around them binds: a
/// comprehension's coordinates (`@for k in 1..3`), or the coordinates of
/// the producer of the body it projects (`@for grid`, `grid := for k in
/// …`).
fn tile_reads(
    pieces: &[crate::dsl::ast::TilePiece],
    bound: &std::collections::BTreeSet<String>,
    module_stmts: &[Statement],
    out: &mut std::collections::BTreeSet<String>,
) {
    use crate::dsl::ast::{ForSourceKind, TilePiece};
    let read = |e: &Expr, out: &mut std::collections::BTreeSet<String>| {
        let mut names = std::collections::BTreeSet::new();
        super::refs::collect_expr_refs(e, &mut names);
        out.extend(names.into_iter().filter(|n| !bound.contains(n)));
    };
    for piece in pieces {
        match piece {
            TilePiece::Static(_) => {}
            TilePiece::Hole(h) => read(&h.expr, out),
            TilePiece::Branch {
                cond,
                then,
                otherwise,
                ..
            } => {
                read(cond, out);
                tile_reads(then, bound, module_stmts, out);
                if let Some(o) = otherwise {
                    tile_reads(o, bound, module_stmts, out);
                }
            }
            TilePiece::Projection { source, body, .. } => {
                let mut inner = bound.clone();
                inner.extend(source.element_names());
                if let ForSourceKind::Producer(name) | ForSourceKind::Derived { base: name, .. } =
                    &source.kind
                {
                    if !bound.contains(name) {
                        out.insert(name.clone());
                    }
                    inner.extend(producer_elements(name, module_stmts));
                }
                tile_reads(body, &inner, module_stmts, out);
            }
        }
    }
}

/// The coordinate names of the producer `name` the module body binds:
/// its comprehension's, or, for a producer over another
/// (`corners := for base where …`), that one's, followed to the
/// comprehension. None for a name the body binds no producer to.
fn producer_elements(name: &str, module_stmts: &[Statement]) -> Vec<String> {
    use crate::dsl::ast::ForSourceKind;
    let mut name = name.to_string();
    // A chain longer than the body has bindings is a cycle; stop there.
    for _ in 0..=module_stmts.len() {
        let source = module_stmts.iter().find_map(|s| match s {
            Statement::Binding(b) if b.targets.contains(&name) => match &b.value {
                Expr::For(f) => Some(f),
                _ => None,
            },
            _ => None,
        });
        match source.map(|f| &f.kind) {
            Some(ForSourceKind::Comprehension(c)) => return c.coordinate_names(),
            Some(ForSourceKind::Producer(base) | ForSourceKind::Derived { base, .. }) => {
                name = base.clone();
            }
            None => return Vec::new(),
        }
    }
    Vec::new()
}

/// The names the comprehensions `expr` holds read through a placeholder
/// (`{n}`) or as a range's bare bound or step (`n` in `0..n`), at any
/// depth of calls and operators, into `out`.
fn comprehension_placeholders(expr: &Expr, out: &mut std::collections::BTreeSet<String>) {
    match expr {
        Expr::For(source) => {
            out.extend(placeholder_names(&source.to_text()));
            if let crate::dsl::ast::ForSourceKind::Comprehension(c) = &source.kind {
                out.extend(c.range_operand_names());
            }
        }
        Expr::Call(call) => {
            for a in &call.args {
                match a {
                    Arg::Positional(e) | Arg::Named(_, e) => comprehension_placeholders(e, out),
                }
            }
        }
        Expr::BinOp(l, _, r) => {
            comprehension_placeholders(l, out);
            comprehension_placeholders(r, out);
        }
        Expr::UnaryNeg(e, _)
        | Expr::UnaryBitNot(e, _)
        | Expr::Cast(e, _, _)
        | Expr::Member { base: e, .. } => comprehension_placeholders(e, out),
        _ => {}
    }
}

/// Refuse a formal module whose body reads a name that is neither one
/// of its parameters nor a binding or tile of its own
/// (module_system.md §4): a module reads only what its call passes it,
/// so the same call means the same thing wherever it is written. A
/// producer's names are checked where it is lowered.
/// The names `expr` reads ([`super::refs::collect_expr_refs`]), where a
/// `fold`'s function arguments, its step, map, split and unstep, read
/// the split's names (`cur`, `prev`, `first`, `acc`, `n`, `pos`) as the
/// fold's own, which the fold binds per element (carried_folds.md
/// §3.4.1): those are no reads of the body.
fn closed_reads(expr: &Expr, out: &mut std::collections::BTreeSet<String>) {
    const SPLIT_NAMES: [&str; 6] = ["cur", "prev", "first", "acc", "n", "pos"];
    match expr {
        Expr::Call(call) if call.func == "fold" => {
            for (i, arg) in call.args.iter().enumerate() {
                let (inner, function) = match arg {
                    Arg::Positional(e) => (e, i == 1 || i == 3),
                    Arg::Named(n, e) => {
                        (e, ["step", "map", "split", "unstep"].contains(&n.as_str()))
                    }
                };
                if function {
                    let mut own = std::collections::BTreeSet::new();
                    closed_reads(inner, &mut own);
                    out.extend(
                        own.into_iter()
                            .filter(|n| !SPLIT_NAMES.contains(&n.as_str())),
                    );
                } else {
                    closed_reads(inner, out);
                }
            }
        }
        Expr::Call(call) => {
            for arg in &call.args {
                let (Arg::Positional(e) | Arg::Named(_, e)) = arg;
                closed_reads(e, out);
            }
        }
        Expr::BinOp(lhs, _, rhs) => {
            closed_reads(lhs, out);
            closed_reads(rhs, out);
        }
        Expr::UnaryNeg(inner, _)
        | Expr::UnaryBitNot(inner, _)
        | Expr::Cast(inner, _, _)
        | Expr::Member { base: inner, .. } => closed_reads(inner, out),
        Expr::ArrayLit(elems, _) => {
            for e in elems {
                closed_reads(e, out);
            }
        }
        other => super::refs::collect_expr_refs(other, out),
    }
}

fn closed_body_check(
    func_name: &str,
    module_line: Option<usize>,
    span: crate::dsl::lexer::Span,
    module_inputs: &[String],
    module_stmts: &[Statement],
) -> Result<(), String> {
    use std::collections::BTreeSet;
    let own: BTreeSet<&str> = module_stmts
        .iter()
        .flat_map(|s| match s {
            Statement::Binding(b) => b.targets.iter().map(String::as_str).collect(),
            Statement::Tile(t) => vec![t.name.as_str()],
            _ => Vec::new(),
        })
        .chain(module_inputs.iter().map(String::as_str))
        .collect();
    for stmt in module_stmts {
        let mut reads = BTreeSet::new();
        match stmt {
            Statement::Binding(b) if !matches!(b.value, Expr::For(_)) => {
                closed_reads(&b.value, &mut reads);
            }
            Statement::Tile(t) => {
                tile_reads(&t.pieces, &BTreeSet::new(), module_stmts, &mut reads);
            }
            _ => continue,
        }
        if let Some(name) = reads.iter().find(|n| !own.contains(n.as_str())) {
            let declared = module_line
                .map(|l| format!(" (line {l})"))
                .unwrap_or_default();
            return Err(format!(
                "{}: module `{func_name}`{declared} reads `{name}`, \
                 which is neither one of its parameters nor a binding of its body; a \
                 module reads only what its call passes it: declare `{name}` a parameter \
                 and pass it",
                span,
            ));
        }
    }
    Ok(())
}
