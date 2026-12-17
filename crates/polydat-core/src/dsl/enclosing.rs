// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The scopes around the one a compile assembles (polydat_grammar.md
//! §4, scope_model.md §3).
//!
//! A body of another scope reads that scope's names. A `for` body gets
//! them from the program it is written in, which cascades each one the
//! body reads ([`child_file`](super::traversal::child_file)). A scope
//! module built under a parent gets them from the parent's kernel,
//! which a scope builder describes here
//! ([`EnclosingScope::of_kernel`]). Either way the compile of the body
//! holds an [`EnclosingScope`], and through it:
//!
//! - a name a module body reads and declares nowhere is the parent's,
//!   cascaded into the body as an extern typed as the parent has it, or
//!   refused ([`EnclosingScope::undeclared_refusal`]); a coordinate of the
//!   parent is the module's own coordinate of that name;
//! - a projection of an enclosing scope's cursor (`q.ordinal`) is that
//!   scope's projection wire, cascaded into the body as an extern of the
//!   wire's name (`q__ordinal`), the same externs `child_file` writes for
//!   a `for` body ([`EnclosingScope::cascade`]);
//! - a projection of no cursor, or one the cursor lacks, is refused
//!   naming the scope the cursor was found in
//!   ([`EnclosingScope::find_cursor`]).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::ast::PortType;
use crate::dsl::ast::{PolydatFile, Statement};
use crate::iteration::source::SourceSchema;

/// One scope around the scope a compile assembles, as far as the
/// compile can see it.
#[derive(Debug, Clone)]
pub(crate) struct EnclosingScope {
    /// How a refusal names the scope: "the scope this module is built
    /// under", or "the scope `for x in 0..3` at line 3, col 1 opens in".
    label: String,
    /// Every name the scope has, each output and each input, with what
    /// it is there, when the scope decides what a body built under it may
    /// read (a module's parent); `None` for a scope whose names reach the
    /// body through the compile's own cascade (a `for` body's).
    names: Option<BTreeMap<String, ScopeName>>,
    /// The cursors the scope declares.
    cursors: Vec<SourceSchema>,
    /// The projections of a cursor of a scope further out that this
    /// scope carries, by the cursor's name: each one this scope reads,
    /// which it holds as an input of the projection's wire.
    carried: BTreeMap<String, Vec<String>>,
    /// The scope around this one, where the compile knows it.
    outer: Option<Arc<EnclosingScope>>,
    /// The wires the scope's streams are read by (carried_folds.md
    /// §5.4): a body built under it that folds one is refused, since a
    /// carry folds a stream only in the scope that declares it.
    streams: std::collections::BTreeSet<String>,
}

/// What a name is in the scope a module is built under.
#[derive(Debug, Clone, Copy)]
enum ScopeName {
    /// One of the scope's coordinates, which `put_coordinates` positions:
    /// a module that reads it undeclared has its own coordinate of the
    /// name, as a `for` body has its own `cycle`.
    Coordinate,
    /// Any other output or input, of this type: a module that reads it
    /// undeclared reads the scope's value, through an extern of the name
    /// the binder fills.
    Wire(PortType),
}

/// Where [`EnclosingScope::find_cursor`] found a cursor.
pub(crate) enum CursorFound<'a> {
    /// A scope around the body declares it.
    Declared {
        /// The cursor's schema there.
        schema: &'a SourceSchema,
        /// The scope's label.
        scope: &'a str,
    },
    /// A scope around the body carries some of its projections from a
    /// scope further out.
    Carried {
        /// The projections it carries, dotted after the cursor's name.
        paths: &'a [String],
        /// The scope's label.
        scope: &'a str,
    },
}

impl EnclosingScope {
    /// The scope a module built under `parent` reads: every output and
    /// input `parent` has with its type, its cursors, and the
    /// projections it carries of cursors further out. The parent's own
    /// parent is not known from its kernel, so the scope has no outer.
    pub(crate) fn of_kernel(parent: &dyn crate::kernel::Kernel) -> Self {
        let mut names = BTreeMap::new();
        let coordinates = parent.coord_count();
        for name in parent.output_names() {
            let ty = parent.output_type(&name).unwrap_or(PortType::Dyn);
            names.insert(name, ScopeName::Wire(ty));
        }
        for (index, name) in parent.input_names().into_iter().enumerate() {
            let what = if index < coordinates {
                ScopeName::Coordinate
            } else {
                ScopeName::Wire(parent.input_port_type(&name).unwrap_or(PortType::Dyn))
            };
            names.insert(name, what);
        }
        let cursors = parent.cursor_schemas().to_vec();
        let mut carried: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for name in parent.input_names() {
            if name.starts_with('_') {
                continue;
            }
            let Some((base, path)) = name.split_once("__") else {
                continue;
            };
            if base.is_empty() || path.is_empty() || cursors.iter().any(|c| c.name == base) {
                continue;
            }
            carried
                .entry(base.to_string())
                .or_default()
                .push(path.replace("__", "."));
        }
        let streams = parent
            .streams()
            .iter()
            .flat_map(|s| {
                s.members.iter().map(|(m, _)| {
                    if m.is_empty() {
                        s.name.clone()
                    } else {
                        format!("{}__{}", s.name, m.replace('.', "__"))
                    }
                })
            })
            .collect();
        Self {
            label: "the scope this module is built under".into(),
            names: Some(names),
            cursors,
            carried,
            outer: None,
            streams,
        }
    }

    /// The scope a `for` body opens in, labelled `label`: the cursors it
    /// declares, inside `outer` when it is itself a body. Its names reach
    /// the body by the traversal's cascade, so it decides none.
    pub(crate) fn traversal(
        label: String,
        cursors: Vec<SourceSchema>,
        outer: Option<Arc<EnclosingScope>>,
        streams: std::collections::BTreeSet<String>,
    ) -> Self {
        Self {
            label,
            names: None,
            cursors,
            carried: BTreeMap::new(),
            outer,
            streams,
        }
    }

    /// Whether `name`, a wire read by a member path (`x.m` as `x__m`),
    /// is a stream's of this scope or of a scope around it.
    pub(crate) fn is_stream(&self, name: &str) -> bool {
        let flat = name.replace('.', "__");
        self.streams.contains(&flat) || self.outer.as_ref().is_some_and(|o| o.is_stream(&flat))
    }

    /// Whether this scope decides the names a body built under it reads:
    /// a module's parent does.
    pub(crate) fn resolves_names(&self) -> bool {
        self.names.is_some()
    }

    /// Whether this scope has `name`, as an output or an input.
    pub(crate) fn has(&self, name: &str) -> bool {
        self.names.as_ref().is_some_and(|n| n.contains_key(name))
    }

    /// The names this scope has, outputs and inputs, when it decides the
    /// names a body built under it reads ([`Self::resolves_names`]).
    pub(crate) fn names(&self) -> impl Iterator<Item = &str> {
        self.names.iter().flat_map(|n| n.keys().map(String::as_str))
    }

    /// The type of this scope's `name`, when it has the name and it is
    /// not one of the scope's coordinates: what a module that reads the
    /// name undeclared takes it as.
    fn wire_type(&self, name: &str) -> Option<PortType> {
        match self.names.as_ref()?.get(name)? {
            ScopeName::Wire(ty) => Some(*ty),
            ScopeName::Coordinate => None,
        }
    }

    /// The cursor named `base` in the nearest scope around the body that
    /// declares it or carries its projections, with that scope's label.
    pub(crate) fn find_cursor(&self, base: &str) -> Option<CursorFound<'_>> {
        if let Some(schema) = self.cursors.iter().find(|c| c.name == base) {
            return Some(CursorFound::Declared {
                schema,
                scope: &self.label,
            });
        }
        if let Some(paths) = self.carried.get(base) {
            return Some(CursorFound::Carried {
                paths,
                scope: &self.label,
            });
        }
        self.outer.as_ref()?.find_cursor(base)
    }

    /// The externs a module body built under this scope declares for
    /// what it reads of the scope and does not declare: each of `names`
    /// (the names it reads undeclared, which this scope has) that is not
    /// a coordinate here, and each of `projections` (the wires of the
    /// projections it reads of cursors it does not declare,
    /// [`super::traversal::outer_projection_wires`]) this scope has, each
    /// typed as this scope has it. They are the externs a `for` body gets
    /// for the same reads ([`super::traversal::child_file`]), so a module
    /// body reads its parent's names and its parent's cursor projections
    /// as a `for` body reads its scope's. A projection whose wire this
    /// scope does not have is left to the compile, which refuses it
    /// (`Compiler::projection_refusal`).
    pub(crate) fn cascade(&self, names: &[String], projections: &[String]) -> Vec<Statement> {
        let span = crate::dsl::lexer::Span::new(0, 0);
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        names
            .iter()
            .chain(projections)
            .filter(|name| seen.insert(name.as_str()))
            .filter_map(|name| {
                let ty = self.wire_type(name)?;
                Some(super::traversal::cascade_extern(name, ty, span))
            })
            .collect()
    }

    /// The refusal of the names in `unknown`, which a module body built
    /// under this scope reads and nothing declares: each with the
    /// binding that reads it and where, and the nearest of `known`, the
    /// module's own names and this scope's, where one is near
    /// ([`nearest_name`](crate::iteration::comprehension::nearest_name),
    /// the suggestion a V3 refusal makes).
    pub(crate) fn undeclared_refusal(
        &self,
        file: &PolydatFile,
        unknown: &[String],
        known: &BTreeSet<String>,
    ) -> String {
        let all_known: BTreeSet<&str> = known
            .iter()
            .map(String::as_str)
            .chain(self.names.iter().flat_map(|n| n.keys().map(String::as_str)))
            .collect();
        let each: Vec<String> = unknown
            .iter()
            .map(|name| match first_read(file, name) {
                Some((target, span)) => format!("`{name}` read by `{target}` at {span}"),
                None => format!("`{name}`"),
            })
            .collect();
        let mut out = format!(
            "{} {} declared neither by this module nor by {}",
            each.join(", "),
            if each.len() == 1 { "is" } else { "are" },
            self.label
        );
        let nearest: Vec<String> = unknown
            .iter()
            .filter_map(|name| {
                let near =
                    crate::iteration::comprehension::nearest_name(name, all_known.iter().copied())?;
                Some(if unknown.len() == 1 {
                    format!("`{near}`")
                } else {
                    format!("`{near}` for `{name}`")
                })
            })
            .collect();
        if !nearest.is_empty() {
            out.push_str(&format!("; did you mean {}?", nearest.join(", ")));
        }
        out.push_str(
            "; a module built under a scope reads only the names that scope or the module \
             declares, so declare it in the module (`input`, `extern`, or a binding) if the \
             module is to supply it",
        );
        out
    }
}

/// The first binding of `file` that reads `name`, by its first target,
/// and where the binding is.
fn first_read(file: &PolydatFile, name: &str) -> Option<(String, crate::dsl::lexer::Span)> {
    file.statements.iter().find_map(|stmt| match stmt {
        Statement::Binding(b) => {
            let mut refs = std::collections::HashSet::new();
            super::validate::collect_references(&b.value, &mut refs);
            refs.contains(name)
                .then(|| (b.targets.first().cloned().unwrap_or_default(), b.span))
        }
        _ => None,
    })
}
