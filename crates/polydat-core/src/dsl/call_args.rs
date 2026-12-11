// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Matching a call's arguments to its callee's parameters
//! (polydat_grammar.md §8), one rule for a library node and a module.
//!
//! A named argument fills the parameter of its name, and each positional
//! argument the first parameter no argument has filled yet, in order. An argument past the
//! signature is refused, unless the callee's last parameter repeats (a
//! variadic node, `sum`, `printf`, `is_one_of`); a name the callee has
//! no parameter of is refused, naming the parameters it has; a
//! parameter given twice is refused; and a required parameter left out
//! is refused. Every refusal is in one format, naming the callee as it
//! is called.

use crate::dsl::ast::{Arg, Expr};
use crate::dsl::lexer::Span;

/// One parameter of a callee, as matching reads it.
pub(super) struct Param<'a> {
    /// The parameter's name.
    pub(super) name: &'a str,
    /// Whether a call must give it.
    pub(super) required: bool,
    /// The parameter's default as program text (`0`, `1.5`, `"x"`),
    /// where it has a literal one: the value a callee whose parameters
    /// are positional takes for it when a call leaves it out and gives
    /// a parameter after it.
    pub(super) default: Option<&'a str>,
}

/// The arguments of a call of `func`, at `span`, matched to `params`:
/// one entry per parameter, the argument that fills it or `None` where
/// the call leaves it out, followed, when `variadic` (the last
/// parameter repeats), by each further positional argument.
///
/// A parameter left out before one the call gives is refused when it
/// is required. For a callee whose parameters are positional (`gaps`
/// false, a library node, whose constants are read by position), an
/// optional one left out there is refused too unless it has a literal
/// [`Param::default`], which the caller then compiles in its place:
/// `shuffle(input, size: n)` leaves out `feedback`, whose default is
/// `0`.
pub(super) fn match_args<'e>(
    func: &str,
    span: Span,
    params: &[Param<'_>],
    variadic: bool,
    gaps: bool,
    args: &'e [Arg],
) -> Result<Vec<Option<&'e Expr>>, String> {
    let at = |text: String| format!("line {}, col {}: {text}", span.line, span.col);
    let names = || {
        if params.is_empty() {
            "none".to_string()
        } else {
            params
                .iter()
                .map(|p| format!("`{}`", p.name))
                .collect::<Vec<_>>()
                .join(", ")
        }
    };
    let takes = |given: usize| {
        let n = params.len();
        at(format!(
            "`{func}` takes {n} argument{} ({}), and got {given}",
            if n == 1 { "" } else { "s" },
            names()
        ))
    };
    let mut filled: Vec<Option<&'e Expr>> = vec![None; params.len()];
    let mut extra: Vec<Option<&'e Expr>> = Vec::new();
    let mut next = 0usize;
    for arg in args {
        match arg {
            Arg::Positional(e) => {
                // The first parameter no argument has filled yet: one a
                // name filled is passed over.
                while next < params.len() && filled[next].is_some() {
                    next += 1;
                }
                if next < params.len() {
                    filled[next] = Some(e);
                    next += 1;
                } else if variadic {
                    extra.push(Some(e));
                } else {
                    return Err(takes(args.len()));
                }
            }
            Arg::Named(name, e) => {
                let Some(i) = params.iter().position(|p| p.name == name) else {
                    return Err(at(format!(
                        "`{func}` has no parameter named `{name}`; its parameters are {}",
                        names()
                    )));
                };
                if filled[i].is_some() {
                    return Err(at(format!(
                        "`{func}`: the parameter `{name}` is given twice"
                    )));
                }
                filled[i] = Some(e);
            }
        }
    }
    let last_given = filled.iter().rposition(Option::is_some);
    for (i, param) in params.iter().enumerate() {
        if filled[i].is_some() {
            continue;
        }
        // The repeating last parameter of a variadic callee may take no
        // argument at all; how many it needs is the callee's to say.
        let repeats = variadic && i + 1 == params.len();
        if param.required && !repeats {
            return Err(at(format!(
                "`{func}` takes {} argument{} ({}), and `{}` is not given",
                params.len(),
                if params.len() == 1 { "" } else { "s" },
                names(),
                param.name
            )));
        }
        if !gaps && param.default.is_none() && last_given.is_some_and(|last| last > i) {
            return Err(at(format!(
                "`{func}`: `{}` is left out, and a parameter after it is given; give `{}` \
                 too, or leave out every parameter after it",
                param.name, param.name
            )));
        }
    }
    if !extra.is_empty() {
        filled.extend(extra);
    }
    Ok(filled)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span() -> Span {
        Span { line: 1, col: 1 }
    }

    fn lit(v: u64) -> Expr {
        Expr::IntLit(v, span())
    }

    fn params<'a>(names: &[&'a str]) -> Vec<Param<'a>> {
        names
            .iter()
            .map(|n| Param {
                name: n,
                required: true,
                default: None,
            })
            .collect()
    }

    #[test]
    fn positional_and_named_arguments_fill_their_parameters() {
        let ps = params(&["a", "b"]);
        let args = vec![Arg::Named("b".into(), lit(2)), Arg::Positional(lit(1))];
        let got = match_args("f", span(), &ps, false, false, &args).unwrap();
        assert!(matches!(got[0], Some(Expr::IntLit(1, _))));
        assert!(matches!(got[1], Some(Expr::IntLit(2, _))));
    }

    #[test]
    fn every_mismatch_is_refused_in_one_format() {
        let ps = params(&["input"]);
        let too_many = vec![Arg::Positional(lit(1)), Arg::Positional(lit(2))];
        assert_eq!(
            match_args("to_f64", span(), &ps, false, false, &too_many).unwrap_err(),
            "line 1, col 1: `to_f64` takes 1 argument (`input`), and got 2"
        );
        let unknown = vec![Arg::Named("bogus".into(), lit(1))];
        assert_eq!(
            match_args("to_f64", span(), &ps, false, false, &unknown).unwrap_err(),
            "line 1, col 1: `to_f64` has no parameter named `bogus`; its parameters are \
             `input`"
        );
        let twice = vec![Arg::Positional(lit(1)), Arg::Named("input".into(), lit(2))];
        assert_eq!(
            match_args("to_f64", span(), &ps, false, false, &twice).unwrap_err(),
            "line 1, col 1: `to_f64`: the parameter `input` is given twice"
        );
        assert_eq!(
            match_args("to_f64", span(), &ps, false, false, &[]).unwrap_err(),
            "line 1, col 1: `to_f64` takes 1 argument (`input`), and `input` is not given"
        );
    }

    #[test]
    fn a_variadic_tail_takes_further_positional_arguments() {
        let ps = params(&["values"]);
        let args = vec![
            Arg::Positional(lit(1)),
            Arg::Positional(lit(2)),
            Arg::Positional(lit(3)),
        ];
        assert_eq!(
            match_args("sum", span(), &ps, true, false, &args)
                .unwrap()
                .len(),
            3
        );
    }

    /// For a positional callee, an optional parameter left out before
    /// one the call gives is refused, unless it has a literal default,
    /// which then fills it.
    #[test]
    fn a_defaulted_parameter_may_be_skipped_by_name() {
        let ps = |default: Option<&'static str>| {
            vec![
                Param {
                    name: "input",
                    required: true,
                    default: None,
                },
                Param {
                    name: "feedback",
                    required: false,
                    default,
                },
                Param {
                    name: "size",
                    required: true,
                    default: None,
                },
            ]
        };
        let args = vec![
            Arg::Positional(lit(7)),
            Arg::Named("size".into(), lit(1000)),
        ];
        let got = match_args("shuffle", span(), &ps(Some("0")), false, false, &args).unwrap();
        assert!(got[1].is_none(), "the caller fills it from the default");
        assert!(matches!(got[2], Some(Expr::IntLit(1000, _))));
        assert_eq!(
            match_args("shuffle", span(), &ps(None), false, false, &args).unwrap_err(),
            "line 1, col 1: `shuffle`: `feedback` is left out, and a parameter after it is \
             given; give `feedback` too, or leave out every parameter after it"
        );
    }
}
