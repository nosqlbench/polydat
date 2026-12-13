// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Constants fixed when a kernel is initialized (polydat_grammar.md §8):
//! the runtime's half. The compiler's is `dsl::late`, and the node that
//! runs over them is [`crate::library::late::LateNode`].
//!
//! A state constant whose value is known only at initialization (a
//! `const` over an `extern`, a `for` body's tuple value or cascaded
//! value, a tile projection's element) does not change the program: one
//! program image serves every value. The program records, per node that
//! takes one, a [`StateSite`]: how each late constant's value is
//! computed from the kernel's inputs, the memo the program builds the
//! node from, and the kernel's input slots that hold the node's number
//! in the memo and its native constants.
//!
//! [`Kernel::init`] sets each node through a [`Pending`]: once the
//! values it reads are there (an input a binder wrote before
//! initialization at once, a const's own slot once that const is
//! evaluated), it computes each value, builds or finds the node for them
//! (a value the node refuses fails the initialization here, with
//! [`KernelError::InitConstant`](crate::KernelError::InitConstant)), and
//! writes the node's number and native constants into the kernel's
//! slots, before any const whose expression holds the node is evaluated
//! (the assembler orders such a const after the consts the node reads).
//! Before the first const, a kernel never initialized sets each node to
//! its provisional node ([`Pending::open`]), so a const evaluated beside
//! a node not set yet (in one native cone, segment or program) runs it.
//! Initialization never compiles.

use std::collections::HashMap;
use std::sync::Arc;

use crate::ast::Value;
use crate::kernel::{Kernel, SEAL};

/// A value a late constant's expression reads.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum SiteRead {
    /// An input with no default that a binder or a traversal writes
    /// before the kernel is initialized (a `for` body's tuple value or
    /// cascaded value, a tile projection's element), by name.
    Input(String),
    /// A `const` whose value is fixed when the kernel is initialized, by
    /// name: the value its own evaluation left in its slot, the
    /// enclosing scope's where its expression gave `None`.
    Const(String),
}

impl SiteRead {
    /// The name read, as a message names it.
    pub(crate) fn name(&self) -> &str {
        match self {
            SiteRead::Input(name) | SiteRead::Const(name) => name,
        }
    }
}

/// One constant parameter whose value is fixed when a kernel is
/// initialized: the node it belongs to, the parameter, and how its
/// value is computed from what the kernel holds.
#[derive(Debug, Clone)]
pub(crate) struct Site {
    /// The library node, as the call names it.
    pub(crate) node: String,
    /// The constant parameter.
    pub(crate) parameter: String,
    /// The expression of the value, each value it reads named
    /// `__operand_<i>`, the `i`th of [`Self::reads`]: a const fixed at
    /// initialization is read, not inlined, and a const known when the
    /// program is built is inlined.
    pub(crate) text: String,
    /// What the expression reads, in operand order.
    pub(crate) reads: Vec<SiteRead>,
}

/// A node whose state constants are fixed only at initialization: how
/// each constant's value is computed, the memo the program builds the
/// node from, and the kernel's slots its initialization writes.
#[derive(Debug, Clone)]
pub(crate) struct StateSite {
    /// One per late constant of the node, in the order the memo takes
    /// their values.
    pub(crate) sites: Vec<Site>,
    pub(crate) memo: Arc<crate::library::late::LateMemo>,
    /// The input that holds the number of the kernel's node in the memo.
    pub(crate) key: String,
    /// The inputs that hold the node's native constants
    /// (`jit_constants`) for the kernel's values, which native code
    /// reads; empty where the program carries none.
    pub(crate) slots: Vec<String>,
}

/// The late state constants of a program: what each kernel of it
/// initializes. Carried by the program.
#[derive(Debug, Clone)]
pub struct LateState {
    sites: Arc<[StateSite]>,
}

impl LateState {
    /// The program's nodes with late state constants.
    pub(crate) fn new(sites: Vec<StateSite>) -> Self {
        LateState {
            sites: sites.into(),
        }
    }

    /// The program's nodes with late state constants.
    #[cfg(test)]
    pub(crate) fn sites(&self) -> &[StateSite] {
        &self.sites
    }

    /// The names of the inputs the program's late constants read
    /// directly, each as often as a constant reads it; a `const` they
    /// read is not followed to what it reads.
    pub(crate) fn input_reads(&self) -> impl Iterator<Item = &str> {
        self.sites
            .iter()
            .flat_map(|s| &s.sites)
            .flat_map(|s| &s.reads)
            .filter_map(|r| match r {
                SiteRead::Input(name) => Some(name.as_str()),
                SiteRead::Const(_) => None,
            })
    }

    /// The names of the inputs only initialization writes for the
    /// program's late nodes: each node's number, then its native
    /// constants.
    pub(crate) fn slot_names(&self) -> impl Iterator<Item = &str> {
        self.sites
            .iter()
            .flat_map(|s| std::iter::once(s.key.as_str()).chain(s.slots.iter().map(String::as_str)))
    }
}

/// `value` as a message shows it: a number or `bool` as written, text
/// quoted, anything else by its type.
pub(crate) fn shown(value: &Value) -> String {
    match value {
        Value::U64(n) => n.to_string(),
        Value::I64(n) => n.to_string(),
        Value::F64(x) => format!("{x:?}"),
        Value::Bool(b) => b.to_string(),
        Value::Str(s) => format!("{s:?}"),
        Value::None => "None".to_string(),
        Value::VecU64(v) => format!("{:?}", v.as_slice()),
        Value::VecI64(v) => format!("{:?}", v.as_slice()),
        Value::VecF64(v) => format!("{:?}", v.as_slice()),
        other => format!("a {}", other.type_name()),
    }
}

/// The canonical key of a tuple of values: each value's kind and bits,
/// so two values are one key exactly when they are the same value of
/// the same kind (`1` the `u64` and `1.0` the `f64` are two).
pub(crate) fn canonical_key(values: &[Value]) -> String {
    use std::fmt::Write as _;
    let mut key = String::new();
    for value in values {
        let _ = match value {
            Value::U64(n) => write!(key, "u{n}"),
            Value::I64(n) => write!(key, "i{n}"),
            Value::F64(x) => write!(key, "f{:016x}", x.to_bits()),
            Value::Bool(b) => write!(key, "b{}", u8::from(*b)),
            Value::Str(s) => write!(key, "s{}:{s}", s.len()),
            Value::None => write!(key, "n"),
            Value::VecU64(v) => write!(key, "U{:?}", v.as_slice()),
            Value::VecI64(v) => write!(key, "I{:?}", v.as_slice()),
            Value::VecF64(v) => write!(
                key,
                "F{:?}",
                v.as_slice().iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            ),
            other => write!(key, "x{other:?}"),
        };
        key.push('\0');
    }
    key
}

/// The value `kernel` holds now for `read`: the input's, or the const's
/// own slot's.
fn read_value<K: Kernel + ?Sized>(kernel: &K, read: &SiteRead) -> Value {
    let index = match read {
        SiteRead::Input(name) => kernel.input_index(SEAL, name),
        SiteRead::Const(name) => kernel
            .const_inits()
            .iter()
            .find(|c| &c.name == name)
            .map(|c| c.slot_index),
    };
    index
        .and_then(|i| kernel.input_value_at(SEAL, i))
        .unwrap_or(Value::None)
}

/// The values `kernel` holds now for what `sites` read.
fn read_inputs<'s, K: Kernel + ?Sized>(
    sites: &'s [Site],
    kernel: &K,
) -> HashMap<&'s SiteRead, Value> {
    let mut inputs: HashMap<&SiteRead, Value> = HashMap::new();
    for site in sites {
        for read in &site.reads {
            if !inputs.contains_key(read) {
                inputs.insert(read, read_value(kernel, read));
            }
        }
    }
    inputs
}

/// The value each of `sites` computes from `inputs`. A site that reads
/// one input as it is takes its value: the common case, `size: n` over
/// `const n := length`, or a `for` body's `size: len`, computes nothing;
/// any other is evaluated as the build folds a constant.
fn site_values(
    sites: &[Site],
    inputs: &HashMap<&SiteRead, Value>,
) -> Result<Vec<Value>, crate::KernelError> {
    let ledger = crate::kernel::CompileLedger::new();
    let evaluators = crate::dsl::compile::BoundKernels::new();
    let mut values = Vec::with_capacity(sites.len());
    for site in sites {
        let operands: Vec<(String, Value)> = site
            .reads
            .iter()
            .enumerate()
            .map(|(i, read)| {
                let value = inputs.get(read).cloned().unwrap_or(Value::None);
                (
                    format!("{}{i}", crate::kernel::interp::OPERAND_PREFIX),
                    value,
                )
            })
            .collect();
        let refused = |reason: String, value: Value| crate::KernelError::InitConstant {
            node: site.node.clone(),
            parameter: site.parameter.clone(),
            value: shown(&value),
            reason,
        };
        let value = match operands.as_slice() {
            [(name, value)] if site.text == *name => value.clone(),
            _ => {
                let bound = crate::kernel::interp::BoundOperands {
                    text: site.text.clone(),
                    operands,
                };
                crate::dsl::compile::eval_bound_expr_for(&bound, &ledger, &evaluators)
                    .map_err(|e| refused(e.to_string(), Value::None))?
            }
        };
        if matches!(value, Value::None) {
            return Err(refused(
                format!(
                    "{} has no value when the kernel is initialized: it reads {}",
                    site.parameter,
                    site.reads
                        .iter()
                        .map(|n| format!("`{}`", n.name()))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                value,
            ));
        }
        values.push(value);
    }
    Ok(values)
}

/// Set one node of the program whose state constants are fixed only at
/// initialization: its values from what the kernel holds now, the node
/// for them from the program's memo (built on the first ask for those
/// values, shared after), its number and native constants written
/// into the kernel's slots, and the node bound where the kernel's
/// engine runs it over values (`KernelInternals::bind_late`).
///
/// A value the node refuses fails here with
/// [`KernelError::InitConstant`](crate::KernelError::InitConstant), in
/// the words the build-time refusal of the same literal uses.
fn set_node<K: Kernel + ?Sized>(
    kernel: &mut K,
    state: &StateSite,
) -> Result<(), crate::KernelError> {
    let inputs = read_inputs(&state.sites, kernel);
    let values = site_values(&state.sites, &inputs)?;
    let (id, node) = state.memo.node_for(&values)?;
    // Native code reads as many constants as the program was built
    // with: a list that gives the node another number is refused, as a
    // shape the program cannot run.
    let constants = node.jit_constants().len();
    if !state.slots.is_empty() && constants != state.slots.len() {
        let site = &state.sites[0];
        return Err(crate::KernelError::InitConstant {
            node: site.node.clone(),
            parameter: state
                .sites
                .iter()
                .map(|s| s.parameter.as_str())
                .collect::<Vec<_>>()
                .join(", "),
            value: shown(values.first().unwrap_or(&Value::None)),
            reason: format!(
                "gives the node {constants} native constant(s), and the program was built for \
                 {}: the value has to keep the shape the program's own value gives it",
                state.slots.len()
            ),
        });
    }
    write_node(kernel, state, id as u64, &node)
}

/// Write `node`'s number `id` and native constants into the kernel's
/// slots for `state`, and bind it where the kernel's engine runs it
/// over values or reads its slots as words
/// (`KernelInternals::bind_late`).
fn write_node<K: Kernel + ?Sized>(
    kernel: &mut K,
    state: &StateSite,
    id: u64,
    node: &Arc<dyn crate::ast::PolydatNode>,
) -> Result<(), crate::KernelError> {
    let constants = node.jit_constants();
    let words =
        std::iter::once((&state.key, id)).chain(state.slots.iter().zip(constants.iter().copied()));
    let mut written = Vec::with_capacity(state.slots.len() + 1);
    for (name, word) in words {
        if let Some(index) = kernel.input_index(SEAL, name) {
            kernel
                .init_input_at(SEAL, index, Value::U64(word))
                .map_err(crate::KernelError::Write)?;
            written.push((index, word));
        }
    }
    kernel.bind_late(SEAL, &written, node);
    Ok(())
}

/// The late nodes of a kernel's program that [`Kernel::init`] has not
/// set yet. Each is set once what it reads is there: at once when it
/// reads only inputs a binder wrote before initialization, and after
/// the consts it reads are evaluated otherwise, so it takes each
/// const's own value, from its one evaluation, the enclosing scope's
/// where that gave `None`.
pub(crate) struct Pending {
    late: Option<LateState>,
    unset: Vec<bool>,
}

impl Pending {
    /// Every late node of `kernel`'s program, none set; nothing for a
    /// program with none.
    pub(crate) fn of<K: Kernel + ?Sized>(kernel: &K) -> Self {
        let late = crate::kernel::KernelInternals::late_state(kernel, SEAL).cloned();
        let unset = late
            .as_ref()
            .map_or_else(Vec::new, |l| vec![true; l.sites.len()]);
        Pending { late, unset }
    }

    /// Set every late node of a kernel never initialized that reads a
    /// const to its provisional node
    /// ([`PROVISIONAL`](crate::library::late::PROVISIONAL)), the one the
    /// program was typed with, before any const is evaluated. A node
    /// that reads only inputs is set before the first const anyway.
    ///
    /// A const's evaluation can run a late node whose own constants are
    /// not set yet: a native cone on the interpreter, a native segment,
    /// or pure native code runs every node it holds, and one can hold
    /// the nodes of a const beside a late node that reads a const
    /// evaluated after it (or one that reads that const itself). The
    /// const's answer does not depend on the late node (the assembler
    /// orders a const whose expression holds a late node after the
    /// consts that node reads), so the node runs as its placeholders
    /// build it, and setting it later writes its slots, which marks
    /// what reads them. A kernel initialized before keeps the nodes it
    /// was set to until each is set again.
    pub(crate) fn open<K: Kernel + ?Sized>(
        &self,
        kernel: &mut K,
    ) -> Result<(), crate::KernelError> {
        let Some(late) = &self.late else {
            return Ok(());
        };
        for state in late.sites.iter() {
            // A node that reads only inputs is set before any const is
            // evaluated (`set_ready` before the first), so it needs no
            // provisional node: a `for` body's activation sets its
            // nodes once.
            let reads_a_const = state
                .sites
                .iter()
                .flat_map(|s| &s.reads)
                .any(|r| matches!(r, SiteRead::Const(_)));
            if !reads_a_const {
                continue;
            }
            let never_set = kernel
                .input_index(SEAL, &state.key)
                .and_then(|i| kernel.input_value_at(SEAL, i))
                .is_none_or(|v| matches!(v, Value::U64(crate::library::late::UNSET)));
            if never_set {
                let node = state.memo.provisional();
                write_node(kernel, state, crate::library::late::PROVISIONAL, &node)?;
            }
        }
        Ok(())
    }

    /// Set every node not set yet each const of which `evaluated` says
    /// is evaluated, by name.
    pub(crate) fn set_ready<K: Kernel + ?Sized>(
        &mut self,
        kernel: &mut K,
        evaluated: impl Fn(&K, &str) -> bool,
    ) -> Result<(), crate::KernelError> {
        let Some(late) = &self.late else {
            return Ok(());
        };
        for (state, unset) in late.sites.iter().zip(self.unset.iter_mut()) {
            if !*unset {
                continue;
            }
            let ready = state.sites.iter().flat_map(|s| &s.reads).all(|r| match r {
                SiteRead::Input(_) => true,
                SiteRead::Const(name) => evaluated(kernel, name),
            });
            if ready {
                set_node(kernel, state)?;
                *unset = false;
            }
        }
        Ok(())
    }

    /// Set every node not set yet: what initialization does once every
    /// const is evaluated.
    pub(crate) fn finish<K: Kernel + ?Sized>(
        mut self,
        kernel: &mut K,
    ) -> Result<(), crate::KernelError> {
        self.set_ready(kernel, |_, _| true)
    }
}

#[cfg(test)]
mod tests {
    use crate::kernel::{KernelInternals, SEAL};

    /// A `for` body whose constant is its tuple value runs every
    /// activation over one program on each engine, and its memo builds
    /// the node once per distinct value: the second `1024` finds the
    /// first's.
    #[test]
    fn a_for_body_builds_its_state_once_per_distinct_value() {
        use crate::{Engine, JitMode, Provenance};
        let mut engines = vec![
            Engine::Interpreter(JitMode::Off),
            Engine::Closures(Provenance::Auto),
        ];
        if cfg!(feature = "jit") {
            engines.push(Engine::Native(Provenance::Auto));
            engines.push(Engine::PureNative(Provenance::Auto));
        }
        let source =
            "input cycle: u64\nfor len in 1024, 4096, 1024 {\n    x := const_u64(len)\n}\n";
        for engine in engines {
            let options = crate::dsl::CompileOptions::default().engine(engine);
            let mut root = crate::dsl::compile::compile(source, &options).expect("builds");
            let stream = root.traverse(0).expect("opens");
            let mut memo = None;
            for i in 0..3 {
                let mut act = stream.activation(i).expect("activates");
                act.kernel.put_coordinates(&[1]);
                let _ = act.kernel.pull("x");
                let late = KernelInternals::late_state(act.kernel.as_ref(), SEAL)
                    .expect("the body has a late state constant");
                let this = late.sites()[0].memo.clone();
                if let Some(first) = &memo {
                    assert!(
                        std::sync::Arc::ptr_eq(first, &this),
                        "{engine}: one program"
                    );
                }
                memo = Some(this);
            }
            assert_eq!(memo.expect("three activations").len(), 2, "{engine}");
        }
    }
}
