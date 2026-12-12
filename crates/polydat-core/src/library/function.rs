// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A function a library node's parameter takes (module_system.md §8).
//!
//! A node's constant parameter may take a function as well as its
//! constants (`ParamSpec::function`): a module or a library node by name,
//! a partial application, or a function parameter of an enclosing module,
//! checked against the function type the parameter declares. Functions are
//! second class, so the argument is never a value at run time: the
//! compiler compiles the function's body with the program, once, as a body
//! program whose inputs are the function's parameters and whose output is
//! its result, and hands the node a [`CompiledFunction`] (through
//! [`NodeFunction`](crate::derive_support::NodeFunction)). The node calls
//! it with arguments it computes, as a `fold` runs its step over each
//! tuple ([`crate::library::fold`]).
//!
//! A call puts the arguments on a body kernel's inputs and reads the
//! result from its output. The kernels are the function's own, kept idle
//! between calls and taken one per call, so a call creates nothing once a
//! kernel exists and two threads calling the one function never share a
//! kernel. The body runs on the interpreter with native cones
//! ([`JitMode::Auto`](crate::JitMode)), whatever the engine of the kernel
//! calling: the node's own body is native code or a closure that calls
//! into it, and the function's arithmetic is fused into native cones
//! where the interpreter fuses it.

use std::sync::{Arc, Mutex};

use crate::ast::{PortType, Value};
use crate::kernel::{Kernel, KernelProgram, SEAL};

/// A body kernel of a function with its ports resolved: the parameters'
/// inputs, then the result's output.
type BodyKernel = (Box<dyn Kernel>, Vec<Option<usize>>);

/// A function compiled with the program, which a library node calls.
pub struct CompiledFunction {
    /// How diagnostics name the function: `` `my_mean` for
    /// `stability_profile`'s `reducer` at line L, col C ``.
    label: String,
    /// The function as source text, which tells two functions apart.
    identity: String,
    /// The body's inputs that take the arguments, in order, with the
    /// types the function takes.
    params: Vec<(String, PortType)>,
    /// The body's output the result is read from, and its type.
    result: (String, PortType),
    /// The body's program on the interpreter.
    program: Arc<dyn KernelProgram>,
    /// The body kernels not in a call, each with its ports resolved: the
    /// parameters' inputs, then the result's output.
    idle: Mutex<Vec<BodyKernel>>,
}

impl std::fmt::Debug for CompiledFunction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledFunction")
            .field("label", &self.label)
            .field("params", &self.params)
            .field("result", &self.result)
            .finish_non_exhaustive()
    }
}

impl CompiledFunction {
    /// The function whose body is `program`, taking `params` on the
    /// body's inputs of those names and answering on the output
    /// `result`.
    pub(crate) fn new(
        label: String,
        identity: String,
        params: Vec<(String, PortType)>,
        result: (String, PortType),
        program: Arc<dyn KernelProgram>,
    ) -> Self {
        Self {
            label,
            identity,
            params,
            result,
            program,
            idle: Mutex::new(Vec::new()),
        }
    }

    /// How diagnostics name the function.
    pub fn label(&self) -> &str {
        &self.label
    }

    /// The function as source text: its body program's.
    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// The types of the function's parameters, in order.
    pub fn param_types(&self) -> Vec<PortType> {
        self.params.iter().map(|(_, t)| *t).collect()
    }

    /// The type of the function's result.
    pub fn result_type(&self) -> PortType {
        self.result.1
    }

    /// The function applied to `args`, one per parameter, each a value
    /// of the parameter's type: the result, or `None` where the function
    /// answers none. Fails, naming the function, when the body refuses
    /// an argument or fails.
    pub fn call(&self, args: &[Value]) -> Value {
        assert_eq!(
            args.len(),
            self.params.len(),
            "{}: called with {} arguments, and it takes {}",
            self.label,
            args.len(),
            self.params.len()
        );
        let taken = self
            .idle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .pop();
        let (mut kernel, indices) = match taken {
            Some(entry) => entry,
            None => {
                let kernel = self.program.clone().create_uninitialized();
                let indices = self
                    .params
                    .iter()
                    .map(|(n, _)| kernel.input_index(SEAL, n))
                    .chain(std::iter::once(kernel.output_index(SEAL, &self.result.0)))
                    .collect();
                (kernel, indices)
            }
        };
        let (inputs, output) = indices.split_at(self.params.len());
        for (((name, _), index), value) in self.params.iter().zip(inputs).zip(args) {
            if let Some(i) = *index {
                kernel
                    .set_input_at(SEAL, i, value.clone())
                    .unwrap_or_else(|e| panic!("{}: parameter `{name}`: {e}", self.label));
            }
        }
        // A body with a constant, or a state constant its arguments fix,
        // initializes for each call, as a fold's body does for each
        // tuple: each call is a binding of its own.
        let reinit = crate::kernel::KernelInternals::late_state(&*kernel, SEAL).is_some()
            || !kernel.const_inits().is_empty();
        if reinit && let Err(e) = kernel.init() {
            panic!("{}: body: {e}", self.label);
        }
        let value = match output[0] {
            Some(i) => kernel.pull_at(SEAL, i),
            None => Value::None,
        };
        self.idle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push((kernel, indices));
        value
    }
}
