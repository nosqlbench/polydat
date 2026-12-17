// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! JIT codegen: Cranelift IR generation, operation classification, and
//! extern "C" runtime helpers called from JIT-compiled code.
//!
//! `JitOp` classifies each DAG node into an inline IR pattern or an
//! extern call. `compile_jit_impl` lowers a slice of `(JitOp, inputs,
//! outputs)` steps into a single native function via Cranelift.
//! The four `compile_jit_*` constructors wrap the result in the
//! appropriate kernel struct from `kernels`.

use std::collections::HashMap;
use std::mem;

use cranelift_codegen::ir::{self, AbiParam, InstBuilder, types};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module};

use crate::ast::PolydatNode;
use crate::ast::SlotShape;

use super::kernels::{JitCore, JitKernelPushPull, JitKernelRaw};

// ── Extern "C" runtime helpers ─────────────────────────────

/// Extern function: xxhash3 of a u64 (called from JIT code).
extern "C" fn jit_xxh3_hash(value: u64) -> u64 {
    guarded(|| xxhash_rust::xxh3::xxh3_64(&value.to_le_bytes()))
}

/// Extern function: interleave bits of two u64 values (called from JIT code).
extern "C" fn jit_interleave(a: u64, b: u64) -> u64 {
    guarded(|| {
        let mut result: u64 = 0;
        for i in 0..32 {
            result |= ((a >> i) & 1) << (2 * i);
            result |= ((b >> i) & 1) << (2 * i + 1);
        }
        result
    })
}

/// Extern function: interpolating LUT sample (called from JIT code).
///
/// Input is f64 bits in [0,1]. LUT pointer + length are baked constants.
/// Returns f64 result as u64 bits.
extern "C" fn jit_lut_sample(input_bits: u64, lut_ptr: u64, lut_len: u64) -> u64 {
    guarded(|| {
        let u = f64::from_bits(input_bits).clamp(0.0, 1.0);
        let n = (lut_len - 1) as f64;
        let pos = u * n;
        let idx = (pos as usize).min(lut_len as usize - 2);
        let frac = pos - idx as f64;
        let result = unsafe {
            let ptr = lut_ptr as *const f64;
            let a = *ptr.add(idx);
            let b = *ptr.add(idx + 1);
            a * (1.0 - frac) + b * frac
        };
        result.to_bits()
    })
}

/// Extern function: LFSR shuffle (called from JIT code).
extern "C" fn jit_shuffle(input: u64, feedback: u64, size: u64, min: u64) -> u64 {
    // The same body the `shuffle` node runs, not a copy of it: native
    // code and the interpreter agree here by construction.
    guarded(|| crate::numeric::permute::shuffle_bounded(input, feedback, size, min))
}

// Extern functions for math operations (called from JIT code).
extern "C" fn jit_sin(bits: u64) -> u64 {
    guarded(|| f64::from_bits(bits).sin().to_bits())
}
extern "C" fn jit_cos(bits: u64) -> u64 {
    guarded(|| f64::from_bits(bits).cos().to_bits())
}
extern "C" fn jit_tan(bits: u64) -> u64 {
    guarded(|| f64::from_bits(bits).tan().to_bits())
}
extern "C" fn jit_asin(bits: u64) -> u64 {
    guarded(|| f64::from_bits(bits).asin().to_bits())
}
extern "C" fn jit_acos(bits: u64) -> u64 {
    guarded(|| f64::from_bits(bits).acos().to_bits())
}
extern "C" fn jit_atan(bits: u64) -> u64 {
    guarded(|| f64::from_bits(bits).atan().to_bits())
}
extern "C" fn jit_sqrt(bits: u64) -> u64 {
    guarded(|| f64::from_bits(bits).sqrt().to_bits())
}
extern "C" fn jit_abs_f64(bits: u64) -> u64 {
    guarded(|| f64::from_bits(bits).abs().to_bits())
}
extern "C" fn jit_ln(bits: u64) -> u64 {
    guarded(|| f64::from_bits(bits).ln().to_bits())
}
extern "C" fn jit_exp(bits: u64) -> u64 {
    guarded(|| f64::from_bits(bits).exp().to_bits())
}
/// A round-number selector's answer as the bits native code tests: the
/// value, or NaN for `None`, which no selector answers for a value
/// (`JitOp::MathUnary`).
#[inline]
fn selector_bits(answer: Option<f64>) -> u64 {
    answer.unwrap_or(f64::NAN).to_bits()
}

extern "C" fn jit_floor_base10(bits: u64) -> u64 {
    guarded(|| {
        selector_bits(crate::numeric::round_numbers::floor_base10(f64::from_bits(
            bits,
        )))
    })
}
extern "C" fn jit_ceiling_base10(bits: u64) -> u64 {
    guarded(|| {
        selector_bits(crate::numeric::round_numbers::ceiling_base10(
            f64::from_bits(bits),
        ))
    })
}
extern "C" fn jit_closest_base10(bits: u64) -> u64 {
    guarded(|| {
        selector_bits(crate::numeric::round_numbers::closest_base10(
            f64::from_bits(bits),
        ))
    })
}
extern "C" fn jit_floor_decade(bits: u64) -> u64 {
    guarded(|| {
        selector_bits(crate::numeric::round_numbers::floor_decade(f64::from_bits(
            bits,
        )))
    })
}
extern "C" fn jit_ceiling_decade(bits: u64) -> u64 {
    guarded(|| {
        selector_bits(crate::numeric::round_numbers::ceiling_decade(
            f64::from_bits(bits),
        ))
    })
}
extern "C" fn jit_closest_decade(bits: u64) -> u64 {
    guarded(|| {
        selector_bits(crate::numeric::round_numbers::closest_decade(
            f64::from_bits(bits),
        ))
    })
}
extern "C" fn jit_floor_binomial(bits: u64) -> u64 {
    guarded(|| {
        selector_bits(crate::numeric::round_numbers::floor_binomial(
            f64::from_bits(bits),
        ))
    })
}
extern "C" fn jit_ceiling_binomial(bits: u64) -> u64 {
    guarded(|| {
        selector_bits(crate::numeric::round_numbers::ceiling_binomial(
            f64::from_bits(bits),
        ))
    })
}
extern "C" fn jit_closest_binomial(bits: u64) -> u64 {
    guarded(|| {
        selector_bits(crate::numeric::round_numbers::closest_binomial(
            f64::from_bits(bits),
        ))
    })
}
extern "C" fn jit_floor_fibonacci(bits: u64) -> u64 {
    guarded(|| {
        selector_bits(crate::numeric::round_numbers::floor_fibonacci(
            f64::from_bits(bits),
        ))
    })
}
extern "C" fn jit_ceiling_fibonacci(bits: u64) -> u64 {
    guarded(|| {
        selector_bits(crate::numeric::round_numbers::ceiling_fibonacci(
            f64::from_bits(bits),
        ))
    })
}
extern "C" fn jit_closest_fibonacci(bits: u64) -> u64 {
    guarded(|| {
        selector_bits(crate::numeric::round_numbers::closest_fibonacci(
            f64::from_bits(bits),
        ))
    })
}

extern "C" fn jit_atan2(y_bits: u64, x_bits: u64) -> u64 {
    guarded(|| {
        f64::from_bits(y_bits)
            .atan2(f64::from_bits(x_bits))
            .to_bits()
    })
}
extern "C" fn jit_pow(base_bits: u64, exp_bits: u64) -> u64 {
    guarded(|| {
        f64::from_bits(base_bits)
            .powf(f64::from_bits(exp_bits))
            .to_bits()
    })
}
extern "C" fn jit_round_nearest(x_bits: u64, iv_bits: u64) -> u64 {
    guarded(|| {
        let x = f64::from_bits(x_bits);
        let interval = f64::from_bits(iv_bits);
        let r = if !(interval.is_finite() && interval > 0.0) {
            x
        } else {
            (x / interval).round() * interval
        };
        r.to_bits()
    })
}
extern "C" fn jit_round_floor(x_bits: u64, iv_bits: u64) -> u64 {
    guarded(|| {
        let x = f64::from_bits(x_bits);
        let interval = f64::from_bits(iv_bits);
        let r = if !(interval.is_finite() && interval > 0.0) {
            x
        } else {
            (x / interval).floor() * interval
        };
        r.to_bits()
    })
}
extern "C" fn jit_round_ceiling(x_bits: u64, iv_bits: u64) -> u64 {
    guarded(|| {
        let x = f64::from_bits(x_bits);
        let interval = f64::from_bits(iv_bits);
        let r = if !(interval.is_finite() && interval > 0.0) {
            x
        } else {
            (x / interval).ceil() * interval
        };
        r.to_bits()
    })
}

extern "C" fn jit_pcg(input: u64, seed: u64, stream: u64) -> u64 {
    guarded(|| {
        let inc = 2u64.wrapping_mul(stream).wrapping_add(1);
        crate::numeric::pcg::pcg_seek(seed, inc, input)
    })
}
extern "C" fn jit_pcg_stream(input: u64, stream: u64, seed: u64) -> u64 {
    guarded(|| {
        let inc = 2u64.wrapping_mul(stream).wrapping_add(1);
        crate::numeric::pcg::pcg_seek(seed, inc, input)
    })
}
extern "C" fn jit_n_of(input: u64, n: u64, m: u64) -> u64 {
    guarded(|| {
        if m == 0 {
            return 0;
        }
        crate::numeric::n_of_m::n_of_m_eval(input, n, m)
    })
}

/// `cycle_walk` of `pos` over the state the node derived once from its
/// constants: its range, the width of a Feistel half, and the round
/// keys, each a constant of the step (`JitOp::CycleWalkConst`), so a
/// call derives nothing.
#[allow(clippy::too_many_arguments)]
extern "C" fn jit_cycle_walk(
    pos: u64,
    range: u64,
    half_bits: u64,
    k0: u64,
    k1: u64,
    k2: u64,
    k3: u64,
    k4: u64,
    k5: u64,
) -> u64 {
    guarded(|| {
        let half_bits = half_bits as u32;
        crate::numeric::pcg::cycle_walk_inner(
            pos,
            range,
            half_bits,
            (1u64 << half_bits) - 1,
            &[k0, k1, k2, k3, k4, k5],
        )
    })
}

extern "C" fn jit_perlin_1d(input: u64, perm_ptr: u64, freq_bits: u64) -> u64 {
    guarded(|| {
        let perm = unsafe { &*(perm_ptr as *const crate::numeric::noise::PermTable) };
        let freq = f64::from_bits(freq_bits);
        let r = crate::numeric::noise::perlin_1d_algo(perm, input as f64 * freq);
        r.to_bits()
    })
}

extern "C" fn jit_perlin_2d(x: u64, y: u64, perm_ptr: u64, freq_bits: u64) -> u64 {
    guarded(|| {
        let perm = unsafe { &*(perm_ptr as *const crate::numeric::noise::PermTable) };
        let freq = f64::from_bits(freq_bits);
        let r = crate::numeric::noise::perlin_2d_algo(perm, x as f64 * freq, y as f64 * freq);
        r.to_bits()
    })
}

extern "C" fn jit_simplex_2d(x: u64, y: u64, perm_ptr: u64, freq_bits: u64) -> u64 {
    guarded(|| {
        let perm = unsafe { &*(perm_ptr as *const crate::numeric::noise::PermTable) };
        let freq = f64::from_bits(freq_bits);
        let r = crate::numeric::noise::simplex_2d_algo(perm, x as f64 * freq, y as f64 * freq);
        r.to_bits()
    })
}

extern "C" fn jit_fractal_noise_1d(input: u64, perm_ptr: u64, freq_bits: u64, octaves: u64) -> u64 {
    guarded(|| {
        let perm = unsafe { &*(perm_ptr as *const crate::numeric::noise::PermTable) };
        let freq = f64::from_bits(freq_bits);
        let r = crate::numeric::noise::fbm_1d(perm, input as f64, freq, octaves as u32);
        r.to_bits()
    })
}

extern "C" fn jit_fractal_noise_2d(
    x: u64,
    y: u64,
    perm_ptr: u64,
    freq_bits: u64,
    octaves: u64,
) -> u64 {
    guarded(|| {
        let perm = unsafe { &*(perm_ptr as *const crate::numeric::noise::PermTable) };
        let freq = f64::from_bits(freq_bits);
        let r = crate::numeric::noise::fbm_2d(perm, x as f64, y as f64, freq, octaves as u32);
        r.to_bits()
    })
}

extern "C" fn jit_thread_id() -> u64 {
    guarded(|| {
        let id = std::thread::current().id();
        let id_str = format!("{id:?}");
        let num = id_str.trim_start_matches("ThreadId(").trim_end_matches(')');
        num.parse().unwrap_or(0)
    })
}

extern "C" fn jit_current_epoch_millis() -> u64 {
    guarded(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64
    })
}

// ── Catchable predicate violations via setjmp/longjmp ─────────
//
// Cranelift-JIT emits DWARF unwind info (`unwind_info=true`) but
// does not call `__register_frame`; teaching the system
// unwinder about JIT frames needs either an upstream Cranelift
// change or a personality-routine shim that's a project on its
// own. The self-contained route is used instead: a setjmp
// sentinel installed by the Rust eval wrapper, and extern
// helpers that `longjmp` back to it on violation
// (jit_boundary.md §"The setjmp / longjmp workaround").
//
// The longjmp skips over the JIT frame entirely — no unwind,
// no personality lookup, no catch-block walk. Control returns
// to the Rust wrapper which reads the violation message from a
// thread-local and raises a normal Rust `panic!`. That panic
// unwinds through the Rust caller's frames (which have proper
// `rust_eh_personality` FDEs) and `catch_unwind` catches it
// like any other panic, so a failing call never aborts the
// process.
//
// Safety
//   - longjmp skips C-level destructors. The JIT code is pure
//     machine code with no Drop semantics, so nothing leaks.
//     The extern helpers themselves hold no resources.
//   - The thread-local buffer is per-thread, so concurrent
//     kernels on different tokio worker threads don't share
//     state. A nested evaluation on the same thread installs
//     its own buffer and `JmpBufGuard` restores the enclosing
//     one on every exit path, so the slot behaves as a stack.

/// Platform-independent jmp_buf shim. Allocated oversize (512
/// bytes, 16-aligned) so the biggest real platform buffer
/// (glibc Linux: ~200 bytes, macOS: ~192) fits with margin.
/// We link against the C library's `_setjmp` / `_longjmp`
/// symbols directly — the `setjmp` macro in the glibc header
/// expands to `__sigsetjmp`, which saves the signal mask; we
/// don't need that and `_setjmp` is faster.
#[repr(C, align(16))]
struct JitJmpBuf([u8; 512]);

#[cfg(not(windows))]
unsafe extern "C" {
    fn _setjmp(env: *mut JitJmpBuf) -> i32;
    fn _longjmp(env: *mut JitJmpBuf, val: i32) -> !;
}

// MSVC CRT spelling of the same pair: it exports `longjmp`
// (no underscore — `_longjmp` doesn't exist there, LNK2019)
// and an x64 `_setjmp` whose second register argument is
// recorded as the jmp_buf's `Frame` field. The C compiler
// normally fills that in via intrinsic; calling from Rust we
// pass NULL explicitly, which is load-bearing twice over: it
// keeps rdx from carrying garbage into the buffer, and a zero
// `Frame` makes `longjmp` do a plain register restore instead
// of an `RtlUnwindEx` unwind — mandatory here because the
// frames being skipped are JIT code with no unwind tables
// registered (the exact problem this setjmp path exists to
// avoid; see the module comment above).
#[cfg(windows)]
unsafe extern "C" {
    fn _setjmp(env: *mut JitJmpBuf, frame: *mut std::ffi::c_void) -> i32;
    #[link_name = "longjmp"]
    fn _longjmp(env: *mut JitJmpBuf, val: i32) -> !;
}

use std::cell::{Cell, RefCell};
thread_local! {
    /// Set by [`invoke_with_catch`] before entering JIT code;
    /// cleared on return. The extern longjmp helpers consult
    /// this slot to find their return target. `None` means "no
    /// wrapper installed" → fall back to abort so violations
    /// outside a catching wrapper still terminate cleanly
    /// rather than triggering undefined behavior.
    static JIT_JMP_BUF: Cell<Option<*mut JitJmpBuf>> = const { Cell::new(None) };
    /// Populated by the extern helpers right before the
    /// longjmp; drained by the wrapper after setjmp returns
    /// non-zero.
    static JIT_VIOLATION_MSG: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Store the violation message and longjmp back to the wrapper.
/// Used by every predicate extern on the fail path. If no
/// wrapper is installed on the current thread (e.g. someone
/// calling the JIT code directly without `invoke_with_catch`),
/// prints the message and aborts — matches the original
/// behavior for that call pattern.
fn jit_violation_longjmp(msg: String) -> ! {
    JIT_VIOLATION_MSG.with(|m| *m.borrow_mut() = Some(msg.clone()));
    let buf_ptr: Option<*mut JitJmpBuf> = JIT_JMP_BUF.with(|b| b.get());
    match buf_ptr {
        Some(ptr) => unsafe { _longjmp(ptr, 1) },
        None => {
            let mut err = std::io::stderr().lock();
            use std::io::Write;
            let _ = writeln!(err, "{msg}");
            let _ = err.flush();
            std::process::abort();
        }
    }
}

/// RAII restore of the enclosing thread-local `JIT_JMP_BUF`
/// slot. Ensures the wrapper's buffer pointer doesn't outlive
/// its stack frame — even if the wrapped closure panics for a
/// reason unrelated to the JIT predicate (a bug in a
/// non-JIT sub-path, an OOM, etc.) the guard's `Drop`
/// reinstates the previous slot so the next `invoke_with_catch`
/// call doesn't see a dangling pointer.
struct JmpBufGuard {
    prev: Option<*mut JitJmpBuf>,
}

impl Drop for JmpBufGuard {
    fn drop(&mut self) {
        JIT_JMP_BUF.with(|b| b.set(self.prev));
    }
}

/// Wrapper the kernels, cones, and hybrid segments run fallible
/// native code under (code that calls a helper); code with no
/// helper call runs bare. Sets up the setjmp sentinel, runs the
/// closure (which calls into JIT code), and translates a longjmp
/// return into a Rust panic carrying the violation message. The panic happens in Rust
/// land, so `catch_unwind` catches it normally.
///
/// Both entry/exit paths flow through the [`JmpBufGuard`] so a
/// panic from inside `f()` that isn't a JIT violation still
/// restores the outer slot correctly. Returns what `f` returns: where
/// a segment's code left ([`NativeFn`]).
///
/// Kept out of line: inlined into the `catch_unwind` around it, the
/// setjmp frame and the call through `f` grow the closure the unwinder
/// calls, and a fallible cone on the interpreter paid about 20
/// instructions per evaluation more than with this one call.
#[inline(never)]
pub(crate) fn invoke_with_catch<R, F: FnOnce() -> R>(f: F) -> R {
    use std::mem::MaybeUninit;
    let mut buf: MaybeUninit<JitJmpBuf> = MaybeUninit::uninit();
    let buf_ptr = buf.as_mut_ptr();
    // Install the jmp_buf for the duration of the call. The
    // guard restores the previous slot on every exit path
    // (normal return, longjmp, or non-JIT panic unwinding
    // through our frame).
    let prev: Option<*mut JitJmpBuf> = JIT_JMP_BUF.with(|b| b.replace(Some(buf_ptr)));
    let _guard = JmpBufGuard { prev };
    #[cfg(not(windows))]
    let jmpval = unsafe { _setjmp(buf_ptr) };
    // NULL frame → non-unwinding longjmp; see the extern block.
    #[cfg(windows)]
    let jmpval = unsafe { _setjmp(buf_ptr, std::ptr::null_mut()) };
    if jmpval == 0 {
        f()
    } else {
        // longjmp return. The guard will restore the outer
        // slot when this frame exits; drain the violation
        // message and raise a normal Rust panic so the
        // caller's `catch_unwind` can see it.
        let msg = JIT_VIOLATION_MSG
            .with(|m| m.borrow_mut().take())
            .unwrap_or_else(|| "JIT predicate violation (no message)".into());
        // Not `panic!`: the panic is the one `guarded` caught, or a
        // check's own failure, and the kernel above reports it; the
        // hook has nothing to add.
        std::panic::resume_unwind(Box::new(msg));
    }
}

/// Extern function: longjmp back to the enclosing wrapper with
/// an `assert_positive` violation message. Called from JIT code on
/// the predicate-fail path.
extern "C" fn jit_is_positive_fail(value: u64, name_ptr: u64, name_len: u64) -> u64 {
    // The pointer targets the `name` const in the node's NodeMeta;
    // the node is kept alive for the life of the compiled code by
    // `JitCore::_nodes` / the cone node's `members`, so the str
    // data is stable. (ptr, len) == (0, 0) means the default name.
    let name = if name_ptr != 0 {
        unsafe {
            std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                name_ptr as *const u8,
                name_len as usize,
            ))
        }
    } else {
        "value"
    };
    jit_violation_longjmp(format!(
        "assert_positive({name}): value must be > 0, got {value}"
    ));
}

/// Extern function: longjmp back to the enclosing wrapper with
/// an `assert_in_range` violation message.
extern "C" fn jit_in_range_fail(value: u64, lo: u64, hi: u64) -> u64 {
    jit_violation_longjmp(format!(
        "assert_in_range: value {value} outside [{lo}, {hi}]"
    ));
}

/// Extern function: the failure a node whose body divides by a wire
/// or constant raises on a zero divisor, in the words the interpreter
/// raises it (Rust's own): `kind` 0 for a quotient, 1 for a remainder.
extern "C" fn jit_div_zero_fail(kind: u64) -> u64 {
    jit_violation_longjmp(
        if kind == 0 {
            "attempt to divide by zero"
        } else {
            "attempt to calculate the remainder with a divisor of zero"
        }
        .to_string(),
    );
}

/// `f64_mod` natively: the body's remainder, since Rust's `%` on floats
/// is the truncated remainder with the dividend's sign, which no
/// sequence of Cranelift float instructions reproduces for every input.
/// The code tests for a zero divisor, whose answer is `None`, before it
/// calls this.
extern "C" fn jit_f64_mod(a_bits: u64, b_bits: u64) -> u64 {
    (f64::from_bits(a_bits) % f64::from_bits(b_bits)).to_bits()
}

/// Extern function: longjmp back to the enclosing wrapper with
/// an `assert_one_of` violation message, carrying the allow-list
/// contents so the message matches the interpreter's byte for
/// byte. The pointer targets the node's meta VecU64 const; the
/// node is kept alive for the life of the compiled code by
/// `JitCore::_nodes` / the cone node's members, so the data is
/// stable. (ptr, len) == (0, 0) degrades to an elided set.
extern "C" fn jit_is_one_of_fail(value: u64, set_ptr: u64, set_len: u64) -> u64 {
    let msg = if set_ptr != 0 {
        let set = unsafe { std::slice::from_raw_parts(set_ptr as *const u64, set_len as usize) };
        format!("assert_one_of: value {value} not in allowed set {set:?}")
    } else {
        format!("assert_one_of: value {value} not in allowed set [..]")
    };
    jit_violation_longjmp(msg);
}

/// Extern function: weighted pick via alias table (called from JIT code).
///
/// Performs O(1) alias sampling and value lookup. All array pointers
/// are baked as i64 immediates in the JIT code.
extern "C" fn jit_weighted_pick(
    input: u64,
    values_ptr: u64,
    biases_ptr: u64,
    primaries_ptr: u64,
    aliases_ptr: u64,
    n: u64,
) -> u64 {
    guarded(|| {
        let n = n as usize;
        let slot = (input as usize) % n;
        let bias_test = ((input >> 32) as f64) / (u32::MAX as f64);
        unsafe {
            let biases = std::slice::from_raw_parts(biases_ptr as *const f64, n);
            let primaries = std::slice::from_raw_parts(primaries_ptr as *const u64, n);
            let aliases = std::slice::from_raw_parts(aliases_ptr as *const u64, n);
            let values = std::slice::from_raw_parts(values_ptr as *const u64, n);
            let index = if bias_test < biases[slot] {
                primaries[slot]
            } else {
                aliases[slot]
            };
            values[index as usize]
        }
    })
}

/// Run a body that may panic as its P1 node panics inside an
/// `extern "C"` helper, where a panic would abort: the panic is caught
/// and re-raised through the longjmp path, so it surfaces in Rust land
/// as the same panic the P1 node raises.
fn guarded<T>(body: impl FnOnce() -> T) -> T {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)) {
        Ok(v) => v,
        Err(payload) => {
            let msg = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "panic in a compiled helper".to_string());
            jit_violation_longjmp(msg)
        }
    }
}

/// A node's slot kit as native code holds it: shared by every kernel
/// compiled from the program, compared by identity, with the name of
/// the node it belongs to, which the pure native tier's failure names
/// when the kit answers `None`.
#[derive(Clone)]
pub struct SlotKitRef {
    /// The kit.
    pub kit: std::sync::Arc<crate::ast::CompiledSlotKit>,
    /// The name of the node whose kit it is.
    pub node: std::sync::Arc<str>,
    /// Whether the step is a fusion unit of its own on the pure native
    /// tier, fused with no step it reads or that reads it: a named
    /// output's check of its presence ([`checked_copy`]), which only a
    /// read of that output may run.
    pub apart: bool,
}

impl SlotKitRef {
    fn new(kit: crate::ast::CompiledSlotKit, node: &str) -> Self {
        SlotKitRef {
            kit: std::sync::Arc::new(kit),
            node: node.into(),
            apart: false,
        }
    }
}

/// The most output ports a node's members kit has for the pure native
/// tier to run it ([`presence_slot_call`]): its flags are a stack array
/// of this length, so a run allocates nothing for them.
const MEMBERS_MAX: usize = 64;

/// The pointer of the empty pair a pure native step holds for a port
/// whose answer is `None` and whose pair names no scratch entry of the
/// step ([`PortWords`]): not null, and aligned for every element a pair
/// names.
const ABSENT_PAIR: u64 = 8;

/// The kit a pure native step that knows which of its outputs are
/// `None` runs ([`presence_slot_call`]).
pub enum PresenceSource {
    /// The kit of a node that may answer `None` on some outputs alone
    /// ([`PolydatNode::compiled_slot_members`](crate::ast::PolydatNode::compiled_slot_members)),
    /// which flags each output port.
    Members(crate::ast::CompiledMembersKit),
    /// A kit whose closure may answer `None` on every output at once
    /// ([`SlotOp::MayAnswerNone`](crate::ast::SlotOp::MayAnswerNone)).
    Whole(std::sync::Arc<crate::ast::CompiledSlotKit>),
}

/// What the pure native tier does with each output port of a step that
/// may answer `None` ([`presence_slot_call`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortReach {
    /// No step reads the port and it is no named output a host reads:
    /// its `None` is observed by nothing.
    Unread,
    /// Read by a step that does not take a `None`, or an output read by
    /// name that is no checked copy ([`checked_copy`]): a `None` there
    /// fails the run, naming the node, and the port where it is `None`
    /// alone, since the tier keeps no `None` to hand on.
    Strict,
    /// Read only by `has_value`, by `default_or` as its value, and by a
    /// listed output's checked copy ([`checked_copy`]): the step writes
    /// the port's presence, `1` or `0`, into a slot of its own (the next
    /// of the step's presence slots, in port order), which those readers
    /// read in its place.
    Presence,
}

/// Where an output port's words are in a step's output slots, and what
/// they hold where its answer is `None` ([`presence_slot_call`]): the
/// kit writes nothing for such a port, and the frame it writes into is
/// not set, so the step sets them itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortWords {
    /// `width` words of an immediate from `offset`: zero.
    Immediate {
        /// The port's first slot among the step's output slots.
        offset: usize,
        /// Its slots.
        width: usize,
    },
    /// A pair at `offset`: the pair of the step's scratch entry `entry`
    /// (counted from the kit's first), which still holds what it last
    /// published, so the pair is the one the entry names (axiom S9); a
    /// pair that names no entry is the empty pair. A copy of it copies
    /// a value no step observes.
    Pair {
        /// The port's first slot among the step's output slots.
        offset: usize,
        /// The kit's scratch entry the pair names, if any.
        entry: Option<usize>,
    },
}

impl PortWords {
    /// Set the port's words in `values` to what they hold for a `None`.
    fn hold_absent(self, values: &mut [u64], scratch: &[crate::ast::ScratchBuf]) {
        match self {
            PortWords::Immediate { offset, width } => values[offset..offset + width].fill(0),
            PortWords::Pair { offset, entry } => {
                let (ptr, len) = entry
                    .and_then(|e| scratch.get(e))
                    .map_or((ABSENT_PAIR, 0), crate::ast::ScratchBuf::ptr_len);
                values[offset] = ptr;
                values[offset + 1] = len;
            }
        }
    }
}

/// The pure native tier's step for a kit that may answer `None`: the
/// kit, wrapped so a `None` is answered where a reader takes it and
/// fails only where it is observed otherwise (engines.md §3.3).
///
/// `reach` is each output port's [`PortReach`] and `words` where its
/// slots are ([`PortWords`]). The step's output slots are its ports'
/// slots, `value_slots` of them, then one presence slot per
/// [`PortReach::Presence`] port. A `None` on a strict port fails the
/// run naming the node (every output at once, as a kit's `None` fails,
/// `answered_none_message`) or the node and the port (one member
/// alone); a `None` on a presence port writes its presence `0` and the
/// run goes on, so `has_value` answers `false` and `default_or` its
/// fallback, as on every other engine; a `None` no one reads is not
/// observed. So `has_value(stability_profile(..).settled_scale)` answers
/// on pure native for a window that settles nowhere, or that has too
/// few samples for a profile at all.
///
/// `None` for a node of more output ports than `MEMBERS_MAX`, or a
/// `reach` or `words` that is not one per port.
pub fn presence_slot_call(
    source: PresenceSource,
    node: &str,
    ports: &[&str],
    value_slots: usize,
    words: Vec<PortWords>,
    reach: Vec<PortReach>,
) -> Option<JitOp> {
    let n = reach.len();
    if n > MEMBERS_MAX || ports.len() != n || words.len() != n {
        return None;
    }
    let name: std::sync::Arc<str> = node.into();
    let ports: Vec<String> = ports.iter().map(|p| (*p).to_string()).collect();
    let presence: Vec<usize> = (0..n)
        .filter(|&k| reach[k] == PortReach::Presence)
        .collect();
    let any_strict = reach.contains(&PortReach::Strict);
    let failing = std::sync::Arc::clone(&name);
    let kit = match source {
        PresenceSource::Members(members) => {
            let op = members.op;
            // The strict ports as bits, port `k` the bit `1 << k`.
            let strict = (0..n)
                .filter(|&k| reach[k] == PortReach::Strict)
                .fold(0u64, |bits, k| bits | 1 << k);
            // The flags' words: eight flags a word.
            let used = n.div_ceil(8);
            crate::ast::CompiledSlotKit::new(members.scratch, move |inputs, outputs, scratch| {
                let (values, present) = outputs.split_at_mut(value_slots);
                // The flags, one byte each, kept in words, so whether any
                // is set is one test a word.
                let mut flags = [0u64; MEMBERS_MAX / 8];
                // SAFETY: `n <= MEMBERS_MAX` bytes of `flags`, each zero,
                // which is `false`; the kit writes only `bool`s into them,
                // and the borrow ends before `flags` is read as words.
                let none =
                    unsafe { std::slice::from_raw_parts_mut(flags.as_mut_ptr().cast::<bool>(), n) };
                op(inputs, values, scratch, none);
                if flags[..used].iter().any(|&w| w != 0) {
                    members_none(&flags, n, strict, &failing, &ports, &words, values, scratch);
                }
                for (slot, &k) in present.iter_mut().zip(&presence) {
                    *slot = u64::from(flags[k / 8].to_ne_bytes()[k % 8] == 0);
                }
            })
        }
        PresenceSource::Whole(whole) => {
            let scratch = whole.scratch.clone();
            crate::ast::CompiledSlotKit::new(scratch, move |inputs, outputs, scratch| {
                let (values, present) = outputs.split_at_mut(value_slots);
                let answered = whole.op.run(inputs, values, scratch);
                if !answered {
                    if any_strict {
                        panic!("{}", answered_none_message(&failing));
                    }
                    for w in &words {
                        w.hold_absent(values, scratch);
                    }
                }
                present.fill(u64::from(answered));
            })
        }
    };
    Some(JitOp::SlotCall {
        kit: SlotKitRef {
            kit: std::sync::Arc::new(kit),
            node: name,
            apart: false,
        },
        scratch_base: 0,
    })
}

/// A members kit's answer of `None` on some of its `n` ports, `flags`
/// holding one byte per port, nonzero for a `None`, out of the run's
/// way: a `None` on a port of `strict` (port `k` the bit `1 << k`)
/// fails, naming `node` (every port at once) or `node` and the port;
/// any other port's words take what they hold for a `None`
/// ([`PortWords`]).
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn members_none(
    flags: &[u64],
    n: usize,
    strict: u64,
    node: &str,
    ports: &[String],
    words: &[PortWords],
    values: &mut [u64],
    scratch: &[crate::ast::ScratchBuf],
) {
    let bits = (0..n)
        .filter(|&k| flags[k / 8].to_ne_bytes()[k % 8] != 0)
        .fold(0u64, |bits, k| bits | 1 << k);
    if bits & strict != 0 {
        if bits.count_ones() as usize == n {
            panic!("{}", answered_none_message(node));
        }
        let k = (bits & strict).trailing_zeros() as usize;
        panic!(
            "{node}'s member `{}` answered None on the pure native tier, which cannot carry a \
             `None` to a step that does not take one, or to a host: every step is native code \
             and there is no closure to keep one. Read it through `has_value` or `default_or`, \
             which this tier answers, or run this program on `native`, which answers None here \
             as the interpreter does (docs/design/engines.md §3.3)",
            ports[k]
        );
    }
    for (k, w) in words.iter().enumerate() {
        if bits >> k & 1 != 0 {
            w.hold_absent(values, scratch);
        }
    }
}

/// The pure native tier's step for a named output that copies a port
/// of a step that may answer `None` ([`presence_slot_call`]): a host
/// reads the output by its name, and only that read sees its `None`, so
/// the copy reads the port's presence beside its one word
/// (`[presence, value]`) and fails naming `output`, `node` and `port`
/// where it is `0`, and otherwise copies the word. It is a unit of its
/// own ([`SlotKitRef::apart`]), so a read that does not read `output`
/// never runs it, and such a read is served whatever the port holds, as
/// every other engine serves it (engines.md §3.3).
pub fn checked_copy(output: &str, node: &str, port: &str) -> JitOp {
    let message = format!(
        "`{output}` is None: {node}'s `{port}` answered None, and the pure native tier \
         cannot carry a `None` to a host: every step is native code and there is no \
         closure to keep one. Read it through `has_value` or `default_or`, which this \
         tier answers, or run this program on `native`, which answers None here as the \
         interpreter does (docs/design/engines.md §3.3)"
    );
    let kit = crate::ast::CompiledSlotKit::new(Vec::new(), move |inputs, outputs, _| {
        if inputs[0] == 0 {
            panic!("{message}");
        }
        outputs[0] = inputs[1];
    });
    JitOp::SlotCall {
        kit: SlotKitRef {
            kit: std::sync::Arc::new(kit),
            node: node.into(),
            apart: true,
        },
        scratch_base: 0,
    }
}

impl std::fmt::Debug for SlotKitRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "SlotKitRef({}, {:p}, {} scratch)",
            self.node,
            std::sync::Arc::as_ptr(&self.kit),
            self.kit.scratch.len()
        )
    }
}

impl PartialEq for SlotKitRef {
    fn eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.kit, &other.kit)
    }
}

/// The helper behind [`JitOp::SlotCall`]: run a kit's closure over
/// inputs gathered into the native frame, outputs to scatter from it,
/// and the state's scratch entries from `base`. A panic in the closure
/// is the node's own failure and is re-raised through the longjmp path
/// like every other helper's. The closure of a kit that may answer
/// `None` is called through [`jit_slot_call_maybe`].
///
/// # Safety
/// Called only from generated code, which passes the closure of the
/// kit the step was compiled with (kept alive by the code that calls
/// it), frame arrays of the stated lengths, and the scratch the calling
/// state owns, laid out as the builder placed the kit's entries.
#[allow(clippy::too_many_arguments)]
extern "C" fn jit_slot_call(
    op: *const crate::ast::CompiledSlotOp,
    inputs: *const u64,
    n_in: u64,
    outputs: *mut u64,
    n_out: u64,
    scratch: *mut crate::ast::ScratchBuf,
    base: u64,
    n_scratch: u64,
) {
    guarded(|| unsafe {
        let ins = std::slice::from_raw_parts(inputs, n_in as usize);
        let outs = std::slice::from_raw_parts_mut(outputs, n_out as usize);
        let sc = std::slice::from_raw_parts_mut(scratch.add(base as usize), n_scratch as usize);
        (*op)(ins, outs, sc)
    })
}

/// [`jit_slot_call`] for the closure of a kit that may answer `None`
/// ([`SlotOp::MayAnswerNone`](crate::ast::SlotOp::MayAnswerNone)):
/// returns `1` when it wrote a value and `0` when it answered `None`,
/// having written nothing, which the code then tests.
///
/// # Safety
/// As for [`jit_slot_call`].
#[allow(clippy::too_many_arguments)]
extern "C" fn jit_slot_call_maybe(
    op: *const crate::ast::CompiledSlotMaybeOp,
    inputs: *const u64,
    n_in: u64,
    outputs: *mut u64,
    n_out: u64,
    scratch: *mut crate::ast::ScratchBuf,
    base: u64,
    n_scratch: u64,
) -> u64 {
    guarded(|| unsafe {
        let ins = std::slice::from_raw_parts(inputs, n_in as usize);
        let outs = std::slice::from_raw_parts_mut(outputs, n_out as usize);
        let sc = std::slice::from_raw_parts_mut(scratch.add(base as usize), n_scratch as usize);
        (*op)(ins, outs, sc) as u64
    })
}

/// The failure of a kit that answered `None` on the pure native tier,
/// which keeps no `None` (engines.md §3.3): the node's own failure,
/// raised through the longjmp path and named by the node's name, which
/// the code passes as the bytes of its [`SlotKitRef::node`].
///
/// # Safety
/// Called only from generated code, with the pointer and length of a
/// name the code's kits keep alive.
extern "C" fn jit_answered_none(name_ptr: u64, name_len: u64) -> u64 {
    let name = unsafe {
        std::str::from_utf8_unchecked(std::slice::from_raw_parts(
            name_ptr as usize as *const u8,
            name_len as usize,
        ))
    };
    jit_violation_longjmp(answered_none_message(name))
}

/// The pure native tier's failure for a node that answered `None`,
/// naming it: raised through [`jit_answered_none`] for a kit, and by the
/// kernel for a dedicated operation that left its code
/// ([`NativeDispatchLeavingFn`]).
pub(crate) fn answered_none_message(name: &str) -> String {
    format!(
        "{name} answered None on the pure native tier, which cannot carry a `None`: every \
         step is native code and there is no closure to keep one. Run this program on \
         `native`, which answers None here as the interpreter does \
         (docs/design/engines.md §3.3)"
    )
}

impl JitOp {
    /// The kit a slot call runs, if this is one.
    pub(crate) fn slot_kit(&self) -> Option<&SlotKitRef> {
        match self {
            JitOp::SlotCall { kit, .. } | JitOp::Convert { kit, .. } => Some(kit),
            _ => None,
        }
    }

    /// Whether the step may answer `None` for present inputs and says
    /// so: a slot call of a kit whose closure is
    /// [`SlotOp::MayAnswerNone`](crate::ast::SlotOp::MayAnswerNone), or
    /// a dedicated operation that tests for its node's `None`
    /// ([`JitOp::leaves_on_none`]). Native code leaves its run at such
    /// a step when it does.
    pub fn says_none(&self) -> bool {
        match self {
            JitOp::SlotCall { kit, .. } => kit.kit.op.may_answer_none(),
            op => op.leaves_on_none(),
        }
    }

    /// Whether the step answers a value for every input, on every
    /// engine: a copy, wrapping integer arithmetic, float arithmetic
    /// that cannot divide, a comparison, a select, a hash, and the
    /// float functions that answer for every input. Such a step never
    /// fails and never answers `None`, so a run that holds it beside
    /// nodes it does not feed observes nothing of it but its value
    /// (`fusion_units::plan_units`, the leaf rule). Any other step, a
    /// kit call or a check among them, may.
    pub fn cannot_fail(&self) -> bool {
        matches!(
            self,
            JitOp::Identity
                | JitOp::AddConst(..)
                | JitOp::MulConst(..)
                | JitOp::U64Add2
                | JitOp::U64Sub2
                | JitOp::U64Mul2
                | JitOp::U64And
                | JitOp::U64Or
                | JitOp::U64Xor
                | JitOp::U64Shl
                | JitOp::U64Shr
                | JitOp::U64Not
                | JitOp::I64Neg
                | JitOp::BoolNot
                | JitOp::ToF64
                | JitOp::F64Add
                | JitOp::F64Sub
                | JitOp::F64Neg
                | JitOp::F64Mul
                | JitOp::U64Cmp(..)
                | JitOp::F64Cmp(..)
                | JitOp::SelectU64
                | JitOp::SelectF64
                | JitOp::I64ToF64
                | JitOp::ToBool
                | JitOp::ConstU64(..)
                | JitOp::ConstF64(..)
                | JitOp::Hash
                | JitOp::SplitMix64
                | JitOp::MathBinary(..)
                | JitOp::DivConst(..)
                | JitOp::ModConst(..)
                | JitOp::ClampConst(..)
                | JitOp::ClampF64Const(..)
                | JitOp::LerpConst(..)
                | JitOp::ScaleRangeConst(..)
                | JitOp::QuantizeConst(..)
                | JitOp::InvLerpConst(..)
                | JitOp::RemapConst(..)
                | JitOp::UnitInterval
                | JitOp::HashRangeConst(..)
                | JitOp::HashIntervalConst(..)
                | JitOp::I64Shr
                | JitOp::VariadicSum
                | JitOp::VariadicProduct
                | JitOp::VariadicMin
                | JitOp::VariadicMax
                | JitOp::VariadicMinI64
                | JitOp::VariadicMaxI64
                | JitOp::VariadicMinF64
                | JitOp::VariadicMaxF64
                | JitOp::U64ToStr { .. }
                | JitOp::I64ToStr { .. }
                | JitOp::F64ToStr { .. }
        ) || matches!(self, JitOp::MathUnary(op) if *op < 10)
    }

    /// Whether the step is a dedicated operation that may answer `None`
    /// for present inputs: a division or remainder by zero, a checked
    /// operation out of range, NaN to an integer, a multiple of zero, a
    /// round-number selector of a value that is not positive and finite
    /// (none_semantics.md, "Nodes that answer None"). Its code tests for
    /// the `None` with one compare and branch, and leaves there with the
    /// step's position plus one, in the straight form and the dispatched
    /// form alike, calling nothing.
    pub fn leaves_on_none(&self) -> bool {
        match self {
            JitOp::U64Div2
            | JitOp::U64Mod2
            | JitOp::I64Div2
            | JitOp::I64Mod2
            | JitOp::F64Div
            | JitOp::F64Mod
            | JitOp::CheckedAdd
            | JitOp::CheckedSub
            | JitOp::CheckedMul
            | JitOp::CeilToMultiple
            | JitOp::MultiplesAtLeast
            | JitOp::F64ToU64
            | JitOp::RoundToU64
            | JitOp::FloorToU64
            | JitOp::CeilToU64 => true,
            JitOp::MathUnary(idx) => *idx >= 10,
            _ => false,
        }
    }

    /// The scratch entries the step needs in the state that runs it.
    pub(crate) fn scratch_elems(&self) -> &[crate::ast::ScratchElem] {
        const STR_ENTRY: [crate::ast::ScratchElem; 1] = [crate::ast::ScratchElem::Str];
        const F32_ENTRY: [crate::ast::ScratchElem; 1] = [crate::ast::ScratchElem::F32];
        match self {
            JitOp::SlotCall { kit, .. } | JitOp::Convert { kit, .. } => &kit.kit.scratch,
            JitOp::U64ToStr { .. }
            | JitOp::I64ToStr { .. }
            | JitOp::F64ToStr { .. }
            | JitOp::StrConcat { .. }
            | JitOp::JsonToStr { .. } => &STR_ENTRY,
            JitOp::VecProduce { .. } => &F32_ENTRY,
            _ => &[],
        }
    }

    /// Place the step's scratch entries at `base` in the state's
    /// scratch; the builder that lays the state out calls this once.
    pub(crate) fn place_scratch(&mut self, base: usize) {
        match self {
            JitOp::SlotCall { scratch_base, .. }
            | JitOp::Convert { scratch_base, .. }
            | JitOp::U64ToStr { scratch_base }
            | JitOp::I64ToStr { scratch_base }
            | JitOp::F64ToStr { scratch_base }
            | JitOp::StrConcat { scratch_base }
            | JitOp::JsonToStr { scratch_base }
            | JitOp::VecProduce { scratch_base, .. } => *scratch_base = base,
            _ => {}
        }
    }
}

/// The vector producers with a named lowering (compiled_handles.md
/// §6): each writes its result into the step's own `F32` entry and
/// publishes the pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VecProducer {
    /// `vec_add_f32(a, b)` over two `vec_f32` wires.
    Add,
    /// `vec_scale_f32(a, k)` over a `vec_f32` and an `f64` wire.
    Scale,
    /// `vec_norm_f32(a)` over a `vec_f32` wire.
    Norm,
    /// `hash_vec(seed, dim)`.
    HashVec,
    /// `xxhash3_vec(seed, dim)`.
    XxHash3Vec,
    /// `reg_to_vec_f32(r)`.
    RegToVec,
}

/// The vector reductions with a named lowering: each returns the
/// bits of its `f64` result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VecReducer {
    /// `vec_dot_f32(a, b)`.
    Dot,
    /// `vec_l2_f32(a, b)`.
    L2,
    /// `vec_cosine_f32(a, b)`.
    Cosine,
    /// `lid_mle(distances, k)`.
    LidMle,
}

/// The register lane reads with a named lowering: each returns the
/// lane as the slot word its port stores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegLaneRead {
    /// `reg_lane_f32(r, i)`, widened to f64.
    F32,
    /// `reg_lane_i16(r, i)`, sign-extended.
    I16,
    /// `reg_lane_i64(r, i)`.
    I64,
}

/// The register producers that run through a helper: a bounds check
/// on a wire index, or a lane operation Cranelift has no instruction
/// for. Each writes its word into the output slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegProducer {
    /// `reg_with_lane_f32(r, i, v)`.
    WithLaneF32,
    /// `reg_gather_f32(v, offset)`.
    GatherF32,
    /// `vec_to_reg_f32(v)`.
    VecToRegF32,
    /// `reg_mul_i8(a, b)`.
    MulI8,
}

/// The `vec_f32` slice a wire's pair names.
///
/// # Safety
/// The pair was published by its producing step into storage alive
/// until that step reruns (axioms S3, S4), and the wire is a `vec_f32`.
unsafe fn vec_f32_of<'a>(ptr: u64, len: u64) -> &'a [f32] {
    if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr as usize as *const f32, len as usize) }
    }
}

/// Write a vector into the step's own `F32` entry and publish its
/// pair into the output slots: what every vector producer's lowering
/// does around its arithmetic. `f` fills the entry.
///
/// # Safety
/// As for [`write_str_entry`].
unsafe fn write_f32_entry(
    scratch: *mut crate::ast::ScratchBuf,
    base: u64,
    buffer: *mut u64,
    out_slot: u64,
    f: impl FnOnce(&mut Vec<f32>),
) {
    unsafe {
        let entry = &mut *scratch.add(base as usize);
        let crate::ast::ScratchBuf::F32(v) = entry else {
            panic!("a vector lowering's scratch entry is not an f32 vector");
        };
        f(v);
        *buffer.add(out_slot as usize) = v.as_ptr() as usize as u64;
        *buffer.add(out_slot as usize + 1) = v.len() as u64;
    }
}

/// The vector producers natively: the step's input words in order
/// (`w0..w3`, zero past the last), the same body the node runs, into
/// the entry.
macro_rules! vec_producer {
    ($name:ident, |$out:ident, $w0:ident, $w1:ident, $w2:ident, $w3:ident| $body:expr) => {
        extern "C" fn $name(
            scratch: *mut crate::ast::ScratchBuf,
            base: u64,
            buffer: *mut u64,
            out_slot: u64,
            $w0: u64,
            $w1: u64,
            $w2: u64,
            $w3: u64,
        ) {
            guarded(|| unsafe {
                let _ = ($w2, $w3);
                write_f32_entry(scratch, base, buffer, out_slot, |$out| $body)
            })
        }
    };
}

vec_producer!(jit_vec_add, |out, a_ptr, a_len, b_ptr, b_len| {
    let (a, b) = (vec_f32_of(a_ptr, a_len), vec_f32_of(b_ptr, b_len));
    crate::numeric::vector::check_lens("vec_add_f32", a.len(), b.len());
    crate::numeric::vector::add_f32_into(a, b, out)
});
vec_producer!(jit_vec_scale, |out, a_ptr, a_len, k_bits, _z| {
    let a = vec_f32_of(a_ptr, a_len);
    crate::numeric::vector::scale_f32_into(a, f64::from_bits(k_bits) as f32, out)
});
vec_producer!(jit_vec_norm, |out, a_ptr, a_len, _y, _z| {
    crate::numeric::vector::norm_f32_into(vec_f32_of(a_ptr, a_len), out)
});
vec_producer!(jit_hash_vec, |out, seed, dim, _y, _z| {
    crate::numeric::vector::hash_vec_into(seed, dim, out)
});
vec_producer!(jit_xxhash3_vec, |out, seed, dim, _y, _z| {
    crate::numeric::vector::xxhash3_vec_into(seed, dim, out)
});
vec_producer!(jit_reg_to_vec_f32, |out, lo, hi, _y, _z| {
    out.clear();
    out.extend_from_slice(&crate::ast::Bits128([lo, hi]).lanes_f32())
});

/// The vector reductions natively: the input words in order, the
/// result's bits back.
macro_rules! vec_reducer {
    ($name:ident, |$w0:ident, $w1:ident, $w2:ident, $w3:ident| $body:expr) => {
        extern "C" fn $name($w0: u64, $w1: u64, $w2: u64, $w3: u64) -> u64 {
            guarded(|| unsafe {
                let _ = ($w2, $w3);
                let r: f64 = $body;
                r.to_bits()
            })
        }
    };
}

vec_reducer!(jit_vec_dot, |a_ptr, a_len, b_ptr, b_len| {
    let (a, b) = (vec_f32_of(a_ptr, a_len), vec_f32_of(b_ptr, b_len));
    crate::numeric::vector::check_lens("vec_dot_f32", a.len(), b.len());
    crate::numeric::vector::dot_f32(a, b) as f64
});
vec_reducer!(jit_vec_l2, |a_ptr, a_len, b_ptr, b_len| {
    let (a, b) = (vec_f32_of(a_ptr, a_len), vec_f32_of(b_ptr, b_len));
    crate::numeric::vector::check_lens("vec_l2_f32", a.len(), b.len());
    (crate::numeric::vector::l2sq_f32(a, b) as f64).sqrt()
});
vec_reducer!(jit_vec_cosine, |a_ptr, a_len, b_ptr, b_len| {
    let (a, b) = (vec_f32_of(a_ptr, a_len), vec_f32_of(b_ptr, b_len));
    crate::numeric::vector::check_lens("vec_cosine_f32", a.len(), b.len());
    crate::numeric::vector::cosine_f32(a, b)
});
vec_reducer!(jit_lid_mle, |d_ptr, d_len, k_bits, _z| {
    crate::numeric::vector::lid_mle_of(vec_f32_of(d_ptr, d_len), f64::from_bits(k_bits))
});

/// `reg_lane_f32` natively: the lane widened, as f64 bits.
extern "C" fn jit_reg_lane_f32(lo: u64, hi: u64, i: u64) -> u64 {
    guarded(|| crate::numeric::register::lane_f32(crate::ast::Bits128([lo, hi]), i).to_bits())
}

/// `reg_lane_i16` natively: the lane sign-extended into the slot word.
extern "C" fn jit_reg_lane_i16(lo: u64, hi: u64, i: u64) -> u64 {
    guarded(|| crate::numeric::register::lane_i16(crate::ast::Bits128([lo, hi]), i) as i64 as u64)
}

/// `reg_lane_i64` natively.
extern "C" fn jit_reg_lane_i64(lo: u64, hi: u64, i: u64) -> u64 {
    guarded(|| crate::numeric::register::lane_i64(crate::ast::Bits128([lo, hi]), i) as u64)
}

/// The register producers natively: the input words in order, the
/// word into the two output slots.
macro_rules! reg_producer {
    ($name:ident, |$w0:ident, $w1:ident, $w2:ident, $w3:ident| $body:expr) => {
        extern "C" fn $name(
            buffer: *mut u64,
            out_slot: u64,
            $w0: u64,
            $w1: u64,
            $w2: u64,
            $w3: u64,
        ) {
            guarded(|| unsafe {
                let _ = ($w2, $w3);
                let r: crate::ast::Bits128 = $body;
                *buffer.add(out_slot as usize) = r.0[0];
                *buffer.add(out_slot as usize + 1) = r.0[1];
            })
        }
    };
}

reg_producer!(jit_reg_with_lane_f32, |lo, hi, i, v_bits| {
    crate::numeric::register::with_lane_f32(
        crate::ast::Bits128([lo, hi]),
        i,
        f64::from_bits(v_bits),
    )
});
reg_producer!(jit_reg_gather_f32, |v_ptr, v_len, offset, _z| {
    crate::numeric::register::gather_f32(vec_f32_of(v_ptr, v_len), offset)
});
reg_producer!(jit_vec_to_reg_f32, |v_ptr, v_len, _y, _z| {
    crate::numeric::register::to_reg_f32(vec_f32_of(v_ptr, v_len))
});
reg_producer!(jit_reg_mul_i8, |a_lo, a_hi, b_lo, b_hi| {
    crate::numeric::register::mul_i8(
        crate::ast::Bits128([a_lo, a_hi]),
        crate::ast::Bits128([b_lo, b_hi]),
    )
});

/// Write a string into the step's own entry and publish its pair into
/// the output slots: what every named string lowering does around its
/// formatting. `f` fills the cleared entry.
///
/// # Safety
/// Called only from the helpers below, with the state's scratch and
/// the entry index the builder placed for the step, and the buffer and
/// output slot the step writes.
unsafe fn write_str_entry(
    scratch: *mut crate::ast::ScratchBuf,
    base: u64,
    buffer: *mut u64,
    out_slot: u64,
    f: impl FnOnce(&mut Vec<u8>),
) {
    unsafe {
        let entry = &mut *scratch.add(base as usize);
        let crate::ast::ScratchBuf::Str(v) = entry else {
            panic!("a string lowering's scratch entry is not a string");
        };
        v.clear();
        f(v);
        *buffer.add(out_slot as usize) = v.as_ptr() as usize as u64;
        *buffer.add(out_slot as usize + 1) = v.len() as u64;
    }
}

/// `__u64_to_string` natively: the digits straight into the entry.
extern "C" fn jit_u64_to_str(
    scratch: *mut crate::ast::ScratchBuf,
    base: u64,
    buffer: *mut u64,
    out_slot: u64,
    value: u64,
) {
    use std::io::Write;
    guarded(|| unsafe {
        write_str_entry(scratch, base, buffer, out_slot, |v| {
            write!(v, "{value}").expect("a vector accepts every write")
        })
    })
}

/// `__i64_to_string` natively.
extern "C" fn jit_i64_to_str(
    scratch: *mut crate::ast::ScratchBuf,
    base: u64,
    buffer: *mut u64,
    out_slot: u64,
    value: u64,
) {
    use std::io::Write;
    guarded(|| unsafe {
        write_str_entry(scratch, base, buffer, out_slot, |v| {
            write!(v, "{}", value as i64).expect("a vector accepts every write")
        })
    })
}

/// `__f64_to_string` natively: the shortest text that reads back as
/// the float, with `.0` on a whole number (`Debug`), which the
/// interpreter writes too (type_system.md §3.5).
extern "C" fn jit_f64_to_str(
    scratch: *mut crate::ast::ScratchBuf,
    base: u64,
    buffer: *mut u64,
    out_slot: u64,
    bits: u64,
) {
    guarded(|| unsafe {
        write_str_entry(scratch, base, buffer, out_slot, |v| {
            let _ = crate::library::support::float_text::write_shortest(
                f64::from_bits(bits),
                &mut crate::library::tile_render::BytesSink(v),
            );
        })
    })
}

/// `str_concat` over string wires natively: every pair's bytes
/// appended in order. `pairs` holds `n` `(ptr, len)` pairs the
/// generated code stored into its frame.
extern "C" fn jit_str_concat(
    scratch: *mut crate::ast::ScratchBuf,
    base: u64,
    buffer: *mut u64,
    out_slot: u64,
    pairs: *const u64,
    n: u64,
) {
    guarded(|| unsafe {
        let words = std::slice::from_raw_parts(pairs, 2 * n as usize);
        write_str_entry(scratch, base, buffer, out_slot, |v| {
            for pair in words.as_chunks::<2>().0 {
                // SAFETY: each pair was published by its producing step
                // into storage alive until that step reruns (axioms S3,
                // S4), and the wire is a string.
                let bytes =
                    std::slice::from_raw_parts(pair[0] as usize as *const u8, pair[1] as usize);
                v.extend_from_slice(bytes);
            }
        })
    })
}

/// `json_to_str` natively, straight into the entry: a JSON string's
/// own text, and the compact serialization of any other value, the
/// bytes `serde_json::Value::to_string` produces for it.
extern "C" fn jit_json_to_str(
    scratch: *mut crate::ast::ScratchBuf,
    base: u64,
    buffer: *mut u64,
    out_slot: u64,
    ptr: u64,
    len: u64,
) {
    guarded(|| unsafe {
        let pair = [ptr, len];
        let value = crate::derive_support::ref_value(&pair);
        let json = match value {
            crate::ast::Value::Json(j) => j.as_ref(),
            other => panic!("expected Json wire, got {other:?}"),
        };
        write_str_entry(scratch, base, buffer, out_slot, |v| match json {
            serde_json::Value::String(s) => v.extend_from_slice(s.as_bytes()),
            other => serde_json::to_writer(v, other).expect("a vector accepts every write"),
        })
    })
}

/// The scalar kinds a conversion lowers between, by how each rides its
/// 64-bit carrier: an unsigned integer zero-extended, a signed one
/// sign-extended, a `bool` as 0 or 1, an `f64` as its bits, and an
/// `f32` as its own bits in the low word, as their `Wire` impls inject
/// them. `f16` and the 128-bit types are not here; their conversions
/// stay slot calls.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Scalar {
    Unsigned(u32),
    Signed(u32),
    Bool,
    F32,
    F64,
}

impl Scalar {
    fn of(t: crate::ast::PortType) -> Option<Self> {
        use crate::ast::PortType as P;
        Some(match t {
            P::U8 => Self::Unsigned(8),
            P::U16 => Self::Unsigned(16),
            P::U32 => Self::Unsigned(32),
            P::U64 => Self::Unsigned(64),
            P::I8 => Self::Signed(8),
            P::I16 => Self::Signed(16),
            P::I32 => Self::Signed(32),
            P::I64 => Self::Signed(64),
            P::Bool => Self::Bool,
            P::F32 => Self::F32,
            P::F64 => Self::F64,
            _ => return None,
        })
    }

    /// The integer values the kind holds, for an integer or `bool`.
    fn int_range(self) -> Option<(i128, i128)> {
        match self {
            Self::Unsigned(b) => Some((0, (1i128 << b) - 1)),
            Self::Signed(b) => Some((-(1i128 << (b - 1)), (1i128 << (b - 1)) - 1)),
            Self::Bool => Some((0, 1)),
            Self::F32 | Self::F64 => None,
        }
    }
}

/// The lowering of a conversion adapter, if `node` is one.
///
/// A node is the conversion from `X` to `Y` when it takes one wire of
/// type `X`, has one output of type `Y`, and is the node the assembler's
/// own conversion table names for that pair (`boundary_adapter`). So a
/// conversion is recognized by the table and lowered by its two types,
/// and neither the table nor the types are restated here by name. The
/// node's kit is the path outside the inline domain, which keeps the
/// node's body the one statement of its rule wherever the inline form
/// could not prove it matches.
fn conversion_op(node: &dyn PolydatNode) -> Option<JitOp> {
    use crate::ast::Slot;
    let meta = node.meta();
    let [Slot::Wire(input)] = meta.ins.as_slice() else {
        return None;
    };
    let [output] = meta.outs.as_slice() else {
        return None;
    };
    let (from, to) = (input.typ, output.typ);
    Scalar::of(from)?;
    Scalar::of(to)?;
    let canonical = crate::compile::assembly::boundary_adapter(from, to)?;
    if canonical.meta().name != meta.name {
        return None;
    }
    let op = node.compiled_u64()?;
    Some(JitOp::Convert {
        from,
        to,
        kit: SlotKitRef::new(
            crate::ast::CompiledSlotKit::new(Vec::new(), move |inputs, outputs, _| {
                op(inputs, outputs)
            }),
            &meta.name,
        ),
        scratch_base: 0,
    })
}

/// Classify a node with the types of its wire inputs known. A node
/// with a named native lowering takes it; any other node with a kit
/// is a [`JitOp::SlotCall`] of that kit, so a reference pair on either
/// side is no bar to native code, and neither is nondeterminism or a
/// side effect: the kernels that run the code keep such a step's
/// currency its own (a segment of its own on the hybrid kernel, a
/// never-current step on pure native code). A node with neither stays
/// interpreted.
pub fn classify_node_typed(node: &dyn PolydatNode, wire_types: &[crate::ast::PortType]) -> JitOp {
    use crate::ast::PortType as PT;
    let is_ref = |t: &crate::ast::PortType| t.slot_color() == crate::ast::SlotColor::Ref2;
    let vec_produce = |kind: VecProducer| JitOp::VecProduce {
        kind,
        scratch_base: 0,
    };
    let ref_copy = |ty: crate::ast::PortType| {
        crate::compile::assembly::ref_copy_kit(ty)
            .map(|kit| JitOp::SlotCall {
                kit: SlotKitRef::new(kit, &node.meta().name),
                scratch_base: 0,
            })
            .unwrap_or(JitOp::Fallback)
    };
    let meta = node.meta();
    let named = match meta.name.as_str() {
        // A node whose state constants arrive at initialization is
        // never classified by its name (`classify_node`).
        _ if node.late_template().is_some() => classify_node(node),
        // The string producers with a lowering that writes straight
        // into the step's entry (compiled_handles.md §6).
        "__u64_to_string" => JitOp::U64ToStr { scratch_base: 0 },
        "__i64_to_string" => JitOp::I64ToStr { scratch_base: 0 },
        "__f64_to_string" => JitOp::F64ToStr { scratch_base: 0 },
        "json_to_str" if wire_types == [crate::ast::PortType::Json] => {
            JitOp::JsonToStr { scratch_base: 0 }
        }
        "str_concat"
            if !wire_types.is_empty()
                && wire_types.iter().all(|t| *t == crate::ast::PortType::Str) =>
        {
            JitOp::StrConcat { scratch_base: 0 }
        }
        // The vector group: each lowering runs the node's own body on
        // the wires' slices and writes into the step's entry or
        // returns its scalar. Keyed on the exact wire types the body
        // is written for; any adapted shape takes the kit.
        "vec_add_f32" if wire_types == [PT::VecF32, PT::VecF32] => vec_produce(VecProducer::Add),
        "vec_scale_f32" if wire_types == [PT::VecF32, PT::F64] => vec_produce(VecProducer::Scale),
        "vec_norm_f32" if wire_types == [PT::VecF32] => vec_produce(VecProducer::Norm),
        "hash_vec" if wire_types == [PT::U64, PT::U64] => vec_produce(VecProducer::HashVec),
        "xxhash3_vec" if wire_types == [PT::U64, PT::U64] => vec_produce(VecProducer::XxHash3Vec),
        "reg_to_vec_f32" if wire_types == [PT::RegF32x4] => vec_produce(VecProducer::RegToVec),
        "vec_dot_f32" if wire_types == [PT::VecF32, PT::VecF32] => {
            JitOp::VecReduce(VecReducer::Dot)
        }
        "vec_l2_f32" if wire_types == [PT::VecF32, PT::VecF32] => JitOp::VecReduce(VecReducer::L2),
        "vec_cosine_f32" if wire_types == [PT::VecF32, PT::VecF32] => {
            JitOp::VecReduce(VecReducer::Cosine)
        }
        "lid_mle" if wire_types == [PT::VecF32, PT::F64] => JitOp::VecReduce(VecReducer::LidMle),
        // The register group: the lane reads and the producers with a
        // bounds check run through a helper; the dot product and the
        // byte shuffle are inline vector instructions.
        "reg_lane_f32" if wire_types == [PT::RegF32x4, PT::U64] => JitOp::RegLane(RegLaneRead::F32),
        "reg_lane_i16" if wire_types == [PT::RegI16x8, PT::U64] => JitOp::RegLane(RegLaneRead::I16),
        "reg_lane_i64" if wire_types == [PT::RegI64x2, PT::U64] => JitOp::RegLane(RegLaneRead::I64),
        "reg_with_lane_f32" if wire_types == [PT::RegF32x4, PT::U64, PT::F64] => {
            JitOp::RegProduce(RegProducer::WithLaneF32)
        }
        "reg_gather_f32" if wire_types == [PT::VecF32, PT::U64] => {
            JitOp::RegProduce(RegProducer::GatherF32)
        }
        "vec_to_reg_f32" if wire_types == [PT::VecF32] => {
            JitOp::RegProduce(RegProducer::VecToRegF32)
        }
        "reg_mul_i8" if wire_types == [PT::RegI8x16, PT::RegI8x16] => {
            JitOp::RegProduce(RegProducer::MulI8)
        }
        "reg_dot_f32" if wire_types == [PT::RegF32x4, PT::RegF32x4] => JitOp::RegDotF32,
        // `identity` of a reference value: a copy into the step's own
        // scratch, as the closure tier copies it, where the node's own
        // kit would make a `Value` of it.
        "identity"
            if meta
                .outs
                .first()
                .is_some_and(|o| is_ref(&o.typ) && o.typ.scratch_elem().is_some()) =>
        {
            return ref_copy(meta.outs[0].typ);
        }
        // The compiler's input passthrough and `default_or(value,
        // fallback)` (`value` unless it is `None`, which a compiled slot
        // never carries; engines.md §3.3): a slot copy of an
        // immediate, a copy into the step's own scratch of a reference
        // value (axiom S3: a pair is never forwarded).
        n if n.starts_with("__port_") || n == "default_or" => match meta.outs.first() {
            Some(o) if is_ref(&o.typ) => return ref_copy(o.typ),
            _ => JitOp::Identity,
        },
        // `has_value(value)`, for the same reason: `true`, since native
        // code runs only over present values (engines.md §3.3), and a
        // `None` reaching the step takes the typed path, as it does for
        // `default_or`. A value of any type, since nothing of it is read.
        // On pure native, a `has_value` or `default_or` over a port whose
        // step writes its presence is built from that presence instead
        // (`PolydatAssembler::build_jit_layout`); over any other value a
        // `None` there could only come from an unset extern, whose pull
        // the tier refuses, or a step that fails on it first.
        "has_value" => JitOp::ConstU64(1),
        // The named selects are native only between one-slot
        // immediates; any other shape takes the node's kit below.
        "select_on_u64"
        | "select_on_bool"
        | "select_u64_on_u64"
        | "select_u64_on_bool"
        | "select_i64_on_u64"
        | "select_i64_on_bool"
        | "select_bool_on_u64"
        | "select_bool_on_bool"
            if wire_types.iter().skip(1).any(|t| t.slot_width() != 1) =>
        {
            JitOp::Fallback
        }
        _ if wire_types.iter().any(is_ref) || meta.outs.iter().any(|o| is_ref(&o.typ)) => {
            JitOp::Fallback
        }
        _ => classify_node(node),
    };
    if !matches!(named, JitOp::Fallback) {
        return named;
    }
    if let Some(kit) = node.compiled_slot(
        wire_types,
        crate::compile::select::Engine::Native(crate::compile::select::Provenance::Auto),
    ) {
        return JitOp::SlotCall {
            kit: SlotKitRef::new(kit, &meta.name),
            scratch_base: 0,
        };
    }
    if let Some(op) = node.compiled_u64() {
        return JitOp::SlotCall {
            kit: SlotKitRef::new(
                crate::ast::CompiledSlotKit::new(Vec::new(), move |inputs, outputs, _| {
                    op(inputs, outputs)
                }),
                &meta.name,
            ),
            scratch_base: 0,
        };
    }
    JitOp::Fallback
}

// ── JitOp ──────────────────────────────────────────────────

/// Description of a JIT step — what operation to generate.
///
/// For f64 operations, values are stored in the u64 buffer as their
/// bit representation. Cranelift `bitcast` converts between i64/f64.
#[derive(Debug, Clone, PartialEq)]
pub enum JitOp {
    /// `op` with each of its constants read from a slot, the `k`th from
    /// the `k`th of the step's last `count` input slots, where `op`
    /// itself embeds the constant as an immediate: the lowering of a
    /// node whose state constants take a value only when the kernel is
    /// initialized (polydat_grammar.md §8). Each constant is one word
    /// on a wire of its own after the node's own wires, however many
    /// slots those span. `op` is one [`late_slot_capable`] accepts.
    Late {
        /// The lowering the constants' values take.
        op: Box<JitOp>,
        /// How many constants the step's last input slots carry.
        count: usize,
    },
    // --- u64 integer ops ---
    /// `output[i] = input[i]` for every slot the port spans  (identity / copy)
    Identity,
    /// `output[0] = input[0] + constant`
    AddConst(u64),
    /// `output[0] = input[0] * constant`
    MulConst(u64),
    /// `output[0] = input[0] / constant`
    DivConst(u64),
    /// `output[0] = input[0] % constant`
    ModConst(u64),
    /// `output[0] = clamp(input[0], min, max)`  (unsigned)
    ClampConst(u64, u64),
    /// `output[0]` = `input[0]` clamped to `[min, max]` as signed words:
    /// (min, max) as their `u64` words.
    ClampI64Const(u64, u64),
    /// `output[0]` = the magnitude of `input[0]` as a signed word,
    /// wrapping at `i64::MIN` (`iabs`).
    AbsI64,
    /// `output[0] = interleave_bits(input[0], input[1])`  (extern call)
    Interleave,
    /// `output[i] = mixed-radix decomposition of input[0]`  (inline urem/udiv)
    MixedRadixConst(Vec<u64>),
    /// `output[0] = xxh3_hash(input[0])`  (extern call)
    Hash,
    /// `output[0] = splitmix64(input[0]) (fully inlined 64-bit ALU bit mixer)`
    SplitMix64,
    /// `output[0] = shuffle(input[0])`  (extern call: feedback, size, min)
    ShuffleConst(u64, u64, u64),

    // --- f64 ops (values stored as u64 bits in buffer) ---
    /// `output[0] = input[0] as f64 / u64::MAX as f64`  (u64 → f64 bits)
    UnitInterval,
    /// `output[0] = f64::from_bits(input[0]) as u64` (truncate,
    /// saturating); `None` for NaN, which has no integer
    F64ToU64,
    /// `output[0] = f64::from_bits(input[0]).round() as u64`: half
    /// away from zero, as Rust rounds, then the saturating conversion;
    /// `None` for NaN
    RoundToU64,
    /// `output[0] = f64::from_bits(input[0]).floor() as u64`; `None` for NaN
    FloorToU64,
    /// `output[0] = f64::from_bits(input[0]).ceil() as u64`; `None` for NaN
    CeilToU64,
    /// `output[0] = clamp(f64::from_bits(input[0]), min, max)`  → f64 bits
    ClampF64Const(u64, u64), // min.to_bits(), max.to_bits()
    /// `output[0] = a + (b - a) * f64::from_bits(input[0])`  → f64 bits
    LerpConst(u64, u64), // a.to_bits(), b.to_bits()
    /// `output[0] = min + range * (input[0] as f64 / MAX)`  → f64 bits  (u64 input)
    ScaleRangeConst(u64, u64), // min.to_bits(), range.to_bits()
    /// `output[0] = round(f64::from_bits(input[0]) / step) * step`  → f64 bits
    QuantizeConst(u64), // step.to_bits()
    /// `output[0] = discretize(f64 input, range, buckets)`  → u64
    DiscretizeConst(u64, u64), // range.to_bits(), buckets
    /// `output[0] = lut_sample(f64 input, lut_ptr, lut_len)`  → f64 bits  (extern call)
    LutSampleConst(u64, u64), // lut_ptr as u64, lut_len
    /// `output[0] = weighted_pick(input, values_ptr, biases_ptr, primaries_ptr, aliases_ptr, n)`
    WeightedPickConst(u64, u64, u64, u64, u64), // values_ptr, biases_ptr, primaries_ptr, aliases_ptr, n

    /// Unary f64 math function via extern call. The u8 identifies which function.
    /// 0=sin 1=cos 2=tan 3=asin 4=acos 5=atan 6=sqrt 7=abs 8=ln 9=exp
    /// 10=floor_base10 11=ceiling_base10 12=closest_base10
    /// 13=floor_decade 14=ceiling_decade 15=closest_decade
    /// 16=floor_binomial 17=ceiling_binomial 18=closest_binomial
    /// 19=floor_fibonacci 20=ceiling_fibonacci 21=closest_fibonacci
    /// The round-number selectors (10 and up) answer `None` for an input
    /// that is not a positive finite number; their helpers return NaN
    /// for it, which no selector answers for a value.
    MathUnary(u8),
    /// Binary f64 math function via extern call.
    /// 0=atan2 1=pow 2=round_nearest 3=round_floor 4=round_ceiling
    MathBinary(u8),

    // --- Two-wire u64 integer ops ---
    /// output = `input[0]` + `input[1]`  (wrapping)
    U64Add2,
    /// output = `input[0]` - `input[1]`  (wrapping)
    U64Sub2,
    /// output = `input[0]` * `input[1]`  (wrapping)
    U64Mul2,
    /// output = `input[0]` / `input[1]`; `None` if the divisor is 0
    U64Div2,
    /// output = `input[0]` % `input[1]`; `None` if the divisor is 0
    U64Mod2,
    /// output = `input[0]` & `input[1]`
    U64And,
    /// output = `input[0]` | `input[1]`
    U64Or,
    /// output = `input[0]` ^ `input[1]`
    U64Xor,
    /// output = `input[0]` << `input[1]`
    U64Shl,
    /// output = `input[0]` >> `input[1]`  (logical)
    U64Shr,
    /// output = !`input[0]`  (unary bitwise NOT)
    U64Not,
    /// output = `input[0]` / `input[1]` over the signed words (`sdiv`);
    /// `None` if the divisor is 0, or the dividend `i64::MIN` and the
    /// divisor `-1`
    I64Div2,
    /// output = `input[0]` % `input[1]` over the signed words (`srem`);
    /// `None` where [`JitOp::I64Div2`] is
    I64Mod2,
    /// output = `input[0]` >> `input[1]` over a signed word  (arithmetic)
    I64Shr,
    /// output = -`input[0]` over a signed word  (wrapping)
    I64Neg,
    /// output = `input[0]` ^ 1: the logical negation of a `bool`, whose
    /// word is `0` or `1`
    BoolNot,

    // --- Inline binary f64 arithmetic (no extern call) ---
    /// output = input as f64 (integer to float conversion, not bit reinterpret)
    ToF64,

    /// output = f64(a) + f64(b)
    F64Add,
    /// output = f64(a) - f64(b)
    F64Sub,
    /// output = -f64(a): the sign bit flipped (`fneg`), so `-0.0` of
    /// `0.0` and a NaN's sign flipped
    F64Neg,
    /// output = f64(a) * f64(b)
    F64Mul,
    /// output = f64(a) / f64(b) (0 if b==0)
    F64Div,
    /// output = f64(a) % f64(b) (0 if b==0), through `jit_f64_mod`
    F64Mod,

    /// A call of the node's own slot kit from native code
    /// (compiled_handles.md §6): the inputs are gathered into the
    /// frame, `jit_slot_call` runs the kit's closure over them and the
    /// state's scratch entries at `scratch_base`, and the outputs are
    /// scattered back. Every node with a kit lowers this way, so a
    /// reference pair rides through a segment or a cone as it rides
    /// through a closure step.
    SlotCall {
        /// The kit, shared by every kernel compiled from the program
        /// and kept alive by the code that calls it.
        kit: SlotKitRef,
        /// Index of the kit's first scratch entry in the state's
        /// scratch, assigned by the builder that lays the state out.
        scratch_base: usize,
    },

    /// A conversion adapter lowered by its port types (engines.md
    /// §7.1). Where the native instruction provably equals the node's
    /// rule it runs inline: always for a total conversion, and inside a
    /// conservative domain for a checked one (a narrowing, a float to
    /// an integer). Outside that domain the step is a call of the
    /// node's own kit, so the node alone decides what it returns or how
    /// it fails. See `conversion_op` and `emit_conversion`.
    Convert {
        /// The source type.
        from: crate::ast::PortType,
        /// The target type.
        to: crate::ast::PortType,
        /// The node's kit, the path outside the inline domain.
        kit: SlotKitRef,
        /// As for [`JitOp::SlotCall`].
        scratch_base: usize,
    },

    // --- Named lowerings that write a string into the step's own
    // entry (compiled_handles.md §6): no intermediate `String`, no
    // frame, the pair published by the helper. Each owns one `Str`
    // scratch entry at `scratch_base`.
    /// `output = decimal digits of input[0] as a u64`
    U64ToStr {
        /// The step's string entry in the state's scratch.
        scratch_base: usize,
    },
    /// `output = decimal digits of input[0] as an i64`
    I64ToStr {
        /// The step's string entry in the state's scratch.
        scratch_base: usize,
    },
    /// `output = Display form of input[0] as an f64`
    F64ToStr {
        /// The step's string entry in the state's scratch.
        scratch_base: usize,
    },
    /// `output = the concatenation of every input pair's bytes`, for
    /// a `str_concat` whose wires are all strings.
    StrConcat {
        /// The step's string entry in the state's scratch.
        scratch_base: usize,
    },
    /// `output = compact serialization of the JSON value input[0..2] names`
    JsonToStr {
        /// The step's string entry in the state's scratch.
        scratch_base: usize,
    },

    // --- The vector and register groups (compiled_handles.md §6) ---
    /// `output = a vec_f32 written into the step's own `F32` entry`
    /// by the producer's body over the input words.
    VecProduce {
        /// Which producer.
        kind: VecProducer,
        /// The step's `F32` entry in the state's scratch.
        scratch_base: usize,
    },
    /// `output[0] = f64 bits of the reduction over the input words`
    VecReduce(VecReducer),
    /// `output[0] = lane input[2] of the register word input[0..2]`,
    /// bounds-checked by the helper.
    RegLane(RegLaneRead),
    /// `output[0..2] = the producer's word over the input words`
    RegProduce(RegProducer),
    /// `output[0] = ((a0*b0 + a1*b1) + (a2*b2 + a3*b3)) as f64`, the
    /// fixed tree of `reg_dot_f32`, over f32x4 words: one `fmul`,
    /// four lane extracts, three adds, one promotion.
    RegDotF32,
    /// `output[0..2] = byte permutation of input[0..2]` by a baked
    /// 16-entry mask, one `shuffle`.
    RegShuffleConst([u8; 16]),

    /// Parameter predicate: pass `input[0]` through to `output[0]`;
    /// if `input[0]` == 0, call `jit_is_positive_fail` (panics)
    /// with the configured predicate name — (ptr, len) into the
    /// node's meta const, (0, 0) for the default. Message parity
    /// with the interpreter's `assert_positive({name}): …` is asserted
    /// by the failure parity suite.
    IsPositiveCheck {
        /// Address of the predicate's name, or 0 for the default.
        name_ptr: u64,
        /// Its length in bytes.
        name_len: u64,
    },
    /// Parameter predicate: pass `input[0]` through to `output[0]`;
    /// if `input[0]` < lo or `input[0]` > hi, call
    /// `jit_in_range_fail` (panics). Stored as (lo, hi).
    InRangeCheck(u64, u64),
    /// Parameter predicate: pass `input[0]` through to `output[0]`;
    /// if `input[0]` is not in the allow-list, call
    /// `jit_is_one_of_fail` (panics) with the allow-list contents
    /// — (ptr, len) into the node's meta VecU64 const, (0, 0)
    /// when unavailable. Message parity with the interpreter's
    /// `assert_one_of: … not in allowed set […]` is asserted by the
    /// failure parity suite. Inline comparisons use the baked vector.
    IsOneOfCheck {
        /// The allow-list, baked into the comparisons.
        allowed: Vec<u64>,
        /// Address of the node's allow-list constant for the message, or 0.
        set_ptr: u64,
        /// Its length.
        set_len: u64,
    },

    // --- Register-plane ops (type_system_alignment.md §3, native tier of §7) ---
    // A register value occupies two consecutive u64 slots; the
    // codegen emits one unaligned 128-bit load/store per value
    // (buffer is only 8-aligned) and a single vector instruction.
    /// Element-wise register binop. (lane_ty index, arith index)
    /// — lanes: 0=i8x16 1=i16x8 2=i32x4 3=i64x2 4=f32x4 5=f64x2;
    /// arith: 0=add 1=sub 2=mul.
    RegBinOp(u8, u8),
    /// View retag / two-slot copy (`__reg_view_*`): one 128-bit
    /// load + store; the lane typing is static, so no instruction
    /// beyond the move.
    RegCopy,
    /// Broadcast a scalar wire into all lanes. Same lane index
    /// vocabulary as `RegBinOp`; float lanes read the f64 slot
    /// and demote as needed, integer lanes reduce from u64.
    RegSplat(u8),

    // --- Comparisons & selections ---
    /// Integer comparison: `output[0]` = if a `<cond>` b { 1 } else { 0 }
    U64Cmp(ir::condcodes::IntCC),
    /// Float comparison: `output[0]` = if a `<cond>` b { 1 } else { 0 }
    F64Cmp(ir::condcodes::FloatCC),
    /// Conditional select for u64: `output[0]` = if cond != 0 { a } else { b }
    SelectU64,
    /// Conditional select for f64: `output[0]` = if cond != 0 { a } else { b }
    SelectF64,

    // --- Type conversions & lattice adapters ---
    /// Signed integer to float: `output[0]` = (`input[0]` as i64 as f64).to_bits()
    I64ToF64,
    /// Truthiness boolean coercion: `output[0]` = if `input[0]` != 0 { 1 } else { 0 }
    ToBool,
    /// Constant u64: `output[0]` = val
    ConstU64(u64),
    /// Constant f64: `output[0]` = val_bits
    ConstF64(u64),

    // --- Interpolation & Hashing ---
    /// Hash range: `output[0]` = hash(`input[0]`) % max, for a nonzero `max`
    HashRangeConst(u64),
    /// Hash interval: `output[0]` = min + (hash(`input[0]`) / MAX) * (max - min)
    HashIntervalConst(u64, u64),
    /// Inverse lerp: `output[0]` = ((`input[0]` - a) / (b - a)).clamp(0, 1)
    InvLerpConst(u64, u64),
    /// Remap: `output[0]` = out_min + ((`input[0]` - in_min) / (in_max - in_min)) * (out_max - out_min)
    RemapConst(u64, u64, u64, u64),

    // --- Context & Datetime ---
    /// Epoch offset: `output[0]` = `input[0]`.wrapping_add(base)
    EpochOffsetConst(u64),
    /// Epoch scale: `output[0]` = `input[0]`.wrapping_mul(factor)
    EpochScaleConst(u64),
    /// OS thread ID
    ThreadId,
    /// Wall clock millis
    CurrentEpochMillis,

    // --- Coherent Noise ---
    /// `output[0] = jit_perlin_1d(input[0], perm, freq)`: (permutation table address, frequency bits).
    Perlin1dConst(u64, u64),
    /// `jit_perlin_2d` over two inputs: (permutation table address, frequency bits).
    Perlin2dConst(u64, u64),
    /// `jit_simplex_2d` over two inputs: (permutation table address, frequency bits).
    Simplex2dConst(u64, u64),
    /// `jit_fractal_noise_1d`: (permutation table address, frequency bits, octaves).
    FractalNoise1dConst(u64, u64, u64),
    /// `jit_fractal_noise_2d` over two inputs: (permutation table address, frequency bits, octaves).
    FractalNoise2dConst(u64, u64, u64),

    // --- Variadics & wire arithmetic ---
    /// Variadic sum across all inputs
    VariadicSum,
    /// Variadic product across all inputs
    VariadicProduct,
    /// Variadic f64 sum, left to right from the first input (`0.0` for
    /// none)
    VariadicSumF64,
    /// Variadic f64 product, left to right from the first input (`1.0`
    /// for none)
    VariadicProductF64,
    /// Variadic minimum across all inputs (unsigned)
    VariadicMin,
    /// Variadic maximum across all inputs (unsigned)
    VariadicMax,
    /// Variadic minimum across all inputs (signed words)
    VariadicMinI64,
    /// Variadic maximum across all inputs (signed words)
    VariadicMaxI64,
    /// Variadic minimum across all inputs (f64, `fmin`: NaN-propagating,
    /// `-0.0` below `0.0`)
    VariadicMinF64,
    /// Variadic maximum across all inputs (f64, `fmax`: NaN-propagating,
    /// `0.0` above `-0.0`)
    VariadicMaxF64,
    /// Checked unsigned addition: `output[0]` = a.checked_add(b); `None` past `u64::MAX`
    CheckedAdd,
    /// Checked unsigned subtraction: `output[0]` = a.checked_sub(b); `None` below zero
    CheckedSub,
    /// Checked unsigned multiplication: `output[0]` = a.checked_mul(b); `None` past `u64::MAX`
    CheckedMul,
    /// Smallest multiple of `m` >= `v`: `v.div_ceil(m) * m`; `None` for
    /// `m == 0` and for a multiple past `u64::MAX`
    CeilToMultiple,
    /// Multiples at least: `output[0]` = v.div_ceil(m); `None` for `m == 0`
    MultiplesAtLeast,

    // --- Probability & permutations ---
    /// Fair coin flip: `output[0]` = `input[0]` & 1
    FairCoin,
    /// Float blend with constant mix: `output[0]` = (fa * (1 - mix) + fb * mix).round() as u64
    BlendConst(u64),
    /// LFSR advance step with constant feedback polynomial:
    /// `output[0] = (input[0] >> 1) ^ (if input[0] & 1 != 0 { feedback } else { 0 })`
    LfsrStepConst(u64),
    /// PCG random with constant seed and stream: (seed, stream)
    PcgConst(u64, u64),
    /// PCG random with wire stream and constant seed: (seed)
    PcgStreamConst(u64),
    /// Cycle walk over the state the node derived from its constants:
    /// (range, the width of a Feistel half, the round keys), its
    /// `jit_constants` in order.
    CycleWalkConst(u64, u64, [u64; crate::numeric::pcg::FEISTEL_ROUNDS]),
    /// Unfair coin with constant probability: (p_bits)
    UnfairCoinConst(u64),
    /// `coin_flip`: the input compared unsigned against a threshold the
    /// node computed from its probability at construction; no hash.
    CoinFlipConst(u64),
    /// Chance with constant probability: (p_bits)
    ChanceConst(u64),
    /// N-of-M selection with constant n and m: (n, m)
    NOfConst(u64, u64),

    /// Fallback: no native lowering; the node runs as a closure step
    /// on the hybrid kernel and stays interpreted otherwise.
    Fallback,
}

// ── Node classification ────────────────────────────────────

/// Whether `op`'s emission can read each of its constants from a slot
/// in place of the immediate it bakes: the lowerings that embed a
/// constant as data (a size, a polynomial, a bound, a table's pointer
/// and length, round keys, a scale factor), which a node's late state
/// constants take ([`JitOp::Late`]), and `RegShuffleConst`, whose mask
/// an immediate `shuffle` encodes and a late one gives `swizzle` as a
/// vector of its two packed words, and `MixedRadixConst`, one radix
/// per slot (the program's output ports fix how many), whose last radix
/// may be 0 at run time.
pub fn late_slot_capable(op: &JitOp) -> bool {
    matches!(
        op,
        JitOp::AddConst(_)
            | JitOp::MixedRadixConst(_)
            | JitOp::MulConst(_)
            | JitOp::DivConst(_)
            | JitOp::ModConst(_)
            | JitOp::ClampConst(..)
            | JitOp::ClampI64Const(..)
            | JitOp::CoinFlipConst(_)
            | JitOp::UnfairCoinConst(_)
            | JitOp::ChanceConst(_)
            | JitOp::ShuffleConst(..)
            | JitOp::ClampF64Const(..)
            | JitOp::LerpConst(..)
            | JitOp::ScaleRangeConst(..)
            | JitOp::QuantizeConst(_)
            | JitOp::LutSampleConst(..)
            | JitOp::DiscretizeConst(..)
            | JitOp::WeightedPickConst(..)
            | JitOp::InRangeCheck(..)
            | JitOp::ConstU64(_)
            | JitOp::ConstF64(_)
            | JitOp::HashRangeConst(_)
            | JitOp::HashIntervalConst(..)
            | JitOp::InvLerpConst(..)
            | JitOp::RemapConst(..)
            | JitOp::EpochOffsetConst(_)
            | JitOp::EpochScaleConst(_)
            | JitOp::Perlin1dConst(..)
            | JitOp::Perlin2dConst(..)
            | JitOp::Simplex2dConst(..)
            | JitOp::FractalNoise1dConst(..)
            | JitOp::FractalNoise2dConst(..)
            | JitOp::CycleWalkConst(..)
            | JitOp::BlendConst(_)
            | JitOp::LfsrStepConst(_)
            | JitOp::PcgConst(..)
            | JitOp::PcgStreamConst(_)
            | JitOp::NOfConst(..)
            | JitOp::RegShuffleConst(_)
    )
}

/// Whether `node`, built from placeholders for state constants that
/// arrive at initialization, lowers to native code that reads its
/// constants from slots ([`late_slot_capable`]).
pub fn late_slot_form(node: &dyn PolydatNode) -> bool {
    late_slot_capable(&classify_node(node))
}

/// Where a step's constants come from: the immediates its `JitOp`
/// holds, or, for a [`JitOp::Late`] step, the slots of its inputs from
/// `base` on.
#[derive(Clone, Copy)]
struct Operands<'a> {
    late: Option<(&'a [usize], usize)>,
    buffer: ir::Value,
}

impl Operands<'_> {
    /// Constant `k` as a word: its slot, or the immediate `v`.
    fn int(self, builder: &mut FunctionBuilder, k: usize, v: u64) -> ir::Value {
        match self.late {
            Some((slots, base)) => load_slot(builder, self.buffer, slots[base + k]),
            None => builder.ins().iconst(types::I64, v as i64),
        }
    }

    /// Constant `k` as an `f64`: its slot, or the immediate of `bits`.
    fn float(self, builder: &mut FunctionBuilder, k: usize, bits: u64) -> ir::Value {
        match self.late {
            Some((slots, base)) => load_slot_f64(builder, self.buffer, slots[base + k]),
            None => builder.ins().f64const(f64::from_bits(bits)),
        }
    }

    fn is_late(self) -> bool {
        self.late.is_some()
    }
}

/// Classify a Polydat node into a JIT-able operation.
///
/// Uses `jit_constants()` to extract assembly-time constants
/// directly from the node — no probing hacks needed.
pub fn classify_node(node: &dyn PolydatNode) -> JitOp {
    // A node whose state constants arrive at initialization: the
    // lowering its placeholder-built node takes, with every constant
    // read from the slot of the `const` the kernel captured it in. A
    // lowering that cannot read its constants so leaves the node to
    // its closure. Never classified by its name alone.
    if let Some((template, base)) = node.late_template() {
        let carried = node.meta().wire_inputs().len().saturating_sub(base);
        let op = classify_node(template);
        return if carried > 0 && carried == template.jit_constants().len() && late_slot_capable(&op)
        {
            JitOp::Late {
                op: Box::new(op),
                count: carried,
            }
        } else {
            JitOp::Fallback
        };
    }
    if let Some(op) = conversion_op(node) {
        return op;
    }
    let name = node.meta().name.as_str();
    let consts = node.jit_constants();

    match name {
        "identity" => JitOp::Identity,
        "hash" | "splitmix64" | "scatter" => JitOp::SplitMix64,
        "fair_coin" => JitOp::FairCoin,
        "unfair_coin" => {
            if let Some(&p) = consts.first() {
                JitOp::UnfairCoinConst(p)
            } else {
                JitOp::Fallback
            }
        }
        "chance" => {
            if let Some(&p) = consts.first() {
                JitOp::ChanceConst(p)
            } else {
                JitOp::Fallback
            }
        }
        "xxhash3" => JitOp::Hash,
        "hash_range" => {
            // A `max` of 0 is refused when a program is built; a node a
            // host builds with one fails in its body, as it does here.
            match consts.first() {
                Some(&c) if c != 0 => JitOp::HashRangeConst(c),
                _ => JitOp::Fallback,
            }
        }
        "hash_interval" => {
            if consts.len() >= 2 {
                JitOp::HashIntervalConst(consts[0], consts[1])
            } else {
                JitOp::Fallback
            }
        }
        "add" => {
            if let Some(&c) = consts.first() {
                JitOp::AddConst(c)
            } else {
                JitOp::Fallback
            }
        }
        "mul" => {
            if let Some(&c) = consts.first() {
                JitOp::MulConst(c)
            } else {
                JitOp::Fallback
            }
        }
        "div" => {
            if let Some(&c) = consts.first() {
                JitOp::DivConst(c)
            } else {
                JitOp::Fallback
            }
        }
        "mod" => {
            if let Some(&c) = consts.first() {
                JitOp::ModConst(c)
            } else {
                JitOp::Fallback
            }
        }
        "clamp_u64" => {
            // `Ord::clamp` panics on an inverted range, and `umax`
            // followed by `umin` quietly answers `max` instead. The
            // bounds are constants, so the disagreement is decidable
            // here: an inverted pair is not lowered, and the body says
            // what it says on every other engine.
            if consts.len() >= 2 && consts[0] <= consts[1] {
                JitOp::ClampConst(consts[0], consts[1])
            } else {
                JitOp::Fallback
            }
        }
        "clamp_i64" => {
            // The node holds its bounds as `i64`s, which its build has
            // checked are in order; the pair is guarded here as for
            // `clamp_u64`, read as signed words.
            if consts.len() >= 2 && (consts[0] as i64) <= (consts[1] as i64) {
                JitOp::ClampI64Const(consts[0], consts[1])
            } else {
                JitOp::Fallback
            }
        }
        "abs_i64" => JitOp::AbsI64,
        "interleave" => JitOp::Interleave,
        "mixed_radix" => {
            if consts.is_empty() {
                JitOp::Fallback
            } else {
                JitOp::MixedRadixConst(consts)
            }
        }
        "shuffle" => {
            if consts.len() >= 3 {
                JitOp::ShuffleConst(consts[0], consts[1], consts[2])
            } else {
                JitOp::Fallback
            }
        }
        // f64 ops
        "unit_interval" => JitOp::UnitInterval,
        "floor_u64" => JitOp::FloorToU64,
        "ceil_u64" => JitOp::CeilToU64,
        "clamp_f64" => {
            // `f64::clamp` panics when `min <= max` does not hold (an
            // inverted pair, or a NaN bound), and the two selects of
            // `clamp_ir` quietly answer a bound instead. As for
            // `clamp`, such a pair is not lowered, and the body says
            // what it says on every other engine.
            if consts.len() >= 2 && f64::from_bits(consts[0]) <= f64::from_bits(consts[1]) {
                JitOp::ClampF64Const(consts[0], consts[1])
            } else {
                JitOp::Fallback
            }
        }
        "lerp" => {
            if consts.len() >= 2 {
                JitOp::LerpConst(consts[0], consts[1])
            } else {
                JitOp::Fallback
            }
        }
        "scale_range" => {
            if consts.len() >= 2 {
                JitOp::ScaleRangeConst(consts[0], consts[1])
            } else {
                JitOp::Fallback
            }
        }
        "quantize" => {
            if let Some(&c) = consts.first() {
                JitOp::QuantizeConst(c)
            } else {
                JitOp::Fallback
            }
        }
        "discretize" => {
            if consts.len() >= 2 {
                JitOp::DiscretizeConst(consts[0], consts[1])
            } else {
                JitOp::Fallback
            }
        }
        "lut_sample" | "dist_normal" | "icd_normal" | "dist_exponential" | "icd_exponential"
        | "dist_uniform" | "dist_pareto" | "dist_zipf" | "dist_empirical" => {
            if consts.len() >= 2 {
                JitOp::LutSampleConst(consts[0], consts[1])
            } else {
                JitOp::Fallback
            }
        }
        // Math functions
        "sin" => JitOp::MathUnary(0),
        "cos" => JitOp::MathUnary(1),
        "tan" => JitOp::MathUnary(2),
        "asin" => JitOp::MathUnary(3),
        "acos" => JitOp::MathUnary(4),
        "atan" => JitOp::MathUnary(5),
        "sqrt" => JitOp::MathUnary(6),
        "abs_f64" => JitOp::MathUnary(7),
        "ln" => JitOp::MathUnary(8),
        "exp" => JitOp::MathUnary(9),
        "floor_base10" => JitOp::MathUnary(10),
        "ceiling_base10" => JitOp::MathUnary(11),
        "closest_base10" => JitOp::MathUnary(12),
        "floor_decade" => JitOp::MathUnary(13),
        "ceiling_decade" => JitOp::MathUnary(14),
        "closest_decade" => JitOp::MathUnary(15),
        "floor_binomial" => JitOp::MathUnary(16),
        "ceiling_binomial" => JitOp::MathUnary(17),
        "closest_binomial" => JitOp::MathUnary(18),
        "floor_fibonacci" => JitOp::MathUnary(19),
        "ceiling_fibonacci" => JitOp::MathUnary(20),
        "closest_fibonacci" => JitOp::MathUnary(21),
        "atan2" => JitOp::MathBinary(0),
        "pow" => JitOp::MathBinary(1),
        "round_nearest" => JitOp::MathBinary(2),
        "round_floor" => JitOp::MathBinary(3),
        "round_ceiling" => JitOp::MathBinary(4),
        "to_f64" => JitOp::ToF64,
        // Two-wire u64 ops (no constants)
        "u64_add" => JitOp::U64Add2,
        "u64_sub" => JitOp::U64Sub2,
        "u64_mul" => JitOp::U64Mul2,
        "u64_div" => JitOp::U64Div2,
        "u64_mod" => JitOp::U64Mod2,
        "u64_and" => JitOp::U64And,
        "u64_or" => JitOp::U64Or,
        "u64_xor" => JitOp::U64Xor,
        "u64_shl" => JitOp::U64Shl,
        "u64_shr" => JitOp::U64Shr,
        // An `i64` is carried as its two's complement word, whose NOT
        // is the word's.
        "u64_not" | "i64_not" => JitOp::U64Not,
        // On two's complement words the wrapping sum, difference and
        // product, the bitwise operations and the left shift are the
        // unsigned instructions; the quotient, the remainder and the
        // right shift have signed ones of their own.
        "i64_add" => JitOp::U64Add2,
        "i64_sub" => JitOp::U64Sub2,
        "i64_mul" => JitOp::U64Mul2,
        "i64_div" => JitOp::I64Div2,
        "i64_mod" => JitOp::I64Mod2,
        "i64_and" => JitOp::U64And,
        "i64_or" => JitOp::U64Or,
        "i64_xor" => JitOp::U64Xor,
        "i64_shl" => JitOp::U64Shl,
        "i64_shr" => JitOp::I64Shr,
        "i64_neg" => JitOp::I64Neg,
        // The logic over `bool`s: on the words `0` and `1` each is the
        // integer instruction of the same name.
        "bool_and" => JitOp::U64And,
        "bool_or" => JitOp::U64Or,
        "bool_xor" => JitOp::U64Xor,
        "bool_eq" => JitOp::U64Cmp(ir::condcodes::IntCC::Equal),
        "bool_not" => JitOp::BoolNot,

        // ── Register plane (type_system_alignment.md §3, native tier of §7) ──
        "reg_add_i8" => JitOp::RegBinOp(0, 0),
        "reg_sub_i8" => JitOp::RegBinOp(0, 1),
        // `imul.i8x16` has no cranelift lowering (x86 has no
        // byte-lane multiply short of AVX-512; cranelift 0.116
        // rejects it in ISLE); `classify_node_typed` lowers
        // `reg_mul_i8` through its helper.
        // The mask, packed eight entries to a word (the node's
        // `jit_constants`): byte `i % 8` of word `i / 8` is entry `i`.
        "reg_shuffle_bytes" => {
            let mut mask = [0u8; 16];
            for (i, m) in mask.iter_mut().enumerate() {
                *m = consts
                    .get(i / 8)
                    .map_or(u8::MAX, |w| (w >> (8 * (i % 8))) as u8);
            }
            if consts.len() == 2 && mask.iter().all(|&m| m < 16) {
                JitOp::RegShuffleConst(mask)
            } else {
                JitOp::Fallback
            }
        }
        "reg_add_i16" => JitOp::RegBinOp(1, 0),
        "reg_sub_i16" => JitOp::RegBinOp(1, 1),
        "reg_mul_i16" => JitOp::RegBinOp(1, 2),
        "reg_add_i32" => JitOp::RegBinOp(2, 0),
        "reg_sub_i32" => JitOp::RegBinOp(2, 1),
        "reg_mul_i32" => JitOp::RegBinOp(2, 2),
        "reg_add_i64" => JitOp::RegBinOp(3, 0),
        "reg_sub_i64" => JitOp::RegBinOp(3, 1),
        "reg_mul_i64" => JitOp::RegBinOp(3, 2),
        "reg_add_f32" => JitOp::RegBinOp(4, 0),
        "reg_sub_f32" => JitOp::RegBinOp(4, 1),
        "reg_mul_f32" => JitOp::RegBinOp(4, 2),
        "reg_add_f64" => JitOp::RegBinOp(5, 0),
        "reg_sub_f64" => JitOp::RegBinOp(5, 1),
        "reg_mul_f64" => JitOp::RegBinOp(5, 2),
        "__reg_view_raw" | "__reg_view_i8x16" | "__reg_view_i16x8" | "__reg_view_i32x4"
        | "__reg_view_i64x2" | "__reg_view_f16x8" | "__reg_view_f32x4" | "__reg_view_f64x2" => {
            JitOp::RegCopy
        }
        "reg_splat_i8" => JitOp::RegSplat(0),
        "reg_splat_i16" => JitOp::RegSplat(1),
        "reg_splat_i32" => JitOp::RegSplat(2),
        "reg_splat_i64" => JitOp::RegSplat(3),
        "reg_splat_f32" => JitOp::RegSplat(4),
        "reg_splat_f64" => JitOp::RegSplat(5),

        "f64_add" => JitOp::F64Add,
        "f64_sub" => JitOp::F64Sub,
        "f64_neg" => JitOp::F64Neg,
        "f64_mul" => JitOp::F64Mul,
        "f64_div" => JitOp::F64Div,
        "f64_mod" => JitOp::F64Mod,

        // ── Comparisons & Selections ─────────────────────────────
        "u64_eq" => JitOp::U64Cmp(ir::condcodes::IntCC::Equal),
        "u64_ne" => JitOp::U64Cmp(ir::condcodes::IntCC::NotEqual),
        "u64_lt" => JitOp::U64Cmp(ir::condcodes::IntCC::UnsignedLessThan),
        "u64_le" => JitOp::U64Cmp(ir::condcodes::IntCC::UnsignedLessThanOrEqual),
        "u64_gt" => JitOp::U64Cmp(ir::condcodes::IntCC::UnsignedGreaterThan),
        "u64_ge" => JitOp::U64Cmp(ir::condcodes::IntCC::UnsignedGreaterThanOrEqual),
        "i64_eq" => JitOp::U64Cmp(ir::condcodes::IntCC::Equal),
        "i64_ne" => JitOp::U64Cmp(ir::condcodes::IntCC::NotEqual),
        "i64_lt" => JitOp::U64Cmp(ir::condcodes::IntCC::SignedLessThan),
        "i64_le" => JitOp::U64Cmp(ir::condcodes::IntCC::SignedLessThanOrEqual),
        "i64_gt" => JitOp::U64Cmp(ir::condcodes::IntCC::SignedGreaterThan),
        "i64_ge" => JitOp::U64Cmp(ir::condcodes::IntCC::SignedGreaterThanOrEqual),
        "f64_eq" => JitOp::F64Cmp(ir::condcodes::FloatCC::Equal),
        "f64_ne" => JitOp::F64Cmp(ir::condcodes::FloatCC::NotEqual),
        "f64_lt" => JitOp::F64Cmp(ir::condcodes::FloatCC::LessThan),
        "f64_le" => JitOp::F64Cmp(ir::condcodes::FloatCC::LessThanOrEqual),
        "f64_gt" => JitOp::F64Cmp(ir::condcodes::FloatCC::GreaterThan),
        "f64_ge" => JitOp::F64Cmp(ir::condcodes::FloatCC::GreaterThanOrEqual),
        // A `bool` condition is the word `0` or `1`, so both forms of
        // each select test it against zero alike, and a `bool` or an
        // `i64` branch is a word as a `u64` one is.
        "select_u64_on_u64"
        | "select_u64_on_bool"
        | "select_i64_on_u64"
        | "select_i64_on_bool"
        | "select_bool_on_u64"
        | "select_bool_on_bool"
        | "select_on_u64"
        | "select_on_bool" => JitOp::SelectU64,
        "select_f64_on_u64" | "select_f64_on_bool" => JitOp::SelectF64,

        // ── Wire Arithmetic & Multiples ──────────────────────────
        // `u64_div` and `u64_mod` by another name: `None` for a zero
        // divisor, tested before the division.
        "div_wire" => JitOp::U64Div2,
        "mod_wire" => JitOp::U64Mod2,
        "ceil_to_multiple" => JitOp::CeilToMultiple,
        "multiples_at_least" => JitOp::MultiplesAtLeast,
        "checked_add" => JitOp::CheckedAdd,
        "checked_sub" => JitOp::CheckedSub,
        "checked_mul" => JitOp::CheckedMul,

        // ── Variadics ────────────────────────────────────────────
        // Two's complement: the wrapping `i64` sum and product are the
        // `u64` ones over the same words.
        "sum_u64" | "sum_i64" => JitOp::VariadicSum,
        "product_u64" | "product_i64" => JitOp::VariadicProduct,
        "sum_f64" => JitOp::VariadicSumF64,
        "product_f64" => JitOp::VariadicProductF64,
        "min_u64" => JitOp::VariadicMin,
        "max_u64" => JitOp::VariadicMax,
        "min_i64" => JitOp::VariadicMinI64,
        "max_i64" => JitOp::VariadicMaxI64,
        "min_f64" => JitOp::VariadicMinF64,
        "max_f64" => JitOp::VariadicMaxF64,

        // ── PRNG & Probability ───────────────────────────────────
        "blend" => {
            // No range guard here: `mix` carries a declared
            // `RangeF64` constraint, so the factory refuses an
            // out-of-range constant before a node exists to lower.
            if let Some(&c) = consts.first() {
                JitOp::BlendConst(c)
            } else {
                JitOp::Fallback
            }
        }
        "lfsr_step" => {
            if let Some(&fb) = consts.first() {
                JitOp::LfsrStepConst(fb)
            } else {
                JitOp::Fallback
            }
        }
        "pcg" => {
            if consts.len() >= 2 {
                JitOp::PcgConst(consts[0], consts[1])
            } else {
                JitOp::Fallback
            }
        }
        "pcg_stream" => {
            if let Some(&seed) = consts.first() {
                JitOp::PcgStreamConst(seed)
            } else {
                JitOp::Fallback
            }
        }
        "n_of" => {
            if consts.len() >= 2 {
                JitOp::NOfConst(consts[0], consts[1])
            } else {
                JitOp::Fallback
            }
        }

        "cycle_walk" => {
            if let [range, half_bits, keys @ ..] = consts.as_slice()
                && let Ok(keys) = <[u64; crate::numeric::pcg::FEISTEL_ROUNDS]>::try_from(keys)
            {
                JitOp::CycleWalkConst(*range, *half_bits, keys)
            } else {
                JitOp::Fallback
            }
        }
        "coin_flip" => {
            // The body is `input < threshold` over the raw input
            // (library/fixed.rs), not a hashed unit interval as
            // `unfair_coin` is; the node bakes its threshold as its
            // one constant.
            if let Some(&threshold) = consts.first() {
                JitOp::CoinFlipConst(threshold)
            } else {
                JitOp::Fallback
            }
        }
        // `default_or` without wire types: the typed classifier decides
        // (a copy of the value, since a compiled slot is never `None`).
        "default_or" => JitOp::Identity,
        // `has_value`, as the typed classifier lowers it: `true`.
        "has_value" => JitOp::ConstU64(1),
        "const_u64" | "const_bool" => {
            if let Some(&c) = consts.first() {
                JitOp::ConstU64(c)
            } else {
                JitOp::Fallback
            }
        }
        "const_f64" => {
            if let Some(&c) = consts.first() {
                JitOp::ConstF64(c)
            } else {
                JitOp::Fallback
            }
        }
        "inv_lerp" => {
            if consts.len() >= 2 {
                JitOp::InvLerpConst(consts[0], consts[1])
            } else {
                JitOp::Fallback
            }
        }
        "remap" => {
            if consts.len() >= 4 {
                JitOp::RemapConst(consts[0], consts[1], consts[2], consts[3])
            } else {
                JitOp::Fallback
            }
        }
        "epoch_offset" => {
            if let Some(&c) = consts.first() {
                JitOp::EpochOffsetConst(c)
            } else {
                JitOp::Fallback
            }
        }
        "epoch_scale" => {
            if let Some(&c) = consts.first() {
                JitOp::EpochScaleConst(c)
            } else {
                JitOp::Fallback
            }
        }
        "thread_id" => JitOp::ThreadId,
        "current_epoch_millis" => JitOp::CurrentEpochMillis,
        "perlin_1d" => {
            if consts.len() >= 2 {
                JitOp::Perlin1dConst(consts[0], consts[1])
            } else {
                JitOp::Fallback
            }
        }
        "perlin_2d" => {
            if consts.len() >= 2 {
                JitOp::Perlin2dConst(consts[0], consts[1])
            } else {
                JitOp::Fallback
            }
        }
        "simplex_2d" => {
            if consts.len() >= 2 {
                JitOp::Simplex2dConst(consts[0], consts[1])
            } else {
                JitOp::Fallback
            }
        }
        "fractal_noise_1d" => {
            if consts.len() >= 3 {
                JitOp::FractalNoise1dConst(consts[0], consts[1], consts[2])
            } else {
                JitOp::Fallback
            }
        }
        "fractal_noise_2d" => {
            if consts.len() >= 3 {
                JitOp::FractalNoise2dConst(consts[0], consts[1], consts[2])
            } else {
                JitOp::Fallback
            }
        }

        // The conversion adapters are not named here. `conversion_op`
        // recognizes one from the conversion table and its port types
        // and lowers it by those types (engines.md §7.1).
        "trunc_u64" => JitOp::F64ToU64,
        // `round_u64` rounds half away from zero before the saturating
        // conversion.
        "round_u64" => JitOp::RoundToU64,

        "weighted_pick" => {
            if consts.len() >= 5 {
                JitOp::WeightedPickConst(consts[0], consts[1], consts[2], consts[3], consts[4])
            } else {
                JitOp::Fallback
            }
        }

        // ── Parameter helpers (library_catalog.md) ─────────────
        // `assert_positive` / `assert_in_range` are JIT-lowered inline: one
        // comparison on the happy path, an extern call on the
        // fail path (which panics). The pass-through is a plain
        // store, no function call overhead on the typical cycle.
        "assert_positive" => {
            let name = node.meta().ins.iter().find_map(|slot| match slot {
                crate::ast::Slot::Const {
                    name,
                    value: crate::ast::ConstValue::Str(v),
                } if name == "name" => Some(v),
                _ => None,
            });
            match name {
                Some(v) => JitOp::IsPositiveCheck {
                    name_ptr: v.as_ptr() as u64,
                    name_len: v.len() as u64,
                },
                None => JitOp::IsPositiveCheck {
                    name_ptr: 0,
                    name_len: 0,
                },
            }
        }
        "assert_in_range" => {
            if consts.len() >= 2 {
                JitOp::InRangeCheck(consts[0], consts[1])
            } else {
                JitOp::Fallback
            }
        }
        "assert_one_of" => {
            if consts.is_empty() {
                JitOp::Fallback
            } else {
                let set = node.meta().ins.iter().find_map(|slot| match slot {
                    crate::ast::Slot::Const {
                        name,
                        value: crate::ast::ConstValue::VecU64(v),
                    } if name == "allowed" => Some(v),
                    _ => None,
                });
                let (set_ptr, set_len) = match set {
                    Some(v) => (v.as_ptr() as u64, v.len() as u64),
                    None => (0, 0),
                };
                JitOp::IsOneOfCheck {
                    allowed: consts,
                    set_ptr,
                    set_len,
                }
            }
        }
        // Every other node with a kit (`assert_defined`, `this_or`,
        // `assert_matches`, the context nodes) takes `JitOp::SlotCall` in
        // `classify_node_typed`; only a node with no kit stays
        // interpreted.
        _ => JitOp::Fallback,
    }
}

// ── Kernel constructors ────────────────────────────────────

/// Compile a set of JIT steps into a raw (no-provenance) native kernel.
///
/// Each step has: jit_op, input_slots (buffer indices), output_slots.
/// The generated function reads coords from the buffer, executes
/// all steps in order, and writes results to the buffer.
#[doc(hidden)]
pub fn compile_jit_raw(
    coord_count: usize,
    total_slots: usize,
    steps: Vec<(JitOp, Vec<usize>, Vec<usize>)>,
    output_map: HashMap<String, usize>,
    nodes: Vec<Box<dyn PolydatNode>>,
) -> Result<JitKernelRaw, String> {
    let alone = vec![false; steps.len()];
    let constant = vec![false; steps.len()];
    compile_jit_raw_with(
        coord_count,
        total_slots,
        steps,
        output_map,
        nodes,
        Vec::new(),
        crate::compile::externs::Externs::coordinates_only(coord_count),
        super::kernels::ScratchPlan::default(),
        Vec::new(),
        alone,
        constant,
        None,
    )
}

/// The fusion units of a pure-native program (compile::fusion_units):
/// steps joined where one reads another's output, a volatile step never
/// with a pure one, and a step marked `alone` (a side channel, or a
/// compile-constant step, which the build folds and no run runs) in a
/// unit of its own. A step never shares a unit with one that depends on other
/// externs of `unset_read`, the slots of the externs a host can leave
/// with no value, sorted: a pull is refused for an unset extern only
/// where its output depends on it. The steps' own order is the
/// preferred one. `constant` marks the compile-constant steps, which
/// a leaf may read and still join a unit over the inputs it shares
/// (`fusion_units::plan_units`).
fn pure_units(
    steps: &[(JitOp, Vec<usize>, Vec<usize>)],
    total_slots: usize,
    alone: &[bool],
    constant: &[bool],
    volatile: &[usize],
    unset_read: &[usize],
) -> crate::compile::fusion_units::UnitPlan {
    let mut producer = vec![usize::MAX; total_slots + 1];
    for (i, (_, _, outs)) in steps.iter().enumerate() {
        for &s in outs {
            if s < producer.len() {
                producer[s] = i;
            }
        }
    }
    let preds: Vec<Vec<usize>> = steps
        .iter()
        .map(|(_, ins, _)| {
            let mut p: Vec<usize> = ins
                .iter()
                .filter_map(|&s| producer.get(s).copied().filter(|&p| p != usize::MAX))
                .collect();
            p.sort_unstable();
            p.dedup();
            p
        })
        .collect();
    // A slot no step writes is a kernel input; its slot is its id.
    let inputs_read: Vec<Vec<usize>> = steps
        .iter()
        .map(|(_, ins, _)| {
            ins.iter()
                .copied()
                .filter(|&s| producer.get(s).is_some_and(|&p| p == usize::MAX))
                .collect()
        })
        .collect();
    let fusible: Vec<bool> = (0..steps.len())
        .map(|i| !alone.get(i).copied().unwrap_or(false))
        .collect();
    let mut class = vec![0u64; steps.len()];
    for &v in volatile {
        if v < class.len() {
            class[v] = 1;
        }
    }
    // A step apart (`SlotKitRef::apart`) is of a class of its own, so it
    // fuses with nothing.
    for (i, (op, _, _)) in steps.iter().enumerate() {
        if let JitOp::SlotCall { kit, .. } = op
            && kit.apart
        {
            class[i] = 2 + i as u64;
        }
    }
    let reads: Vec<Vec<usize>> = inputs_read
        .iter()
        .map(|ins| {
            ins.iter()
                .copied()
                .filter(|s| unset_read.binary_search(s).is_ok())
                .collect()
        })
        .collect();
    let class = crate::compile::fusion_units::refine_by_externs(&preds, &reads, &class);
    let rank: Vec<usize> = (0..steps.len()).collect();
    crate::compile::fusion_units::plan_units(
        &preds,
        &inputs_read,
        &fusible,
        &class,
        &rank,
        &|_| false,
        constant,
        &steps
            .iter()
            .map(|(op, _, _)| op.cannot_fail())
            .collect::<Vec<_>>(),
    )
}

/// Which steps are units of their own, and which are side channels a
/// run may run: a side channel (`alone`) and a compile-constant step
/// (`constant`) are each a unit of their own, and a constant side
/// channel, which the build folds and no run runs, is not among the
/// side channels a write dirties.
fn units_alone(alone: &[bool], constant: &[bool]) -> (Vec<bool>, Vec<bool>) {
    let is = |v: &[bool], i: usize| v.get(i).copied().unwrap_or(false);
    let n = alone.len().max(constant.len());
    (
        (0..n).map(|i| is(alone, i) || is(constant, i)).collect(),
        (0..n).map(|i| is(alone, i) && !is(constant, i)).collect(),
    )
}

/// The units of `plan` as the code holds them: a compile-constant
/// step's unit is empty. The build folds such a step and seeds its
/// slots (`JitCore::fold_constants`), and no run list holds its unit
/// (`ConePlan`), so its code would never run; left out, it neither
/// makes the code fallible nor ties a kit to it, and a read of a
/// constant output runs no catch it cannot need.
fn units_run(plan: &crate::compile::fusion_units::UnitPlan, constant: &[bool]) -> Vec<Vec<usize>> {
    plan.units
        .iter()
        .map(|members| {
            if members
                .iter()
                .all(|&s| constant.get(s).copied().unwrap_or(false))
            {
                Vec::new()
            } else {
                members.clone()
            }
        })
        .collect()
}

/// Per input slot, the units that read it, directly or not, from the
/// same per-step lists.
fn unit_dependents(
    input_dependents: Vec<Vec<usize>>,
    plan: &crate::compile::fusion_units::UnitPlan,
) -> Vec<Vec<usize>> {
    input_dependents
        .into_iter()
        .map(|steps| {
            let mut units: Vec<usize> = steps.iter().map(|&s| plan.unit_of[s]).collect();
            units.sort_unstable();
            units.dedup();
            units
        })
        .collect()
}

/// `compile_jit_raw` for a graph with extern inputs: their defaults
/// are written through into the buffer at build. `input_dependents` is
/// per input slot the steps that read it, directly or not; the raw
/// kernel keeps of it only what a write clears on this mode, the side
/// channels (`alone`). A step `constant` marks is compile-constant: it
/// is a unit of its own that no run list holds, since the build folds
/// it and seeds its slots (`JitCore::fold_constants`). With `rounds`,
/// the program also holds a rounds function ([`RoundsFunction`]) that
/// keeps in the buffer the outputs `rounds` reads, and, when every
/// accumulator member and element it names is an input a round writes,
/// a range loop over them ([`RangeLoop`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_jit_raw_with(
    coord_count: usize,
    total_slots: usize,
    steps: Vec<(JitOp, Vec<usize>, Vec<usize>)>,
    output_map: HashMap<String, usize>,
    nodes: Vec<Box<dyn PolydatNode>>,
    input_dependents: Vec<Vec<usize>>,
    externs: crate::compile::externs::Externs,
    scratch: super::kernels::ScratchPlan,
    volatile: Vec<usize>,
    alone: Vec<bool>,
    constant: Vec<bool>,
    rounds: Option<&crate::compile::assembly::RoundsSpec>,
) -> Result<JitKernelRaw, String> {
    // The dispatched entry, as push-pull has: raw differs in what a
    // write dirties (every unit, a new round) and not in how a pull runs.
    let (alone, side) = units_alone(&alone, &constant);
    let plan = pure_units(
        &steps,
        total_slots,
        &alone,
        &constant,
        &volatile,
        &externs.unset_read_slots(),
    );
    let emitted = units_run(&plan, &constant);
    // For a program run as rounds, a second function in the same
    // module: every step a run runs, in the run's order, straight, so a
    // round enters native code once and runs nothing else. Not for a
    // program with a kit that may answer `None`, which this tier fails
    // on from inside the kit: a dedicated operation's `None` leaves the
    // code, and the round that left is folded elsewhere.
    let merged: [Vec<usize>; 1] = [emitted.iter().flatten().copied().collect()];
    let kit_none = merged[0].iter().any(|&i| {
        let op = &steps[i].0;
        op.says_none() && !op.leaves_on_none()
    });
    let kept: Vec<usize> = rounds
        .map(|r| r.reads.as_slice())
        .unwrap_or_default()
        .iter()
        .filter_map(|(name, width)| Some((*output_map.get(name)?, *width)))
        .flat_map(|(slot, width)| slot..slot + width)
        .collect();
    let range = rounds.and_then(|r| range_loop_slots(r, &output_map, &externs));
    let mut functions: Vec<JitFunctionSpec> = vec![(&steps, Some(&emitted), None)];
    if rounds.is_some() && !kit_none {
        let rounds = RoundsFunction {
            kept: &kept,
            slots: total_slots,
            range: None,
        };
        functions.push((&steps, Some(&merged), Some(rounds)));
        if let Some((element, carry)) = &range {
            let looped = RoundsFunction {
                range: Some(RangeLoop {
                    element: *element,
                    carry,
                }),
                ..rounds
            };
            functions.push((&steps, Some(&merged), Some(looped)));
        }
    }
    let (entries, code) = compile_jit_module(&functions, Some(total_slots))?;
    let entry = entries[0].1;
    let rounds_entry = entries.get(1).map(|&(straight, _, _)| straight);
    let range_entry = entries
        .get(2)
        .zip(range)
        .map(|(&(looped, _, _), (element, carry))| {
            // SAFETY: the third function was declared with the range loop's
            // signature (`compile_jit_module`, `RangeLoop`).
            let looped: NativeRangeFn =
                unsafe { mem::transmute::<NativeFn, NativeRangeFn>(looped) };
            super::kernels::RangeEntry {
                looped,
                element,
                carry: carry.into(),
            }
        });
    let cones = super::kernels::ConePlan::new(
        &steps,
        total_slots,
        &plan,
        output_map.values().copied(),
        &constant,
    );
    let mut core = JitCore::new(
        total_slots,
        coord_count,
        output_map,
        code,
        nodes,
        scratch,
        volatile,
        entry,
        cones,
    );
    core.set_externs(externs);
    core.set_side_channels(&side, &unit_dependents(input_dependents, &plan));
    core.engine =
        crate::compile::select::Engine::PureNative(crate::compile::select::Provenance::Raw);
    core.rounds_entry = rounds_entry;
    core.range_entry = range_entry;
    Ok(JitKernelRaw { core })
}

/// The slots of a range loop over `rounds` ([`RangeLoop`]): the
/// element's input slot, when the body reads it, and per accumulator
/// member the body reads, its output slot and its input slot. `None`
/// when the fold has no one element, or an element or member the body
/// reads is not an input a round writes, or a member's output is not
/// one slot: the plan the fold makes on the kernel would differ, and
/// its rounds run without the loop.
#[allow(clippy::type_complexity)]
fn range_loop_slots(
    rounds: &crate::compile::assembly::RoundsSpec,
    output_map: &HashMap<String, usize>,
    externs: &crate::compile::externs::Externs,
) -> Option<(Option<usize>, Vec<(usize, usize)>)> {
    let round_input = |name: &str| -> Option<Option<usize>> {
        match externs.input_names().iter().position(|n| n == name) {
            None => Some(None),
            Some(index) => externs.round_slot(index).map(|(slot, _)| Some(slot)),
        }
    };
    let element = round_input(rounds.element.as_deref()?)?;
    let mut carry = Vec::with_capacity(rounds.carry.len());
    for (output, input) in &rounds.carry {
        if let Some(to) = round_input(input)? {
            carry.push((*output_map.get(output)?, to));
        }
    }
    Some((element, carry))
}

/// A compiled segment for an engine that owns its own buffer: the
/// entry point and the module that keeps it alive (interpreter cones,
/// hybrid JIT segments).
pub(crate) type JitSegmentCode = (NativeFn, super::kernels::JitCode);

/// An entry with no kernel wrapper: a cone node or a hybrid segment
/// owns the function pointer and code, and the state evaluating it
/// provides the buffer and the scratch.
pub(crate) fn compile_jit_entry(
    steps: &[(JitOp, Vec<usize>, Vec<usize>)],
    tracker: Option<usize>,
) -> Result<JitSegmentCode, String> {
    let (raw_fn, _, code) = compile_jit_impl(steps, None, tracker)?;
    Ok((raw_fn, code))
}

/// Compile a set of JIT steps into a push+pull (full optimization)
/// native kernel. `alone` and `constant` are as for
/// [`compile_jit_raw_with`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_jit_push_pull(
    coord_count: usize,
    total_slots: usize,
    steps: Vec<(JitOp, Vec<usize>, Vec<usize>)>,
    output_map: HashMap<String, usize>,
    nodes: Vec<Box<dyn PolydatNode>>,
    input_dependents: Vec<Vec<usize>>,
    externs: crate::compile::externs::Externs,
    scratch: super::kernels::ScratchPlan,
    volatile: Vec<usize>,
    alone: Vec<bool>,
    constant: Vec<bool>,
) -> Result<JitKernelPushPull, String> {
    let buffer_len = total_slots;
    let (alone, side) = units_alone(&alone, &constant);
    let plan = pure_units(
        &steps,
        total_slots,
        &alone,
        &constant,
        &volatile,
        &externs.unset_read_slots(),
    );
    let emitted = units_run(&plan, &constant);
    let (_, entry, code) = compile_jit_impl(&steps, Some(&emitted), Some(total_slots))?;
    let step_outs: Vec<&[usize]> = steps.iter().map(|(_, _, o)| o.as_slice()).collect();
    let slot_provenance =
        crate::compile::slot_provenance(coord_count, buffer_len, &step_outs, &input_dependents);
    let cones = super::kernels::ConePlan::new(
        &steps,
        total_slots,
        &plan,
        output_map.values().copied(),
        &constant,
    );
    let input_dependents = unit_dependents(input_dependents, &plan);
    let mut core = JitCore::new(
        total_slots,
        coord_count,
        output_map,
        code,
        nodes,
        scratch,
        volatile,
        entry,
        cones,
    );
    core.set_externs(externs);
    // Push-pull dirties a side channel through `input_dependents`, as
    // it does every unit, so the core keeps no second list.
    core.set_side_channels(&side, &[]);
    Ok(JitKernelPushPull {
        core,
        input_dependents,
        slot_provenance,
        // Nothing has run: the first guarded read runs its cone.
        changed_mask: crate::kernel::ProvMask::empty(),
        force_run: true,
    })
}

// ── Core Cranelift IR generation ───────────────────────────

/// A native entry point over a state's slot buffer and scratch. It
/// returns `0` when it ran every step, and when a step whose kit may
/// answer `None` for present inputs did ([`JitOp::says_none`]), the
/// step's position plus one: the code leaves there, with the steps
/// before it run and the rest not, for the caller to finish over typed
/// values (engines.md §3.3).
pub type NativeFn = unsafe fn(*const u64, *mut u64, *mut crate::ast::ScratchBuf) -> u64;
/// The dispatched variant: after the scratch, a list of unit indices
/// and its length. The code runs those units, each one block of its
/// steps, in the list's order, and nothing else.
pub type NativeDispatchFn =
    unsafe fn(*const u64, *mut u64, *mut crate::ast::ScratchBuf, *const u32, u64, *mut u8);
/// The dispatched variant of code that may leave at a dedicated
/// operation's `None` ([`JitOp::leaves_on_none`]): as
/// [`NativeDispatchFn`], returning `0` when it ran every unit of the
/// list, and the step's position plus one when it left there.
pub type NativeDispatchLeavingFn =
    unsafe fn(*const u64, *mut u64, *mut crate::ast::ScratchBuf, *const u32, u64, *mut u8) -> u64;

/// `(straight_fn, dispatch_fn, code)` — produced by the core JIT
/// compile: the entry that runs every step in order, the entry that
/// runs a list of units, and the finalized code that keeps them alive
/// with the kits they call. One of the two entries is real, per the
/// `dispatch` argument; the other is the same address and never called.
type JitCompiled = (NativeFn, NativeDispatchFn, super::kernels::JitCode);

/// One compiled function of a module: its two views, as in
/// [`JitCompiled`], and whether it calls a helper and so can fail.
type JitEntry = (NativeFn, NativeDispatchFn, bool);

/// The steps of one function to compile; for the dispatched form, its
/// units; and, for a raw program's rounds entry, the slots its rounds
/// read back ([`RoundsFunction`]), whose units the function runs
/// straight, in order, as a [`NativeFn`] runs every step.
type JitFunctionSpec<'a> = (
    &'a [(JitOp, Vec<usize>, Vec<usize>)],
    Option<&'a [Vec<usize>]>,
    Option<RoundsFunction<'a>>,
);

/// What a raw program's rounds function
/// ([`JitKernelRaw::as_slot_rounds`](super::kernels::JitKernelRaw))
/// keeps in the buffer: `kept`, the slots a round's caller reads after
/// it, every slot of each output it reads (one for a carrier, a
/// string's two), of a buffer of `slots` slots. A value
/// the function computes into any other slot lives only in a register
/// from the step that computes it to the last step that reads it
/// ([`forward_round_slots`]).
#[derive(Clone, Copy)]
struct RoundsFunction<'a> {
    kept: &'a [usize],
    slots: usize,
    /// For the range loop, the loop it runs the rounds in.
    range: Option<RangeLoop<'a>>,
}

/// The rounds of one integer range, run in one loop of native code: a
/// raw program's range loop
/// ([`JitKernelRaw`](super::kernels::JitKernelRaw)'s
/// `range_rounds`), a [`NativeRangeFn`].
///
/// The loop's head carries the round's number, the range's value and
/// each accumulator member the body reads, in registers; each round
/// stores the member into its input slot and the value into
/// `element`, runs every step straight, as the rounds function does,
/// and loads each member's new value from its output slot for the next.
/// The forwarding of [`forward_round_slots`] makes each such store and
/// load the value itself, so a member goes from the step that computes
/// it to the step that reads it in the next round in a register. After
/// the last round the members are stored in their output slots.
#[derive(Clone, Copy)]
struct RangeLoop<'a> {
    /// The slot the range's value is written to, when the body reads it.
    element: Option<usize>,
    /// Per accumulator member the body reads, `(from, to)`: the output
    /// slot a round answers it in and the input slot the next reads it
    /// from.
    carry: &'a [(usize, usize)],
}

/// A range loop's entry point
/// ([`RangeLoop`]): over a state's slot buffer and scratch, and
/// `params`, four words, the range's first value's bits, its step's,
/// the number of rounds, and, written by the code, the round that left.
/// It returns `0` when every round ran, and otherwise a step's position
/// plus one, where the round `params[3]` left at a step's `None`, with
/// each carried member's input slot holding what that round read.
pub(crate) type NativeRangeFn =
    unsafe fn(*const u64, *mut u64, *mut crate::ast::ScratchBuf, *mut u64) -> u64;

/// A range loop's head and exit, and the values the head carries
/// ([`range_loop_head`]).
struct LoopState {
    head: ir::Block,
    exit: ir::Block,
    round: ir::Value,
    value: ir::Value,
    step: ir::Value,
}

/// The entry of a range loop ([`RangeLoop`]) and its head, and the body
/// begun: the code after it is the round's steps. The entry reads the
/// range from `params` and each carried member from its input slot,
/// where the caller wrote the starting accumulator; each round, once
/// the head has tested its number against the count, writes its number
/// into `params[3]` when the code may leave (`leaves`), each carried
/// member into its input slot, and the value into the element's slot.
fn range_loop_head(
    builder: &mut FunctionBuilder,
    buffer: ir::Value,
    params: ir::Value,
    range: RangeLoop<'_>,
    leaves: bool,
) -> LoopState {
    let trusted = ir::MemFlags::trusted();
    let first = builder.ins().load(types::I64, trusted, params, 0);
    let step = builder.ins().load(types::I64, trusted, params, 8);
    let count = builder.ins().load(types::I64, trusted, params, 16);
    let start: Vec<ir::Value> = range
        .carry
        .iter()
        .map(|&(_, to)| load_slot(builder, buffer, to))
        .collect();
    let head = builder.create_block();
    let body = builder.create_block();
    let exit = builder.create_block();
    for _ in 0..2 + range.carry.len() {
        builder.append_block_param(head, types::I64);
    }
    for _ in range.carry {
        builder.append_block_param(exit, types::I64);
    }
    let zero = builder.ins().iconst(types::I64, 0);
    let mut args = vec![zero, first];
    args.extend(start);
    builder.ins().jump(head, &args);
    builder.switch_to_block(head);
    let at: Vec<ir::Value> = builder.block_params(head).to_vec();
    let (round, value, members) = (at[0], at[1], &at[2..]);
    let done = builder.ins().icmp(
        ir::condcodes::IntCC::UnsignedGreaterThanOrEqual,
        round,
        count,
    );
    builder.ins().brif(done, exit, members, body, &[]);
    builder.seal_block(body);
    builder.seal_block(exit);
    builder.switch_to_block(body);
    // The round's number first: a store the forwarding does not place
    // forgets what it holds, and it holds nothing yet.
    if leaves {
        builder.ins().store(trusted, round, params, 24);
    }
    for (&member, &(_, to)) in members.iter().zip(range.carry) {
        store_slot(builder, buffer, to, member);
    }
    if let Some(slot) = range.element {
        store_slot(builder, buffer, slot, value);
    }
    LoopState {
        head,
        exit,
        round,
        value,
        step,
    }
}

/// The end of a range loop's round ([`range_loop_head`]): each carried
/// member's new value from its output slot, on to the head with the
/// next round's number and value; and the exit, which stores the
/// members the head carried into their output slots and returns `0`.
fn range_loop_tail(
    builder: &mut FunctionBuilder,
    buffer: ir::Value,
    range: RangeLoop<'_>,
    looped: LoopState,
) {
    let next_round = builder.ins().iadd_imm(looped.round, 1);
    let next_value = builder.ins().iadd(looped.value, looped.step);
    let mut args = vec![next_round, next_value];
    args.extend(
        range
            .carry
            .iter()
            .map(|&(from, _)| load_slot(builder, buffer, from)),
    );
    builder.ins().jump(looped.head, &args);
    builder.seal_block(looped.head);
    builder.switch_to_block(looped.exit);
    let members: Vec<ir::Value> = builder.block_params(looped.exit).to_vec();
    for (&member, &(from, _)) in members.iter().zip(range.carry) {
        store_slot(builder, buffer, from, member);
    }
    let done = builder.ins().iconst(types::I64, 0);
    builder.ins().return_(&[done]);
}

/// Core JIT compilation of one function. With `dispatch`, the function
/// takes a list of the given units to run; without, it runs every step
/// in order.
fn compile_jit_impl(
    steps: &[(JitOp, Vec<usize>, Vec<usize>)],
    dispatch: Option<&[Vec<usize>]>,
    tracker: Option<usize>,
) -> Result<JitCompiled, String> {
    let (entries, code) = compile_jit_module(&[(steps, dispatch, None)], tracker)?;
    let (straight_fn, dispatch_fn, _) = entries[0];
    Ok((straight_fn, dispatch_fn, code))
}

/// One step of native code: its op, its input slots, its output slots.
pub(crate) type JitStep = (JitOp, Vec<usize>, Vec<usize>);

/// The straight entries of several step lists, compiled as functions
/// of one module: a hybrid kernel's segments, whose code then lies
/// together. Each entry comes with whether it can fail.
pub(crate) fn compile_jit_entries(
    batches: &[&[JitStep]],
    tracker: Option<usize>,
) -> Result<(Vec<(NativeFn, bool)>, super::kernels::JitCode), String> {
    let specs: Vec<JitFunctionSpec> = batches.iter().map(|&b| (b, None, None)).collect();
    let (entries, code) = compile_jit_module(&specs, tracker)?;
    Ok((
        entries
            .into_iter()
            .map(|(f, _, fallible)| (f, fallible))
            .collect(),
        code,
    ))
}

/// Core JIT compilation: every function of `functions` into one module.
fn compile_jit_module(
    functions: &[JitFunctionSpec],
    tracker: Option<usize>,
) -> Result<(Vec<JitEntry>, super::kernels::JitCode), String> {
    let mut flag_builder = settings::builder();
    flag_builder.set("opt_level", "speed").unwrap();
    // Unwind tables and frame pointers are kept for debuggers and
    // profilers walking JIT frames; failures never unwind through
    // native code, they longjmp past it (see the setjmp section
    // above).
    flag_builder.set("unwind_info", "true").unwrap();
    flag_builder.set("preserve_frame_pointers", "true").unwrap();
    let isa = super::host_isa::build_host_isa(flag_builder)?;

    let mut jit_builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());

    // Register extern functions
    jit_builder.symbol("jit_xxh3_hash", jit_xxh3_hash as *const u8);
    jit_builder.symbol("jit_interleave", jit_interleave as *const u8);
    jit_builder.symbol("jit_shuffle", jit_shuffle as *const u8);
    jit_builder.symbol("jit_lut_sample", jit_lut_sample as *const u8);
    jit_builder.symbol("jit_weighted_pick", jit_weighted_pick as *const u8);
    jit_builder.symbol("jit_pcg", jit_pcg as *const u8);
    jit_builder.symbol("jit_pcg_stream", jit_pcg_stream as *const u8);
    jit_builder.symbol("jit_n_of", jit_n_of as *const u8);
    jit_builder.symbol("jit_cycle_walk", jit_cycle_walk as *const u8);
    jit_builder.symbol("jit_perlin_1d", jit_perlin_1d as *const u8);
    jit_builder.symbol("jit_perlin_2d", jit_perlin_2d as *const u8);
    jit_builder.symbol("jit_simplex_2d", jit_simplex_2d as *const u8);
    jit_builder.symbol("jit_fractal_noise_1d", jit_fractal_noise_1d as *const u8);
    jit_builder.symbol("jit_fractal_noise_2d", jit_fractal_noise_2d as *const u8);
    jit_builder.symbol("jit_thread_id", jit_thread_id as *const u8);
    jit_builder.symbol(
        "jit_current_epoch_millis",
        jit_current_epoch_millis as *const u8,
    );
    // Parameter-helper predicates (library_catalog.md §"Parameter
    // resolution and validation"): happy path is inline, violation is an
    // extern call that never returns.
    jit_builder.symbol("jit_is_positive_fail", jit_is_positive_fail as *const u8);
    jit_builder.symbol("jit_in_range_fail", jit_in_range_fail as *const u8);
    jit_builder.symbol("jit_is_one_of_fail", jit_is_one_of_fail as *const u8);
    // A node's slot kit, called from native code (compiled_handles.md §6),
    // and the string producers that write into the step's entry directly.
    jit_builder.symbol("jit_slot_call", jit_slot_call as *const u8);
    jit_builder.symbol("jit_slot_call_maybe", jit_slot_call_maybe as *const u8);
    jit_builder.symbol("jit_answered_none", jit_answered_none as *const u8);
    jit_builder.symbol("jit_u64_to_str", jit_u64_to_str as *const u8);
    jit_builder.symbol("jit_i64_to_str", jit_i64_to_str as *const u8);
    jit_builder.symbol("jit_f64_to_str", jit_f64_to_str as *const u8);
    jit_builder.symbol("jit_str_concat", jit_str_concat as *const u8);
    jit_builder.symbol("jit_json_to_str", jit_json_to_str as *const u8);
    jit_builder.symbol("jit_vec_add", jit_vec_add as *const u8);
    jit_builder.symbol("jit_vec_scale", jit_vec_scale as *const u8);
    jit_builder.symbol("jit_vec_norm", jit_vec_norm as *const u8);
    jit_builder.symbol("jit_hash_vec", jit_hash_vec as *const u8);
    jit_builder.symbol("jit_xxhash3_vec", jit_xxhash3_vec as *const u8);
    jit_builder.symbol("jit_reg_to_vec_f32", jit_reg_to_vec_f32 as *const u8);
    jit_builder.symbol("jit_vec_dot", jit_vec_dot as *const u8);
    jit_builder.symbol("jit_vec_l2", jit_vec_l2 as *const u8);
    jit_builder.symbol("jit_vec_cosine", jit_vec_cosine as *const u8);
    jit_builder.symbol("jit_lid_mle", jit_lid_mle as *const u8);
    jit_builder.symbol("jit_reg_lane_f32", jit_reg_lane_f32 as *const u8);
    jit_builder.symbol("jit_reg_lane_i16", jit_reg_lane_i16 as *const u8);
    jit_builder.symbol("jit_reg_lane_i64", jit_reg_lane_i64 as *const u8);
    jit_builder.symbol("jit_reg_with_lane_f32", jit_reg_with_lane_f32 as *const u8);
    jit_builder.symbol("jit_reg_gather_f32", jit_reg_gather_f32 as *const u8);
    jit_builder.symbol("jit_vec_to_reg_f32", jit_vec_to_reg_f32 as *const u8);
    jit_builder.symbol("jit_reg_mul_i8", jit_reg_mul_i8 as *const u8);
    // Math externs
    jit_builder.symbol("jit_sin", jit_sin as *const u8);
    jit_builder.symbol("jit_cos", jit_cos as *const u8);
    jit_builder.symbol("jit_tan", jit_tan as *const u8);
    jit_builder.symbol("jit_asin", jit_asin as *const u8);
    jit_builder.symbol("jit_acos", jit_acos as *const u8);
    jit_builder.symbol("jit_atan", jit_atan as *const u8);
    jit_builder.symbol("jit_sqrt", jit_sqrt as *const u8);
    jit_builder.symbol("jit_abs_f64", jit_abs_f64 as *const u8);
    jit_builder.symbol("jit_ln", jit_ln as *const u8);
    jit_builder.symbol("jit_exp", jit_exp as *const u8);
    jit_builder.symbol("jit_floor_base10", jit_floor_base10 as *const u8);
    jit_builder.symbol("jit_ceiling_base10", jit_ceiling_base10 as *const u8);
    jit_builder.symbol("jit_closest_base10", jit_closest_base10 as *const u8);
    jit_builder.symbol("jit_floor_decade", jit_floor_decade as *const u8);
    jit_builder.symbol("jit_ceiling_decade", jit_ceiling_decade as *const u8);
    jit_builder.symbol("jit_closest_decade", jit_closest_decade as *const u8);
    jit_builder.symbol("jit_floor_binomial", jit_floor_binomial as *const u8);
    jit_builder.symbol("jit_ceiling_binomial", jit_ceiling_binomial as *const u8);
    jit_builder.symbol("jit_closest_binomial", jit_closest_binomial as *const u8);
    jit_builder.symbol("jit_floor_fibonacci", jit_floor_fibonacci as *const u8);
    jit_builder.symbol("jit_ceiling_fibonacci", jit_ceiling_fibonacci as *const u8);
    jit_builder.symbol("jit_closest_fibonacci", jit_closest_fibonacci as *const u8);
    jit_builder.symbol("jit_atan2", jit_atan2 as *const u8);
    jit_builder.symbol("jit_pow", jit_pow as *const u8);
    jit_builder.symbol("jit_round_nearest", jit_round_nearest as *const u8);
    jit_builder.symbol("jit_round_floor", jit_round_floor as *const u8);
    jit_builder.symbol("jit_round_ceiling", jit_round_ceiling as *const u8);
    jit_builder.symbol("jit_f64_mod", jit_f64_mod as *const u8);
    jit_builder.symbol("jit_div_zero_fail", jit_div_zero_fail as *const u8);

    // Owned from here on: a build refused below frees what it
    // allocated, and a finished one frees its code with its last holder.
    let mut module = super::kernels::MappedModule::new(JITModule::new(jit_builder));

    // Declare extern: hash(u64) -> u64
    let hash_func_id = {
        let mut sig = module.make_signature();
        sig.params.push(AbiParam::new(types::I64));
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("jit_xxh3_hash", Linkage::Import, &sig)
            .map_err(|e| format!("declare hash: {e}"))?
    };

    // Declare extern: interleave(u64, u64) -> u64
    let interleave_func_id = {
        let mut sig = module.make_signature();
        sig.params.push(AbiParam::new(types::I64));
        sig.params.push(AbiParam::new(types::I64));
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("jit_interleave", Linkage::Import, &sig)
            .map_err(|e| format!("declare interleave: {e}"))?
    };

    // Declare extern: shuffle(u64, u64, u64, u64) -> u64
    let shuffle_func_id = {
        let mut sig = module.make_signature();
        for _ in 0..4 {
            sig.params.push(AbiParam::new(types::I64));
        }
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("jit_shuffle", Linkage::Import, &sig)
            .map_err(|e| format!("declare shuffle: {e}"))?
    };

    // Declare extern: lut_sample(u64, u64, u64) -> u64
    let lut_sample_func_id = {
        let mut sig = module.make_signature();
        for _ in 0..3 {
            sig.params.push(AbiParam::new(types::I64));
        }
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("jit_lut_sample", Linkage::Import, &sig)
            .map_err(|e| format!("declare lut_sample: {e}"))?
    };

    // Declare extern: weighted_pick(u64, u64, u64, u64, u64, u64) -> u64
    let weighted_pick_func_id = {
        let mut sig = module.make_signature();
        for _ in 0..6 {
            sig.params.push(AbiParam::new(types::I64));
        }
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("jit_weighted_pick", Linkage::Import, &sig)
            .map_err(|e| format!("declare weighted_pick: {e}"))?
    };

    let pcg_func_id = {
        let mut sig = module.make_signature();
        for _ in 0..3 {
            sig.params.push(AbiParam::new(types::I64));
        }
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("jit_pcg", Linkage::Import, &sig)
            .map_err(|e| format!("declare pcg: {e}"))?
    };
    let pcg_stream_func_id = {
        let mut sig = module.make_signature();
        for _ in 0..3 {
            sig.params.push(AbiParam::new(types::I64));
        }
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("jit_pcg_stream", Linkage::Import, &sig)
            .map_err(|e| format!("declare pcg_stream: {e}"))?
    };
    let n_of_func_id = {
        let mut sig = module.make_signature();
        for _ in 0..3 {
            sig.params.push(AbiParam::new(types::I64));
        }
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("jit_n_of", Linkage::Import, &sig)
            .map_err(|e| format!("declare n_of: {e}"))?
    };
    let cycle_walk_func_id = {
        let mut sig = module.make_signature();
        for _ in 0..3 + crate::numeric::pcg::FEISTEL_ROUNDS {
            sig.params.push(AbiParam::new(types::I64));
        }
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("jit_cycle_walk", Linkage::Import, &sig)
            .map_err(|e| format!("declare cycle_walk: {e}"))?
    };
    let perlin_1d_func_id = {
        let mut sig = module.make_signature();
        for _ in 0..3 {
            sig.params.push(AbiParam::new(types::I64));
        }
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("jit_perlin_1d", Linkage::Import, &sig)
            .map_err(|e| format!("declare perlin_1d: {e}"))?
    };
    let perlin_2d_func_id = {
        let mut sig = module.make_signature();
        for _ in 0..4 {
            sig.params.push(AbiParam::new(types::I64));
        }
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("jit_perlin_2d", Linkage::Import, &sig)
            .map_err(|e| format!("declare perlin_2d: {e}"))?
    };
    let simplex_2d_func_id = {
        let mut sig = module.make_signature();
        for _ in 0..4 {
            sig.params.push(AbiParam::new(types::I64));
        }
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("jit_simplex_2d", Linkage::Import, &sig)
            .map_err(|e| format!("declare simplex_2d: {e}"))?
    };
    let fractal_noise_1d_func_id = {
        let mut sig = module.make_signature();
        for _ in 0..4 {
            sig.params.push(AbiParam::new(types::I64));
        }
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("jit_fractal_noise_1d", Linkage::Import, &sig)
            .map_err(|e| format!("declare fractal_noise_1d: {e}"))?
    };
    let fractal_noise_2d_func_id = {
        let mut sig = module.make_signature();
        for _ in 0..5 {
            sig.params.push(AbiParam::new(types::I64));
        }
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("jit_fractal_noise_2d", Linkage::Import, &sig)
            .map_err(|e| format!("declare fractal_noise_2d: {e}"))?
    };
    let thread_id_func_id = {
        let mut sig = module.make_signature();
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("jit_thread_id", Linkage::Import, &sig)
            .map_err(|e| format!("declare thread_id: {e}"))?
    };
    let current_epoch_millis_func_id = {
        let mut sig = module.make_signature();
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("jit_current_epoch_millis", Linkage::Import, &sig)
            .map_err(|e| format!("declare current_epoch_millis: {e}"))?
    };

    // Declare math externs: unary (u64) -> u64
    let math_unary_names = [
        "jit_sin",
        "jit_cos",
        "jit_tan",
        "jit_asin",
        "jit_acos",
        "jit_atan",
        "jit_sqrt",
        "jit_abs_f64",
        "jit_ln",
        "jit_exp",
        "jit_floor_base10",
        "jit_ceiling_base10",
        "jit_closest_base10",
        "jit_floor_decade",
        "jit_ceiling_decade",
        "jit_closest_decade",
        "jit_floor_binomial",
        "jit_ceiling_binomial",
        "jit_closest_binomial",
        "jit_floor_fibonacci",
        "jit_ceiling_fibonacci",
        "jit_closest_fibonacci",
    ];
    let mut math_unary_ids = Vec::new();
    for name in &math_unary_names {
        let mut sig = module.make_signature();
        sig.params.push(AbiParam::new(types::I64));
        sig.returns.push(AbiParam::new(types::I64));
        math_unary_ids.push(
            module
                .declare_function(name, Linkage::Import, &sig)
                .map_err(|e| format!("declare {name}: {e}"))?,
        );
    }

    // Declare param-helper extern:
    // jit_is_positive_fail(u64, name_ptr, name_len) -> u64
    // (never returns, but the ABI requires a return type).
    let is_positive_fail_id = {
        let mut sig = module.make_signature();
        sig.params.push(AbiParam::new(types::I64));
        sig.params.push(AbiParam::new(types::I64));
        sig.params.push(AbiParam::new(types::I64));
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("jit_is_positive_fail", Linkage::Import, &sig)
            .map_err(|e| format!("declare is_positive_fail: {e}"))?
    };

    // Declare param-helper extern: jit_in_range_fail(u64, u64, u64) -> u64
    let in_range_fail_id = {
        let mut sig = module.make_signature();
        for _ in 0..3 {
            sig.params.push(AbiParam::new(types::I64));
        }
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("jit_in_range_fail", Linkage::Import, &sig)
            .map_err(|e| format!("declare in_range_fail: {e}"))?
    };

    // Declare param-helper extern:
    // jit_is_one_of_fail(u64, set_ptr, set_len) -> u64
    let is_one_of_fail_id = {
        let mut sig = module.make_signature();
        sig.params.push(AbiParam::new(types::I64));
        sig.params.push(AbiParam::new(types::I64));
        sig.params.push(AbiParam::new(types::I64));
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("jit_is_one_of_fail", Linkage::Import, &sig)
            .map_err(|e| format!("declare is_one_of_fail: {e}"))?
    };

    // Declare math externs: binary (u64, u64) -> u64
    let math_binary_names = [
        "jit_atan2",
        "jit_pow",
        "jit_round_nearest",
        "jit_round_floor",
        "jit_round_ceiling",
        "jit_f64_mod",
    ];
    const F64_MOD_HELPER: usize = 5;

    // Declare the zero-divisor failure: jit_div_zero_fail(kind) -> u64
    let div_zero_fail_id = {
        let mut sig = module.make_signature();
        sig.params.push(AbiParam::new(types::I64));
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("jit_div_zero_fail", Linkage::Import, &sig)
            .map_err(|e| format!("declare div_zero_fail: {e}"))?
    };
    let mut math_binary_ids = Vec::new();
    for name in &math_binary_names {
        let mut sig = module.make_signature();
        sig.params.push(AbiParam::new(types::I64));
        sig.params.push(AbiParam::new(types::I64));
        sig.returns.push(AbiParam::new(types::I64));
        math_binary_ids.push(
            module
                .declare_function(name, Linkage::Import, &sig)
                .map_err(|e| format!("declare {name}: {e}"))?,
        );
    }

    // Declare extern: jit_slot_call(kit, inputs, n_in, outputs, n_out,
    // scratch, base, n_scratch), and jit_slot_call_maybe(…) -> answered
    let slot_call_id = {
        let mut sig = module.make_signature();
        for _ in 0..8 {
            sig.params.push(AbiParam::new(types::I64));
        }
        module
            .declare_function("jit_slot_call", Linkage::Import, &sig)
            .map_err(|e| format!("declare jit_slot_call: {e}"))?
    };
    let slot_call_maybe_id = {
        let mut sig = module.make_signature();
        for _ in 0..8 {
            sig.params.push(AbiParam::new(types::I64));
        }
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("jit_slot_call_maybe", Linkage::Import, &sig)
            .map_err(|e| format!("declare jit_slot_call_maybe: {e}"))?
    };
    // Declare the pure native tier's failure for a kit that answered
    // `None`: jit_answered_none(name_ptr, name_len) -> u64 (never
    // returns, but the ABI requires a return type).
    let answered_none_id = {
        let mut sig = module.make_signature();
        sig.params.push(AbiParam::new(types::I64));
        sig.params.push(AbiParam::new(types::I64));
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("jit_answered_none", Linkage::Import, &sig)
            .map_err(|e| format!("declare jit_answered_none: {e}"))?
    };

    // Declare the string producers: (scratch, base, buffer, out_slot,
    // value) for the scalar conversions, (…, ptr, len) for the JSON
    // serialization and (…, pairs ptr, n) for the concatenation.
    let mut declare_str = |name: &str, args: usize| -> Result<cranelift_module::FuncId, String> {
        let mut sig = module.make_signature();
        for _ in 0..args {
            sig.params.push(AbiParam::new(types::I64));
        }
        module
            .declare_function(name, Linkage::Import, &sig)
            .map_err(|e| format!("declare {name}: {e}"))
    };
    let u64_to_str_id = declare_str("jit_u64_to_str", 5)?;
    let i64_to_str_id = declare_str("jit_i64_to_str", 5)?;
    let f64_to_str_id = declare_str("jit_f64_to_str", 5)?;
    let str_concat_id = declare_str("jit_str_concat", 6)?;
    let json_to_str_id = declare_str("jit_json_to_str", 6)?;

    // Declare the vector and register helpers: a producer takes
    // (scratch, base, buffer, out_slot, w0..w3), a reducer (w0..w3)
    // and returns bits, a lane read (lo, hi, i) and returns the word,
    // a register producer (buffer, out_slot, w0..w3).
    let mut declare_words =
        |name: &str, args: usize, returns: bool| -> Result<cranelift_module::FuncId, String> {
            let mut sig = module.make_signature();
            for _ in 0..args {
                sig.params.push(AbiParam::new(types::I64));
            }
            if returns {
                sig.returns.push(AbiParam::new(types::I64));
            }
            module
                .declare_function(name, Linkage::Import, &sig)
                .map_err(|e| format!("declare {name}: {e}"))
        };
    let vec_producer_ids = [
        (VecProducer::Add, declare_words("jit_vec_add", 8, false)?),
        (
            VecProducer::Scale,
            declare_words("jit_vec_scale", 8, false)?,
        ),
        (VecProducer::Norm, declare_words("jit_vec_norm", 8, false)?),
        (
            VecProducer::HashVec,
            declare_words("jit_hash_vec", 8, false)?,
        ),
        (
            VecProducer::XxHash3Vec,
            declare_words("jit_xxhash3_vec", 8, false)?,
        ),
        (
            VecProducer::RegToVec,
            declare_words("jit_reg_to_vec_f32", 8, false)?,
        ),
    ];
    let vec_reducer_ids = [
        (VecReducer::Dot, declare_words("jit_vec_dot", 4, true)?),
        (VecReducer::L2, declare_words("jit_vec_l2", 4, true)?),
        (
            VecReducer::Cosine,
            declare_words("jit_vec_cosine", 4, true)?,
        ),
        (VecReducer::LidMle, declare_words("jit_lid_mle", 4, true)?),
    ];
    let reg_lane_ids = [
        (
            RegLaneRead::F32,
            declare_words("jit_reg_lane_f32", 3, true)?,
        ),
        (
            RegLaneRead::I16,
            declare_words("jit_reg_lane_i16", 3, true)?,
        ),
        (
            RegLaneRead::I64,
            declare_words("jit_reg_lane_i64", 3, true)?,
        ),
    ];
    let reg_producer_ids = [
        (
            RegProducer::WithLaneF32,
            declare_words("jit_reg_with_lane_f32", 6, false)?,
        ),
        (
            RegProducer::GatherF32,
            declare_words("jit_reg_gather_f32", 6, false)?,
        ),
        (
            RegProducer::VecToRegF32,
            declare_words("jit_vec_to_reg_f32", 6, false)?,
        ),
        (
            RegProducer::MulI8,
            declare_words("jit_reg_mul_i8", 6, false)?,
        ),
    ];

    // Every function of the module, built one after another: they share
    // the imports above and one finalization, and their code lies
    // together, so a kernel that runs many of them per cycle does not
    // walk a code region per function.
    let mut defined: Vec<(cranelift_module::FuncId, bool)> = Vec::with_capacity(functions.len());
    for (function_idx, &(steps, dispatch, rounds)) in functions.iter().enumerate() {
        let straight = rounds.is_some();
        // Straight: fn(coords: *const u64, buffer: *mut u64, scratch: *mut ScratchBuf)
        // Dispatched: fn(coords, buffer, scratch, units: *const u32, count: u64,
        // clean: *mut u8)
        let mut sig = module.make_signature();
        sig.params.push(AbiParam::new(types::I64)); // coords ptr
        sig.params.push(AbiParam::new(types::I64)); // buffer ptr
        sig.params.push(AbiParam::new(types::I64)); // scratch ptr
        // Whether a step's dedicated operation may answer `None` and
        // leave the code there; the dispatched form then says where it
        // left, as the straight form always does.
        // Over the steps the code holds: a dispatched unit may be
        // empty (`units_run`).
        let leaves = held_steps(steps, dispatch).any(|(op, _, _)| op.leaves_on_none());
        let range = rounds.and_then(|r| r.range);
        if range.is_some() {
            // The range loop's parameters: first, step, count, and the
            // round it left at (`NativeRangeFn`).
            sig.params.push(AbiParam::new(types::I64)); // range params ptr
        }
        if dispatch.is_some() && !straight {
            sig.params.push(AbiParam::new(types::I64)); // unit list ptr
            sig.params.push(AbiParam::new(types::I64)); // unit count
            sig.params.push(AbiParam::new(types::I64)); // unit clean flags
        }
        if dispatch.is_none() || straight || leaves {
            // Where the code left: 0 for the end, a step's position
            // plus one for a step that answered `None` (`NativeFn`,
            // `NativeDispatchLeavingFn`).
            sig.returns.push(AbiParam::new(types::I64));
        }
        let func_id = module
            .declare_function(
                &format!("polydat_kernel_{function_idx}"),
                Linkage::Local,
                &sig,
            )
            .map_err(|e| format!("declare kernel: {e}"))?;

        let mut ctx = module.make_context();
        ctx.func.signature = sig;

        let mut fb_ctx = FunctionBuilderContext::new();
        {
            let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
            let block = builder.create_block();
            builder.append_block_params_for_function_params(block);
            builder.switch_to_block(block);
            builder.seal_block(block);

            let _coords_ptr = builder.block_params(block)[0];
            let buffer_ptr = builder.block_params(block)[1];
            let scratch_ptr = builder.block_params(block)[2];
            // The range loop's head, its values, and its exit: the steps
            // are emitted into the loop's body ([`RangeLoop`]).
            let looped = range.map(|range| {
                let params_ptr = builder.block_params(block)[3];
                range_loop_head(&mut builder, buffer_ptr, params_ptr, range, leaves)
            });

            // Import extern functions for calls
            let hash_func_ref = module.declare_func_in_func(hash_func_id, builder.func);
            let interleave_func_ref = module.declare_func_in_func(interleave_func_id, builder.func);
            let shuffle_func_ref = module.declare_func_in_func(shuffle_func_id, builder.func);
            let lut_sample_func_ref = module.declare_func_in_func(lut_sample_func_id, builder.func);
            let weighted_pick_func_ref =
                module.declare_func_in_func(weighted_pick_func_id, builder.func);
            let is_positive_fail_ref =
                module.declare_func_in_func(is_positive_fail_id, builder.func);
            let in_range_fail_ref = module.declare_func_in_func(in_range_fail_id, builder.func);
            let div_zero_fail_ref = module.declare_func_in_func(div_zero_fail_id, builder.func);
            let is_one_of_fail_ref = module.declare_func_in_func(is_one_of_fail_id, builder.func);
            let slot_call_ref = SlotCallRefs {
                always: module.declare_func_in_func(slot_call_id, builder.func),
                maybe: module.declare_func_in_func(slot_call_maybe_id, builder.func),
            };
            let answered_none_ref = module.declare_func_in_func(answered_none_id, builder.func);
            // What a step whose kit answered `None` does: the straight
            // form leaves with the step's position, and the dispatched
            // form, the pure native tier's, which keeps no `None`, fails
            // naming the node.
            let on_none = |step_idx: usize| {
                if dispatch.is_some() {
                    OnNone::Fail(answered_none_ref)
                } else {
                    OnNone::Leave(step_idx)
                }
            };
            let u64_to_str_ref = module.declare_func_in_func(u64_to_str_id, builder.func);
            let i64_to_str_ref = module.declare_func_in_func(i64_to_str_id, builder.func);
            let f64_to_str_ref = module.declare_func_in_func(f64_to_str_id, builder.func);
            let str_concat_ref = module.declare_func_in_func(str_concat_id, builder.func);
            let json_to_str_ref = module.declare_func_in_func(json_to_str_id, builder.func);
            let vec_producer_refs: Vec<(VecProducer, ir::FuncRef)> = vec_producer_ids
                .iter()
                .map(|(k, id)| (*k, module.declare_func_in_func(*id, builder.func)))
                .collect();
            let vec_reducer_refs: Vec<(VecReducer, ir::FuncRef)> = vec_reducer_ids
                .iter()
                .map(|(k, id)| (*k, module.declare_func_in_func(*id, builder.func)))
                .collect();
            let reg_lane_refs: Vec<(RegLaneRead, ir::FuncRef)> = reg_lane_ids
                .iter()
                .map(|(k, id)| (*k, module.declare_func_in_func(*id, builder.func)))
                .collect();
            let reg_producer_refs: Vec<(RegProducer, ir::FuncRef)> = reg_producer_ids
                .iter()
                .map(|(k, id)| (*k, module.declare_func_in_func(*id, builder.func)))
                .collect();
            let pcg_func_ref = module.declare_func_in_func(pcg_func_id, builder.func);
            let pcg_stream_func_ref = module.declare_func_in_func(pcg_stream_func_id, builder.func);
            let n_of_func_ref = module.declare_func_in_func(n_of_func_id, builder.func);
            let cycle_walk_func_ref = module.declare_func_in_func(cycle_walk_func_id, builder.func);
            let perlin_1d_func_ref = module.declare_func_in_func(perlin_1d_func_id, builder.func);
            let perlin_2d_func_ref = module.declare_func_in_func(perlin_2d_func_id, builder.func);
            let simplex_2d_func_ref = module.declare_func_in_func(simplex_2d_func_id, builder.func);
            let fractal_noise_1d_func_ref =
                module.declare_func_in_func(fractal_noise_1d_func_id, builder.func);
            let fractal_noise_2d_func_ref =
                module.declare_func_in_func(fractal_noise_2d_func_id, builder.func);
            let thread_id_func_ref = module.declare_func_in_func(thread_id_func_id, builder.func);
            let current_epoch_millis_func_ref =
                module.declare_func_in_func(current_epoch_millis_func_id, builder.func);
            let math_unary_refs: Vec<_> = math_unary_ids
                .iter()
                .map(|id| module.declare_func_in_func(*id, builder.func))
                .collect();
            let math_binary_refs: Vec<_> = math_binary_ids
                .iter()
                .map(|id| module.declare_func_in_func(*id, builder.func))
                .collect();
            // The dispatched form walks a list of units, each one block of
            // its steps in order, through a jump table: the caller hands it
            // a pull's precomputed cone order (runtime_model.md R2), and the
            // code tests each unit's clean flag itself, skips a current one,
            // and marks each it runs current when the unit's block ends. So
            // a pull runs the stale units of its cone in native code and
            // nothing else. Without units, the steps run in order.
            let everything: [Vec<usize>; 1] = [(0..steps.len()).collect()];
            let schedule: &[Vec<usize>] = dispatch.unwrap_or(&everything);
            let dispatcher = dispatch.filter(|_| !straight).map(|units| {
                let list_ptr = builder.block_params(block)[3];
                let list_len = builder.block_params(block)[4];
                let clean_ptr = builder.block_params(block)[5];
                let at = builder.create_sized_stack_slot(ir::StackSlotData::new(
                    ir::StackSlotKind::ExplicitSlot,
                    8,
                    3,
                ));
                let zero = builder.ins().iconst(types::I64, 0);
                builder.ins().stack_store(zero, at, 0);
                let head = builder.create_block();
                let fetch = builder.create_block();
                let dispatch_unit = builder.create_block();
                let skip = builder.create_block();
                let exit = builder.create_block();
                let unit_blocks: Vec<ir::Block> =
                    units.iter().map(|_| builder.create_block()).collect();
                builder.ins().jump(head, &[]);
                // head: stop at the end of the list.
                builder.switch_to_block(head);
                let i = builder.ins().stack_load(types::I64, at, 0);
                let done = builder.ins().icmp(
                    ir::condcodes::IntCC::UnsignedGreaterThanOrEqual,
                    i,
                    list_len,
                );
                builder.ins().brif(done, exit, &[], fetch, &[]);
                // fetch: the next unit's index and its clean flag; a current
                // unit is skipped.
                builder.switch_to_block(fetch);
                builder.seal_block(fetch);
                let offset = builder.ins().ishl_imm(i, 2);
                let addr = builder.ins().iadd(list_ptr, offset);
                let unit = builder
                    .ins()
                    .load(types::I32, ir::MemFlags::trusted(), addr, 0);
                let unit_wide = builder.ins().uextend(types::I64, unit);
                let flag_addr = builder.ins().iadd(clean_ptr, unit_wide);
                let flag = builder
                    .ins()
                    .load(types::I8, ir::MemFlags::trusted(), flag_addr, 0);
                builder.ins().brif(flag, skip, &[], dispatch_unit, &[]);
                // skip: on to the next in the list.
                builder.switch_to_block(skip);
                builder.seal_block(skip);
                let next = builder.ins().iadd_imm(i, 1);
                builder.ins().stack_store(next, at, 0);
                builder.ins().jump(head, &[]);
                // dispatch_unit: the unit's block.
                builder.switch_to_block(dispatch_unit);
                builder.seal_block(dispatch_unit);
                let default = builder.func.dfg.block_call(exit, &[]);
                let targets: Vec<ir::BlockCall> = unit_blocks
                    .iter()
                    .map(|&b| builder.func.dfg.block_call(b, &[]))
                    .collect();
                let table = builder.create_jump_table(ir::JumpTableData::new(default, &targets));
                builder.ins().br_table(unit, table);
                (at, head, exit, unit_blocks, clean_ptr)
            });

            // Generate code for each step, unit by unit.
            for (unit_idx, members) in schedule.iter().enumerate() {
                if let Some((_, _, _, unit_blocks, _)) = &dispatcher {
                    builder.switch_to_block(unit_blocks[unit_idx]);
                    builder.seal_block(unit_blocks[unit_idx]);
                }
                for &step_idx in members {
                    let (jit_op, input_slots, output_slots) = &steps[step_idx];
                    // Name the step for the failure path (engines.md §3.4). The
                    // store stays only when the step calls a helper, the one way
                    // native code fails; a step of inline arithmetic pays nothing.
                    let tracker_store = tracker.map(|t| {
                        let idx = builder.ins().iconst(types::I64, step_idx as i64);
                        let inst = store_slot(&mut builder, buffer_ptr, t, idx);
                        (inst, builder.func.dfg.num_insts())
                    });
                    // A late step's constants are its inputs from `base` on.
                    let (jit_op, ops) = match jit_op {
                        JitOp::Late { op, count } => (
                            &**op,
                            Operands {
                                late: Some((input_slots.as_slice(), input_slots.len() - *count)),
                                buffer: buffer_ptr,
                            },
                        ),
                        other => (
                            other,
                            Operands {
                                late: None,
                                buffer: buffer_ptr,
                            },
                        ),
                    };
                    match jit_op {
                        JitOp::Late { .. } => unreachable!("a late step holds one lowering"),
                        JitOp::Identity => {
                            // A copy of every slot the port spans: one for a
                            // carrier or handle, two for a 128-bit immediate.
                            for (&i, &o) in input_slots.iter().zip(output_slots.iter()) {
                                let val = load_slot(&mut builder, buffer_ptr, i);
                                store_slot(&mut builder, buffer_ptr, o, val);
                            }
                        }
                        JitOp::AddConst(c) => {
                            let val = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let c_val = ops.int(&mut builder, 0, *c);
                            let result = builder.ins().iadd(val, c_val);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::MulConst(c) => {
                            let val = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let c_val = ops.int(&mut builder, 0, *c);
                            let result = builder.ins().imul(val, c_val);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::DivConst(c) | JitOp::ModConst(c) => {
                            // The body's `/` or `%` by the constant: a zero
                            // constant fails at every evaluation as it does.
                            let is_div = matches!(jit_op, JitOp::DivConst(_));
                            let val = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            if *c == 0 && !ops.is_late() {
                                let kind =
                                    builder.ins().iconst(types::I64, if is_div { 0 } else { 1 });
                                let _ = builder.ins().call(div_zero_fail_ref, &[kind]);
                                store_slot(&mut builder, buffer_ptr, output_slots[0], val);
                            } else {
                                // A late divisor is one the node accepted
                                // when the kernel was initialized: not 0.
                                let c_val = ops.int(&mut builder, 0, *c);
                                let result = if is_div {
                                    builder.ins().udiv(val, c_val)
                                } else {
                                    builder.ins().urem(val, c_val)
                                };
                                store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                            }
                        }
                        JitOp::ClampI64Const(min, max) => {
                            let val = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let min_val = ops.int(&mut builder, 0, *min);
                            let max_val = ops.int(&mut builder, 1, *max);
                            let clamped_lo = builder.ins().smax(val, min_val);
                            let clamped = builder.ins().smin(clamped_lo, max_val);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], clamped);
                        }
                        JitOp::AbsI64 => {
                            let val = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let abs = builder.ins().iabs(val);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], abs);
                        }
                        JitOp::ClampConst(min, max) => {
                            let val = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let min_val = ops.int(&mut builder, 0, *min);
                            let max_val = ops.int(&mut builder, 1, *max);
                            let clamped_lo = builder.ins().umax(val, min_val);
                            let clamped = builder.ins().umin(clamped_lo, max_val);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], clamped);
                        }
                        JitOp::Interleave => {
                            let a = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let b = load_slot(&mut builder, buffer_ptr, input_slots[1]);
                            let call = builder.ins().call(interleave_func_ref, &[a, b]);
                            let result = builder.inst_results(call)[0];
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::MixedRadixConst(radixes) => {
                            // Unrolled: for each radix, emit urem + udiv
                            let mut remainder = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let last = radixes.len().saturating_sub(1);
                            for (i, &radix) in radixes.iter().enumerate() {
                                if ops.is_late() {
                                    // Every radix but the last is one the node
                                    // accepted when the kernel was initialized:
                                    // not 0. The last may be 0, the remainder
                                    // itself, which a select takes, dividing by
                                    // 1 in its place.
                                    let r = ops.int(&mut builder, i, radix);
                                    if i == last {
                                        let zero = builder.ins().icmp_imm(
                                            ir::condcodes::IntCC::Equal,
                                            r,
                                            0,
                                        );
                                        let one = builder.ins().uextend(types::I64, zero);
                                        let divisor = builder.ins().bor(r, one);
                                        let digit = builder.ins().urem(remainder, divisor);
                                        let digit = builder.ins().select(zero, remainder, digit);
                                        store_slot(
                                            &mut builder,
                                            buffer_ptr,
                                            output_slots[i],
                                            digit,
                                        );
                                    } else {
                                        let digit = builder.ins().urem(remainder, r);
                                        store_slot(
                                            &mut builder,
                                            buffer_ptr,
                                            output_slots[i],
                                            digit,
                                        );
                                        remainder = builder.ins().udiv(remainder, r);
                                    }
                                } else if radix == 0 {
                                    // Unbounded: output = remainder
                                    store_slot(
                                        &mut builder,
                                        buffer_ptr,
                                        output_slots[i],
                                        remainder,
                                    );
                                } else {
                                    let r = builder.ins().iconst(types::I64, radix as i64);
                                    let digit = builder.ins().urem(remainder, r);
                                    store_slot(&mut builder, buffer_ptr, output_slots[i], digit);
                                    remainder = builder.ins().udiv(remainder, r);
                                }
                            }
                        }
                        JitOp::Hash => {
                            let val = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let call = builder.ins().call(hash_func_ref, &[val]);
                            let result = builder.inst_results(call)[0];
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::SplitMix64 => {
                            let x0 = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let c_gamma = builder
                                .ins()
                                .iconst(types::I64, 0x9e3779b97f4a7c15u64 as i64);
                            let x1 = builder.ins().iadd(x0, c_gamma);
                            let s30 = builder.ins().ushr_imm(x1, 30);
                            let x2 = builder.ins().bxor(x1, s30);
                            let c_m1 = builder
                                .ins()
                                .iconst(types::I64, 0xbf58476d1ce4e5b9u64 as i64);
                            let x3 = builder.ins().imul(x2, c_m1);
                            let s27 = builder.ins().ushr_imm(x3, 27);
                            let x4 = builder.ins().bxor(x3, s27);
                            let c_m2 = builder
                                .ins()
                                .iconst(types::I64, 0x94d049bb133111ebu64 as i64);
                            let x5 = builder.ins().imul(x4, c_m2);
                            let s31 = builder.ins().ushr_imm(x5, 31);
                            let result = builder.ins().bxor(x5, s31);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::FairCoin => {
                            let x0 = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let c_gamma = builder
                                .ins()
                                .iconst(types::I64, 0x9e3779b97f4a7c15u64 as i64);
                            let x1 = builder.ins().iadd(x0, c_gamma);
                            let s30 = builder.ins().ushr_imm(x1, 30);
                            let x2 = builder.ins().bxor(x1, s30);
                            let c_m1 = builder
                                .ins()
                                .iconst(types::I64, 0xbf58476d1ce4e5b9u64 as i64);
                            let x3 = builder.ins().imul(x2, c_m1);
                            let s27 = builder.ins().ushr_imm(x3, 27);
                            let x4 = builder.ins().bxor(x3, s27);
                            let c_m2 = builder
                                .ins()
                                .iconst(types::I64, 0x94d049bb133111ebu64 as i64);
                            let x5 = builder.ins().imul(x4, c_m2);
                            let s31 = builder.ins().ushr_imm(x5, 31);
                            let h = builder.ins().bxor(x5, s31);
                            let one = builder.ins().iconst(types::I64, 1);
                            let result = builder.ins().band(h, one);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::CoinFlipConst(threshold) => {
                            let x = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let thr = ops.int(&mut builder, 0, *threshold);
                            let cmp =
                                builder
                                    .ins()
                                    .icmp(ir::condcodes::IntCC::UnsignedLessThan, x, thr);
                            let zero = builder.ins().iconst(types::I64, 0);
                            let one = builder.ins().iconst(types::I64, 1);
                            let result = builder.ins().select(cmp, one, zero);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::UnfairCoinConst(p_bits) => {
                            let x0 = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let c_gamma = builder
                                .ins()
                                .iconst(types::I64, 0x9e3779b97f4a7c15u64 as i64);
                            let x1 = builder.ins().iadd(x0, c_gamma);
                            let s30 = builder.ins().ushr_imm(x1, 30);
                            let x2 = builder.ins().bxor(x1, s30);
                            let c_m1 = builder
                                .ins()
                                .iconst(types::I64, 0xbf58476d1ce4e5b9u64 as i64);
                            let x3 = builder.ins().imul(x2, c_m1);
                            let s27 = builder.ins().ushr_imm(x3, 27);
                            let x4 = builder.ins().bxor(x3, s27);
                            let c_m2 = builder
                                .ins()
                                .iconst(types::I64, 0x94d049bb133111ebu64 as i64);
                            let x5 = builder.ins().imul(x4, c_m2);
                            let s31 = builder.ins().ushr_imm(x5, 31);
                            let h = builder.ins().bxor(x5, s31);

                            let fval = builder.ins().fcvt_from_uint(types::F64, h);
                            let max_f = builder.ins().f64const(u64::MAX as f64);
                            let unit = builder.ins().fdiv(fval, max_f);
                            let p_f = ops.float(&mut builder, 0, *p_bits);
                            let cmp =
                                builder
                                    .ins()
                                    .fcmp(ir::condcodes::FloatCC::LessThan, unit, p_f);
                            let zero = builder.ins().iconst(types::I64, 0);
                            let one = builder.ins().iconst(types::I64, 1);
                            let result = builder.ins().select(cmp, one, zero);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::ChanceConst(p_bits) => {
                            let x0 = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let c_gamma = builder
                                .ins()
                                .iconst(types::I64, 0x9e3779b97f4a7c15u64 as i64);
                            let x1 = builder.ins().iadd(x0, c_gamma);
                            let s30 = builder.ins().ushr_imm(x1, 30);
                            let x2 = builder.ins().bxor(x1, s30);
                            let c_m1 = builder
                                .ins()
                                .iconst(types::I64, 0xbf58476d1ce4e5b9u64 as i64);
                            let x3 = builder.ins().imul(x2, c_m1);
                            let s27 = builder.ins().ushr_imm(x3, 27);
                            let x4 = builder.ins().bxor(x3, s27);
                            let c_m2 = builder
                                .ins()
                                .iconst(types::I64, 0x94d049bb133111ebu64 as i64);
                            let x5 = builder.ins().imul(x4, c_m2);
                            let s31 = builder.ins().ushr_imm(x5, 31);
                            let h = builder.ins().bxor(x5, s31);

                            let fval = builder.ins().fcvt_from_uint(types::F64, h);
                            let max_f = builder.ins().f64const(u64::MAX as f64);
                            let unit = builder.ins().fdiv(fval, max_f);
                            let p_f = ops.float(&mut builder, 0, *p_bits);
                            let cmp =
                                builder
                                    .ins()
                                    .fcmp(ir::condcodes::FloatCC::LessThan, unit, p_f);
                            let zero_bits =
                                builder.ins().iconst(types::I64, 0.0_f64.to_bits() as i64);
                            let one_bits =
                                builder.ins().iconst(types::I64, 1.0_f64.to_bits() as i64);
                            let result = builder.ins().select(cmp, one_bits, zero_bits);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::ShuffleConst(feedback, size, min) => {
                            let val = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let fb = ops.int(&mut builder, 0, *feedback);
                            let sz = ops.int(&mut builder, 1, *size);
                            let mn = ops.int(&mut builder, 2, *min);
                            let call = builder.ins().call(shuffle_func_ref, &[val, fb, sz, mn]);
                            let result = builder.inst_results(call)[0];
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }

                        // --- f64 ops ---
                        JitOp::UnitInterval => {
                            // u64 → f64: input as f64 / u64::MAX as f64
                            let val = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let fval = builder.ins().fcvt_from_uint(types::F64, val);
                            let max_f = builder.ins().f64const(u64::MAX as f64);
                            let result = builder.ins().fdiv(fval, max_f);
                            store_slot_f64(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::F64ToU64
                        | JitOp::RoundToU64
                        | JitOp::FloorToU64
                        | JitOp::CeilToU64 => {
                            // NaN has no integer: the answer is `None`. Every
                            // number saturates, as `as` does.
                            let fval = load_slot_f64(&mut builder, buffer_ptr, input_slots[0]);
                            let nan =
                                builder
                                    .ins()
                                    .fcmp(ir::condcodes::FloatCC::Unordered, fval, fval);
                            exit_on_none(&mut builder, nan, step_idx);
                            let integral = match jit_op {
                                JitOp::RoundToU64 => round_half_away(&mut builder, fval),
                                JitOp::FloorToU64 => builder.ins().floor(fval),
                                JitOp::CeilToU64 => builder.ins().ceil(fval),
                                _ => fval,
                            };
                            let result = builder.ins().fcvt_to_uint_sat(types::I64, integral);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::ClampF64Const(min_bits, max_bits) => {
                            let fval = load_slot_f64(&mut builder, buffer_ptr, input_slots[0]);
                            let fmin = ops.float(&mut builder, 0, *min_bits);
                            let fmax = ops.float(&mut builder, 1, *max_bits);
                            let clamped = clamp_ir(&mut builder, fval, fmin, fmax);
                            store_slot_f64(&mut builder, buffer_ptr, output_slots[0], clamped);
                        }
                        JitOp::LerpConst(a_bits, b_bits) => {
                            // a + t * (b - a)
                            let t = load_slot_f64(&mut builder, buffer_ptr, input_slots[0]);
                            let a = ops.float(&mut builder, 0, *a_bits);
                            let b = ops.float(&mut builder, 1, *b_bits);
                            let diff = builder.ins().fsub(b, a);
                            let scaled = builder.ins().fmul(t, diff);
                            let result = builder.ins().fadd(a, scaled);
                            store_slot_f64(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::ScaleRangeConst(min_bits, range_bits) => {
                            // min + range * (input as f64 / u64::MAX as f64)
                            let val = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let fval = builder.ins().fcvt_from_uint(types::F64, val);
                            let max_f = builder.ins().f64const(u64::MAX as f64);
                            let t = builder.ins().fdiv(fval, max_f);
                            let fmin = ops.float(&mut builder, 0, *min_bits);
                            let frange = ops.float(&mut builder, 1, *range_bits);
                            let scaled = builder.ins().fmul(t, frange);
                            let result = builder.ins().fadd(fmin, scaled);
                            store_slot_f64(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::QuantizeConst(step_bits) => {
                            // round(val / step) * step
                            let fval = load_slot_f64(&mut builder, buffer_ptr, input_slots[0]);
                            let step = ops.float(&mut builder, 0, *step_bits);
                            let divided = builder.ins().fdiv(fval, step);
                            let rounded = round_half_away(&mut builder, divided);
                            let result = builder.ins().fmul(rounded, step);
                            store_slot_f64(&mut builder, buffer_ptr, output_slots[0], result);
                        }

                        JitOp::LutSampleConst(lut_ptr, lut_len) => {
                            // Extern call: jit_lut_sample(input_bits, lut_ptr, lut_len) -> f64 bits
                            let input = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let ptr_val = ops.int(&mut builder, 0, *lut_ptr);
                            let len_val = ops.int(&mut builder, 1, *lut_len);
                            let call = builder
                                .ins()
                                .call(lut_sample_func_ref, &[input, ptr_val, len_val]);
                            let result = builder.inst_results(call)[0];
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::DiscretizeConst(range_bits, buckets) => {
                            // min(clamp(input, 0.0, range) / range * buckets, buckets - 1),
                            // the node's body. Its declared constraints make the
                            // range positive and `buckets` at least one, so the
                            // `- 1` below cannot underflow.
                            let fval = load_slot_f64(&mut builder, buffer_ptr, input_slots[0]);
                            let fzero = builder.ins().f64const(0.0);
                            let frange = ops.float(&mut builder, 0, *range_bits);
                            let (fbuckets, max_bucket) = if ops.is_late() {
                                let n = ops.int(&mut builder, 1, *buckets);
                                let f = builder.ins().fcvt_from_uint(types::F64, n);
                                let last = builder.ins().iadd_imm(n, -1);
                                (f, last)
                            } else {
                                (
                                    builder.ins().f64const(*buckets as f64),
                                    builder.ins().iconst(types::I64, (*buckets - 1) as i64),
                                )
                            };
                            let clamped = clamp_ir(&mut builder, fval, fzero, frange);
                            let divided = builder.ins().fdiv(clamped, frange);
                            let scaled = builder.ins().fmul(divided, fbuckets);
                            let as_u64 = builder.ins().fcvt_to_uint_sat(types::I64, scaled);
                            let result = builder.ins().umin(as_u64, max_bucket);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }

                        JitOp::WeightedPickConst(
                            values_ptr,
                            biases_ptr,
                            primaries_ptr,
                            aliases_ptr,
                            n,
                        ) => {
                            // Extern call: jit_weighted_pick(input, values_ptr, biases_ptr, primaries_ptr, aliases_ptr, n)
                            let input = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let v_ptr = ops.int(&mut builder, 0, *values_ptr);
                            let b_ptr = ops.int(&mut builder, 1, *biases_ptr);
                            let p_ptr = ops.int(&mut builder, 2, *primaries_ptr);
                            let a_ptr = ops.int(&mut builder, 3, *aliases_ptr);
                            let n_val = ops.int(&mut builder, 4, *n);
                            let call = builder.ins().call(
                                weighted_pick_func_ref,
                                &[input, v_ptr, b_ptr, p_ptr, a_ptr, n_val],
                            );
                            let result = builder.inst_results(call)[0];
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }

                        JitOp::MathUnary(idx) => {
                            let input = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let func_ref = math_unary_refs[*idx as usize];
                            let call = builder.ins().call(func_ref, &[input]);
                            let result = builder.inst_results(call)[0];
                            // A round-number selector's helper answers NaN
                            // for `None`.
                            if jit_op.leaves_on_none() {
                                let fresult =
                                    builder
                                        .ins()
                                        .bitcast(types::F64, ir::MemFlags::new(), result);
                                let nan = builder.ins().fcmp(
                                    ir::condcodes::FloatCC::Unordered,
                                    fresult,
                                    fresult,
                                );
                                exit_on_none(&mut builder, nan, step_idx);
                            }
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }

                        JitOp::MathBinary(idx) => {
                            let a = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let b = load_slot(&mut builder, buffer_ptr, input_slots[1]);
                            let func_ref = math_binary_refs[*idx as usize];
                            let call = builder.ins().call(func_ref, &[a, b]);
                            let result = builder.inst_results(call)[0];
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }

                        JitOp::ToF64 => {
                            let val = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let fval = builder.ins().fcvt_from_uint(types::F64, val);
                            store_slot_f64(&mut builder, buffer_ptr, output_slots[0], fval);
                        }

                        // ── Register plane: one vector instruction per op ──
                        JitOp::RegBinOp(lane, arith) => {
                            let vt = reg_lane_type(*lane);
                            let a = load_reg128(&mut builder, buffer_ptr, input_slots[0], vt);
                            let b = load_reg128(&mut builder, buffer_ptr, input_slots[2], vt);
                            let is_float = matches!(*lane, 4 | 5);
                            let r = match (arith, is_float) {
                                (0, false) => builder.ins().iadd(a, b),
                                (1, false) => builder.ins().isub(a, b),
                                (2, false) => builder.ins().imul(a, b),
                                (0, true) => builder.ins().fadd(a, b),
                                (1, true) => builder.ins().fsub(a, b),
                                (2, true) => builder.ins().fmul(a, b),
                                _ => unreachable!("RegBinOp arith index out of range"),
                            };
                            store_reg128(&mut builder, buffer_ptr, output_slots[0], r);
                        }
                        JitOp::RegCopy => {
                            let v =
                                load_reg128(&mut builder, buffer_ptr, input_slots[0], types::I64X2);
                            store_reg128(&mut builder, buffer_ptr, output_slots[0], v);
                        }
                        JitOp::RegSplat(lane) => {
                            let vt = reg_lane_type(*lane);
                            let scalar = match *lane {
                                // Integer lanes: u64 slot reduced to lane width.
                                0 => {
                                    let v = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                                    builder.ins().ireduce(types::I8, v)
                                }
                                1 => {
                                    let v = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                                    builder.ins().ireduce(types::I16, v)
                                }
                                2 => {
                                    let v = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                                    builder.ins().ireduce(types::I32, v)
                                }
                                3 => load_slot(&mut builder, buffer_ptr, input_slots[0]),
                                // Float lanes: f64 slot, demoted for f32.
                                4 => {
                                    let f = load_slot_f64(&mut builder, buffer_ptr, input_slots[0]);
                                    builder.ins().fdemote(types::F32, f)
                                }
                                5 => load_slot_f64(&mut builder, buffer_ptr, input_slots[0]),
                                _ => unreachable!("RegSplat lane index out of range"),
                            };
                            let v = builder.ins().splat(vt, scalar);
                            store_reg128(&mut builder, buffer_ptr, output_slots[0], v);
                        }

                        // Two-wire u64 integer ops — pure Cranelift, no extern call
                        JitOp::U64Add2 => {
                            let a = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let b = load_slot(&mut builder, buffer_ptr, input_slots[1]);
                            let result = builder.ins().iadd(a, b);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::U64Sub2 => {
                            let a = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let b = load_slot(&mut builder, buffer_ptr, input_slots[1]);
                            let result = builder.ins().isub(a, b);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::U64Mul2 => {
                            let a = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let b = load_slot(&mut builder, buffer_ptr, input_slots[1]);
                            let result = builder.ins().imul(a, b);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::U64Div2 | JitOp::U64Mod2 => {
                            // A zero divisor has no quotient or remainder:
                            // the answer is `None`, tested before `udiv` and
                            // `urem`, which trap on one.
                            let a = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let b = load_slot(&mut builder, buffer_ptr, input_slots[1]);
                            let is_zero = builder.ins().icmp_imm(ir::condcodes::IntCC::Equal, b, 0);
                            exit_on_none(&mut builder, is_zero, step_idx);
                            let result = if matches!(jit_op, JitOp::U64Div2) {
                                builder.ins().udiv(a, b)
                            } else {
                                builder.ins().urem(a, b)
                            };
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::U64And => {
                            let a = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let b = load_slot(&mut builder, buffer_ptr, input_slots[1]);
                            let result = builder.ins().band(a, b);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::U64Or => {
                            let a = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let b = load_slot(&mut builder, buffer_ptr, input_slots[1]);
                            let result = builder.ins().bor(a, b);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::U64Xor => {
                            let a = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let b = load_slot(&mut builder, buffer_ptr, input_slots[1]);
                            let result = builder.ins().bxor(a, b);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::U64Shl => {
                            let a = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let b = load_slot(&mut builder, buffer_ptr, input_slots[1]);
                            let result = builder.ins().ishl(a, b);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::U64Shr => {
                            let a = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let b = load_slot(&mut builder, buffer_ptr, input_slots[1]);
                            let result = builder.ins().ushr(a, b);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::U64Not => {
                            let a = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let result = builder.ins().bnot(a);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::I64Div2 | JitOp::I64Mod2 => {
                            // A zero divisor, and `i64::MIN` by `-1`, whose
                            // quotient is past `i64::MAX`, have no answer:
                            // `None`, tested before `sdiv` and `srem`, which
                            // trap on both.
                            let a = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let b = load_slot(&mut builder, buffer_ptr, input_slots[1]);
                            let is_zero = builder.ins().icmp_imm(ir::condcodes::IntCC::Equal, b, 0);
                            let is_min =
                                builder
                                    .ins()
                                    .icmp_imm(ir::condcodes::IntCC::Equal, a, i64::MIN);
                            let is_neg_one =
                                builder.ins().icmp_imm(ir::condcodes::IntCC::Equal, b, -1);
                            let overflows = builder.ins().band(is_min, is_neg_one);
                            let no_answer = builder.ins().bor(is_zero, overflows);
                            exit_on_none(&mut builder, no_answer, step_idx);
                            let result = if matches!(jit_op, JitOp::I64Div2) {
                                builder.ins().sdiv(a, b)
                            } else {
                                builder.ins().srem(a, b)
                            };
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::I64Shr => {
                            let a = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let b = load_slot(&mut builder, buffer_ptr, input_slots[1]);
                            let result = builder.ins().sshr(a, b);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::I64Neg => {
                            let a = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let result = builder.ins().ineg(a);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::BoolNot => {
                            let a = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let result = builder.ins().bxor_imm(a, 1);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }

                        // Inline binary f64 arithmetic — pure Cranelift, no extern call
                        JitOp::F64Add => {
                            let a = load_slot_f64(&mut builder, buffer_ptr, input_slots[0]);
                            let b = load_slot_f64(&mut builder, buffer_ptr, input_slots[1]);
                            let result = builder.ins().fadd(a, b);
                            store_slot_f64(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::F64Sub => {
                            let a = load_slot_f64(&mut builder, buffer_ptr, input_slots[0]);
                            let b = load_slot_f64(&mut builder, buffer_ptr, input_slots[1]);
                            let result = builder.ins().fsub(a, b);
                            store_slot_f64(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::F64Neg => {
                            let a = load_slot_f64(&mut builder, buffer_ptr, input_slots[0]);
                            let result = builder.ins().fneg(a);
                            store_slot_f64(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::F64Mul => {
                            let a = load_slot_f64(&mut builder, buffer_ptr, input_slots[0]);
                            let b = load_slot_f64(&mut builder, buffer_ptr, input_slots[1]);
                            let result = builder.ins().fmul(a, b);
                            store_slot_f64(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::F64Div => {
                            // A zero divisor (either sign) has no quotient:
                            // the answer is `None`.
                            let a = load_slot_f64(&mut builder, buffer_ptr, input_slots[0]);
                            let b = load_slot_f64(&mut builder, buffer_ptr, input_slots[1]);
                            let zero = builder.ins().f64const(0.0);
                            let is_zero =
                                builder.ins().fcmp(ir::condcodes::FloatCC::Equal, b, zero);
                            exit_on_none(&mut builder, is_zero, step_idx);
                            let result = builder.ins().fdiv(a, b);
                            store_slot_f64(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::F64Mod => {
                            // A zero divisor has no remainder: the answer is
                            // `None`. Otherwise the body through its helper:
                            // Rust's `%` on floats.
                            let fb = load_slot_f64(&mut builder, buffer_ptr, input_slots[1]);
                            let zero = builder.ins().f64const(0.0);
                            let is_zero =
                                builder.ins().fcmp(ir::condcodes::FloatCC::Equal, fb, zero);
                            exit_on_none(&mut builder, is_zero, step_idx);
                            let a = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let b = load_slot(&mut builder, buffer_ptr, input_slots[1]);
                            let call = builder
                                .ins()
                                .call(math_binary_refs[F64_MOD_HELPER], &[a, b]);
                            let result = builder.inst_results(call)[0];
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }

                        JitOp::IsPositiveCheck { name_ptr, name_len } => {
                            // if input == 0: call jit_is_positive_fail (panics);
                            // else: store input → output.
                            // The branch splits to a fail block for the
                            // violation path; the merge reads through the
                            // common path after either branch completes.
                            let val = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let zero = builder.ins().iconst(types::I64, 0);
                            let is_zero =
                                builder.ins().icmp(ir::condcodes::IntCC::Equal, val, zero);
                            let fail_block = builder.create_block();
                            let ok_block = builder.create_block();
                            builder.ins().brif(is_zero, fail_block, &[], ok_block, &[]);

                            builder.switch_to_block(fail_block);
                            builder.seal_block(fail_block);
                            let np = builder.ins().iconst(types::I64, *name_ptr as i64);
                            let nl = builder.ins().iconst(types::I64, *name_len as i64);
                            let _ = builder.ins().call(is_positive_fail_ref, &[val, np, nl]);
                            // Extern panics — this is unreachable. Jump to
                            // ok_block to keep the IR well-formed; the
                            // branch never runs in practice.
                            builder.ins().jump(ok_block, &[]);

                            builder.switch_to_block(ok_block);
                            builder.seal_block(ok_block);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], val);
                        }

                        JitOp::InRangeCheck(lo, hi) => {
                            // if input < lo || input > hi: call
                            // jit_in_range_fail (panics); else store
                            // input → output.
                            let val = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let lo_v = ops.int(&mut builder, 0, *lo);
                            let hi_v = ops.int(&mut builder, 1, *hi);
                            let below = builder.ins().icmp(
                                ir::condcodes::IntCC::UnsignedLessThan,
                                val,
                                lo_v,
                            );
                            let above = builder.ins().icmp(
                                ir::condcodes::IntCC::UnsignedGreaterThan,
                                val,
                                hi_v,
                            );
                            let out_of_range = builder.ins().bor(below, above);

                            let fail_block = builder.create_block();
                            let ok_block = builder.create_block();
                            builder
                                .ins()
                                .brif(out_of_range, fail_block, &[], ok_block, &[]);

                            builder.switch_to_block(fail_block);
                            builder.seal_block(fail_block);
                            let _ = builder.ins().call(in_range_fail_ref, &[val, lo_v, hi_v]);
                            builder.ins().jump(ok_block, &[]);

                            builder.switch_to_block(ok_block);
                            builder.seal_block(ok_block);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], val);
                        }

                        JitOp::IsOneOfCheck {
                            allowed,
                            set_ptr,
                            set_len,
                        } => {
                            // Unroll the allow-list as N inline eq
                            // comparisons OR'd together. Fast-path is
                            // 1–8 values (the common case); pathologically
                            // large allow-lists still JIT but cost N
                            // comparisons per cycle.
                            let val = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let mut any_match = builder.ins().iconst(types::I8, 0);
                            for allow in allowed.iter() {
                                let c = builder.ins().iconst(types::I64, *allow as i64);
                                let eq = builder.ins().icmp(ir::condcodes::IntCC::Equal, val, c);
                                any_match = builder.ins().bor(any_match, eq);
                            }
                            let fail_block = builder.create_block();
                            let ok_block = builder.create_block();
                            // If any_match == 0 (no equality hit),
                            // branch to the fail extern. Otherwise
                            // jump straight to ok_block.
                            builder
                                .ins()
                                .brif(any_match, ok_block, &[], fail_block, &[]);

                            builder.switch_to_block(fail_block);
                            builder.seal_block(fail_block);
                            let sp = builder.ins().iconst(types::I64, *set_ptr as i64);
                            let sl = builder.ins().iconst(types::I64, *set_len as i64);
                            let _ = builder.ins().call(is_one_of_fail_ref, &[val, sp, sl]);
                            builder.ins().jump(ok_block, &[]);

                            builder.switch_to_block(ok_block);
                            builder.seal_block(ok_block);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], val);
                        }

                        JitOp::U64Cmp(cc) => {
                            let a = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let b = load_slot(&mut builder, buffer_ptr, input_slots[1]);
                            let cmp = builder.ins().icmp(*cc, a, b);
                            let zero = builder.ins().iconst(types::I64, 0);
                            let one = builder.ins().iconst(types::I64, 1);
                            let result = builder.ins().select(cmp, one, zero);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::F64Cmp(cc) => {
                            let a = load_slot_f64(&mut builder, buffer_ptr, input_slots[0]);
                            let b = load_slot_f64(
                                &mut builder,
                                buffer_ptr,
                                if input_slots.len() > 1 {
                                    input_slots[1]
                                } else {
                                    input_slots[0]
                                },
                            );
                            let cmp = builder.ins().fcmp(*cc, a, b);
                            let zero = builder.ins().iconst(types::I64, 0);
                            let one = builder.ins().iconst(types::I64, 1);
                            let result = builder.ins().select(cmp, one, zero);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::SelectU64 => {
                            let cond = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let a = load_slot(
                                &mut builder,
                                buffer_ptr,
                                if input_slots.len() > 1 {
                                    input_slots[1]
                                } else {
                                    input_slots[0]
                                },
                            );
                            let b = load_slot(
                                &mut builder,
                                buffer_ptr,
                                if input_slots.len() > 2 {
                                    input_slots[2]
                                } else {
                                    input_slots[0]
                                },
                            );
                            let zero = builder.ins().iconst(types::I64, 0);
                            let is_nonzero =
                                builder
                                    .ins()
                                    .icmp(ir::condcodes::IntCC::NotEqual, cond, zero);
                            let result = builder.ins().select(is_nonzero, a, b);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::SelectF64 => {
                            let cond = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let a = load_slot_f64(
                                &mut builder,
                                buffer_ptr,
                                if input_slots.len() > 1 {
                                    input_slots[1]
                                } else {
                                    input_slots[0]
                                },
                            );
                            let b = load_slot_f64(
                                &mut builder,
                                buffer_ptr,
                                if input_slots.len() > 2 {
                                    input_slots[2]
                                } else {
                                    input_slots[0]
                                },
                            );
                            let zero = builder.ins().iconst(types::I64, 0);
                            let is_nonzero =
                                builder
                                    .ins()
                                    .icmp(ir::condcodes::IntCC::NotEqual, cond, zero);
                            let result = builder.ins().select(is_nonzero, a, b);
                            store_slot_f64(&mut builder, buffer_ptr, output_slots[0], result);
                        }

                        JitOp::I64ToF64 => {
                            let val = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let fval = builder.ins().fcvt_from_sint(types::F64, val);
                            store_slot_f64(&mut builder, buffer_ptr, output_slots[0], fval);
                        }
                        JitOp::ToBool => {
                            let val = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let zero = builder.ins().iconst(types::I64, 0);
                            let one = builder.ins().iconst(types::I64, 1);
                            let cmp = builder
                                .ins()
                                .icmp(ir::condcodes::IntCC::NotEqual, val, zero);
                            let result = builder.ins().select(cmp, one, zero);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::ConstU64(v) | JitOp::ConstF64(v) => {
                            let result = ops.int(&mut builder, 0, *v);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::HashRangeConst(max) => {
                            let input = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let c_gamma = builder
                                .ins()
                                .iconst(types::I64, 0x9e3779b97f4a7c15u64 as i64);
                            let x1 = builder.ins().iadd(input, c_gamma);
                            let s30 = builder.ins().ushr_imm(x1, 30);
                            let x2 = builder.ins().bxor(x1, s30);
                            let c_m1 = builder
                                .ins()
                                .iconst(types::I64, 0xbf58476d1ce4e5b9u64 as i64);
                            let x3 = builder.ins().imul(x2, c_m1);
                            let s27 = builder.ins().ushr_imm(x3, 27);
                            let x4 = builder.ins().bxor(x3, s27);
                            let c_m2 = builder
                                .ins()
                                .iconst(types::I64, 0x94d049bb133111ebu64 as i64);
                            let x5 = builder.ins().imul(x4, c_m2);
                            let s31 = builder.ins().ushr_imm(x5, 31);
                            let h = builder.ins().bxor(x5, s31);
                            // `max` is not zero (`classify_node`).
                            let m = ops.int(&mut builder, 0, *max);
                            let rem = builder.ins().urem(h, m);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], rem);
                        }
                        JitOp::HashIntervalConst(min_bits, max_bits) => {
                            let input = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let c_gamma = builder
                                .ins()
                                .iconst(types::I64, 0x9e3779b97f4a7c15u64 as i64);
                            let x1 = builder.ins().iadd(input, c_gamma);
                            let s30 = builder.ins().ushr_imm(x1, 30);
                            let x2 = builder.ins().bxor(x1, s30);
                            let c_m1 = builder
                                .ins()
                                .iconst(types::I64, 0xbf58476d1ce4e5b9u64 as i64);
                            let x3 = builder.ins().imul(x2, c_m1);
                            let s27 = builder.ins().ushr_imm(x3, 27);
                            let x4 = builder.ins().bxor(x3, s27);
                            let c_m2 = builder
                                .ins()
                                .iconst(types::I64, 0x94d049bb133111ebu64 as i64);
                            let x5 = builder.ins().imul(x4, c_m2);
                            let s31 = builder.ins().ushr_imm(x5, 31);
                            let h = builder.ins().bxor(x5, s31);

                            let h_f = builder.ins().fcvt_from_uint(types::F64, h);
                            let denom = builder.ins().f64const(u64::MAX as f64);
                            let unit = builder.ins().fdiv(h_f, denom);
                            let (span, min_val) = if ops.is_late() {
                                let lo = ops.float(&mut builder, 0, *min_bits);
                                let hi = ops.float(&mut builder, 1, *max_bits);
                                (builder.ins().fsub(hi, lo), lo)
                            } else {
                                let min_f = f64::from_bits(*min_bits);
                                let max_f = f64::from_bits(*max_bits);
                                (
                                    builder.ins().f64const(max_f - min_f),
                                    builder.ins().f64const(min_f),
                                )
                            };
                            let scaled = builder.ins().fmul(unit, span);
                            let res_f = builder.ins().fadd(min_val, scaled);
                            let res = builder
                                .ins()
                                .bitcast(types::I64, ir::MemFlags::new(), res_f);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], res);
                        }
                        JitOp::InvLerpConst(a_bits, b_bits) => {
                            let input = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let in_f =
                                builder
                                    .ins()
                                    .bitcast(types::F64, ir::MemFlags::new(), input);
                            // The body's operations in its order: the reciprocal
                            // of the span (infinite for an empty one), the
                            // product, the clamp.
                            let (a_val, inv_span) = if ops.is_late() {
                                let a = ops.float(&mut builder, 0, *a_bits);
                                let b = ops.float(&mut builder, 1, *b_bits);
                                let span = builder.ins().fsub(b, a);
                                let one = builder.ins().f64const(1.0);
                                (a, builder.ins().fdiv(one, span))
                            } else {
                                let a_f = f64::from_bits(*a_bits);
                                let b_f = f64::from_bits(*b_bits);
                                (
                                    builder.ins().f64const(a_f),
                                    builder.ins().f64const(1.0 / (b_f - a_f)),
                                )
                            };
                            let diff = builder.ins().fsub(in_f, a_val);
                            let t = builder.ins().fmul(diff, inv_span);
                            let zero = builder.ins().f64const(0.0);
                            let one = builder.ins().f64const(1.0);
                            let res_f = clamp_ir(&mut builder, t, zero, one);
                            let res = builder
                                .ins()
                                .bitcast(types::I64, ir::MemFlags::new(), res_f);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], res);
                        }
                        JitOp::RemapConst(in_min_bits, in_max_bits, out_min_bits, out_max_bits) => {
                            let input = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let in_f =
                                builder
                                    .ins()
                                    .bitcast(types::F64, ir::MemFlags::new(), input);
                            // The body's operations in its order: a division by
                            // the span (not a product with its reciprocal, which
                            // differs in the last bit), then the affine step.
                            let (in_span_val, in_min_val, out_min_val, out_span_val) =
                                if ops.is_late() {
                                    let in_min = ops.float(&mut builder, 0, *in_min_bits);
                                    let in_max = ops.float(&mut builder, 1, *in_max_bits);
                                    let out_min = ops.float(&mut builder, 2, *out_min_bits);
                                    let out_max = ops.float(&mut builder, 3, *out_max_bits);
                                    (
                                        builder.ins().fsub(in_max, in_min),
                                        in_min,
                                        out_min,
                                        builder.ins().fsub(out_max, out_min),
                                    )
                                } else {
                                    let in_min = f64::from_bits(*in_min_bits);
                                    let in_max = f64::from_bits(*in_max_bits);
                                    let out_min = f64::from_bits(*out_min_bits);
                                    let out_max = f64::from_bits(*out_max_bits);
                                    (
                                        builder.ins().f64const(in_max - in_min),
                                        builder.ins().f64const(in_min),
                                        builder.ins().f64const(out_min),
                                        builder.ins().f64const(out_max - out_min),
                                    )
                                };
                            let diff = builder.ins().fsub(in_f, in_min_val);
                            let t = builder.ins().fdiv(diff, in_span_val);
                            let scaled = builder.ins().fmul(t, out_span_val);
                            let res_f = builder.ins().fadd(out_min_val, scaled);
                            let res = builder
                                .ins()
                                .bitcast(types::I64, ir::MemFlags::new(), res_f);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], res);
                        }
                        JitOp::EpochOffsetConst(base) => {
                            let val = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let b = ops.int(&mut builder, 0, *base);
                            let res = builder.ins().iadd(val, b);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], res);
                        }
                        JitOp::EpochScaleConst(factor) => {
                            let val = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let f = ops.int(&mut builder, 0, *factor);
                            let res = builder.ins().imul(val, f);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], res);
                        }
                        JitOp::ThreadId => {
                            let call = builder.ins().call(thread_id_func_ref, &[]);
                            let res = builder.inst_results(call)[0];
                            store_slot(&mut builder, buffer_ptr, output_slots[0], res);
                        }
                        JitOp::CurrentEpochMillis => {
                            let call = builder.ins().call(current_epoch_millis_func_ref, &[]);
                            let res = builder.inst_results(call)[0];
                            store_slot(&mut builder, buffer_ptr, output_slots[0], res);
                        }
                        JitOp::Perlin1dConst(perm_ptr, freq_bits) => {
                            let input = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let p = ops.int(&mut builder, 0, *perm_ptr);
                            let fb = ops.int(&mut builder, 1, *freq_bits);
                            let call = builder.ins().call(perlin_1d_func_ref, &[input, p, fb]);
                            let res = builder.inst_results(call)[0];
                            store_slot(&mut builder, buffer_ptr, output_slots[0], res);
                        }
                        JitOp::Perlin2dConst(perm_ptr, freq_bits) => {
                            let x = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let y = load_slot(&mut builder, buffer_ptr, input_slots[1]);
                            let p = ops.int(&mut builder, 0, *perm_ptr);
                            let fb = ops.int(&mut builder, 1, *freq_bits);
                            let call = builder.ins().call(perlin_2d_func_ref, &[x, y, p, fb]);
                            let res = builder.inst_results(call)[0];
                            store_slot(&mut builder, buffer_ptr, output_slots[0], res);
                        }
                        JitOp::Simplex2dConst(perm_ptr, freq_bits) => {
                            let x = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let y = load_slot(&mut builder, buffer_ptr, input_slots[1]);
                            let p = ops.int(&mut builder, 0, *perm_ptr);
                            let fb = ops.int(&mut builder, 1, *freq_bits);
                            let call = builder.ins().call(simplex_2d_func_ref, &[x, y, p, fb]);
                            let res = builder.inst_results(call)[0];
                            store_slot(&mut builder, buffer_ptr, output_slots[0], res);
                        }
                        JitOp::FractalNoise1dConst(perm_ptr, freq_bits, octaves) => {
                            let input = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let p = ops.int(&mut builder, 0, *perm_ptr);
                            let fb = ops.int(&mut builder, 1, *freq_bits);
                            let oct = ops.int(&mut builder, 2, *octaves);
                            let call = builder
                                .ins()
                                .call(fractal_noise_1d_func_ref, &[input, p, fb, oct]);
                            let res = builder.inst_results(call)[0];
                            store_slot(&mut builder, buffer_ptr, output_slots[0], res);
                        }
                        JitOp::FractalNoise2dConst(perm_ptr, freq_bits, octaves) => {
                            let x = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let y = load_slot(&mut builder, buffer_ptr, input_slots[1]);
                            let p = ops.int(&mut builder, 0, *perm_ptr);
                            let fb = ops.int(&mut builder, 1, *freq_bits);
                            let oct = ops.int(&mut builder, 2, *octaves);
                            let call = builder
                                .ins()
                                .call(fractal_noise_2d_func_ref, &[x, y, p, fb, oct]);
                            let res = builder.inst_results(call)[0];
                            store_slot(&mut builder, buffer_ptr, output_slots[0], res);
                        }
                        JitOp::CycleWalkConst(range, half_bits, keys) => {
                            let mut args = vec![
                                load_slot(&mut builder, buffer_ptr, input_slots[0]),
                                ops.int(&mut builder, 0, *range),
                                ops.int(&mut builder, 1, *half_bits),
                            ];
                            for (k, &key) in keys.iter().enumerate() {
                                args.push(ops.int(&mut builder, 2 + k, key));
                            }
                            let call = builder.ins().call(cycle_walk_func_ref, &args);
                            let res = builder.inst_results(call)[0];
                            store_slot(&mut builder, buffer_ptr, output_slots[0], res);
                        }

                        JitOp::VariadicSum => {
                            if input_slots.is_empty() {
                                let zero = builder.ins().iconst(types::I64, 0);
                                store_slot(&mut builder, buffer_ptr, output_slots[0], zero);
                            } else {
                                let mut acc = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                                for &slot in &input_slots[1..] {
                                    let v = load_slot(&mut builder, buffer_ptr, slot);
                                    acc = builder.ins().iadd(acc, v);
                                }
                                store_slot(&mut builder, buffer_ptr, output_slots[0], acc);
                            }
                        }
                        JitOp::VariadicProduct => {
                            if input_slots.is_empty() {
                                let one = builder.ins().iconst(types::I64, 1);
                                store_slot(&mut builder, buffer_ptr, output_slots[0], one);
                            } else {
                                let mut acc = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                                for &slot in &input_slots[1..] {
                                    let v = load_slot(&mut builder, buffer_ptr, slot);
                                    acc = builder.ins().imul(acc, v);
                                }
                                store_slot(&mut builder, buffer_ptr, output_slots[0], acc);
                            }
                        }
                        JitOp::VariadicMin => {
                            if input_slots.is_empty() {
                                // A program cannot call `min()`: the node
                                // declares `variadic_min = 1`, and the build
                                // refuses no arguments. A node a host builds
                                // with none folds nothing from `u64::MAX`, as
                                // its body does.
                                let ident = builder.ins().iconst(types::I64, u64::MAX as i64);
                                store_slot(&mut builder, buffer_ptr, output_slots[0], ident);
                            } else {
                                let mut acc = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                                for &slot in &input_slots[1..] {
                                    let v = load_slot(&mut builder, buffer_ptr, slot);
                                    let cmp = builder.ins().icmp(
                                        ir::condcodes::IntCC::UnsignedLessThan,
                                        v,
                                        acc,
                                    );
                                    acc = builder.ins().select(cmp, v, acc);
                                }
                                store_slot(&mut builder, buffer_ptr, output_slots[0], acc);
                            }
                        }
                        JitOp::VariadicMax => {
                            if input_slots.is_empty() {
                                let zero = builder.ins().iconst(types::I64, 0);
                                store_slot(&mut builder, buffer_ptr, output_slots[0], zero);
                            } else {
                                let mut acc = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                                for &slot in &input_slots[1..] {
                                    let v = load_slot(&mut builder, buffer_ptr, slot);
                                    let cmp = builder.ins().icmp(
                                        ir::condcodes::IntCC::UnsignedGreaterThan,
                                        v,
                                        acc,
                                    );
                                    acc = builder.ins().select(cmp, v, acc);
                                }
                                store_slot(&mut builder, buffer_ptr, output_slots[0], acc);
                            }
                        }
                        JitOp::VariadicMinI64 | JitOp::VariadicMaxI64 => {
                            // The signed fold over the words; no inputs
                            // (a host's node only) is the fold's start,
                            // as the body's.
                            let (cc, start) = if matches!(jit_op, JitOp::VariadicMinI64) {
                                (ir::condcodes::IntCC::SignedLessThan, i64::MAX)
                            } else {
                                (ir::condcodes::IntCC::SignedGreaterThan, i64::MIN)
                            };
                            let mut acc = match input_slots.first() {
                                Some(&slot) => load_slot(&mut builder, buffer_ptr, slot),
                                None => builder.ins().iconst(types::I64, start),
                            };
                            for &slot in input_slots.iter().skip(1) {
                                let v = load_slot(&mut builder, buffer_ptr, slot);
                                let cmp = builder.ins().icmp(cc, v, acc);
                                acc = builder.ins().select(cmp, v, acc);
                            }
                            store_slot(&mut builder, buffer_ptr, output_slots[0], acc);
                        }
                        JitOp::VariadicSumF64 | JitOp::VariadicProductF64 => {
                            // Left to right from the first input, as the
                            // body's `reduce`: no reassociation, and a
                            // lone input is itself, `-0.0` included.
                            let sum = matches!(jit_op, JitOp::VariadicSumF64);
                            let mut acc = match input_slots.first() {
                                Some(&slot) => load_slot_f64(&mut builder, buffer_ptr, slot),
                                None => builder.ins().f64const(if sum { 0.0 } else { 1.0 }),
                            };
                            for &slot in input_slots.iter().skip(1) {
                                let v = load_slot_f64(&mut builder, buffer_ptr, slot);
                                acc = if sum {
                                    builder.ins().fadd(acc, v)
                                } else {
                                    builder.ins().fmul(acc, v)
                                };
                            }
                            store_slot_f64(&mut builder, buffer_ptr, output_slots[0], acc);
                        }
                        JitOp::VariadicMinF64 | JitOp::VariadicMaxF64 => {
                            // `fmin` / `fmax` are IEEE 754 `minimum` /
                            // `maximum`, as the body's fold is.
                            let min = matches!(jit_op, JitOp::VariadicMinF64);
                            let mut acc = match input_slots.first() {
                                Some(&slot) => load_slot_f64(&mut builder, buffer_ptr, slot),
                                None => builder.ins().f64const(if min {
                                    f64::INFINITY
                                } else {
                                    f64::NEG_INFINITY
                                }),
                            };
                            for &slot in input_slots.iter().skip(1) {
                                let v = load_slot_f64(&mut builder, buffer_ptr, slot);
                                acc = if min {
                                    builder.ins().fmin(acc, v)
                                } else {
                                    builder.ins().fmax(acc, v)
                                };
                            }
                            store_slot_f64(&mut builder, buffer_ptr, output_slots[0], acc);
                        }

                        JitOp::CeilToMultiple | JitOp::MultiplesAtLeast => {
                            // A multiple of zero covers nothing: the answer is
                            // `None`, tested before `div_ceil` divides.
                            let val = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let m = load_slot(&mut builder, buffer_ptr, input_slots[1]);
                            let is_zero = builder.ins().icmp_imm(ir::condcodes::IntCC::Equal, m, 0);
                            exit_on_none(&mut builder, is_zero, step_idx);
                            let one = builder.ins().iconst(types::I64, 1);
                            // `div_ceil` without the sum that overflows near
                            // the top.
                            let count = div_ceil(&mut builder, val, m, one);
                            let result = if matches!(jit_op, JitOp::CeilToMultiple) {
                                // The multiple itself, which is `None` past
                                // `u64::MAX`: the high word of the product is
                                // not zero.
                                let high = builder.ins().umulhi(count, m);
                                let overflows =
                                    builder
                                        .ins()
                                        .icmp_imm(ir::condcodes::IntCC::NotEqual, high, 0);
                                exit_on_none(&mut builder, overflows, step_idx);
                                builder.ins().imul(count, m)
                            } else {
                                count
                            };
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::CheckedAdd | JitOp::CheckedSub | JitOp::CheckedMul => {
                            // The exact answer, or `None` when it is outside
                            // `u64`: a sum that wrapped is below an addend, a
                            // difference below zero has `a < b`, and a product
                            // past the top has a high word.
                            let a = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let b = load_slot(&mut builder, buffer_ptr, input_slots[1]);
                            let (result, out_of_range) = match jit_op {
                                JitOp::CheckedAdd => {
                                    let sum = builder.ins().iadd(a, b);
                                    let wrapped = builder.ins().icmp(
                                        ir::condcodes::IntCC::UnsignedLessThan,
                                        sum,
                                        a,
                                    );
                                    (sum, wrapped)
                                }
                                JitOp::CheckedSub => {
                                    let below = builder.ins().icmp(
                                        ir::condcodes::IntCC::UnsignedLessThan,
                                        a,
                                        b,
                                    );
                                    (builder.ins().isub(a, b), below)
                                }
                                _ => {
                                    let high = builder.ins().umulhi(a, b);
                                    let past = builder.ins().icmp_imm(
                                        ir::condcodes::IntCC::NotEqual,
                                        high,
                                        0,
                                    );
                                    (builder.ins().imul(a, b), past)
                                }
                            };
                            exit_on_none(&mut builder, out_of_range, step_idx);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }

                        JitOp::BlendConst(mix_bits) => {
                            // The body reinterprets both inputs' bits as f64
                            // and returns the mix's bits (`blend` in
                            // polydat-nodes `probability.rs`); the lowering does the
                            // same, not a numeric conversion.
                            let a = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let b = load_slot(&mut builder, buffer_ptr, input_slots[1]);
                            let fa = builder.ins().bitcast(types::F64, ir::MemFlags::new(), a);
                            let fb = builder.ins().bitcast(types::F64, ir::MemFlags::new(), b);
                            let mix_val = ops.float(&mut builder, 0, *mix_bits);
                            let one = builder.ins().f64const(1.0);
                            let one_minus_mix = builder.ins().fsub(one, mix_val);
                            let a_part = builder.ins().fmul(fa, one_minus_mix);
                            let b_part = builder.ins().fmul(fb, mix_val);
                            let sum = builder.ins().fadd(a_part, b_part);
                            let result =
                                builder.ins().bitcast(types::I64, ir::MemFlags::new(), sum);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::LfsrStepConst(feedback) => {
                            let val = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let feedback = ops.int(&mut builder, 0, *feedback);
                            let one = builder.ins().iconst(types::I64, 1);
                            let zero = builder.ins().iconst(types::I64, 0);
                            let shifted = builder.ins().ushr(val, one);
                            let lsb = builder.ins().band(val, one);
                            let is_odd =
                                builder
                                    .ins()
                                    .icmp(ir::condcodes::IntCC::NotEqual, lsb, zero);
                            let fb_mask = builder.ins().select(is_odd, feedback, zero);
                            let result = builder.ins().bxor(shifted, fb_mask);
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::PcgConst(seed, stream) => {
                            let input = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let s = ops.int(&mut builder, 0, *seed);
                            let st = ops.int(&mut builder, 1, *stream);
                            let call = builder.ins().call(pcg_func_ref, &[input, s, st]);
                            let result = builder.inst_results(call)[0];
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::PcgStreamConst(seed) => {
                            let input = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let st = load_slot(&mut builder, buffer_ptr, input_slots[1]);
                            let s = ops.int(&mut builder, 0, *seed);
                            let call = builder.ins().call(pcg_stream_func_ref, &[input, st, s]);
                            let result = builder.inst_results(call)[0];
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }
                        JitOp::NOfConst(n, m) => {
                            let input = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let n_val = ops.int(&mut builder, 0, *n);
                            let m_val = ops.int(&mut builder, 1, *m);
                            let call = builder.ins().call(n_of_func_ref, &[input, n_val, m_val]);
                            let result = builder.inst_results(call)[0];
                            store_slot(&mut builder, buffer_ptr, output_slots[0], result);
                        }

                        JitOp::SlotCall { kit, scratch_base } => {
                            emit_slot_call(
                                &mut builder,
                                buffer_ptr,
                                scratch_ptr,
                                slot_call_ref,
                                kit,
                                *scratch_base,
                                input_slots,
                                output_slots,
                                on_none(step_idx),
                            );
                        }

                        JitOp::Convert {
                            from,
                            to,
                            kit,
                            scratch_base,
                        } => {
                            emit_conversion(
                                &mut builder,
                                buffer_ptr,
                                input_slots[0],
                                output_slots[0],
                                *from,
                                *to,
                                |builder| {
                                    emit_slot_call(
                                        builder,
                                        buffer_ptr,
                                        scratch_ptr,
                                        slot_call_ref,
                                        kit,
                                        *scratch_base,
                                        input_slots,
                                        output_slots,
                                        on_none(step_idx),
                                    )
                                },
                            );
                        }

                        JitOp::U64ToStr { scratch_base }
                        | JitOp::I64ToStr { scratch_base }
                        | JitOp::F64ToStr { scratch_base } => {
                            // The helper writes the digits into the step's entry
                            // and publishes the pair into the output slots.
                            let func = match jit_op {
                                JitOp::U64ToStr { .. } => u64_to_str_ref,
                                JitOp::I64ToStr { .. } => i64_to_str_ref,
                                _ => f64_to_str_ref,
                            };
                            let value = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let base_v = builder.ins().iconst(types::I64, *scratch_base as i64);
                            let out_v = builder.ins().iconst(types::I64, output_slots[0] as i64);
                            builder
                                .ins()
                                .call(func, &[scratch_ptr, base_v, buffer_ptr, out_v, value]);
                        }
                        JitOp::JsonToStr { scratch_base } => {
                            let ptr = load_slot(&mut builder, buffer_ptr, input_slots[0]);
                            let len = load_slot(&mut builder, buffer_ptr, input_slots[1]);
                            let base_v = builder.ins().iconst(types::I64, *scratch_base as i64);
                            let out_v = builder.ins().iconst(types::I64, output_slots[0] as i64);
                            builder.ins().call(
                                json_to_str_ref,
                                &[scratch_ptr, base_v, buffer_ptr, out_v, ptr, len],
                            );
                        }
                        JitOp::StrConcat { scratch_base } => {
                            // The input pairs go into the frame in order; the
                            // helper appends each one's bytes into the entry.
                            let n_words = input_slots.len();
                            let frame = builder.create_sized_stack_slot(ir::StackSlotData::new(
                                ir::StackSlotKind::ExplicitSlot,
                                (n_words.max(1) * 8) as u32,
                                3,
                            ));
                            for (k, &s) in input_slots.iter().enumerate() {
                                let v = load_slot(&mut builder, buffer_ptr, s);
                                builder.ins().stack_store(v, frame, (k * 8) as i32);
                            }
                            let pairs_ptr = builder.ins().stack_addr(types::I64, frame, 0);
                            let n_v = builder.ins().iconst(types::I64, (n_words / 2) as i64);
                            let base_v = builder.ins().iconst(types::I64, *scratch_base as i64);
                            let out_v = builder.ins().iconst(types::I64, output_slots[0] as i64);
                            builder.ins().call(
                                str_concat_ref,
                                &[scratch_ptr, base_v, buffer_ptr, out_v, pairs_ptr, n_v],
                            );
                        }

                        JitOp::VecProduce { kind, scratch_base } => {
                            // The helper runs the node's body over the input
                            // words and publishes the pair from the step's
                            // entry.
                            let func = func_of(&vec_producer_refs, *kind);
                            let base_v = builder.ins().iconst(types::I64, *scratch_base as i64);
                            let out_v = builder.ins().iconst(types::I64, output_slots[0] as i64);
                            let words = load_words(&mut builder, buffer_ptr, input_slots, 4);
                            let mut args = vec![scratch_ptr, base_v, buffer_ptr, out_v];
                            args.extend(words);
                            builder.ins().call(func, &args);
                        }
                        JitOp::VecReduce(kind) => {
                            let func = func_of(&vec_reducer_refs, *kind);
                            let words = load_words(&mut builder, buffer_ptr, input_slots, 4);
                            let call = builder.ins().call(func, &words);
                            let bits = builder.inst_results(call)[0];
                            store_slot(&mut builder, buffer_ptr, output_slots[0], bits);
                        }
                        JitOp::RegLane(kind) => {
                            let func = func_of(&reg_lane_refs, *kind);
                            let words = load_words(&mut builder, buffer_ptr, input_slots, 3);
                            let call = builder.ins().call(func, &words);
                            let word = builder.inst_results(call)[0];
                            store_slot(&mut builder, buffer_ptr, output_slots[0], word);
                        }
                        JitOp::RegProduce(kind) => {
                            let func = func_of(&reg_producer_refs, *kind);
                            let out_v = builder.ins().iconst(types::I64, output_slots[0] as i64);
                            let words = load_words(&mut builder, buffer_ptr, input_slots, 4);
                            let mut args = vec![buffer_ptr, out_v];
                            args.extend(words);
                            builder.ins().call(func, &args);
                        }
                        JitOp::RegDotF32 => {
                            // The products at f32 precision, then the fixed
                            // tree ((p0+p1)+(p2+p3)) at f32, then widened: the
                            // node's body, operation for operation.
                            let a =
                                load_reg128(&mut builder, buffer_ptr, input_slots[0], types::F32X4);
                            let b =
                                load_reg128(&mut builder, buffer_ptr, input_slots[2], types::F32X4);
                            let p = builder.ins().fmul(a, b);
                            let p0 = builder.ins().extractlane(p, 0);
                            let p1 = builder.ins().extractlane(p, 1);
                            let p2 = builder.ins().extractlane(p, 2);
                            let p3 = builder.ins().extractlane(p, 3);
                            let s01 = builder.ins().fadd(p0, p1);
                            let s23 = builder.ins().fadd(p2, p3);
                            let s = builder.ins().fadd(s01, s23);
                            let wide = builder.ins().fpromote(types::F64, s);
                            store_slot_f64(&mut builder, buffer_ptr, output_slots[0], wide);
                        }
                        JitOp::RegShuffleConst(mask) => {
                            // Output byte i is input byte mask[i]: the word's
                            // bytes lie in memory in little-endian order, which
                            // is the order `shuffle` numbers its lanes.
                            let x =
                                load_reg128(&mut builder, buffer_ptr, input_slots[0], types::I8X16);
                            let r = if ops.late.is_some() {
                                // A mask fixed at initialization: its two
                                // packed words, read from their slots, are
                                // the lanes of the index vector `swizzle`
                                // takes, each entry below 16 (the node
                                // refuses any other when the kernel is
                                // initialized).
                                let lo = ops.int(&mut builder, 0, 0);
                                let hi = ops.int(&mut builder, 1, 0);
                                let words = builder.ins().scalar_to_vector(types::I64X2, lo);
                                let words = builder.ins().insertlane(words, hi, 1);
                                let lanes = builder.ins().bitcast(
                                    types::I8X16,
                                    ir::MemFlags::new().with_endianness(ir::Endianness::Little),
                                    words,
                                );
                                builder.ins().swizzle(x, lanes)
                            } else {
                                let imm = builder
                                    .func
                                    .dfg
                                    .immediates
                                    .push(ir::ConstantData::from(&mask[..]));
                                builder.ins().shuffle(x, x, imm)
                            };
                            store_reg128(&mut builder, buffer_ptr, output_slots[0], r);
                        }

                        JitOp::Fallback => {
                            // Can't JIT this node — skip (caller should
                            // not include fallback ops in JIT steps)
                        }
                    }
                    if let Some((inst, mark)) = tracker_store {
                        let calls = (mark..builder.func.dfg.num_insts()).any(|i| {
                            builder.func.dfg.insts[ir::Inst::from_u32(i as u32)]
                                .opcode()
                                .is_call()
                        });
                        if !calls {
                            builder.func.layout.remove_inst(inst);
                        }
                    }
                }
                // The unit is done and current: on to the next in the list. A
                // unit that fails does not get here, so it stays stale.
                if let Some((at, head, _, _, clean_ptr)) = &dispatcher {
                    let one = builder.ins().iconst(types::I8, 1);
                    builder
                        .ins()
                        .store(ir::MemFlags::trusted(), one, *clean_ptr, unit_idx as i32);
                    let i = builder.ins().stack_load(types::I64, *at, 0);
                    let next = builder.ins().iadd_imm(i, 1);
                    builder.ins().stack_store(next, *at, 0);
                    builder.ins().jump(*head, &[]);
                }
            }

            if let Some((_, head, exit, _, _)) = dispatcher {
                // Every unit block jumps back to the head, so it is sealed
                // once they are all emitted.
                builder.seal_block(head);
                builder.switch_to_block(exit);
                builder.seal_block(exit);
                if leaves {
                    let done = builder.ins().iconst(types::I64, 0);
                    builder.ins().return_(&[done]);
                } else {
                    builder.ins().return_(&[]);
                }
            } else if let (Some(looped), Some(range)) = (looped, range) {
                range_loop_tail(&mut builder, buffer_ptr, range, looped);
            } else {
                let done = builder.ins().iconst(types::I64, 0);
                builder.ins().return_(&[done]);
            }
            builder.finalize();
        }
        if let Some(rounds) = rounds {
            forward_round_slots(&mut ctx.func, rounds);
        }
        // Code that calls nothing cannot fail: no helper, no longjmp, no
        // panic. The kernel that runs it skips the catch.
        let fallible = ctx.func.layout.blocks().any(|block| {
            ctx.func
                .layout
                .block_insts(block)
                .any(|inst| ctx.func.dfg.insts[inst].opcode().is_call())
        });

        module
            .define_function(func_id, &mut ctx)
            .map_err(|e| format!("define function: {e}"))?;
        module.clear_context(&mut ctx);
        defined.push((func_id, fallible));
    }
    module
        .finalize_definitions()
        .map_err(|e| format!("finalize: {e}"))?;

    let entries: Vec<JitEntry> = defined
        .iter()
        .map(|&(func_id, fallible)| {
            let code_ptr = module.get_finalized_function(func_id);
            let straight_fn: NativeFn = unsafe { mem::transmute(code_ptr) };
            let dispatch_fn: NativeDispatchFn = unsafe { mem::transmute(code_ptr) };
            (straight_fn, dispatch_fn, fallible)
        })
        .collect();
    // The kits the code calls, kept alive beside it.
    let kits: Vec<SlotKitRef> = functions
        .iter()
        .flat_map(|&(steps, dispatch, _)| held_steps(steps, dispatch))
        .filter_map(|(op, _, _)| op.slot_kit().cloned())
        .collect();
    let any_fallible = defined.iter().any(|&(_, f)| f);
    // Whether the code may leave at a dedicated operation that answered
    // `None` (`OnNone::Leave`, `OnNone::Exit`), which a kit's `None`
    // aside is the one way it stops before its end without failing.
    let leaves = functions
        .iter()
        .flat_map(|&(steps, dispatch, _)| held_steps(steps, dispatch))
        .any(|(op, _, _)| op.leaves_on_none());
    let code = super::kernels::JitCode::new(module, kits, any_fallible, leaves);
    Ok((entries, code))
}

/// The steps a function's code holds: every step of `steps` in the
/// straight form, and the members of the units in the dispatched one.
fn held_steps<'a>(
    steps: &'a [(JitOp, Vec<usize>, Vec<usize>)],
    dispatch: Option<&'a [Vec<usize>]>,
) -> Box<dyn Iterator<Item = &'a (JitOp, Vec<usize>, Vec<usize>)> + 'a> {
    match dispatch {
        Some(units) => Box::new(units.iter().flatten().map(move |&i| &steps[i])),
        None => Box::new(steps.iter()),
    }
}

// ── Buffer slot helpers ────────────────────────────────────

/// Load a u64 from buffer[slot].
/// The two kit-call helpers as a function refers to them: one for a kit
/// that always writes a value, one for a kit that may answer `None`.
#[derive(Clone, Copy)]
struct SlotCallRefs {
    always: ir::FuncRef,
    maybe: ir::FuncRef,
}

/// What native code does at a step that answered `None` for present
/// inputs, through its kit or its dedicated operation.
#[derive(Clone, Copy)]
enum OnNone {
    /// Leave the function, returning the step's position plus one
    /// (`NativeFn`): the caller finishes the run over typed values.
    Leave(usize),
    /// Fail through the helper given, naming the node: the pure native
    /// tier keeps no `None`. A kit's step calls its kit, so the code
    /// runs under the catch the helper's failure needs. A dedicated
    /// operation's step calls nothing, and leaves instead, for the pure
    /// native kernel to fail ([`NativeDispatchLeavingFn`]).
    Fail(ir::FuncRef),
}

/// The `None` exit of the dedicated operation of step `step_idx`
/// ([`JitOp::leaves_on_none`]): one branch on `is_none` to a cold block
/// that leaves the code with the step's position plus one, and on to a
/// new block, where the code computes the value, otherwise. Both forms
/// leave: the straight form's caller finishes the run over typed values,
/// and the pure native kernel fails naming the node.
fn exit_on_none(builder: &mut FunctionBuilder, is_none: ir::Value, step_idx: usize) {
    let none_block = builder.create_block();
    let value_block = builder.create_block();
    builder
        .ins()
        .brif(is_none, none_block, &[], value_block, &[]);
    builder.switch_to_block(none_block);
    builder.seal_block(none_block);
    builder.set_cold_block(none_block);
    let left = builder.ins().iconst(types::I64, step_idx as i64 + 1);
    builder.ins().return_(&[left]);
    builder.switch_to_block(value_block);
    builder.seal_block(value_block);
}

/// A call of a node's own kit from native code: gather the inputs into
/// the frame, call the kit over them and the state's scratch, and
/// scatter the outputs back. The kit's address is an immediate: the
/// kit is shared by every kernel compiled from the program and
/// outlives the code. A kit that may answer `None` is followed by a
/// test of its answer, and `on_none` says what a `None` does.
#[allow(clippy::too_many_arguments)]
fn emit_slot_call(
    builder: &mut FunctionBuilder,
    buffer_ptr: ir::Value,
    scratch_ptr: ir::Value,
    slot_call_ref: SlotCallRefs,
    kit: &SlotKitRef,
    scratch_base: usize,
    input_slots: &[usize],
    output_slots: &[usize],
    on_none: OnNone,
) {
    let maybe = kit.kit.op.may_answer_none();
    let n_in = input_slots.len();
    let n_out = output_slots.len();
    let frame = |builder: &mut FunctionBuilder, n: usize| {
        builder.create_sized_stack_slot(ir::StackSlotData::new(
            ir::StackSlotKind::ExplicitSlot,
            (n.max(1) * 8) as u32,
            3,
        ))
    };
    let in_frame = frame(builder, n_in);
    let out_frame = frame(builder, n_out);
    for (k, &s) in input_slots.iter().enumerate() {
        let v = load_slot(builder, buffer_ptr, s);
        builder.ins().stack_store(v, in_frame, (k * 8) as i32);
    }
    // The closure itself, which the kit keeps at a fixed address for
    // as long as the code lives.
    let op_addr = match &kit.kit.op {
        crate::ast::SlotOp::Always(op) => op as *const crate::ast::CompiledSlotOp as usize,
        crate::ast::SlotOp::MayAnswerNone(op) => {
            op as *const crate::ast::CompiledSlotMaybeOp as usize
        }
    };
    let kit_ptr = builder.ins().iconst(types::I64, op_addr as i64);
    let in_ptr = builder.ins().stack_addr(types::I64, in_frame, 0);
    let n_in_v = builder.ins().iconst(types::I64, n_in as i64);
    let out_ptr = builder.ins().stack_addr(types::I64, out_frame, 0);
    let n_out_v = builder.ins().iconst(types::I64, n_out as i64);
    let base_v = builder.ins().iconst(types::I64, scratch_base as i64);
    let n_sc_v = builder
        .ins()
        .iconst(types::I64, kit.kit.scratch.len() as i64);
    let call = builder.ins().call(
        if maybe {
            slot_call_ref.maybe
        } else {
            slot_call_ref.always
        },
        &[
            kit_ptr,
            in_ptr,
            n_in_v,
            out_ptr,
            n_out_v,
            scratch_ptr,
            base_v,
            n_sc_v,
        ],
    );
    // A kit that may answer `None` says whether it did; the code tests
    // the answer only for such a kit, and on `None` writes nothing.
    if maybe {
        let answered = builder.inst_results(call)[0];
        let none_block = builder.create_block();
        let value_block = builder.create_block();
        builder
            .ins()
            .brif(answered, value_block, &[], none_block, &[]);
        builder.switch_to_block(none_block);
        builder.seal_block(none_block);
        builder.set_cold_block(none_block);
        match on_none {
            OnNone::Leave(step_idx) => {
                let left = builder.ins().iconst(types::I64, step_idx as i64 + 1);
                builder.ins().return_(&[left]);
            }
            OnNone::Fail(fail_ref) => {
                let name_ptr = builder
                    .ins()
                    .iconst(types::I64, kit.node.as_ptr() as usize as i64);
                let name_len = builder.ins().iconst(types::I64, kit.node.len() as i64);
                builder.ins().call(fail_ref, &[name_ptr, name_len]);
                builder.ins().jump(value_block, &[]);
            }
        }
        builder.switch_to_block(value_block);
        builder.seal_block(value_block);
    }
    for (k, &s) in output_slots.iter().enumerate() {
        let v = builder
            .ins()
            .stack_load(types::I64, out_frame, (k * 8) as i32);
        store_slot(builder, buffer_ptr, s, v);
    }
}

/// A conversion from `from` to `to` (engines.md §7.1), derived from the
/// two types and how each rides its carrier (`Scalar`).
///
/// A total conversion is one instruction or none: a widening keeps the
/// carrier's word, an integer becomes a float with the rounding `as`
/// uses, `f32` and `f64` promote and demote, and anything is a `bool`
/// by being non-zero and not NaN. A checked conversion runs inline only
/// inside a domain where the instruction provably equals the node: a
/// narrowing whose value fits the target, and a float to an integer in
/// `[lo, hi)` of the target, where truncation is exact and cannot trap.
/// Everything else, including NaN and the edges where a node's own rule
/// has quirks of its own, is `slow`: the node's kit, which decides.
fn emit_conversion(
    builder: &mut FunctionBuilder,
    buffer_ptr: ir::Value,
    in_slot: usize,
    out_slot: usize,
    from: crate::ast::PortType,
    to: crate::ast::PortType,
    slow: impl FnOnce(&mut FunctionBuilder),
) {
    use Scalar::{Bool, F32, F64, Signed, Unsigned};
    use ir::condcodes::{FloatCC, IntCC};
    let (Some(src), Some(dst)) = (Scalar::of(from), Scalar::of(to)) else {
        slow(builder);
        return;
    };
    let raw = load_slot(builder, buffer_ptr, in_slot);

    // A float source as an `f64`; the promotion from `f32` is exact.
    let float_of = |builder: &mut FunctionBuilder| -> ir::Value {
        match src {
            F32 => {
                let bits = builder.ins().ireduce(types::I32, raw);
                let x = builder.ins().bitcast(types::F32, ir::MemFlags::new(), bits);
                builder.ins().fpromote(types::F64, x)
            }
            _ => builder.ins().bitcast(types::F64, ir::MemFlags::new(), raw),
        }
    };
    // Store a float as the target's carrier: an `f64` as its bits, an
    // `f32` as its own bits zero-extended.
    let store_float = |builder: &mut FunctionBuilder, x: ir::Value| {
        let word = if dst == F32 {
            let bits = builder.ins().bitcast(types::I32, ir::MemFlags::new(), x);
            builder.ins().uextend(types::I64, bits)
        } else {
            builder.ins().bitcast(types::I64, ir::MemFlags::new(), x)
        };
        store_slot(builder, buffer_ptr, out_slot, word);
    };

    match (src, dst) {
        // Anything to `bool`: its truth (polydat_grammar.md §7.2), not
        // zero; for a float `-0.0` is zero and NaN, which equals
        // nothing, is true.
        (_, Bool) => {
            let truth = match src {
                F32 | F64 => {
                    let x = float_of(builder);
                    let zero = builder.ins().f64const(0.0);
                    builder.ins().fcmp(FloatCC::NotEqual, x, zero)
                }
                _ => builder.ins().icmp_imm(IntCC::NotEqual, raw, 0),
            };
            let word = builder.ins().uextend(types::I64, truth);
            store_slot(builder, buffer_ptr, out_slot, word);
        }
        // Integer to integer: the carrier's word is the value in both
        // types wherever the value fits the target.
        (s, d) if s.int_range().is_some() && d.int_range().is_some() => {
            let (smin, smax) = s.int_range().expect("an integer");
            let (dmin, dmax) = d.int_range().expect("an integer");
            let mut fits = Vec::new();
            if dmin > smin {
                // Only a signed source reaches below the target.
                fits.push(builder.ins().icmp_imm(
                    IntCC::SignedGreaterThanOrEqual,
                    raw,
                    dmin as i64,
                ));
            }
            if dmax < smax {
                let cc = if matches!(s, Signed(_)) {
                    IntCC::SignedLessThanOrEqual
                } else {
                    IntCC::UnsignedLessThanOrEqual
                };
                fits.push(builder.ins().icmp_imm(cc, raw, dmax as u64 as i64));
            }
            branch_on(
                builder,
                fits,
                |b| {
                    store_slot(b, buffer_ptr, out_slot, raw);
                },
                slow,
            );
        }
        // Integer to float, rounded to nearest as `as` rounds.
        (s, F32 | F64) if s.int_range().is_some() => {
            let ty = if dst == F32 { types::F32 } else { types::F64 };
            let x = if matches!(s, Signed(_)) {
                builder.ins().fcvt_from_sint(ty, raw)
            } else {
                builder.ins().fcvt_from_uint(ty, raw)
            };
            store_float(builder, x);
        }
        (F32, F64) => {
            let x = float_of(builder);
            store_float(builder, x);
        }
        (F64, F32) => {
            let x = float_of(builder);
            let narrow = builder.ins().fdemote(types::F32, x);
            store_float(builder, narrow);
        }
        // Float to integer: inside `[lo, hi)` of the target, truncation
        // is the node's rule and the saturating instruction is exact.
        // NaN fails both comparisons and takes the node.
        (F32 | F64, d) => {
            let (lo, hi) = match d {
                Unsigned(b) => (0.0, 2f64.powi(b as i32)),
                Signed(b) => (-(2f64.powi(b as i32 - 1)), 2f64.powi(b as i32 - 1)),
                _ => {
                    slow(builder);
                    return;
                }
            };
            let x = float_of(builder);
            let lo_v = builder.ins().f64const(lo);
            let hi_v = builder.ins().f64const(hi);
            let above = builder.ins().fcmp(FloatCC::GreaterThanOrEqual, x, lo_v);
            let below = builder.ins().fcmp(FloatCC::LessThan, x, hi_v);
            branch_on(
                builder,
                vec![above, below],
                |b| {
                    let word = if matches!(d, Signed(_)) {
                        b.ins().fcvt_to_sint_sat(types::I64, x)
                    } else {
                        b.ins().fcvt_to_uint_sat(types::I64, x)
                    };
                    store_slot(b, buffer_ptr, out_slot, word);
                },
                slow,
            );
        }
        _ => slow(builder),
    }
}

/// `fast` when every condition holds, else `slow`, joined after. No
/// conditions is `fast` alone.
fn branch_on(
    builder: &mut FunctionBuilder,
    conds: Vec<ir::Value>,
    fast: impl FnOnce(&mut FunctionBuilder),
    slow: impl FnOnce(&mut FunctionBuilder),
) {
    let mut conds = conds.into_iter();
    let Some(first) = conds.next() else {
        fast(builder);
        return;
    };
    let mut ok = first;
    for c in conds {
        ok = builder.ins().band(ok, c);
    }
    let fast_block = builder.create_block();
    let slow_block = builder.create_block();
    let done = builder.create_block();
    builder.ins().brif(ok, fast_block, &[], slow_block, &[]);
    builder.switch_to_block(fast_block);
    builder.seal_block(fast_block);
    fast(builder);
    builder.ins().jump(done, &[]);
    builder.switch_to_block(slow_block);
    builder.seal_block(slow_block);
    slow(builder);
    builder.ins().jump(done, &[]);
    builder.switch_to_block(done);
    builder.seal_block(done);
}

fn load_slot(builder: &mut FunctionBuilder, buffer_ptr: ir::Value, slot: usize) -> ir::Value {
    let offset = (slot * 8) as i32;
    builder
        .ins()
        .load(types::I64, ir::MemFlags::trusted(), buffer_ptr, offset)
}

/// How one instruction of a rounds function touches the slot buffer
/// ([`forward_round_slots`]).
#[derive(Clone, Copy)]
enum SlotAccess {
    /// Nothing of the buffer.
    None,
    /// A load of one whole slot, as [`load_slot`] makes, and its result.
    Load(usize, ir::Value),
    /// A store of one whole slot, as [`store_slot`] makes, and the value.
    Store(usize, ir::Value),
    /// A read of memory that may be any slot: a helper's call, or a load
    /// of another width or through another address.
    Unknown,
    /// A write of memory that may be any slot, and reads nothing.
    UnknownStore,
}

/// What `inst` does to the slot buffer `buffer`, given `scratch`, the
/// scratch pointer, which never points into it.
fn slot_access(
    func: &ir::Function,
    inst: ir::Inst,
    buffer: ir::Value,
    scratch: ir::Value,
) -> SlotAccess {
    let dfg = &func.dfg;
    let slot_at = |base: ir::Value, offset: ir::immediates::Offset32| {
        let offset = i64::from(offset);
        (dfg.resolve_aliases(base) == buffer && offset >= 0 && offset % 8 == 0)
            .then_some((offset / 8) as usize)
    };
    let elsewhere = |base: ir::Value| dfg.resolve_aliases(base) == scratch;
    match dfg.insts[inst] {
        ir::InstructionData::Load {
            opcode: ir::Opcode::Load,
            arg,
            offset,
            ..
        } => {
            let result = dfg.first_result(inst);
            match slot_at(arg, offset) {
                Some(slot) if dfg.value_type(result) == types::I64 => {
                    SlotAccess::Load(slot, result)
                }
                _ if elsewhere(arg) => SlotAccess::None,
                _ => SlotAccess::Unknown,
            }
        }
        ir::InstructionData::Store {
            opcode: ir::Opcode::Store,
            args: [value, addr],
            offset,
            ..
        } => match slot_at(addr, offset) {
            Some(slot) if dfg.value_type(value) == types::I64 => SlotAccess::Store(slot, value),
            _ if elsewhere(addr) => SlotAccess::None,
            _ => SlotAccess::UnknownStore,
        },
        _ => {
            let opcode = dfg.insts[inst].opcode();
            if opcode.is_call() || opcode.can_load() {
                SlotAccess::Unknown
            } else if opcode.can_store() {
                SlotAccess::UnknownStore
            } else {
                SlotAccess::None
            }
        }
    }
}

/// Carry the values a rounds function computes between its steps in
/// registers ([`RoundsFunction`]): every step's code stores its result
/// in the step's output slot and loads its inputs from theirs, and of a
/// round only the inputs, written before it, and `kept`, read after it,
/// are of use in the buffer.
///
/// - **Forwarding.** A load of a slot whose value the code already holds,
///   from a store or a load before it in the same block or in the one
///   block that leads to it, is that value. A helper's call, or a write
///   of memory the pass does not place, forgets every value held.
/// - **Dead stores.** A store is removed when nothing reads its slot
///   after it: no load the forwarding left, before the function ends or
///   a later store replaces it. At a return the buffer must hold `kept`
///   and every slot the code still loads anywhere (a value a round reads
///   from the round before it); a helper's call, or a read the pass
///   does not place, may read any slot.
///
/// The function runs every step as before, over the same values in the
/// same order, so its results are the same bits; only buffer traffic of
/// slots no one reads goes. A failing round is run again through the
/// program's dispatched function, which recomputes every slot from the
/// inputs, and the kernel marks every unit stale after rounds, so no
/// slot the pass leaves unwritten is ever read as a result.
fn forward_round_slots(func: &mut ir::Function, rounds: RoundsFunction<'_>) {
    use cranelift_codegen::flowgraph::ControlFlowGraph;
    let Some(entry) = func.layout.entry_block() else {
        return;
    };
    let (buffer, scratch) = (
        func.dfg.block_params(entry)[1],
        func.dfg.block_params(entry)[2],
    );
    let blocks: Vec<ir::Block> = func.layout.blocks().collect();
    let cfg = ControlFlowGraph::with_function(func);
    // Forwarding, block by block in layout order.
    let mut ends: HashMap<ir::Block, HashMap<usize, ir::Value>> = HashMap::new();
    for &block in &blocks {
        let mut preds = cfg.pred_iter(block).map(|p| p.block);
        let mut held = match (preds.next(), preds.next()) {
            (Some(pred), None) => ends.get(&pred).cloned().unwrap_or_default(),
            _ => HashMap::new(),
        };
        let insts: Vec<ir::Inst> = func.layout.block_insts(block).collect();
        for inst in insts {
            match slot_access(func, inst, buffer, scratch) {
                SlotAccess::Load(slot, result) => match held.get(&slot) {
                    Some(&value) => {
                        func.layout.remove_inst(inst);
                        func.dfg.clear_results(inst);
                        func.dfg.change_to_alias(result, value);
                    }
                    None => {
                        held.insert(slot, result);
                    }
                },
                SlotAccess::Store(slot, value) => {
                    held.insert(slot, value);
                }
                SlotAccess::Unknown | SlotAccess::UnknownStore => held.clear(),
                SlotAccess::None => {}
            }
        }
        ends.insert(block, held);
    }
    // A forwarded value read as the type it was stored from: a float a
    // step stored as its bits and the next reads as a float is the float
    // itself, not two moves between register files.
    for &block in &blocks {
        let insts: Vec<ir::Inst> = func.layout.block_insts(block).collect();
        for inst in insts {
            if func.dfg.insts[inst].opcode() != ir::Opcode::Bitcast {
                continue;
            }
            let result = func.dfg.first_result(inst);
            let arg = func.dfg.resolve_aliases(func.dfg.inst_args(inst)[0]);
            let ir::ValueDef::Result(from, _) = func.dfg.value_def(arg) else {
                continue;
            };
            if func.dfg.insts[from].opcode() != ir::Opcode::Bitcast {
                continue;
            }
            let original = func.dfg.resolve_aliases(func.dfg.inst_args(from)[0]);
            let ty = func.dfg.value_type(result);
            if ty.is_vector() || func.dfg.value_type(original) != ty {
                continue;
            }
            func.layout.remove_inst(inst);
            func.dfg.clear_results(inst);
            func.dfg.change_to_alias(result, original);
        }
    }
    // What the buffer must hold at a return: `kept`, and every slot a
    // load the forwarding left reads. A range loop's return where a
    // round left at a step's `None` holds, in place of `kept`, the
    // carried members' input slots, which its caller reads then
    // ([`RangeLoop`]): the round that left is folded again elsewhere.
    // A range loop's entry reads what its caller wrote just before the
    // call, and every call writes it again, so its loads read no slot a
    // return must keep.
    let width = rounds.slots + 1;
    let mut at_return = vec![false; width];
    let mark = |live: &mut [bool], slot: usize| match live.get_mut(slot) {
        Some(l) => *l = true,
        None => live.iter_mut().for_each(|l| *l = true),
    };
    for &block in &blocks {
        if rounds.range.is_some() && block == entry {
            continue;
        }
        for inst in func.layout.block_insts(block) {
            if let SlotAccess::Load(slot, _) = slot_access(func, inst, buffer, scratch) {
                mark(&mut at_return, slot);
            }
        }
    }
    let mut at_left = at_return.clone();
    for &slot in rounds.kept {
        mark(&mut at_return, slot);
    }
    match rounds.range {
        Some(range) => range
            .carry
            .iter()
            .for_each(|&(_, to)| mark(&mut at_left, to)),
        None => at_left.clone_from(&at_return),
    }
    // Whether `block` ends in a return of where the code left, a step's
    // position plus one.
    let leaves_here = |block: ir::Block| {
        let Some(last) = func.layout.last_inst(block) else {
            return false;
        };
        if func.dfg.insts[last].opcode() != ir::Opcode::Return {
            return false;
        }
        let args = func.dfg.inst_args(last);
        let Some(&arg) = args.first() else {
            return false;
        };
        let ir::ValueDef::Result(def, _) = func.dfg.value_def(func.dfg.resolve_aliases(arg)) else {
            return false;
        };
        matches!(
            func.dfg.insts[def],
            ir::InstructionData::UnaryImm {
                opcode: ir::Opcode::Iconst,
                imm,
            } if imm.bits() != 0
        )
    };
    // The slots read after each instruction, block by block from the
    // end, to a fixed point; then the stores nothing reads.
    let mut live_in: HashMap<ir::Block, Vec<bool>> = HashMap::new();
    let mut dead: Vec<ir::Inst> = Vec::new();
    let mut changed = true;
    while changed {
        changed = false;
        dead.clear();
        for &block in blocks.iter().rev() {
            let mut live = vec![false; width];
            let mut any_succ = false;
            for succ in cfg.succ_iter(block) {
                any_succ = true;
                if let Some(theirs) = live_in.get(&succ) {
                    live.iter_mut().zip(theirs).for_each(|(l, &t)| *l |= t);
                }
            }
            if !any_succ {
                live.copy_from_slice(if leaves_here(block) {
                    &at_left
                } else {
                    &at_return
                });
            }
            let insts: Vec<ir::Inst> = func.layout.block_insts(block).collect();
            for &inst in insts.iter().rev() {
                match slot_access(func, inst, buffer, scratch) {
                    SlotAccess::Store(slot, _) => match live.get_mut(slot) {
                        Some(l) if !*l => dead.push(inst),
                        Some(l) => *l = false,
                        None => {}
                    },
                    SlotAccess::Load(slot, _) => mark(&mut live, slot),
                    SlotAccess::Unknown => live.iter_mut().for_each(|l| *l = true),
                    SlotAccess::UnknownStore | SlotAccess::None => {}
                }
            }
            if live_in.get(&block) != Some(&live) {
                live_in.insert(block, live);
                changed = true;
            }
        }
    }
    for inst in dead {
        func.layout.remove_inst(inst);
    }
    // A load of a slot whose value nothing uses any more, its readers
    // forwarded and the stores of it gone.
    let mut used: std::collections::HashSet<ir::Value> = std::collections::HashSet::new();
    for &block in &blocks {
        for inst in func.layout.block_insts(block) {
            for v in func.dfg.inst_values(inst) {
                used.insert(func.dfg.resolve_aliases(v));
            }
        }
    }
    for &block in &blocks {
        let insts: Vec<ir::Inst> = func.layout.block_insts(block).collect();
        for inst in insts {
            if let SlotAccess::Load(_, result) = slot_access(func, inst, buffer, scratch)
                && !used.contains(&result)
            {
                func.layout.remove_inst(inst);
            }
        }
    }
}

/// Store a u64 to buffer[slot].
fn store_slot(
    builder: &mut FunctionBuilder,
    buffer_ptr: ir::Value,
    slot: usize,
    value: ir::Value,
) -> ir::Inst {
    let offset = (slot * 8) as i32;
    builder
        .ins()
        .store(ir::MemFlags::trusted(), value, buffer_ptr, offset)
}

/// Cranelift vector type for a register lane index (the
/// `RegBinOp`/`RegSplat` vocabulary).
fn reg_lane_type(lane: u8) -> ir::Type {
    match lane {
        0 => types::I8X16,
        1 => types::I16X8,
        2 => types::I32X4,
        3 => types::I64X2,
        4 => types::F32X4,
        5 => types::F64X2,
        _ => unreachable!("register lane index out of range"),
    }
}

/// Load a 128-bit register value from its two consecutive slots
/// (an `Imm2` port occupies two consecutive slots, axiom S1). The buffer is only
/// 8-aligned, so the load must NOT carry the aligned flag —
/// `MemFlags::new()` permits unaligned 128-bit access.
fn load_reg128(
    builder: &mut FunctionBuilder,
    buffer_ptr: ir::Value,
    first_slot: usize,
    vt: ir::Type,
) -> ir::Value {
    let offset = (first_slot * 8) as i32;
    builder
        .ins()
        .load(vt, ir::MemFlags::new(), buffer_ptr, offset)
}

/// Store a 128-bit register value into its two consecutive slots.
fn store_reg128(
    builder: &mut FunctionBuilder,
    buffer_ptr: ir::Value,
    first_slot: usize,
    value: ir::Value,
) {
    let offset = (first_slot * 8) as i32;
    builder
        .ins()
        .store(ir::MemFlags::new(), value, buffer_ptr, offset);
}

/// `x` rounded half away from zero, as `f64::round` rounds: the
/// truncation, plus one in the sign of `x` when the fraction's
/// magnitude reaches a half. Exact: where the fraction is nonzero the
/// truncation is below 2^52, so the step is representable.
fn round_half_away(builder: &mut FunctionBuilder, x: ir::Value) -> ir::Value {
    let t = builder.ins().trunc(x);
    let frac = builder.ins().fsub(x, t);
    let mag = builder.ins().fabs(frac);
    let half = builder.ins().f64const(0.5);
    let reaches = builder
        .ins()
        .fcmp(ir::condcodes::FloatCC::GreaterThanOrEqual, mag, half);
    let one = builder.ins().f64const(1.0);
    let step = builder.ins().fcopysign(one, x);
    let up = builder.ins().fadd(t, step);
    builder.ins().select(reaches, up, t)
}

/// `x.clamp(lo, hi)` as `f64::clamp` computes it: `lo` when `x < lo`,
/// `hi` when `x > hi`, else `x` itself, so a negative zero and a NaN
/// pass through as they do there (`fmax`/`fmin` would return the
/// bound's zero for `-0.0`).
fn clamp_ir(
    builder: &mut FunctionBuilder,
    x: ir::Value,
    lo: ir::Value,
    hi: ir::Value,
) -> ir::Value {
    let below = builder.ins().fcmp(ir::condcodes::FloatCC::LessThan, x, lo);
    let above = builder
        .ins()
        .fcmp(ir::condcodes::FloatCC::GreaterThan, x, hi);
    let capped = builder.ins().select(above, hi, x);
    builder.ins().select(below, lo, capped)
}

/// `val.div_ceil(m)` for a nonzero `m`: the quotient, plus one when
/// the remainder is nonzero, with no sum that can overflow.
fn div_ceil(
    builder: &mut FunctionBuilder,
    val: ir::Value,
    m: ir::Value,
    one: ir::Value,
) -> ir::Value {
    let q = builder.ins().udiv(val, m);
    let r = builder.ins().urem(val, m);
    let zero = builder.ins().iconst(types::I64, 0);
    let inexact = builder.ins().icmp(ir::condcodes::IntCC::NotEqual, r, zero);
    let q1 = builder.ins().iadd(q, one);
    builder.ins().select(inexact, q1, q)
}

/// The function reference declared for one helper of a group.
fn func_of<K: PartialEq + Copy>(refs: &[(K, ir::FuncRef)], key: K) -> ir::FuncRef {
    refs.iter()
        .find(|(k, _)| *k == key)
        .map(|(_, r)| *r)
        .expect("every helper of the group is declared")
}

/// Load a step's input words in order, zero past the last, as the
/// arguments of a helper that takes a fixed count of words.
fn load_words(
    builder: &mut FunctionBuilder,
    buffer_ptr: ir::Value,
    input_slots: &[usize],
    n: usize,
) -> Vec<ir::Value> {
    (0..n)
        .map(|k| match input_slots.get(k) {
            Some(&s) => load_slot(builder, buffer_ptr, s),
            None => builder.ins().iconst(types::I64, 0),
        })
        .collect()
}

/// Load an f64 from buffer[slot] (bitcast from i64).
fn load_slot_f64(builder: &mut FunctionBuilder, buffer_ptr: ir::Value, slot: usize) -> ir::Value {
    let i64_val = load_slot(builder, buffer_ptr, slot);
    builder
        .ins()
        .bitcast(types::F64, ir::MemFlags::new(), i64_val)
}

/// Store an f64 to buffer[slot] (bitcast to i64).
fn store_slot_f64(
    builder: &mut FunctionBuilder,
    buffer_ptr: ir::Value,
    slot: usize,
    value: ir::Value,
) {
    let i64_val = builder
        .ins()
        .bitcast(types::I64, ir::MemFlags::new(), value);
    store_slot(builder, buffer_ptr, slot, i64_val);
}

// ── Tests ──────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Every conversion the table makes between two scalar kinds lowers
    /// as `Convert`, by its types. A conversion named in `classify_node`
    /// instead would be a second copy of the node's rule again, and it
    /// would shadow this one.
    #[test]
    fn every_scalar_conversion_lowers_by_its_types() {
        let mut missing = Vec::new();
        for &from in crate::ast::PortType::ALL {
            for &to in crate::ast::PortType::ALL {
                if from == to || Scalar::of(from).is_none() || Scalar::of(to).is_none() {
                    continue;
                }
                let Some(node) = crate::compile::assembly::boundary_adapter(from, to) else {
                    continue;
                };
                match classify_node(node.as_ref()) {
                    JitOp::Convert { from: f, to: t, .. } if f == from && t == to => {}
                    other => missing.push(format!(
                        "{} ({from:?} -> {to:?}) classified as {other:?}",
                        node.meta().name
                    )),
                }
            }
        }
        assert!(missing.is_empty(), "{}", missing.join("\n"));
    }

    /// The pure native code holds no compile-constant step
    /// (`units_run`): the build folds it, and no run runs it. So a
    /// program whose one helper call is a constant's runs its code bare,
    /// with no catch, as one with no helper call does; the same step
    /// run per cycle puts the code under the catch.
    #[test]
    fn a_constant_step_leaves_the_code_bare() {
        let build = |constant: bool| {
            let steps = vec![
                (JitOp::Hash, vec![0], vec![1]),
                (JitOp::Identity, vec![0], vec![2]),
            ];
            let mut output_map = HashMap::new();
            output_map.insert("h".into(), 1);
            output_map.insert("out".into(), 2);
            compile_jit_raw_with(
                1,
                3,
                steps,
                output_map,
                Vec::new(),
                Vec::new(),
                crate::compile::externs::Externs::coordinates_only(1),
                super::super::kernels::ScratchPlan::default(),
                Vec::new(),
                vec![false, false],
                vec![constant, false],
                None,
            )
            .unwrap()
        };
        let folded = build(true);
        assert!(matches!(
            folded.core.run,
            super::super::kernels::NativeRun::Bare
        ));
        let per_cycle = build(false);
        assert!(matches!(
            per_cycle.core.run,
            super::super::kernels::NativeRun::Caught
        ));
    }

    /// A pure native program's port of a by-reference extern forwards
    /// the extern's pair (`ScratchPlan::forwarded`) rather than copying
    /// the elements through a helper, so a program that declares a list
    /// extern and a const over it runs its code bare, as the program
    /// without them does.
    #[test]
    fn an_extern_port_forwards_its_pair_and_leaves_the_code_bare() {
        let pure = |source: &str| {
            crate::dsl::compile::compile_to_assembler(
                source,
                &crate::dsl::compile::CompileOptions::default(),
            )
            .expect("compiles")
            .try_compile_pure_jit_raw()
            .expect("builds on pure native")
        };
        let late = pure(
            "input cycle: u64\nextern v: vec_u64 = [10, 100, 7]\nextern s: str = \"ab\"\n\
             const l := v\no := u64_add(cycle, 1)\n",
        );
        assert!(
            late.core.forwarded.len() >= 2,
            "the list's and the string's ports forward"
        );
        assert!(matches!(
            late.core.run,
            super::super::kernels::NativeRun::Bare
        ));
    }

    #[test]
    fn jit_identity() {
        let steps = vec![(JitOp::Identity, vec![0], vec![1])];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();
        kernel.eval_coords(&[42]);
        assert_eq!(kernel.output_word("out"), 42);
    }

    #[test]
    fn jit_add_const() {
        let steps = vec![(JitOp::AddConst(100), vec![0], vec![1])];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();
        kernel.eval_coords(&[5]);
        assert_eq!(kernel.output_word("out"), 105);
    }

    #[test]
    fn jit_mul_const() {
        let steps = vec![(JitOp::MulConst(7), vec![0], vec![1])];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();
        kernel.eval_coords(&[6]);
        assert_eq!(kernel.output_word("out"), 42);
    }

    #[test]
    fn jit_mod_const() {
        let steps = vec![(JitOp::ModConst(100), vec![0], vec![1])];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();
        kernel.eval_coords(&[542]);
        assert_eq!(kernel.output_word("out"), 42);
    }

    #[test]
    fn jit_hash() {
        let steps = vec![(JitOp::Hash, vec![0], vec![1])];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();

        kernel.eval_coords(&[42]);
        let v1 = kernel.output_word("out");

        // Verify it matches the Rust xxh3 implementation
        let expected = xxhash_rust::xxh3::xxh3_64(&42u64.to_le_bytes());
        assert_eq!(v1, expected);
    }

    #[test]
    fn jit_hash_deterministic() {
        let steps = vec![(JitOp::Hash, vec![0], vec![1])];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();

        kernel.eval_coords(&[42]);
        let v1 = kernel.output_word("out");
        kernel.eval_coords(&[42]);
        let v2 = kernel.output_word("out");
        assert_eq!(v1, v2);
    }

    #[test]
    fn jit_chain_hash_mod() {
        // hash(cycle) → mod(result, 1000000)
        let steps = vec![
            (JitOp::Hash, vec![0], vec![1]), // slot 1 = hash(coord 0)
            (JitOp::ModConst(1_000_000), vec![1], vec![2]), // slot 2 = slot 1 % 1M
        ];
        let mut output_map = HashMap::new();
        output_map.insert("user_id".into(), 2);
        let mut kernel = compile_jit_raw(1, 3, steps, output_map, Vec::new()).unwrap();

        kernel.eval_coords(&[42]);
        let uid = kernel.output_word("user_id");
        assert!(uid < 1_000_000, "got {uid}");
    }

    #[test]
    fn jit_clamp_const() {
        let steps = vec![(JitOp::ClampConst(10, 50), vec![0], vec![1])];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();

        kernel.eval_coords(&[5]);
        assert_eq!(kernel.output_word("out"), 10); // below min

        kernel.eval_coords(&[30]);
        assert_eq!(kernel.output_word("out"), 30); // in range

        kernel.eval_coords(&[100]);
        assert_eq!(kernel.output_word("out"), 50); // above max
    }

    #[test]
    fn jit_interleave() {
        let steps = vec![(JitOp::Interleave, vec![0, 1], vec![2])];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 2);
        let mut kernel = compile_jit_raw(2, 3, steps, output_map, Vec::new()).unwrap();

        kernel.eval_coords(&[0b101, 0b010]);
        // Same as the Interleave node test: result = 0b011001
        assert_eq!(kernel.output_word("out"), 0b01_10_01);
    }

    #[test]
    fn jit_mixed_radix() {
        // 100 × 1000 × unbounded
        let steps = vec![(
            JitOp::MixedRadixConst(vec![100, 1000, 0]),
            vec![0],
            vec![1, 2, 3],
        )];
        let mut output_map = HashMap::new();
        output_map.insert("d0".into(), 1);
        output_map.insert("d1".into(), 2);
        output_map.insert("d2".into(), 3);
        let mut kernel = compile_jit_raw(1, 4, steps, output_map, Vec::new()).unwrap();

        // 4201337 → (37, 13, 42)
        kernel.eval_coords(&[4_201_337]);
        assert_eq!(kernel.output_word("d0"), 37);
        assert_eq!(kernel.output_word("d1"), 13);
        assert_eq!(kernel.output_word("d2"), 42);
    }

    #[test]
    fn jit_unit_interval() {
        let steps = vec![(JitOp::UnitInterval, vec![0], vec![1])];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();

        kernel.eval_coords(&[0]);
        let v = f64::from_bits(kernel.output_word("out"));
        assert!((v - 0.0).abs() < 1e-10);

        kernel.eval_coords(&[u64::MAX]);
        let v = f64::from_bits(kernel.output_word("out"));
        assert!((v - 1.0).abs() < 1e-10);
    }

    #[test]
    fn jit_f64_to_u64() {
        // Store 3.7 as f64 bits in coord slot, convert to u64
        let steps = vec![(JitOp::F64ToU64, vec![0], vec![1])];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();

        kernel.eval_coords(&[3.7f64.to_bits()]);
        assert_eq!(kernel.output_word("out"), 3); // truncate toward zero
    }

    #[test]
    fn jit_round_to_u64() {
        let steps = vec![(JitOp::RoundToU64, vec![0], vec![1])];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();

        kernel.eval_coords(&[3.7f64.to_bits()]);
        assert_eq!(kernel.output_word("out"), 4);

        kernel.eval_coords(&[3.2f64.to_bits()]);
        assert_eq!(kernel.output_word("out"), 3);
    }

    #[test]
    fn jit_clamp_f64() {
        let steps = vec![(
            JitOp::ClampF64Const(0.0f64.to_bits(), 1.0f64.to_bits()),
            vec![0],
            vec![1],
        )];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();

        kernel.eval_coords(&[(-0.5f64).to_bits()]);
        assert_eq!(f64::from_bits(kernel.output_word("out")), 0.0);

        kernel.eval_coords(&[0.5f64.to_bits()]);
        assert_eq!(f64::from_bits(kernel.output_word("out")), 0.5);

        kernel.eval_coords(&[1.5f64.to_bits()]);
        assert_eq!(f64::from_bits(kernel.output_word("out")), 1.0);
    }

    #[test]
    fn jit_lerp() {
        let steps = vec![(
            JitOp::LerpConst(10.0f64.to_bits(), 20.0f64.to_bits()),
            vec![0],
            vec![1],
        )];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();

        kernel.eval_coords(&[0.0f64.to_bits()]);
        assert_eq!(f64::from_bits(kernel.output_word("out")), 10.0);

        kernel.eval_coords(&[1.0f64.to_bits()]);
        assert_eq!(f64::from_bits(kernel.output_word("out")), 20.0);

        kernel.eval_coords(&[0.5f64.to_bits()]);
        assert_eq!(f64::from_bits(kernel.output_word("out")), 15.0);
    }

    #[test]
    fn jit_scale_range() {
        let steps = vec![(
            JitOp::ScaleRangeConst(10.0f64.to_bits(), 10.0f64.to_bits()),
            vec![0],
            vec![1],
        )];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();

        kernel.eval_coords(&[0]);
        let v = f64::from_bits(kernel.output_word("out"));
        assert!((v - 10.0).abs() < 0.001);

        kernel.eval_coords(&[u64::MAX]);
        let v = f64::from_bits(kernel.output_word("out"));
        assert!((v - 20.0).abs() < 0.001);
    }

    #[test]
    fn jit_quantize() {
        let steps = vec![(JitOp::QuantizeConst(10.0f64.to_bits()), vec![0], vec![1])];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();

        kernel.eval_coords(&[13.0f64.to_bits()]);
        assert_eq!(f64::from_bits(kernel.output_word("out")), 10.0);

        kernel.eval_coords(&[17.0f64.to_bits()]);
        assert_eq!(f64::from_bits(kernel.output_word("out")), 20.0);
    }

    #[test]
    fn jit_discretize() {
        let steps = vec![(
            JitOp::DiscretizeConst(100.0f64.to_bits(), 10),
            vec![0],
            vec![1],
        )];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();

        kernel.eval_coords(&[0.0f64.to_bits()]);
        assert_eq!(kernel.output_word("out"), 0);

        kernel.eval_coords(&[55.0f64.to_bits()]);
        assert_eq!(kernel.output_word("out"), 5);

        kernel.eval_coords(&[99.0f64.to_bits()]);
        assert_eq!(kernel.output_word("out"), 9);

        // Clamp above range
        kernel.eval_coords(&[200.0f64.to_bits()]);
        assert_eq!(kernel.output_word("out"), 9);
    }

    #[test]
    fn jit_chain_unit_interval_lerp() {
        // u64 → unit_interval → lerp(100, 200)
        let steps = vec![
            (JitOp::UnitInterval, vec![0], vec![1]),
            (
                JitOp::LerpConst(100.0f64.to_bits(), 200.0f64.to_bits()),
                vec![1],
                vec![2],
            ),
        ];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 2);
        let mut kernel = compile_jit_raw(1, 3, steps, output_map, Vec::new()).unwrap();

        kernel.eval_coords(&[0]);
        let v = f64::from_bits(kernel.output_word("out"));
        assert!((v - 100.0).abs() < 0.001);

        kernel.eval_coords(&[u64::MAX]);
        let v = f64::from_bits(kernel.output_word("out"));
        assert!((v - 200.0).abs() < 0.001);
    }

    #[test]
    fn jit_multi_step_chain() {
        // cycle → add(10) → mul(3) → mod(100)
        let steps = vec![
            (JitOp::AddConst(10), vec![0], vec![1]),
            (JitOp::MulConst(3), vec![1], vec![2]),
            (JitOp::ModConst(100), vec![2], vec![3]),
        ];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 3);
        let mut kernel = compile_jit_raw(1, 4, steps, output_map, Vec::new()).unwrap();

        kernel.eval_coords(&[5]);
        // (5 + 10) * 3 = 45, 45 % 100 = 45
        assert_eq!(kernel.output_word("out"), 45);
    }

    // ── Parameter helper predicates ────────────────────────────

    #[test]
    fn jit_is_positive_check_passes_positive() {
        let steps = vec![(
            JitOp::IsPositiveCheck {
                name_ptr: 0,
                name_len: 0,
            },
            vec![0],
            vec![1],
        )];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();
        kernel.eval_coords(&[42]);
        assert_eq!(kernel.output_word("out"), 42);
        // Large values pass through unchanged — happy path is a
        // bare store, not a clamp.
        kernel.eval_coords(&[u64::MAX]);
        assert_eq!(kernel.output_word("out"), u64::MAX);
    }

    #[test]
    fn jit_in_range_check_passes_interior() {
        let steps = vec![(JitOp::InRangeCheck(10, 100), vec![0], vec![1])];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();
        kernel.eval_coords(&[50]);
        assert_eq!(kernel.output_word("out"), 50);
        // Boundaries are inclusive.
        kernel.eval_coords(&[10]);
        assert_eq!(kernel.output_word("out"), 10);
        kernel.eval_coords(&[100]);
        assert_eq!(kernel.output_word("out"), 100);
    }

    // Violation paths longjmp back to `invoke_with_catch` and
    // surface as ordinary panics; the tests below catch them
    // in-process.

    #[test]
    fn jit_is_one_of_check_passes_allowed_values() {
        let steps = vec![(
            JitOp::IsOneOfCheck {
                allowed: vec![1, 2, 3, 5, 8],
                set_ptr: 0,
                set_len: 0,
            },
            vec![0],
            vec![1],
        )];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();
        // Every allowed value passes straight through.
        for v in [1u64, 2, 3, 5, 8] {
            kernel.eval_coords(&[v]);
            assert_eq!(kernel.output_word("out"), v);
        }
    }

    #[test]
    fn jit_is_one_of_check_accepts_single_element_allow_list() {
        // Degenerate case — one-value allow-list reduces to an
        // equality check with panic on mismatch.
        let steps = vec![(
            JitOp::IsOneOfCheck {
                allowed: vec![42],
                set_ptr: 0,
                set_len: 0,
            },
            vec![0],
            vec![1],
        )];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();
        kernel.eval_coords(&[42]);
        assert_eq!(kernel.output_word("out"), 42);
    }

    // ── Catchable panic from JIT predicate fails ──────────────
    //
    // The extern fail helpers use `_longjmp` back to the Rust
    // wrapper, which then raises a Rust `panic!` carrying the
    // violation message. The panic originates in Rust land
    // (the JIT frame has already been jumped past), so its
    // unwind works through Rust-personality FDEs and
    // `std::panic::catch_unwind` catches it normally.

    fn extract_panic_msg(payload: Box<dyn std::any::Any + Send + 'static>) -> String {
        payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_else(|| "(non-string panic)".into())
    }

    #[test]
    fn jit_is_positive_violation_is_catchable() {
        let steps = vec![(
            JitOp::IsPositiveCheck {
                name_ptr: 0,
                name_len: 0,
            },
            vec![0],
            vec![1],
        )];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();
        let err =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| kernel.eval_coords(&[0])))
                .expect_err("JIT violation should panic");
        assert!(extract_panic_msg(err).contains("must be > 0"));
    }

    #[test]
    fn jit_in_range_violation_is_catchable() {
        let steps = vec![(JitOp::InRangeCheck(10, 100), vec![0], vec![1])];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();

        let err =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| kernel.eval_coords(&[5])))
                .expect_err("below-range should panic");
        assert!(extract_panic_msg(err).contains("outside [10, 100]"));

        let err =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| kernel.eval_coords(&[500])))
                .expect_err("above-range should panic");
        assert!(extract_panic_msg(err).contains("outside [10, 100]"));
    }

    #[test]
    fn jit_is_one_of_violation_is_catchable() {
        let steps = vec![(
            JitOp::IsOneOfCheck {
                allowed: vec![1, 3, 5],
                set_ptr: 0,
                set_len: 0,
            },
            vec![0],
            vec![1],
        )];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();
        let err =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| kernel.eval_coords(&[2])))
                .expect_err("disallowed value should panic");
        assert!(extract_panic_msg(err).contains("not in allowed set"));
    }

    #[test]
    fn invoke_with_catch_restores_slot_after_foreign_panic() {
        // A non-JIT panic from inside `f()` (simulating a bug
        // in a hybrid-closure step or any other non-longjmp
        // path that may run between setjmp and return) must
        // still leave the thread-local JIT_JMP_BUF slot in a
        // consistent state. The next `invoke_with_catch` that
        // actually calls into JIT code should see a clean
        // sentinel.
        let caught = std::panic::catch_unwind(|| {
            invoke_with_catch(|| panic!("foreign panic"));
        });
        assert!(caught.is_err(), "foreign panic should propagate out");

        // Subsequent legitimate JIT violation is still caught.
        let steps = vec![(
            JitOp::IsPositiveCheck {
                name_ptr: 0,
                name_len: 0,
            },
            vec![0],
            vec![1],
        )];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();
        let err =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| kernel.eval_coords(&[0])))
                .expect_err("JIT violation should panic cleanly after foreign panic");
        assert!(extract_panic_msg(err).contains("must be > 0"));

        // And the happy path too — no stale pointer lingering.
        kernel.eval_coords(&[42]);
        assert_eq!(kernel.output_word("out"), 42);
    }

    #[test]
    fn jit_kernel_survives_multiple_violations() {
        // After a caught violation the kernel remains usable —
        // the jmp_buf slot is correctly cleared and a
        // subsequent happy-path eval returns normally.
        let steps = vec![(
            JitOp::IsPositiveCheck {
                name_ptr: 0,
                name_len: 0,
            },
            vec![0],
            vec![1],
        )];
        let mut output_map = HashMap::new();
        output_map.insert("out".into(), 1);
        let mut kernel = compile_jit_raw(1, 2, steps, output_map, Vec::new()).unwrap();

        for _ in 0..3 {
            let _ =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| kernel.eval_coords(&[0])))
                    .expect_err("violation should still panic");
        }
        // Happy path still works.
        kernel.eval_coords(&[42]);
        assert_eq!(kernel.output_word("out"), 42);
    }

    /// The engine ladder's graph (crates/polydat/examples), with each
    /// `mod` as a `mul` and `u64_xor` as a `u64_add`, the nodes of the
    /// same shape this crate's test library has.
    const LADDER: &str = "input cycle: u64\ninput tenant_seed: u64\ninput operation_seed: u64\n\
        seeded_cycle := u64_add(cycle, tenant_seed)\nidentity_entropy := hash(seeded_cycle)\n\
        account_id := mul(identity_entropy, 10000000)\n\
        route_seed := u64_add(account_id, operation_seed)\nroute_entropy := hash(route_seed)\n\
        shard := mul(route_entropy, 64)\n\
        payload_seed := u64_add(identity_entropy, operation_seed)\n\
        payload_entropy := hash(payload_seed)\npayload_class := mul(payload_entropy, 8)\n\
        token_seed := u64_add(route_entropy, payload_entropy)\nevent_token := hash(token_seed)\n";

    /// Pure native's units and native's segments for `src`.
    fn unit_counts(src: &str) -> (usize, usize) {
        let asm = || {
            crate::dsl::compile::compile_to_assembler(
                src,
                &crate::dsl::compile::CompileOptions::default(),
            )
            .unwrap()
        };
        let pure = asm()
            .try_compile_pure_jit_raw()
            .unwrap()
            .core
            .cones
            .unit_count();
        let native = crate::dsl::compile::compile(
            src,
            &crate::dsl::compile::CompileOptions::default().engine(
                crate::compile::select::Engine::Native(crate::compile::select::Provenance::Raw),
            ),
        )
        .unwrap()
        .plan()
        .native_segments;
        (pure, native)
    }

    /// A program with no extern plans the units it always did: the
    /// ladder's graph is one unit on pure native and one segment on
    /// native. An extern splits the nodes that depend on it from those
    /// that do not, on both: with `operation_seed` an extern, the
    /// identity path, which does not read it, is a unit of its own.
    #[test]
    fn only_an_extern_splits_a_unit() {
        assert_eq!(unit_counts(LADDER), (1, 1));
        let extern_seed = LADDER.replace(
            "input operation_seed: u64",
            "extern operation_seed: u64 = 7",
        );
        assert_eq!(unit_counts(&extern_seed), (2, 2));
        // `b` reads `mode` and `c` reads `b`; `t` and `a` depend on
        // neither, so they are one unit and `b` and `c` another.
        let shape = "input x: u64\nMODE\nt := hash(x)\na := hash(t)\n\
                     b := u64_add(t, mode)\nc := add(b, 1)\n";
        assert_eq!(
            unit_counts(&shape.replace("MODE", "input mode: u64")),
            (1, 1)
        );
        assert_eq!(
            unit_counts(&shape.replace("MODE", "extern mode: u64 = 3")),
            (2, 2)
        );
    }

    /// A rounds function built by `body` over the buffer pointer, the
    /// way [`compile_jit_module`] builds one: three pointer parameters
    /// and a return of `0`.
    fn rounds_ir(body: impl FnOnce(&mut FunctionBuilder, ir::Value)) -> ir::Function {
        let mut sig = ir::Signature::new(cranelift_codegen::isa::CallConv::SystemV);
        for _ in 0..3 {
            sig.params.push(AbiParam::new(types::I64));
        }
        sig.returns.push(AbiParam::new(types::I64));
        let mut func = ir::Function::with_name_signature(ir::UserFuncName::default(), sig);
        let mut fctx = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut func, &mut fctx);
        let block = builder.create_block();
        builder.append_block_params_for_function_params(block);
        builder.switch_to_block(block);
        builder.seal_block(block);
        let buffer = builder.block_params(block)[1];
        body(&mut builder, buffer);
        let done = builder.ins().iconst(types::I64, 0);
        builder.ins().return_(&[done]);
        builder.finalize();
        func
    }

    /// The slots `func` still loads and stores, in order.
    fn slot_traffic(func: &ir::Function) -> (Vec<usize>, Vec<usize>) {
        let entry = func.layout.entry_block().expect("an entry block");
        let (buffer, scratch) = (
            func.dfg.block_params(entry)[1],
            func.dfg.block_params(entry)[2],
        );
        let (mut loads, mut stores) = (Vec::new(), Vec::new());
        for block in func.layout.blocks() {
            for inst in func.layout.block_insts(block) {
                match slot_access(func, inst, buffer, scratch) {
                    SlotAccess::Load(slot, _) => loads.push(slot),
                    SlotAccess::Store(slot, _) => stores.push(slot),
                    _ => {}
                }
            }
        }
        (loads, stores)
    }

    /// A call of a helper at an address, which may read and write any
    /// slot, as the kits and string producers do.
    fn helper_call(builder: &mut FunctionBuilder, buffer: ir::Value) {
        let mut sig = ir::Signature::new(cranelift_codegen::isa::CallConv::SystemV);
        sig.params.push(AbiParam::new(types::I64));
        let sig = builder.import_signature(sig);
        let callee = builder.ins().iconst(types::I64, 0x1000);
        builder.ins().call_indirect(sig, callee, &[buffer]);
    }

    /// A rounds function carries a value between its steps in a
    /// register: a slot only the round's own steps read is neither
    /// stored nor loaded again, and a slot the round's caller reads
    /// (`kept`) is stored once, with its last value.
    #[test]
    fn a_rounds_function_carries_values_between_steps_in_registers() {
        let mut func = rounds_ir(|b, buffer| {
            let x = load_slot(b, buffer, 0);
            store_slot(b, buffer, 5, x);
            let y = load_slot(b, buffer, 5);
            let z = b.ins().iadd(x, y);
            store_slot(b, buffer, 6, z);
            store_slot(b, buffer, 7, z);
            let w = load_slot(b, buffer, 7);
            let v = b.ins().imul(w, z);
            store_slot(b, buffer, 7, v);
        });
        forward_round_slots(
            &mut func,
            RoundsFunction {
                kept: &[7],
                slots: 8,
                range: None,
            },
        );
        assert_eq!(slot_traffic(&func), (vec![0], vec![7]));
    }

    /// A helper's call may read any slot and write any slot: every store
    /// before it stays, and no value held before it is used after it.
    #[test]
    fn a_helper_call_keeps_the_stores_before_it_and_reloads_after_it() {
        let mut func = rounds_ir(|b, buffer| {
            let x = load_slot(b, buffer, 0);
            store_slot(b, buffer, 5, x);
            helper_call(b, buffer);
            let y = load_slot(b, buffer, 5);
            let z = b.ins().iadd(x, y);
            store_slot(b, buffer, 6, z);
        });
        forward_round_slots(
            &mut func,
            RoundsFunction {
                kept: &[6],
                slots: 8,
                range: None,
            },
        );
        assert_eq!(slot_traffic(&func), (vec![0, 5], vec![5, 6]));
    }

    /// A slot the function loads before it stores it reads what the
    /// round before left there, so its store stays though no step after
    /// it reads it.
    #[test]
    fn a_slot_read_from_the_round_before_keeps_its_store() {
        let mut func = rounds_ir(|b, buffer| {
            let x = load_slot(b, buffer, 3);
            let y = b.ins().iadd_imm(x, 1);
            store_slot(b, buffer, 3, y);
            store_slot(b, buffer, 4, y);
        });
        forward_round_slots(
            &mut func,
            RoundsFunction {
                kept: &[],
                slots: 8,
                range: None,
            },
        );
        assert_eq!(slot_traffic(&func), (vec![3], vec![3]));
    }

    /// A range loop built the way [`compile_jit_module`] builds one: four
    /// pointer parameters, the loop's head, a body adding one to the
    /// member read from slot 0 into slot 5, which leaves at a `None`
    /// when `leaves`, and the loop's tail.
    fn range_ir(leaves: bool) -> ir::Function {
        let mut sig = ir::Signature::new(cranelift_codegen::isa::CallConv::SystemV);
        for _ in 0..4 {
            sig.params.push(AbiParam::new(types::I64));
        }
        sig.returns.push(AbiParam::new(types::I64));
        let mut func = ir::Function::with_name_signature(ir::UserFuncName::default(), sig);
        let mut fctx = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut func, &mut fctx);
        let block = builder.create_block();
        builder.append_block_params_for_function_params(block);
        builder.switch_to_block(block);
        builder.seal_block(block);
        let buffer = builder.block_params(block)[1];
        let params = builder.block_params(block)[3];
        let range = RangeLoop {
            element: Some(2),
            carry: &[(5, 0)],
        };
        let looped = range_loop_head(&mut builder, buffer, params, range, leaves);
        let x = load_slot(&mut builder, buffer, 0);
        let i = load_slot(&mut builder, buffer, 2);
        if leaves {
            exit_on_none(&mut builder, i, 0);
        }
        let y = builder.ins().iadd(x, i);
        store_slot(&mut builder, buffer, 5, y);
        range_loop_tail(&mut builder, buffer, range, looped);
        builder.finalize();
        func
    }

    /// A range loop carries an accumulator member from the step that
    /// answers it to the step that reads it in the next round in a
    /// register, and the range's value too: the member's input slot is
    /// loaded once, before the first round, and its output slot stored
    /// once, after the last.
    #[test]
    fn a_range_loop_carries_the_accumulator_in_registers() {
        let mut func = range_ir(false);
        forward_round_slots(
            &mut func,
            RoundsFunction {
                kept: &[5],
                slots: 8,
                range: Some(RangeLoop {
                    element: Some(2),
                    carry: &[(5, 0)],
                }),
            },
        );
        assert_eq!(slot_traffic(&func), (vec![0], vec![5]));
    }

    /// Where a round may leave at a step's `None`, the loop stores each
    /// carried member into its input slot per round, which the caller
    /// reads as the round that left read it; the output slot is still
    /// stored once, after the last round, since the caller does not
    /// read it when a round leaves.
    #[test]
    fn a_range_loop_that_may_leave_keeps_what_its_caller_reads_then() {
        let mut func = range_ir(true);
        forward_round_slots(
            &mut func,
            RoundsFunction {
                kept: &[5],
                slots: 8,
                range: Some(RangeLoop {
                    element: Some(2),
                    carry: &[(5, 0)],
                }),
            },
        );
        assert_eq!(slot_traffic(&func), (vec![0], vec![0, 5]));
    }
}
