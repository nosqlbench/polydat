---
type: specification
title: Type System
timestamp: 2026-09-27
description: The static PortType contract on wires, its runtime Value representation, and the adapter catalog between types.
tags: [types]
---

# Type System

This document specifies the static type of every wire (`PortType`),
the runtime representation of values (`Value`), and the adapter
catalog: the set of conversion nodes the compiler and the host
boundary use to convert a value of one type to another.

**Related specifications.**
[Type-System Alignment](type_system_alignment.md) (how these types map
to compiled slots, Cranelift, and JSON);
[None Semantics](none_semantics.md) (the `None` sentinel);
[Input Variance](input_variance.md) (converter nodes for inputs whose
written type varies); [composition_substrate.md](composition_substrate.md)
(the typed-slot axioms T1–T3).

**Implementation.** `polydat-core/src/ast.rs` (`PortType`, `Value`),
`polydat-core/src/library/convert.rs` (adapter nodes),
`polydat-core/src/compile/assembly.rs::auto_adapter` (catalog
dispatch), `polydat-core/src/kernel/state.rs::adapt_boundary_value`
(boundary application).

## Terms

- **Carrier.** The `Value` variant that stores a port type's values
  at runtime. Several port types can share one carrier; for example,
  every unsigned integer width is carried by `Value::U64`.
- **Bit-stuffing.** Storing a narrower type in a wider carrier's low
  bits, as `U8` in `Value::U64` or an `f32` bit pattern in
  `Value::U64`. The port type records how to read the bits.
- **Adapter.** A node that converts a value of one port type to
  another. The assembler inserts adapters between a producer and a
  consumer whose types differ (§6.1).
- **Class A and class B.** An adapter is class A when it produces a
  value for every input and never fails; class B when some input has
  no result (a string that does not parse, a float out of an integer's
  range), in which case the adapter panics. §3 defines both classes
  and lists their members.
- **Host boundary.** The point where a value from outside the graph
  (a host write, or a value copied from an outer scope) enters a
  typed input slot.

---

## 1. PortType — the static wire contract

`PortType` is the type of the value a wire passes from its producer to
its consumers. Every `Port` (input or output) on every node declares
one. The assembler checks that each producer and consumer agree, and
where they do not, it inserts an adapter node from the catalog if one
exists for the pair (§6.1).

| Variant | Width | Storage at runtime | Notes |
| --- | --- | --- | --- |
| `U64`     | 64-bit unsigned | `Value::U64(u64)` | Workhorse: hash outputs, counters, primary keys |
| `I64`     | 64-bit signed   | `Value::I64(i64)` | **Honest signed carrier** (alignment §2) — display/JSON render negatives correctly |
| `U32`/`U16`/`U8` | narrow unsigned | `Value::U64` (zero-extended) | Widen to `U64` automatically |
| `I32`/`I16`/`I8` | narrow signed | `Value::I64` (sign-extended) | Widen to `I64` automatically |
| `F64`     | 64-bit float    | `Value::F64(f64)` | IEEE 754 double |
| `F32`     | 32-bit float    | `Value::U64` (as `f32::to_bits() as u64`) | Bit-stuffed; widens to `F64` |
| `F16`     | 16-bit float    | `Value::U64` (as `f16::to_bits() as u64`) | binary16; widens exactly to F32/F64 |
| `U128`/`I128` | 128-bit int | `Value::U128`/`I128(Bits128)` | Two u64 limbs (keeps `Value` at align 8); no named native lowering — a closure on the closure tier, a slot call of the kit on the native engine |
| `Reg128`, `RegI8x16`, `RegI16x8`, `RegI32x4`, `RegI64x2`, `RegF16x8`, `RegF32x4`, `RegF64x2` | 128-bit SIMD word | `Value::Reg128(Bits128, RegLanes)` | One register word under 8 lane-views; reg→reg is a free bitcast retag (alignment §3) |
| `Bool`    | logical          | `Value::Bool(bool)` | Distinct runtime variant |
| `Str`     | UTF-8 string     | `Value::Str(Arc<str>)` | Cheap-clone via Arc |
| `Bytes`   | raw bytes        | `Value::Bytes(Arc<[u8]>)` | Cheap-clone via Arc |
| `Json`    | serde_json Value | `Value::Json(Arc<serde_json::Value>)` | Cheap-clone via Arc |
| `Ext`     | adapter-contributed | `Value::Ext(Box<dyn ReflectedValue>)` | UUIDs, timestamps, IPs |
| `Handle`  | type-erased Arc  | `Value::Handle(Arc<dyn Any + Send + Sync>)` | Datasets, prepared stmts |
| `VecF32`/`VecF64`/`VecF16` | float lanes | `Value::Vec*(SliceArc<T>)` | Typed slices; native CQL vector binding |
| `VecI8`/`VecI16`/`VecI32`/`VecI64` | int lanes | `Value::Vec*(SliceArc<T>)` | Complete cranelift lane family (alignment §4) |
| `VecU64`  | list of `u64`s | `Value::VecU64(SliceArc<u64>)` | The list carrier for counts, ordinals and sizes (§1.7.2); keyword `vec_u64` |
| `VecBool` | list of truth values | `Value::VecBool(SliceArc<bool>)` | The list carrier for verdicts (§1.7.2); keyword `vec_bool` |
| `VecStr`  | list of strings | `Value::VecStr(SliceArc<Arc<str>>)` | The list carrier for text (§1.7.1); keyword `vec_str` |
| `Forms`/`Fragment`/`AdmittedRows` | dataset values | `Value::Dataset(DatasetValue)` | What a vector dataset publishes, as `vectordata`'s types (§1.8); keywords `forms`, `fragment`, `admitted_rows` |
| `Dyn`     | any type         | the value as it is | An input whose type may vary; a converter in front of its readers applies the catalog ([input_variance.md](input_variance.md)) |

The scalar-width set is the full cranelift scalar vocabulary
(every integer width in both signednesses, f16/f32/f64) minus
F128, which stable Rust cannot carry; the vector element set is
every cranelift lane type with a JSON Number projection. See
`type_system_alignment.md` for the derivation.

**Four storage classes** group the variants by how the runtime
stores them:

- **Single-word scalars** (`U8`–`U64`, `I8`–`I64`,
  `F16`/`F32`/`F64`, `Bool`) — one machine word per value, in three
  carriers (`Value::U64`, `Value::I64`, `Value::F64`) plus
  `Value::Bool`. The 64-bit types use their carrier directly, and the
  narrow widths are *bit-stuffed* into it. These types can be
  compiled to native code at P3.
- **Two-limb 128-bit** (`U128`, `I128`) — `Bits128([u64; 2])`, stored
  in two immediate slots (`Imm2`) in the compiled layout. There is no
  *named* native lowering (a translation written for the specific
  node): a 128-bit node runs its closure on the closure tier, and on
  the native engine the native code calls the node's closure kit (a
  *slot call*; [Compiled By-Reference Slots](compiled_handles.md) §6).
- **128-bit SIMD register plane** (`Reg128` + 7 lane-views) — a
  16-byte word with a `RegLanes` view tag; reg→reg retags are free
  bitcasts and the arithmetic ops JIT to native SIMD.
- **Arc-backed handles** (`Str`, `Bytes`, `Json`, the `Vec*` lane
  family, `VecStr`, `Handle`, and the boxed `Ext`) — cloning one is a single
  atomic reference-count increment, and consumer fibers share one
  allocation.

The sections below specify each family. A slot's declared `PortType`
is always the type contract; the runtime [`Value`] variant (§2) is how
the value is stored. Every type keyword of the table, each on an
`extern` but the 128-bit integers, which a cast makes here, and the
register views (§1.5):

```polydat compile
input cycle: u64
extern a: u8
extern b: u16
extern c: u32
extern d: i8
extern e: i16
extern f: i32
extern g: i64
extern j: f16
extern k: f32
extern l: f64
extern o: bool
extern p: str
extern q: bytes
extern r: json
extern s: ext
extern t: handle
extern u: vec_f32
extern v: vec_f64
extern w: vec_f16
extern x: vec_i8
extern y: vec_i16
extern z: vec_i32
extern aa: vec_i64
extern ab: vec_u64
extern ac: vec_bool
extern ad: vec_str
extern ae: forms
extern af: fragment
extern ag: admitted_rows
extern ah: dyn
wide := cycle as u128
signed := cycle as i128
```

### 1.1 Integer widths — `U8`/`U16`/`U32`/`U64`, `I8`/`I16`/`I32`/`I64`

The integer vocabulary is every cranelift scalar width in both
signednesses. At runtime **all unsigned widths share `Value::U64`**
(zero-extended into the low bits) and **all signed widths share
`Value::I64`** (sign-extended) — the *honest signed carrier*
(alignment §2): a negative `I32` is stored as a negative `i64`, so
its display and JSON projection render `-1`, not `4294967295`. The
`PortType` is the sole record of the declared width; the carrier
only knows "u-bits" or "s-bits".

- **Storage cost** — one `u64` slot regardless of width. There is
  no `Value::U8`; an `U8` wire is a `Value::U64` whose producer
  promises the high 56 bits are zero.
- **The carrier invariant** — a narrow wire's carrier always holds a
  value of the narrow type: a `u8` wire a `Value::U64` of at most 255,
  an `i16` wire a `Value::I64` in `[-32768, 32767]`. A node's output
  holds it by construction, and each typed way a value enters a narrow
  slot from outside the graph holds it by refusal: a host write, a
  binder's copy and the cell a binder attaches, an input's default, and
  a converter (§4, [input_variance.md](input_variance.md) §5 to §7). No
  reader checks it, and the readers depend on it: a node body truncates
  the carrier to the type's width, and native code reads the whole
  word, so a value outside the range would be two different numbers.
  A shared cell is held to it as a slot is: the value a host makes a
  cell with and a host's publication to it are checked against the
  cell's type (`SharedCell::new`, `SharedCell::publish`, §4).
  The surface that writes a slot with no type to check is outside it,
  and is the caller's to keep: the interpreter's raw state
  (`PolydatKernel::state`), whose write to a slot no cell is bound to
  is unchecked and whose `attach_shared_cell` compares no types; its
  write to a cell-bound slot is held to the cell's type
  ([input_variance.md](input_variance.md) §11).
- **JIT (P3)** — because every width occupies one slot, narrow widths
  compile at no extra cost: widening is `uextend`/`sextend`, narrowing
  is a mask, all on the one `compiled_u64` register, with no boxing.
- **Conversions** — widening (`u8 → u64`, `u32 → i64`, …) is class A
  and auto-inserted; narrowing is class B (range-checked, boundary
  only). See §3.
- **Literals** — an integer literal in an expression is a `U64`. As a
  typed slot's starting value, an extern's default or a typed `shared`
  cell's initializer, an integer literal, possibly negated, is a value
  of the declared width in its carrier (`extern d: i16 = -300` is
  `Value::I64(-300)`), held to the width's range at the build
  ([polydat_grammar.md](polydat_grammar.md) §12, §5.2).
- **Use** — `U64` is the workhorse (hashes, counters, keys); the
  narrow widths exist so a node can declare the *real* column width
  (CQL `tinyint`/`smallint`/`int`) and bind it natively without a
  widening detour.

### 1.2 128-bit integers — `U128` / `I128`

The cranelift `I128` lane under both signedness readings. Unlike
the ≤64-bit widths, a 128-bit value does not fit a single `u64`
slot, so it has its **own `Value` variants** (`U128`, `I128`),
each carrying a [`Bits128`] — two little-endian `u64` limbs
(`[lo, hi]`). Storing two limbs instead of a raw Rust `u128` keeps
`Value`'s alignment at 8 and its footprint inside the 40-byte
buffer-slot envelope, which a size probe in the suite guards.

- **No *named* native lowering** — 128-bit integer operations run
  as ordinary evals on the interpreter; on the closure tier the node
  runs its closure, and on the native engine it is a slot call of
  its kit from native code (`JitOp::SlotCall`), over two immediate
  slots. The result is the same on all four engines (the interpreter,
  the closure tier, native, and pure native). For the arithmetic, the
  two limbs are reassembled into a native `u128`/`i128` in two
  register moves and split again afterwards.
- **JSON** — projects as a **decimal string**, not a JSON Number
  (which tops out at the `u64`/`i64`/`f64` leaves); the extractor
  also accepts an in-range Number for convenience.
- **`Bytes`** — exactly 16 little-endian bytes.
- **Conversions** — every ≤64-bit integer and `Bool` widens into
  `U128`/`I128` (class A); `→ f64` is class A; every narrowing back
  out (`→ {u8…i64, f16, f32}`) is a range-checked class-B boundary
  adapter.

### 1.3 Floats — `F16` / `F32` / `F64`

IEEE 754 binary16 / binary32 / binary64. `F64` is the primary
float and the canonical widening target. `F32` and `F16` are
**bit-stuffed**: a node that outputs `F32` stores
`f32::to_bits() as u64` in `Value::U64` (and `F16` stores its
16-bit pattern the same way), so they cost one slot and JIT like
integers. The bit pattern is the only stored form of an `F32` or `F16`
slot: a host that holds an `f64` converts it with `convert::to_port`
before it writes, and a write of a `Value::F64` to such a slot is
refused as a value of another type (§4). A `Value::U64` above
`u32::MAX` is not a bit pattern of an `F32`, nor one above `u16::MAX`
of an `F16`, and is refused as out of range.

- **Literals** — a float literal in an expression is an `F64`. As a
  typed slot's starting value (an extern's default, a typed `shared`
  cell's initializer), an integer or a float literal, possibly negated,
  is a value of the declared float type: the `f64` itself, or the `F32`
  or `F16` bit pattern `convert::to_port` converts it to
  ([polydat_grammar.md](polydat_grammar.md) §12).
- **`F128` is absent** — stable Rust has no `f128` carrier, so the
  scalar float set stops at `F64` (alignment §2).
- **Conversions** — `f16 → f32 → f64` widens exactly (every `f16`
  is exact in `f32`/`f64`). `int → f64` is always class A (total,
  rounds above 2⁵³); `int → f32`/`f16` is class A only when the
  integer fits the target's exact-int window (`u8`/`i8` → `f16`,
  `u8`/`u16`/`i8`/`i16` → `f32`), else class B. Float → int is
  always explicit/boundary (rounding + NaN/Inf are user choices).
- **As JSON** — a float is its JSON number, and NaN, `inf` and `-inf`,
  which JSON has no number for, are `null` in every JSON output (§3.4).
  A text or CSV encoding writes their text, `NaN`, `inf`, `-inf`.

### 1.4 Boolean — `Bool`

A distinct `Value::Bool(bool)` variant (not bit-stuffed) used by
conditional ops, selection nodes, and flag computation. Every
comparison (`== != < > <= >=` over every type, and the `u64_*`,
`f64_*`, `str_*` and `bool_*` nodes they lower to), `&&`, `||`, `!`
over anything but an integer, and `truth(x)` produce a `Bool`
([polydat_grammar.md](polydat_grammar.md) §6.3, §7). `true` and
`false` are its literals, and no number is one. `Bool` widens to
**every** numeric width as `1`/`0` (class A), so a comparison is a
number wherever a number is wanted: `(x > 1) + (y > 1)` is a `u64`
count, its operands widened. The other way is no widening: a value's
truth is a reading a program writes (`x as bool`, `truth(x)`, a
condition), by the language's one truth rule (polydat_grammar.md §7.2),
so the catalog's conversions of a number to `Bool` (a nonzero test,
`NaN` true) are class B, the boundary's alone: a number wired to a
`Bool` port is refused, and a host's number written to a `bool` slot is
read for its truth.

- **Native code** — a `Bool` occupies one slot holding the word `0`
  or `1`, the bits a comparison wrote when it answered a `u64`, so a
  comparison, `&&`, `||` and `if` run the same instructions. The
  widening to an integer of any width is the same word in the target's
  carrier, so it is no step at all: the reader reads the comparison's
  slot (§6.1).
- **Shown** — as `true` or `false` in JSON (a JSON boolean), CSV, a
  tile hole, `printf`, a string interpolation and `str` concatenation,
  and `type_of` names it `bool`.

The literals, a comparison counted as a number, a truth read with `as
bool`, and nodes named `is_…` and `has_…`, which answer `bool`
([library_catalog.md](library_catalog.md), "Truth-valued nodes answer
`bool`"):

```polydat compile
input cycle: u64
extern xs: vec_f64 = "[1.0, 1.1, 0.9, 1.0]"
yes := true
no := !yes
both := (cycle > 1) && yes
count := (cycle > 1) + (cycle > 5)
t := cycle as bool
steady := is_stable(xs, 0.1, 2)
present := has_value(cycle)
```

### 1.5 SIMD register plane — `Reg128` + lane views

A `Reg128` is a **128-bit SIMD register word** carried as
`Value::Reg128(Bits128, RegLanes)`: the 16 bytes plus a
[`RegLanes`] tag recording the *current* interpretation. The seven
typed `PortType`s name a homogeneous lane reading of the same
word:

| PortType | Lanes | PortType | Lanes |
| --- | --- | --- | --- |
| `RegI8x16` | `[i8; 16]` | `RegI64x2` | `[i64; 2]` |
| `RegI16x8` | `[i16; 8]` | `RegF16x8` | `[f16; 8]` |
| `RegI32x4` | `[i32; 4]` | `RegF32x4` | `[f32; 4]` |
| `Reg128` (`Raw`) | algorithm-defined bytes | `RegF64x2` | `[f64; 2]` |

- **Views are free bitcasts** — every reg→reg wire is healed by
  the assembler with a `__reg_view_*` retag node (one per view,
  `__reg_view_raw` … `__reg_view_f64x2`) that changes the `RegLanes`
  tag and touches **no bits** (alignment §3). They are registered
  nodes like every other adapter, so a program and the conversion
  fuzzer can both call them by name.
  A word can be `[i64; 2]` for one op, raw bytes for a shuffle, and
  `[f32; 4]` for a dot product, at zero cost. This is the one
  family where every intra-plane conversion is class A and every
  cross-plane conversion (reg ↔ scalar/container/vec) is absent —
  a closed clique (§3).
- **Native SIMD JIT** — the element-wise ops (`add`/`sub`/`mul`
  across each lane family) and `reg_dot_f32` compile to native
  vector instructions. Integer lane arithmetic **wraps** (modular);
  range-checking belongs to the scalar adapter system, not the
  register ops.
- **Determinism** — `reg_dot_f32` uses a *fixed* reduction tree
  `((l0+l1)+(l2+l3))` so float dot products are bit-reproducible
  across machines (determinism rule D2).
- **Use** — SWAR/state-word algorithms, fixed-width SIMD kernels,
  and `reg_shuffle_bytes` (arbitrary byte permutation from a
  16-entry const mask). Nodes live in `polydat-nodes/src/register.rs`;
  the retag nodes in `polydat-core/src/library/register_view.rs`.
- **As a coordinate** — the register types are, with `u64`, the only
  types a coordinate is declared with
  ([input_variance.md](input_variance.md) §3). `input packet: reg_i32x4`
  is a register coordinate: one word, positioned by the host as two
  `u64` limbs with the low limb first, held as
  `Value::Reg128(limbs, RegLanes::I32x4)` on the interpreter and as two
  `Imm2` slots of limb data on the compiled engines, and read by its
  consumers under any view through the same retag nodes. It starts as
  the zero word. Every pair of limbs is a valid word under every view,
  so the write needs no check. The 128-bit integers are not coordinate
  types.

A register coordinate read under every view:

```polydat compile
input (cycle: u64, packet: reg_i32x4)
raw := packet as reg128
a := packet as reg_i8x16
b := packet as reg_i16x8
c := packet as reg_i64x2
d := packet as reg_f16x8
e := packet as reg_f32x4
f := packet as reg_f64x2
```

### 1.6 Strings, bytes, JSON — `Str` / `Bytes` / `Json`

The Arc-backed scalar containers. Each clones in one atomic
increment with no allocation:

- **`Str`** — `Arc<str>`, UTF-8. The universal sink: every numeric
  and `Bool` renders to `Str` via Display (class A), and so does
  `Json` (class A, `json_to_str`): a JSON string converts to its own
  text, so `"abc"` held as JSON is `abc`, and every other JSON value
  to its compact serialization (`{"a":1}`, `[1,2]`, `true`, `null`).
  Template interpolation shares the string by pointer rather than
  allocating a copy on each evaluation.
- **`Bytes`** — `Arc<[u8]>`. Little-endian serialisation target for
  every numeric, `Bool`, and the `Vec*` lanes. `Bytes ↔ Str` is
  lowercase hex; `Bytes ↔ Json` is a hex `Json::String`. Unsigned
  byte buffers are `Bytes`, not a `Vec` lane (§3.1).
- **`Json`** — `Arc<serde_json::Value>`. Structured capture and
  result-body projection share the tree by Arc; consumers that need
  an owned tree deep-clone at the use site. A non-finite float is
  JSON `null` (§3.4), which does not read back as the float, so
  `f64`/`f32`/`VecF32 → Json` are class B.

### 1.7 Typed vector lanes — `VecF32`/`VecF64`/`VecF16`, `VecI8`/`VecI16`/`VecI32`/`VecI64`

Typed slices (`Value::Vec*(SliceArc<T>)`) that pass vector data
from accessors to native-binding adapters with **no string-format or
byte-serialise step on any evaluation**. The element set is every
cranelift lane type that has a JSON Number projection — completing
the lane family alongside the register plane (alignment §4).

- **[`SliceArc<T>`]** — a typed slice handle with two storage
  modes: *owned* (`Arc<[T]>`, one allocation) or *zero-copy* (a raw
  `(ptr, len)` borrow into a long-lived owner such as an mmap'd
  dataset, kept alive by the owner's Arc). Clone is one atomic
  increment either way.
- **Native binding** — `VecF32`/`VecF64`/`VecF16` bind CQL
  `vector<float|double|half_float, N>`; `VecI8`/`VecI16`/`VecI32`/
  `VecI64` bind `vector<tinyint|smallint|int|bigint, N>`. The
  adapter handles dataset→column precision at bind time.
- **Catalog coverage** — all seven lanes inter-convert
  element-wise (widening lanes class A, narrowing / `float→int`
  class B, panic-on-bad-element like the scalar adapters) and each
  serialises to / parses from `Bytes` / `Json` / `Str` (§3). Only
  `Vec → scalar` is deliberately absent, because no reduction is
  canonical (§3.3).

### 1.7.1 A list of strings — `VecStr`

`VecStr` (keyword `vec_str`) is the list carrier for text, beside the
numeric lanes and the truth lane: a column of names a result
body holds (`body_column_str`), the labels a host matches against, a
list a workload writes as text. It is `Value::VecStr(SliceArc<Arc<str>>)`,
the same typed-slice handle as the lanes, whose elements are shared
strings: cloning the list is one atomic increment, and reading an
element out of it (`vec_at_str`, a `for` over it) is another, with no
string copied.

- **Lists like the lanes** — the list families (`vec_len_str`,
  `vec_at_str`, `vec_min_str`, `vec_max_str`, `vec_contains_str`,
  `vec_position_str`, `vec_count_below_str`, `vec_intersect_count_str`,
  `vec_set_eq_str`, `vec_eq_str`) are the lanes' families over
  strings, ordered by their bytes, and the `None` rules are theirs: an
  element past the end is `None` ([none_semantics.md](none_semantics.md)).
- **Text and JSON** — its display form and its conversion to `Str`
  are the compact JSON array of its strings (`["a","b \"c\""]`), its
  JSON a JSON array of JSON strings; both are total, class A.
  `Str → VecStr` and `Json → VecStr` read a JSON array of strings and
  fail by name on anything else, class B. `str_to_vec_str` is the
  first of these under a name a program calls, as `str_to_vec_i32` is
  for its lane.
- **Not a number lane** — a list of strings converts to no numeric
  lane and from none, and has no byte layout: an element is text, and
  reading a number out of text is a parse a program writes per element
  where it means one (§3.3).
- **Compiled slots** — a `Ref2` pair like every list, `(ptr, len)` over
  the elements, which are `Arc<str>`s
  ([Compiled By-Reference Slots](compiled_handles.md) §2). Not a narrow
  type: it has its own variant and no range to hold a value to.

```polydat compile
input cycle: u64
names := ["a", "b"]
n := vec_len_str(names)
first := vec_at_str(names, 0)
```

### 1.7.2 Lists of counts and of verdicts — `VecU64`, `VecBool`

`VecU64` (keyword `vec_u64`) holds `u64`s, the type a program counts,
indexes and sizes with, and `VecBool` (keyword `vec_bool`) holds truth
values, one verdict per element: `stability_profile`'s `n`, `covered`
and `scales` are `vec_u64`, and its `stable` a `vec_bool`. Each is
`Value::VecU64(SliceArc<u64>)` or `Value::VecBool(SliceArc<bool>)`, the
typed-slice handle of the lanes.

- **Lists** — a `vec_u64` has every list family, its element a `u64`
  (`vec_at_u64` is `None` past the end, `vec_min_u64` and `vec_max_u64`
  `None` for an empty list), and the reductions: `vec_sum_u64` is exact
  and `None` past `u64::MAX`, `vec_mean_u64` and `vec_variance_u64` read
  each element as the `f64` nearest it. A `vec_bool` has the families
  that do not order elements (`vec_len`, `vec_at`, `vec_contains`,
  `vec_position`, `vec_intersect_count`, `vec_set_eq`, `vec_eq`) and
  `vec_count_true`, how many hold; truth values have no order, and a
  count of verdicts is what adding them means. The families that order
  or add reach a `vec_bool` through its widening to `vec_u64`, as `min`
  and `sum` read a `bool` in the `u64` family.
- **Conversions as their scalars'** — a `vec_bool` widens to every
  numeric lane as 1 and 0 and a `vec_u64` to `vec_f64` (class A, as
  `bool → T` and `u64 → f64` are); a `vec_u64` narrows to every other
  lane and every lane narrows to a `vec_u64`, range-checked per element
  (class B), so a `vec_u64` and a `vec_i64` are not one another's
  widening, as `u64` and `i64` are not; a numeric lane reaches a
  `vec_bool` by each element's truth (nonzero, `-0.0` false, `NaN`
  true), class B as `x as bool` is. Text and JSON: `[1,2]` and
  `[true,false]`, both ways (class A out, class B in); bytes: eight
  little-endian bytes per `u64` and one byte, `0` or `1`, per `bool`.
- **Literals** — a list literal of integers none negated is a `vec_u64`
  and one of `bool`s a `vec_bool` where nothing declares its type
  (polydat_grammar.md §2.5); a declared list type types it as that.

The two literals, their families and reductions, and the widenings of
a list:

```polydat compile
input cycle: u64
extern v: vec_i32 = "[1, 2, 3]"
counts := [3, 1, 4]
flags := [true, false, true]
held := vec_count_true(flags)
total := vec_sum_u64(counts)
third := vec_at_u64(counts, 2)
ones := vec_sum_u64(flags)
mean := vec_mean_f64(counts)
as_counts := flags as vec_u64
wide := v as vec_f64
```

### 1.7.3 Lists made and cut per cycle

A list is a value like any other, so a program makes one of values it
computes and cuts one it reads, each typed by its elements' types and
its list's lane, never by a conversion:

- **Made** — a list literal with an element computed per cycle,
  `[n, b + 1, 3]` (polydat_grammar.md §2.5), is the list of its
  elements' one kind: `vec_bool` of `bool`s, `vec_str` of strings, and
  of numbers the list of their operator family, `vec_u64`, `vec_i64` or
  `vec_f64`, each element widened to it as an operator widens its
  operand. Its node is `vec_of_<t>` for those five lanes; a narrower
  lane is reached by the list's conversion where a port declares one.
- **Indexed** — `x[i]` is `vec_at(x, i)` (§6.4 of the grammar), an
  element of the list's lane read as the lane's wide scalar (`u64`,
  `i64`, `f64`, `bool` or `str`), and `None` past the end.
- **Cut** — `x[lo..hi]` is `vec_slice(x, lo, hi)`, `vec_tail(x, n)` the
  last `n` elements and `vec_last(x)` the last element (`None` for an
  empty list). A sub-list is of its list's type, `vec_slice` over a
  `vec_f32` a `vec_f32`, and holds the elements its range has, so it
  always exists. On the interpreter it is a view of its list's
  storage, the same `SliceArc` owner with its own range, one atomic
  increment and no copy; on a compiled engine its step copies the range
  into storage it keeps, as every `Ref2` producer publishes only its
  own storage ([Compiled By-Reference Slots](compiled_handles.md) §2).

```polydat compile
input cycle: u64
extern xs: vec_f32 = "[1.0, 2.0, 3.0]"
n := vec_len(xs)
made := [n, n + 1, 3]
cut := xs[1..]
tail := vec_tail(xs, 2)
newest := vec_last(xs)
second := xs[1]
```

`cut` and `tail` are `vec_f32`s, `newest` and `second` are `f64`s, and
`made` is a `vec_u64`.

### 1.8 Type-erased — `Ext` / `Handle`

Opaque handles the producer mints and the consumer downcasts;
never in the adapter catalog (§3).

- **`Ext`** — `Box<dyn ReflectedValue>`. Protocol-native values
  (UUIDs, timestamps, inet addresses) that flow through Polydat
  without boxing to strings. Consumers reach typed access via
  `ReflectedValue::try_as_str` / `try_as_u64` / `to_json_value` / …
  at the consume site.
- **`Handle`** — `Arc<dyn Any + Send + Sync>`. A resolved resource
  (dataset, prepared statement); the producer node (`dataset_open`,
  …) populates it and the consumer downcasts with
  `Value::as_handle::<T>()`. Each evaluation that reads it costs one
  `Arc::clone` and no allocation.

- **`Forms`**, **`Fragment`**, **`AdmittedRows`** — the dataset
  types, carried as `Value::Dataset(DatasetValue)`. Where a `Handle` is
  opaque and its consumer downcasts, a dataset wire states in its port
  type what it carries, and a host reads the value by matching
  `DatasetValue`, whose variants hold `vectordata`'s own types
  (`polydat::dataset_value`). `Forms` is the forms of a facet's
  records (a predicate facet's census with its layout, or a record
  facet's layout). It is a constant when its source is fixed at build,
  which is the usual case; it can also arrive as an input from the
  enclosing scope, held from the moment the kernel is bound, or be
  computed from a source that is not constant, and is then not known
  before a cycle. `Fragment` names
  one record among those forms for a cycle, by its form's index and its
  ordinal, so making one reads nothing and allocates nothing.
  `AdmittedRows` is the set of base positions a query's predicate
  admits, which is not read until it is asked. The variants exist only
  with the `vectordata` feature; without it the three are still type
  names and no value of them can be made. They are the structural
  pathway from a dataset to a host. The text pathway beside it, a
  record rendered by a packaged vernacular, is a `Str` and nothing
  else, so the two are never told apart by inspecting a value.
  A program says which forms a `Fragment` output can depend on before
  any cycle, on a kernel of any engine (`Kernel::dataset_sources`): the
  constant forms, the `forms` and `fragment` inputs, and the nodes that
  compute forms at run time.

<a id="source-string-resolution"></a>
**Source-string resolution.** A function may declare a default
resolver for its `Handle` ports (`FuncSig.default_resolver`, set by a
`Resolved<R, T>` argument). When a `Str` wire feeds a `Handle` port of
such a function, the compiler rewrites the call at compile time so the
string passes through the resolver, and the resolver node is part of
the compiled graph like any other node. A facet resolver names the
facet the port reads, so

```polydat
v := metadata_value_at("testdata:default", i)
```

compiles as

```polydat
v := metadata_value_at(dataset_open("testdata:default", "metadata_content"), i)
```

and a group resolver compiles the string into
`dataset_group_open(<string>)`. The rewrite applies only to this
pairing. Any other `Str` wire into a `Handle` port is a type error
(`type mismatch: cannot connect str output to handle input`),
because the adapter catalog has no conversion into `Handle` (§3). A source
string names a dataset in a catalog, or a dataset on disk by its path
(a path that exists is a path, as in vectordata's own specs), with the
profile after a colon. The
resolvers are the dataset openers of the `vectordata` feature, so a
build without that feature refuses the program with
`input '<port>' of '<function>' needs the <resolver> source-string
resolver, but polydat was built without the 'vectordata' feature`,
where `<resolver>` reads `Facet("<facet>")` or `Group`.

---

## 2. Value — the runtime representation

`Value` has fewer variants than `PortType` because
the bit-stuffed numeric forms share two storage
slots:

```rust
pub enum Value {
    U64(u64),                          // also U32/U16/U8 (zero-extended) and the F32/F16 bit patterns
    I64(i64),                          // honest signed carrier; also I32/I16/I8 (sign-extended)
    U128(Bits128), I128(Bits128),      // two u64 limbs (align-8 envelope)
    Reg128(Bits128, RegLanes),         // 128-bit SIMD word + its current lane-view tag
    F64(f64),                          // F64 only; F32 and F16 are bit patterns in U64
    Bool(bool),
    Str(Arc<str>),
    Bytes(Arc<[u8]>),
    Json(Arc<serde_json::Value>),
    Ext(Box<dyn ReflectedValue>),
    Handle(Arc<dyn Any + Send + Sync>),
    Dataset(DatasetValue),             // Forms, Fragment, AdmittedRows (§1.8)
    VecF32(SliceArc<f32>), VecF64(SliceArc<f64>), VecF16(SliceArc<half::f16>),
    VecI8(SliceArc<i8>), VecI16(SliceArc<i16>),
    VecI32(SliceArc<i32>), VecI64(SliceArc<i64>),
    VecStr(SliceArc<Arc<str>>),        // a list of strings, each shared (§1.7.1)
    None,                              // sentinel for absent / uninit
}
```

Note the floats: an `F32`-typed wire stores its bit pattern in
`Value::U64` (the `Wire for f32` impl in `derive_support.rs`), whether a
node produced it or a host wrote it, and `F16` follows the same
convention. `Value::F64` is the storage of `F64` alone, and
`satisfies_slot` refuses it for an `F32` or `F16` slot.

`Value::None` is the *absent* sentinel (§2.2).

`Value::port_type()` reports the *runtime variant's*
PortType, which collapses the narrow widths into their
carriers — U32/U16/U8 → U64, I32/I16/I8 → I64, F32/F16
→ their stuffed carrier — (or returns `PortType::U64`
for `None` as a placeholder). The static slot's declared `PortType`
is the canonical type contract; `Value::port_type()` names
the carrier, and is read where the carrier is what matters: to check
a value against a carrier type (`adapt_boundary_value`, the SIMD
tier's lane checks), to choose a conversion from what the value holds
(`convert::to_port`), to name what a refused value is in a
`WriteError`, and to choose a tile hole's JSON form when the hole
declares no type.

### 2.1 Carriers

Three helper types back the multi-`PortType` variants:

- **`Bits128([u64; 2])`** — little-endian limbs (`[lo, hi]`)
  behind `U128`, `I128`, and `Reg128`. The `[u64; 2]` (vs a raw
  `u128`) keeps `Value` at alignment 8 and inside the 40-byte slot
  envelope; reassembly to a native `u128`/`i128` is two register
  moves. Provides per-lane views (`lanes_i8` → `[i8; 16]`, …,
  `lanes_f16`/`f32`/`f64`) that the register plane reads.
- **`RegLanes`** — the view tag inside `Reg128`: `Raw` (algorithm-
  defined heterogeneous bytes) or one of the seven homogeneous
  readings (`I8x16` … `F64x2`). Changing the tag is a free bitcast
  (§1.5); the bytes never move.
- **`SliceArc<T>`** — the typed-slice handle behind every `Vec*`
  lane and behind `VecStr`, whose `T` is `Arc<str>`. Holds `(owner: Arc<dyn Any>, ptr, len)` so it supports both
  an owned `Arc<[T]>` and a zero-copy borrow into an mmap'd owner;
  clone is one atomic increment (§1.7).

### 2.2 The `None` sentinel

`Value::None` is the *absent* marker. It appears in freshly allocated
buffer slots before the first evaluation and as the "no value yet"
state of optional ports. Per [none_semantics.md](none_semantics.md) it
propagates through node evaluation: a node whose inputs include `None`
emits `None` on every output unless it declares
`PolydatNode::accepts_none_inputs()`. A node whose value does not
exist for inputs it has (`vec_at_i32` past the end) answers `None` and
declares `PolydatNode::may_answer_none()` (none_semantics.md, "Nodes
that answer None"). This holds on the interpreter, the closure tier,
and native; pure native refuses a pull whose output depends on an
unset extern and serves every other pull, and fails by name where a
node answers `None`, so no `None` arises there
([engines.md](engines.md) §3.3). `None` is not a `PortType`: no wire
declares `None`, and `Value::port_type()` answers `None` for it: the
absence of a value has no type, and no placeholder stands in for one.

### 2.2.1 Constant arguments

A node's constant parameter has a type, its slot (`SlotType`): `u64`,
`f64`, `str`, `bool`, or a list of one of them. A literal fills it only
when it is of that type: an integer for a `u64`, a float for an `f64`,
a string for a `str`, `true` or `false` for a `bool`. The one conversion a
constant takes is the lossless widening of an integer literal into an
`f64` slot, when the `f64` holds it exactly; a float is never read as
an integer, and nothing is read as a string. Any other literal is
refused when the program is built, naming the function, the parameter,
the type and the literal
([library_catalog.md](library_catalog.md), "Parameter resolution and
validation"). This is not the adapter catalog of §3, which converts
wires: a constant is baked into the node, and the node is built from
the value the program wrote or not at all.

A constant argument need not be written as a literal. A `const`
binding, or any expression of literals, library calls and such consts,
whose value is known when the program is built fills the parameter as
the literal of that value does: `const p := 0.9` then
`unfair_coin(cycle, p)` is `unfair_coin(cycle, 0.9)`, and `const p :=
"0.9"` is refused as the literal `"0.9"` is. A known value of `i64`
below zero is its negated literal, which an `f64` parameter takes as
`-4` is taken; a `bool` is `true` or `false` for a `bool` parameter and of the
wrong kind for any other; a value no literal writes (a vector, JSON,
bytes) is of the wrong kind for every parameter. An expression whose
value is fixed only when the kernel is initialized (a `const` over an
extern, an extern with no default read directly, such as a `for` body's
tuple value) fills a state parameter then: the node's state is derived
from it when the kernel is initialized, checked the same way, in one
program for every value (polydat_grammar.md §8). An expression whose
value may change while the kernel lives (it reads an input, an extern
with a default directly, a binding that is not a `const`, or a module)
is refused, naming what it reads.

A `const` of a float, of an integer widened into an `f64` slot, and of
an extern, fixed when the kernel is initialized:

```polydat compile
input cycle: u64
extern length: u64 = 1000
const p := 0.9
const q := 1
const n := length
a := unfair_coin(cycle, p)
b := unfair_coin(cycle, q)
c := shuffle(cycle, size: n)
```

A list parameter's elements are the node's trailing constants. A list
fixed only when the kernel is initialized (`extern v: vec_u64 = [2, 3]`
and `const l := v`, then `mixed_radix(cycle, l)`) takes the place of the
list the program was typed with, the defaults' list, whatever its
length, as long as the node keeps the shape the program was built for:
three radixes where the program destructures two digits fail
initialization (polydat_grammar.md §8). The refusals:

```text
const p := "0.9"            # (as `unfair_coin(cycle, p)`) bad constant unfair_coin: p expects f64, got string "0.9"
const n := cycle            # (as `shuffle(cycle, size: n)`) shuffle: size takes a value fixed for the kernel's life; `n` reads the input `cycle` through the const `n`, which changes every cycle
(a, b) := mixed_radix(cycle, l)  # with v = [2, 3, 4] at initialization: bad constant mixed_radix: radixes gives the node 3 output(s) (u64, u64, u64), and the program was built for 2 (u64, u64): the value has to keep the shape the program's own value gives it
```

### 2.3 Untyped readers of a narrow float

Most ports read a value under their declared type, and a node reading
an `f32` port reads the bit pattern as the `f32` it is. Some ports
read a value by its `Value` variant alone: the node has no type to read
it by, and none of its outputs carries the port's type. These are the
*untyped readers* (`Port::untyped_reader`), and every `Value`
argument and `&[Value]` element of a library node is one unless the
node's `Value` return hands that value on. A `DeclaredValue` argument
is never one (below):

| Reader | Port |
| --- | --- |
| String interpolation, `printf`, `str_concat` | each argument |
| `to_json`, `json_text`, `json_array`, `json_object`, `json_with` | the value(s) |
| `exactly_one_value` | the value |
| A tile (`tile_render`) and `tile_encode` | each hole |
| `emit_row`, the row the `polydat` binary emits for `--emit` | each value |
| A comprehension's source or predicate, and `{name}` interpolation over a scope (`<dyn Lookup>::lookup`) | each name of the scope it reads |
| A kernel's scope coordinates (`scope_coordinates`, `format_scope_coordinate_path`) | each coordinate the scope owns |

Every type but two reads correctly by its variant: a narrow integer is
the number in `Value::U64` or `Value::I64`, a register word carries its
lane view in `Value::Reg128`, and a vector or a string has a variant of
its own. `f32` and `f16` have none, and their bit pattern in a
`Value::U64` reads as an integer: `"{x}"` of the `f32` 1.5 would be
`"1069547520"`. So wherever an `f32` or `f16` wire feeds an untyped
reader, or a `dyn` port (whose values are known by their variant), the
assembler reads it through the catalog's exact widening to `f64`
(`F32ToF64`, `F16ToF64`), one adapter per wire shared by all such
readers, and the reader sees a `Value::F64` holding the number. This
is the same on every engine: the adapter is in the graph each engine
receives (§6.1), and native code runs it natively.

The readers that write a value as text or JSON are not untyped
readers: `printf` (and so interpolation), `str_concat` (and so `+`),
`to_json`, `json_array`, `json_object`, `json_with`, `json_text` and
`emit_row` read each argument by the type of the wire that feeds it
(`DeclaredValue`, `&[DeclaredValue]`), and a tile reads each hole
through a wire typed as the hole, which it narrows back after the
widening. So a narrow float is written as text at its own width
(§3.5): `"{x}"` of the `f32` 1.5 is `"1.5"`, of the `f32` nearest 0.1
`"0.1"`, `to_json(x)` the number `0.1`, a tile hole `0.1` under any
encoding, and an infinity or `NaN` is written as an `f64`'s is: its
text in a text position and `null` in JSON (§3.4). A `.N` precision,
in a `printf` or a tile hole, writes the exact value to `N` places.

A scope's names are read outside the graph, by a comprehension's
source or predicate, so no adapter stands in front of them. A scope
answers a name with the value as the wire carries it and the type the
wire declares (`Lookup::lookup_declared`, a `DeclaredValue`), and the
read decodes it by that type with the same exact widening
(`DeclaredValue::into_untyped`): `where {x} > 1` compares the number,
through a traversal the kernel opens and through any `Lookup` a host
evaluates in alike. A kernel's scope coordinates are read the same way
when the kernel takes them: each holds the value alone, so an `f32`
coordinate is the `f64` of its number in `ScopeCoord::vars` and in the
path `format_scope_coordinate_path` writes (`(w=1.5)`, not
`(w=1069547520)`).

A passthrough is not an untyped reader. `v := x`, `identity(x)`,
`inspect(x)` and the other nodes whose `Value` return carries their
argument's type keep the `f32`: a host's `pull("v")` returns the bit
pattern, as the type's carrier documents, and a host decodes it by the
output's declared type (`Kernel::output_type`), as the `polydat` binary
does for a traversal's rows when nothing is emitted.

A node that reads a value by its declared type takes it as a
`DeclaredValue` (`derive_support::DeclaredValue`, library_catalog.md
"Shapes"): the wire unwidened, with the port type the node was built
with for it. Its port is not an untyped reader, and the node decodes
the value by that type itself, so it reads every type by the type its
wire declares, not by the carrier the value rides in:

| Node | What it reads of an `f32` 1.5 | Of a `u8` 7 | Of an `f64` 1.5 |
| --- | --- | --- | --- |
| `type_of` | `"f32"` | `"u8"` | `"f64"` |
| `debug_repr` | `"F32(1.5)"` | `"U64(7)"` | `"F64(1.5)"` |
| `inspect` (stderr) | `[inspect:<label>] F32(1.5)` | `[inspect:<label>] U64(7)` | `[inspect:<label>] F64(1.5)` |
| `log_debug` … `log_error` | `log_info: 1.5` | `log_info: 7` | `log_info: 1.5` |

`type_of` names the declared type of every type (an `i16` is `"i16"`,
a register is its lane view), and of a `dyn` wire, whose values are
known by their variant, the type of the value it holds. `debug_repr`
and `inspect` write a narrow float as the number it holds, as the
shortest text that reads back as it at its own width, under its type's
name (`F16(0.25)`; the `f32` nearest 0.1 is `F32(0.1)`), and every
other value in `Value`'s `Debug` form; the `log_*` nodes write it as
`Value::to_display_string_as` does. `inspect` and the `log_*` nodes are passthroughs: what
they hand on is the value as it came, an `f32` still its bit pattern.

---

## 3. Adapter catalogs

Two catalogs live in
`polydat-core/src/compile/assembly.rs`, with a third, the one `as`
reads, made from them:

```rust
pub fn auto_adapter(from: PortType, to: PortType) -> Option<Box<dyn PolydatNode>>;
pub fn boundary_adapter(from: PortType, to: PortType) -> Option<Box<dyn PolydatNode>>;
pub fn cast_adapter(from: PortType, to: PortType) -> Option<Box<dyn PolydatNode>>;
```

Each function takes the source type `from` and the target type `to`
and returns the adapter node that converts a `from` value to `to`, or
`None` when the catalog has no adapter for the pair.

- **`auto_adapter`** is used for wires inside a graph. The assembler
  calls it when a producer node's output `PortType` differs from a
  consumer node's input `PortType`. It is strict: it never returns an
  adapter that can panic on its input, so any wire mismatch it cannot
  resolve is a compile-time error the author can see.
- **`boundary_adapter`** is used at the host boundary, through
  `adapt_boundary_value`. It is a strict superset of `auto_adapter`:
  it tries `auto_adapter` first and then adds every class-B adapter of
  §3 (the narrowings, and the `Str`/`Bytes`/`Json` parsers and
  extractors) for boundary values whose source is text or whose
  conversion can lose information.

- **`cast_adapter`** is what `<expr> as <type>` inserts
  (polydat_grammar.md §10): every `auto_adapter` entry, every parse of
  text `boundary_adapter` has (`str → T` for each `T` it parses: `"5"
  as u8`, `"-5" as i64`, `"2.5" as f64`, `"[1]" as json`, `"ff" as
  bytes`, `"[1,2]" as vec_i32`), the same reading an extern's or a
  shared cell's text default takes, and a float's or a float list's
  JSON (`f as json`, §3.4) and a float list's text. The program asked
  for the conversion by name, so a parse that can fail on its input is
  the program's to make; a lossy numeric narrowing is not here, since
  `as` does not choose a rounding (`f as u64` is refused and names
  `trunc_u64`, `round_u64`, `floor_u64` and `ceil_u64`).

```polydat compile
input cycle: u64
f := cycle as f64
s := cycle as str
j := cycle as json
n := "5" as u8
i := "-5" as i64
r := "2.5" as f64
v := "[1,2]" as vec_i32
```

```text
n := f as u64   # `(f as u64)`: `as u64` does not narrow an f64, whose rounding is the program's to choose: write `trunc_u64(x)` (toward zero), `round_u64(x)`, `floor_u64(x)` or `ceil_u64(x)`. `as` only widens and aligns (polydat_grammar.md §10).
```

When any of these returns `Some(node)`, that adapter node is
inserted into the wire chain. When it returns `None`, a bind fails
with `WriteError::FromParent`, or at compile time the assembler
returns an error, with `from` and `to` in the diagnostic.

The matrix below is **generated from the two catalog
functions** in `compile/assembly.rs` (the cell-level source of
truth) and covers every conversion type that has at least one
catalog entry. Cells: **A** (in `auto_adapter` — intra-graph +
boundary, never panics), **B** (in `boundary_adapter` only —
lossy/parseable/shape-checking, or a parser kept to the boundary
because its source is text), **·** (no adapter — refused as above:
a host write with `WriteError::TypeMismatch`, a binder's copy with
`WriteError::FromParent`, a wire by the assembler at compile time),
**─** (identity).

The narrow widths (`u8`/`i8`/`u16`/`i16`/`f16`) live in
`library/polyfill_narrow.rs`, the 128-bit integers in
`library/polyfill_128.rs`, and the macro-generated
matrix-completion adapters (every remaining narrowing + the full
vector-lane family) in `library/polyfill_complete.rs`. The matrix
is **complete** — every meaningful pair has an adapter, with only
the deliberate scalar↔vector exclusion left as `·` (§3.3). The
catalog's own property test enforces both the
widening invariant and total coverage.

```
from╲to  u8  i8 u16 i16 f16 u32 i32 f32 u64 i64 f64 u12 i12  bl str  by  js  vF  vI  vD  vL  vH  vS  v8  vU  vB  vT
u8        ─   B   A   A   A   A   A   A   A   A   A   A   A   B   A   A   A   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·
i8        B   ─   B   A   A   B   A   A   B   A   A   B   A   B   A   A   A   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·
u16       B   B   ─   B   B   A   A   A   A   A   A   A   A   B   A   A   A   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·
i16       B   B   B   ─   B   B   A   A   B   A   A   B   A   B   A   A   A   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·
f16       B   B   B   B   ─   B   B   A   B   B   A   B   B   B   A   A   B   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·
u32       B   B   B   B   B   ─   B   B   A   A   A   A   A   B   A   A   A   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·
i32       B   B   B   B   B   B   ─   A   B   A   A   B   A   B   A   A   A   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·
f32       B   B   B   B   B   B   B   ─   B   B   A   B   B   B   A   A   B   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·
u64       B   B   B   B   B   B   B   B   ─   B   A   A   A   B   A   A   A   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·
i64       B   B   B   B   B   B   B   B   B   ─   A   B   A   B   A   A   A   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·
f64       B   B   B   B   B   B   B   B   B   B   ─   B   B   B   A   A   B   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·
u12       B   B   B   B   B   B   B   B   B   B   A   ─   B   B   A   A   A   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·
i12       B   B   B   B   B   B   B   B   B   B   A   B   ─   B   A   A   A   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·
bl        A   A   A   A   A   A   A   A   A   A   A   A   A   ─   A   A   A   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·
str       B   B   B   B   B   B   B   B   B   B   B   B   B   B   ─   B   B   B   B   B   B   B   B   B   B   B   B
by        B   B   B   B   B   B   B   B   B   B   B   B   B   B   A   ─   B   B   B   B   B   B   B   B   B   B   ·
js        B   B   B   B   B   B   B   B   B   B   B   B   B   B   A   B   ─   B   B   B   B   B   B   B   B   B   B
vF        ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   B   A   B   ─   B   A   B   B   B   B   B   B   ·
vI        ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   A   A   A   A   ─   A   A   B   B   B   B   B   ·
vD        ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   B   A   B   B   B   ─   B   B   B   B   B   B   ·
vL        ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   A   A   A   B   B   A   ─   B   B   B   B   B   ·
vH        ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   B   A   B   A   B   A   B   ─   B   B   B   B   ·
vS        ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   A   A   A   A   A   A   A   B   ─   B   B   B   ·
v8        ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   A   A   A   A   A   A   A   A   A   ─   B   B   ·
vU        ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   A   A   A   B   B   A   B   B   B   B   ─   B   ·
vB        ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   A   A   A   A   A   A   A   A   A   A   A   ─   ·
vT        ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   A   ·   A   ·   ·   ·   ·   ·   ·   ·   ·   ·   ─

  A = always-defined (auto_adapter: intra-graph + boundary)
  B = boundary_adapter only — keeps intra-graph strict: can panic on
      input, or parses text (`str → js`, which never fails, §3.2)
      A is totality, not losslessness: a conversion that always
      produces a value is class A even where it rounds. `i32 → f32`
      and `i64 → f64` round past their mantissa, and `VecI32 → VecF32`
      rounds per lane; none can fail, so all three are A. What makes a
      pair B is that some input has no answer — a float that does not
      fit an integer, a string that does not parse.
  · = no adapter (scalar↔vector, and a list of strings to or from
      anything but str and json, intentionally — see §3.3)
  ─ = identity (no adapter needed)
  abbrev: u12=U128 i12=I128 bl=Bool by=Bytes js=Json
          vF=VecF32 vI=VecI32 vD=VecF64 vL=VecI64 vH=VecF16 vS=VecI16 v8=VecI8
          vU=VecU64 vB=VecBool vT=VecStr
```

The grid is **complete**: every meaningful pair has an adapter, and
the only `·` cells are **scalar ↔ vector** and **a list of strings ↔
anything but `Str` and `Json`**, which are deliberately undefined
(§3.3). Two type groups have no row or column in the grid:

- **Register views** (`Reg128`, `RegI8x16` … `RegF64x2`) — any
  reg→reg pair is class A via a zero-cost `__reg_view_*` retag; reg ↔
  scalar/container/vec is never in the catalog (a closed clique).
- **`Ext` / `Handle`** — never adapted; typed access happens at
  the consume site (`ReflectedValue` / `as_handle::<T>()`).

**Class A — always-defined** (lossless or fully-
defined for every valid runtime input). The
catalog's test (`class_a_spec` in
`tests/adapter_catalog_invariants.rs`) encodes the
numeric widenings and `Bool ↔ numeric` as a predicate
and proves `auto_adapter` covers every pair it admits.
The rest of class A below (`i32 → f32`, the `Str`,
`Bytes` and `Json` targets, the lane casts) is held by
the same test's re-derivation of the grid above from the
catalog (§3.3).

Always-defined is weaker than lossless, and the two are not
interchangeable: `u64 → f64` is class A and does not keep a value
above 2⁵³. Whether a conversion keeps the value is
computed from the two types' numeric domains and is what the
`_strict` embedding surfaces gate on — see
[expression_engine.md](expression_engine.md) §5.4.2.

- **Numeric widening** — the rule:
  unsigned → any **strictly-wider** integer of either signedness
  (`u8 → i16`, `u32 → i64`, `u16 → u128`, …); signed → any wider
  signed (`i8 → i64`, `i32 → i128`); float → wider float
  (`f16 → f32 → f64`); and `int → f64` always (the canonical float,
  total even when it rounds above 2⁵³). `int → f32`/`f16` joins
  class A when the integer fits the target's exact-int
  window (`u8`/`i8 → f16`; `u8`/`u16`/`i8`/`i16 → f32`), and for
  `i32 → f32`, which rounds past the mantissa but always has an
  answer (the matrix legend); every other `int → f32`/`f16` is a
  class-B cast.
- **X → Str** — every scalar numeric (narrow widths and
  `U128`/`I128` included) plus `Bool` render as a string via
  Display. `Json → Str` (`json_to_str`) gives a JSON string its own
  text, so `"abc"` held as JSON is `abc`, and every other JSON value
  (an object, an array, a number, a boolean, `null`) its compact
  serialization, the same text a tile writes for it in a text
  position ([polytile.md](polytile.md) §4.3).
- **Bool → numeric** — the 1/0 mapping, total and never panicking,
  to **every** numeric width, `U128`/`I128` included. The other
  direction, a number's truth, is class B (below).
- **X → Bytes** — little-endian serialize for every
  scalar numeric (narrow + 128-bit included), Bool,
  and every `Vec*` lane; always succeeds.
- **X → Json** — wraps as the corresponding
  `Json::Number` / `Json::Bool` / `Json::Array` (or
  a decimal string for `U128`/`I128`, which JSON
  numbers can't hold). Integer and Bool sources
  never panic; the integer lanes (`VecI8`…`VecI64`)
  are in this class because every integer element is
  representable. `F64/F32/F16→Json` and the float
  lanes `VecF32/VecF64/VecF16→Json` are class B
  because standard JSON has no number for a non-finite
  float, which they write as `null` (§3.4): the JSON
  does not read back as the float.
- **`VecStr → Str` / `Json`** — the compact JSON array of the
  strings, and that array as a JSON value. Every string has a JSON
  form, so both are total.
- **Widening lane casts** — every element-wise
  widening (`VecI8`→any lane,
  `VecI16→VecI32/VecI64/VecF32/VecF64`,
  `VecI32→VecF32/VecF64/VecI64`, `VecI64→VecF64`,
  `VecF16→VecF32/VecF64`, `VecF32→VecF64`), each total
  per element. All are exact but two, which round as
  their scalar casts do: `VecI32→VecF32` past the `f32`
  mantissa, and `VecI64→VecF64` above 2⁵³.

**Class B — boundary only** (lossy, parseable, or
shape-checking). Every class-B adapter but one can panic on
input; `Str→Json` never fails (§3.2) and is class B because it
parses text, which a wire inside a graph never does implicitly
(§4):

- **Numeric → Bool** — a number's truth by the one rule
  (polydat_grammar.md §7.2): false at zero (`0.0` and `-0.0`), true
  otherwise, `NaN` among them. Total, and kept to the boundary because
  a truth is a reading a program writes, never a widening.
- **Numeric narrowings + non-widening casts** —
  `U64→{U32, I64, I32, F32}`, `I64→{U64, U32, I32,
  F32}`, `F64→{U64, U32, I64, I32, F32}`, etc.
  Range-checked; panic on out-of-range. Float→int
  also panics on NaN/Inf. Narrow targets are
  reachable from the wide carriers
  (`{U64,U32,U16,I64,F64}→U8`,
  `{U64,U32,I64,F64}→U16`, the `I*→I8/I16` set,
  `{F64,F32,U64}→F16`); 128-bit narrows to every
  ≤64-bit numeric (`U128/I128→{u8…i64, f16, f32}`),
  the cross-sign `U128↔I128`, and every
  `{f16,f32,f64}→{U128,I128}` cast.
- **Str → X parsers** — every scalar numeric
  (`Str→{Bool, U8…I128, F16…F64}`) plus
  `Str→{Bytes, Json}`, `Str→` every `Vec*` lane and `Str→VecStr`
  (a JSON array of strings). Trim + parse; panic on unparseable, except `Str→Json`, which wraps
  malformed text as a structured error value (§3.2). Workload-param flow
  (YAML interpolation, comma-split iter-values)
  lives here.
- **Bytes → X parsers** — length-checked, little-
  endian decode into every scalar numeric (narrow +
  128-bit), `Bool`, `Str`, `Json`, and every `Vec*`
  lane. Numeric targets require exactly
  `sizeof(N)` bytes; Vec targets require a multiple
  of `sizeof(element)`; panic on wrong length.
- **Json → X extractors** — shape-checked into every
  scalar numeric (narrow + 128-bit), `Bool`,
  `Bytes`, every `Vec*` lane, and `VecStr`. `Json::Number`
  expected for numerics, `Json::Bool` for Bool,
  `Json::Array` for Vec (of strings for `VecStr`), `Json::String` (hex) for
  Bytes. Panic on mismatch.
- **Every float scalar / lane → `Json` / `Str`**
  (`F64/F32/F16→Json`, `VecF32/VecF64/VecF16→Json`,
  `VecF32/VecF64/VecF16→Str`) — class B because a
  non-finite value can appear, and JSON has no number
  for it: each writes it as `null` (§3.4), never
  panics, and its JSON does not read back as the
  value.
- **Every float lane → integer lane** — round each
  element; panic on non-finite or out-of-range.

**Class · — not in either catalog.** The matrix is complete
(§3.3), so every `·` is an **intentional** exclusion:

- **Scalar ↔ vector** — `VecX→{numeric, Bool}` and
  `{numeric, Bool}→VecX` are both excluded because no
  single collection-to-scalar convention (or scalar-to-
  collection length) is natural (first? last? length?
  sum? mean?). When the
  boundary rejects a vector of any lane type written to a
  numeric or `Bool` slot, `WriteError::TypeMismatch`
  appends a hint that the reduction is the author's
  choice (§3.3), and does for a list of strings too; no
  other mismatch, a list written to another list
  included, carries it.
- **`VecStr` ↔ everything but `Str` and `Json`** — a
  list of strings is not a number lane: no element
  converts to a number without a parse the author
  writes, and a list of strings has no byte layout
  to serialize to or decode from. The scalars are
  excluded for the scalar ↔ vector reason above.
- **`Ext` / `Handle`** — never in the auto-adapter
  catalog. `Ext` exposes typed access via
  `ReflectedValue::try_as_str` etc. at consume
  sites; `Handle` is downcast by the consumer node
  to the concrete type. The matrix above doesn't
  list these rows / columns.

<a id="widening-relation"></a>
### The widening relation

One relation decides what a value of one type reaches a typed slot of
another as, at every typed boundary of a program: a wire into a node's
port, a module's parameter and its declared output
([module_system.md](module_system.md) §4), and a typed `shared` cell's
starting value ([polydat_grammar.md](polydat_grammar.md) §5.2). A type
widens to another when they are the same, or both are numbers (a
`bool` among them as the source) and the catalog converts the one to
the other in class A, or both are lists of numbers and the catalog
widens the one to the other element by element:

- an unsigned integer to a wider integer of either sign, and a signed
  one to a wider signed one;
- a float to a wider float;
- every integer to `f64`, the canonical float, which rounds an integer
  above 2⁵³ to the nearest it holds; an `i32` to `f32`, and an integer
  that fits a narrow float's exact window to it;
- a `bool` to every number, as `0` or `1`;
- a list of numbers to a list of a wider element (`vec_i32` to
  `vec_f64`).

Nothing widens to `bool`: a truth is read, by `as bool`. A rendering to
`str`, `json` or `bytes` is no widening either. A node's port takes the
relation and also a value rendered to the text, JSON or bytes it reads
(class A of the grid), which a declared slot does not: a module
parameter or output declared `str` takes a `str`. A pair outside the
relation is refused where it is written, naming both types.

```polydat compile
input cycle: u64
extern small: u8 = 7
extern lanes: vec_i32 = "[1, 2, 3]"
as_f64(x: f64) -> (y: f64) := {
    y := x
}
as_i64(x: i64) -> (y: i64) := {
    y := x
}
total(v: vec_f64) -> (y: f64) := {
    y := vec_sum_f64(v)
}
a := as_f64(cycle)
b := as_i64(small)
c := as_f64(cycle > 2)
d := total(lanes)
```

After `text(x: str)` and `flag(x: bool)`:

```text
a := text(cycle)   # module `text`: its str parameter `x` takes `cycle`, a u64, which does not widen to str; convert it with the node that says how
a := flag(cycle)   # module `flag`: its bool parameter `x` takes `cycle`, a u64, which does not widen to bool; convert it with the node that says how
```

### 3.1 Bytes conventions

| Axis | Convention |
| --- | --- |
| Numeric ↔ Bytes | little-endian, exactly `sizeof(N)` bytes (panic on wrong length) |
| Bool ↔ Bytes | 1 byte (`0x01` / `0x00`) |
| Vec ↔ Bytes | little-endian element bytes; length must be a multiple of `sizeof(element)` |
| Bytes → Str | lowercase hex (`data_encoding::HEXLOWER`), class A — roundtrip-lossless, unambiguous, JSON-safe; the text of bytes everywhere (§3.5) |
| Str → Bytes | hex decode, class B (text that is not hex has no bytes) |
| Bytes ↔ Json | `Json::String` holding the lowercase hex |

**Little-endian** matches native CPU layout
(x86_64, ARM64) and the binary protocols this
substrate adapts to (CQL `vector<float, N>`, Postgres
binary). Authors who need big-endian byte order write
their own node; polyfill provides none.

**Lowercase hex** for Bytes ↔ Str round-trip avoids
the URL-safety question entirely and reads
unambiguously in logs. Compact base64 encoding is
available through the explicit `to_base64` /
`from_base64` nodes (polydat-nodes `digest.rs`) when
size matters.

### 3.2 Str → Json convention: try-parse-or-error-wrap

`Str→Json` attempts `serde_json::from_str`. Well-
formed JSON parses through:

- `"{"a":1}"` → `Json::Object({"a": 1})`
- `"[1, 2, 3]"` → `Json::Array([1, 2, 3])`
- `"\"hello\""` → `Json::String("hello")`
- `"42"` → `Json::Number(42)`

Malformed JSON wraps in a structured error rather
than panicking, so the substrate never silently
loses the original content:

```json
{
  "error": "invalid JSON",
  "message": "expected value at line 1 column 1",
  "raw": "{bad json"
}
```

Workload authors who pull the resulting `Json`
downstream see the wrapped error and can branch on
its shape. This matches the substrate's general
posture of "fail loud with useful context, don't
panic when the upstream might be human-typed."

### 3.3 Completeness

The matrix is **complete**: every meaningful `(from, to)` pair has
an adapter. The catalog's own test enforces this together with the
widening invariant, and it re-derives the grid above so that the grid
cannot diverge from the catalog unnoticed. Three properties hold:

- **Widening totality** — every lossless widening, canonical
  `int → f64`, and the full `Bool → numeric` family are class A;
  `numeric → Bool`, a truth, is class B.
- **Scalar block total** — the 14×14 scalar block is fully A/B:
  every narrowing, cross-sign cast, `float → int`, and
  `int → narrow-float` outside the class-A pairs above is a class-B
  boundary adapter (range-checked, panics on overflow / non-finite).
- **Vector lanes total** — all nine numeric and truth lanes
  inter-convert element-wise (widening lanes class A,
  narrowing/`float→int`/a truth class B, §1.7.2), and each serialises
  to / parses from `Bytes` / `Json` / `Str`.
- **A list of strings to and from its text** — `VecStr` converts to
  `Str` and `Json` (class A) and from them (class B), and to and from
  nothing else.

The bulk of these (~130 trivial transforms) are macro-generated in
`library/polyfill_complete.rs`; the hand-written cores stay in
`convert.rs` / `polyfill*.rs`.

The **only** `·` cells are **scalar ↔ vector** and **`VecStr` ↔
everything but `Str` and `Json`**. The second is the shape of text: a
string is no number, so no element of a list of strings converts to a
lane's element without a parse the author writes and names, and a list
of strings has no byte layout. The first is a
deliberate exclusion, not a gap: a scalar has no canonical
vector length, and a vector no canonical scalar reduction. The
library provides no scalar reduction node; an author writes the
reduction node they mean (or uses `vec_dot` / `vec_norm` where
those are the reduction wanted), and `TypeMismatch` on a rejected
`vec → scalar` pair tells the author the choice is theirs.

<a id="float-as-json"></a>
### 3.4 A float as JSON

JSON has no NaN or infinity. A float is written to JSON as its number,
and NaN, `inf` and `-inf` as `null`, in every JSON output, through one
function, `ast::float_json`, whose text form a tile writes through
(`float_text::write_json`):

- `Value::to_json_value` of an `F64`, of every float list
  (`VecF64`, `VecF32`, `VecF16`) element by element, and of a float
  register lane view;
- the boundary adapters `F64/F32/F16→Json`, `VecF64/VecF32/VecF16→Json`
  and `VecF64/VecF32/VecF16→Str` (the JSON array text), which wrote
  nothing and panicked for a non-finite float through 0.14.0;
- the JSON nodes that wrap a value (`to_json`, `json_with`,
  `json_array`), which take it through `Value::to_json_value`;
- a JSONL row: `emit_row("jsonl", …)` and `polydat run --emit jsonl`;
- a tile hole at a JSON value position (polytile.md §4.3), bare, raw
  and under any format, and a float list there element by element.

The value is unchanged; only its JSON spelling is `null`, which does not
read back as the float (an `f64` port reading that JSON finds no
number). `-0.0` has a JSON number and is written `-0.0`. A text
encoding writes a float's own text, where `NaN`, `inf` and `-inf` are a
fine spelling: a tile hole inside a JSON string or under the `text` or
`csv` encoding, a CSV, `map` or text row, `printf`, an interpolation,
and the `Str` display of a float (`"{x}"`).

<a id="text-forms"></a>
### 3.5 One text form per type

Every type has one text form and one JSON form, and every path that
writes a value as text or JSON writes that one: `as str` and the
`→ Str` adapters, interpolation (`"{x}"`), `printf`'s `{}`, `+` and
`str_concat`, the JSON nodes (`to_json`, `json_with`, `json_array`), a
tile hole, an emitted row (`--emit map|csv|jsonl|text`) and a host's
`Value::to_display_string` / `to_json_value`.

| Type | Text | JSON |
| --- | --- | --- |
| integers to 64 bits | decimal (`-3`) | number |
| `u128`, `i128` | decimal | string of the decimal digits (`"340282366920938463463374607431768211455"`): a JSON number past 2^53 loses digits in many readers, a string loses none |
| `f64` | the shortest text that reads back as the float, `.0` on a whole number (`1.0`, `0.1`, `1e20`); `NaN`, `inf`, `-inf` | number; `null` for NaN and the infinities (§3.4) |
| `f32`, `f16` | the shortest text that reads back as the same value at its own width, in the `f64` layout: the `f32` nearest 0.1 is `0.1`, where the `f64` holding it reads `0.10000000149011612` | the number that text names (`0.1`); `null` for NaN and the infinities |
| float lists and lanes | each element as its scalar is written | array of the elements' JSON |
| `bool` | `true` / `false` | `true` / `false` |
| `bytes` | lowercase hex (`7879`) | string of the lowercase hex |
| `str` | itself | string |
| `json` | compact JSON text; a JSON string's own text in a tile's text position | itself |

A narrow float is written at its own width on every path and every
engine: `as str`, interpolation, `printf`, `+`, the JSON nodes, a tile,
`Value::to_display_string_as` and `to_json_value_as`, and every emitted
row. Every one of them reads the value by its declared type (§2.3), so
there is one text for it. Its number is unchanged: a reader that
computes with it reads the exact widening, so `f64(x)` of the `f32`
nearest 0.1 is `0.10000000149011612`, and only its text is short.

---

## 4. The `auto_adapter` / `boundary_adapter` split

Wire validation inside a graph is **strict**. When an author writes
`s := "LATENCY"; overscan := s << 2`, the compiler rejects it at
compile time instead of inserting a parser that panics at runtime on
"LATENCY". The intra-graph catalog (`auto_adapter`) therefore holds
only the **class A** adapters of §3, whose `eval` is total over the
input domain:

```text
s := "LATENCY"
overscan := s << 2   # type mismatch: cannot connect str output to u64 input
```

The host boundary (`adapt_boundary_value`) is **permissive**.
Workload parameter values arrive as `Value::Str` (from YAML
interpolation or comma-split iteration values) and must be converted
into typed slots the workload author declared as `Bool`, `U64`,
`F64`, and so on. The boundary catalog (`boundary_adapter`) is
`auto_adapter` plus every **class B** adapter: narrowings, parsers,
shape-checking extractors, and the adapters that refuse non-finite
floats. A panic on bad input is acceptable at the boundary because
the string is data the host supplied, and parsing it or failing with
a useful diagnostic is what the host expects.

A typed write into an input slot is decided by two tests, applied
together by every such write on every engine (`WriteError::check`):
a host's `set_input` and an `Assigner`'s `set_at`, a binder's copy, an input's
default at the build. A shared cell has a type as a slot has, and the
same two tests decide what enters one: the value a host makes a cell
with, a host's publication (`SharedCell::publish`), a kernel's
write to a slot bound to the cell, and a write-through commit
([scope_model.md](scope_model.md) §6.1).

`Value::satisfies_slot(slot_type)` returns true when a value's stored
form is acceptable for a slot of type `slot_type`, taking
bit-stuffing into account: `Value::U64` storage is accepted
for the unsigned widths, for the `F32` and `F16` bit patterns, and for
the signed widths, where it is read as the `i64` with the same bits;
`Value::I64` for `I64`/`I32`/`I16`/`I8` slots;
`Value::F64` for `F64` alone; and any
register-view word for any reg-view slot (the
free-bitcast rule — a `Reg128` under one `RegLanes`
view satisfies a slot declaring any other, §1.5).
This lets narrowing adapters that output the bit-
stuffed runtime form (e.g. `__u64_to_u32` produces
`Value::U64` with low 32 bits) pass validation for
the narrower slot type without a separate Value
variant per port type. A value that fails this test is refused as
`WriteError::TypeMismatch`.

`Value::out_of_range(slot_type)` then holds the carrier to the narrow
type's range, so that `Value::U64` storage is accepted for a narrow
width only for the values that width has:

| Slot type | Carrier | Accepted |
| --- | --- | --- |
| `u8`, `u16`, `u32` | `Value::U64` | at most the type's maximum |
| `i8`, `i16`, `i32` | `Value::I64`, or `Value::U64` read by its bits | within the type's range |
| `f32`, `f16` | `Value::U64` | a bit pattern of the type: at most `u32::MAX`, `u16::MAX` |
| every other type | | every value of the stored form |

A carrier outside the range is refused as `WriteError::OutOfRange`,
which holds the slot, the declared type and the value, and whose text
gives the reason in the words of the catalog's narrowing adapter: "out
of range writing to slot 'd', declared u8: value 256 exceeds u8::MAX
(255)". It is never wrapped, truncated or passed on. A converter and
`convert::to_port` apply the same test to a carrier
([input_variance.md](input_variance.md) §5). This is what
keeps the carrier invariant of §1.1 for values that come from outside
the graph.

#### One refusal for a number out of range

A number outside its type's range is refused the same way at every
door a value enters a slot through, whatever form it was given in: the
value is held as a `RefusedValue`, an integer (`Integer`, or
`WideInteger` for a `u128` past `i128::MAX`), a float (`Float`), a
narrow float's bit pattern (`Bits`) or text that spells a number
(`Text`), as it was written, and `RefusedValue::reason` gives the one
text of the refusal:

| Type | Text |
| --- | --- |
| unsigned integer, a value above it | `value 256 exceeds u8::MAX (255)` |
| unsigned integer, a negative value | `value -1 out of u8 range [0, 255]` |
| signed integer | `value -129 out of i8 range [-128, 127]` |
| float | `value 1e300 out of f32 range [-3.4028235e38, 3.4028235e38]` |
| narrow float, a bit pattern | `value 4294967296 is not an f32 bit pattern: it exceeds u32::MAX (4294967295)` |

A float is outside a float type's range when the type rounds it to an
infinity; an infinity is a value of every float type, and a finite
number that rounds to a finite one is that value. A float is outside an
integer type's range from the first integer past its bounds.

The doors, and what each refuses with:

| Door | Refused with |
| --- | --- |
| a host's write (`set_input`, an `Assigner`), a binder's copy, a cell's publication, a write-through | `WriteError::OutOfRange`, the carrier as the slot's type reads it |
| a starting value written as a literal: an `extern` default, a `shared` initializer, a `name=value` assignment | `AssemblyError::InputDefault` holding `WriteError::OutOfRange`, the literal or the text as written: `extern d: u8 = 256`, `extern d: f32 = 1e300` and `polydat run f.pd d=256` all read "an input's default: out of range writing to slot 'd', declared …" |
| a binder's conversion into an inferred input, `ScopedExpr::set` | `WriteError::OutOfRange`, the value as the parent or host gave it |
| `convert::to_port`, and an input's converter | `ConvertRefusal::OutOfRange`, the value as given: "out of range converting f64 to f32: value 1e300 out of f32 range […]", and a converter's pull fails with that text after `input 'd': ` |

A value that is no stored form of the slot's type is a type mismatch
whatever its magnitude: `F64(1e300)` written to an `f32` slot is
`WriteError::TypeMismatch`, as `F64(1.5)` is, and `to_port` is where
its range is judged.

A cell's values reach a slot bound to it with no test at all, at each
write another holder makes, so the two tests are applied once, by
type, when the cell is attached. An input takes a cell only when every
value of the cell's type passes both tests for the input's type and
reads there as the same number:

| Input type | Cell types it takes |
| --- | --- |
| any type | the same type |
| `dyn` | every type |
| `u16`, `u32`, `u64` | an unsigned integer type no wider |
| `i16`, `i32`, `i64` | a signed integer type no wider, or an unsigned one strictly narrower |
| a register word under any view | a register word under any view |

A `u64` cell is not taken by an `i64` input, although `Value::U64` is a
stored form of `i64`: the input would read a value above `i64::MAX` as
a negative number. An `f32` cell is not taken by an `f64` input, whose
stored form is `Value::F64` and not the bit pattern. A binder applies
this table (`Kernel::bind_input_cell`), and a host joining two `shared`
bindings its first row alone (`Kernel::attach_shared_cell`), since each
of the two kernels writes the register with its own binding's type
([scope_model.md](scope_model.md) §6.1). A slot bound to a cell of a
narrower type is written by the cell's type.

The binder's conversion, `adapt_boundary_value`, compares strictly
before it adapts: `value.port_type() == slot_type` returns the value,
and any other value goes through the catalog's adapter, whose own
range check refuses what does not fit.

---

## 5. Explicit conversion nodes (outside the catalog)

Nodes that perform deliberately lossy, formatted, or
parameterized conversions are NOT in the auto_adapter
catalog. Users place them deliberately by name.
Defined in `polydat-core/src/library/convert.rs`:

| Node | Signature | Semantics |
| --- | --- | --- |
| `trunc_u64` | `(f64) → u64` | Truncating cast (`as u64`) |
| `round_u64` | `(f64) → u64` | Round half-up to nearest |
| `floor_u64` | `(f64) → u64` | Truncate down |
| `ceil_u64` | `(f64) → u64` | Round up |
| `discretize` | `(input, range, buckets) → u64` | Bin a continuous f64 into `buckets` equal-width buckets over `[0, range)`; clamps out-of-range |
| `format_u64` | `(u64, radix) → str` | Binary, octal, decimal or hex rendering with its prefix; the radix is 2, 8, 10 or 16 |
| `format_f64` | `(f64, precision) → str` | Fixed-precision decimal |

```polydat compile
input cycle: u64
x := (cycle as f64) / 3.0
a := trunc_u64(x)
b := round_u64(x)
c := floor_u64(x)
d := ceil_u64(x)
e := discretize(x, 100.0, 10)
f := format_u64(cycle, 16)
g := format_f64(x, 2)
```

The principle: **if the user has to choose a rounding
mode, a base, a precision, a base unit, or a
truncation policy, the node is explicit**. The
auto-adapter catalog only contains conversions where
there is no semantic choice (widening, to-string via
Display, Bool ↔ U64 as 1/0).

---

## 6. Boundary adapter application

Two call sites apply the catalog: the assembler, to wires inside a
graph (§6.1), and `adapt_boundary_value`, to values written across the
host boundary (§6.2). The converter nodes and `convert::to_port` of
[input_variance.md](input_variance.md) also apply `boundary_adapter`
(§6.2).

### 6.1 Assembler — intra-graph wire validation

`compile::assembly::resolve_with_log` walks every wire after
parse, compares the producer's output `PortType` to
the consumer's input `PortType`, and:

- Equal types → wire it through, no adapter.
- Mismatch with a catalog entry that is a *free widening* → wire it
  through, no adapter, and record `TypeWidening` in the compile log.
  A free widening is one between two integer or `bool` types whose
  carrier word is the same for every value of the source
  (`assembly::is_word_widening`): `bool` to any integer, an unsigned
  integer to a wider integer of either sign (`u8` → `u64`,
  `u32` → `i64`), a signed one to a wider signed one. The consumer
  reads the producer's output as a value of its own port's type
  (`assembly::read_type`): every compiled engine reads the producer's
  slot, whose word is already the widened value, and the interpreter
  gives the node the gathered `Value` in the port type's carrier
  (`Value::Bool(true)` read by a `u64` port is `Value::U64(1)`, a
  `u32`'s `Value::U64(n)` read by an `i64` port is `Value::I64(n)`),
  as the catalog's node would have answered. The interpreter's program
  holds each node that reads such a wire inside a wrapper
  (`kernel::widened::WidenedReads`) that converts those inputs and is
  the node in every other respect, so a node that reads none, and a
  program with none, is evaluated as before; a widening between two
  types of one carrier (`u8` to `u64`) needs no conversion and no
  wrapper. So the widening costs
  nothing on any engine: no closure step, no instruction in native
  code, no node evaluation on the interpreter. A `None` producer is
  read as `None`; the consumer's provenance is the producer's, so a
  change upstream re-runs it in every provenance mode; and `explain`
  reports the widening (`TypeWidening`) while its `engines` phase and
  `Kernel::regions` list no node for it. A widening that is not
  word-for-word, such as `bool` → `f64`, keeps its node.
- Any other mismatch with a catalog entry → insert the adapter
  node inline, rewriting the wire to route
  `producer → adapter → consumer`, and record
  `TypeWidening` for a lossless numeric widening and
  `TypeAdapterInserted` for any other in the compile log.
- Mismatch with no catalog entry → fail construction
  with `AssemblyError::TypeMismatch` carrying both
  port types and the offending wire path.
- An `f32` or `f16` wire into an untyped reader's port or a `dyn`
  port → the catalog's exact widening to `f64`, one per wire however
  many such ports it feeds, recorded as `TypeWidening` (§2.3). A text
  or JSON reader's port is declared with its wire's type and takes the
  wire unwidened.

This pass runs once, before any engine is built, so the resolved graph
that each of the four engines (the interpreter, the closure tier,
native, and pure native) receives has no remaining mismatches other
than its free widenings, and the inserted adapters are the same on
all four. Strict mode's refusal
of an implicit coercion is one check at the same insertion point (the
assembler's `strict` flag), and its error names the explicit
conversion to write, so strict mode behaves identically on all four
engines.

### 6.2 Boundary — `adapt_boundary_value`

`polydat-core/src/kernel/state.rs::adapt_boundary_value(slot_name,
slot_type, value)` converts a value arriving at runtime into an input
slot whose type the assembler could not check against it. It is
called for an outer-scope value copied into an inner kernel by the
scope binder, when the inner input's type was inferred and the value
does not already satisfy it. It returns the value to store:

1. It compares the incoming `Value`'s `port_type()` to the
   slot's declared `PortType`.
2. If they are equal, it returns the value unchanged.
3. If they differ, it looks up `boundary_adapter(from, to)`
   (which checks `auto_adapter` first, then the
   boundary-only Str→X parsers of §3), runs the
   adapter's `eval` on the value, and returns
   the result.
4. If the catalog has no entry, it returns the value unchanged
   and logs a one-line audit warning. The binder's write then finds
   the residual type mismatch, and the bind fails with
   `WriteError::FromParent`, naming the input, both types, and the
   parent as the value's source.

`adapt_boundary_value` is not the conversion rule for inputs. Under
[input_variance.md](input_variance.md), a write is never converted:
an input whose type may vary is typed `Dyn`, and a converter node in
front of its readers applies the catalog when its input changes,
reported at the level `CompileOptions::input_variance` names. The
host-side form is `polydat::convert::to_port(value, to)`, which
applies the same catalog and returns a `ConvertError` where this
helper returns the reason to the binder, which refuses the copy as
`WriteError::FromParent`. Only the scope binder's copies use this
helper (input_variance.md §7, §8, §11).

---

## 7. Interpolation type boundary

The DSL parser
(`polydat-grammar/src/parser.rs::parse_interpolated_string`)
turns every interpolated string literal into a
`printf` call:

| Source | Desugared |
| --- | --- |
| `"hello"`           | `Expr::StringLit("hello")` |
| `"hello {name}"`    | `printf("hello {}", name)` |
| `"{a}-{b}"`         | `printf("{}-{}", a, b)` |
| `"{eh}"`            | `printf("{}", eh)`  ← **always Str** |

```polydat compile
input cycle: u64
name := "ada"
a := "hello"
b := "hello {name}"
c := "{cycle}-{name}"
d := "{cycle}"
```

The string quotes are semantically decisive: `"{eh}"`
requests textual formatting and therefore produces `Str`.
A typed passthrough is written as the bare expression `eh`.
This uniform lowering keeps interpolation's result type
independent of template shape; a sole placeholder is not a
special type-preserving form.

When textual values cross into typed inputs, the boundary
adapter catalog supplies the supported Str→X parses. If no
adapter exists, compilation or the typed write rejects the
mismatch. `Value::None` follows
[none_semantics.md](none_semantics.md) and is never converted
to an empty string implicitly.

---

## 8. Records

A **record** is a structured value: a fixed, ordered set of named
members, each of its own type. A node with several outputs answers one
(`date_components → {year: u64, month: u64, …}`), a module with several
outputs answers one, and a module output or parameter may be declared
one.

**Implementation.** `polydat-core/src/dsl/records.rs` (the record
types, record expressions, binding and refusals),
`polydat-core/src/dsl/call.rs` (a node's record, pure-call sharing),
`polydat-core/src/dsl/modules.rs` (record parameters and outputs),
`polydat-grammar/src/ast.rs` (`TypeExpr`, `TypeDef`, `Expr::Member`).

### 8.1 A record is a bundle of wires

A record is never one value. Each member is an ordinary wire, named by
the flattening convention every dotted name follows: the member `cv` of
`p` is the wire `p__cv`, as the projection `rows.partitions` is the wire
`rows__partitions`. So:

- there is no record `Value` or `PortType`, and no engine knows records:
  every member is a scalar or list wire, and runs where it would run on
  its own, native included;
- a member nothing reads is removed as dead code, like any wire;
- reading one member of a node with several outputs costs what the
  node costs, and every member of one record is that one node's answer
  in one evaluation, so the members always agree.

What this does not give: a whole record in one slot. There is no record
element of a list, no record in a JSON value, and no record in a single
`shared` cell. A `shared` record is one cell per member (§8.3).

### 8.2 Record types

A record type is written `{name: type, …}`, its members in order, at
least one, no two of one name. It is structural: two record types are
one type when their members have the same names, in the same order,
with the same types. A member's type may be a record.

`type Name := {…}` names a record type. The name is an alias, declared
once in a scope (a second declaration of the name in the same scope is
refused, naming both lines), and usable wherever a type is written: a
module parameter or output, and the annotation of a `shared` binding.
A scope inside another sees the outer scope's aliases. A library file
exports the aliases it declares: a name the program does not declare is
looked up, after the program's own, in the files of the program's
directory and library paths and then in the standard library. `type`
is a keyword, so no name is `type`; `type_of` is an ordinary name.

A node with several outputs has the record type of its outputs, in
order: `stability → {level: f64, stable: bool}`. A module's call has
its one output's type, or, with several outputs, the record of them.

```polydat compile
input cycle: u64
type Welford := {n: u64, mean: f64, m2: f64}
extern samples: vec_f64 = "[1.0, 1.1, 0.9, 1.0]"
p := stability(samples, 0.1, 2)
```

A member that is a record, and an alias no file of the program
declares, `Ewma`, which the standard library's `reducers.polydat`
exports:

```polydat compile
input cycle: u64
type Tagged := {stats: Ewma, label: str}
tag(stats: Ewma, label: str) -> (stats: Ewma, label: str) := {
    stats := stats
    label := label
}
t := tag(ewma(1, cycle as f64), "first")
v := t.stats.v
```

```text
type T := {a: u64}
type T := {b: u64}                     # `type T` at line …, col 1: `T` is declared at line … as well; a type is declared once in a scope
type L := {next: L}                    # (as `u(a: L)`) module 'u' (line …): `{next: L}`: the type names itself through its members, so it has no end
```

### 8.3 Binding, members, destructuring

```polydat compile
input cycle: u64
extern xs: vec_f64 = "[1.0, 1.1, 0.9, 1.0]"
p := stability(xs, 0.1, 2)               // p is a record
level := p.level                         // a member: the wire p__level
ok := stability(xs, 0.1, 2).stable       // a member of a call
(lv, steady) := p                        // destructuring any record by position
q := if(cycle > 0, p, stability(xs, 0.2, 2))  // member by member
```

- `name := <record expression>` binds a record: one node per member
  that is one value, named `name__member`, and the record under `name`.
  A record expression is a record binding, a member that is itself a
  record, a call of a node or module that answers one, an `if` over
  records, or one of these in parentheses.
- `e.m` reads member `m` of the record expression `e`: a call
  (`f(x).m`), a record binding (`p.m`), a member that is a record
  (`p.a.b`), or a parenthesized expression (`(e).m`).
- Destructuring binds members by position, of any record expression.
  A target list shorter than the record binds the leading members; a
  longer one is refused. A member that is a record binds a record.
- `if(c, a, b)` over two records of one type is one `if` per member,
  each typed and widened as an `if` over its two values, the condition
  read once.
- `None`: each member carries its own value. A node that answers `None`
  on every output makes every member `None`.
- A `shared` binding of a record (a record annotation, or a record
  starting value) is one cell per member, `shared w__n: u64` for the
  member `n`, starting at that member of the starting value.

A member of a member and of a parenthesized call, a shorter target
list, a destructured `if`, and a `shared` record:

```polydat compile
input cycle: u64
extern xs: vec_f64 = "[1.0, 1.1, 0.9, 1.0]"
type Day := {year: u64, month: u64, day: u64, hour: u64, minute: u64, second: u64, millis: u64}
tag(d: Day, n: u64) -> (d: Day, n: u64) := {
    d := d
    n := n
}
t := tag(date_components(cycle), 7)
h := t.d.hour
m := tag(date_components(cycle), 9).d.month
hour := (date_components(cycle)).hour
(year, month) := date_components(cycle)
(y2, m2, d2) := if cycle > 0 { t.d } else { date_components(0) }
shared w: {level: f64, stable: bool} := stability(xs, 0.1, 2)
up := w.level + 1.0
```

These are refused, each naming the expression and the members it has:

| Written | Refusal |
| --- | --- |
| an unknown member, `stability(xs).nope` | `` `stability(xs)` has members `level`, `stable`, and no member `nope` `` |
| `.m` on a value that is not a record, `cycle.m` | `` `cycle` is a u64, not a record, so it has no member `m` `` |
| `.m` on a call that is itself refused, `nosuc(cycle).m` | the call's own refusal, `` unknown function: 'nosuc' `` with `` Did you mean 'cos'? `` |
| a record as an operand, `p + 1` | `` `p` is a record with members `level`, `stable`, and an operand of `+` is one value; read one of its members, such as `p.level` `` |
| a record compared, `p == p` | `…, and records are not compared with ``==``; …` |
| a record's truth, `!p`, `p && q`, `if(p, …)` | `…, and ``!`` negates a truth, and a record has none; …` (and the same for `&&`, `\|\|` and `if`'s condition) |
| a record as a scalar argument, `hash(p)` | `…, and the parameter ``input`` of ``hash`` takes one value; …` |
| a record converted, `p as f64` | `…, and ``as f64`` converts one value; …` |
| an `if` over a record and a value, or two record types | `` `if(…)`: its branches are a record {…} and a u64; an `if` over records takes two records of one type `` |

In full, after `p := stability(xs, 0.1, 2)` and `d := date_components(cycle)`:

```text
n := stability(xs).nope     # `stability(xs).nope` at line …, col 19: `stability(xs)` has members `level`, `stable`, and no member `nope`
m := cycle.m                # `cycle.m` at line …, col 6: `cycle` is a u64, not a record, so it has no member `m`
s := p + 1                  # `p` is a record with members `level`, `stable`, and an operand of `+` is one value; read one of its members, such as `p.level`
e := p == p                 # `p` is a record with members `level`, `stable`, and records are not compared with `==`; read one of its members, such as `p.level`
e := !p                     # `p` is a record with members `level`, `stable`, and `!` negates a truth, and a record has none; read one of its members, such as `p.level`
g := hash(p)                # `p` is a record with members `level`, `stable`, and the parameter `input` of `hash` takes one value; read one of its members, such as `p.level`
n := p as f64               # `p` is a record with members `level`, `stable`, and `as f64` converts one value; read one of its members, such as `p.level`
(a, b, c) := p              # `p` has 2 members (`level`, `stable`), and 3 targets bind it
q := if(cycle > 0, p, 3)    # `if((cycle > 0), p, 3)`: its branches are a record {level: f64, stable: bool} and a u64; an `if` over records takes two records of one type
q := if(cycle > 0, p, d)    # `if((cycle > 0), p, d)`: its branches are a record {level: f64, stable: bool} and a record {year: u64, month: u64, day: u64, hour: u64, minute: u64, second: u64, millis: u64}; an `if` over records takes two records of one type
shared w: {n: u64} := p     # shared binding 'w: {n: u64}': the starting value `p` is a record {level: f64, stable: bool}, and a cell of a record {n: u64} starts from a value of its type
```

### 8.4 Records in modules

A module parameter or output may have a record type. A record parameter
is passed as its members: the argument is a record of the same type,
compiled once, which the body reads under the parameter's name; any
other argument is refused, naming the module, the parameter and both
types. A record output is the body's record binding of that name, which
must be of the declared type. The closed-body rule (module_system.md
§4) covers members: a body reads members of its parameters and its own
bindings only.

```polydat compile
input cycle: u64
type Window := {level: f64, stable: bool}
extern xs: vec_f64 = "[1.0, 1.1, 0.9, 1.0]"
lift(w: Window, by: f64) -> (w: Window, lifted: f64) := {
    w := w
    lifted := w.level + by
}
r := lift(stability(xs, 0.1, 2), 1.0)
s := r.w.stable
```

```text
s(w: {a: u64}) -> (o: u64) := { o := w.a }   # (called as `s(p)`) module `s`: its parameter `w` is a record {a: u64}, and `p` is a record {level: f64, stable: bool}; a record parameter takes a record of its type
```

### 8.5 Records at the host

A record binding `p` is reported among
[`Kernel::output_names`](../../../polydat-core/src/kernel/api.rs) as one
output per member, `p.level` and `p.stable` (`p.a.b` for a member of a
member), and `Kernel::output("p.level")` resolves a member as any
output. `Kernel::output_record("p")` lists a record's members, in
order, each a `MemberRef`: its path and its `OutputRef`. `ScopedExpr`
binds a record expression, reads a member with `member`, and refuses
`pull` and `is_true` of the record, naming its members (embedding.md).
A traversal body that reads a member of a record of the scope around
it (`p.day` in a `for` body) receives it as an input of the member's
dotted name, which the binder copies from the output of that name. A
body, or a tile's hole or projection body, reads an outer record by its
members only: reading it whole (`${p}`, `x := p` in a body) is refused
naming the record and its members, and so is a member it does not have.
A scope module built under a parent reads a record of the parent the
same way, each member it reads an input of the member's dotted name, and
reads it whole as well where the language reads a record whole (a module
parameter of the record's type, a `fold`'s start, `c := p`), as each of
its members; the module knows the record by the members the parent
reports (subcontext_construction.md §2.5).
A record the compiler names for a value written in place (a `fold`'s
starting record, an `if` over records destructured where it is written)
is not among the host's outputs; only records the program binds are.

### 8.6 Identical pure calls are shared

Within one scope, two calls of the same **pure** node
([`Purity::Pure`](../../../polydat-core/src/ast.rs)) with the same
function, the same arguments matched to its parameters with every
default filled, the same constants (by kind and bits) and the same
resolved wire arguments build **one** node. So `f(xs).a + f(xs).b`
evaluates `f` once per generation, on every engine.

- A node that is `SideChannel` or `Nondeterministic` is never shared:
  two `counter()` calls stay two counters, and two `inspect(x)` calls
  print twice.
- A call in a `const`, `shared` or `volatile` binding is its own, never
  shared with another: a `const` is fixed when the scope starts and a
  per-cycle call of the same function is not.
- Arguments are not reordered: `f(a, b)` and `f(b, a)` are two calls.
- A wire argument is compared by the wire it resolves to, so two calls
  over two arguments each computed in place (`f(x + 1)` twice) are two
  calls; bind the argument once to share them.

Sharing changes no value, only the number of nodes. The two calls
below build one `date_components` node, and the two `stability` calls
two, since their constants differ:

```polydat compile
input cycle: u64
extern xs: vec_f64 = "[1.0, 1.1, 0.9, 1.0]"
when := date_components(cycle).hour + date_components(cycle).minute
p := stability(xs, 0.1, 2)
q := stability(xs, 0.2, 2)
```

---

## 9. Function types

A **function type**, `fn(T, …) -> T`, is the type of a module parameter
that takes a function when the program is built
([module_system.md](module_system.md) §8), and of a library node's
constant parameter that declares one (`ParamSpec::function`,
module_system.md §8.2); `fold`'s step and map take functions the same
way (comprehension_forms.md §9.5.5). Its parameters' and its
result's types are any types of one value or records; its result is one
type, a record for several values:

```text
fn(f64, f64) -> f64
fn(Welford, f64) -> Welford
fn(u64) -> {jump: f64, ascent: bool}
```

`type Name := fn(…) -> …` names one, as `type` names a record type
(§8.2), and the alias is usable wherever a module parameter's type is
written. Function types are structural: two are one type when their
parameters and results are. Function types of records by alias, one
answering a record written out, and the variadic type:

```polydat compile
input cycle: u64
type Step := fn(Welford, f64) -> Welford
type Reach := fn(u64) -> {jump: f64, ascent: bool}
reach(x: u64) -> (jump: f64, ascent: bool) := {
    jump := to_f64(x) * 0.5
    ascent := x > 10
}
run(step: Step, x: f64) -> (m: f64) := {
    m := step(welford_init(), x).mean
}
leap(f: Reach, x: u64) -> (j: f64) := {
    j := f(x).jump
}
any(f: fn(...) -> f64, x: f64) -> (y: f64) := {
    y := f(x)
}
fresh(g: fn() -> Welford, x: f64) -> (m: f64) := {
    m := welford_step(g(), x).mean
}
m := run(welford_step, cycle as f64)
j := leap(reach, cycle)
y := any(f64_neg, 2.0)
s := any(sum, 2.0)
w := fresh(welford_init, cycle as f64)
```

`fn() -> T` is the type of a function of no parameters, a module that
declares none or a library node with no wire, passed by name and called
`g()`. `fn(...) -> T` is the variadic function type: it takes a function
of any parameters whose result reaches `T`, and declares no parameter
types of its own, so the function's holes type its calls; a variadic
node by name (`sum`) takes any arguments there, and its answer is
checked against `T` at each call (module_system.md §8.1). `for`, the
comprehension type, is the type of a module parameter that takes a
comprehension when the program is built (module_system.md §8.1). Like a
function type it is no `PortType` and no `Value`, and it is refused
where a function type is: as an output, a record's member, and a
function type's parameter or result.

A function is never a value, so a function type is no `PortType` and no
`Value`, and no engine knows it: the function is substituted where its
parameter is called, and the call runs as any call does. A library node
cannot have a function substituted into it, so the compiler compiles the
function once with the program, as a body program of one-value
parameters and a one-value result, which the node calls; its filled
arguments are constants. In a program a function type is written only
as a module parameter's, and is refused everywhere else:

| Written | Refusal |
| --- | --- |
| a module output, `-> (y: fn(f64) -> f64)` | ``output `y` is the function type `fn(f64) -> f64`; a module answers values, and a function is never returned`` |
| a record's member, `{f: fn(f64) -> f64}` | ``its member `f` is the function type `fn(f64) -> f64`; a record's members are values, and a function is never stored`` |
| a function type's parameter or result, `fn(fn(f64) -> f64) -> f64` | ``its parameter is the function type `fn(f64) -> f64`; a function type's parameters and result are values, since a function is passed only to a module parameter`` |
| a `shared` annotation | ``a cell holds a value, and a function is never stored`` |

In full:

```text
mk(x: f64) -> (y: fn(f64) -> f64) := { y := x }        # module 'mk' (line …): output `y` is the function type `fn(f64) -> f64`; a module answers values, and a function is never returned (module_system.md §8)
m(r: {f: fn(f64) -> f64}) -> (y: f64) := { y := 1.0 }  # module 'm' (line …): `{f: fn(f64) -> f64}`: its member `f` is the function type `fn(f64) -> f64`; a record's members are values, and a function is never stored (type_system.md §9)
m(g: fn(fn(f64) -> f64) -> f64) -> (y: f64) := { y := 1.0 }   # module 'm' (line …): `fn(fn(f64) -> f64) -> f64`: its parameter is the function type `fn(f64) -> f64`; a function type's parameters and result are values, since a function is passed only to a module parameter (type_system.md §9)
shared g: fn(f64) -> f64 := 1.0                        # shared binding 'g: fn(f64) -> f64': a cell holds a value, and a function is never stored (module_system.md §8)
u(a: u64) -> (o: for) := { o := for i in 0..3 }        # module 'u' (line …): output `o` is the comprehension type `for`; a module answers values, and a comprehension is never returned (module_system.md §8)
```

A function argument's shape reaches its parameter's type when it has the
type's number of open parameters, none for `fn() -> T`, each of the
type's parameter types reaches the open parameter's by the widening
relation (§3, "The widening relation"), a record only the same record
type, and the argument's result reaches the type's result the same way.
A variadic node by name takes the type's number of parameters, its first
arguments, each of the type's parameter types reaching the node's; an
open parameter that a hole leaves on a node's constant is of the
constant's type (module_system.md §8).

**Implementation.** `polydat-core/src/dsl/records.rs` (`Shape::Function`,
`FnType`, resolving function types and their refusals),
`polydat-core/src/dsl/functions.rs` (function arguments, their shape,
the substitution, and a library node's function argument),
`polydat-core/src/library/function.rs` (`CompiledFunction`, the
function a node calls), `polydat-grammar/src/ast.rs`
(`TypeExpr::Function`, `Expr::Hole`).

---

## 10. Cross-references

- [composition_substrate.md](composition_substrate.md) §T1,
  §T2, §T3 — the typed-slot axioms this catalog enforces.
- [none_semantics.md](none_semantics.md) — `Value::None`
  propagation, the absent-sentinel rule.
- [`polydat-core/src/ast.rs`](../../../polydat-core/src/ast.rs) — `PortType`, `Value`,
  `satisfies_slot`, `out_of_range`, the carriers.
- [`polydat-core/src/compile/assembly.rs`](../../../polydat-core/src/compile/assembly.rs) —
  `auto_adapter` / `boundary_adapter` (catalog dispatch) and the
  wire resolution that inserts adapters.
- [`polydat-core/src/kernel/state.rs`](../../../polydat-core/src/kernel/state.rs) —
  `adapt_boundary_value`, boundary-time application.
- [`polydat-core/src/library/convert.rs`](../../../polydat-core/src/library/convert.rs) — the
  core adapter nodes; the narrow-width, 128-bit, and
  matrix-completion adapters are its `polyfill_*` companions.
