---
type: specification
title: Input Variance
timestamp: 2026-09-27
description: Inputs whose written type varies are served by converter nodes compiled into the graph, not by conversions at the write.
tags: [types, host, compiler]
---

# Input Variance

This document specifies how Polydat handles an input whose written
type varies over a kernel's lifetime. A write is never converted.
Where the host asks for it, the compiler places a converter node
between such an input and its readers, reports each placement in the
compile log, and the converter converts each value the host writes.
The document also specifies how an input's type origin is recorded,
the compile option that controls conversion, the host-side conversion
function, and the treatment of values copied between scopes.

**Replaces.** This specification replaces the runtime conversion of
typed writes (write-time "healing") in
[composition_substrate.md](composition_substrate.md) (the typed-write
paragraph and the second site of Axiom T2) and in
[type_system.md](type_system.md) §6.2. The only runtime conversions of
an input value are a converter node (§5) and a host's own call of
`convert::to_port` (§6). Two paths outside those convert a value on
its way into an input: the binder's copy into an input whose type was
inferred (§7), and the write-through commit's widenings (§8).

**Related specifications.** [Engines](engines.md) §3.4 (node failure
attribution) and §3.5 (write refusal); [Type System](type_system.md)
§3 and §6 (the boundary adapter catalog);
[None Semantics](none_semantics.md) (None propagation and
auto-externs); [Subcontext Construction](subcontext_construction.md)
(scope trees).

## Terms

The terms of the [Runtime Model](runtime_model.md) (program, kernel,
node, wire, input, write, change, pull, step, current) apply. This
document also uses the following.

- **Extern.** An input the host writes by name with `set_input`.
- **Coordinate.** An input positioned with `put_coordinates`. A coordinate
  is one of two kinds: a `u64`, or a register word of 128 bits (§3).
- **Auto-extern.** The implicit input slot the compiler gives a
  `const` whose right-hand side references at least one name (the
  conditional-shadow rule of [None Semantics](none_semantics.md)). Its
  type is the type the right-hand side compiled to.
- **Synthesized extern.** An `extern` statement written by a program
  synthesizer, such as the subcontext builder, rather than by the
  author.
- **Declared and inferred type.** An input's type is *declared* when
  the author wrote it, and *inferred* when the compiler or a
  synthesizer chose it (§3).
- **Open input.** An extern whose type is inferred: an auto-extern,
  or a synthesized extern the synthesizer names as inferred (§3).
  Coordinates are never open, and neither is a write-through extern,
  which is the slot of a parent's shared cell (§7).
- **Boundary adapter catalog.** The set of conversion nodes that
  convert a value of one type to another at the host boundary,
  `boundary_adapter` in [type_system.md](type_system.md) §3.
- **`Dyn` slot.** An input slot of type `PortType::Dyn` (keyword
  `dyn`), which accepts a value of any type and stores it as written.
  Only an extern can be one (§3).
- **Carrier.** The one `Value` variant a port of a type holds
  ([type_system.md](type_system.md) §2): `U64` for the unsigned
  integers and for the `f32` and `f16` bit patterns, `I64` for the
  signed integers, a register word tagged with the type's lane view,
  and the type's own variant otherwise.
- **Converter.** A node the compiler places between a `Dyn` slot and
  its readers, converting the stored value to the type the readers
  read (§5).

## 1. Inputs whose written type varies

An input slot has one declared type, and all four engines (the
interpreter, the closure tier, native, and pure native) refuse a write
that does not satisfy it (engines.md §3.5,
`WriteError::TypeMismatch`). For almost every program that is the
correct rule: a host that writes the wrong type has a bug, and the
refusal identifies it at the write.

Some embedders legitimately write values whose type varies over a
kernel's lifetime. A workload parameter arrives as text from a command
line in one run and as a number from a config file in the next, and a
scope binder copies a parent's value into a child whose own program
typed the slot differently. This specification serves those cases with
a node in the program instead of a conversion at the write, so that
every conversion is visible in the program and reported.

## 2. The rule

Conversion of a varying input is a node in the program, placed at
assembly, reported in the compile log, and never implicit.

- **A declared input is invariant.** `input x: T`, `extern x: T`, and
  `shared x: T := …` declare `x`'s type for the kernel's lifetime. A
  write must satisfy it on all four engines, and a mismatched write is
  refused. No path converts it.
- **An open input has an inferred type.** An auto-extern and a
  synthesized extern have types the compiler or a synthesizer chose,
  not the author, so a host may reasonably write a value of another
  type. An untyped `input` is a coordinate: its type is recorded as
  inferred, but it is never open (§3).
- **An open input is converted only when the host asks.** The
  `input_variance` compile option (§4) decides what the compiler does
  with open inputs. By default (`Fixed`) the inferred type is the
  slot's type, and a mismatched write is refused.
- **A converter is a node.** When conversion is requested, the
  compiler types the slot `Dyn` and places a converter node between
  the slot and its readers. The node converts to the type the readers
  read, through the boundary adapter catalog. A value the catalog
  cannot convert is that node's failure, attributed to it like any
  node's failure (engines.md §3.4). Nothing converts at the write.

A host therefore sees each conversion in three places: the
configuration that requested it, the compile log that lists every
converter placed, and the program, where each converter is a node
that a pull runs.

The following diagram shows the path of a written value through an
open input that has a converter.

![A host writes a value of any type into an input slot of type dyn without conversion; a converter node converts the stored value through the boundary adapter catalog and passes it to the consumers, or fails](../diagrams/input_variance-converter.png)

## 3. Declared and inferred types

The assembler records how each input's type was established:

```rust
pub enum TypeOrigin {
    /// The author wrote the type.
    Declared,
    /// The compiler inferred it: an untyped `input`, an auto-extern's
    /// right-hand side, a synthesized extern, an inferred coordinate.
    Inferred,
}
```

Each `InputDef` has a `type_origin: TypeOrigin` field. The grammar
keeps the distinction for `input` (`InputDecl::ty` is optional) and
for auto-externs (the slot type comes from the compiled right-hand
side), and the assembler records it.

Source text carries no mark of who wrote a declaration, so the
compiler does not detect synthesized externs. A synthesizer names the
externs it typed through `CompileOptions::inferred_externs`, and the
compiler records those as `Inferred`. The subcontext builder passes its
result and write-through externs this way. A host that synthesizes
source with exact types does not name its
externs, so they remain declared.

Coordinates are never open. They are positioned with `put_coordinates`, and
there are two kinds, fixed by the declaration:

- **A `u64` coordinate**: `input x` or `input x: u64`. It holds the
  `u64` it was positioned with. An untyped `input` is recorded as
  `Inferred` for reporting, and no setting converts it.
- **A register coordinate**: an `input` declared with a register type,
  `reg128` or one of the `reg_*` lane views (`input packet: reg_i32x4`).
  It holds one 128-bit register word, as two `u64` limbs with the low
  limb first, under the lane view its type names
  ([type_system.md](type_system.md) §1.5). It is the packet of an
  explicit register graph
  ([simd_isa_autopromotion.md](simd_isa_autopromotion.md) §5). It is a
  coordinate in every respect: positioned by the host, never an extern,
  never open, and never `None`.

A coordinate holds no value of another type, so one declared with any
other type (`input d: u8`, `input d: f64`, `input d: u128`,
`input d: str`, `input d: dyn`) is refused when the program is
assembled, on every engine and under every setting: the assembler
returns `AssemblyError::TypedCoordinates`, which names each such
coordinate with the type it was declared and says to declare it `u64`
(or a register type) or to make it an `extern`. A program that wants a
coordinate as another type declares it `u64` and converts it with a
node.

The two kinds have these positions and values, the same on all four
engines:

| | `u64` coordinate | register coordinate |
| --- | --- | --- |
| Among `input_names`, in `coord_count` | one name, one coordinate | one name, one coordinate |
| In the flat form `put_coordinates` takes (`coord_slots` values) | one value | two values: the low limb, then the high |
| Starts as | `0` | the zero word |
| `input_value` | `Value::U64` | `Value::Reg128(limbs, lanes)`, the lanes of the declared type |
| Reference, resolved by name | `CoordinateRef`, from `coordinate` | `RegisterCoordinateRef`, from `register_coordinate` |
| Put alone, through an `Assigner` bound to it | `put_at(position, u64)` | `put_register_at(position, Bits128)` |

`put_coordinates(&[u64])` is the flat form: the coordinates in declaration
order, each `u64` coordinate as one value and each register coordinate
as its two limbs. A program with no register coordinate has one value
per coordinate. A list shorter than the form writes the leading values
and leaves the rest as they were; one that ends between a word's limbs
writes the low limb and keeps the high. A coordinate's *index* is its
position among `input_names`, and its *slot* is its position in the
flat form, which is its index plus one for every register coordinate
declared before it.

The kinds are different types at the write, so one is never written as
the other: `coordinate(name)` on a register coordinate is
`WriteError::RegisterCoordinate`, `register_coordinate(name)` on a
`u64` coordinate is `WriteError::U64Coordinate`, either on an extern is
`WriteError::ExternSlot`, and `put` takes no reference that reaches one
limb of a word. A put of either kind is a change of that coordinate
whatever the value, and leaves the readers of every other coordinate
current (engines.md §3.5, §4.1).

**Rationale.** A reader typed by the declaration reads the coordinate's
stored words as that type. A `u64` and a register word are the two
types whose stored form is exactly the words a host positions: every
`u64` is a valid `u64`, and every pair of limbs is a valid register
word under every lane view, so neither needs a check that `put_coordinates`,
which has no error to return and is the per-cycle write, could not
make. Any other type would have each engine read those words in its own
way: a node body truncated a `u64` to a narrow type or refused it as a
float, and native code read the word as it was. A 128-bit integer is
not a coordinate kind: it is an extern's type, written as a value.

An extern that is the slot of a shared cell of an enclosing scope is
never open either. A synthesizer names each one through
`CompileOptions::cell_externs`, and the compiler keeps its type under
every setting, whatever its recorded origin. The subcontext builder
names its write-through externs this way (§7).

`Kernel::input_type_origin(name) -> Option<TypeOrigin>` returns the
origin of the named input, or `None` if there is no such input, so a
host can see which of its inputs are open before it writes.

## 4. The configuration

`CompileOptions` has one field for this:

```rust
pub enum InputVariance {
    /// Open inputs take their inferred type; a mismatched write is
    /// refused. Today's behavior, and the default.
    Fixed,
    /// Every open input is a construction error naming it: the program
    /// must declare every input's type.
    Error,
    /// Every open input gets a converter node; each placement is a
    /// `Warning` event in the compile log.
    Warn,
    /// Every open input gets a converter node; each placement is an
    /// `Info` event.
    Info,
}

pub input_variance: InputVariance, // default Fixed
```

The subcontext builder's `CompileOptions` has the same field and
passes it through, so all scopes of a scope tree share one setting.

The three non-default settings map the one situation, an input whose
type the author did not declare, to the three responses a host can act
on:

- `Error` stops construction. The assembler returns
  `AssemblyError::OpenInputs`, which a kernel builder returns as
  `KernelError::Assembly`. The error names every open input with its
  inferred type, so a host that wants every type declared finds out at
  build, not at the first write.
- `Warn` places converters and reports each one as a warning. This
  setting is for an embedder that knows its writes vary and wants every
  place that relies on conversion to stay visible.
- `Info` places converters and reports each one at `Info`, for an
  embedder that has audited them.

The `strict` option is independent: it refuses implicit coercions
between nodes and has no effect on inputs.

Each placement is one event:

```rust
CompileEvent::InputConverterInserted {
    input: String,
    /// The keyword of the type the consumers read.
    to: String,
    /// The converter's node name.
    node: String,
    /// Why the input is open: "inferred" or "declared dyn".
    origin: String,
    /// The level the event is reported at.
    level: EventLevel,
}
```

`origin` is `inferred` for an input opened by `input_variance` and
`declared dyn` for an input the program declares `dyn`. For an input
opened by `input_variance`, the level is the configured one
(`Warning` under `Warn`, `Info` under `Info`); a converter for a
declared `dyn` input is reported at `Info` under any setting.
`CompileEvent::level()` returns that field for this variant, while
every other variant has a fixed level, and the log's `warnings()` and
`advisories()` read it the same way.

An opened input that nothing reads is still reported, once, with the
node name `(none: nothing reads it)`, so no opened input goes
unreported.

The events are recorded in the compile log, a `CompileEventLog`. A
compile entry point records them in the log it is given
(`compile_logged(src, &options, &mut log)`),
and a scope's module carries the log of its own body (§7, "The compile
log of a scope").

## 5. The converter

The slot of a converted input is typed `PortType::Dyn`. It holds a
`Value` exactly as written, `None` included, and only a node whose
port accepts any type can read it. The converter,
`__convert_<input>_<type>`, is such a node: it has one `Dyn` input and
one output of the readers' type, and its body applies
`convert::to_port`, and through it the boundary adapter catalog, to
the value ([type_system.md](type_system.md) §3 for the catalog, class
B included).

- If the readers read more than one type, there is one converter per
  target type, each named for its input and target.
- A `None` passes through as `None`, so None propagation
  ([None Semantics](none_semantics.md)) is unchanged.
- The converter's output is always the carrier of the target type, on
  every engine. The interpreter can carry any `Value` on a wire, but
  the compiled engines write an output by its type, so a value under
  another variant would be read on one engine and refused on the rest.
- A value that is already the target's carrier passes through
  unchanged when it fits the target. A `u64` is the carrier of `u8`,
  `u16`, `u32`, `f32` and `f16`, and an `i64` of `i8`, `i16` and `i32`.
- A value stored under another variant with the same bits is returned
  under the carrier when it fits the target: `u64` storage for a signed
  type becomes the `i64` with those bits (`U64(u64::MAX)` for an `i16`
  reader is `I64(-1)`), and a register word under any lane view becomes
  the same word under the target's view.
- A carrier that does not fit the target is refused, as the catalog's
  narrowing adapter refuses it over a wire and in the adapter's words:
  a `u64` of 256 for a `u8` reader fails with "value 256 exceeds
  u8::MAX (255)", an `i64` of -129 for an `i8` reader with "value -129
  out of i8 range [-128, 127]", and a `u64` above `u32::MAX` for an
  `f32` reader, whose carrier is the 32-bit pattern, with "value … is
  not an f32 bit pattern". It is never wrapped and never passed on.
  `Value::out_of_range` is the test, the same one a write to a declared
  narrow input applies (§6).
- Every other value goes through the catalog. That includes an `f64`
  for an `f32` or `f16` reader, which `__f64_to_f32` or `__f64_to_f16`
  converts as it does over a wire. A number outside the readers' type
  is refused as one, in the form it was written: an `i64` of 300 or -1
  for a `u8` reader, text spelling `256`, and a finite `f64` or text
  that an `f32` would round to an infinity (`1e300`). Any other value
  the catalog cannot convert, as text that is not a number, fails the
  converter with what the catalog said.
- Every failure message names the input, the value's type and the
  target type. A number out of range is reported in the one text of a
  range refusal ([type_system.md](type_system.md) §4, "One refusal for
  a number out of range"): `input 'd': out of range converting u64 to
  u8: value 256 exceeds u8::MAX (255)`, and `input 'd': out of range
  converting f64 to f32: value 1e300 out of f32 range [-3.4028235e38,
  3.4028235e38]`. Any other failure is `input 'd': cannot convert str
  to u8: …`, with what the conversion said.

So a converter's readers are never handed a carrier outside their
type, and no reader checks one: the readers' node bodies and the native
lowering of a conversion both rely on it
([type_system.md](type_system.md) §1.1).

On the compiled engines the converter runs as a closure kit: a closure
step on the closure tier, and a slot call (`JitOp::SlotCall`) inside
native code ([Compiled By-Reference Slots](compiled_handles.md) §6). A
`Dyn` slot is a reference pair to the stored `Value` on every compiled
engine and at a native cone's boundary. Under R1 the converter runs
when its input changes, not on every pull, because it stays current
until the next write. Every node downstream of it is typed and is
compiled as it would be without the converter.

**Rationale.** The converter is the cost of variance, which is why
conversion is requested rather than assumed: a declared input costs
nothing, and an open input under `Fixed` costs nothing.

## 6. The host side

A host has three supported ways to write a value that may not match
its input's type:

1. **Declare the type and convert before writing.** When the host knows
   the target type, it converts the value itself and writes the result.
   `polydat::convert::to_port(value, PortType) -> Result<Value, ConvertError>`
   takes the value and the target port type and returns the converted
   value, or a `ConvertError` holding the value's type, the target
   type, and the refusal: `ConvertRefusal::OutOfRange` with a number
   outside the target's range as it was given, which a write of it
   would refuse as `WriteError::OutOfRange`, or
   `ConvertRefusal::Failed` with what the catalog said. The result is the target's carrier, by the
   rules of §5: a value that is the carrier already, and `None`, are
   returned unchanged, one stored under another variant with the
   same bits is returned under the carrier, and a carrier that does
   not fit the target is an error. It is the function the
   converter node applies, so a host that converts through it gets exactly the
   conversions a converter node would make, plus an error it can handle
   at the write instead of a node failure at the pull.
2. **Insert a converter as a transform.** A host that wants one input
   converted, without opening every undeclared input, rewrites the
   program before compiling. `transform::convert_input(&mut file, "x")`
   changes the top-level `extern x` of the parsed program to type `dyn`;
   the compiler then places its converters as §5 describes and reports
   each as `InputConverterInserted` at `Info`, under any
   `input_variance` setting. A name that is not a top-level `extern` is
   an error, because a coordinate never varies in type.
3. **Open the inputs whose types were inferred.** Set `input_variance`
   to `Warn` or `Info` and write what arrives; the compile log lists
   every input that was opened.

A host must not rely on a write that converts: every host write
(`set_input`, an `Assigner`'s `set_at`, `set_cursor`) is checked against the
slot's type and never converted, on all four engines. `set_cursor`
writes a cursor the program declares, each of its slots through this
write; a name that is not a declared cursor is
`WriteError::UnknownWire` on every engine, whatever inputs are named
like a cursor's slots.

The check has two parts, and every typed write applies both
(`WriteError::admit`, which also returns the value as the slot holds
it):

- **The value is a stored form of the declared type**
  (`Value::satisfies_slot`, [type_system.md](type_system.md) §4): the
  type's own variant, a `u64` for a narrower unsigned integer or for
  the bit pattern of an `f32` or `f16`, an `i64` for a narrower signed
  integer, a `u64` for a signed integer (read by its bits), or a
  register word under any view. Any other value is
  `WriteError::TypeMismatch { slot, expected, got }`. An `f64` written
  to a declared `f32` or `f16` input is one: the slot holds the narrow
  bit pattern, so the host converts the value with `convert::to_port`
  first.
- **The value fits the declared type** (`Value::out_of_range`). A
  carrier outside a narrow type's range is
  `WriteError::OutOfRange { slot, expected, value }`: `U64(256)` written
  to `extern d: u8` is refused with "out of range writing to slot 'd',
  declared u8: value 256 exceeds u8::MAX (255)". The value is never
  wrapped or truncated, and the slot keeps what it held. The error's
  `value` is a `RefusedValue`, the number as it was given: here the
  number the slot's type reads in the carrier, `Integer` of the `i64`
  for a signed type, with `u64` storage read by its bits, and of the
  `u64` otherwise, and `Bits` for a narrow float's bit pattern.

The same two parts hold an input's default, at the build
(`AssemblyError::InputDefault`), a binder's copy (§7), a write-through
commit, and `ScopedExpr::set`. A program's literal default, an
`extern d: T = <literal>` or a `shared d: T := <literal>`, is first
made the value of `T` it denotes, in the type's carrier: an integer
literal, possibly negated, a `u64` for an unsigned integer type and an
`i64` for a signed one, and a float literal an `f64` or the bit pattern
of an `f32` or `f16` ([polydat_grammar.md](polydat_grammar.md) §12),
and a string literal converted by the catalog's adapter from `str`. A
literal that is a number outside `T`'s range is refused at the build
with the second part's error, holding the number as it was written,
whatever form it was written in: `extern d: u8 = 256`,
`extern d: u64 = -1`, `extern d: f32 = 1e300`, `shared d: i8 := -129`
and `extern d: u8 = "256"` are each `AssemblyError::InputDefault`
holding `WriteError::OutOfRange`, in the words a host's write of
`U64(256)` gets. A `name=value` assignment is a `str` default, so
`polydat run f.pd d=256` against `extern d: u8` is refused as the
literal `256` is, holding the text `256`, and a text the type does not
take at all is refused at compile, in the adapter's words.

A value that passes is held under the declared type's carrier, which is
the shape a compiled engine reads back from the slot: `u64` storage for
a signed integer type is held as the `i64` with the same bits, and a
register word under another lane view as the same word under the slot's
view. Every other value that passes is its carrier already and is held
as written. So a slot holds one shape of value per type on every engine,
from its default on, and a reader that takes any type reads what a typed
reader reads: `U64(u64::MAX)` written to `extern big: i64` is `I64(-1)`
to a passthrough, to `input_value`, to `to_json` and to a string's
interpolation, on all four engines, where the interpreter held and read
the `u64` as written. A slot bound to a cell holds the cell's type's
carrier, the register's; where the cell's type is narrower than the
slot's (§7), the interpreter reads the cell's value as the cell holds it
and a compiled engine decodes the slot by the slot's type.

## 7. Scope trees

A scope binder copies a parent's values into a child's inputs by name
(the subcontext wiring; subcontext_construction.md). Each copy is
written under the host-write rule, so the child's input decides what
it accepts:

- A child input that is open and converted (the child was compiled with
  `Warn` or `Info`) is a `Dyn` slot. It takes the parent's value as
  written, and the child's converter converts it.
- A child input whose type the compiler or a synthesizer inferred, and
  which is not converted, takes the parent's value converted through
  the boundary adapter catalog into its type.
- A child input the child's program declared takes the parent's value
  as it is. A value of another type is refused.
- A coordinate is never copied; a host positions a child's
  coordinates with `put_coordinates`.

A copy the child's input takes is held as a write holds it (§6), under
the input's carrier.

A `const` whose expression yields `None` falls back to the value the
binder copied into the input of its own name, as that input's readers
read it: an open input holds the parent's value as written, and the
const takes it through the input's converter (§5), so under `Warn` and
`Info` it takes the value it takes under `Fixed`, where the binder
converted the copy. A value the converter refuses fails initialization
with `KernelError::ConstInit` naming the const, as the converter fails a
pull.

A refused copy fails binding with
`KernelError::Write(WriteError::FromParent { slot, expected, got })`,
which names the child input (the parent output of the same name), the
type the child declares, and the type of the parent's value. A value
the catalog cannot convert into an inferred input is refused the same
way, whether the catalog has no adapter for the two types or its
adapter fails on the value, as text that is not a number does. For
example, a parent that binds `const limit := "10"` and a
child that declares `extern limit: u64` fail to bind with
`FromParent { slot: "limit", expected: U64, got: Str }`. The child
binds when it declares `extern limit: str`, or when the parent binds
`limit` to a `u64`.

A parent's value that is a stored form of the child's narrow type and
does not fit it is refused with the write's own error,
`KernelError::Write(WriteError::OutOfRange { slot, expected, value })`,
which holds the value: a parent's `limit` of `U64(256)` does not bind
under a child that declares `extern limit: u8`, and one of `U64(255)`
does. This holds for a declared input and for an inferred one alike.
An inferred input converts a value of another type as
`convert::to_port` does, and a number that conversion refuses for its
range is the same error, holding the value as the parent holds it: an
`I64(300)` under an inferred `u8`, an `F64(1e300)` under an inferred
`f32`.

A parent's `shared` binding and its computed outputs reach a child
through a cell, not a copy: the child's input reads the parent's
register, and takes each value the parent writes there with nothing to
refuse it at that time. The bind therefore decides by type, the
input's against the cell's own (`WriteError::check_cell`,
[scope_model.md](scope_model.md) §6.1), for an input of every type. A
child input takes a cell only when every value of the cell's type is a
stored form of the input's type that fits it and reads there as the
same number: its own type, or a narrower integer type its slot reads.
A `u8` output binds to a `u8` input, to a `u16` or `u64` one, and to
an `i16` one. Every other cell is refused with
`WriteError::FromParent { slot, expected, got }`, naming the child's
type and the cell's: a `u64` output does not bind to
`extern total: u8`, to `extern total: i64`, to `extern total: f64` or
to `extern total: str`. The child declares the input with the parent's
type, or the parent converts the value with a node. A child input that
is open and converted is a `Dyn` slot and takes any cell; its converter
checks each value.

A cell keeps the type it was made with wherever it is carried, so a
cell that reaches a grandchild through a child's converted (`Dyn`)
slot, or through a child with no slot for it, is bound there by its
own type: a `u8` cell binds to the grandchild's `extern total: u8`.

A slot bound to a cell writes by the cell's type, which is the
register's. A write through a child's `u16` input bound to a parent's
`u8` cell refuses 256 with `WriteError::OutOfRange`, and a write
through a converted input bound to it refuses text with
`WriteError::TypeMismatch`, each naming the cell's type as the
expected one, where an unbound `Dyn` slot takes any value.

`kernel::propagate_inputs`, which copies a parent's input values into
a child's inputs of the same name, makes each copy by the same rule
and returns the `WriteError::FromParent` or `WriteError::OutOfRange`
of a refused one.

A child built from source under a parent (`ParentView`) synthesizes an
extern for a parent value when a result binding writes through a
parent `shared` cell. That write-through extern has the cell's exact
type, so the cell attaches with no conversion. The builder names it,
and its result externs (`body`, `count`, `ok`), as inferred (§3).

The result externs are open. The write-through extern is not: its slot
is the parent's cell, and a shared cell has one type for its lifetime,
its declaration's ([scope_model.md](scope_model.md) §6.1). The builder
also names it in `CompileOptions::cell_externs` (§3), so it keeps the
cell's type under every setting. `Error` does not name it, `Warn` and
`Info` place no converter for it and report nothing for it, and a
write of another type into it is refused on all four engines. Its
origin is reported as `Inferred`, as an untyped coordinate's is. The
write-through commit checks each value against that type (§8).

The builder compiles a scope's body under one set of options on every
engine: the interpreter's program it builds at `finalize` and the
program of each other engine name the same externs as inferred, under
the default options as under any other.

### The compile log of a scope

A scope's module carries the compile log of its body.
`ScopeModule::compile_log()` returns a `CompileEventLog` that holds
every event the body's compile reported, on the interpreter at
`finalize` and on each engine the module has been compiled on since
(`ScopeModule::program_on`, which `instantiate_under` and
`ScopeKernel::spawn` call). An event that more than one engine's
compile reports is listed once, so each converter placement appears
once for the module, however many engines run it. The builder's own
warnings, such as an import the body never reads, are
`CompileEvent::Warning` events in the same log.

A scope built from matter has no module the host holds.
`PolydatMatterBuilder::compile_log(&mut log)` names the
`CompileEventLog` such a build reports into: `Construction::root`
records the root's compile there, and `PolydatMatter::build_under`
appends the child module's log to it.

## 8. Relation to existing paths and specifications

- The host writes (`set_input`, an `Assigner`'s `set_at`, `set_cursor`) never
  convert, and refuse a carrier outside a narrow type's range (§6). A
  host that holds a value of another type converts it first with
  `convert::to_port`. `ScopedExpr::set` converts through
  `convert::to_port`, and refuses a carrier of the wire's type outside
  its range with `WriteError::OutOfRange`.
- `adapt_boundary_value` is the binder's conversion for a copy into an
  inferred input (§7). The converter node and `convert::to_port` apply
  the boundary adapter catalog through `convert::to_port`, not through
  `adapt_boundary_value`.
- The write-through commit takes a value that is a stored form of the
  cell's type and fits it as it is, a carrier for a narrow cell
  included, and refuses one that does not fit with
  `WriteThroughError::Write` holding `WriteError::OutOfRange`
  ([scope_model.md](scope_model.md) §6.1). A value of another type it
  converts by a fixed list of widenings (`u64` and `i64` to `f64`, and
  `u64` and `bool` to each other). The rule that replaces the list is:
  a write-through of a narrower numeric type is converted by the
  catalog's lossless widenings only, reported once per binding at
  build. That rule is not implemented; the fixed list applies.
- composition_substrate.md's typed-write paragraph and Axiom T2 name
  converter nodes as the only runtime conversion, and type_system.md
  §6.2 names the converter node and `convert::to_port`.
- engines.md §3.5's rule that a write is never converted holds, with
  the exceptions of this section.

## 9. Embedders

For a host that writes workload parameters of varying type through a
scope tree:

- compile every scope with `input_variance: Warn`, so every open input a
  scenario relies on is listed in the compile log: the log given to the
  root's compile, and each scope module's `ScopeModule::compile_log()`
  or the log given to its matter (§7, "The compile log of a scope");
- convert values whose target is known, such as a CLI argument bound to
  a declared parameter, through `convert::to_port` before writing;
- let scope-tree children built from source take their parents' exact
  types (§7), so most copies need no converter.

The embedding guide's §3 describes the pattern for hosts.

## 10. Tests

`crates/polydat/tests/input_variance.rs` checks each of the following
on the interpreter, the closure tier, and native (P3), under both
provenance modes of the compiled engines:

- A declared input refuses a mismatched write under every
  `input_variance` setting.
- Under `Error`, a program with an open extern fails construction
  naming it and its inferred type.
- Under `Warn` and `Info`, the same program builds, logs one
  `InputConverterInserted` per converter at the configured level, and
  converts a text write for a numeric consumer; a value the catalog
  cannot convert fails the converter with a message naming the input.
- `convert::to_port` agrees with a converter node.
- `transform::convert_input` opens one extern, reports its converter at
  `Info`, and leaves other externs declared.
- A scope's synthesized result extern is `Inferred` and converts under
  `Warn`.
- A binder copy into a declared child input of another type fails
  binding with `WriteError::FromParent`, naming the input and both
  types (`a_binder_copy_into_a_declared_input_of_another_type_is_refused`).
- A binder copy into a converted child input is written as the parent
  holds it, and a value the catalog cannot convert fails the child's
  converter at the pull
  (`a_binder_copy_into_a_converted_input_is_written_as_it_is`).
- A binder copy into an inferred child input is converted through the
  catalog, and a value the catalog cannot convert is refused with
  `WriteError::FromParent`
  (`a_binder_copy_the_catalog_cannot_convert_is_refused`).
- A builder left at its default options names its result externs as
  inferred on every engine
  (`a_default_builder_names_its_result_externs_inferred_on_every_engine`).
- A write-through extern keeps the cell's type under `Warn` and `Info`,
  commits into the cell on every pair of parent and child engines,
  refuses a write of another type, and is never named or converted
  (`a_write_through_commits_under_warn_and_info`,
  `a_write_through_extern_is_never_open`).
- `Kernel::externs` reports a converted input with its readers' type
  (`externs_reports_a_converted_input_with_its_readers_type`).
- A scope module's compile log lists each converter once across the
  engines it is compiled on, and holds the builder's warnings; matter
  reports into the log it was given
  (`a_scope_module_lists_each_converter_once_across_engines`,
  `a_scope_module_s_log_holds_the_builder_s_warnings`,
  `matter_reports_its_converters_into_the_log_it_was_given`).

`crates/polydat/tests/scope_trees.rs` checks on the same engines that
`kernel::propagate_inputs` copies by the binder's rule
(`propagate_inputs_copies_by_the_binder_s_rule`,
`propagate_inputs_reports_a_refusal`).

`crates/polydat/tests/input_carriers.rs` checks, on the interpreter
with cones off, automatic and forced, and on the closure tier, native
and pure native in every provenance mode each has:

- A converter hands its readers the target's carrier for `u64` storage
  written to a signed reader, a register word under another view, and
  an `f64` written to an `f32` reader, and every engine reads what the
  interpreter's node bodies read
  (`a_converter_hands_its_readers_their_carrier_on_every_engine`).
- `convert::to_port` returns the target's carrier
  (`to_port_returns_the_target_s_carrier`).
- A coordinate declared `dyn` is refused at the build, naming it
  (`a_dyn_coordinate_is_refused_at_the_build`).

`crates/polydat/tests/narrow_inputs.rs` checks, on the same engines
and modes, each way a value comes into a narrow slot, for `u8`, `u16`,
`u32`, `i8`, `i16`, `i32`, `f32` and `f16`, at the edges of each type's
range (255 and 256, -128 and -129, and so on):

- A write to a declared narrow input, by name and by index, takes a
  carrier that fits and refuses one that does not with
  `WriteError::OutOfRange`, the same error and text on every engine,
  and leaves the slot as it was
  (`a_write_to_a_narrow_input_takes_its_range_and_refuses_the_rest`).
- A declared `f32` or `f16` input refuses an `f64`, and takes what
  `convert::to_port` makes of it (`a_narrow_float_input_refuses_an_f64`).
- A converter, of a `dyn` input and of an inferred one opened by `Warn`
  or `Info`, fails on a carrier that does not fit its readers, naming
  the input, the value and the type, and the kernel reads on
  (`a_converter_refuses_a_carrier_that_does_not_fit_its_readers`).
- `convert::to_port` refuses such a carrier in the words of the
  catalog's narrowing adapter
  (`to_port_refuses_a_carrier_out_of_range_in_the_adapter_s_words`).
- A binder's copy, by `bind_under` and by `propagate_inputs`, into a
  declared or an inferred narrow input is refused with
  `WriteError::OutOfRange` when the parent's value does not fit
  (`a_binder_copy_into_a_narrow_input_is_held_to_its_range`), and so
  is a value of another type whose conversion into an inferred input
  is out of the input's range
  (`a_binder_conversion_into_an_inferred_input_is_held_to_its_range`).
- A converter refuses a number its readers' type cannot hold in the
  form it was written, an `f64`, an `i64` or text, in the range
  refusal's text (`a_converter_refuses_a_number_out_of_range_in_the_form_written`).
- A cell of a wider type is not bound to a narrow input, and a cell of
  the input's type or a narrower one is
  (`a_cell_of_a_wider_type_is_not_bound_to_a_narrow_input`).

  These two run every pair of parent and child engines, each engine in
  the `Raw` and `PushPull` provenance modes and the interpreter with
  cones automatic and forced.

`crates/polydat/tests/typed_cells.rs` checks the type of a cell on the
same engines, modes and pairs:

- A `shared` binding's cell and an output's broadcast cell have the
  declared type, for `u8` to `u64`, `i8` to `i64`, `f32`, `f64`, `bool`
  and `str` (`a_kernel_s_cells_have_their_declared_types`).
- A cell a host makes attaches to a `shared` binding of its type and is
  refused on every other with `SharedCellError::CellType`; a publication
  of a value of another type, or outside a narrow type's range, is
  refused with the typed write's error and leaves the value and the
  revision; a published value is read by every holder
  (`a_host_made_cell_attaches_only_to_a_binding_of_its_type`,
  `a_cell_is_not_made_holding_what_its_type_refuses`).
- Two `shared` bindings of different types are not joined, in either
  direction (`two_shared_bindings_of_different_types_are_not_joined`).
- A binder attaches the cell of a `shared` binding and of a computed
  output to a child input by the table of scope_model.md §6.1, for
  every pair of those types; a write through an input bound to the
  `shared` binding's cell is held to the cell's type, and one through an
  input bound to the computed output's broadcast cell is refused with
  `WriteError::ReadOnly` (`a_binder_attaches_a_cell_by_type_under_…`, one
  test per parent engine).
- A cell bound to a converted input keeps its type for a grandchild,
  and a write through the converted input is held to it
  (`a_cell_keeps_its_type_through_a_converted_slot`).
- A write-through commits into a `u8` and an `i16` cell
  (`a_write_through_commits_into_a_narrow_cell`).
- The interpreter's raw state write does not reach a cell past its
  type (`a_raw_state_write_does_not_reach_a_cell_past_its_type`).

The `dyn` and register-view rows of the binder's table are checked by
a unit test of the rule (`an_input_takes_a_cell_by_type` in
`kernel/engines.rs`), since no program in these tests declares a
`shared` binding of those types.
- An input's default outside its declared type stops the build
  (`an_input_default_is_held_to_the_declared_type_at_the_build`).
- A program's literal default, typed `shared` initializer and
  `name=value` assignment give a slot of every scalar type its value in
  the type's carrier, and a literal past a narrow type's range is
  refused at the build in the write rule's words, on every engine and
  provenance mode (`literal_defaults.rs`).
- A coordinate declared anything but `u64` is refused at the build
  under every setting, naming it and the type
  (`a_coordinate_is_declared_u64_or_not_at_all`).

`crates/polydat/tests/fuzz_conversions.rs` reads random conversion
chains through `dyn` and inferred inputs on every engine
(`random_conversion_chains_agree_on_every_engine`, and the manual
`conversion_superfuzz`), and holds the property over the catalog:
`a_converter_agrees_with_to_port_0` to `_5` write a value of every type
the catalog reaches to an opened input of every type the catalog
converts into, on the interpreter with cones off, automatic and forced
and on the closure tier, native and pure native in every provenance
mode, and require each read to be what `convert::to_port` returns for
that value and type, or to fail with the error it returns. The pairs
include those with no catalog entry, those whose adapter refuses the
value, and the carriers outside a narrow type's range. This file needs
the `jit` feature, so a build without it does not run the property.

## 11. Implementation notes

- `PortType::Dyn` (keyword `dyn`) is a reference-pair slot naming the
  stored `Value`, whatever its variant, on every compiled engine and at
  a native cone's boundary; a `Dyn` slot accepts any value.
- `InputDef` has `type_origin` and `converts_to`. For a converted
  input, `converts_to` holds the readers' type, and `input_port_type`
  and `Kernel::externs` report that type, not `Dyn`, on all four
  engines, so a host that re-declares a parent's inputs as source text
  declares the readers' type.
- Every binder copy, `bind_under`'s and `propagate_inputs`', is one
  function, `kernel::bind::copy_from_parent`. It writes the value
  through the kernel's typed write by input index, a sealed hook, at the
  child's own index for the name. When the slot refuses the value and the child
  input's `type_origin` is `Inferred`, it converts the value through
  `adapt_boundary_value` to the type the refusal names and writes the
  result. A `Dyn` slot refuses nothing, so the binder never converts a
  copy into a converted input. A `WriteError::TypeMismatch` from either
  write, and a value `adapt_boundary_value` cannot convert, is reported
  as `WriteError::FromParent` (§7). A `WriteError::OutOfRange` is
  returned as it is. `adapt_boundary_value` catches a failing adapter
  as `convert::to_port` does.
- Every typed write is `WriteError::check(slot, declared, value)`: the
  interpreter's `write_input_at`, the compiled engines'
  `ExternSlots::set_slot`, and the assembler's check of each input's
  default. Its test is `Value::fits_slot`: a value under the declared
  type's own variant is taken on that one comparison, which is all a
  write to a `u64`, `f64` or `str` input makes, and only a bit-stuffed
  form, the carrier of a narrow type, goes on to the comparison with
  the type's range. `Value::satisfies_slot` and `Value::out_of_range`
  are the same two questions asked apart, the second with its reason
  as text, and `convert::to_port` asks the second of a carrier. No
  reader of a narrow slot checks its value.
- A cell records the `PortType` it was made with
  (`SharedCell::port_type`), at every site that makes one, and
  its value is written only through two functions: `publish`, which
  applies `WriteError::check` against that type, and the crate-private
  `publish_established`, which a kernel calls with a value it has
  already held to the type
  ([cross_fiber_invalidation.md](cross_fiber_invalidation.md) §4.1).
  `SharedCellEntry` holds a name and a cell, and its `port_type()` is
  the cell's.
- A binder attaches a cell through `bind_input_cell(name, cell)`, and
  the child's slot refuses it by `WriteError::check_cell` against the
  cell's own type. A host joins two kernels with
  `attach_shared_cell(name, cell)`, which refuses a cell whose type is
  not the `shared` binding's with `SharedCellError::CellType`.
- A slot bound to a cell is written by the cell's type: the
  interpreter's typed write reads it from the cell
  (`PolydatState::set_input_typed`), and a compiled kernel's extern slot
  records it when the cell is bound (`ExternSlot::writes`), so a write
  makes one check.
- The interpreter's raw state (`PolydatKernel::state().set_input`)
  writes a slot's own register with no type check at all, as it always
  has; it is not a typed write. Its write to a cell-bound slot is held
  to the cell's type and panics on a refusal, and its
  `attach_shared_cell(idx, cell)` compares no types.
- The subcontext builder types each synthesized write-through extern
  with the keyword of the parent cell's `PortType`, and names it in
  `CompileOptions::cell_externs`, so the assembler leaves its type as
  written and the cell attaches with no conversion. The write-through
  commit on every engine checks against the type `input_port_type`
  reports.
- `ScopeModule` holds its compile log behind a mutex beside its
  per-engine programs. `finalize` seeds it with the interpreter's
  compile and the builder's warnings, and `program_on` adds what each
  further engine's compile reports through `CompileEventLog::absorb`,
  which pairs equal events and records only the unpaired ones.
- `put_coordinates` writes only the coordinates. Values beyond the
  program's coordinate count are not written into its externs. On the
  interpreter such values would land in the first extern's value, and
  on the compiled engines in its slots, where a by-reference extern
  holds a pointer. `set_inputs_never_reaches_past_the_coordinates`
  checks this on the interpreter, the closure tier, and native.
