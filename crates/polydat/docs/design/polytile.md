---
type: specification
title: Polytile
timestamp: 2026-09-25
description: "Compiled variate templates: static skeletons with typed holes, encodings, projections over comprehensions, and rendering on all four engines."
tags: [tiles, language, native]
---

# Polytile

This document specifies tiles, Polydat's compiled templates for encoded
output: the textual and structural template grammars, how holes are typed
and encoded, projections over comprehensions, compilation to a skeleton,
and rendering on each engine.

**Ownership:** Polydat owns the tile grammar in both its textual and
structural forms, the skeleton IR, the type model for holes, the
renderers on all four engines (the interpreter, the closure tier, native,
and pure native), and the encodings named here. Hosts own what they do
with a rendered tile and which containment form they hand Polydat.

**Related specifications:**
[The `for` Construct](for_traversal.md) (producers, traversal, activation),
[The Polydat Grammar](polydat_grammar.md) (string interpolation, expressions),
[Type System](type_system.md) and [Type-System Alignment](type_system_alignment.md)
(`Str`, `Bytes`, `Json`, adapters),
[Engines](engines.md) and [JIT Boundary](jit_boundary.md) (P1, P2, P3),
[Compiled By-Reference Slots](compiled_handles.md) (strings and
documents in compiled slots). The walk-through with real output is
[the Polytile tutorial](../tutorials/polytile_tutorial.md).

## 1. Scope

A **tile** is a template that renders an encoding of variates, such as a
CQL statement, a JSON document, or a CSV row. It is a skeleton of static
bytes with typed **holes**, each bound to a wire. The skeleton is fixed
at compile time, including every nested arm that contains no hole, so
rendering copies static byte ranges and encodes hole values and does
nothing else. Without tiles, text is assembled by string interpolation
and JSON by `json_object`, `json_array`, and `to_json`, which build and
serialize a `serde_json` value on every cycle, rebuilding static
structure and allocating per nested object.

A tile is a wire like any other: it composes with the rest of the graph,
takes part in lifecycle classification, and is represented on the
compiled tiers as the reference pair used for every string. The grammar
includes **projections**, which repeat a sub-skeleton once per tuple of
a producer or an inline comprehension.

The grammar has two front ends, textual (§2) and structural (§3). Every
form can be carried as an ordinary string or an ordinary document inside
a YAML workload, a JSON config body, a statement string that another
tool also templates, or a data structure.

Three constraints govern the design, the same three that govern the
kernel:

- **Structure is in the template, not in the data.** However deep a
  document is, its static arms are serialized once at compile time and
  copied by range at render time. Adding a static field adds bytes to
  copy, not work.
- **Rendering cost is the cost of the output.** It is the bytes copied
  plus the holes encoded plus projection tuples times body cost. No
  intermediate tree is built.
- **A tile is a pure function of its coordinate.** The same inputs
  produce the same bytes on every host and on all four engines (the
  interpreter, the closure tier, native, and pure native). Pure native
  may refuse a program, as it refuses any program it cannot run
  natively; a program it accepts renders the same bytes.

## 2. The textual form

### 2.1 Statement grammar

Extends [polydat_grammar.md §21](polydat_grammar.md#sec-productions).

```ebnf
statement   ::= ...existing...
             |  tile_def

tile_def    ::= "tile" ident (":" encoding)? options? ":=" tile_body
encoding    ::= "json" | "text" | "csv"                (* extensible; default text *)
options     ::= "(" option ("," option)* ")"
option      ::= "delims" string string                  (* hole delimiters *)
             |  "sigil" string                          (* directive prefix *)
             |  "strict"
             |  "instring"

tile_body   ::= json_block                              (* json: balanced { } or [ ] *)
             |  heredoc                                 (* <<< ... >>> *)
             |  string_literal                          (* one-line tiles *)
```

A tile statement has the shape of every other wire binding in the
grammar, `modifier name : type := value`: `tile` is the modifier, the
encoding is the type of the document that flows on the wire (its port
type is `Str`), and `:=` binds the wire, so `${doc!}` in another tile
and `f(doc)` in a binding read it as they read any wire. The encoding
defaults to `text`, so `tile greeting := "..."` is the whole statement
for a one-line text tile. `:=` is mandatory in every body form, and a
header without it is an error naming the tile, because a tile is a wire
binding like every other: `:=` assigns a wire that can be named
symbolically and wired wherever a wire is accepted, which neither `:`
nor `=` means:

```text
tile t "n=${cycle}"    # tile 't' at line 2, col 1: expected `:=` before the body; a tile binds a wire, as in `tile t : json := { ... }` or `tile t := "..."`, got `"n=${cycle}"`
```

Every encoding, every option, and every body form, with the two binding
forms of §5.6:

```polydat compile
input cycle: u64
const keyspace := "toy"
id := hash(cycle)
label := "row"
tile greeting := "hello ${cycle}"
tile reading : json := {
    "id": ${id},
    "label": "${label}"
}
tile load : text := <<<
INSERT INTO ${keyspace}.t (id, doc) VALUES (${id}, '${reading!}')
>>>
tile row : csv := "${id},${label}"
tile odd : text (delims "<%" "%>", sigil "#") := "<%cycle%> #if cycle { on } #else { off }"
tile tight : text (strict) := "n=${cycle}"
tile inside : json (instring) := "id ${id}"
doc := polytile("json", "{\"n\": ${cycle}}")
line := polytile("text", "<%cycle%>", open: "<%", close: "%>")
```

The lexer captures a tile body raw after `:=`, as it does the text
after `for`. A `json` body is a brace- or bracket-balanced block,
string-aware, so the template is written in JSON's own syntax. A heredoc
body is everything between `<<<` and `>>>` and suits any encoding. A
string-literal body is an ordinary Polydat string and suits short tiles.

**A tile is its template.** The captured text is parsed into **pieces**
(static text, holes, and directives) under the delimiters in force when
it is read, and the text is not kept: a tile holds one representation of
its body, the pieces. Text is one *input form*; a parsed fragment and a
piece built by hand are the others. Each is admitted by conversion to
pieces, pieces compose by concatenation, and a template assembled from
any mixture of forms in any order is the same tile as the template
written whole (§5.7).

It follows that the body a tile prints is rendered from its pieces, so
it is canonical rather than verbatim: a hole is printed as its
expression, declared type, format, and raw marker, with the expression
printed as the projector prints any expression. It also follows that
delimiters apply only when text is parsed, so a host that uses its own
delimiters supplies them to the parse rather than re-reading the tile
afterwards.

### 2.2 Template grammar

Inside a body:

```ebnf
hole        ::= open expr (":" type)? ("|" format)? ("!")? close
projection  ::= sigil "for" for_source ("sep" string)? "{" body "}"
branch      ::= sigil "if" expr "{" body "}" (sigil "else" "{" body "}")?
splice      ::= open tile_name close
escape      ::= open open                               (* a literal open delimiter *)
```

`open` and `close` default to `${` and `}`; `sigil` defaults to `@`.
Both are overridable per tile (§2.3) and per program by a host
(`parse_with_tile_defaults`, §5.6).

- A **hole** is a Polydat expression in the enclosing scope. `:type` is a
  declared type (§4). `|format` is a printf format spec applied before
  encoding. `!` marks the hole raw: its text is copied without the
  encoding's escaping. Polydat's own `{name}` interpolation stays
  available inside string literals within a hole expression.
- A **projection** repeats its body once per tuple of a comprehension.
  `for_source` is the same surface as the `for` construct: inline
  comprehension text or a bound producer, including derivations. Element
  names are wires inside the body. `sep` overrides the encoding's
  default separator between repetitions.
- A **branch** renders one of two bodies by its condition's truth
  (§5.8). Both bodies must satisfy the encoding's structural rules.
- A **splice** is a hole whose expression is the bare name of another
  tile in scope. It is resolved at compile time by inlining that tile's
  skeleton.
- A doubled open delimiter is a literal open delimiter.
- The braces of a directive block delimit it; whitespace padding them
  is not body. `@if x { "hot" }` renders `"hot"`. Braces inside body
  text are balanced, so JSON objects sit in a block unescaped.
- The `instring` option declares that the body begins inside a JSON
  string literal, so holes encode as escaped text from the first byte.
  The compiler sets it on the tile it makes for a projection nested in
  a string position; authors rarely need it. The string state then
  follows the body's static text as it does in any `json` tile
  (§4.3), so a hole after text that closes the string stands at a
  value position. A block body is captured as JSON read from outside
  every string (§2.1), so an `instring` body whose text escapes a quote
  is written as a heredoc or a string.
- A block body (`{ ... }` or `[ ... ]` after the header) keeps the
  author's layout but not the indentation of the statement around it:
  the common leading whitespace of the lines after the first is
  removed. A tile inside a `for` body therefore renders the same bytes
  as the same tile at top level. Heredoc and string bodies are exact.
- A hole cannot appear in a directive header. Polydat's `{name}`
  interpolation may, as in `where {k} > 0`, and so may a composed name,
  `{a_{b}}`, which a `for` header takes too; a free-standing `{word}`
  after the header is the block itself (`@if x {plain}`), and `{name}`
  is read as interpolation only when it is attached to header
  punctuation (`1..{n}`), when the header is not complete without it
  (`@for k in {words} {…}`), or when an operator follows it. A closing
  bracket, the sigil, or a hole's open delimiter right after it is not
  header punctuation, so under the delimiters `{{` and `}}` the block
  of `@for k in 1..3 {{{k}}}]` or `{{{k}}}@if c {…}` is `{` and a hole.
- A quoted string in a directive header is read by the expression
  grammar's rule: a `\` escapes the character after it, so
  `@for k in ['it\'s', "a \"q\""] {…}` holds two strings, and a `{`
  inside a string does not open the block. A `sep` text is such a
  string. A directive of a `json` tile that stands inside a JSON
  string literal (§4.3) has a header that is JSON string text, its
  quotes and backslashes escaped as the string requires:
  `{"list": "@for w in x,y sep \"|\" {${w}}"}`, and
  `"@for k in ['it\\'s'] {${k}}"` for the header above. That header is
  unescaped one level, as JSON reads the string, before it is read;
  every other header is read as written.

Examples:

```text
tile reading : json := {
    "meta": { "schema": 3, "source": "polydat", "units": { "temp": "C", "rh": "%" } },
    "tenant": ${tenant_id},
    "device": "${device_id}",
    "ts": ${ts: u64},
    "samples": [ @for s in 0..4 { { "n": ${s}, "temp": ${temp_c + s | .2} } } ],
    "status": "${status}"
}

tile load := <<<
INSERT INTO ${keyspace}.${table} (tenant_id, device_id, ts, doc)
VALUES (${tenant_id}, '${device_id}', ${ts}, '${reading!}')
>>>

tile row : csv := "${tenant_id},${device_id},${ts},${status}"
```

The same three tiles compiled, with the wires they read:

```polydat compile
input cycle: u64
const keyspace := "toy"
const table := "readings"
tenant_id := hashed_id(input: cycle, bound: 1000000)
device_id := hashed_uuid(cycle)
ts := (1700000000000 + cycle)
temp_c := normal_sample(input: hash(cycle), mean: 21.5, stddev: 2.0)
status := weighted_strings(hash(hash(cycle)), "ok:0.97;error:0.03")
tile reading : json := {
    "meta": { "schema": 3, "source": "polydat", "units": { "temp": "C", "rh": "%" } },
    "tenant": ${tenant_id},
    "device": "${device_id}",
    "ts": ${ts: u64},
    "samples": [ @for s in 0..4 { { "n": ${s}, "temp": ${temp_c + s | .2} } } ],
    "status": "${status}"
}
tile load := <<<
INSERT INTO ${keyspace}.${table} (tenant_id, device_id, ts, doc)
VALUES (${tenant_id}, '${device_id}', ${ts}, '${reading!}')
>>>
tile row : csv := "${tenant_id},${device_id},${ts},${status}"
```

Every production of the template grammar in one tile: a splice
(`${head}`), a declared type, a format, a raw hole, a projection with
`sep`, a branch with an `@else`, and an escape (`${${` renders `${`).
At cycle 2 `line` renders `n=2; 2.0; 2.50; dev; 1|2 hot; ${cycle}`:

```polydat compile
input cycle: u64
temp := (to_f64(cycle) + 0.5)
name := "dev"
hot := (cycle > 1)
tile head := "n=${cycle}"
tile line := "${head}; ${cycle: f64}; ${temp | .2}; ${name!}; @for k in 1..3 sep \"|\" { ${k} } @if hot { hot } @else { cold }; ${${cycle}"
```

`tile` is a hard keyword. Directives and delimiters have no meaning
outside a tile body:

```text
tile := 1    # expected identifier, got `:=` at line 2, col 6
```

### 2.3 Containment: living inside another grammar

A tile is often carried by something that has its own template syntax or
its own idea of what braces, dollars, and at-signs mean: a YAML workload
whose values are strings, a JSON config, a shell here-doc, a CQL string
that another tool also expands, a Jinja or Handlebars page. Four rules
make a tile portable into those places.

1. **Delimiters are declarable.** `tile t (delims "<%" "%>")`
   uses `<%expr%>` for holes; `(sigil "#")` uses `#for` and `#if`. A
   host may also set defaults for every tile in a program it compiles
   (`parse_with_tile_defaults`, §5.6). The
   canonical defaults are `${`, `}`, and `@`, chosen because they are
   inert in JSON, CQL, SQL, YAML double-quoted strings, and Markdown, and
   because `{name}` interpolation inside Polydat strings is untouched.
2. **Every body form is carryable as a string.** The heredoc and
   string-literal bodies contain no construct that a YAML or JSON string
   cannot hold. Where the carrier's own escaping interferes, the doubled
   open delimiter (`${${`) is the only escape a tile needs, and a host
   can choose delimiters the carrier never uses.
3. **The tile keyword is optional at the host boundary.** A host that
   holds only a string can hand it to Polydat as a tile without wrapping
   it in a statement: the `polytile(encoding, text)` binding form and
   the `tile_from_text` API (§5.6) accept bare template text, so a YAML value
   `body: '{"tenant": ${tenant_id}}'` becomes a tile with no grammar the
   YAML author has to learn beyond the hole syntax.
4. **Nested carriers compose by encoding, not by text.** A tile that is
   itself the value of a hole in another tile is spliced (compile time)
   or rendered and copied (raw hole), never re-parsed. A tile carried by
   another template engine is opaque text to that engine as long as the
   two do not share delimiters, which rule 1 guarantees the author can
   arrange.

A tile body never needs a construct outside its own hole and directive
syntax, so no carrier ever has to understand Polydat to carry one.

Declared delimiters and sigils, the escape, and the binding form a host
lowers a carried string to. `erb` renders `${literal}` and
`{{ jinja }}` as written, `hashy` leaves `@for` as text, and `escaped`
renders `${tenant_id} is ` and the number:

```polydat compile
input cycle: u64
tenant_id := hash(cycle)
tile erb : text (delims "<%" "%>") := "id <%tenant_id%> keeps ${literal} and {{ jinja }}"
tile hashy : text (sigil "#") := "#for k in 1..3 sep \",\" {${k}} @for stays"
tile escaped := "${${tenant_id} is ${tenant_id}"
body := polytile("json", "{\"tenant\": ${tenant_id}}")
page := polytile("text", "<%cycle%> #if cycle { on } #else { off }", open: "<%", close: "%>", sigil: "#")
```

## 3. The structural form

A template can be a document rather than text: a JSON value (or a YAML
value, which is the same thing once loaded) in which strings define
insertion points. This is the natural form for hosts whose configuration
is already structured, and it is how a workload file can carry a
document template as data.

### 3.1 Insertion points

In a structural template, a string is examined for holes:

| String value | Meaning |
| --- | --- |
| exactly one hole, `"${expr}"` | a **value hole**: the string node is replaced by the hole's value, encoded by type. `"${ts}"` renders as `1700000000000`, a bare number. |
| text with one or more holes, `"row-${row}"` | a **string hole**: renders as a string with the holes encoded as text inside it. |
| exactly one hole with a `str` declaration, `"${ts: str}"` | a string hole whose value is the number's text; the declaration forces string position. |
| a directive string, `"@for s in 0..4"` or `"@if cond"` | a **structural directive**; see §3.2. |
| no hole | static content, folded into the skeleton. |

Because a string holding exactly one hole is a value hole, a structural
template writes `"ts": 1700000000000` and `"device": "d9ac..."` with the
same string syntax: the wire's type decides whether the value is bare or
quoted, and a declaration overrides the wire's type.

### 3.2 Directives in structure

Projections and branches are expressed with the carrier's own array and
object shapes:

```json
{
  "meta": { "schema": 3, "units": { "temp": "C" } },
  "tenant": "${tenant_id}",
  "samples": [ "@for s in 0..4", { "n": "${s}", "temp": "${temp_c + s | .2}" } ],
  "audit": [ "@if verbose", { "by": "${operator}" } ],
  "tags": { "@for t in tags": { "${t}": true } }
}
```

- An **array** whose first element is a `@for` string is a projection:
  the remaining elements form the body, rendered per tuple and separated
  as array items. With one body element the projection yields that
  element per tuple; with several, each tuple contributes all of them in
  order.
- An **array** whose first element is an `@if` string is a branch: the
  remaining elements render when the condition holds; a following
  `"@else"` string separates the alternative.
- An **object** with a single `@for` key is a member projection: the
  value is an object template rendered per tuple, and its members are
  merged into the enclosing object. A key that is itself a hole is
  rendered as the member name.

Arrays and objects without a leading directive are static structure with
holes inside.

Every row of §3.1 and every directive shape above, carried by
`polytile_json` (§5.6). At cycle 1 `doc` renders `"tenant"` as a bare
number, `"row": "row-1"`, `"ts": "1"`, four `samples`, `"audit":
[{"by": "ops"}]` and `"tags": {"a": true,"b": true}`:

```polydat compile
input cycle: u64
tenant_id := hash(cycle)
temp_c := (to_f64(cycle) + 20.5)
verbose := (cycle > 0)
operator := "ops"
tags := ["a", "b"]
doc := polytile_json(<<<
{
  "meta": { "schema": 3, "units": { "temp": "C" } },
  "tenant": "${tenant_id}",
  "row": "row-${cycle}",
  "ts": "${cycle: str}",
  "samples": [ "@for s in 0..4", { "n": "${s}", "temp": "${temp_c + to_f64(s) | .2}" } ],
  "audit": [ "@if verbose", { "by": "${operator}" }, "@else", { "by": null } ],
  "tags": { "@for t in tags": { "${t}": true } }
}
>>>)
```

**Structural commas.** A directive member beside static members includes
its own separating comma inside each repetition, leading or trailing as
its position requires, so a projection that renders zero tuples or a
branch that renders nothing leaves the object valid without a
cardinality check.

### 3.3 One skeleton

The structural front end produces the same skeleton IR as the textual
front end (§6). Static arms of the document, however deep, fold into
single byte ranges exactly as in the textual form; the only difference
is that the structural form is validated by construction rather than by
parsing the template with placeholders.

A host may hand Polydat a `serde_json::Value` directly through
`tile_from_json_value` (§5.6) and add it to a parsed program with
`add_tiles`, or embed the document in a Polydat file as a
`json` tile body, which is the textual form of the same thing. The two
forms are interconvertible: a structural template pretty-prints as a
valid textual `json` tile, and a textual `json` tile parses to the same
structure.

## 4. Type awareness

Every hole has a type, known at compile time, and the encoder for a hole
is chosen by that type. The type comes from three sources in priority
order.

### 4.1 Declared type

`${expr: u64}` declares the hole's type. The compiler inserts the same
adapter it would insert for a wire of the expression's type feeding a
port of the declared type: lossless widening is automatic, narrowing and
string-to-number conversions must be written explicitly, and an
impossible conversion is a compile error at the hole's position. The
declaration is the author's statement of what the encoding should see,
and it wins over everything else.

Type keywords are the port-type keywords of the type system: `u64`,
`i64`, `f64`, `str`, `bool`, `json`, `bytes`, and the rest.

A conversion the adapters do not make is refused at the hole:

```text
label := "row"
tile t := "${label: u64}"    # tile 't': hole `label: u64`: no conversion from the wire type str to the declared type u64; write the conversion explicitly in the expression
```

### 4.2 Wire type

Without a declaration, the hole takes the compile-time type of its
expression, resolved by the same inference the compiler applies to any
binding: literals, declared inputs and externs, node return types, and
`for` elements all have types. Most holes are typed this way; it is how
`"${ts}"` in a structural template renders as a number.

A hole of an `f32` or `f16`, by its wire's type or declared, renders
the number it holds in every encoding, as the shortest text that reads
back as it at its own width: the renderer reads its holes by value, the
assembler reads a narrow float into it widened to `f64`
([type_system.md](type_system.md) §2.3), and the hole, typed as the
wire, narrows it back, so `${x}` of the `f32` 1.5 is `1.5`, and `${x}`
of the `f32` nearest 0.1 is `0.1`, where the `f64` holding it reads
`0.10000000149011612`. A `.N` precision writes the exact value to `N`
places (`${x|.10}` of that `f32` is `0.1000000015`). A
hole writes every value in its type's one text form
([type_system.md](type_system.md) §3.5): a float with `.0` on a whole
number, bytes as lowercase hex.

A comparison, `&&` and `||` are `bool`s
([polydat_grammar.md](polydat_grammar.md) §7), so `${x > 1}` renders
`true` or `false` in every encoding, a JSON boolean at a JSON value
position; `${(x > 1): u64}` renders the number `1` or `0`.

A hole's expression is any expression of the scope: a member of a
record binding (`p.hour`) or of a call (`date_components(t).day`), a
node whose constant parameter takes a `const` known when the kernel is
initialized (`shuffle(cycle, size: n)`), `true` and `false`, and a list
literal. At cycle 0 `doc` renders `"hour": 0`, `"day": 1`, `"big":
false`, `"bit": 0`, `"f": 0.1`, `"ids": [1,2,3]`, `"flags":
[true,false]` and `"list": [1,2]`:

```polydat compile
input cycle: u64
extern size: u64 = 8
extern small: f32 = 0.1
const n := size
t := (cycle * 3600000)
p := date_components(t)
ids := [1, 2, 3]
flags := [true, false]
tile doc : json := {
    "hour": ${p.hour},
    "day": ${date_components(t).day},
    "slot": ${shuffle(cycle, size: n)},
    "big": ${cycle > 1},
    "bit": ${(cycle > 1): u64},
    "f": ${small},
    "on": ${true},
    "off": ${false},
    "ids": ${ids},
    "flags": ${flags},
    "list": ${[1, 2]}
}
```

### 4.3 Contextual type

Where an encoding assigns a meaning to a position, that position has an
expected type, and the hole is checked against it:

| Encoding | Position | Expected | Rule |
| --- | --- | --- | --- |
| `json` | inside a string literal | text | any type renders as text, escaped |
| `json` | value position | any JSON value | the wire's type picks the JSON form; `Str` is quoted, numbers bare but a `u128` or `i128`, which is the JSON string of its digits as its JSON is everywhere (a number past 2^53 loses digits in many readers), `bytes` the JSON string of its hex, `Bool` bare, `Json` serialized, a list bare as its JSON array (a `vec_str` an array of JSON strings, `["a","b"]`), `None` is `null`, and a float JSON has no number for (NaN, `inf`, `-inf`) is `null`, alone or as a list's element |
| `json` | object key | text | any type renders as text, escaped |
| `csv` | field | text | any type renders as text, quoted when needed |
| `text` | anywhere | text | display form |

Whether a hole of a `json` tile stands inside a string literal or at a
value position is decided by the static text before it: the text
begins outside a string, or inside one under `instring`; a `"` outside
a string opens one, and inside a string a `\` escapes the character
after it and an unescaped `"` closes it. Holes and directive headers
leave the state as it is. A directive's body, each arm of a branch,
begins in the state at the directive, and the text after the directive
continues from that state. So the body `x", "h": ${v}` of an
`instring` tile closes the string after `x` and holds the hole at a
value position, where a `None` writes `null`, while the body `x ${v}`
holds it inside the string, where a `None` writes nothing.

A hole that reads `None` writes `null` at a JSON value position and
nothing anywhere else, under every encoding, whatever its declared type
and format: a format never applies to `None`. So with `u` unset,
`${u | 05}` writes nothing in text, not `00000`; `${u | .2}` nothing,
not `0.00`; `${u | >4}` nothing, not four blanks; and `${u: bool}`
nothing, not `false`. A declared type or a format shapes the text of a
value, and `None` has none. (A branch's condition is not a hole: it
reads `None` as false, §5.8.)

A raw hole (`${x!}`) that reads `None` writes what the same hole
without `!` writes there: `null` at a JSON value position, under any
declared type and format, and nothing inside a JSON string, an object
key among them, or under the `text` and `csv` encodings. So
`{"v": ${u!}}` with `u` unset renders `{"v": null}`, a document. Raw
changes how a value that is not `None` is written, copied without the
encoding's escaping or quoting (§5.2), and nothing else.

Contextual expectations never silently change a value's meaning. A `Str`
wire at a JSON value position stays a string; if the author wants a
number there, the declaration `: u64` says so and the conversion is
explicit. A `Json` wire in a text position (inside a JSON string, a
`text` or `csv` tile, under a format, or declared `: str`) writes its
text: a JSON string is its own text, and any other JSON value is its
compact serialization, escaped as the position requires and never
spliced. The declaration `: str` converts by the `Json → Str` adapter
(`json_to_str`), which gives the same text
([Type System](type_system.md) §3).

JSON has no NaN or infinity, so a float that is one writes `null` at a
JSON value position, raw or not, under any format and under any
declared type but `str`, which writes the text as a JSON string, and
`bool`, which writes the truth ([Type System](type_system.md) §3.4).
A float list holding one writes `null` for that element:
`{"v": ${v}}` of a `vec_f64` holding NaN and `1.5` is
`{"v": [null,1.5]}`. `-0.0` is written `-0.0`. In a text position,
inside a JSON string or under the `text` and `csv` encodings, the float
writes its text, `NaN`, `inf` or `-inf`, a fine spelling there. So a
`json` tile is a JSON document whatever floats its holes read.

A list stays a list. At a JSON value position a vector or a list of
strings is written bare, as its JSON array (`[1,2]`, `["a","b"]`), not
quoted as text. In a text position it writes the same array as text,
escaped or quoted as the position requires: inside a JSON string
`"[\"a\",\"b\"]"`, in a `csv` field `"[""a"",""b""]"`. The declaration
`: str` converts a `vec_str` by the `VecStr → Str` adapter, which gives
the same text. A projection over a list of strings (`@for k in names`)
binds each string, a `str`.

Every row of the table, and `None` at each position, with `u` unset.
`j` renders `{ "dev": "dev", "in": "[\"a\",\"b\"] {\"k\":[1]}",
"names": ["a","b"], "big": "0", "doc": {"k":[1]}, "none": null,
"raw_none": null }` at cycle 0, `row` renders
`dev,"[""a"",""b""]","{""k"":[1]}"`, and `text_none` renders
`[][][]["a","b"]`:

```polydat compile
input cycle: u64
extern u: u64
name := "dev"
names := ["a", "b"]
big := (cycle as u128)
doc := str_to_json("{\"k\": [1]}")
tile j : json := { "${name}": ${name}, "in": "${names} ${doc}", "names": ${names}, "big": ${big}, "doc": ${doc}, "none": ${u}, "raw_none": ${u!} }
tile row : csv := "${name},${names},${doc}"
tile text_none := "[${u | 05}][${u | .2}][${u: bool}]${names}"
```

### 4.4 Diagnostics and strict mode

A hole whose declared type cannot be reached from its wire type, or whose
wire type is unknown, is a compile error naming the tile, the hole's
position in the template, the expression, and both types. Under
`(strict)` or the compiler's strict mode, implicit adapters at holes are
rejected exactly as implicit adapters on wires are, so every conversion
is written down:

```text
tile t (strict) := "${cycle: f64}"    # tile 't': hole `cycle: f64`: strict mode rejects the implicit u64 -> f64 adapter the declaration needs; write the conversion explicitly in the expression
```

`explain tiles` prints each hole with its expression, its wire type, its
declared type if any, its contextual expectation, and the encoder that
was chosen, so the typing of a document is inspectable before it runs.

## 5. Semantics

### 5.1 A tile is a wire

A tile binds a wire named by its definition. Its port type is `Str`; a
binary encoding, which §9 places out of scope, would bind `Bytes`. Its value is the byte
sequence obtained by substituting each hole's encoded text into the
template, in order. Its lifecycle follows its holes: a tile whose holes
are all const is const, and any dynamic hole makes it dynamic. A tile
with no holes is a constant and folds like one.

A tile depends exactly on the wires its holes and projections reference,
and its provenance and invalidation follow the same rules as any other
node's. A pull of a tile re-evaluates only the holes whose provenance
changed.

### 5.2 Encodings

An encoding defines how a body is captured, how each hole is encoded by
type, what structural rules the skeleton must satisfy, and the default
separator for projections.

| Encoding | Capture | Structural rules | Separator |
| --- | --- | --- | --- |
| `json` | balanced block, heredoc, string, or structural document | the skeleton with holes at value positions is valid JSON; `@for` in an array repeats items; `@for` in an object repeats members | `,` |
| `text` | heredoc or string | none | none |
| `csv` | heredoc or string | one record per render; fields separated by the delimiter | the delimiter |

A `json` tile is checked at compile time: the skeleton with every hole
replaced by the placeholder `0`, each projection body written once, and
each branch showing its first arm must parse as JSON. `0` is a value in
value position and text inside a string or a key, so the check accepts
every well-placed hole and rejects a missing comma, an unquoted key, or
a hole where no value may go. A tile that fails is a compile error
naming the tile, serde's position, and the placeholder skeleton:

```text
tile t : json := { "a": ${cycle} "b": 1 }    # tile 't': the json body is not valid JSON once every hole is a placeholder: expected `,` or `}` at line 1 column 10; with holes as `0`, one repetition per projection, and each branch's first arm, the skeleton reads: { "a": 0 "b": 1 }
```
Author tiles are checked; the body tiles the compiler makes for nested
projections are fragments and are not. An `instring` tile begins inside
a string literal and is not a document, so it is not checked either.

Raw holes bypass the encoding's escaping. They exist for splicing
pre-encoded content, such as one tile's rendered bytes into another at
render time when compile-time splicing is not possible, and they are the
author's responsibility. A raw hole that reads `None` is the exception:
it writes what an encoded hole writes for `None` at its position
(§4.3), `null` at a JSON value position.

### 5.3 Holes

A hole's expression is compiled as a binding in the enclosing scope, so
it sees every wire the scope sees, including `for` elements and cascaded
outer wires when the tile is declared inside a traversal body. The
expression's type decides the encoder per §4. A format spec applies
first, then the encoder, then the raw flag decides whether escaping
applies.

**Declaration order does not matter.** A tile reads the wires of its
scope wherever they are declared: a hole, a branch condition, a
projection's source and a projection's body read a binding, an extern,
a cursor or another tile written after the tile exactly as they read
one written before it, with the wire's own type, in a program, in a
`for` body and in a module body. The compiler lowers a tile once every
statement that declares a name it reads has been assembled (§6), and
the tile keeps its own place among the outputs of its scope. A binding
that reads a tile is an ordinary binding: it reads the tile's wire by
name wherever the tile is lowered.

```polydat compile
input cycle: u64
tile early := "${later} @if flag { on } @for k in names {${k}}"
same := str_eq(early, "x")
later := hash(cycle)
flag := (cycle > 2)
names := ["a", "b"]
for k in 1..3 {
    tile body := "${k}:${late}"
    late := (k * 2)
}
```

### 5.4 Projections

A projection's comprehension must have bounded cardinality; an unbounded
source is a compile error. The body's holes may reference the
comprehension's element names and any wire of the enclosing scope. The
body renders once per tuple with the elements bound, separated by the
encoding's default separator or `sep`. The scope a body reads is the
scope of the tile, in any declaration order (§5.3).

Element names are typed from the comprehension's sources by the same
table as [The `for` Construct](for_traversal.md) §3.3, and an element
reaches its body with that type and the value its source yields, on
every engine, as a `for` statement over the same comprehension binds
it: an integer range `u64`, or `i64` when a value is negative
(`@for k in -2..1`); a continuous source under a sampling order
`f64`; a literal list the type its values take by the operator
families, its numbers read as an expression reads them (`-1, 0x2, 1K`
is the `i64`s −1, 2 and 1000), a list that mixes integers with floats
`f64` with each integer bound as a float; a
partition list, from `partitions(...)`, `subdivide(...)` or a cursor's
`partitions` projection (`p in rows.partitions`), `ext`, each element
the partition it is; a source that is one name of the scope, written
bare (`k in words`) or as a whole placeholder (`k in {words}`), the
type its wire gives its values, which is the wire's own for a scalar,
`f64` for the lanes of a float vector, `i64` for the lanes of a
`vec_i64`, `u64` for those of a `vec_u64`, `bool` for those of a
`vec_bool`, `str` for the strings of a list of strings (`vec_str`),
and `dyn` for a string, whose tokens are each typed as
they are read, a number as a number and a word as a string. A `dyn`
element is encoded by the value it holds. Any other generator call is
typed by the type its expression has in the scope.

A union's element has the type its first arm gives it, as in a `for`,
and each tuple is bound by the write rule every input follows, which
converts nothing ([Type System](type_system.md) §3). An arm that
yields values of a type that rule never admits to the element's slot,
the lanes of an `i64` vector beside an integer range for instance, is
a compile error naming the element, both types and the arm: a `for`
over the same comprehension fails every activation of that arm, and a
render binds every tuple. An arm whose values are typed as they are
read (`dyn`) binds each tuple as a `for` binds each activation, and a
value the slot does not take fails the render with the error that
activation gets.

A body may contain further projections; each nests as one compiled
program per lexical position, exactly as the `for` construct nests
bodies, and reads outer elements and scope wires alike. Sources resolve
through the `for` construct's resolver and tuples are evaluated with the
`for` runtime's evaluator, so order strategies, truncation, and
predicates behave exactly as in `for`. A generator-call source is an
expression over the enclosing scope: it compiles as a wire there, so it
may read any wire in scope, and the clause reads that wire's value, its
own wire wherever the clause stands, so the arms of a union, which bind
the same names, and two clauses of one product each read the wire
written for them, as a `for` source that names a wire reads it
([comprehension_forms.md](comprehension_forms.md) §3.1.2): one tuple
for a scalar and one per item for a list (a stream, a vector, a JSON
array, a partition list, the tokens of a string), each item the value
it is, and no tuple when the value is `None`; a projection therefore
never needs a kernel of its own to evaluate its sources. A placeholder
that is a whole source and names a wire of the scope (`k in {words}`)
is read the same way, and one that names nothing in the scope reads
`None`. A source that is one name an earlier clause of the same product
binds, bare or as a placeholder (`a in 1..3, b in a`), reads that
element, as it does in a `for`. A range whose bounds or step read
names, as placeholders (`k in 0..{n}`) or bare (`k in 0..n`, `j in
k..=n step s`), reads each name the scope has as the render node's
input, by its name at each render, and each one an earlier clause binds
from the tuple, as a `for` does. A composed name (`k in {a_{b}}`,
[comprehension_forms.md](comprehension_forms.md) §3.1.5) reads its
leaves and then the wire they compose to, as a `for` does: each leaf
that is a wire of the scope, and every wire of the scope the
composition can spell, wherever it is declared, reaches the render
node as an input and is read by its name at each render, so `b` at 2
reads `a_2`, and a composition that spells no wire reads `None` and
yields no tuple. A leaf the comprehension binds is read from the
tuple. The body's own input is the tuple
index. The enclosing program's `cycle`, like any other outer wire the
body references, is passed into the body as an extern input (a
**cascade** extern, as in [The `for` Construct](for_traversal.md) §3.2).
An outer `const` whose value is known when the program is built is
declared in the body as that `const` instead, so a constant parameter in
the body takes it: `${shuffle(i, size: n)}` under `const n := 1000`.
Render-node inputs are bound into the body as typed values, not display
text. A filter predicate sees the comprehension's
elements; a `{name}` that names a wire outside it and a composed name,
which names one, are compile errors, under `pragma strict` or not. A
name nothing has, in a source (`0..zz`, `pow2({zz})`) or a predicate
(`{zz}`, or a bare word, which is a name nothing supplies to a
predicate), is refused first, with the refusal a `for` statement gives
it, which names the nearest known name
([comprehension_forms.md](comprehension_forms.md) §5 V3). (A
`for` predicate differs: a name its tuple does not bind resolves in the
scope the traversal opens in.) A continuous source has no finite tuple set of its own; it
projects when its order names a sampling strategy (`halton`, `sobol`,
`lhs`, `shuffle`) with a count, which samples that many points from its
intervals, or `extrema` with a strata count, which takes the box's corners
(comprehension_forms.md §3.6); for tiles and `for` alike. A discrete
clause beside a continuous one is sampled by position in the same draw.

A projection over a bound producer dispenses the producer's stream at
render time. Two renders of the same tile never share dispense state.

The source forms above in one tile: a negative range, a literal list
read as an expression reads it, integers among floats, a string's
tokens bare and as a placeholder, a composed name, a clause over an
earlier element, a union, a sampled continuous source, a producer, a
nested projection, a known `const` in a constant parameter, and a
filter. At cycle 0 `t` renders
`-2,-1,0|-1,2,1000|1.0,2.5|a,b,3|a,b,3|one|1,2|1,2,7,8|0.500,0.250,0.750|00,01,10,11|00011011|515,0,516|7,8`:

```polydat compile
input cycle: u64
const n := 1000
words := "a b 3"
a_1 := "one"
a_2 := "two"
b := ((cycle % 2) + 1)
grid := for r in 0..2, c in 0..2
tile t := <<<
@for k in -2..1 sep "," {${k}}|@for k in -1, 0x2, 1K sep "," {${k}}|@for k in 1, 2.5 sep "," {${k}}|@for k in words sep "," {${k}}|@for k in {words} sep "," {${k}}|@for k in {a_{b}} {${k}}|@for a in 1..3, j in a sep "," {${j}}|@for [for x in 1..3, for x in 7..9] sep "," {${x}}|@for x in 0.0..1.0 order halton/3 sep "," {${x | .3}}|@for grid sep "," {${r}${c}}|@for i in 0..2 {@for j in 0..2 {${i}${j}}}|@for i in 0..3 sep "," {${shuffle(i, size: n)}}|@for k in 1..9 where {k} > 6 sep "," {${k}}
>>>
```

The refusals this section states, as the compiler words them:

```text
tile t := "@for k in 0.0..1.0 {${k}}"    # tile 't': projection `for k in 0.0..1.0` ranges over a continuous source, which has no finite tuple set; add `order <strategy>/<count>` (halton, sobol, lhs, or shuffle) to sample that many points
tile t := "@for k in 1..9 where {k} > {lim} {${k}}"    # with `lim` a wire of the scope: tile 't': projection `for k in 1..9 where {k} > {lim}`: predicate placeholder `{lim}` names a wire outside the comprehension; a projection's predicate sees only its elements
tile t := "@for k in 1..9 where {k} > {limm} {${k}}"    # with `lim` a wire of the scope, at line 3: tile 't': projection: `for k in 1..9 where {k} > {limm}` at line 3, col 1: V3: `limm` read by predicate `{k} > {limm}` is bound neither by the comprehension nor by the scope it is evaluated in; did you mean `{lim}`?
tile t := "@for k in 0..4 where {k} > nosuch {${k}}"    # at line 2: tile 't': projection: `for k in 0..4 where {k} > nosuch` at line 2, col 1: V3: `nosuch` read by predicate `{k} > nosuch` is bound neither by the comprehension nor by the scope it is evaluated in; a bare word in a predicate is a name, which nothing supplies: a string in a predicate is quoted, as in `"nosuch"`, and a scope's name is read as `{nosuch}`
tile t := "@for k in 0..zz {${k}}"    # at line 2: tile 't': projection: `for k in 0..zz` at line 2, col 1: V3: `zz` read by clause 'k' in `0..zz` is bound neither by the comprehension nor by the scope it is evaluated in
tile t := "@for [for k in 1..3, for k in ys] {${k}}"    # tile 't': projection `for [ for k in 1..3, for k in ys ]`: element 'k' is u64, the type the union's first arm gives it, and arm 2 yields i64 values, which a u64 element never takes; a `for` over this comprehension fails every activation of that arm, so give the arms one element type
```

### 5.5 Splicing

`${name}` where `name` is a tile in scope, written before this tile or
after it, splices that tile's skeleton
into this one at compile time. Its holes join this tile's holes; its
static bytes join this tile's static bytes; adjacent statics coalesce.
Splicing is transitive and must be acyclic. Only a tile of the same
encoding is spliced; across encodings the named tile is an ordinary
wire whose rendered text enters through the hole and is encoded by the
outer tile's rules, or inlined with `!`. A splice belongs where a value
belongs: a `json` tile spliced inside a string literal of another
`json` tile inlines its skeleton there unescaped, and the compile-time
check of §5.2 rejects the result. To carry a same-encoding tile's text
inside a string, bind it first (`s := inner`) and use the binding,
which is an ordinary string wire. A `json` document carried in a
`text` statement is `'${doc!}'`; a `text` message carried in a `json`
document is `"body": ${msg}` and arrives quoted and escaped.

A splice of a tile written before and of one written after, a
same-encoding tile carried in a string through a binding, a `text`
tile in a `json` document, and a `json` document carried raw in a
`text` statement. At cycle 0 `outer` renders
`{ "inner": { "n": 0 }, "later": [ 0 ] }` and `carried` renders
`{ "text": "{ \"n\": 0 }", "msg": "cycle 0" }`:

```polydat compile
input cycle: u64
tile inner : json := { "n": ${cycle} }
tile outer : json := { "inner": ${inner}, "later": ${after} }
tile after : json := [ ${cycle} ]
s := inner
tile carried : json := { "text": "${s}", "msg": ${msg} }
tile msg := "cycle ${cycle}"
tile stmt := "INSERT '${outer!}'"
```

Splices that form a cycle, and a tile and a binding that read each
other, are refused before anything is lowered, with the refusal a cycle
of bindings gets, naming each statement of the cycle in turn:

```text
tile a := "x${b}"
tile b := "y${a}"    # a binding reads itself through others: `a` reads `b` reads `a`. A binding is computed from the values it reads, so none of these has a value to start from; break the cycle by reading an input, an extern or a `shared` cell
```

A same-encoding splice inside a string literal fails the check of §5.2:

```text
tile outer : json := { "s": "${inner}" }    # tile 'outer': the json body is not valid JSON once every hole is a placeholder: expected `,` or `}` at line 1 column 12; with holes as `0`, one repetition per projection, and each branch's first arm, the skeleton reads: { "s": "{ "n": 0 }" }
```

### 5.6 Host APIs

Beyond the statement form, hosts build tiles from what they hold:

```text
tile_from_text(name, encoding, text, options, span)   textual body, bare
tile_from_json_text(name, json, options, span)        structural body as text
tile_from_json_value(name, value, options, span)      structural body, already parsed
add_tiles(&mut program, tiles)                        add them to a parsed program

name := polytile(encoding, body, options...)    in source; body is a string or heredoc
name := polytile_json(body, options...)         in source; structural JSON
```

The Rust functions live in `polydat::tile`. Each `tile_from_*` function
builds one tile definition from what the host holds and returns
`Result<TileDef, String>`: on success, the same `TileDef` a `tile`
statement produces, and on failure a message naming the tile. Their
arguments are:

- `name`, the wire the tile will bind;
- `encoding` (`tile_from_text` only), one of `json`, `text`, or `csv`;
  the two `tile_from_json_*` functions always use `json`;
- the body: template text taken exactly as a heredoc body is, JSON text
  holding a structural template (§3), or an already-parsed
  `serde_json::Value`;
- `options`, the tile's delimiters, sigil, and `strict`/`instring`
  flags (§2.3);
- `span`, the source position that diagnostics report.

The host then calls `add_tiles` to insert the definitions into a parsed
program before compiling it. A host tile is one more `tile` statement,
so typing, lifecycle classification, and engine selection apply to it
exactly as to an authored tile. `add_tiles` fails, naming the tile, if
the program already declares a tile of that name anywhere, including
inside module and `for` bodies.

`polytile` and `polytile_json` are the in-source equivalents: binding
forms that the parser rewrites into `tile` statements. A host that holds
only strings, such as a YAML workload runner, lowers
`body: '{"tenant": ${tenant_id}}'` to `doc := polytile("json", "...")`
as a program transform, not as a runtime decorator. The body is taken
raw and never evaluated. Options `open`, `close`, `sigil`, `strict`, and
`instring` are named arguments.

```polydat compile
input cycle: u64
tenant_id := hash(cycle)
body := polytile("json", "{\"tenant\": ${tenant_id}}")
page := polytile("text", "<%cycle%> #if cycle { on } #else { off }", open: "<%", close: "%>", sigil: "#")
doc := polytile_json("{\"tenant\": \"${tenant_id}\", \"n\": [\"@for k in 0..2\", \"${k}\"]}")
```

To give every tile in a program its own default delimiters, a host
parses the program with `parse_with_tile_defaults` instead of `parse`.
The defaults apply to each tile that names no delimiter or sigil of its
own; a tile that names any keeps all of its own. The defaults must be
supplied at parse time because a body's meaning depends on the
delimiters it is read under.

### 5.7 The three input forms

A tile's body is admitted as text, as pieces, or as any mixture:

```text
TileDef::from_body(name, encoding, options, kind, text, span)   text
TileDef::from_pieces(name, encoding, options, kind, pieces, span)  pieces
parse_template(text, encoding, options, span) -> Vec<TilePiece>  a fragment
render_template(pieces, encoding, options) -> String            back to text
TileDef::body_text(&self) -> String                             back to text
```

The encoding is part of reading and writing text: under `json` a
directive inside a JSON string has a header written as JSON string
text (§2.2).

`from_body` parses its text and is equivalent to parsing a fragment and
passing the pieces to `from_pieces`. A fragment's pieces are ordinary
pieces, so they concatenate with hand-built ones and with other
fragments'. The forms are therefore interchangeable: there is one
construction (pieces) and several ways to produce pieces.

The following laws hold, and the test suite checks them:

- **Composition is concatenation**, so it is associative and has the
  empty template as its identity. It is not commutative, because a
  template is a sequence.
- **`body_text` inverts admission up to canonical form.** Rendering a
  template and re-reading it under the same options yields the same
  pieces, and rendering again yields the same text: the second render is
  a fixed point, so the round trip is idempotent from the first.
- **The forms agree.** A template written whole and the same template
  assembled from fragments and built pieces are one tile: equal text,
  equal pieces, equal rendered bytes.

### 5.8 Branches and truth

A branch reads its condition, an expression of the scope like a hole's,
for its truth, and renders its then-arm when the value is true and its
else-arm, or nothing, when it is false. The condition takes a wire of
any type that has a text form. Its truth is the language's one truth
rule ([polydat_grammar.md](polydat_grammar.md) §7.2), the rule `if(…)`,
`&&`, `||` and a comprehension predicate read a value by too, so a
branch and `if(cond, …)` over the same value agree, on every engine.
It is restated here:

| Value | False when |
|---|---|
| `None` | always |
| `bool` | `false` |
| a number of any width, signed or not | it is zero (`0.0` and `-0.0` among them; `NaN` is true) |
| `str` | it is `""`, `"0"` or `"false"` |
| `bytes` | it is empty |
| a vector of any element type, or a list of strings | it is empty |
| `json` | it is `null`, or the boolean, number or string it holds is false by the rows above, or it is an empty array or object |

Every other value is true: a non-empty array, object, byte string,
vector or list of strings is true whatever it holds, so `[0]` and `{"k": null}` are true.
A `None` takes the else-arm, as it writes nothing at a hole in text
(§4.3); Rule 1 of [None Semantics](none_semantics.md) does not make the
whole tile `None`, because the render node takes a `None` itself.

One branch per row of the table, with `unset` unset. At cycle 0 `t`
renders `F|F|F|F|F|F|T|T|`, and at cycle 1 `F|F|T|F|F|F|T|T|T`:

```polydat compile
input cycle: u64
extern unset: u64
z := 0.0
s := "false"
empty := str_to_json("[]")
held := str_to_json("{\"k\": null}")
ids := [0]
tile t := "@if unset {T} @else {F}|@if false {T} @else {F}|@if cycle {T} @else {F}|@if z {T} @else {F}|@if s {T} @else {F}|@if empty {T} @else {F}|@if held {T} @else {F}|@if ids {T} @else {F}|@if if(cycle, 1, 0) {T}"
```

`explain tiles` lists a branch's condition as the hole `${if cond}`,
with the encoder `truth value as 1 or 0`: the `cond` encoding the
render node decides the branch by, which writes `1` for a true value
and `0` for a false one by the same rule. A hole declared `bool` at a
JSON value position writes `true` or `false` by it too, for a value; a
`None` there writes `null`, and nothing at any other position (§4.3).

## 6. Compilation

A tile compiles to a **skeleton**: a straight-line program over a small
instruction set.

```text
Copy    { static: handle, range }           copy bytes from the static interner
Hole    { wire, encoder, format }           encode a wire's value
Repeat  { stream, body: skeleton, sep }     render body per tuple
Branch  { cond, then: skeleton, else }      render one body
```

Compilation proceeds in six passes:

1. **Parse** the body into segments, holes, projections, and branches,
   with template positions for diagnostics. The textual front end
   tokenizes by delimiter; the structural front end walks the document
   and classifies strings per §3.1.
2. **Splice** referenced tiles, checking for cycles.
3. **Type** every hole per §4, inserting adapters where allowed and
   reporting mismatches.
4. **Fold statics.** Every maximal run of bytes containing no hole,
   including whole nested objects and arrays, becomes one `Copy` of an
   interned byte range. This is the pass that gives static arms their
   O(1) render cost regardless of depth.
5. **Validate** against the encoding's structural rules.
6. **Lower.** Each hole expression compiles to an anonymous binding of
   the enclosing program, or the wire itself when the hole names one.
   The tile compiles to one `tile_render` node whose wire inputs are
   the hole values in skeleton order and whose constant is the
   skeleton, each `Hole` carrying its encoding, position, declared
   type, format, and raw flag. A projection body compiles to a child
   program keyed by its lexical position, exactly as a `for` body does,
   with one `IterationExtern` per element and one binding per hole in
   the body; the `Repeat` instruction records the body program's identity. One program
   per position, however many tuples flow.

Tiles declared inside a `for` body compile inside that body's program.
A tile declared inside a module body inlines with the call under the
module prefix ([Module System](module_system.md) §7).

Lowering types every hole and every projection element from the wire
it reads, so a tile is lowered once those wires are assembled
(`TileOrder`, `polydat-core/src/dsl/tile_lower.rs`): where it stands
when it reads nothing declared after it, and otherwise after the last
statement that declares a name it reads. A tile that reads another
tile waits for that one. Tiles that read each other in a cycle, or a
tile and a binding, never reach lowering: the scope's statements are
checked for a cycle first (`forward_reads`,
`polydat-core/src/dsl/compile.rs`), which refuses one as it refuses a
cycle of bindings (§5.5).

A projection body compiles under the settings of the enclosing program,
as a `for` body does: its source directory and library paths, its
strict flag, its pragmas, and the modules it has resolved
(`polydat-core/src/dsl/tile_lower.rs`). It is compiled once, with the
enclosing program, so a bad reference in a projection body is a compile
error of that program rather than a failure when the tile renders.

A tile is not a pragma scope ([polydat_grammar.md
§14.1](polydat_grammar.md#sec-pragma-scoping)). Its body declares no
pragmas, and its holes and projection bodies compile under the pragmas
of the scope the tile is written in, as the statements of a `for` body
do: a tile in a program under the program's, a tile in a `for` body
under the body's, and a tile in a module body under the module's own,
whatever the host that calls the module declares. Under
`strict_values`, a constant that fails a port's constraint in a hole or
a projection body fails the build, and a constrained port there fed by
any other source gets a runtime guard
([graph_compiler.md §2.3](graph_compiler.md#sec-strict-wires)).

## 7. Runtime

### 7.1 The render program

A tile renders by walking its skeleton once, with the same walk on all
four engines. `Copy` appends an interned static run; `Hole` encodes the hole's
value, a borrowed view of the wire, straight into the output; `Branch`
reads its condition's truth and selects a body; `Repeat` takes its
tuples, binds each tuple into a kernel over the body program that the
rendering state keeps, and renders the body per tuple with the
separator between.

The hole values are the render node's inputs: the compiler binds each
hole expression as a binding of the enclosing program (or uses the wire
itself when the hole names one) and passes the values to one
`tile_render`, whose skeleton records each hole's encoding. The renderer
encodes at the hole, from a borrowed view of the value, into whatever
sink the engine provides, so on all four engines a hole costs one encode
and one copy, and no spec is parsed at render time.

**Memoized tuples.** A projection whose comprehension reads nothing
from outside itself has the same tuples every render. The lowering
gives everything a comprehension can read from the enclosing program a
render input: each clause whose source is an expression over the scope
or a placeholder of a wire is a generator, and each wire a composed
name reads is a scope read; a predicate's placeholders name only the
comprehension's own elements (§5.4), and a placeholder that names
nothing in the scope reads `None` every render. So a projection with no
generator clause and no scope read, whatever its text holds (a
predicate, an order, quoted strings), has its tuples evaluated once,
when the `TileProgram` is constructed, and reused. Any other projection
evaluates its tuples at render time with the evaluator the `for`
runtime opens a traversal with. Each generator clause is, in the
`TileProgram`, a reference to the render input that carries its value,
and a render evaluates the comprehension in a scope that holds this
render's values under those names, so a generator's value yields its
elements as any wire a source names does; each scope read is in that
scope under the wire's own name (`ScopeRead`), as a `for` holds the
wires it captures when it opens. The skeleton names a generator clause
by its position in the comprehension, its ordinal among the clauses
counted depth first in the order they are written (`GeneratorRef`),
not by the element it binds, which the arms of a union share.
That evaluator takes only a validated comprehension
(comprehension_forms.md §9.6), and the skeleton carries the
projection's comprehension serialized, so the `TileProgram` validates
it, with its generator clauses as references, when it reads the
skeleton.

**Bodies.** Every projection body renders in a kernel of its own over
the body's program, kept by the rendering state in the render step's
own scratch ([Compiled By-Reference Slots](compiled_handles.md) §3), so
no body kernel belongs to a thread or is shared between states. A body
is a `BodySource`, the carrier a `for` body uses, and the compiler
hands the whole set to the render node inside the `Arc<TileProgram>`
rather than as source text; each body's program per engine is built
the first time a render on that engine asks for it
(`BodySource::program_on`). The interpreter's is built when the
`TileProgram` is constructed, since the tuples are memoized there, and
it is the body's one fold: a program built later for a compiled engine
takes the values of the body's compile-constant steps from the body's
fold record and runs none of them, so a compile-constant side channel
in a projection body fires once ([engines.md](engines.md) §3.1). The
comprehension and the static runs are parsed and interned once, at that
construction. The body's inputs (the tuple elements and the cascade) and
its holes are resolved to indices on the first tuple and kept, so a
tuple is bound and read with no name lookup. One body kernel per body
program and engine is kept per rendering state and reused across its
renders; two renders never share dispense state. The body's program is a
template, built without initialization. When the body declares a
`const`, the body kernel is initialized at each element binding, after
the tuple's values are written, so the const is evaluated once per
element from that element's values, and a const whose expression fails
fails the render, naming the const.

**Number writers.** An integer hole with no format writes its digits
straight into the sink, and a float hole with no format or under a `.N`
precision writes through the crate's float writer, producing the same
bytes on all four engines. The float writer must be byte-identical to
Rust's `Debug` form and to `format!("{:.N}")` for every value, because a
tile's bytes are specified to be identical across engines; a
shortest-representation writer that does not guarantee that identity is
not acceptable. Other formats use the general formatting path.

**Lifetime.** The compiler builds one `TileProgram` per tile in the
source and hands the render node the `Arc`, so every kernel compiled
from that program shares the one tile program and its one set of
bodies. Tile programs are not shared through a process-wide table keyed
by the skeleton's bytes: two identical tiles in different programs have
separate tile programs, and each program's bodies are compiled under
that program's own settings. The render node and every compiled render
step built from it hold a count of the `Arc`, so the tile program, the
body programs it built for each engine and their native code live
exactly as long as the program and the kernels, forks and children
that run it, and are released with the last of them
(`tests/jit_code_release.rs`).

**Skeletons loaded from text.** A host that holds a skeleton as text
(`TileSpec::to_json`) rebuilds the tile program from it, and each
projection body compiles from the source the skeleton carries, under
the default settings. A skeleton loaded for a kernel
(`TileProgram::from_json_for`) belongs to that kernel's tree, as an
inline tile's bodies do: its bodies' nodes reach the host resources
through the kernel's resource scope, and every program built for them
is recorded on the kernel's compile ledger. A skeleton loaded
standalone (`TileProgram::from_json`) is a tree of its own, with a
fresh resource scope and a fresh ledger that its bodies share.

### 7.2 Tiers

The tiers differ only in how the hole values arrive and where the
result goes, per [Compiled By-Reference Slots](compiled_handles.md):

- **P1.** `tile_render` walks the skeleton as an ordinary node on
  `Value`s, encoding each hole from a view of its value. The document
  is built in a `String` and surfaced as a `Str`, since a P1 value owns
  its bytes. A projection's body runs on the interpreter too — the
  engine of the kernel rendering — in a kernel the rendering state
  keeps in the node's own scratch.
- **P2, and beside native segments in a hybrid kernel.** The render
  node runs its own closure over the slots
  (`compiled_slot = tile_render_compiled`): each hole is read as a
  borrowed view through its pair, a string or byte string as its
  bytes and a JSON or extension value as the `Value` the pair names;
  a wire with no such view, a vector or a 128-bit value, is decoded
  into the value its type names;
  and the rendered document is written straight into the step's own
  string scratch, with no intermediate `String`; the step publishes
  the pair and a downstream adapter or `emit_row` reads it there. The
  body kernels of a projection live in the same step's scratch. The
  render node accepts a `None` input and writes `null` for it. Its
  closure reads slot bits, which do not say that a slot is `None`, so
  when a hole's wire is `None` the step renders through the node's
  typed evaluation, as the interpreter does, and otherwise through the
  closure ([engines.md](engines.md) §3.3).
- **P3.** Native code calls the same closure in place
  ([Compiled By-Reference Slots](compiled_handles.md) §6): the render
  node joins the segment or the cone its holes are computed in, its
  inputs gathered from their slots into the native frame, and it
  writes into the same entry of the state's scratch it would as a
  closure step, so the hole values never leave native code before
  they are encoded.
- **Projections on the compiled engines.** A body renders on the engine
  of the kernel rendering it, the way a `for` body runs on the engine of
  the kernel that opened it, and its program for that engine is built
  the first time a render asks for it. `compiled_slot` is told the
  engine it is building a kit for, and `tile_render_compiled` captures
  that engine in the closure, which serves both the closure tier and a
  hybrid kernel's closure steps. The bodies render in the body kernels
  the rendering state keeps, so a body's own native code runs inside the
  render. A body that an engine refuses renders on the interpreter, and
  the refusal is reported once.

Rendering changes what a tile costs on an engine, never what the engine
accepts. A tile whose hole is a vector-typed wire, or whose projection
body holds a node with no closure form, follows that node's ordinary
rules on that engine: the node keeps the tier it would have kept
anywhere else in the program, and the tile is not what decides it.

The render path is measured by the tile ladder, in the
[performance guide](../guides/performance.md).

### 7.3 Cost

Rendering a tile costs the bytes it copies, the holes it encodes, and,
for each projection, the tuple count times its body's cost. Skeleton
depth does not appear in that sum. A one-hole document with a
thousand-byte static arm renders in one copy and one encode.

The skeleton is walked, not compiled to straight-line code per tile (a
`memcpy` per static run and a typed encoder call per hole). Without
allocations the walk costs about ten nanoseconds per instruction, and
render time is dominated by the encoders, so generated code would not
reduce it materially.

## 8. Axioms

- **L1, Purity.** A tile's bytes are a pure function of its hole wires.
  Same coordinate, same bytes, on every host and on all four engines
  (for a program pure native accepts; see §1). Follows
  from D1 in the runtime model applied to the tile node.
- **L2, Static invariance.** The skeleton and every interned static range
  are fixed at compile time. No render re-serializes structure.
- **L3, Cost.** Render cost is linear in output bytes plus hole count plus
  projection tuples, independent of skeleton depth.
- **L4, Encoding soundness.** A `json` tile whose holes carry values of
  their compile-time types renders valid JSON. A `csv` tile renders a
  valid record. Guaranteed by compile-time validation plus per-type
  encoders.
- **L5, Form equivalence.** A textual `json` tile and the structural
  template it parses to compile to the same skeleton and render the same
  bytes.
- **L6, Type determinism.** Every hole's encoder is fixed at compile
  time from its declared, wire, or contextual type. No render inspects a
  value's runtime variant to choose an encoding.

## 9. Boundaries

Not in scope:

- binary encodings such as protobuf and Avro, which need length-prefix
  and back-patch instructions in the skeleton; the instruction set is
  designed to grow those without changing the grammar;
- parsing rendered output back into values;
- unbounded projections;
- recursion or user-defined template functions; splicing is the only
  composition, and it is static;
- YAML as an output encoding; YAML is supported as a carrier of
  structural templates, which is the same as JSON once loaded.

A tile is not a general templating language. Its expressions are
Polydat expressions, its loops are comprehensions, and its structure is
fixed.

## 10. Worked example

The toy test definition's load statement as a tile, with a JSON document
per reading written in the structural form as it would sit in a
workload file, and its textual twin. The textual form is an abridged
twin of the definition
([`examples/toy_test_definition.polydat`](../../examples/toy_test_definition.polydat);
the file adds `kind` and `flagged` holes and writes its string holes
bare, quoted by their wire type):

```json
{
  "meta": { "schema": 3, "source": "polydat", "units": { "temp": "C", "rh": "%" } },
  "tenant": "${tenant_id}",
  "device": "${device_id}",
  "ts": "${ts}",
  "reading": { "temp": "${temp_c | .2}", "rh": "${humidity | .1}", "status": "${status}" },
  "samples": [ "@for s in 0..4", { "n": "${s}", "temp": "${temp_c + s | .2}" } ]
}
```

```text
tile doc : json := {
    "meta": { "schema": 3, "source": "polydat", "units": { "temp": "C", "rh": "%" } },
    "tenant": ${tenant_id},
    "device": "${device_id}",
    "ts": ${ts},
    "reading": { "temp": ${temp_c | .2}, "rh": ${humidity | .1}, "status": "${status}" },
    "samples": [ @for s in 0..4 { { "n": ${s}, "temp": ${temp_c + s | .2} } } ]
}

tile load := <<<
INSERT INTO ${keyspace}.${table} (tenant_id, device_id, ts, doc)
VALUES (${tenant_id}, '${device_id}', ${ts}, '${doc!}')
>>>
```

In the structural form, `"${tenant_id}"` and `"${ts}"` are value holes
and render bare because their wires are `u64`; `"${device_id}"` and
`"${status}"` render quoted because their wires are `Str`; the `meta`
arm is one static range. `doc`'s skeleton is eleven instructions with a
`Repeat` for `samples`. `load` splices nothing at compile time because
`doc` is dynamic; the raw hole copies `doc`'s rendered bytes into
`load`'s own entry. Rendering both per coordinate is two memcpy sequences,
a handful of integer and float encodes, and a four-tuple loop.
