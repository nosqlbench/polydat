// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Surface tests for parent-gated subcontext construction
//! (subcontext_construction.md). Verifies the typed builder
//! / spawn / release path coexists with the existing kernel API
//! and enforces the named-child registry contract.

use std::sync::Arc;

use crate::ast::PortType;
use crate::dsl::compile::compile_interpreter;

use super::builder::SubcontextBuilder;
use super::error::{ContractViolation, SourceContext};
use super::kernel::{RootMarker, ScopeKernel, wrap_root_kernel};
use super::module::{BodyFragment, ScopeModule};
use super::name::ChildName;
use super::pull::{NamedPullConsumer, PullConsumer};
use super::spec::{ExportSpec, ImportSpec};
use crate::ast::Value;
use crate::dsl::CompileOptions;
use crate::kernel::Kernel;
use crate::kernel::interp::Lookup as _;

/// A name as a scope resolves it in `kernel`, whatever its engine.
fn lookup(kernel: &dyn Kernel, name: &str) -> Option<Value> {
    crate::kernel::interp::KernelLookup::new(kernel).lookup(name)
}

/// Build a parent kernel with a couple of exports for tests to
/// import against. `dataset` is a final-folded string; `cycle`
/// is the standard coordinate input.
fn parent_kernel() -> Arc<ScopeKernel<RootMarker>> {
    let kernel = compile_interpreter(
        "input cycle: u64\n\
         const dataset := \"sift1m\"\n\
         seed := hash(cycle)\n",
        &CompileOptions::default(),
    )
    .expect("parent kernel compile");
    wrap_root_kernel(Box::new(kernel), "test-root")
}

#[test]
fn subcontext_builder_yields_typed_builder() {
    let parent = parent_kernel();
    // Type witness: `subcontext_builder` returns
    // `SubcontextBuilder<RootMarker>` from
    // `Arc<ScopeKernel<RootMarker>>`.
    let _b: SubcontextBuilder<RootMarker> = parent.subcontext_builder();
}

#[test]
fn finalize_compiles_simple_polydat_source_block() {
    let parent = parent_kernel();
    let mut b = parent.subcontext_builder();
    b.context(SourceContext::new("simple-polydat-source"));
    b.body(BodyFragment::PolydatSource(
        "input cycle: u64\nx := 5\n".to_string(),
    ));
    let module = b.finalize().expect("finalize should succeed");
    assert!(module.program().output_names().contains(&"x"));
    assert_eq!(module.context().label, "simple-polydat-source");
}

/// A subscope is a program of the parent's tree: its compile records
/// in the parent's ledger, and the module's program carries that
/// ledger.
#[test]
fn finalize_charges_the_subscope_compile_to_the_parents_ledger() {
    let parent = parent_kernel();
    let ledger = parent.lock_inner().ledger().clone();
    let before = ledger.programs();
    let mut b = parent.subcontext_builder();
    b.context(SourceContext::new("charged"));
    b.body(BodyFragment::PolydatSource(
        "input cycle: u64\nx := 5\n".to_string(),
    ));
    let module = b.finalize().expect("finalize should succeed");
    assert!(Arc::ptr_eq(module.program().ledger(), &ledger));
    assert!(
        ledger.programs() > before,
        "the subscope compile was not recorded"
    );
}

#[test]
fn finalize_compiles_a_caller_native_expr_stub() {
    // End to end: a binding built in Rust becomes a real
    // kernel output, and the ONLY string anywhere is the predicate
    // *text* — parsed once, at the boundary. Nothing re-renders the
    // binding back to source to re-parse it; that is the whole contrast
    // with the `BodyFragment::PolydatSource` path in the test above.
    use crate::dsl::stub::ExprStub;

    // A parent kernel + its subcontext builder are the standard
    // construction harness (subcontext_construction.md): matter is submitted to `b`, and
    // `finalize()` compiles it as a child against the parent.
    let parent = parent_kernel();
    let mut b = parent.subcontext_builder();
    b.context(SourceContext::new("stub"));

    // Build the stub entirely in Rust:
    //   parse("5 > 3")     the single boundary parse of author text;
    //                      from here on we hold an AST, never a string.
    //   returning::<u64>() binds the return type AT THE CALL SITE via
    //                      the `Wire` trait — the Rust `u64` *is* the
    //                      polydat `U64` — wrapping the expression in the
    //                      `as u64` cast (a no-op here, since a
    //                      comparison already yields U64 truthiness).
    //   volatile()         re-evaluate on every pull (a predicate's
    //                      per-trigger semantics).
    //   into_statement()   the `volatile __pred := (5 > 3) as u64`
    //                      binding, as a typed AST `Statement`.
    let stub_stmt = ExprStub::parse("__pred", "5 > 3")
        .expect("the predicate parses")
        .returning::<u64>()
        .volatile()
        .into_statement();

    // Submit it as GRAMMAR-SAFE matter — `Statements`, not
    // `PolydatSource(String)`. The builder consumes the AST directly,
    // with no lex/parse round-trip; an ungrammatical fragment is
    // impossible to express on this path.
    b.body(BodyFragment::Statements(vec![stub_stmt]));

    // Finalize compiles the matter against the parent and yields the
    // child module. The assertion's load-bearing claim: the stub's name
    // surfaced as a genuine kernel output — i.e. it became a real
    // binding the engine can pull, not just inert text.
    let module = b.finalize().expect("the grammar-safe stub compiles");
    assert!(
        module.program().output_names().contains(&"__pred"),
        "the stub's binding must surface as a kernel output",
    );
}

#[test]
fn finalize_rejects_unbound_import() {
    let parent = parent_kernel();
    let mut b = parent.subcontext_builder();
    b.context(SourceContext::new("unbound-import"));
    // Body references `foo` which is not declared anywhere —
    // neither as a local binding nor as a declared import. The
    // Polydat compiler surfaces this as a wiring / resolution error,
    // which the builder wraps as `ContractViolation::Compile`.
    b.body(BodyFragment::PolydatSource(
        "input cycle: u64\nout := mul(cycle, foo)\n".to_string(),
    ));
    let err = b.finalize().expect_err("should fail to compile");
    match err {
        ContractViolation::Compile(msg) => {
            let msg = msg.to_string();
            // The exact error wording is not load-bearing; the
            // load-bearing property is that an undeclared free
            // identifier surfaces as a `Compile` violation
            // rather than silently producing a kernel that
            // panics at runtime.
            assert!(!msg.is_empty(), "compile error message should not be empty");
        }
        other => panic!("expected Compile, got {other:?}"),
    }
}

#[test]
fn finalize_rejects_import_with_no_matching_parent_name() {
    // Direct test of Rule 1: the import names `nonexistent`,
    // which the parent doesn't export. The name-presence check
    // fires before compilation.
    let parent = parent_kernel();
    let mut b = parent.subcontext_builder();
    b.context(SourceContext::new("rule1-direct"));
    b.import(ImportSpec::extern_("nonexistent", PortType::U64));
    b.body(BodyFragment::PolydatSource(
        "input cycle: u64\nx := 5\n".to_string(),
    ));
    let err = b.finalize().expect_err("should reject");
    match err {
        ContractViolation::UnboundImport { import, .. } => {
            assert_eq!(import, "nonexistent");
        }
        other => panic!("expected UnboundImport, got {other:?}"),
    }
}

#[test]
fn spawn_records_named_child() {
    let parent = parent_kernel();
    let mut b = parent.clone().subcontext_builder();
    b.context(SourceContext::for_phase("p1"));
    b.body(BodyFragment::PolydatSource(
        "input cycle: u64\ny := mul(cycle, 2)\n".to_string(),
    ));
    let module: ScopeModule<_> = b.finalize().expect("finalize");

    let name = ChildName::phase("p1");
    let _child = parent
        .spawn(name.clone(), module)
        .expect("spawn should succeed");

    assert!(
        parent.has_child(&name),
        "parent registry should record `p1`"
    );
}

#[test]
fn duplicate_spawn_errors() {
    let parent = parent_kernel();

    let module1 = {
        let mut b = parent.clone().subcontext_builder();
        b.context(SourceContext::for_phase("dup"));
        b.body(BodyFragment::PolydatSource(
            "input cycle: u64\na := 1\n".to_string(),
        ));
        b.finalize().expect("first finalize")
    };
    let module2 = {
        let mut b = parent.clone().subcontext_builder();
        b.context(SourceContext::for_phase("dup-again"));
        b.body(BodyFragment::PolydatSource(
            "input cycle: u64\nb := 2\n".to_string(),
        ));
        b.finalize().expect("second finalize")
    };

    let name = ChildName::phase("dup");
    parent.spawn(name.clone(), module1).expect("first spawn");
    let err = parent
        .spawn(name.clone(), module2)
        .expect_err("second spawn should fail");
    match err {
        ContractViolation::DuplicateChild {
            name: collided,
            prior_site,
            this_site,
        } => {
            assert_eq!(collided, name);
            assert_eq!(prior_site.label, "phase:dup");
            assert_eq!(this_site.label, "phase:dup-again");
        }
        other => panic!("expected DuplicateChild, got {other:?}"),
    }
}

#[test]
fn release_child_allows_respawn() {
    let parent = parent_kernel();

    let module1 = {
        let mut b = parent.clone().subcontext_builder();
        b.context(SourceContext::for_phase("rel"));
        b.body(BodyFragment::PolydatSource(
            "input cycle: u64\na := 1\n".to_string(),
        ));
        b.finalize().expect("first finalize")
    };
    let module2 = {
        let mut b = parent.clone().subcontext_builder();
        b.context(SourceContext::for_phase("rel-again"));
        b.body(BodyFragment::PolydatSource(
            "input cycle: u64\na := 1\n".to_string(),
        ));
        b.finalize().expect("second finalize")
    };

    let name = ChildName::phase("rel");
    parent.spawn(name.clone(), module1).expect("first spawn");
    parent.release_child(&name);
    assert!(!parent.has_child(&name));
    parent
        .spawn(name.clone(), module2)
        .expect("respawn after release should succeed");
    assert!(parent.has_child(&name));
}

#[test]
fn register_pull_persists_into_artifact() {
    let parent = parent_kernel();
    let mut b = parent.clone().subcontext_builder();
    b.context(SourceContext::for_phase("with-pulls"));

    let consumer: Arc<dyn PullConsumer> = Arc::new(NamedPullConsumer::new(
        "validation",
        ["seed".to_string(), "dataset".to_string()],
    ));
    b.register_pull(consumer);
    b.body(BodyFragment::PolydatSource(
        "input cycle: u64\nz := mul(cycle, 3)\n".to_string(),
    ));

    let module = b.finalize().expect("finalize");
    assert_eq!(module.consumers().len(), 1);
    assert_eq!(module.consumers()[0].label(), "validation");
    assert_eq!(
        module.consumers()[0].names(),
        &["seed".to_string(), "dataset".to_string()]
    );

    // The spawned kernel exposes the consumers — mirrors
    // `ScopeFixture::seal()` semantics: the activity-side
    // adapter pulls them off the spawned kernel at seal time.
    let name = ChildName::phase("with-pulls");
    let child = parent.spawn(name, module).expect("spawn");
    let consumers = child.consumers();
    assert_eq!(consumers.len(), 1);
    assert_eq!(
        consumers[0].names(),
        &["seed".to_string(), "dataset".to_string()]
    );
}

#[test]
fn body_fragment_statements_compile_to_program() {
    use crate::dsl::lexer;
    use crate::dsl::parser;

    let parent = parent_kernel();

    // Parse a snippet to obtain `Vec<Statement>` directly, then
    // submit via BodyFragment::Statements, the path synthesisers
    // use.
    let src = "input cycle: u64\nq := add(cycle, 7)\n";
    let tokens = lexer::lex(src).expect("lex");
    let file = parser::parse(tokens).expect("parse");

    let mut b = parent.subcontext_builder();
    b.context(SourceContext::new("statements-fragment"));
    b.body(BodyFragment::Statements(file.statements));

    let module = b.finalize().expect("finalize");
    assert!(module.program().output_names().contains(&"q"));
}

// ---------------------------------------------------------------------------
// Rule 2 (write-through rewrite for shared parent exports).
// ---------------------------------------------------------------------------

/// Build a parent kernel with a `shared <name> := <init>` export.
fn parent_with_shared_u64(name: &str, init: u64) -> Arc<ScopeKernel<RootMarker>> {
    let src = format!(
        "input cycle: u64\n\
         shared {name} := {init}\n",
    );
    let kernel =
        compile_interpreter(&src, &CompileOptions::default()).expect("parent kernel compile");
    wrap_root_kernel(Box::new(kernel), "test-root-shared")
}

#[test]
fn parent_shared_export_collision_rewrites_to_cell_write() {
    // Setup: parent has `shared X := 0`. Child body says
    // `X := 42`. The Rule 2 rewrite should:
    //   1. NOT raise FinalShadow (or any other violation).
    //   2. Record a write-through binding on the artifact.
    //   3. After spawn + commit_write_throughs, the parent's
    //      cell carries `42`.
    let parent = parent_with_shared_u64("X", 0);

    let mut b = parent.clone().subcontext_builder();
    b.context(SourceContext::for_phase("rule2-rewrite"));
    b.export(ExportSpec::shared("X", crate::ast::PortType::U64));
    b.body(BodyFragment::PolydatSource(
        "input cycle: u64\nX := 42\n".to_string(),
    ));

    let module = b.finalize().expect("finalize should succeed under Rule 2");
    let wts = module.write_throughs();
    assert_eq!(wts.len(), 1, "expected one write-through binding");
    assert_eq!(wts[0].export_name, "X");
    assert_eq!(wts[0].source_output, "__write_X");
    // The synthetic output is in the program.
    assert!(module.program().output_names().contains(&"__write_X"));
    // The export name surfaced as an input slot (so spawn's
    // materialize_wiring_from_outer can attach the parent's cell).
    assert!(module.program().find_input("X").is_some());

    // Spawn and commit. After commit, the parent should see X = 42.
    let name = ChildName::phase("rule2-rewrite");
    let child = parent.spawn(name, module).expect("spawn");
    assert_eq!(child.write_throughs().len(), 1);

    // Pre-commit: parent's cell still carries the literal init.
    assert_eq!(parent.lock_inner().input_value("X"), Some(Value::U64(0)));

    child
        .commit_write_throughs()
        .expect("type-stable write-through");

    // Post-commit: the parent's `X` reads through the shared cell
    // (cell-aware) and surfaces `42`.
    assert_eq!(parent.lock_inner().input_value("X"), Some(Value::U64(42)));
}

#[test]
fn parent_shared_export_collision_propagates_through_siblings() {
    // Two children spawned under the same parent: one writes
    // via the rewrite, the other reads via standard import. The
    // reader should see the writer's value.
    let parent = parent_with_shared_u64("flag", 0);

    let writer_module = {
        let mut b = parent.clone().subcontext_builder();
        b.context(SourceContext::for_phase("writer"));
        b.export(ExportSpec::shared("flag", crate::ast::PortType::U64));
        b.body(BodyFragment::PolydatSource(
            "input cycle: u64\nflag := 7\n".to_string(),
        ));
        b.finalize().expect("writer finalize")
    };
    let reader_module = {
        let mut b = parent.clone().subcontext_builder();
        b.context(SourceContext::for_phase("reader"));
        // Standard import — the reader expects parent to expose
        // `flag` as a shared cell-bound value.
        b.import(ImportSpec::shared("flag", crate::ast::PortType::U64));
        b.body(BodyFragment::PolydatSource(
            "input cycle: u64\nextern flag: u64\nseen := flag\n".to_string(),
        ));
        b.finalize().expect("reader finalize")
    };

    let writer = parent
        .spawn(ChildName::phase("writer"), writer_module)
        .expect("writer spawn");
    let reader = parent
        .spawn(ChildName::phase("reader"), reader_module)
        .expect("reader spawn");

    // Writer fires; cell now carries 7. Reader observes it
    // via its own cell-bound input slot.
    writer
        .commit_write_throughs()
        .expect("type-stable write-through");

    // Reader's `flag` slot is bound to the same cell; pulling
    // `seen` resolves to the cell value.
    let seen = {
        let mut inner = reader.lock_inner();
        inner.pull("seen")
    };
    assert_eq!(
        seen,
        Value::U64(7),
        "reader should observe writer's write through the shared cell"
    );
}

/// Verifies the workload's exact regex pattern against
/// realistic CQL `DESCRIBE KEYSPACE system_views` text shapes.
///
/// CQL describe output for a keyspace has the form:
///
/// ```text
/// CREATE TABLE system_views.sai_column_indexes (
///     keyspace_name text,
///     ...
/// );
/// ```
///
/// or for virtual tables:
///
/// ```text
/// CREATE VIRTUAL TABLE system_views.indexes (
///     ...
/// );
/// ```
///
/// The workload's regex is:
///   `(?im)^\s*(VIRTUAL\s+)?TABLE\s+system_views\.<name>\s*\(`
///
/// This anchors at start-of-line with optional whitespace, then
/// optional `VIRTUAL `, then `TABLE`. It does NOT account for
/// the leading `CREATE\s+` that CQL's describe emits — so the
/// match silently fails against actual server output.
#[test]
fn workload_regex_does_not_match_actual_describe_keyspace_output() {
    use regex::Regex;

    let workload_pattern = r"(?im)^\s*(VIRTUAL\s+)?TABLE\s+system_views\.sai_column_indexes\s*\(";
    let re = Regex::new(workload_pattern).expect("regex compiles");

    // Realistic CQL output for a Cassandra cluster that DOES
    // have system_views.sai_column_indexes (post-5.0).
    let realistic_describe = "\
CREATE KEYSPACE system_views WITH replication = {'class': 'LocalStrategy'};

CREATE TABLE system_views.sai_column_indexes (
    keyspace_name text,
    table_name text,
    index_name text,
    column_name text,
    PRIMARY KEY ((keyspace_name), table_name, index_name)
);

CREATE VIRTUAL TABLE system_views.indexes (
    keyspace_name text,
    table_name text,
    index_name text,
    PRIMARY KEY ((keyspace_name), table_name, index_name)
);
";

    // The workload regex MISSES — it anchors at start-of-line
    // expecting `TABLE` (with optional VIRTUAL prefix), but the
    // actual emission is `CREATE TABLE` / `CREATE VIRTUAL TABLE`.
    assert!(
        !re.is_match(realistic_describe),
        "the workload regex was expected to MISS this realistic CQL describe \
         output (because it lacks the `CREATE\\s+` prefix); if this assertion \
         starts failing, the regex was fixed and this test should be inverted"
    );

    // A pattern that DOES match — the fix the workload needs.
    let fixed_pattern =
        r"(?im)^\s*(?:CREATE\s+)?(?:VIRTUAL\s+)?TABLE\s+system_views\.sai_column_indexes\s*\(";
    let fixed = Regex::new(fixed_pattern).expect("fixed regex compiles");
    assert!(
        fixed.is_match(realistic_describe),
        "the corrected regex (allowing optional `CREATE\\s+`) should match"
    );
}

/// CQL `DESCRIBE KEYSPACE <name>` returns multiple rows (one
/// per object — the keyspace itself, plus each table, view,
/// index, function, etc). Each row has columns like
/// `keyspace_name`, `type`, `name`, `create_statement`. So the
/// body shape is `Array([Object{...}, Object{...}, ...])` —
/// multi-row, multi-column.
///
/// The workload's `exactly_one_value(body)` requires a 1×1
/// unary shape. On a real describe-keyspace body it would
/// PANIC with a structural-shape diagnostic — not silently
/// produce `Bool(false)` cells. So if the workload error log
/// shows `Bool(false), Bool(false)` (cells at init) rather
/// than an `exactly_one_value` panic, EITHER the result-
/// binding kernel never evaluated for some reason, OR the
/// CQL adapter folded the multi-row response into a
/// non-rowset (empty? error?) and exactly_one_value silently
/// degraded.
///
/// Either way, the path the workload is taking with
/// `exactly_one_value(body)` over a `DESCRIBE KEYSPACE` body
/// is fragile. This test documents the shape expected by
/// `exactly_one_value` — calling code should know that
/// describe-keyspace bodies are multi-row.
#[test]
fn describe_keyspace_body_is_multirow_not_unary() {
    use crate::ast::PolydatNode;
    use crate::library::exactly_one::ExactlyOneValue;

    let multi_row_body = Value::Json(std::sync::Arc::new(serde_json::json!([
        {"keyspace_name": "system_views", "type": "keyspace", "name": "system_views",
         "create_statement": "CREATE KEYSPACE system_views WITH ..."},
        {"keyspace_name": "system_views", "type": "table", "name": "sai_column_indexes",
         "create_statement": "CREATE TABLE system_views.sai_column_indexes (..."},
        {"keyspace_name": "system_views", "type": "table", "name": "indexes",
         "create_statement": "CREATE VIRTUAL TABLE system_views.indexes (..."},
    ])));

    // ExactlyOneValue is a PolyWire node; the macro
    // emits `new(input_type)` taking the runtime port type of the
    // upstream wire. We pass the body's own port type so the node's
    // declared output type matches the test fixture.
    let node = ExactlyOneValue::new(multi_row_body.port_type().expect("a value"));
    let mut out = [Value::None];
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        node.eval(&[multi_row_body], &mut out);
    }));
    assert!(
        result.is_err(),
        "exactly_one_value must reject a 3-row describe-keyspace body — \
         the workload would never see a meaningful schema_text from this shape"
    );
}

/// End-to-end emulation of the workload pattern in
/// `full_cql_vector.yaml`:
///
/// - Workload-root declares `shared has_match := false`.
/// - A detect-phase op-template, built via Source matter,
///   uses a result-binding that names `has_match` — Rule 2
///   detects the parent shared cell and rewrites to a
///   write-through.
/// - A per-fiber instance of the detect op-template is built
///   via Program matter (mirroring
///   `synthesis.rs::create_fiber_builder` which re-instances
///   the op-template kernel from the scope tree's cached
///   program).
/// - The fiber instance commits its write-through. The cell
///   should receive the new value.
/// - A consumer op-template (analog of `await_index`) reads
///   the cell via an `extern has_match: bool` slot. Both the
///   scope-tree-time canonical instance AND the per-fiber
///   instance must see the new value.
///
/// This test must reproduce ANY break in the cell-cascade /
/// write-through pipeline that affects the workload. If it
/// passes, a workload failure of this shape is in the activity
/// layer's orchestration, not in the kernel's subscope
/// construction or write-through commit.
#[test]
fn workload_emulation_shared_cell_through_op_template_chain() {
    // 1. Workload-root carrying the shared cell. Mirror of the
    //    `shared has_sai_column_indexes := false` declaration
    //    in the workload bindings block.
    let workload_canonical = compile_interpreter(
        "input cycle: u64\nshared has_match := false\n",
        &CompileOptions::default(),
    )
    .expect("workload-root compile");

    // 2. Detect-phase op-template program built via Source
    //    matter. The result-binding's LHS `has_match` collides
    //    with the parent shared cell — Rule 2 rewrites the
    //    binding LHS to `__write_has_match` and synthesises
    //    `extern has_match: bool` on the child program.
    //    `cycle == cycle` evaluates to U64(1) (truthy).
    // The result-binding uses `regex_match(<input>, "...")` —
    // matches the workload's
    // `has_sai_column_indexes := log_info(regex_match(...))`
    // shape. regex_match produces Bool, the cell-declared type.
    let detect_matter = super::PolydatMatter::builder()
        .label("detect_op")
        .source("input cycle: u64\n".to_string())
        .result_bindings(
            "has_match := log_info(regex_match(\
             exactly_one_value(body), \"hello\"))\n",
        )
        .build()
        .expect("detect matter");
    let detect_canonical = workload_canonical
        .build_subscope(detect_matter)
        .expect("detect-canonical subscope");

    // 3. Per-fiber main kernel — analog of FiberBuilder's
    //    `main_kernel` field. Built as a subscope of the
    //    workload-canonical using its OWN program (state
    //    fork). Cells propagate via the cascade.
    let fiber_main_matter = super::PolydatMatter::builder()
        .program(workload_canonical.program().clone())
        .build()
        .expect("fiber main matter");
    let fiber_main = workload_canonical
        .build_subscope(fiber_main_matter)
        .expect("fiber main subscope");

    // 4. Per-fiber instance of the detect op-template, built
    //    as a subscope of the FIBER main kernel. Mirrors
    //    create_fiber_builder iterating
    //    `op_template_programs` and binding each under
    //    `fb.main_kernel`. Cell handles flow:
    //        workload_canonical → fiber_main → detect_fiber
    let detect_fiber_matter = super::PolydatMatter::builder()
        .program(detect_canonical.into_program())
        .build()
        .expect("detect fiber matter");
    let mut detect_fiber = detect_fiber_matter
        .build_under(fiber_main.as_ref())
        .expect("detect-fiber subscope");

    // 4. Feed the magic `body` extern with a JSON value whose
    //    leaf string matches the regex. Mirrors what the
    //    activity's ResultDispenser does at end-of-op.
    detect_fiber
        .set_input(
            "body",
            Value::Json(std::sync::Arc::new(
                serde_json::json!([{"col": "hello world"}]),
            )),
        )
        .expect("body slot");

    // 5. Run the detect fiber's per-cycle write-through commit.
    //    Pulls `__write_has_match` (regex_match → Bool(true)),
    //    writes Bool through the cell-bound input slot for
    //    `has_match`. Single-register semantics: the cell IS
    //    the slot's register.
    detect_fiber
        .commit_write_throughs()
        .expect("type-stable write-through");

    // 5. Verify the cell observed the write — root reads via
    //    its own input slot, which is the same Arc<Mutex<…>>
    //    the detect fiber's slot was attached to.
    let root_value = workload_canonical.input_value("has_match");
    match root_value {
        Some(Value::U64(1)) | Some(Value::Bool(true)) => {} // expected
        other => panic!(
            "workload-root should observe the detect fiber's write through \
             the shared cell; got {other:?}",
        ),
    }

    // 6. Consumer op-template (analog of `await_index`). Built
    //    via Source matter; its `extern has_match: bool` slot
    //    receives the cell via cascade.
    let consumer_matter = super::PolydatMatter::builder()
        .label("consumer_op")
        .source("input cycle: u64\nextern has_match: bool\nseen := has_match\n".to_string())
        .build()
        .expect("consumer matter");
    let consumer_canonical = workload_canonical
        .build_subscope(consumer_matter)
        .expect("consumer-canonical subscope");

    // 7. Per-fiber consumer instance — under fiber_main, same
    //    chain as the detect fiber so the cell handle is
    //    shared end-to-end.
    let consumer_fiber_matter = super::PolydatMatter::builder()
        .program(consumer_canonical.into_program())
        .build()
        .expect("consumer fiber matter");
    let mut consumer_fiber = consumer_fiber_matter
        .build_under(fiber_main.as_ref())
        .expect("consumer-fiber subscope");

    // 8. Consumer fiber pulls `seen` (which reads the
    //    cell-bound input). Must observe the detect fiber's
    //    write — proves the cell handle is shared end-to-end
    //    through the canonical/fiber-instance fork.
    let seen = consumer_fiber.pull("seen");
    match seen {
        Value::U64(1) | Value::Bool(true) => {} // expected
        other => panic!(
            "consumer fiber should see the detect fiber's cell write \
             (workload-emulation pattern); got {other:?}",
        ),
    }
}

#[test]
fn shared_bool_literal_init_does_not_leak_false_as_named_input() {
    // The workload `shared has_sai_column_indexes := false`
    // should produce one input slot per LHS and zero stray
    // input slots named `false` / `true`.
    //
    // The inferred-inputs pass (compile.rs) walks every
    // CycleBinding's RHS expression and adds any `Expr::Ident`
    // that isn't itself defined as a binding LHS. Bool
    // literals share the Ident encoding (no `BoolLit` AST
    // variant), so without an explicit filter they leaked as
    // input slots and surfaced in the runtime kernel-input
    // dump as `false=0`. Both with and without an explicit
    // `input cycle: u64` declaration is exercised — the
    // workload-root path takes the inferred branch.
    for src in [
        "input cycle: u64\n\
         shared has_sai_column_indexes := false\n\
         shared has_indexes := false\n",
        "shared has_sai_column_indexes := false\n\
         shared has_indexes := true\n",
    ] {
        let kernel = compile_interpreter(src, &CompileOptions::default()).expect("compile");
        let inputs = kernel.program().input_names();
        assert!(
            !inputs.iter().any(|n| n == "false" || n == "true"),
            "boolean literal leaked as a named input slot; got inputs {inputs:?}"
        );
        assert!(inputs.iter().any(|n| n == "has_sai_column_indexes"));
        assert!(inputs.iter().any(|n| n == "has_indexes"));
    }
}

#[test]
fn log_info_preserves_bool_type_through_result_binding_cell() {
    // The canonical result-binding probe shape:
    //   has_sai_column_indexes := log_info(regex_match(text, "..."))
    //
    // `regex_match` produces Bool; the cell on workload-root is
    // declared Bool. log_* is type-polymorphic at the assembler,
    // so the Bool flows through unchanged and lands in the cell.
    // Were the wire regex_match → log_info type-checked against a
    // declared-Str input, auto_adapter would insert a Bool→Str
    // converter, the cell would receive Str("false"), and
    // downstream `pick` would reject it as non-bool.
    use crate::dsl::CompileOptions;

    let root = compile_interpreter(
        "input cycle: u64\nshared has_match := false\n",
        &CompileOptions::default(),
    )
    .expect("root compile");

    // Phase scope (silent intermediate — body never names has_match).
    let phase_program = compile_interpreter(
        "input cycle: u64\nlocal := cycle\n",
        &CompileOptions::default(),
    )
    .expect("phase compile")
    .program()
    .clone();
    let phase_kernel =
        crate::kernel::PolydatKernel::materialize_subscope(&root, phase_program, &[])
            .expect("binds");

    // Op-template: result-binding wraps regex_match with log_info.
    let opts = CompileOptions::default().context("op-template");
    let body = "input cycle: u64\n".to_string();
    // The body magic-extern is auto-injected by
    // add_result_bindings; exactly_one_value walks its
    // structural shape. The schema_text wire feeds regex_match.
    let result_bindings = "schema_text := exactly_one_value(body)\nhas_match := log_info(regex_match(schema_text, \"hello\"))\n";
    let matter = super::PolydatMatter::builder()
        .label("op-template")
        .source(body)
        .result_bindings(result_bindings)
        .options(opts)
        .build()
        .expect("matter build");
    let kernel = phase_kernel
        .build_subscope(matter)
        .expect("op-template build");

    let mut kernel = kernel;
    // Feed the body magic-extern with a unary JSON value whose
    // leaf string matches the regex. This drives the same data
    // path the live workload's `describe_system_views` op uses.
    kernel
        .set_input(
            "body",
            Value::Json(std::sync::Arc::new(
                serde_json::json!([{"col": "hello world"}]),
            )),
        )
        .expect("body slot");
    kernel
        .commit_write_throughs()
        .expect("type-stable write-through");

    // The cell value must be Bool, not Str — the type the
    // shared declaration uses and the type downstream `pick`
    // selectors require.
    match root.lookup("has_match") {
        Some(Value::Bool(true)) => {} // expected
        other => panic!(
            "expected Bool(true) in cell after regex_match wrapped in log_info, got {other:?}"
        ),
    }
}

#[test]
fn build_kernel_under_parent_full_sees_live_parents_cells() {
    // Exercises the op-template construction path a host drives:
    // a result-binding child built from source under a live
    // parent. The builder's `ParentView` MUST mirror the live
    // parent's cell view, not just its program shape, or Rule 2
    // in finalize sees zero cells and produces zero
    // write-throughs: `commit_write_throughs` would be a no-op,
    // the cell would stay at its init value, and a downstream
    // `pick(...)` would see both selectors `Bool(false)`.
    //
    // With the live cell view, Rule 2 fires, write-throughs are
    // populated, and per-cycle commit fans values back through
    // the cell.
    use crate::dsl::CompileOptions;

    // Workload root with a `shared` cell.
    let root = compile_interpreter(
        "input cycle: u64\nshared has_sai_column_indexes := false\n",
        &CompileOptions::default(),
    )
    .expect("root compile");

    // Phase scope built under root via the typed subscope path
    // — the canonical activity-layer path. Phase body never
    // names the shared wire; the cell rides as transit.
    let phase_program = compile_interpreter(
        "input cycle: u64\nlocal := cycle\n",
        &CompileOptions::default(),
    )
    .expect("phase compile")
    .program()
    .clone();
    let phase_kernel =
        crate::kernel::PolydatKernel::materialize_subscope(&root, phase_program, &[])
            .expect("binds");

    // Op-template kernel built under the phase via the typed
    // subscope-from-source method, with a result-binding source
    // that writes through the shared cell.
    let opts = CompileOptions::default().context("op-template");
    let body = "input cycle: u64\n".to_string();
    // RHS uses a comparison so the value is unambiguously a
    // Bool produced by a node (compile_binding's expression
    // path doesn't recognise bare `true`/`false` literals on
    // the RHS — they're only special-cased in
    // try_fold_shared_init / evaluate_default_expr).
    let result_bindings = "has_sai_column_indexes := cycle == cycle\n";
    let matter = super::PolydatMatter::builder()
        .label("op-template")
        .source(body)
        .result_bindings(result_bindings)
        .options(opts)
        .build()
        .expect("matter build");
    let mut kernel = phase_kernel
        .build_subscope(matter)
        .expect("op-template build");

    // Per-cycle commit propagates the result-binding's value
    // back through the cell. Root observes the write — proves
    // Rule 2 saw the transitively-inherited shared cell at
    // finalize and baked the write-through onto the program.
    kernel
        .commit_write_throughs()
        .expect("type-stable write-through");
    // Polydat comparison ops produce U64(1) for true; the cell-
    // bound input slot snapshots whatever the source pulled.
    // The assertion is "cell observed a non-init write" — the
    // shape (U64 vs Bool) is incidental to this test.
    let observed = root
        .lookup("has_sai_column_indexes")
        .expect("root cell should be set");
    assert!(
        !matches!(observed, Value::Bool(false)),
        "root should observe a write-through (cell still at init): {observed:?}",
    );
}

#[test]
fn shared_cell_cascade_survives_for_iteration_through_silent_intermediates() {
    // Mirrors the workload-of-record structure:
    //   workload-root  shared flag := 0
    //     ↓ (for_iteration)
    //   scenario       (body never names flag)
    //     ↓ (bind_program_under_parent)
    //   for_each       (body never names flag — iter-var only)
    //     ↓ (bind_program_under_parent)
    //   phase op       writes __write_flag → flag
    //
    // Every layer's `materialize_wiring_from_outer` forwards the
    // cell as transit even when no slot exists, so the cell is
    // not lost at a silent intermediate and the leaf phase's slot
    // picks it up via the cascade.
    use crate::kernel::PolydatKernel;
    use std::sync::Arc;

    let root_kernel = compile_interpreter(
        "input cycle: u64\nshared flag := 0\n",
        &CompileOptions::default(),
    )
    .expect("root compile");

    // Scenario: synthesised via for_iteration (the comprehension
    // code path).
    let scenario_canon = compile_interpreter(
        "input cycle: u64\nlocal := cycle\n",
        &CompileOptions::default(),
    )
    .expect("scenario compile");
    let scenario =
        PolydatKernel::for_iteration(&Arc::new(scenario_canon), &root_kernel, &[]).expect("binds");

    // for_each scope: iter-var only.
    let foreach_program = compile_interpreter(
        "input cycle: u64\nextern profile: str\n",
        &CompileOptions::default(),
    )
    .expect("for_each compile")
    .program()
    .clone();
    let mut foreach =
        crate::kernel::PolydatKernel::materialize_subscope(scenario.as_ref(), foreach_program, &[])
            .expect("binds");
    let pidx = foreach
        .program()
        .find_input("profile")
        .expect("profile slot");
    foreach.state().set_input(pidx, Value::Str("p0".into()));

    // Phase op: writes through the shared cell.
    let leaf_program = compile_interpreter(
        "input cycle: u64\n\
         extern flag: u64\n\
         __write_flag := 7\n",
        &CompileOptions::default(),
    )
    .expect("leaf compile")
    .program()
    .clone();
    let mut leaf = crate::kernel::PolydatKernel::materialize_subscope(&foreach, leaf_program, &[])
        .expect("binds");
    leaf.set_write_throughs(vec![crate::kernel::KernelWriteThrough {
        export_name: "flag".to_string(),
        source_output: "__write_flag".to_string(),
    }]);
    leaf.commit_write_throughs()
        .expect("type-stable write-through");

    assert_eq!(
        leaf.input_value("flag"),
        Some(Value::U64(7)),
        "leaf's cell-bound input should reflect its own write through the cell",
    );

    // Sibling readback: a second subscope attached to the same
    // chain should observe the write too. This proves the
    // cell handle (not just the local snapshot) carried the
    // value.
    let reader_program = compile_interpreter(
        "input cycle: u64\nextern flag: u64\nseen := flag\n",
        &CompileOptions::default(),
    )
    .expect("reader compile")
    .program()
    .clone();
    let mut reader =
        crate::kernel::PolydatKernel::materialize_subscope(&foreach, reader_program, &[])
            .expect("binds");
    let seen = reader.pull_ref("seen").clone();
    assert_eq!(
        seen,
        Value::U64(7),
        "sibling reader should observe write through cell"
    );
}

#[test]
fn shared_cell_cascade_survives_legacy_bind_program_under_parent_chain() {
    // Activity-layer integration shape: phase / scenario /
    // for_each kernels are NOT built through the typed
    // `ScopeKernel::spawn` — they go through the
    // `bind_program_under_parent` bridge (`from_program +
    // materialize_wiring_from_outer`). This test asserts the cascade
    // survives that bridge end-to-end.
    //
    // `materialize_wiring_from_outer` owns the typed cell-cascade
    // primitive (`cells_in_scope` walks input slots + transit
    // cells), so it reaches a cell whose name is not re-declared
    // as an output on every intermediate scope, which a walk of
    // outer's `output_names()` alone would miss.
    // Workload root: `shared X := <literal>`.
    let root_kernel = compile_interpreter(
        "input cycle: u64\nshared counter := 0\n",
        &CompileOptions::default(),
    )
    .expect("root compile");

    // Scenario kernel: body never names `counter`. Built via
    // the typed subscope path — exactly how the activity layer
    // builds phase / scenario / for_each kernels.
    let mid_program = compile_interpreter(
        "input cycle: u64\nlocal := cycle\n",
        &CompileOptions::default(),
    )
    .expect("mid compile")
    .program()
    .clone();
    let mid = crate::kernel::PolydatKernel::materialize_subscope(&root_kernel, mid_program, &[])
        .expect("binds");

    // Op-template kernel: body writes to `counter` via the
    // Rule-2-equivalent shape (`extern counter: u64` + write
    // through). The cell cascade must reach this kernel for
    // the write to land.
    let leaf_program = compile_interpreter(
        "input cycle: u64\n\
         extern counter: u64\n\
         __write_counter := 42\n",
        &CompileOptions::default(),
    )
    .expect("leaf compile")
    .program()
    .clone();
    let mut leaf =
        crate::kernel::PolydatKernel::materialize_subscope(&mid, leaf_program, &[]).expect("binds");

    // Verify the leaf's `counter` input slot is wired to
    // root's shared cell — via two layers of
    // `materialize_wiring_from_outer` with mid acting as a transit
    // station for the cell.
    leaf.set_write_throughs(vec![crate::kernel::KernelWriteThrough {
        export_name: "counter".to_string(),
        source_output: "__write_counter".to_string(),
    }]);
    leaf.commit_write_throughs()
        .expect("type-stable write-through");

    assert_eq!(
        root_kernel.lookup("counter"),
        Some(Value::U64(42)),
        "root should observe leaf's write through the transit-cell cascade",
    );
}

#[test]
fn parent_shared_cell_cascades_to_grandchild_through_silent_intermediate() {
    // Three-level chain: root has `shared flag := 0`. The mid
    // scope's body never references `flag` (closure-binding
    // economy — no input slot for it on mid). The leaf scope
    // writes `flag := 9`.
    //
    // Mid's program has no `flag` output, so a cell-attach that
    // iterated the immediate parent's `output_names` would leave
    // leaf's `extern flag` slot without a cell and the Rule 2
    // write-through would never reach root.
    // `parent.shared_cells_in_scope()` walks every input slot with
    // an attached cell, plus the transit cells, exposing root's
    // cell to every descendant regardless of intermediate body
    // content.
    let root = parent_with_shared_u64("flag", 0);

    // Mid scope: body declares no use of `flag`. Spawn it as
    // a child of root.
    let mid_module = {
        let mut b = root.clone().subcontext_builder();
        b.context(SourceContext::for_phase("mid"));
        b.body(BodyFragment::PolydatSource(
            "input cycle: u64\nlocal := cycle\n".to_string(),
        ));
        b.finalize().expect("mid finalize")
    };
    let mid = Arc::new(
        root.spawn(ChildName::phase("mid"), mid_module)
            .expect("mid spawn"),
    );

    // Leaf scope: writes to `flag`. Spawn under mid.
    let leaf_module = {
        let mut b = mid.clone().subcontext_builder();
        b.context(SourceContext::for_phase("leaf"));
        b.export(ExportSpec::shared("flag", crate::ast::PortType::U64));
        b.body(BodyFragment::PolydatSource(
            "input cycle: u64\nflag := 9\n".to_string(),
        ));
        b.finalize()
            .expect("leaf finalize — Rule 2 must see root's cell through mid")
    };
    let leaf = mid
        .spawn(ChildName::phase("leaf"), leaf_module)
        .expect("leaf spawn");

    // Sanity: leaf carries one write-through (the rewrite saw
    // root's cell while looking up exports under mid).
    assert_eq!(
        leaf.write_throughs().len(),
        1,
        "leaf should carry the Rule 2 write-through bound to root's transitive cell"
    );

    // Pre-commit: root's cell still carries the literal init.
    assert_eq!(root.lock_inner().input_value("flag"), Some(Value::U64(0)));

    leaf.commit_write_throughs()
        .expect("type-stable write-through");

    // Post-commit: leaf wrote through the cell handle that
    // ultimately lives at root. Root observes the value.
    assert_eq!(
        root.lock_inner().input_value("flag"),
        Some(Value::U64(9)),
        "root should observe leaf's write through the transitive shared cell"
    );
}

// ---------------------------------------------------------------------------
// Bridge extensions: `bind_program_under_parent` (rebind helper)
// and `CompileOptions` (lib paths / strict / required-output threading).
// ---------------------------------------------------------------------------

#[test]
fn bind_program_under_parent_rebinds_compiled_program() {
    // The rebind helper is the entry point for the
    // `from_program → materialize_wiring_from_outer` pair used by the phase-
    // scope cache-and-rebind path and the OpBuilder's per-op-
    // template instancing loop. Verify it produces a kernel
    // whose `lookup` resolves a parent constant.
    let parent_kernel = compile_interpreter(
        "input cycle: u64\n\
         const n := 7\n",
        &CompileOptions::default(),
    )
    .expect("parent compile");

    // Compile the child program standalone. The rebind helper
    // does NOT compile — it takes a pre-compiled `Arc<PolydatProgram>`.
    let child_kernel = compile_interpreter(
        "input cycle: u64\n\
         extern n: u64\n\
         passthrough := mul(n, 1)\n",
        &CompileOptions::default(),
    )
    .expect("child compile");
    let program = child_kernel.program().clone();

    let mut bound =
        crate::kernel::PolydatKernel::materialize_subscope(&parent_kernel, program, &[])
            .expect("binds");
    // After bind, the child's `n` extern reads through the
    // parent's folded constant. `pull` evaluates the output node.
    let v = bound.pull_ref("passthrough").clone();
    assert_eq!(v.as_u64(), 7);
}

#[test]
fn build_kernel_under_parent_threads_compile_options() {
    // CompileOptions threads `polydat_lib_paths` / `strict` /
    // `required_outputs` / `workload_dir` / `context_label`
    // through the bridge into the builder's compile. Verify the
    // bridge accepts a non-default options struct and produces a
    // working kernel.
    let parent_kernel = compile_interpreter(
        "input cycle: u64\nconst n := 5\n",
        &CompileOptions::default(),
    )
    .expect("parent compile");

    let opts = crate::dsl::CompileOptions::default().context("phase-3-options-test");
    let matter = super::PolydatMatter::builder()
        .label("phase-3-options-test")
        .source("extern n: u64\ndoubled := mul(n, 2)\n")
        .options(opts)
        .build()
        .expect("matter build");
    let mut kernel = parent_kernel
        .build_subscope(matter)
        .expect("bridge with options");

    let v = kernel.pull("doubled");
    assert_eq!(v.as_u64(), 10);
}

#[test]
fn parent_final_export_collision_still_errors() {
    // `const X := ...` on the parent + same-named child binding
    // is an immutable-export violation. Rule 2 routes shared
    // collisions but final collisions remain hard errors.
    let kernel = compile_interpreter(
        "input cycle: u64\n\
         const fixed := 42\n",
        &CompileOptions::default(),
    )
    .expect("parent kernel compile");
    let parent = wrap_root_kernel(Box::new(kernel), "test-root-final");

    let mut b = parent.clone().subcontext_builder();
    b.context(SourceContext::for_phase("final-shadow"));
    b.export(ExportSpec::local("fixed", crate::ast::PortType::U64));
    b.body(BodyFragment::PolydatSource(
        "input cycle: u64\nfixed := 99\n".to_string(),
    ));
    let err = b.finalize().expect_err("final-shadow must error");
    match err {
        ContractViolation::FinalShadow { export, .. } => {
            assert_eq!(export, "fixed");
        }
        other => panic!("expected FinalShadow, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// `add_result_bindings` (the result-wire kernel-driven path,
// subcontext_construction.md §3.2).
// ---------------------------------------------------------------------------

#[test]
fn add_result_bindings_injects_only_referenced_magic_externs() {
    // Closure-binding economy (Rule 5): only the magic
    // externs the source actually references get input slots.
    // Source references `body` only; `count` and `ok` slots
    // should be absent.
    let parent = parent_kernel();
    let mut b = parent.subcontext_builder();
    b.context(SourceContext::new("rb-closure"));
    b.body(BodyFragment::PolydatSource(
        "input cycle: u64\n".to_string(),
    ));
    b.add_result_bindings("started_with_x := regex_match(body, \"^x\")\n")
        .expect("add_result_bindings");
    let module = b.finalize().expect("finalize");
    assert!(
        module.program().find_input("body").is_some(),
        "body input slot should be present"
    );
    assert!(
        module.program().find_input("count").is_none(),
        "count slot should be absent (not referenced)"
    );
    assert!(
        module.program().find_input("ok").is_none(),
        "ok slot should be absent (not referenced)"
    );
    assert!(
        module.program().output_names().contains(&"started_with_x"),
        "result LHS should surface as an output"
    );
}

#[test]
fn add_result_bindings_diagnostic_force_allocates_unreferenced_magic_externs() {
    // Diagnostic opt level relaxes the closure-binding economy:
    // every magic extern (`body` / `count` / `ok`) gets a slot
    // regardless of whether the source references it, so step-
    // debug / cycle-replay can show the operator the values the
    // runtime would otherwise drop. Same source as the
    // closure-economy test above, but `count` and `ok` slots
    // are present.
    let parent = parent_kernel();
    let mut b = parent.subcontext_builder();
    b.context(SourceContext::new("rb-diagnostic"));
    b.with_compile_options(
        crate::dsl::CompileOptions::default().kernel_opt(crate::kernel::KernelOptLevel::Diagnostic),
    );
    b.body(BodyFragment::PolydatSource(
        "input cycle: u64\n".to_string(),
    ));
    b.add_result_bindings("started_with_x := regex_match(body, \"^x\")\n")
        .expect("add_result_bindings");
    let module = b.finalize().expect("finalize");
    assert!(
        module.program().find_input("body").is_some(),
        "body slot present (referenced)"
    );
    assert!(
        module.program().find_input("count").is_some(),
        "count slot present under Diagnostic (force-allocated)"
    );
    assert!(
        module.program().find_input("ok").is_some(),
        "ok slot present under Diagnostic (force-allocated)"
    );
}

#[test]
fn add_result_bindings_rule2_writethrough_to_parent_shared() {
    // The result-binding write-through case: workload-root has
    // `shared X := false`; result-bindings declare
    // `X := regex_match(body, "...")`. Rule 2 should rewrite
    // the binding into a write-through that propagates to the
    // parent's shared cell.
    let parent_src = "\
        input cycle: u64\n\
        shared count_seen := 0\n\
    ";
    let parent_kernel =
        compile_interpreter(parent_src, &CompileOptions::default()).expect("parent compile");
    let parent = wrap_root_kernel(Box::new(parent_kernel), "rb-rule2-root");

    let mut b = parent.clone().subcontext_builder();
    b.context(SourceContext::new("rb-rule2"));
    b.body(BodyFragment::PolydatSource(
        "input cycle: u64\n".to_string(),
    ));
    // Use a numeric expression on a magic extern so the test
    // exercises both the closure-binding economy AND Rule 2.
    // RHS uses `count` which the magic-extern injector adds as
    // an extern slot; LHS `count_seen` collides with the parent
    // shared cell so Rule 2 rewrites the binding.
    b.add_result_bindings("count_seen := count\n")
        .expect("add_result_bindings");
    let module = b.finalize().expect("finalize");

    let wts = module.write_throughs();
    assert_eq!(wts.len(), 1, "expected one write-through binding");
    assert_eq!(wts[0].export_name, "count_seen");
    assert_eq!(wts[0].source_output, "__write_count_seen");
    assert!(
        module.program().find_input("count_seen").is_some(),
        "count_seen input slot should be present (cell-bound)"
    );
    assert!(
        module.program().find_input("count").is_some(),
        "count magic-extern slot should be present (referenced)"
    );
}

#[test]
fn add_result_bindings_rejects_reassignment_of_magic_wire() {
    // `body` / `count` / `ok` are runtime-injected wires
    // (subcontext_construction.md §3.2). Assigning to them in result-bindings is a
    // hard error.
    let parent = parent_kernel();
    let mut b = parent.subcontext_builder();
    b.context(SourceContext::new("rb-reassign"));
    b.body(BodyFragment::PolydatSource(
        "input cycle: u64\n".to_string(),
    ));
    let err = match b.add_result_bindings("body := \"oops\"\n") {
        Ok(_) => panic!("reassigning body must error"),
        Err(e) => e,
    };
    match err {
        ContractViolation::Compile(msg) => {
            let msg = msg.to_string();
            assert!(
                msg.contains("body") && msg.contains("runtime-injected"),
                "diagnostic should name the wire and the cause: {msg}"
            );
        }
        other => panic!("expected Compile, got {other:?}"),
    }
}

#[test]
fn add_result_bindings_empty_source_is_noop() {
    let parent = parent_kernel();
    let mut b = parent.subcontext_builder();
    b.context(SourceContext::new("rb-empty"));
    b.body(BodyFragment::PolydatSource(
        "input cycle: u64\n".to_string(),
    ));
    b.add_result_bindings("").expect("empty source is a no-op");
    b.add_result_bindings("   \n   \n")
        .expect("whitespace-only source is a no-op");
    let module = b.finalize().expect("finalize");
    assert!(module.program().find_input("body").is_none());
}

// =====================================================================
// L2.f strict-mode hardening: a const's silent fall-through is
// rejected in strict mode (per composition_substrate.md L2.f).
// =====================================================================

/// With strict mode OFF, an intermediate-layer `const X := <expr>`
/// whose RHS evaluates to `Value::None` falls through silently to
/// the outer scope's `X` via the conditional-shadow semantics. This
/// is the load-bearing behavior `set:` sugar relies on. Test
/// captures the baseline.
#[test]
fn l2f_silent_fall_through_when_strict_off() {
    use crate::ast::Value;
    use crate::kernel::subcontext::PolydatMatter;
    let outer = compile_interpreter(
        "input cycle: u64\nconst X := \"outer-value\"\n",
        &CompileOptions::default(),
    )
    .expect("outer compile");

    let opts = crate::dsl::CompileOptions::default().context("inner");
    // Inner declares `extern Y: str` (no default → defaults to
    // None at scope-init) and `const X := "{Y}"`. The
    // string-interpolation `"{Y}"` with Y=None yields None per
    // Printf::eval Rule 1; the const X folds to None;
    // get_constant filters; lookup falls through to the auto-
    // emitted extern slot for X, which materialize-wiring fed
    // from outer's const X.
    let inner_matter = PolydatMatter::builder()
        .label("inner")
        .source("input cycle: u64\nextern Y: str\nconst X := \"{Y}\"\n".to_string())
        .options(opts)
        .build()
        .expect("matter build");
    let inner = outer
        .build_subscope(inner_matter)
        .expect("strict off: silent fall-through is permitted");

    // The conditional shadow rule says inner.lookup("X") should
    // see outer's "outer-value" (the inner const folded to None,
    // get_constant filters, lookup falls through to extern slot
    // wired from outer at materialize_wiring_from_outer time).
    match lookup(inner.as_ref(), "X") {
        Some(Value::Str(s)) => assert_eq!(
            &*s, "outer-value",
            "conditional shadow must reveal outer's value when inner const yields None"
        ),
        other => panic!("expected outer's Str value via fall-through, got {other:?}"),
    }
}

/// With strict mode ON, the same construction is rejected with
/// `ContractViolation::StrictNonePropagation` naming the
/// offending binding(s). The strict-mode hardening clause of L2.f
/// is what this test exercises.
#[test]
fn l2f_strict_rejects_silent_fall_through() {
    use crate::kernel::subcontext::PolydatMatter;
    let outer = compile_interpreter(
        "input cycle: u64\nconst X := \"outer-value\"\n",
        &CompileOptions::default(),
    )
    .expect("outer compile");

    let opts = crate::dsl::CompileOptions::default()
        .strict(true)
        .context("inner-strict");
    let inner_matter = PolydatMatter::builder()
        .label("inner-strict")
        .source("input cycle: u64\nextern Y: str\nconst X := \"{Y}\"\n".to_string())
        .options(opts)
        .build()
        .expect("matter build");
    let err = match outer.build_subscope(inner_matter) {
        Ok(_) => panic!("strict on: silent fall-through must be rejected"),
        Err(e) => e,
    };
    match err {
        ContractViolation::StrictNonePropagation { bindings, .. } => {
            assert!(
                bindings.iter().any(|b| b == "X"),
                "diagnostic must name the offending binding 'X', got {bindings:?}"
            );
        }
        other => panic!("expected StrictNonePropagation, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// The parent view: what a builder reads of the scope it builds under.
// ---------------------------------------------------------------------------

/// A builder takes a `ParentView`, not a kernel, so a caller holding
/// a plain `PolydatKernel` builds a subcontext without standing one
/// up. The view carries the parent's live cells, which is the part
/// the transient kernel existed to supply: writing through the
/// child's export reaches the cell the parent itself reads.
#[test]
fn a_parent_view_carries_the_parents_live_cells() {
    let parent = compile_interpreter(
        "input cycle: u64\nshared X := 0\n",
        &CompileOptions::default(),
    )
    .expect("parent kernel compile");
    let view = super::builder::ParentView::of(&parent);
    assert!(view.output_names().iter().any(|n| n == "X"));
    let cell = view
        .shared_cells()
        .iter()
        .find(|c| c.name == "X")
        .expect("the parent's shared cell is in the view");

    let mut b: SubcontextBuilder<RootMarker> = SubcontextBuilder::new(view.clone());
    b.context(SourceContext::for_phase("view-rule2"));
    b.export(ExportSpec::shared("X", PortType::U64));
    b.body(BodyFragment::PolydatSource(
        "input cycle: u64\nX := 42\n".to_string(),
    ));
    let module = b.finalize().expect("Rule 2 resolves against the view");
    assert_eq!(module.write_throughs().len(), 1);

    // The cell in the view is the parent's own, not a copy of it.
    cell.publish(Value::U64(9)).expect("a u64 for a u64 cell");
    assert_eq!(parent.lookup("X"), Some(Value::U64(9)));
}

/// Rule 1 still closes over the real parent's names: a view of a
/// kernel that exports neither `absent` nor an input by that name
/// rejects the import.
#[test]
fn a_parent_view_rejects_an_import_the_parent_cannot_answer() {
    let parent = compile_interpreter(
        "input cycle: u64\nseed := hash(cycle)\n",
        &CompileOptions::default(),
    )
    .expect("parent kernel compile");
    let mut b: SubcontextBuilder<RootMarker> =
        SubcontextBuilder::new(super::builder::ParentView::of(&parent));
    b.context(SourceContext::for_phase("view-rule1"));
    b.import(ImportSpec::shared("absent", PortType::U64));
    b.body(BodyFragment::PolydatSource(
        "input cycle: u64\nextern absent: u64\nv := absent\n".to_string(),
    ));
    match b.finalize().expect_err("unbound import") {
        ContractViolation::UnboundImport { import, .. } => assert_eq!(import, "absent"),
        other => panic!("expected UnboundImport, got {other:?}"),
    }
}

/// A child's import of a parent's *computed* output is a live link,
/// not a copy taken at materialization: the parent's every pull
/// publishes through the output's broadcast cell and the child reads
/// the new value.
///
/// This is what materializing a subscope over `&dyn Kernel` has to
/// preserve, and it is why that is not a signature change. Broadcast
/// cells are an interpreter-only creation site
/// (cross_fiber_invalidation.md §3.1); a compiled parent has cells
/// for its `shared` slots and none for its computed outputs, so the
/// binder would fall to the value-copy branch and this assertion
/// would hold on one engine and fail on three.
#[test]
fn a_child_follows_its_parents_computed_output() {
    let mut parent = compile_interpreter(
        "input cycle: u64\nseed := hash(cycle)\n",
        &CompileOptions::default(),
    )
    .expect("parent compile");
    parent.put_coordinates(&[1]);
    let first = parent.pull_ref("seed").clone();
    let matter = crate::kernel::subcontext::PolydatMatter::builder()
        .label("follows-computed")
        .source("input cycle: u64\nextern seed: u64\nv := seed\n".to_string())
        .build()
        .expect("matter");
    let mut child = parent.build_subscope(matter).expect("subscope");
    child.put_coordinates(&[1]);
    assert_eq!(child.pull("v"), first);

    parent.put_coordinates(&[2]);
    let second = parent.pull_ref("seed").clone();
    assert_ne!(first, second, "the parent's seed moved with the cycle");
    child.put_coordinates(&[2]);
    assert_eq!(
        child.pull("v"),
        second,
        "the child reads through the parent's broadcast cell, not a copy"
    );
}

/// A computed output's broadcast cell is what makes a child's import
/// of it a live link rather than a copy taken once
/// (cross_fiber_invalidation.md §3.1). A compiled kernel makes one
/// when asked, so the binder is expressed over `dyn Kernel` and the
/// link is live on every engine.
///
/// Asked through the trait, on all four engines, both provenance modes
/// of pure native included.
#[test]
fn a_computed_output_broadcasts_on_every_engine_a_host_composes_under() {
    use crate::compile::select::{Engine, Provenance};

    let src = "input cycle: u64\nseed := hash(cycle)\n";
    let mut engines = vec![
        Engine::Interpreter(crate::JitMode::Off),
        Engine::Closures(Provenance::PushPull),
        Engine::Native(Provenance::PushPull),
    ];
    // The pure tier exists only where there is a JIT to build it.
    if cfg!(feature = "jit") {
        engines.push(Engine::PureNative(Provenance::PushPull));
        engines.push(Engine::PureNative(Provenance::Raw));
    }
    for engine in engines {
        let mut k = crate::dsl::compile::compile(
            src,
            &crate::dsl::compile::CompileOptions::default().engine(engine),
        )
        .unwrap_or_else(|e| panic!("{engine:?}: {e}"));
        let cell = k
            .output_cell("seed")
            .unwrap_or_else(|| panic!("{engine:?} has no broadcast cell for a computed output"));
        k.put_coordinates(&[1]);
        let first = k.pull("seed");
        assert_eq!(
            cell.0.value.lock().unwrap().clone(),
            first,
            "{engine:?}: the cell holds the pull"
        );
        k.put_coordinates(&[2]);
        let second = k.pull("seed");
        assert_ne!(first, second, "{engine:?}: the seed moved with the cycle");
        assert_eq!(
            cell.0.value.lock().unwrap().clone(),
            second,
            "{engine:?}: every pull publishes, so a child reads the new value"
        );
        assert!(
            k.output_cell("no_such_output").is_none(),
            "{engine:?}: a name that is not an output has no cell"
        );
    }
}

/// What a descendant is handed when it asks for an output's cell, on
/// every engine, with no value compared (cross_fiber_invalidation.md
/// §3.1). The first ask gives the cell the output's current value, or
/// `None` when the output is not current; from then on every pull of the
/// output publishes through the cell, whether or not a descendant holds
/// it, which is the pattern of a `for`, whose activations each bind a
/// child and drop it; and a later ask returns the cell as it is, holding
/// the parent's last pull, and writes nothing.
#[test]
fn an_output_cell_is_current_when_asked_for_and_as_its_holders_see_it() {
    use crate::Provenance;
    use crate::compile::select::Engine;
    let src = "input cycle: u64\nseed := hash(cycle)\n";
    let mut engines = vec![
        Engine::Interpreter(crate::JitMode::Off),
        Engine::Interpreter(crate::JitMode::Auto),
        Engine::Closures(Provenance::PushPull),
        Engine::Closures(Provenance::Raw),
        Engine::Native(Provenance::PushPull),
    ];
    if cfg!(feature = "jit") {
        engines.push(Engine::PureNative(Provenance::PushPull));
        engines.push(Engine::PureNative(Provenance::Raw));
    }
    for engine in engines {
        let mut k = crate::dsl::compile::compile(
            src,
            &crate::dsl::compile::CompileOptions::default().engine(engine),
        )
        .unwrap_or_else(|e| panic!("{engine:?}: {e}"));
        // Pulled before anyone asks: the first asker gets that value.
        k.put_coordinates(&[1]);
        let first = k.pull("seed");
        let cell = k.output_cell("seed").expect("a computed output has a cell");
        assert_eq!(
            cell.snapshot().value,
            first,
            "{engine:?}: current at the first ask"
        );

        // Held: a pull publishes, and a second asker is handed the same
        // cell with what the holder sees.
        k.put_coordinates(&[2]);
        let second = k.pull("seed");
        let again = k.output_cell("seed").expect("the same cell");
        assert!(
            crate::kernel::SharedCell::ptr_eq(&again, &cell),
            "{engine:?}: one cell"
        );
        assert_eq!(again.snapshot().value, second, "{engine:?}: the last pull");

        // Every holder gone: a pull still publishes.
        drop(again);
        let held_at = cell.revision();
        let weak = Arc::downgrade(&cell.0);
        drop(cell);
        k.put_coordinates(&[3]);
        let third = k.pull("seed");
        let late = k.output_cell("seed").expect("the same cell");
        assert!(
            std::ptr::eq(weak.as_ptr(), Arc::as_ptr(&late.0)),
            "{engine:?}: one cell for the kernel's life"
        );
        assert_eq!(late.snapshot().value, third, "{engine:?}: the last pull");
        assert!(late.revision() > held_at, "{engine:?}: published unheld");

        // Written and not pulled: a later ask hands the cell out as it
        // is, holding the last pull, and writes nothing.
        let at = late.revision();
        k.put_coordinates(&[4]);
        let beside = k.output_cell("seed").expect("the same cell");
        assert_eq!(beside.revision(), at, "{engine:?}: an ask is not a write");
        assert_eq!(beside.snapshot().value, third, "{engine:?}: the last pull");
    }
}

/// The four things the binder asks of a parent, asked of every engine.
/// It reads a name's output modifier to decide whether a descendant
/// value-copies a `const` or binds to a computed output's cell, and it
/// reads the cells in scope — which on the interpreter means the
/// kernel's own slots *and* what it carries forward for a descendant.
/// A compiled kernel kept neither: no `PolydatProgram` to ask for a
/// modifier, and `shared_cells()` was its own slots alone.
#[test]
fn a_parent_answers_the_binder_the_same_on_every_engine() {
    use crate::compile::select::{Engine, Provenance};
    use crate::dsl::ast::BindingModifier;
    use crate::kernel::SharedCellEntry;

    let src = "input cycle: u64\n\
               const fixed := 7\n\
               shared counter := 0\n\
               seed := hash(cycle)\n";
    for engine in [
        Engine::Interpreter(crate::JitMode::Off),
        Engine::Closures(Provenance::PushPull),
        Engine::Native(Provenance::PushPull),
    ] {
        let mut k = crate::dsl::compile::compile(
            src,
            &crate::dsl::compile::CompileOptions::default().engine(engine),
        )
        .unwrap_or_else(|e| panic!("{engine:?}: {e}"));
        assert!(
            k.output_modifier("fixed").is_some_and(|m| m.is_const()),
            "{engine:?}: `const fixed` reads as const"
        );
        assert_eq!(
            k.output_modifier("seed"),
            Some(BindingModifier::NONE),
            "{engine:?}: a computed output carries no modifier"
        );
        assert_eq!(
            k.output_modifier("nothing_declared"),
            None,
            "{engine:?}: an undeclared name is no output"
        );

        // Its own `shared` slot is in scope on every engine.
        let own: Vec<String> = k.cells_in_scope().into_iter().map(|c| c.name).collect();
        assert!(
            own.iter().any(|n| n == "counter"),
            "{engine:?}: a `shared` binding's cell is in scope, got {own:?}"
        );

        // A cell carried forward reaches a descendant too, which is
        // what makes an ancestral `shared` visible to a grandchild
        // whose parent's program never names it.
        let carried = k
            .output_cell("seed")
            .expect("a computed output has a broadcast cell");
        k.set_transit_cells(vec![SharedCellEntry {
            name: "from_above".to_string(),
            cell: carried,
        }]);
        let in_scope: Vec<String> = k.cells_in_scope().into_iter().map(|c| c.name).collect();
        assert!(
            in_scope.iter().any(|n| n == "from_above"),
            "{engine:?}: a carried cell is in scope, got {in_scope:?}"
        );
        assert!(
            in_scope.iter().any(|n| n == "counter"),
            "{engine:?}: and the kernel's own is still there, got {in_scope:?}"
        );
    }
}

/// Two states over one program: a second state publishes to nobody,
/// because the descendant bound to the first is not bound to it. Two
/// states writing one register would give that descendant whichever
/// pulled last.
///
/// The compiled path already held this, since `create_kernel` resets a
/// kernel to its program and reseeding clears the broadcast cells. The
/// `Clone` on the extern table holds it at the clone itself, so it no
/// longer depends on every caller resetting.
#[test]
fn a_second_state_over_one_program_publishes_to_nobody() {
    use crate::compile::select::{Engine, Provenance};
    use crate::kernel::KernelProgram;

    let src = "input cycle: u64\nseed := hash(cycle)\n";
    for engine in [
        Engine::Closures(Provenance::PushPull),
        Engine::Native(Provenance::PushPull),
    ] {
        let k = crate::dsl::compile::compile(
            src,
            &crate::dsl::compile::CompileOptions::default().engine(engine),
        )
        .unwrap();
        let program: std::sync::Arc<dyn KernelProgram> = k.into_program();

        let mut first = program.clone().create_kernel();
        let bound = first
            .output_cell("seed")
            .expect("the descendant binds to this state's register");
        first.put_coordinates(&[1]);
        let seen = first.pull("seed");
        assert_eq!(bound.0.value.lock().unwrap().clone(), seen);

        let mut second = program.create_kernel();
        second.put_coordinates(&[2]);
        let other = second.pull("seed");
        assert_ne!(seen, other, "{engine:?}: the two states differ");
        assert_eq!(
            bound.0.value.lock().unwrap().clone(),
            seen,
            "{engine:?}: the second state published into the first's register"
        );
    }
}

/// The binder reads its parent through the `Kernel` trait, so the
/// parent can be on any engine. A child bound under a compiled parent
/// sees the parent's computed output as the live link it is on the
/// interpreter — the parent's next pull reaches the child through the
/// compiled parent's broadcast cell.
///
/// The child here is an interpreter kernel because
/// `materialize_subscope` builds one; `spawn` and `build_under`
/// build a child on its parent's engine, and `bind_under` on its
/// program's (subcontext_construction.md §4, §6).
#[test]
fn a_child_follows_a_compiled_parents_computed_output() {
    use crate::compile::select::{Engine, Provenance};
    use crate::kernel::PolydatKernel;

    let parent_src = "input cycle: u64\nseed := hash(cycle)\n";
    let child_src = "input cycle: u64\nextern seed: u64\nv := seed\n";
    for engine in [
        Engine::Interpreter(crate::JitMode::Off),
        Engine::Closures(Provenance::PushPull),
        Engine::Native(Provenance::PushPull),
    ] {
        let mut parent = crate::dsl::compile::compile(
            parent_src,
            &crate::dsl::compile::CompileOptions::default().engine(engine),
        )
        .unwrap_or_else(|e| panic!("{engine:?}: {e}"));
        parent.put_coordinates(&[1]);
        let first = parent.pull("seed");

        let child_program = crate::dsl::compile::compile_interpreter(
            child_src,
            &crate::dsl::compile::CompileOptions::default(),
        )
        .expect("child compiles")
        .program()
        .clone();
        let mut child = PolydatKernel::materialize_subscope(parent.as_ref(), child_program, &[])
            .expect("the child binds");
        child.put_coordinates(&[1]);
        assert_eq!(
            child.pull_ref("v").clone(),
            first,
            "{engine:?}: the child starts from what the parent had"
        );

        // The parent moves; the child follows, because the import is a
        // link and not a copy taken when the child was built.
        parent.put_coordinates(&[2]);
        let second = parent.pull("seed");
        assert_ne!(first, second, "{engine:?}: the parent's seed moved");
        child.put_coordinates(&[2]);
        assert_eq!(
            child.pull_ref("v").clone(),
            second,
            "{engine:?}: the child read a copy rather than the link"
        );
    }
}

/// The interpreter's own binder refuses what `kernel::bind_under`
/// refuses, with the same error, and returns it: an iteration binding
/// whose name the child does not declare, one its input refuses, and a
/// copy from the parent the child's input refuses.
#[test]
fn the_interpreter_binder_returns_what_bind_under_returns() {
    use crate::ast::Value;
    use crate::kernel::{KernelProgram, PolydatKernel, WriteError};

    let parent = crate::dsl::compile::compile_interpreter(
        "input cycle: u64\nconst limit := \"10\"\n",
        &crate::dsl::compile::CompileOptions::default(),
    )
    .expect("parent compiles");
    let program = |src: &str| {
        crate::dsl::compile::compile_interpreter(
            src,
            &crate::dsl::compile::CompileOptions::default(),
        )
        .expect("child compiles")
        .program()
        .clone()
    };
    let both = |src: &str, bindings: &[(String, Value)]| {
        let interpreter = PolydatKernel::materialize_subscope(&parent, program(src), bindings)
            .map(|_| ())
            .map_err(|e| e.to_string());
        let any_engine = crate::kernel::bind_under(
            &parent,
            program(src) as std::sync::Arc<dyn KernelProgram>,
            bindings,
        )
        .map(|_| ())
        .map_err(|e| e.to_string());
        assert_eq!(interpreter, any_engine, "{src}");
        interpreter
    };

    let unknown = both(
        "input cycle: u64\nextern k: u64\n",
        &[("nope".to_string(), Value::U64(1))],
    )
    .expect_err("no input named nope");
    let expected = crate::KernelError::Write(WriteError::UnknownWire {
        name: "nope".into(),
        known: vec!["cycle".into(), "k".into()],
    })
    .to_string();
    assert_eq!(unknown, expected);

    let refused = both(
        "input cycle: u64\nextern k: u64\n",
        &[("k".to_string(), Value::Str("x".into()))],
    )
    .expect_err("k refuses text");
    assert!(
        refused.contains("type mismatch writing to slot 'k'"),
        "{refused}"
    );

    let copy = both("input cycle: u64\nextern limit: u64\n", &[]).expect_err("u64 from str");
    assert!(copy.contains("the parent's 'limit' is Str"), "{copy}");

    both(
        "input cycle: u64\nextern k: u64\n",
        &[("k".to_string(), Value::U64(3))],
    )
    .expect("binds");
}

/// The kernel image is cached per engine and an instance is a state.
///
/// A module instantiated many times — once per coordinate, per fiber,
/// per scenario visit — compiles once and pays a state per instance.
/// The ledger of the tree counts every compile, so instantiating a
/// hundred times and finding the count unmoved is the claim.
#[test]
fn a_module_compiles_once_and_instantiates_many_times() {
    use crate::compile::select::Engine;

    let parent = compile_interpreter(
        "input cycle: u64\nseed := hash(cycle)\n",
        &CompileOptions::default(),
    )
    .expect("parent compiles");
    let mut b: SubcontextBuilder<RootMarker> =
        SubcontextBuilder::new(super::builder::ParentView::of(&parent));
    b.context(SourceContext::new("reused"));
    b.body(BodyFragment::PolydatSource(
        "input cycle: u64\nextern offset: u64\nv := u64_add(offset, cycle)\n".to_string(),
    ));
    let module = b.finalize().expect("finalize");

    let ledger = parent.program().ledger().clone();
    let interpreter = Engine::Interpreter(crate::JitMode::Auto);

    // The first ask is free: finalize already built the interpreter's
    // program, so it is in the table rather than compiled again.
    let before = ledger.programs();
    let seeded = module.program_on(interpreter).expect("cached program");
    assert_eq!(
        ledger.programs(),
        before,
        "the interpreter's program was compiled a second time"
    );
    assert!(std::sync::Arc::ptr_eq(
        &seeded,
        &module.program_on(interpreter).expect("still cached")
    ));

    // A hundred instances, each with its own coordinates and its own
    // extern value: no compile among them, and one program behind all.
    for i in 0..100u64 {
        let mut child = module
            .instantiate_under(&parent, interpreter, &[])
            .expect("an instance is a state");
        child
            .set_input("offset", crate::ast::Value::U64(i))
            .expect("the child's own extern");
        child.put_coordinates(&[i]);
        assert_eq!(child.pull("v"), crate::ast::Value::U64(i + i));
    }
    assert_eq!(
        ledger.programs(),
        before,
        "instantiating compiled {} programs",
        ledger.programs() - before
    );

    // And the table is per engine: asking for a second engine compiles
    // once more and then never again.
    let after_hundred = ledger.programs();
    let native = Engine::Native(crate::compile::select::Provenance::Auto);
    let a = module.program_on(native).expect("compiles for the engine");
    let grew = ledger.programs() - after_hundred;
    let b2 = module.program_on(native).expect("cached now");
    assert!(std::sync::Arc::ptr_eq(&a, &b2), "one program per engine");
    assert_eq!(
        ledger.programs() - after_hundred,
        grew,
        "the second ask compiled again"
    );
}

/// A child on a compiled engine, under a parent on any engine.
///
/// Binding a child attaches the parent's cells to whichever of the
/// child's input slots match by name, whether or not the slot was
/// built as `shared`. Through `bind_input_cell` the child takes the
/// cascade whatever engine it is on, so every pairing of parent and
/// child engine agrees — and the import stays a live link.
#[test]
fn a_compiled_child_binds_under_a_parent_of_any_engine() {
    use crate::compile::select::{Engine, Provenance};

    let engines = [
        Engine::Interpreter(crate::JitMode::Off),
        Engine::Closures(Provenance::PushPull),
        Engine::Native(Provenance::PushPull),
    ];
    for parent_engine in engines {
        let parent = crate::dsl::compile::compile(
            "input cycle: u64\nseed := hash(cycle)\n",
            &crate::dsl::compile::CompileOptions::default().engine(parent_engine),
        )
        .unwrap_or_else(|e| panic!("{parent_engine:?}: {e}"));

        let mut b: SubcontextBuilder<RootMarker> =
            SubcontextBuilder::new(super::builder::ParentView::of_kernel(parent.as_ref()));
        b.context(SourceContext::new("compiled-child"));
        b.body(BodyFragment::PolydatSource(
            "input cycle: u64\nextern seed: u64\nv := seed\n".to_string(),
        ));
        let module = b.finalize().expect("finalize");

        for child_engine in engines {
            let mut parent = crate::dsl::compile::compile(
                "input cycle: u64\nseed := hash(cycle)\n",
                &crate::dsl::compile::CompileOptions::default().engine(parent_engine),
            )
            .unwrap();
            parent.put_coordinates(&[1]);
            let first = parent.pull("seed");

            let mut child = module
                .instantiate_under(parent.as_ref(), child_engine, &[])
                .unwrap_or_else(|e| panic!("{parent_engine:?} → {child_engine:?}: {e}"));
            assert_eq!(
                child.engine(),
                child_engine,
                "the child runs on the engine it was asked for"
            );
            child.put_coordinates(&[1]);
            assert_eq!(
                child.pull("v"),
                first,
                "{parent_engine:?} → {child_engine:?}: the child starts from the parent's value"
            );

            parent.put_coordinates(&[2]);
            let second = parent.pull("seed");
            assert_ne!(first, second);
            child.put_coordinates(&[2]);
            assert_eq!(
                child.pull("v"),
                second,
                "{parent_engine:?} → {child_engine:?}: the import is a copy, not a link"
            );
        }
    }
}

/// A `const` computed from a parameter, shadowing a parameter of the
/// same name, is what a scope below reads for that name — not the value
/// the shadowed slot carries from the scope above. This is a scenario's
/// `set: { mode: "mode_for_{size}" }` under a params root that binds
/// `mode` and `size`: the scope below reads `mode_for_small`, not the
/// root's `default`.
#[test]
fn a_computed_const_that_shadows_a_param_is_what_the_scope_below_reads() {
    let compile =
        |src: &str| compile_interpreter(src, &CompileOptions::default()).expect("compile");
    let under = |parent: &dyn Kernel, src: &str| {
        let matter = super::PolydatMatter::builder()
            .program(compile(src).program().clone())
            .build()
            .expect("matter");
        matter.build_under(parent).expect("subscope")
    };
    let root = compile("const mode := \"default\"\nconst size := \"small\"\n");
    let phase_src = "input cycle: u64\nextern mode: str\nextern size: str\n";

    // Computed and shadowing: the case under test.
    let set = under(
        &root,
        "extern size: str\nconst mode := \"mode_for_{size}\"\n",
    );
    assert_eq!(
        lookup(set.as_ref(), "mode"),
        Some(Value::Str("mode_for_small".into()))
    );
    let phase = under(set.as_ref(), phase_src);
    assert_eq!(
        lookup(phase.as_ref(), "mode"),
        Some(Value::Str("mode_for_small".into())),
        "the scope below read the shadowed slot's value from the root"
    );

    // Controls: a literal shadow, and a computed const that shadows
    // nothing, each reach the scope below.
    let literal = under(&root, "const mode := \"lit\"\n");
    assert_eq!(
        lookup(under(literal.as_ref(), phase_src).as_ref(), "mode"),
        Some(Value::Str("lit".into()))
    );
    let fresh = under(&root, "extern size: str\nconst other := \"o_{size}\"\n");
    assert_eq!(
        lookup(
            under(fresh.as_ref(), "input cycle: u64\nextern other: str\n").as_ref(),
            "other"
        ),
        Some(Value::Str("o_small".into()))
    );
}
