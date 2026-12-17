// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The integration suite as one test binary. Every file under `tests/`
//! is a module here, so the suite links once against the library
//! rather than once per file (sixty-odd links after every library
//! change, the largest cost of the gate); nextest runs each test in
//! its own process regardless. The four files that define nodes of
//! their own (`ext_tiers`, `handle_tiers`, `kernel_api`,
//! `polydat_node_macro`) stay binaries of their own, as does
//! `hand_written_impl_invariant`: a node registers into the inventory at link time, and the
//! tests here that walk the registry must see the library alone. A
//! test in the suite is addressed by its module:
//!
//! ```sh
//! cargo nextest run -p polydat --test suite engine_parity::
//! ```

mod common;

#[path = "absent_values.rs"]
mod absent_values;
#[path = "adapter_catalog_invariants.rs"]
mod adapter_catalog_invariants;
#[path = "adversarial_polydat.rs"]
mod adversarial_polydat;
#[path = "api_consistency.rs"]
mod api_consistency;
#[path = "argv_assignment.rs"]
mod argv_assignment;
#[path = "audit_routing.rs"]
mod audit_routing;
#[path = "bench_graphs.rs"]
mod bench_graphs;
#[cfg(feature = "cli")]
#[path = "binary_perf.rs"]
mod binary_perf;
#[path = "binary_run.rs"]
mod binary_run;
#[path = "body_carrier.rs"]
mod body_carrier;
#[path = "bool_operators.rs"]
mod bool_operators;
#[path = "broadcast_cells.rs"]
mod broadcast_cells;
#[path = "build_refused_sources.rs"]
mod build_refused_sources;
#[path = "build_warnings.rs"]
mod build_warnings;
#[path = "child_segments.rs"]
mod child_segments;
#[path = "compile_determinism.rs"]
mod compile_determinism;
#[path = "compile_events.rs"]
mod compile_events;
#[path = "const_init.rs"]
mod const_init;
#[path = "constraint_catalog.rs"]
mod constraint_catalog;
#[path = "coordinate_puts.rs"]
mod coordinate_puts;
#[path = "core_with_library.rs"]
mod core_with_library;
#[path = "count_and_truth_lists.rs"]
mod count_and_truth_lists;
#[path = "cursor_starts.rs"]
mod cursor_starts;
#[path = "cursor_tiers.rs"]
mod cursor_tiers;
#[path = "declared_value_readers.rs"]
mod declared_value_readers;
#[path = "declared_wires.rs"]
mod declared_wires;
#[path = "distributed_streams.rs"]
mod distributed_streams;
#[path = "doc_examples_test.rs"]
mod doc_examples_test;
#[path = "embedding_errors.rs"]
mod embedding_errors;
#[path = "end_to_end.rs"]
mod end_to_end;
#[path = "engine_ladder_equivalence.rs"]
mod engine_ladder_equivalence;
#[path = "engine_parity.rs"]
mod engine_parity;
#[path = "engine_regions.rs"]
mod engine_regions;
#[path = "entry_points.rs"]
mod entry_points;
#[path = "equivalence_corners.rs"]
mod equivalence_corners;
#[path = "equivalence_harness.rs"]
mod equivalence_harness;
#[path = "examples_test.rs"]
mod examples_test;
#[path = "failure_parity.rs"]
mod failure_parity;
#[path = "float_json.rs"]
mod float_json;
#[path = "float_text.rs"]
mod float_text;
#[path = "for_compile.rs"]
mod for_compile;
#[path = "for_engines.rs"]
mod for_engines;
#[path = "for_flatten.rs"]
mod for_flatten;
#[path = "for_invariance.rs"]
mod for_invariance;
#[path = "for_producers.rs"]
mod for_producers;
#[path = "for_runtime.rs"]
mod for_runtime;
#[path = "for_sampling.rs"]
mod for_sampling;
#[path = "for_syntax.rs"]
mod for_syntax;
#[path = "free_widening.rs"]
mod free_widening;
#[path = "function_coverage.rs"]
mod function_coverage;
#[path = "functions.rs"]
mod functions;
#[path = "fused_none.rs"]
mod fused_none;
#[path = "fuzz_conversions.rs"]
mod fuzz_conversions;
#[path = "fuzz_for_syntax.rs"]
mod fuzz_for_syntax;
#[path = "fuzz_statement_syntax.rs"]
mod fuzz_statement_syntax;
#[path = "fuzz_tile_syntax.rs"]
mod fuzz_tile_syntax;
#[path = "fuzz_type_adapters.rs"]
mod fuzz_type_adapters;
#[path = "generator_catalog.rs"]
mod generator_catalog;
#[path = "generator_sources.rs"]
mod generator_sources;
#[path = "guide_output.rs"]
mod guide_output;
#[path = "handle_boundaries.rs"]
mod handle_boundaries;
#[path = "hybrid_test.rs"]
mod hybrid_test;
#[path = "indexed_equivalence.rs"]
mod indexed_equivalence;
#[path = "input_carriers.rs"]
mod input_carriers;
#[path = "input_variance.rs"]
mod input_variance;
#[path = "ir_end_to_end.rs"]
mod ir_end_to_end;
#[path = "language_types.rs"]
mod language_types;
#[path = "late_constants.rs"]
mod late_constants;
#[path = "library_uniformity.rs"]
mod library_uniformity;
#[path = "lint_pragmas.rs"]
mod lint_pragmas;
#[path = "literal_defaults.rs"]
mod literal_defaults;
#[path = "local_modules.rs"]
mod local_modules;
#[path = "module_outputs.rs"]
mod module_outputs;
#[path = "narrow_float_readers.rs"]
mod narrow_float_readers;
#[path = "narrow_inputs.rs"]
mod narrow_inputs;
#[path = "nodes_reference.rs"]
mod nodes_reference;
#[path = "none_source_reads.rs"]
mod none_source_reads;
#[path = "operator_families.rs"]
mod operator_families;
#[path = "optimizer_worked_examples.rs"]
mod optimizer_worked_examples;
#[path = "output_reads.rs"]
mod output_reads;
#[path = "panic_reporting.rs"]
mod panic_reporting;
#[path = "parent_records.rs"]
mod parent_records;
#[path = "permutation_compare.rs"]
mod permutation_compare;
#[path = "placeholder_operands.rs"]
mod placeholder_operands;
#[path = "placeholder_source_reads.rs"]
mod placeholder_source_reads;
#[path = "polydat_examples_test.rs"]
mod polydat_examples_test;
#[path = "polydat_files_test.rs"]
mod polydat_files_test;
#[path = "predicate_analyzer_soundness.rs"]
mod predicate_analyzer_soundness;
#[path = "predicate_members.rs"]
mod predicate_members;
#[path = "predicate_operands.rs"]
mod predicate_operands;
#[path = "program_identity.rs"]
mod program_identity;
#[path = "pure_native_presence.rs"]
mod pure_native_presence;
#[path = "range_bounds.rs"]
mod range_bounds;
#[path = "record_member_sources.rs"]
mod record_member_sources;
#[path = "records.rs"]
mod records;
#[path = "register_coordinates.rs"]
mod register_coordinates;
#[path = "resource_bounds_verification.rs"]
mod resource_bounds_verification;
#[path = "rustdoc_examples.rs"]
mod rustdoc_examples;
#[path = "sampling_test.rs"]
mod sampling_test;
#[path = "scope_composition.rs"]
mod scope_composition;
#[path = "scope_module_names.rs"]
mod scope_module_names;
#[path = "scope_source_orders.rs"]
mod scope_source_orders;
#[path = "scope_trees.rs"]
mod scope_trees;
#[path = "scoped_expr.rs"]
mod scoped_expr;
#[path = "shared_streams.rs"]
mod shared_streams;
#[path = "shared_tiers.rs"]
mod shared_tiers;
#[path = "shipped_examples.rs"]
mod shipped_examples;
#[path = "side_channel_parity.rs"]
mod side_channel_parity;
#[path = "slot_state_axioms.rs"]
mod slot_state_axioms;
#[path = "source_tests.rs"]
mod source_tests;
#[path = "source_values.rs"]
mod source_values;
#[path = "spec_section_11_worked_examples.rs"]
mod spec_section_11_worked_examples;
#[path = "spec_surface_parity.rs"]
mod spec_surface_parity;
#[path = "stability_profile.rs"]
mod stability_profile;
#[path = "stdlib_modules.rs"]
mod stdlib_modules;
#[path = "stream_examples.rs"]
mod stream_examples;
#[path = "stream_functions.rs"]
mod stream_functions;
#[path = "streams.rs"]
mod streams;
#[path = "strict_zip_lengths.rs"]
mod strict_zip_lengths;
#[path = "string_lists.rs"]
mod string_lists;
#[path = "string_literal_braces.rs"]
mod string_literal_braces;
#[path = "surfaces_independence.rs"]
mod surfaces_independence;
#[path = "tier_concurrency_bench.rs"]
mod tier_concurrency_bench;
#[path = "tile_host_surfaces.rs"]
mod tile_host_surfaces;
#[path = "tile_pragmas.rs"]
mod tile_pragmas;
#[path = "tile_projections.rs"]
mod tile_projections;
#[path = "tile_render.rs"]
mod tile_render;
#[path = "tile_scope.rs"]
mod tile_scope;
#[path = "tile_structural.rs"]
mod tile_structural;
#[path = "tile_syntax.rs"]
mod tile_syntax;
#[path = "tile_truth.rs"]
mod tile_truth;
#[path = "tile_typing.rs"]
mod tile_typing;
#[path = "truth_valued_nodes.rs"]
mod truth_valued_nodes;
#[path = "typed_cells.rs"]
mod typed_cells;
#[path = "ui.rs"]
mod ui;
#[path = "v3_names.rs"]
mod v3_names;
#[path = "variadic_lowering.rs"]
mod variadic_lowering;
#[path = "varying_source_operands.rs"]
mod varying_source_operands;
#[path = "vector_overloads.rs"]
mod vector_overloads;
#[path = "vector_set_ops.rs"]
mod vector_set_ops;
#[path = "vectordata_fixture.rs"]
mod vectordata_fixture;
#[path = "volatile_is_never_current.rs"]
mod volatile_is_never_current;
#[path = "wire_type_fidelity.rs"]
mod wire_type_fidelity;
#[path = "write_paths.rs"]
mod write_paths;
