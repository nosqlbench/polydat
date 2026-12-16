// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! One program per registered public node, shared by the coverage test
//! (every node compiles on the interpreter) and the engine parity test
//! (which engines accept it). A node with an explicit case here uses
//! it; every other node gets a call synthesized from its signature.

use std::collections::HashMap;

/// Fixture files the file-reading nodes need, created under the temp
/// directory: `(csv, jsonl, txt)` paths. Written once per process,
/// under names that carry the process id: test binaries run
/// concurrently under nextest, and a shared name would let one
/// process truncate a file while another reads it.
pub fn fixtures() -> (String, String, String) {
    static FIXTURES: std::sync::OnceLock<(String, String, String)> = std::sync::OnceLock::new();
    FIXTURES
        .get_or_init(|| {
            let pid = std::process::id();
            let path = |ext: &str| {
                std::env::temp_dir().join(format!("_polydat_coverage_test_{pid}.{ext}"))
            };
            let csv_path = path("csv");
            std::fs::write(&csv_path, "name,age\nalice,30\nbob,25\n").unwrap();
            let jsonl_path = path("jsonl");
            std::fs::write(&jsonl_path, "{\"name\":\"alice\"}\n{\"name\":\"bob\"}\n").unwrap();
            let txt_path = path("txt");
            std::fs::write(&txt_path, "hello\nworld\n").unwrap();
            (
                csv_path.to_str().unwrap().to_string(),
                jsonl_path.to_str().unwrap().to_string(),
                txt_path.to_str().unwrap().to_string(),
            )
        })
        .clone()
}

/// The explicit cases: nodes whose synthesized call would not type or
/// would need a file.
#[allow(clippy::too_many_lines)]
pub fn overrides(csv: &str, jsonl: &str, txt: &str) -> HashMap<&'static str, String> {
    let mut overrides: std::collections::HashMap<&str, String> = [
        // Bytes input
        ("to_hex", "input cycle: u64\nb := u64_to_bytes(cycle)\nout := to_hex(b)".into()),
        ("from_hex", "input cycle: u64\nb := u64_to_bytes(cycle)\nh := to_hex(b)\nout := from_hex(h)".into()),
        ("sha256", "input cycle: u64\nb := u64_to_bytes(cycle)\nout := sha256(b)".into()),
        ("md5", "input cycle: u64\nb := u64_to_bytes(cycle)\nout := md5(b)".into()),
        ("to_base64", "input cycle: u64\nb := u64_to_bytes(cycle)\nout := to_base64(b)".into()),
        ("from_base64", "input cycle: u64\nb := u64_to_bytes(cycle)\ne := to_base64(b)\nout := from_base64(e)".into()),
        // JSON input
        ("json_to_str", "input cycle: u64\nj := to_json(cycle)\nout := json_to_str(j)".into()),
        ("json_merge", "input cycle: u64\na := to_json(cycle)\nb := to_json(cycle)\nout := json_merge(a, b)".into()),
        ("escape_json", "input cycle: u64\ns := format_u64(cycle, 10)\nout := escape_json(s)".into()),
        // Distributions
        ("dist_normal", "input cycle: u64\nout := dist_normal(hash(cycle), 0.0, 1.0)".into()),
        ("dist_exponential", "input cycle: u64\nout := dist_exponential(hash(cycle), 1.0)".into()),
        ("dist_uniform", "input cycle: u64\nout := dist_uniform(hash(cycle), 0.0, 1.0)".into()),
        ("dist_pareto", "input cycle: u64\nout := dist_pareto(hash(cycle), 1.0, 1.0)".into()),
        ("dist_zipf", "input cycle: u64\nout := dist_zipf(hash(cycle), 100, 1.0)".into()),
        ("histribution", "input cycle: u64\nout := histribution(hash(cycle), \"50 25 13 12\")".into()),
        ("dist_empirical", "input cycle: u64\nf := unit_interval(hash(cycle))\nout := dist_empirical(f, \"1.0 3.0 5.0 7.0 9.0\")".into()),
        // Weighted
        ("weighted_strings", "input cycle: u64\nout := weighted_strings(hash(cycle), \"a:0.5;b:0.5\")".into()),
        ("weighted_u64", "input cycle: u64\nout := weighted_u64(hash(cycle), \"10:0.5;20:0.5\")".into()),
        ("weighted_pick", "input cycle: u64\nout := weighted_pick(hash(cycle), \"10:0.5;20:0.5\")".into()),
        ("one_of_weighted", "input cycle: u64\nout := one_of_weighted(hash(cycle), \"a:0.5;b:0.5\")".into()),
        // String input
        ("html_encode", "input cycle: u64\ns := format_u64(cycle, 10)\nout := html_encode(s)".into()),
        ("html_decode", "input cycle: u64\ns := format_u64(cycle, 10)\nout := html_decode(s)".into()),
        ("url_encode", "input cycle: u64\ns := format_u64(cycle, 10)\nout := url_encode(s)".into()),
        ("url_decode", "input cycle: u64\ns := format_u64(cycle, 10)\nout := url_decode(s)".into()),
        ("regex_replace", "input cycle: u64\ns := format_u64(cycle, 10)\nout := regex_replace(s, \"[0-9]\", \"x\")".into()),
        ("regex_match", "input cycle: u64\ns := format_u64(cycle, 10)\nout := regex_match(s, \"[0-9]+\")".into()),
        // Text the node reads a value from: each answers `None` for text
        // it reads none from, which pure native cannot carry.
        ("regex_extract", "input cycle: u64\ns := format_u64(cycle, 10)\nout := regex_extract(s, \"([0-9]+)\")".into()),
        ("from_base32", "input cycle: u64\nb := u64_to_bytes(cycle)\ne := to_base32(b)\nout := from_base32(e)".into()),
        ("normalize_vector", "input cycle: u64\nout := normalize_vector(str_concat(\"[\", cycle, \", 4]\"))".into()),
        // A format an emitter writes.
        ("emit_row", "input cycle: u64\nout := emit_row(\"csv\", \"c\", cycle)".into()),
        // Multi-input
        ("select", "input cycle: u64\nout := select(fair_coin(hash(cycle)), cycle, cycle)".into()),
        ("blend", "input cycle: u64\nout := blend(hash(cycle), hash(cycle), 0.5)".into()),
        ("date_components", "input cycle: u64\n(y, mo, d, h, mi, s, ms) := date_components(cycle)".into()),
        ("perlin_2d", "input cycle: u64\nout := perlin_2d(cycle, cycle, 42, 0.01)".into()),
        ("simplex_2d", "input cycle: u64\nout := simplex_2d(cycle, cycle, 42, 0.01)".into()),
        ("fractal_noise_2d", "input cycle: u64\nout := fractal_noise_2d(cycle, cycle, 42, 0.02)".into()),        ("pcg_stream", "input cycle: u64\nout := pcg_stream(cycle, cycle, 42)".into()),
        ("format_u64", "input cycle: u64\nout := format_u64(cycle, 16)".into()),
        // Context (no inputs)
        ("current_epoch_millis", "input cycle: u64\nout := current_epoch_millis()".into()),
        ("counter", "input cycle: u64\nout := counter()".into()),
        // Random nodes — auto-gen would feed both min/max the same
        // value (100, 100), causing range=0 division panics.
        ("random_range", "input cycle: u64\nout := random_range(0, 1000)".into()),
        ("random_f64",   "input cycle: u64\nout := random_f64(0.0, 1.0)".into()),
        // A window of samples is a `vec_f64`, built from text.
        ("str_to_vec_f64",
            "input cycle: u64\nout := str_to_vec_f64(\"[1.5, 2.5]\")".into()),
        ("str_to_vec_f32",
            "input cycle: u64\nout := str_to_vec_f32(\"[1.5, 2.5]\")".into()),
        ("stability",
            "input cycle: u64\n(v, out) := stability(str_to_vec_f64(\"[5.0, 5.0, 5.0, 5.0]\"), 0.05, 2)".into()),
        // A window that settles at every cycle, so pure native, which
        // keeps no `None`, runs it too.
        ("stability_profile",
            "input cycle: u64\np := stability_profile(str_to_vec_f64(printf(\"[5.0, 5.0, 5.0, 5.0{}]\", mod(cycle, 2))), [2, 4], min_samples: 2)\nout := p.settled_value".into()),
        ("is_stable",
            "input cycle: u64\nout := is_stable(str_to_vec_f64(\"[5.0, 5.0, 5.0, 5.0]\"), 0.05, 2)".into()),
        ("thread_id", "input cycle: u64\nout := thread_id()".into()),
        // f64 input
        ("clamp_f64", "input cycle: u64\nf := unit_interval(hash(cycle))\nout := clamp_f64(f, 0.0, 0.5)".into()),
        ("quantize", "input cycle: u64\nf := unit_interval(hash(cycle))\nout := quantize(f, 0.1)".into()),
        ("lerp", "input cycle: u64\nf := unit_interval(hash(cycle))\nout := lerp(f, 0.0, 100.0)".into()),
        ("inv_lerp", "input cycle: u64\nf := unit_interval(hash(cycle))\nout := inv_lerp(f, 0.0, 1.0)".into()),
        ("remap", "input cycle: u64\nf := unit_interval(hash(cycle))\nout := remap(f, 0.0, 1.0, 0.0, 100.0)".into()),
        // FFT (creates output file)
        ("fft_analyze", "input cycle: u64\nf := unit_interval(hash(cycle))\nout := fft_analyze(f, \"/tmp/_polydat_fft_test.jsonl\", 8)".into()),
        // `env(name)` errors if the named var isn't set —
        // use `PATH` which is universally present in test
        // environments. The auto-generated `env("test")`
        // would otherwise fail unless someone happens to
        // export TEST.
        ("env", "input cycle: u64\nout := env(\"PATH\")".into()),
        // The bracketed-array readers answer `None` for text that is
        // not an array, which pure native cannot carry; give them an
        // array whose element moves with the cycle.
        ("array_len",
            "input cycle: u64\ns := printf(\"[{}, 7]\", cycle)\nout := array_len(s as json)".into()),
        ("array_at",
            "input cycle: u64\ns := printf(\"[{}, 7]\", cycle)\nout := array_at(s as json, cycle)".into()),
        // A field the object has, for the same reason.
        ("json_field",
            "input cycle: u64\nj := json_with(\"k\", cycle)\nout := json_field(j, \"k\")".into()),
        // Partition-typed inputs (cursor_partitions.md §7) come from a cursor's
        // `.cursor` projection — declare a small cursor and
        // pull from there. The cursor's `over` clause takes a
        // string-literal spec (parsed at phase setup); the
        // generic `cycle` input slot is the wrong type.
        ("cardinality",
            "input cycle: u64\ncursor q = range(0, 100) over \"0..50%\"\nout := cardinality(q.cursor)".into()),
        ("start_of",
            "input cycle: u64\ncursor q = range(0, 100) over \"0..50%\"\nout := start_of(q.cursor)".into()),
        ("end_of",
            "input cycle: u64\ncursor q = range(0, 100) over \"0..50%\"\nout := end_of(q.cursor)".into()),
        ("idx_of",
            "input cycle: u64\ncursor q = range(0, 100) over \"0..50%\"\nout := idx_of(q.cursor)".into()),
        ("mod_in",
            "input cycle: u64\ncursor q = range(0, 100) over \"0..50%\"\nout := mod_in(cycle, q.cursor)".into()),
        ("at",
            "input cycle: u64\ncursor q = range(0, 100) over \"0..50%\"\nout := at(q.cursor, cycle)".into()),
        ("clamp_in",
            "input cycle: u64\ncursor q = range(0, 100) over \"0..50%\"\nout := clamp_in(cycle, q.cursor)".into()),
        ("partition_count_of",
            "input cycle: u64\ncursor q = range(0, 100) over \"0..50%\"\nout := partition_count_of(q.cursor)".into()),
        ("random_in",
            "input cycle: u64\ncursor q = range(0, 100) over \"0..50%\"\nout := random_in(q.cursor, cycle)".into()),
        ("subdivide",
            "input cycle: u64\ncursor q = range(0, 100) over \"0..50%\"\nout := subdivide(q.cursor, 2)".into()),
        ("partitions",
            "input cycle: u64\nout := partitions(\"linear:4\", 1000)".into()),
        ("partition_count",
            "input cycle: u64\nout := partition_count(partitions(\"linear:4\", 1000))".into()),
        ("partition_at",
            "input cycle: u64\nout := partition_at(partitions(\"linear:4\", 1000), u64_mod(cycle, 4))".into()),
        // The nodes behind a cursor's `partitions` projection, reached
        // the way a program reaches them: over a cursor with an `over`
        // clause, and over one without. The first cursor's clause is a
        // literal that denotes one partition, so its slots are seeded
        // at build and every engine can read them.
        ("cursor_partitions",
            "input cycle: u64\ncursor q = range(0, 100) over \"0..50%\"\nout := partition_at(q.partitions, u64_mod(cycle, 1))".into()),
        ("cursor_whole_partitions",
            "input cycle: u64\nextern n: u64 = 100\ncursor q = range(0, n)\nout := partition_at(q.partitions, u64_mod(cycle, 1))".into()),
        // A signed operand, which no `u64` reaches by itself.
        ("i64_not",
            "input cycle: u64\nout := i64_not(to_i64(mod(cycle, 4)))".into()),
        // The signed operator nodes, over a value below zero at some
        // cycles, and a divisor that is never zero.
        ("i64_add", signed_pair("i64_add")),
        ("i64_sub", signed_pair("i64_sub")),
        ("i64_mul", signed_pair("i64_mul")),
        ("i64_div", signed_pair("i64_div")),
        ("i64_mod", signed_pair("i64_mod")),
        ("i64_and", signed_pair("i64_and")),
        ("i64_or", signed_pair("i64_or")),
        ("i64_xor", signed_pair("i64_xor")),
        ("i64_eq", signed_pair("i64_eq")),
        ("i64_ne", signed_pair("i64_ne")),
        ("i64_lt", signed_pair("i64_lt")),
        ("i64_gt", signed_pair("i64_gt")),
        ("i64_le", signed_pair("i64_le")),
        ("i64_ge", signed_pair("i64_ge")),
        ("i64_neg",
            "input cycle: u64\nout := i64_neg(to_i64(mod(cycle, 4)) - 2)".into()),
        ("min_i64",
            "input cycle: u64\nout := min_i64(to_i64(mod(cycle, 4)) - 2, to_i64(mod(cycle, 3)))".into()),
        ("max_i64",
            "input cycle: u64\nout := max_i64(to_i64(mod(cycle, 4)) - 2, to_i64(mod(cycle, 3)))".into()),
        ("sum_i64",
            "input cycle: u64\nout := sum_i64(to_i64(mod(cycle, 4)) - 2, to_i64(mod(cycle, 3)))".into()),
        ("product_i64",
            "input cycle: u64\nout := product_i64(to_i64(mod(cycle, 4)) - 2, to_i64(mod(cycle, 3)))".into()),
        ("abs_i64",
            "input cycle: u64\nout := abs_i64(to_i64(mod(cycle, 4)) - 2)".into()),
        ("clamp_i64",
            "input cycle: u64\nout := clamp_i64(to_i64(mod(cycle, 7)) - 3, -2, 2)".into()),
        ("i64_shl",
            "input cycle: u64\nout := i64_shl(to_i64(mod(cycle, 4)) - 2, mod(cycle, 3))".into()),
        ("i64_shr",
            "input cycle: u64\nout := i64_shr(to_i64(mod(cycle, 4)) - 2, mod(cycle, 3))".into()),
        ("select_i64_on_u64",
            "input cycle: u64\nout := select_i64_on_u64(mod(cycle, 2), to_i64(mod(cycle, 4)) - 2, to_i64(cycle))".into()),
        ("select_i64_on_bool",
            "input cycle: u64\nout := select_i64_on_bool(cycle > 1, to_i64(mod(cycle, 4)) - 2, to_i64(cycle))".into()),
        // A `bool` port takes a `bool`: no number converts to one
        // implicitly (polydat_grammar.md §7.2), so these nodes read
        // comparisons.
        ("bool_and", "input cycle: u64\nout := bool_and(cycle > 1, mod(cycle, 2) == 0)".into()),
        ("bool_or", "input cycle: u64\nout := bool_or(cycle > 1, mod(cycle, 2) == 0)".into()),
        ("bool_xor", "input cycle: u64\nout := bool_xor(cycle > 1, mod(cycle, 2) == 0)".into()),
        ("bool_eq", "input cycle: u64\nout := bool_eq(cycle > 1, mod(cycle, 2) == 0)".into()),
        ("bool_not", "input cycle: u64\nout := bool_not(cycle > 1)".into()),
        ("select_u64_on_bool",
            "input cycle: u64\nout := select_u64_on_bool(cycle > 1, cycle, cycle + 7)".into()),
        ("select_f64_on_bool",
            "input cycle: u64\nout := select_f64_on_bool(cycle > 1, to_f64(cycle), 0.5)".into()),
        ("select_str_on_bool",
            "input cycle: u64\nout := select_str_on_bool(cycle > 1, format_u64(cycle, 10), \"b\")".into()),
        ("select_bool_on_bool",
            "input cycle: u64\nout := select_bool_on_bool(cycle > 1, mod(cycle, 2) == 0, cycle > 3)".into()),
        ("select_bool_on_u64",
            "input cycle: u64\nout := select_bool_on_u64(mod(cycle, 2), mod(cycle, 3) == 0, cycle > 3)".into()),
        ("select_on_bool",
            "input cycle: u64\nout := select_on_bool(cycle > 1, cycle, cycle + 7)".into()),
        ("select_value",
            "input cycle: u64\nout := select_value(cycle > 1, to_json(cycle), to_json(cycle + 7))".into()),
        // Integer-list nodes need vec_i32/vec_i64 operands —
        // `str_to_vec_*` is the workload-callable constructor.
        ("str_to_vec_i32",
            "input cycle: u64\nout := str_to_vec_i32(\"[1, 2, 3]\")".into()),
        ("str_to_vec_i64",
            "input cycle: u64\nout := str_to_vec_i64(\"[1, 2, 3]\")".into()),
        ("str_to_vec_u64",
            "input cycle: u64\nout := str_to_vec_u64(printf(\"[{}, 18446744073709551615]\", cycle))".into()),
        ("str_to_vec_bool",
            "input cycle: u64\nout := str_to_vec_bool(printf(\"[{}, true]\", mod(cycle, 2) == 1))".into()),
        ("str_to_vec_str",
            r#"input cycle: u64
out := str_to_vec_str(printf("[\"a{}\", \"b\"]", cycle))"#.into()),
        // Vector-math nodes need vec_f32 operands — hash_vec is
        // the workload-callable synthetic generator.
        ("vec_add_f32",
            "input cycle: u64\nout := vec_add_f32(hash_vec(cycle, 8), hash_vec(cycle + 1, 8))".into()),
        ("vec_add_f64",
            "input cycle: u64\nout := vec_add_f64(str_to_vec_f64(\"[1.5, -2.0]\"), str_to_vec_f64(\"[0.5, 4.0]\"))".into()),
        ("vec_dot_f32",
            "input cycle: u64\nout := vec_dot_f32(hash_vec(cycle, 8), hash_vec(cycle + 1, 8))".into()),
        ("vec_l2_f32",
            "input cycle: u64\nout := vec_l2_f32(hash_vec(cycle, 8), hash_vec(cycle + 1, 8))".into()),
        ("vec_cosine_f32",
            "input cycle: u64\nout := vec_cosine_f32(hash_vec(cycle, 8), hash_vec(cycle + 1, 8))".into()),
        ("vec_distance_f32",
            "input cycle: u64\nout := vec_distance_f32(\"EUCLIDEAN\", hash_vec(cycle, 8), hash_vec(cycle + 1, 8))".into()),
        // The f64 forms read vec_f64 operands, built from text.
        ("vec_dot_f64",
            "input cycle: u64\nout := vec_dot_f64(str_to_vec_f64(\"[1.5, -2.0]\"), str_to_vec_f64(\"[0.5, 4.0]\"))".into()),
        ("vec_l2_f64",
            "input cycle: u64\nout := vec_l2_f64(str_to_vec_f64(\"[1.5, -2.0]\"), str_to_vec_f64(\"[0.5, 4.0]\"))".into()),
        ("vec_cosine_f64",
            "input cycle: u64\nout := vec_cosine_f64(str_to_vec_f64(\"[1.5, -2.0]\"), str_to_vec_f64(\"[0.5, 4.0]\"))".into()),
        ("vec_distance_f64",
            "input cycle: u64\nout := vec_distance_f64(\"COSINE\", str_to_vec_f64(\"[1.5, -2.0]\"), str_to_vec_f64(\"[0.5, 4.0]\"))".into()),
        ("vec_scale_f32",
            "input cycle: u64\nout := vec_scale_f32(hash_vec(cycle, 8), 2.0)".into()),
        ("vec_scale_f64",
            "input cycle: u64\nout := vec_scale_f64(str_to_vec_f64(\"[1.5, -2.0]\"), 2.0)".into()),
        ("vec_norm_f32",
            "input cycle: u64\nout := vec_norm_f32(hash_vec(cycle, 8))".into()),
        ("vec_norm_f64",
            "input cycle: u64\nout := vec_norm_f64(str_to_vec_f64(\"[3.0, -4.0]\"))".into()),
        ("lid_mle",
            "input cycle: u64\nout := lid_mle(hash_vec(cycle, 8), 4.0)".into()),
        // Register-plane nodes need reg operands — splats are the
        // workload-callable constructors.
        ("reg_gather_f32",
            "input cycle: u64\nout := reg_gather_f32(hash_vec(cycle, 8), 0)".into()),
        ("vec_to_reg_f32",
            "input cycle: u64\nout := vec_to_reg_f32(hash_vec(cycle, 4))".into()),
        ("reg_to_vec_f32",
            "input cycle: u64\nout := reg_to_vec_f32(reg_splat_f32(cycle))".into()),
        ("reg_lane_f32",
            "input cycle: u64\nout := reg_lane_f32(reg_splat_f32(cycle), 0)".into()),
        ("reg_with_lane_f32",
            "input cycle: u64\nout := reg_with_lane_f32(reg_splat_f32(cycle), 0, 1.5)".into()),
        ("reg_lane_i16",
            "input cycle: u64\nout := reg_lane_i16(reg_splat_i16(cycle), 0)".into()),
        ("reg_lane_i64",
            "input cycle: u64\nout := reg_lane_i64(reg_splat_i64(cycle), 0)".into()),
        ("reg_add_f32",
            "input cycle: u64\nout := reg_add_f32(reg_splat_f32(cycle), reg_splat_f32(cycle))".into()),
        ("reg_sub_f32",
            "input cycle: u64\nout := reg_sub_f32(reg_splat_f32(cycle), reg_splat_f32(cycle))".into()),
        ("reg_mul_f32",
            "input cycle: u64\nout := reg_mul_f32(reg_splat_f32(cycle), reg_splat_f32(cycle))".into()),
        ("reg_add_f64",
            "input cycle: u64\nout := reg_add_f64(reg_splat_f64(cycle), reg_splat_f64(cycle))".into()),
        ("reg_sub_f64",
            "input cycle: u64\nout := reg_sub_f64(reg_splat_f64(cycle), reg_splat_f64(cycle))".into()),
        ("reg_mul_f64",
            "input cycle: u64\nout := reg_mul_f64(reg_splat_f64(cycle), reg_splat_f64(cycle))".into()),
        ("reg_add_i8",
            "input cycle: u64\nout := reg_add_i8(reg_splat_i8(cycle), reg_splat_i8(cycle))".into()),
        ("reg_sub_i8",
            "input cycle: u64\nout := reg_sub_i8(reg_splat_i8(cycle), reg_splat_i8(cycle))".into()),
        ("reg_mul_i8",
            "input cycle: u64\nout := reg_mul_i8(reg_splat_i8(cycle), reg_splat_i8(cycle))".into()),
        ("reg_add_i16",
            "input cycle: u64\nout := reg_add_i16(reg_splat_i16(cycle), reg_splat_i16(cycle))".into()),
        ("reg_sub_i16",
            "input cycle: u64\nout := reg_sub_i16(reg_splat_i16(cycle), reg_splat_i16(cycle))".into()),
        ("reg_mul_i16",
            "input cycle: u64\nout := reg_mul_i16(reg_splat_i16(cycle), reg_splat_i16(cycle))".into()),
        ("reg_add_i32",
            "input cycle: u64\nout := reg_add_i32(reg_splat_i32(cycle), reg_splat_i32(cycle))".into()),
        ("reg_sub_i32",
            "input cycle: u64\nout := reg_sub_i32(reg_splat_i32(cycle), reg_splat_i32(cycle))".into()),
        ("reg_mul_i32",
            "input cycle: u64\nout := reg_mul_i32(reg_splat_i32(cycle), reg_splat_i32(cycle))".into()),
        ("reg_add_i64",
            "input cycle: u64\nout := reg_add_i64(reg_splat_i64(cycle), reg_splat_i64(cycle))".into()),
        ("reg_sub_i64",
            "input cycle: u64\nout := reg_sub_i64(reg_splat_i64(cycle), reg_splat_i64(cycle))".into()),
        ("reg_mul_i64",
            "input cycle: u64\nout := reg_mul_i64(reg_splat_i64(cycle), reg_splat_i64(cycle))".into()),
        ("reg_dot_f32",
            "input cycle: u64\nout := reg_dot_f32(reg_splat_f32(cycle), reg_splat_f32(cycle + 1))".into()),
        ("reg_shuffle_bytes",
            "input cycle: u64\nout := reg_shuffle_bytes(reg_splat_i8(cycle), 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0)".into()),
    ].into_iter().collect();

    // The list families and the column readers exist for every
    // carrier, each family from one definition, and are covered the
    // same way: every registered `vec_<family>_<t>` and
    // `body_column_<t>` gets the program `family_program` writes.
    for sig in polydat::dsl::registry::registry() {
        if let Some(src) = family_program(sig.name) {
            overrides.insert(sig.name, src);
        }
    }

    // File I/O nodes — use real fixture files
    overrides.insert(
        "csv_field",
        format!("input cycle: u64\nout := csv_field(cycle, \"{csv}\", \"name\")"),
    );
    overrides.insert(
        "csv_row",
        format!("input cycle: u64\nout := csv_row(cycle, \"{csv}\")"),
    );
    overrides.insert(
        "csv_row_count",
        format!("input cycle: u64\nout := csv_row_count(\"{csv}\")"),
    );
    overrides.insert(
        "jsonl_field",
        format!("input cycle: u64\nout := jsonl_field(cycle, \"{jsonl}\", \"name\")"),
    );
    overrides.insert(
        "jsonl_row",
        format!("input cycle: u64\nout := jsonl_row(cycle, \"{jsonl}\")"),
    );
    overrides.insert(
        "jsonl_row_count",
        format!("input cycle: u64\nout := jsonl_row_count(\"{jsonl}\")"),
    );
    overrides.insert(
        "file_line_at",
        format!("input cycle: u64\nout := file_line_at(cycle, \"{txt}\")"),
    );

    // `pick(b0..bN-1, v0..vN-1)` (library_catalog.md, "`pick` —
    // semantics") needs Bool
    // selectors and uniform values. The auto-generated
    // single-wire form fails the min_wires=2 check, and a
    // comparison such as `cycle == 0` is a u64 truth value, not
    // a Bool wire. The two regex selectors are complementary
    // (the digits contain a 3, or contain no 3), so exactly one
    // is true for every cycle.
    overrides.insert(
        "pick",
        "input cycle: u64\ns := format_u64(cycle, 10)\nout := pick(regex_match(s, \"3\"), regex_match(s, \"^[^3]*$\"), 100, 200)".into(),
    );
    // Assertion nodes pass their input through only when the
    // precondition holds; the generic argument shapes (a `[100, 100]`
    // range, the allowed set `{100}`, the pattern `test` against a
    // digit string, a `test` weight spec) fail it for every cycle, so
    // each gets a program the interpreter can actually run.
    overrides.insert(
        "assert_in_range",
        "input cycle: u64\nout := assert_in_range(cycle, 0, 1000)".into(),
    );
    overrides.insert(
        "assert_one_of",
        "input cycle: u64\nout := assert_one_of(cycle, 0, 1, 2, 3)".into(),
    );
    overrides.insert(
        "assert_matches",
        "input cycle: u64\ns := format_u64(cycle, 10)\nout := assert_matches(s, \"[0-9]+\")".into(),
    );
    overrides.insert(
        "dynamic_weighted_select",
        "input cycle: u64\nout := dynamic_weighted_select(cycle, \"alpha:0.3;beta:0.5;gamma:0.2\")"
            .into(),
    );
    // `streamer` (for_traversal.md §3.1) takes comprehension text (or the compiler's
    // JSON payload); the generic string example is neither.
    overrides.insert(
        "streamer",
        "input cycle: u64\nout := streamer(\"k in 1..4, limit in 10,20,30\")".into(),
    );
    // `tile_render` (polytile.md §6) takes a compiled skeleton the compiler
    // emits for a `tile` statement; exercise it through one.
    overrides.insert(
        "tile_render",
        "input cycle: u64\ntile out : text := \"n=${cycle}\"".into(),
    );
    // Its condition always holds, so it answers a value, which pure
    // native can carry.
    overrides.insert(
        "value_if",
        "input cycle: u64\nout := value_if(cycle >= 0, cycle)".into(),
    );
    overrides.insert(
        "tile_encode",
        "input cycle: u64\nout := tile_encode(cycle, \"json|value|u64||\")".into(),
    );
    overrides
}

/// The program of a two-operand signed node `name`: a left operand in
/// `-2..2` that moves with the cycle, and a right one in `1..4`, which a
/// quotient or remainder can divide by.
fn signed_pair(name: &str) -> String {
    format!("input cycle: u64\nout := {name}(to_i64(mod(cycle, 4)) - 2, to_i64(mod(cycle, 3)) + 1)")
}

/// The program of a node of the list families (`vector_set.rs`) or the
/// column readers (`body_column_<t>`), or `None` for another node.
///
/// A list holds `[c, -2, 3]` with `c` moving with the cycle, so every
/// engine computes the node per cycle, and the value asked about moves
/// too; a list of strings holds the numbers' text
/// ([`str_family_program`]). A list or a column is never empty, and an index is always in
/// it, so no node answers `None`, which pure native cannot carry. A
/// column's body is one row whose `key` holds a number in every type's
/// range, or its text for `str`.
fn family_program(name: &str) -> Option<String> {
    let (family, t) = name.rsplit_once('_')?;
    let float = match t {
        "i8" | "i16" | "i32" | "i64" => false,
        "f16" | "f32" | "f64" => true,
        "str" if family == "body_column" => {
            return Some(
                "input cycle: u64\nk := format_u64(mod(cycle, 100), 10)\n\
                 out := body_column_str(json_array(json_with(\"key\", k)), \"key\")"
                    .into(),
            );
        }
        "str" => return str_family_program(family),
        "u64" => return u64_family_program(family),
        "bool" => return bool_family_program(family),
        _ => return None,
    };
    if family == "body_column" {
        return Some(format!(
            "input cycle: u64\nk := mod(cycle, 100)\n\
             out := body_column_{t}(json_array(json_with(\"key\", k)), \"key\")"
        ));
    }
    let call = match family {
        "vec_len" | "vec_min" | "vec_max" | "vec_sum" | "vec_mean" | "vec_variance" => {
            format!("{family}_{t}(a)")
        }
        "vec_at" => format!("vec_at_{t}(a, 1)"),
        "vec_slice" => format!("vec_slice_{t}(a, 1, 3)"),
        "vec_tail" => format!("vec_tail_{t}(a, 2)"),
        "vec_last" => format!("vec_last_{t}(a)"),
        "vec_of" => format!("vec_of_{t}(x, x)"),
        "vec_contains" | "vec_position" | "vec_count_below" => format!("{family}_{t}(a, x)"),
        "vec_intersect_count" | "vec_set_eq" | "vec_eq" => format!("{family}_{t}(a, b)"),
        _ => return None,
    };
    let parse = |text: &str| match t {
        "i8" | "i16" => format!("__vec_i32_to_vec_{t}(str_to_vec_i32({text}))"),
        "f16" => format!("__vec_f32_to_vec_f16(str_to_vec_f32({text}))"),
        _ => format!("str_to_vec_{t}({text})"),
    };
    let x = if float { "to_f64" } else { "to_i64" };
    Some(format!(
        "input cycle: u64\n\
         a := {}\n\
         b := {}\n\
         x := {x}(mod(cycle, 4))\n\
         out := {call}",
        parse("printf(\"[{}, -2, 3]\", mod(cycle, 100))"),
        parse("\"[3, 1]\""),
    ))
}

/// [`family_program`] for a list family over a list of `u64`s: the
/// lists hold `[c, 2, 3]` and `[3, 1]`, `c` moving with the cycle, and
/// the value asked about is a `u64`.
fn u64_family_program(family: &str) -> Option<String> {
    let call = match family {
        "vec_len" | "vec_min" | "vec_max" | "vec_sum" | "vec_mean" | "vec_variance" => {
            format!("{family}_u64(a)")
        }
        "vec_at" => "vec_at_u64(a, 1)".to_string(),
        "vec_slice" => "vec_slice_u64(a, 1, 3)".to_string(),
        "vec_tail" => "vec_tail_u64(a, 2)".to_string(),
        "vec_last" => "vec_last_u64(a)".to_string(),
        "vec_of" => "vec_of_u64(x, 2, x)".to_string(),
        "vec_contains" | "vec_position" | "vec_count_below" => format!("{family}_u64(a, x)"),
        "vec_intersect_count" | "vec_set_eq" | "vec_eq" => format!("{family}_u64(a, b)"),
        _ => return None,
    };
    Some(format!(
        "input cycle: u64
         a := str_to_vec_u64(printf(\"[{{}}, 2, 3]\", mod(cycle, 100)))
         b := str_to_vec_u64(\"[3, 1]\")
         x := mod(cycle, 4)
         out := {call}"
    ))
}

/// [`family_program`] for a list family over a list of truth values:
/// the lists hold `[c, false, true]` and `[true]`, `c` moving with the
/// cycle, and the value asked about is a `bool`.
fn bool_family_program(family: &str) -> Option<String> {
    let call = match family {
        "vec_len" | "vec_count_true" => format!("{family}_bool(a)"),
        "vec_at" => "vec_at_bool(a, 1)".to_string(),
        "vec_slice" => "vec_slice_bool(a, 1, 3)".to_string(),
        "vec_tail" => "vec_tail_bool(a, 2)".to_string(),
        "vec_last" => "vec_last_bool(a)".to_string(),
        "vec_of" => "vec_of_bool(x, true)".to_string(),
        "vec_contains" | "vec_position" => format!("{family}_bool(a, x)"),
        "vec_intersect_count" | "vec_set_eq" | "vec_eq" => format!("{family}_bool(a, b)"),
        _ => return None,
    };
    Some(format!(
        "input cycle: u64
         a := str_to_vec_bool(printf(\"[{{}}, false, true]\", mod(cycle, 2) == 1))
         b := str_to_vec_bool(\"[true]\")
         x := mod(cycle, 3) == 1
         out := {call}"
    ))
}

/// [`family_program`] for a list family over a list of strings: the
/// lists and the string asked about hold the text of the numbers the
/// numeric families' lists hold, `c` moving with the cycle.
fn str_family_program(family: &str) -> Option<String> {
    let call = match family {
        "vec_len" | "vec_min" | "vec_max" => format!("{family}_str(a)"),
        "vec_at" => "vec_at_str(a, 1)".to_string(),
        "vec_slice" => "vec_slice_str(a, 1, 3)".to_string(),
        "vec_tail" => "vec_tail_str(a, 2)".to_string(),
        "vec_last" => "vec_last_str(a)".to_string(),
        "vec_of" => "vec_of_str(x, \"b\")".to_string(),
        "vec_contains" | "vec_position" | "vec_count_below" => format!("{family}_str(a, x)"),
        "vec_intersect_count" | "vec_set_eq" | "vec_eq" => format!("{family}_str(a, b)"),
        _ => return None,
    };
    Some(format!(
        r#"input cycle: u64
a := str_to_vec_str(printf("[\"{{}}\", \"-2\", \"3\"]", mod(cycle, 100)))
b := str_to_vec_str("[\"3\", \"1\"]")
x := format_u64(mod(cycle, 4), 10)
out := {call}"#
    ))
}

/// Every registered public node with the program that exercises it:
/// `(name, source)`. Adapters (`__*`) and dataset-backed nodes
/// (`RealData`) are excluded, as the coverage test excludes them.
pub fn programs() -> Vec<(String, String)> {
    programs_over("input cycle: u64", "cycle", true)
}

/// The call synthesized from a node's signature with `wire` on every
/// wire parameter, or `None` for a node whose call is written by hand
/// (an override).
pub fn synthesized_call(sig: &polydat::dsl::registry::FuncSig, wire: &str) -> Option<String> {
    use polydat::ast::SlotType;
    let (csv, jsonl, txt) = fixtures();
    if overrides(&csv, &jsonl, &txt).contains_key(sig.name) {
        return None;
    }
    let mut args: Vec<String> = Vec::new();
    // Each constant position gets a *different* value, ascending, so
    // that the position a lowering reads a constant from is
    // observable. One literal for every constant of a type, such as
    // `1.0` for every `ConstF64`, would make `hash_interval(x, 1.0, 1.0)`
    // the case under test and leave the sweep blind to a lowering that
    // reads its constants in the wrong order. Ascending keeps the pair a `[lo, hi)` node wants,
    // and none of them is zero, which a modulus would refuse.
    //
    // A value its parameter's own declared constraint refuses gives way
    // to the parameter's example, its declared default: `octaves` is
    // bounded to 64, and the ascending 101 would make the node's
    // program a refusal to compile rather than a program of the node.
    use polydat::dsl::factory::ConstArg;
    let pick = |p: &polydat::dsl::registry::ParamSpec, arg: ConstArg, text: String| {
        let refused = p.constraint.is_some_and(|c| c.check(&arg, p.name).is_err());
        if refused && !p.example.is_empty() {
            p.example.to_string()
        } else {
            text
        }
    };
    let mut nth_u64 = 0u64;
    let mut nth_f64 = 0u64;
    for p in sig.params {
        match p.slot_type {
            SlotType::Wire => args.push(wire.into()),
            SlotType::ConstU64 | SlotType::ConstVecU64 | SlotType::ConstVec => {
                nth_u64 += 1;
                let v = 99 + nth_u64;
                args.push(pick(p, ConstArg::Int(v), v.to_string()));
            }
            SlotType::ConstF64 | SlotType::ConstVecF64 => {
                nth_f64 += 1;
                let v = nth_f64 as f64;
                args.push(pick(p, ConstArg::Float(v), format!("{v:.1}")));
            }
            SlotType::ConstStr => args.push("\"test\"".into()),
            SlotType::ConstBool => args.push(pick(p, ConstArg::Bool(true), "true".into())),
        }
    }
    if args.is_empty() && sig.is_variadic() {
        args.push(wire.into());
    }
    Some(format!("{}({})", sig.name, args.join(", ")))
}

/// The programs over a declared input: `decl` declares it, `wire`
/// names it in every synthesized call, and the hand-written cases
/// (which are over `cycle`) are included only when asked.
pub fn programs_over(decl: &str, wire: &str, with_overrides: bool) -> Vec<(String, String)> {
    use polydat::dsl::registry;
    let (csv, jsonl, txt) = fixtures();
    let overrides = overrides(&csv, &jsonl, &txt);
    let mut out = Vec::new();
    for sig in &registry::registry() {
        if sig.category == registry::FuncCategory::RealData || sig.name.starts_with("__") {
            continue;
        }
        let src = match (overrides.get(sig.name), synthesized_call(sig, wire)) {
            (Some(s), _) if with_overrides => s.clone(),
            (Some(_), _) => continue,
            (None, Some(call)) => format!("{decl}\nout := {call}"),
            (None, None) => continue,
        };
        out.push((sig.name.to_string(), src));
    }
    // By name, whatever order the modules linked in, so the pinned
    // matrix does not move when a module is added.
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}
