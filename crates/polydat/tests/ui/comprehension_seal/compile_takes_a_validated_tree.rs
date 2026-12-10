// The comprehension seal (comprehension_forms.md §9.6): the IR compiler
// takes the `Validated` only `validate` produces, not a bare tree. Must
// not compile.
use polydat::iteration::comprehension::ir::compile;
use polydat::iteration::comprehension::source::Source;
use polydat::iteration::comprehension::Comprehension;
fn main() {
    let tree = Comprehension::clause("k", Source::Literal { values: Vec::new() });
    let _ = compile(&tree);
}
