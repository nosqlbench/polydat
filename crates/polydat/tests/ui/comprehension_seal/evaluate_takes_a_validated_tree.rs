// The comprehension seal (comprehension_forms.md §9.6): an evaluator
// takes the `Validated` only `validate` produces, not a bare tree. Must
// not compile.
use polydat::iteration::comprehension::runtime::evaluate_indexed;
use polydat::iteration::comprehension::source::Source;
use polydat::iteration::comprehension::Comprehension;
use polydat::kernel::interp::NoScope;
fn main() {
    let tree = Comprehension::clause("k", Source::Literal { values: Vec::new() });
    let _ = evaluate_indexed(&tree, &NoScope::new());
}
