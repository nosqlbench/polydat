// The comprehension seal (comprehension_forms.md §9.6): a `Validated`
// has no public field, so naming one does not build it. Must not
// compile.
use polydat::iteration::comprehension::source::Source;
use polydat::iteration::comprehension::{Comprehension, Validated, ValidationReport};
fn main() {
    let tree = Comprehension::clause("k", Source::Literal { values: Vec::new() });
    let _ = Validated {
        tree,
        report: ValidationReport {
            warnings: Vec::new(),
        },
    };
}
