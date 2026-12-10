// The comprehension seal (comprehension_forms.md §9.6): an `ir::Program`
// is built only by the compiler, from a validated tree. Its constructor
// is private to the IR modules. Must not compile.
use polydat::iteration::comprehension::ir::{Op, Program};
fn main() {
    let _ = Program::new(vec![Op::Dispense]);
}
