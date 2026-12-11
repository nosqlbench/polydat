// The plan seal (engines.md §3.5): a read plan, which pure native hands
// to native code as its unit list, is made and read by the kernel's own
// sealed hooks. A host cannot make one, or hand one kernel's to
// another. Must not compile.
fn main() {
    let mut a = polydat::dsl::compile::compile("input x\ny := x + 1\n", &polydat::dsl::compile::CompileOptions::default()).unwrap();
    let y = a.output("y").unwrap();
    let plan = a.plan_read(&[y]);
    let mut into = Vec::new();
    a.read_planned(&plan, &mut into);
}
