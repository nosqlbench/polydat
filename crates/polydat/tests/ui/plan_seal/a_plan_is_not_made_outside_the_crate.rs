// The plan seal (engines.md §3.5): a supertrait's methods are callable
// on `dyn Kernel` from any crate, so each of the kernel's own hooks
// takes a seal only the crate can make. A host cannot work out a plan
// on one kernel to apply it to another. Must not compile.
fn main() {
    let mut a = polydat::dsl::compile::compile("input x\ny := x + 1\n", &polydat::dsl::compile::CompileOptions::default()).unwrap();
    let x = a.coordinate("x").unwrap();
    let plan = a.plan_put(&[x]);
    a.put_planned(&plan, &[5]);
}
