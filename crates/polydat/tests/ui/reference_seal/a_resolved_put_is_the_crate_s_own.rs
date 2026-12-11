// The reference seal (engines.md §3.5): the kernel's hook that puts a
// resolved reference is a supertrait method callable on `dyn Kernel`,
// so it takes a seal only the crate can make. A host cannot put a
// reference resolved on a kernel of one program through it on a kernel
// of another. Must not compile.
fn main() {
    let a = polydat::dsl::compile::compile("input x\ny := x + 1\n", &polydat::dsl::compile::CompileOptions::default()).unwrap();
    let mut b =
        polydat::dsl::compile::compile("input p\ninput q\nr := p * q\n", &polydat::dsl::compile::CompileOptions::default()).unwrap();
    let x = a.coordinate("x").unwrap();
    b.put_resolved(x, 5);
}
