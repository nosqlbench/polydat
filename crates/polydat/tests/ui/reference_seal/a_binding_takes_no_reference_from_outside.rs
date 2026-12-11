// The reference seal (engines.md §3.5): an Assigner or an Accessor
// resolves its references on the kernel it holds, by name, and the
// references it reports are copies. A reference resolved on a kernel of
// another program cannot be placed among them. Must not compile.
use polydat::kernel::Assigner;
fn main() {
    let a = polydat::dsl::compile::compile("input x\ny := x + 1\n", &polydat::dsl::compile::CompileOptions::default()).unwrap();
    let mut b =
        polydat::dsl::compile::compile("input p\ninput q\nr := p * q\n", &polydat::dsl::compile::CompileOptions::default()).unwrap();
    let x = a.coordinate("x").unwrap();
    let drive = Assigner::bind(b.as_mut(), &["p"], &[], &[]).unwrap();
    drive.coordinates()[0] = x;
}
