// The reference seal (engines.md §3.5): a binding is made by `bind`,
// which resolves its references on the kernel it is given; its fields
// are private, so it cannot be assembled from a kernel and references
// or a plan made elsewhere. Must not compile.
use polydat::kernel::Accessor;
fn main() {
    let mut b =
        polydat::dsl::compile::compile("input p\ninput q\nr := p * q\n", &polydat::dsl::compile::CompileOptions::default()).unwrap();
    let _ = Accessor {
        kernel: b.as_mut(),
        set: Default::default(),
    };
}
