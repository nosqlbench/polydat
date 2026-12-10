// The reference seal (engines.md §3.5): a reference describes an input
// of the kernel that resolved it and writes nothing by itself, so one
// resolved on a kernel of one program cannot be put on a kernel of
// another. No public method of a kernel takes one. Must not compile.
fn main() {
    let a = polydat::dsl::compile::compile_polydat_kernel("input x\ny := x + 1\n").unwrap();
    let mut b =
        polydat::dsl::compile::compile_polydat_kernel("input p\ninput q\nr := p * q\n").unwrap();
    let x = a.coordinate("x").unwrap();
    b.put(x, 5);
}
