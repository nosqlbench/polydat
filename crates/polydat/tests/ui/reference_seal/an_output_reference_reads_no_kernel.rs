// The reference seal (engines.md §3.5): an output's reference resolved
// on a kernel of one program cannot be read on a kernel of another.
// Must not compile.
fn main() {
    let a = polydat::dsl::compile::compile_polydat_kernel("input x\ny := x + 1\n").unwrap();
    let mut b =
        polydat::dsl::compile::compile_polydat_kernel("input p\ninput q\nr := p * q\n").unwrap();
    let y = a.output("y").unwrap();
    let _ = b.read(y);
}
