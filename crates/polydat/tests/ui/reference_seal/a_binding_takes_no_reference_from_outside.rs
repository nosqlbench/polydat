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

    // Likewise a register coordinate's and an extern's reference.
    let c = polydat::dsl::compile::compile("input w: reg128\nextern e: u64 = 1\ny := reg_lane_i64(w, 0)\nz := e + 1\n", &polydat::dsl::compile::CompileOptions::default()).unwrap();
    let mut d = polydat::dsl::compile::compile("input v: reg128\nextern f: u64 = 1\ny := reg_lane_i64(v, 0)\nz := f + 1\n", &polydat::dsl::compile::CompileOptions::default()).unwrap();
    let w = c.register_coordinate("w").unwrap();
    let e = c.extern_ref("e").unwrap();
    let drive = Assigner::bind(d.as_mut(), &[], &["v"], &["f"]).unwrap();
    drive.registers()[0] = w;
    drive.externs()[0] = e;
}
