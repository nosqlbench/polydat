// The reference seal (engines.md §3.5): a register coordinate's or an
// extern's reference resolved on a kernel of one program cannot be
// written through on a kernel of another, alone or as a list. Must not
// compile.
fn main() {
    let a = polydat::dsl::compile::compile("input w: reg128\nextern e: u64 = 1\ny := reg_lane_i64(w, 0)\nz := e + 1\n", &polydat::dsl::compile::CompileOptions::default())
    .unwrap();
    let mut b = polydat::dsl::compile::compile("input p\nr := p + 1\n", &polydat::dsl::compile::CompileOptions::default()).unwrap();
    let w = a.register_coordinate("w").unwrap();
    let e = a.extern_ref("e").unwrap();
    b.put_register(w, polydat::ast::Bits128([1, 2]));
    b.set(e, polydat::ast::Value::U64(3)).unwrap();
    b.assign(&[e.to(polydat::ast::Value::U64(3))]).unwrap();
}
