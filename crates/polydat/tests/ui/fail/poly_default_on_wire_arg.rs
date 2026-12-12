#[polydat::polydat_node(category = Math)]
fn f(a: u64, #[poly_default(SIZE)] size: u64) -> u64 { a + size }
const SIZE: u64 = 8;
fn main() {}
