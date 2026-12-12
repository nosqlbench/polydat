#[polydat::polydat_node(category = Math)]
fn f(a: &[&str], b: &[&str], c: &[&str]) -> u64 { (a.len() + b.len() + c.len()) as u64 }
fn main() {}
