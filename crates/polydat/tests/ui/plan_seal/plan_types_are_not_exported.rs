// The plan seal (engines.md §3.5): the plans an Assigner and an
// Accessor work out for their kernel are the crate's own, and no path
// outside it names them. Must not compile.
use polydat::kernel::{PutPlan, ReadPlan, RegisterPutPlan};
fn main() {
    let _: Option<(PutPlan, ReadPlan, RegisterPutPlan)> = None;
}
