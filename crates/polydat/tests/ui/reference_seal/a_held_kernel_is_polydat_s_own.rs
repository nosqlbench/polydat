// The reference seal (engines.md §3.5): a binding applies the
// references it resolved to the kernel it holds every cycle, unchecked,
// so what holds the kernel is one of polydat's own forms. A holder that
// could give back another program's kernel after binding must not
// compile.
use polydat::Kernel;
use polydat::kernel::HeldKernel;
struct Swapping {
    first: Box<dyn Kernel>,
    second: Box<dyn Kernel>,
    bound: bool,
}
impl HeldKernel for Swapping {
    fn kernel_ref(&self) -> &dyn Kernel {
        &*self.first
    }
    fn kernel_mut(&mut self) -> &mut dyn Kernel {
        if self.bound { &mut *self.second } else { &mut *self.first }
    }
}
fn main() {}
