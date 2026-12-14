// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A kernel's per-cycle state in cache lines of its own.
//!
//! A kernel writes its slot buffer, its `None` mask and its per-step
//! records on every cycle. Each is a small heap array, and two small
//! arrays allocated one after the other, on the thread that built the
//! kernels, can share a cache line: one kernel's array beside another
//! kernel's, or beside the program's shared step table every kernel of
//! the program reads. Two kernels that run on two threads then pass the
//! line between their cores on every write (false sharing), and a fiber
//! runs at half its speed or less, by where the allocator happened to
//! put the arrays (`polydat run --fibers 2`, measured with `perf c2c`:
//! one kernel's `clean` record beside the program's step table).
//!
//! [`Lines`] keeps such an array in whole cache lines no other
//! allocation shares, so a kernel's per-cycle writes never reach a line
//! another kernel or the program reads. A kernel's core struct is
//! aligned to the same lines (`#[repr(align(128))]`) for its scalar
//! state (the epoch, the current step, a read's failure flag). Every
//! engine keeps its per-cycle state so: the compiled engines' slot
//! buffers and per-step records, and the interpreter's output values
//! (one array per node), clean flags, inputs and gathered inputs. The
//! interpreter found a fiber at 2 to 3 times its own cost per cycle
//! beside another, by placement, before its state was kept so.

use std::alloc::Layout;
use std::ptr::NonNull;

/// The span [`Lines`] keeps to itself: two 64-byte cache lines, since a
/// core's adjacent-line prefetcher fetches lines in pairs.
pub(crate) const LINE: usize = 128;

/// A fixed-length array of `T` in cache lines no other allocation
/// shares: aligned to 128 bytes, two 64-byte cache lines, and its size
/// a multiple of them. It reads and writes as a slice, as a `Vec<T>` of
/// its length does, and owns its elements as one does; it does not
/// grow.
pub struct Lines<T> {
    ptr: NonNull<T>,
    len: usize,
}

// SAFETY: `Lines` owns its elements as a `Box<[T]>` would.
unsafe impl<T: Send> Send for Lines<T> {}
// SAFETY: shared access hands out `&[T]` only.
unsafe impl<T: Sync> Sync for Lines<T> {}

impl<T> Lines<T> {
    /// The allocation of `len` elements: whole lines, aligned to them.
    /// `None` for no bytes, which allocates nothing.
    fn layout(len: usize) -> Option<Layout> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .expect("a kernel array fits");
        if bytes == 0 {
            return None;
        }
        let align = LINE.max(align_of::<T>());
        Some(
            Layout::from_size_align(bytes.div_ceil(align) * align, align)
                .expect("a kernel array fits"),
        )
    }

    /// The array of the `len` elements `make` gives, in order.
    fn from_fn(len: usize, mut make: impl FnMut(usize) -> T) -> Self {
        let Some(layout) = Self::layout(len) else {
            // No bytes to hold: no allocation, and a zero-sized `T`'s
            // elements are made and owned as a `Vec` of them would be.
            for i in 0..len {
                std::mem::forget(make(i));
            }
            return Self {
                ptr: NonNull::dangling(),
                len,
            };
        };
        // SAFETY: the layout has a non-zero size.
        let raw = unsafe { std::alloc::alloc(layout) }.cast::<T>();
        let Some(ptr) = NonNull::new(raw) else {
            std::alloc::handle_alloc_error(layout)
        };
        // Written one by one, with the count kept so far, so a panic in
        // `make` drops what was written and frees the allocation.
        let mut partial = Partial {
            ptr,
            written: 0,
            layout,
        };
        for i in 0..len {
            let value = make(i);
            // SAFETY: `i` is within the allocation of `len` elements, and
            // not yet written.
            unsafe { ptr.as_ptr().add(i).write(value) };
            partial.written = i + 1;
        }
        std::mem::forget(partial);
        Self { ptr, len }
    }

    /// `len` copies of `value`.
    pub fn filled(len: usize, value: T) -> Self
    where
        T: Clone,
    {
        Self::from_fn(len, |_| value.clone())
    }

    /// Append `value`, moving the elements into a new allocation one
    /// element longer. For a kernel's build, which adds an entry at
    /// most once; an array a cycle writes never grows.
    pub(crate) fn push(&mut self, value: T) {
        let old = std::mem::take(self);
        let len = old.len;
        let old = std::mem::ManuallyDrop::new(old);
        let mut value = Some(value);
        *self = Self::from_fn(len + 1, |i| {
            if i < len {
                // SAFETY: each of the old array's `len` elements is read
                // once, here, and the old array is not dropped, so none is
                // dropped twice; its allocation is freed below.
                unsafe { old.ptr.as_ptr().add(i).read() }
            } else {
                value.take().expect("one element appended")
            }
        });
        if let Some(layout) = Self::layout(len) {
            // SAFETY: the old array was allocated with this layout, and
            // its elements were moved out above.
            unsafe { std::alloc::dealloc(old.ptr.as_ptr().cast(), layout) };
        }
    }

    /// A copy of `items`.
    pub fn from_slice(items: &[T]) -> Self
    where
        T: Clone,
    {
        Self::from_fn(items.len(), |i| items[i].clone())
    }
}

/// An allocation [`Lines::from_fn`] is filling: what a panic in the
/// filling drops and frees.
struct Partial<T> {
    ptr: NonNull<T>,
    written: usize,
    layout: Layout,
}

impl<T> Drop for Partial<T> {
    fn drop(&mut self) {
        // SAFETY: the first `written` elements were written, and the
        // allocation was made with `layout`; the filling is abandoned,
        // so nothing else drops or frees them.
        unsafe {
            std::ptr::drop_in_place(std::ptr::slice_from_raw_parts_mut(
                self.ptr.as_ptr(),
                self.written,
            ));
            std::alloc::dealloc(self.ptr.as_ptr().cast(), self.layout);
        }
    }
}

impl<T> Drop for Lines<T> {
    fn drop(&mut self) {
        // SAFETY: the first `len` elements were written in `from_fn`
        // and are dropped once, here.
        unsafe {
            std::ptr::drop_in_place(std::ptr::slice_from_raw_parts_mut(
                self.ptr.as_ptr(),
                self.len,
            ))
        };
        if let Some(layout) = Self::layout(self.len) {
            // SAFETY: allocated in `from_fn` with this layout: the length
            // is the one it allocated for.
            unsafe { std::alloc::dealloc(self.ptr.as_ptr().cast(), layout) };
        }
    }
}

impl<T> std::ops::Deref for Lines<T> {
    type Target = [T];

    #[inline(always)]
    fn deref(&self) -> &[T] {
        // SAFETY: `len` elements were written in `from_fn`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<T> std::ops::DerefMut for Lines<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: `len` elements were written in `from_fn`, and `&mut self`
        // is the only access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<'a, T> IntoIterator for &'a Lines<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, T> IntoIterator for &'a mut Lines<T> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl<T: Clone> Clone for Lines<T> {
    fn clone(&self) -> Self {
        Self::from_slice(self)
    }
}

impl<T> Default for Lines<T> {
    fn default() -> Self {
        Self::from_fn(0, |_| unreachable!("an empty array makes no element"))
    }
}

impl<T> From<Vec<T>> for Lines<T> {
    fn from(items: Vec<T>) -> Self {
        let mut items = items.into_iter();
        Self::from_fn(items.len(), |_| {
            items.next().expect("as many elements as the vector held")
        })
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for Lines<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An array is in lines of its own: its start is line-aligned, and
    /// it reads, writes and clones as the slice it holds.
    #[test]
    fn an_array_keeps_lines_of_its_own() {
        for len in [0usize, 1, 3, 16, 17, 100] {
            let mut a = Lines::filled(len, 7u64);
            if len > 0 {
                assert_eq!(a.as_ptr() as usize % LINE, 0, "{len}");
                a[len - 1] = 9;
            }
            let b = a.clone();
            assert_eq!(&*b, &*a);
            // An empty array allocates nothing, so only a filled one's
            // copy is storage of its own.
            if len > 0 {
                assert_ne!(b.as_ptr(), a.as_ptr());
            }
            assert_eq!(b.len(), len);
        }
        let flags = Lines::from(vec![true, false, true]);
        assert_eq!(&*flags, &[true, false, true]);
        assert_eq!(flags.as_ptr() as usize % LINE, 0);
    }

    /// An array of values that own storage drops each of them once, when
    /// it is dropped and when one is replaced, and its copy owns copies.
    #[test]
    fn an_array_owns_its_elements() {
        let shared = std::sync::Arc::new(5u64);
        {
            let mut a = Lines::filled(4, shared.clone());
            assert_eq!(std::sync::Arc::strong_count(&shared), 5);
            let b = a.clone();
            assert_eq!(std::sync::Arc::strong_count(&shared), 9);
            a[0] = std::sync::Arc::new(6);
            assert_eq!(std::sync::Arc::strong_count(&shared), 8);
            drop(b);
            assert_eq!(std::sync::Arc::strong_count(&shared), 4);
            let moved = Lines::from(vec![shared.clone(), shared.clone()]);
            assert_eq!(moved.len(), 2);
            assert_eq!(std::sync::Arc::strong_count(&shared), 6);
        }
        assert_eq!(std::sync::Arc::strong_count(&shared), 1);
    }

    /// A push moves the elements into lines of their own one element
    /// longer, keeping each element once, from an empty array too.
    #[test]
    fn a_push_moves_the_elements_and_appends_one() {
        let shared = std::sync::Arc::new(5u64);
        let mut a: Lines<std::sync::Arc<u64>> = Lines::default();
        for len in 1..=20 {
            a.push(shared.clone());
            assert_eq!(a.len(), len);
            assert_eq!(a.as_ptr() as usize % LINE, 0);
            assert_eq!(std::sync::Arc::strong_count(&shared), len + 1);
        }
        drop(a);
        assert_eq!(std::sync::Arc::strong_count(&shared), 1);
    }
}
