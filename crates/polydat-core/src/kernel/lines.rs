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
//! state (the epoch, the current step).

use std::alloc::Layout;
use std::ptr::NonNull;

/// The span [`Lines`] keeps to itself: two 64-byte cache lines, since a
/// core's adjacent-line prefetcher fetches lines in pairs.
pub(crate) const LINE: usize = 128;

/// A fixed-length array of `T` in cache lines no other allocation
/// shares ([`LINE`]-aligned, its size a multiple of [`LINE`]). It reads
/// and writes as a slice, as a `Vec<T>` of its length does; it does
/// not grow.
pub(crate) struct Lines<T: Copy> {
    ptr: NonNull<T>,
    len: usize,
}

// SAFETY: `Lines` owns its elements as a `Box<[T]>` would.
unsafe impl<T: Copy + Send> Send for Lines<T> {}
// SAFETY: shared access hands out `&[T]` only.
unsafe impl<T: Copy + Sync> Sync for Lines<T> {}

impl<T: Copy> Lines<T> {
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

    /// `len` copies of `value`.
    pub(crate) fn filled(len: usize, value: T) -> Self {
        let Some(layout) = Self::layout(len) else {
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
        for i in 0..len {
            // SAFETY: `i` is within the allocation of `len` elements.
            unsafe { ptr.as_ptr().add(i).write(value) };
        }
        Self { ptr, len }
    }

    /// A copy of `items`.
    pub(crate) fn from_slice(items: &[T]) -> Self
    where
        T: Default,
    {
        let mut lines = Self::filled(items.len(), T::default());
        lines.copy_from_slice(items);
        lines
    }
}

impl<T: Copy> Drop for Lines<T> {
    fn drop(&mut self) {
        if let Some(layout) = Self::layout(self.len) {
            // SAFETY: allocated in `filled` with this layout; `T: Copy`
            // has no drop of its own.
            unsafe { std::alloc::dealloc(self.ptr.as_ptr().cast(), layout) };
        }
    }
}

impl<T: Copy> std::ops::Deref for Lines<T> {
    type Target = [T];

    #[inline(always)]
    fn deref(&self) -> &[T] {
        // SAFETY: `len` elements were written in `filled`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: Copy> std::ops::DerefMut for Lines<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: `len` elements were written in `filled`, and `&mut self`
        // is the only access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: Copy + Default> Clone for Lines<T> {
    fn clone(&self) -> Self {
        Self::from_slice(self)
    }
}

impl<T: Copy + Default> Default for Lines<T> {
    fn default() -> Self {
        Self::filled(0, T::default())
    }
}

impl<T: Copy + Default> From<Vec<T>> for Lines<T> {
    fn from(items: Vec<T>) -> Self {
        Self::from_slice(&items)
    }
}

impl<T: Copy + std::fmt::Debug> std::fmt::Debug for Lines<T> {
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
}
