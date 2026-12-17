// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The kept elements of one stream column, in a buffer the stream owns
//! and appends to in place (carried_folds.md §4.1).
//!
//! A column is a window of a [`Store`]: a fixed-capacity buffer whose
//! positions are each written once, in order, and never again. The
//! list a slot publishes, and every list a carry's fold reads, is a view
//! of the window ([`SliceArc`]), which keeps the store alive and borrows
//! positions already written. An append writes past every written
//! position, so it never touches an element a view holds, and a reader
//! that holds the list it read keeps reading the same elements, however
//! many appends follow. Publishing the kept list therefore copies
//! nothing and allocates nothing.
//!
//! When the store is full, the window is copied into another store,
//! and the full one is kept as a spare: the next time a store fills, the
//! spare is reused when nothing holds it any more (no view of it is
//! alive, [`Arc::get_mut`]), and a new one is made otherwise. With a
//! capacity of four windows, each element is copied at most once more,
//! so an append is `O(1)` amortized, and allocates nothing once a reused
//! spare is warm.
//!
//! A position is claimed before it is written, by a compare-and-swap on
//! the store's count of written positions, so two kernels that share a
//! store (a kernel and its fork, whose columns are copies of the same
//! window) never write one position twice: the one that finds the
//! position taken copies its window into a store of its own first.
//!
//! A write that fails is undone by putting the window back as it was at
//! [`KeptColumn::begin`]: the positions it wrote stay written and are not
//! written again, so no view of them, however it was made, ever sees
//! one change.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::ast::{PortType, SliceArc, Value};

/// A fixed-capacity buffer of elements, each position written once.
struct Store<T> {
    cells: Box<[UnsafeCell<MaybeUninit<T>>]>,
    /// How many positions from 0 are claimed: each is written by the
    /// claimer right after its claim, before any view of it is made.
    written: AtomicUsize,
}

// SAFETY: a position is written once, by the one kernel whose claim of
// it succeeded (`Kept::claim`), before any view of it exists, and is
// only read after that, through a view a later write publishes; a store
// is reset only through `Arc::get_mut`, when nothing else holds it. So
// no position is read and written at once, and an element is shared
// across threads only as `T: Send + Sync` allows.
unsafe impl<T: Send + Sync> Send for Store<T> {}
unsafe impl<T: Send + Sync> Sync for Store<T> {}

impl<T> Store<T> {
    fn with_capacity(capacity: usize) -> Arc<Self> {
        Arc::new(Store {
            cells: (0..capacity)
                .map(|_| UnsafeCell::new(MaybeUninit::uninit()))
                .collect(),
            written: AtomicUsize::new(0),
        })
    }

    fn capacity(&self) -> usize {
        self.cells.len()
    }

    /// The elements at `lo..hi`, every one of them written.
    fn slice(&self, lo: usize, hi: usize) -> &[T] {
        debug_assert!(lo <= hi && hi <= self.written.load(Ordering::Relaxed));
        // SAFETY: positions below `written` are initialized and never
        // written again; `MaybeUninit<T>` and `UnsafeCell` are
        // `repr(transparent)` over `T`.
        unsafe { std::slice::from_raw_parts(self.cells.as_ptr().add(lo).cast::<T>(), hi - lo) }
    }

    /// Write `value` at `at`, a position the caller claimed.
    ///
    /// # Safety
    ///
    /// `at` was claimed by the caller and is not yet written.
    unsafe fn write(&self, at: usize, value: T) {
        // SAFETY: the caller's claim makes it the one writer of `at`, and
        // no view covers a position not yet written.
        unsafe { (*self.cells[at].get()).write(value) };
    }

    /// Drop every element and forget them: a store nothing else holds.
    fn reset(&mut self) {
        let written = std::mem::take(self.written.get_mut());
        for cell in &mut self.cells[..written] {
            // SAFETY: positions below `written` are initialized, and the
            // count is now 0, so none is dropped twice.
            unsafe { cell.get_mut().assume_init_drop() };
        }
    }
}

impl<T> Drop for Store<T> {
    fn drop(&mut self) {
        self.reset();
    }
}

/// One column's window over its store, and what undoes a failed write.
pub(super) struct Kept<T> {
    store: Arc<Store<T>>,
    /// The window: positions `start .. start + len` of `store`.
    start: usize,
    len: usize,
    /// The capacity a new store is made with, at least.
    capacity: usize,
    /// The store a roll left, reused when nothing holds it any more.
    spare: Option<Arc<Store<T>>>,
    /// The window at [`KeptColumn::begin`].
    saved: (usize, usize),
    /// The store at `begin`, when a roll has since replaced it.
    undo: Option<Arc<Store<T>>>,
}

impl<T: Clone + Send + Sync + 'static> Kept<T> {
    fn new(capacity: usize) -> Self {
        Kept {
            store: Store::with_capacity(capacity),
            start: 0,
            len: 0,
            capacity,
            spare: None,
            saved: (0, 0),
            undo: None,
        }
    }

    /// Claim `n` positions at the window's end in the current store, if
    /// it has room and no other kernel claimed them first.
    fn claim(&self, n: usize) -> bool {
        let at = self.start + self.len;
        at + n <= self.store.capacity()
            && self
                .store
                .written
                .compare_exchange(at, at + n, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
    }

    /// Copy the window into a store with room for `n` more after it: the
    /// spare when nothing else holds it, a new one otherwise.
    fn roll(&mut self, n: usize) {
        let needed = (self.len + n).max(self.capacity);
        let reusable = self.spare.take().and_then(|mut spare| {
            let unheld = spare.capacity() >= needed && Arc::get_mut(&mut spare).is_some();
            unheld.then_some(spare)
        });
        let mut next = match reusable {
            Some(mut spare) => {
                Arc::get_mut(&mut spare)
                    .expect("nothing else holds it")
                    .reset();
                spare
            }
            None => Store::with_capacity(needed.max(2 * (self.len + n))),
        };
        {
            let fresh = Arc::get_mut(&mut next).expect("a store no one else holds yet");
            for (k, value) in self
                .store
                .slice(self.start, self.start + self.len)
                .iter()
                .enumerate()
            {
                fresh.cells[k].get_mut().write(value.clone());
            }
            *fresh.written.get_mut() = self.len;
        }
        let old = std::mem::replace(&mut self.store, next);
        if self.undo.is_none() {
            self.undo = Some(old.clone());
        }
        self.spare = Some(old);
        self.start = 0;
    }

    /// Append `values`, oldest first.
    fn extend(&mut self, values: &[T]) {
        if values.is_empty() {
            return;
        }
        if !self.claim(values.len()) {
            self.roll(values.len());
            assert!(self.claim(values.len()), "a rolled store has room");
        }
        let at = self.start + self.len;
        for (k, value) in values.iter().enumerate() {
            // SAFETY: `claim` made these positions this kernel's.
            unsafe { self.store.write(at + k, value.clone()) };
        }
        self.len += values.len();
    }

    fn push(&mut self, value: T) {
        if !self.claim(1) {
            self.roll(1);
            assert!(self.claim(1), "a rolled store has room");
        }
        // SAFETY: `claim` made this position this kernel's.
        unsafe { self.store.write(self.start + self.len, value) };
        self.len += 1;
    }

    fn slice(&self, lo: usize, hi: usize) -> &[T] {
        assert!(lo <= hi && hi <= self.len, "a view within the window");
        self.store.slice(self.start + lo, self.start + hi)
    }

    /// The elements at `lo..hi` of the window as a list that borrows
    /// them, keeping the store alive.
    fn view(&self, lo: usize, hi: usize) -> SliceArc<T> {
        let slice = self.slice(lo, hi);
        let owner: Arc<dyn std::any::Any + Send + Sync> = self.store.clone();
        // SAFETY: `slice` points into `owner`'s positions below its
        // written count, which are never written again and live as long
        // as the store.
        unsafe { SliceArc::from_borrowed(owner, slice) }
    }

    fn begin(&mut self) {
        self.saved = (self.start, self.len);
        self.undo = None;
    }

    fn restore(&mut self) {
        if let Some(store) = self.undo.take() {
            self.store = store;
        }
        (self.start, self.len) = self.saved;
    }

    fn trim(&mut self, keep: usize) {
        self.undo = None;
        if self.len >= 2 * keep + 8 {
            self.start += self.len - keep;
            self.len = keep;
        }
    }
}

impl<T: Clone + Send + Sync + 'static> Clone for Kept<T> {
    /// The same window over the same store, with no spare and nothing to
    /// undo: a fork's copy, which copies the window into a store of its
    /// own at its first append that finds the next position claimed.
    fn clone(&self) -> Self {
        Kept {
            store: self.store.clone(),
            start: self.start,
            len: self.len,
            capacity: self.capacity,
            spare: None,
            saved: (self.start, self.len),
            undo: None,
        }
    }
}

/// The kept elements of one stream column: a stream's member, or a
/// product stream's accumulator leaf.
#[derive(Clone)]
pub(super) enum KeptColumn {
    U64(Kept<u64>),
    I64(Kept<i64>),
    F64(Kept<f64>),
    Bool(Kept<bool>),
    Str(Kept<Arc<str>>),
}

impl std::fmt::Debug for KeptColumn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeptColumn")
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

macro_rules! each {
    ($self:expr, $k:ident => $e:expr) => {
        match $self {
            KeptColumn::U64($k) => $e,
            KeptColumn::I64($k) => $e,
            KeptColumn::F64($k) => $e,
            KeptColumn::Bool($k) => $e,
            KeptColumn::Str($k) => $e,
        }
    };
}

impl KeptColumn {
    /// An empty column of element type `ty` for a stream that keeps
    /// `keep`: its store holds four windows, so a store fills after at
    /// least `2 × keep + 8` appends past the window a write trims to.
    pub(super) fn new(ty: PortType, keep: usize) -> Self {
        let capacity = 4 * keep + 16;
        match ty {
            PortType::U64 => KeptColumn::U64(Kept::new(capacity)),
            PortType::I64 => KeptColumn::I64(Kept::new(capacity)),
            PortType::F64 => KeptColumn::F64(Kept::new(capacity)),
            PortType::Bool => KeptColumn::Bool(Kept::new(capacity)),
            _ => KeptColumn::Str(Kept::new(capacity)),
        }
    }

    /// How many elements the window holds.
    pub(super) fn len(&self) -> usize {
        each!(self, k => k.len)
    }

    /// Append the elements of `batch`, a list of the column's type or
    /// one value of it, which the write admitted (`columns_for`).
    pub(super) fn extend(&mut self, batch: &Value) {
        match (self, batch) {
            (KeptColumn::U64(k), Value::VecU64(v)) => k.extend(v),
            (KeptColumn::I64(k), Value::VecI64(v)) => k.extend(v),
            (KeptColumn::F64(k), Value::VecF64(v)) => k.extend(v),
            (KeptColumn::Bool(k), Value::VecBool(v)) => k.extend(v),
            (KeptColumn::Str(k), Value::VecStr(v)) => k.extend(v),
            (column, one) => column.push(one),
        }
    }

    /// Append one element: a product's leaf, kept as the type's zero
    /// when it is no value of the column's type (a product with no
    /// value, carried_folds.md §14), since a list holds no `None`.
    pub(super) fn push(&mut self, value: &Value) {
        match self {
            KeptColumn::U64(k) => k.push(match value {
                Value::U64(x) => *x,
                _ => 0,
            }),
            KeptColumn::I64(k) => k.push(match value {
                Value::I64(x) => *x,
                _ => 0,
            }),
            KeptColumn::F64(k) => k.push(match value {
                Value::F64(x) => *x,
                _ => 0.0,
            }),
            KeptColumn::Bool(k) => k.push(matches!(value, Value::Bool(true))),
            KeptColumn::Str(k) => k.push(match value {
                Value::Str(s) => s.clone(),
                _ => Arc::from(""),
            }),
        }
    }

    /// The elements at `lo..hi` of the window as a list value that
    /// borrows them: one reference taken, nothing copied.
    pub(super) fn view(&self, lo: usize, hi: usize) -> Value {
        match self {
            KeptColumn::U64(k) => Value::VecU64(k.view(lo, hi)),
            KeptColumn::I64(k) => Value::VecI64(k.view(lo, hi)),
            KeptColumn::F64(k) => Value::VecF64(k.view(lo, hi)),
            KeptColumn::Bool(k) => Value::VecBool(k.view(lo, hi)),
            KeptColumn::Str(k) => Value::VecStr(k.view(lo, hi)),
        }
    }

    /// The element at `i` of the window.
    pub(super) fn at(&self, i: usize) -> Value {
        match self {
            KeptColumn::U64(k) => Value::U64(k.slice(i, i + 1)[0]),
            KeptColumn::I64(k) => Value::I64(k.slice(i, i + 1)[0]),
            KeptColumn::F64(k) => Value::F64(k.slice(i, i + 1)[0]),
            KeptColumn::Bool(k) => Value::Bool(k.slice(i, i + 1)[0]),
            KeptColumn::Str(k) => Value::Str(k.slice(i, i + 1)[0].clone()),
        }
    }

    /// Note the window as it is before a write, for [`Self::restore`].
    pub(super) fn begin(&mut self) {
        each!(self, k => k.begin())
    }

    /// Put the window back as it was at [`Self::begin`]: a failed write.
    pub(super) fn restore(&mut self) {
        each!(self, k => k.restore())
    }

    /// After a write that succeeded: narrow the window to the last `keep`
    /// once it holds twice that and more, so the window moves each
    /// element once.
    pub(super) fn trim(&mut self, keep: usize) {
        each!(self, k => k.trim(keep))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f64s(v: &Value) -> Vec<f64> {
        match v {
            Value::VecF64(s) => s.to_vec(),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_held_view_keeps_its_elements_across_appends_and_rolls() {
        let mut c = KeptColumn::new(PortType::F64, 2);
        c.extend(&Value::VecF64(SliceArc::from_vec(vec![1.0, 2.0])));
        let held = c.view(0, 2);
        for i in 0..200 {
            c.begin();
            c.push(&Value::F64(f64::from(i)));
            c.trim(2);
        }
        assert_eq!(f64s(&held), vec![1.0, 2.0]);
        let n = c.len();
        assert_eq!(f64s(&c.view(n - 2, n)), vec![198.0, 199.0]);
    }

    #[test]
    fn a_restored_write_leaves_the_window_and_never_rewrites_a_position() {
        let mut c = KeptColumn::new(PortType::U64, 1);
        c.extend(&Value::U64(7));
        c.begin();
        // Within the store's room, so the write claims positions of it.
        c.extend(&Value::VecU64(SliceArc::from_vec((0..5).collect())));
        let during = c.view(0, c.len());
        c.restore();
        assert_eq!(c.len(), 1);
        assert_eq!(c.at(0), Value::U64(7));
        c.begin();
        c.push(&Value::U64(8));
        assert_eq!(c.at(1), Value::U64(8));
        match during {
            Value::VecU64(s) => assert_eq!(s[1], 0),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn two_copies_of_one_window_append_apart() {
        let mut a = KeptColumn::new(PortType::Str, 4);
        a.push(&Value::Str(Arc::from("x")));
        let mut b = a.clone();
        a.push(&Value::Str(Arc::from("a")));
        b.push(&Value::Str(Arc::from("b")));
        assert_eq!(a.at(1), Value::Str(Arc::from("a")));
        assert_eq!(b.at(1), Value::Str(Arc::from("b")));
        assert_eq!(b.at(0), Value::Str(Arc::from("x")));
    }
}
