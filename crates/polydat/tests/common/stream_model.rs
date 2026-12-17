// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A Rust model of a `shared` stream's denotation across kernels
//! (carried_folds.md §3.11): which elements its state holds, in the
//! order they were applied, after a script of appends, commits, drops,
//! reads and ends over a tree of kernels.
//!
//! The model is the design's rules, written out: the declaring kernel's
//! appends are applied at once; a writer's appends wait in its outbox;
//! a commit publishes the outbox and applies the inbox; a drop publishes
//! the outbox and applies nothing; a read of the stream applies the
//! inbox; the end applies the inbox and then refuses a commit's publish
//! and discards and counts a drop's. A contribution is applied once, as
//! one write, so a fold over the stream is the fold of the elements in
//! the order the model holds them.

use std::collections::HashMap;

/// The model of the stdlib's Welford step, operation for operation as
/// `reducers.polydat` writes it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Welford {
    pub n: u64,
    pub mean: f64,
    pub m2: f64,
}

impl Welford {
    pub const EMPTY: Welford = Welford {
        n: 0,
        mean: 0.0,
        m2: 0.0,
    };

    pub fn step(self, v: f64) -> Welford {
        let n = self.n + 1;
        let d = v - self.mean;
        let mean = self.mean + d / (n as f64);
        Welford {
            n,
            mean,
            m2: self.m2 + d * (v - mean),
        }
    }

    pub fn of(values: &[f64]) -> Welford {
        values.iter().fold(Welford::EMPTY, |w, &v| w.step(v))
    }

    /// `welford_of(x)`: the accumulator of one sample.
    pub fn one(x: f64) -> Welford {
        Welford {
            n: 1,
            mean: x,
            m2: 0.0,
        }
    }

    /// `welford_merge(a, b)`, operation for operation.
    pub fn merge(self, b: Welford) -> Welford {
        let a = self;
        let n = a.n + b.n;
        let d = b.mean - a.mean;
        let nf = if n > 0 { n as f64 } else { 1.0 };
        let mean = a.mean + d * (b.n as f64) / nf;
        let m2 = a.m2 + b.m2 + d * d * (a.n as f64) * (b.n as f64) / nf;
        let pick = |both: f64, am: f64, bm: f64| {
            if a.n == 0 {
                bm
            } else if b.n == 0 {
                am
            } else {
                both
            }
        };
        Welford {
            n,
            mean: pick(mean, a.mean, b.mean),
            m2: pick(m2, a.m2, b.m2),
        }
    }

    /// The lift of a batch: each sample's accumulator merged in, in
    /// order, from `self`.
    pub fn lifted(self, values: &[f64]) -> Welford {
        values.iter().fold(self, |w, &v| w.merge(Welford::one(v)))
    }
}

/// One instance of a distributed stream's sum and Welford, in the
/// model: what a kernel built under the scope accumulates since its last
/// publish.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DistAcc {
    pub sum: f64,
    pub w: Welford,
    pub n: u64,
}

impl DistAcc {
    pub const EMPTY: DistAcc = DistAcc {
        sum: 0.0,
        w: Welford::EMPTY,
        n: 0,
    };

    /// The lift of a batch of raw elements into this accumulation.
    pub fn lift(self, values: &[f64]) -> DistAcc {
        DistAcc {
            sum: values.iter().fold(self.sum, |a, x| a + x),
            w: self.w.lifted(values),
            n: self.n + values.len() as u64,
        }
    }

    /// Another accumulation combined into this one.
    pub fn combine(self, b: DistAcc) -> DistAcc {
        DistAcc {
            sum: self.sum + b.sum,
            w: self.w.merge(b.w),
            n: self.n + b.n,
        }
    }
}

/// One `shared` stream of `f64`, with every writer's outbox.
#[derive(Debug, Default, Clone)]
pub struct SharedModel {
    /// The elements applied, in the order they were.
    pub applied: Vec<f64>,
    /// Contributions published and not yet applied, in publish order.
    pub inbox: Vec<Vec<f64>>,
    /// Each writer's appends since its last publish.
    pub outboxes: HashMap<String, Vec<f64>>,
    pub ended: bool,
    /// Contributions a drop published after the end.
    pub dropped: u64,
    /// Contributions applied.
    pub contributions: u64,
}

impl SharedModel {
    /// The declaring kernel's append: the inbox, then the batch.
    pub fn owner_append(&mut self, batch: &[f64]) -> Result<(), ()> {
        self.apply_inbox();
        if self.ended {
            return Err(());
        }
        self.applied.extend(batch);
        Ok(())
    }

    /// A writer's append, to its outbox.
    pub fn append(&mut self, writer: &str, batch: &[f64]) {
        self.outboxes
            .entry(writer.to_string())
            .or_default()
            .extend(batch);
    }

    fn take(&mut self, writer: &str) -> Vec<f64> {
        self.outboxes.remove(writer).unwrap_or_default()
    }

    /// A writer's commit: its outbox published and the inbox applied;
    /// refused after the end when the outbox holds anything.
    pub fn commit(&mut self, writer: &str) -> Result<(), ()> {
        let out = self.take(writer);
        if out.is_empty() {
            return Ok(());
        }
        if self.ended {
            self.outboxes.insert(writer.to_string(), out);
            return Err(());
        }
        self.inbox.push(out);
        self.apply_inbox();
        Ok(())
    }

    /// A writer's drop: its outbox published, nothing applied.
    pub fn drop_writer(&mut self, writer: &str) {
        let out = self.take(writer);
        if out.is_empty() {
            return;
        }
        if self.ended {
            self.dropped += 1;
        } else {
            self.inbox.push(out);
        }
    }

    /// A read of the stream by any kernel: the inbox applied.
    pub fn read(&mut self) {
        self.apply_inbox();
    }

    /// The declaring kernel's end: the inbox applied, then the end.
    pub fn end(&mut self) {
        self.apply_inbox();
        self.ended = true;
    }

    fn apply_inbox(&mut self) {
        for c in std::mem::take(&mut self.inbox) {
            self.applied.extend(c);
            self.contributions += 1;
        }
    }

    /// The fold of `f64_add` over the stream.
    pub fn total(&self) -> f64 {
        self.applied.iter().fold(0.0, |a, x| a + x)
    }

    /// The stream's count.
    pub fn count(&self) -> u64 {
        self.applied.len() as u64
    }

    /// The products of a segmented sum by `split: n == size`: the
    /// element that finds `size` in the open segment opens the next, and
    /// the end flushes a non-empty open segment.
    pub fn segments(&self, size: u64) -> Vec<f64> {
        let mut out = Vec::new();
        let (mut open, mut n) = (0.0, 0);
        for &x in &self.applied {
            if n == size {
                out.push(open);
                (open, n) = (0.0, 0);
            }
            open += x;
            n += 1;
        }
        if self.ended && n > 0 {
            out.push(open);
        }
        out
    }

    /// The last `keep` elements.
    pub fn kept(&self, keep: usize) -> Vec<f64> {
        let lo = self.applied.len().saturating_sub(keep);
        self.applied[lo..].to_vec()
    }

    /// A child's appends to its own stream, folded by `feeder`, whose
    /// closed segments' sums go to the child's outbox as they close
    /// (carried_folds.md §3.11.6).
    pub fn feed(&mut self, writer: &str, feeder: &mut Feeder, batch: &[f64]) {
        for &x in batch {
            if feeder.n == feeder.size {
                self.append(writer, &[feeder.open]);
                (feeder.open, feeder.n) = (0.0, 0);
            }
            feeder.open += x;
            feeder.n += 1;
        }
    }

    /// The end of the child's scope (its drop, `release_child`, or the
    /// end of its own stream): its open segment, when it holds an
    /// element, goes to its outbox as its last product, and the segment
    /// starts again.
    pub fn end_feeder(&mut self, writer: &str, feeder: &mut Feeder) {
        if feeder.n > 0 {
            self.append(writer, &[feeder.open]);
        }
        (feeder.open, feeder.n) = (0.0, 0);
    }
}

/// A child's segmented sum by `split: n == size` over a stream of its
/// own, whose products feed a `shared` stream of the scope
/// (carried_folds.md §3.11.6): the element that finds `size` in the
/// open segment opens the next.
#[derive(Debug, Clone)]
pub struct Feeder {
    pub size: u64,
    /// The open segment's sum, and how many elements it holds.
    pub open: f64,
    pub n: u64,
}

impl Feeder {
    pub fn new(size: u64) -> Self {
        Feeder {
            size,
            open: 0.0,
            n: 0,
        }
    }
}
