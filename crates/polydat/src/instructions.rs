// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The instructions this thread retires in user space, counted by the
//! processor, for `polydat perf`.
//!
//! On Linux the counter is a `perf_event` (`perf_event_open(2)`): the
//! hardware instruction counter of the calling thread, kernel and
//! hypervisor excluded, read the way `perf stat -e instructions:u`
//! reads it. A count is a property of the code a cycle runs, not of the
//! machine's load, so two runs of one binary agree on it to a fraction
//! of a percent where their times differ by several. Where there is no
//! counter (another system, a container without the event, a
//! `kernel.perf_event_paranoid` that refuses it) [`Counter::open`]
//! answers `None`, and nothing counts.

/// A started-and-stopped count of the calling thread's user-space
/// instructions.
pub struct Counter {
    #[cfg(target_os = "linux")]
    fd: libc::c_int,
}

#[cfg(target_os = "linux")]
mod sys {
    /// `struct perf_event_attr` as of `PERF_ATTR_SIZE_VER0`, the first
    /// 64 bytes, which every kernel with the call accepts.
    #[repr(C)]
    pub(super) struct Attr {
        pub(super) kind: u32,
        pub(super) size: u32,
        pub(super) config: u64,
        pub(super) sample_period: u64,
        pub(super) sample_type: u64,
        pub(super) read_format: u64,
        pub(super) flags: u64,
        pub(super) wakeup_events: u32,
        pub(super) bp_type: u32,
        pub(super) config1: u64,
    }

    /// `PERF_TYPE_HARDWARE`.
    pub(super) const TYPE_HARDWARE: u32 = 0;
    /// `PERF_COUNT_HW_INSTRUCTIONS`.
    pub(super) const COUNT_INSTRUCTIONS: u64 = 1;
    /// The flags: `disabled`, `exclude_kernel` and `exclude_hv`.
    pub(super) const FLAGS: u64 = 1 | (1 << 5) | (1 << 6);
    /// `PERF_FLAG_FD_CLOEXEC`.
    pub(super) const FD_CLOEXEC: libc::c_ulong = 8;
    /// `PERF_EVENT_IOC_ENABLE`, `_IO('$', 0)`.
    pub(super) const IOC_ENABLE: libc::c_ulong = 0x2400;
    /// `PERF_EVENT_IOC_DISABLE`, `_IO('$', 1)`.
    pub(super) const IOC_DISABLE: libc::c_ulong = 0x2401;
    /// `PERF_EVENT_IOC_RESET`, `_IO('$', 3)`.
    pub(super) const IOC_RESET: libc::c_ulong = 0x2403;
}

#[cfg(target_os = "linux")]
impl Counter {
    /// The calling thread's instruction counter, stopped at zero, or
    /// `None` where the system has none to give.
    pub fn open() -> Option<Counter> {
        let attr = sys::Attr {
            kind: sys::TYPE_HARDWARE,
            size: std::mem::size_of::<sys::Attr>() as u32,
            config: sys::COUNT_INSTRUCTIONS,
            sample_period: 0,
            sample_type: 0,
            read_format: 0,
            flags: sys::FLAGS,
            wakeup_events: 0,
            bp_type: 0,
            config1: 0,
        };
        // SAFETY: `attr` is a valid `perf_event_attr` of the size it
        // states, alive for the call; pid 0 and cpu -1 name the calling
        // thread on any processor, and group -1 none.
        let fd = unsafe {
            libc::syscall(
                libc::SYS_perf_event_open,
                &attr as *const sys::Attr,
                0 as libc::pid_t,
                -1 as libc::c_int,
                -1 as libc::c_int,
                sys::FD_CLOEXEC,
            )
        };
        let fd = libc::c_int::try_from(fd).ok().filter(|&fd| fd >= 0)?;
        Some(Counter { fd })
    }

    /// Zero the count and start counting.
    pub fn start(&self) {
        // SAFETY: `fd` is this counter's open perf event.
        unsafe {
            libc::ioctl(self.fd, sys::IOC_RESET as _, 0);
            libc::ioctl(self.fd, sys::IOC_ENABLE as _, 0);
        }
    }

    /// Stop counting, and the count since [`Self::start`]; `None` when
    /// the count cannot be read.
    pub fn stop(&self) -> Option<u64> {
        let mut count = 0u64;
        // SAFETY: `fd` is this counter's open perf event, and `count`
        // is the eight bytes a read of one without a read format fills.
        let read = unsafe {
            libc::ioctl(self.fd, sys::IOC_DISABLE as _, 0);
            libc::read(
                self.fd,
                (&mut count as *mut u64).cast::<libc::c_void>(),
                std::mem::size_of::<u64>(),
            )
        };
        (read == std::mem::size_of::<u64>() as isize).then_some(count)
    }
}

#[cfg(target_os = "linux")]
impl Drop for Counter {
    fn drop(&mut self) {
        // SAFETY: `fd` is this counter's, closed once.
        unsafe {
            libc::close(self.fd);
        }
    }
}

#[cfg(not(target_os = "linux"))]
impl Counter {
    /// No counter on this system.
    pub fn open() -> Option<Counter> {
        None
    }

    /// Never reached: there is no counter to start.
    pub fn start(&self) {}

    /// Never reached: there is no counter to stop.
    pub fn stop(&self) -> Option<u64> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::Counter;

    /// Where the system gives a counter, more work counts more
    /// instructions, and a stopped count does not move.
    #[test]
    fn a_counter_counts_the_work_between_start_and_stop() {
        let Some(counter) = Counter::open() else {
            eprintln!("no instruction counter on this system; nothing to check");
            return;
        };
        let work = |n: u64| {
            counter.start();
            let mut x = 0u64;
            for i in 0..n {
                x = std::hint::black_box(x.wrapping_mul(31).wrapping_add(i));
            }
            std::hint::black_box(x);
            counter.stop().expect("a count")
        };
        let small = work(1_000);
        let large = work(100_000);
        assert!(large > small * 10, "{small} then {large}");
    }
}
