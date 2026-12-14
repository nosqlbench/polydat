// Copyright 2024-2026 Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Where `polydat run --pin` puts its fibers: one per physical core.
//!
//! Two fibers on the two hardware threads of one core (SMT siblings)
//! share its execution units, and each runs at well under half its
//! speed alone: on the reference machine a fiber of
//! `permutation_compare`'s `lfsr` ran at 94 ns per cycle beside its
//! sibling against 39 on a core of its own. The scheduler may put two
//! fibers so when the machine is busy. `--pin` gives each fiber a CPU
//! of its own core, in the order of the CPUs the process may run on: the
//! first hardware thread of each core, the cores of one package before
//! the next, and only once every core has a fiber the second thread of
//! each, and so on, so a run with more fibers than cores still spreads
//! them evenly.
//!
//! On Linux the cores are read from `/sys/devices/system/cpu`, and each
//! fiber's thread is bound to its CPU with `sched_setaffinity(2)`. A CPU
//! whose topology cannot be read counts as a core of its own. Elsewhere
//! `--pin` places nothing: [`Placement::of`] answers `None`, and the
//! fibers run where the system puts them.

/// The CPU each fiber is bound to, by fiber.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placement {
    cpus: Vec<usize>,
}

/// One CPU the process may run on: its number, and the package and
/// core it is a hardware thread of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Cpu {
    cpu: usize,
    package: usize,
    core: usize,
}

impl Placement {
    /// The placement of `fibers` fibers, or `None` where this system
    /// places nothing (any system but Linux, or a process whose CPUs
    /// cannot be read).
    pub fn of(fibers: usize) -> Option<Placement> {
        let cpus = sys::allowed()?;
        Some(Placement::over(&cpus, fibers))
    }

    /// The placement of `fibers` fibers over `cpus`: [`spread`] of them,
    /// taken in turn, so a fiber past the last CPU shares one.
    fn over(cpus: &[Cpu], fibers: usize) -> Placement {
        let order = spread(cpus);
        Placement {
            cpus: (0..fibers)
                .filter_map(|f| order.get(f % order.len().max(1)).copied())
                .collect(),
        }
    }

    /// The CPU of fiber `fiber`.
    pub fn cpu(&self, fiber: usize) -> Option<usize> {
        self.cpus.get(fiber).copied()
    }

    /// Every fiber's CPU, by fiber.
    pub fn cpus(&self) -> &[usize] {
        &self.cpus
    }

    /// Bind the calling thread to fiber `fiber`'s CPU. `false` when the
    /// system refused, and the thread runs where it was.
    pub fn pin(&self, fiber: usize) -> bool {
        self.cpu(fiber).is_some_and(sys::pin_current)
    }
}

/// `cpus` in the order fibers take them: the first hardware thread of
/// each core, by package and then core, then the second of each, and
/// so on. Each round holds one CPU of every core that has that many.
fn spread(cpus: &[Cpu]) -> Vec<usize> {
    let mut cores: Vec<((usize, usize), Vec<usize>)> = Vec::new();
    let mut sorted = cpus.to_vec();
    sorted.sort_by_key(|c| (c.package, c.core, c.cpu));
    for c in sorted {
        match cores.last_mut() {
            Some((key, threads)) if *key == (c.package, c.core) => threads.push(c.cpu),
            _ => cores.push(((c.package, c.core), vec![c.cpu])),
        }
    }
    let rounds = cores.iter().map(|(_, t)| t.len()).max().unwrap_or(0);
    (0..rounds)
        .flat_map(|r| cores.iter().filter_map(move |(_, t)| t.get(r).copied()))
        .collect()
}

#[cfg(target_os = "linux")]
mod sys {
    use super::Cpu;

    /// The CPUs the process may run on, each with its package and core,
    /// or `None` when the set cannot be read.
    pub(super) fn allowed() -> Option<Vec<Cpu>> {
        // SAFETY: a `cpu_set_t` is plain data, and all zeros is the
        // empty set.
        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        // SAFETY: the set is this function's own, of the size passed.
        let read =
            unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) };
        if read != 0 {
            return None;
        }
        let topology = |cpu: usize, what: &str| -> Option<usize> {
            std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/{what}"))
                .ok()?
                .trim()
                .parse()
                .ok()
        };
        let cpus: Vec<Cpu> = (0..libc::CPU_SETSIZE as usize)
            // SAFETY: `cpu` is below the set's size.
            .filter(|&cpu| unsafe { libc::CPU_ISSET(cpu, &set) })
            .map(|cpu| {
                match (
                    topology(cpu, "physical_package_id"),
                    topology(cpu, "core_id"),
                ) {
                    (Some(package), Some(core)) => Cpu { cpu, package, core },
                    // A CPU of unknown place is a core of its own.
                    _ => Cpu {
                        cpu,
                        package: usize::MAX,
                        core: cpu,
                    },
                }
            })
            .collect();
        (!cpus.is_empty()).then_some(cpus)
    }

    /// Bind the calling thread to `cpu`; `false` when refused.
    pub(super) fn pin_current(cpu: usize) -> bool {
        if cpu >= libc::CPU_SETSIZE as usize {
            return false;
        }
        // SAFETY: as in `allowed`; `cpu` is below the set's size.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_SET(cpu, &mut set);
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod sys {
    use super::Cpu;

    /// No placement on this system.
    pub(super) fn allowed() -> Option<Vec<Cpu>> {
        None
    }

    /// No placement on this system.
    pub(super) fn pin_current(_cpu: usize) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A machine of two packages of two cores, each core two hardware
    /// threads, numbered as Linux numbers them: every core's first
    /// thread, then every core's second.
    fn machine() -> Vec<Cpu> {
        let mut cpus = Vec::new();
        for (cpu, (package, core)) in [(0, 0), (0, 1), (1, 0), (1, 1)]
            .into_iter()
            .cycle()
            .take(8)
            .enumerate()
        {
            cpus.push(Cpu { cpu, package, core });
        }
        cpus
    }

    /// Fibers take a core each, one package's cores first, before any
    /// takes a second thread of a core; past every CPU they wrap.
    #[test]
    fn fibers_take_a_core_each_before_any_sibling() {
        let cpus = machine();
        assert_eq!(spread(&cpus), vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(Placement::over(&cpus, 2).cpus(), &[0, 1]);
        assert_eq!(Placement::over(&cpus, 4).cpus(), &[0, 1, 2, 3]);
        assert_eq!(Placement::over(&cpus, 5).cpus(), &[0, 1, 2, 3, 4]);
        assert_eq!(Placement::over(&cpus, 10).cpus()[8..], [0, 1]);
    }

    /// Siblings numbered next to each other (`0,1` one core) are kept
    /// apart all the same, and a process allowed only some CPUs places
    /// over those.
    #[test]
    fn siblings_are_found_by_core_not_by_number() {
        let adjacent: Vec<Cpu> = (0..6)
            .map(|cpu| Cpu {
                cpu,
                package: 0,
                core: cpu / 2,
            })
            .collect();
        assert_eq!(Placement::over(&adjacent, 3).cpus(), &[0, 2, 4]);
        assert_eq!(spread(&adjacent), vec![0, 2, 4, 1, 3, 5]);
        let some: Vec<Cpu> = adjacent.into_iter().filter(|c| c.cpu != 0).collect();
        assert_eq!(Placement::over(&some, 3).cpus(), &[1, 2, 4]);
        assert!(Placement::over(&[], 2).cpus().is_empty());
    }

    /// On Linux the process's own CPUs place every fiber, each on a CPU
    /// the process may run on, and a fiber's thread is bound to its CPU.
    #[cfg(target_os = "linux")]
    #[test]
    fn this_machine_places_and_pins() {
        let placement = Placement::of(2).expect("Linux reads its CPUs");
        assert_eq!(placement.cpus().len(), 2);
        let cpu = placement.cpu(0).expect("a CPU");
        let pinned = std::thread::spawn(move || {
            let placement = Placement { cpus: vec![cpu] };
            // SAFETY: `sched_getcpu` reads the calling thread's CPU.
            placement.pin(0) && unsafe { libc::sched_getcpu() } == cpu as i32
        })
        .join()
        .expect("the thread runs");
        assert!(pinned, "the thread runs on cpu {cpu}");
    }
}
