# Guides

* [Compilation Levels](compilation.md) - The interpreter, the closure tier, the hybrid kernel, and native code: features and trade-offs.
* [Embedding Polydat](embedding.md) - What a host owns and what polydat owns, the APIs for compiling, driving, sharing, and extending a kernel, and the extension points.
* [Questions a host asks](host_questions.md) - How values cross a scope boundary, answered by running a parent scope and a child bound under it: what a constant does, what a per-cycle value does, what a child holds when it is constructed, and what to carry across a boundary when a host needs a fact before the first cycle.
* [Engine-ladder performance](performance.md) - One typed graph and one tile measured on all four engines, with the measurement contract, correctness gate, and benchmark commands.
* [Porting to 0.10.0](porting_to_0_10_0.md) - The 0.10.0 release notes as a host reads them, covering every change since 0.9.0: what stops compiling and its fix, the behavior that changes quietly, the new capabilities, and the known issues.
* [Porting to 0.11.0](porting_to_0_11_0.md) - The 0.11.0 release notes as a host reads them, covering every change since 0.10.0: what stops compiling and its fix, the behavior that changes quietly, the new capabilities, and the known issues.
* [Porting to 0.12.0](porting_to_0_12_0.md) - The 0.12.0 release notes as a host reads them, covering every change since 0.11.0: what stops compiling and its fix, the behavior that changes quietly, the new capabilities, and the known issues.
* [Porting to 0.13.0](porting_to_0_13_0.md) - The 0.13.0 release notes as a host reads them, covering every change since 0.12.0: what stops compiling and its fix, the behavior that changes quietly, the new capabilities, and the known issues.
* [Porting to 0.3.2](porting_to_0_3_2.md) - Every surface change from 0.3.1: the renames a host applies, the type change that fails elsewhere, and the decisions polydat stopped making for a host.
* [Porting to 0.5.0](porting_to_0_5_0.md) - The 0.5.0 release notes as a host reads them: breaking changes and fixes, deprecated healing writes and their replacements, quiet corrections, and known issues.
* [Porting to 0.6.0](porting_to_0_6_0.md) - The 0.6.0 release notes as a host reads them, covering every change since the published 0.5.0: what stops compiling and its fix, the behavior that changes quietly, the new capabilities, and the known issues.
* [Porting to 0.8.0](porting_to_0_8_0.md) - The 0.8.0 release notes as a host reads them, covering every change since the published 0.7.0: what stops compiling and its fix, the behavior that changes quietly, the new capabilities, and the known issues.
* [Porting to 0.9.0](porting_to_0_9_0.md) - The 0.9.0 release notes as a host reads them, covering every change since 0.8.2: what stops compiling and its fix, the behavior that changes quietly, the new capabilities, and the known issues.
* [Releasing polydat](releasing.md) - How a release chooses its version, the porting guide every minor release ships, and the steps of a release, including raising the internal dependency requirements so a host's lockfile picks up every crate the release publishes.
