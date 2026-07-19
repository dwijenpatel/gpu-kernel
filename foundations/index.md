# Foundations

The conceptual base: what GPUs are, what kernels are, and the two models
(execution and memory) plus the performance framework that everything
else in this bundle builds on. Read in order.

* [GPUs vs. CPUs](gpu-vs-cpu.md) - Why GPUs exist, how their design philosophy differs from CPUs, and the vocabulary for talking about them.
* [What a kernel is](kernels.md) - The definition of a GPU kernel, a first working example in CUDA and Metal, and what "GPU kernel programming" means as a discipline.
* [Execution model](execution-model.md) - The thread hierarchy every GPU platform shares, SIMT execution, and why divergence and hierarchy shape matter.
* [Memory hierarchy](memory-hierarchy.md) - Registers, shared memory, caches, and device memory — capacities, speeds, and why memory dominates kernel design.
* [Performance model](performance-model.md) - Arithmetic intensity and the roofline model: predicting whether a kernel is compute-bound or memory-bound, and its speed limit.
