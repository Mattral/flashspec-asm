# ADR 0006 — Corrected C Baseline Analysis and Profiling Scope

**Status:** Accepted (supersedes the "weaknesses" analysis in ADR 0004 and
qualifies the profiling conclusion in ADR 0001)
**Release:** 0.1.3

---

## Context

ADR 0004 explained the kernel's lead over the C baseline with two compiler
weaknesses: a scalar horizontal reduction at the end of pass 1, and a scalar
`vdivss` in pass 2. Re-reading the compiler output and re-measuring showed
that explanation does not hold, and that ADR 0001's profiling measured more
than the kernel replaces.

## Findings

### 1. The C loop is slow because its float sum must stay in order

`gcc -O3 -march=native -S src/shim.c` (GCC 13.3) vectorises the subtract and
the clamp of pass 1 to 8-wide `ymm` operations, but then adds the 8 clamped
values into `sum` one at a time: 8 dependent scalar `vaddss` instructions in
**every** iteration. Without `-ffast-math` or `-fassociative-math`, C requires
the floating-point sum to be evaluated in source order, so the compiler may not
split it across lanes. The loop is bound by the latency of that addition chain.

The hand-written kernel keeps 8 partial sums in `ymm4` and combines them once
at the end. It reorders the sum, which is exactly what the compiler is not
allowed to do on its own.

The two weaknesses named in ADR 0004 each run once per call, not once per
element, so they cannot explain a multiple-times speedup:

- the final horizontal reduction runs once per call in both versions;
- both versions compute one scalar reciprocal (`vdivss`) per call. GCC's pass 2
  is already a vectorised `vmulps` by the broadcast reciprocal.

### 2. The compiler matches the kernel when allowed to reorder

The same, unmodified `residual_dist_c` compiled with
`-fassociative-math -fno-signed-zeros -fno-trapping-math` is vectorised with
`vaddps` accumulators and runs at about the kernel's speed. The README's
generated tables show both, from `bench/results/*.json`, and
`tests/test_baseline_codegen.py` checks the instruction-level claims above
with the GCC that runs the tests (`-march=x86-64-v3`, so AVX2 without
AVX-512 on every host). Clang 18 behaves differently but no better: without
reassociation it does not vectorise this loop at all.

Reordering changes rounding. The kernel's 8-lane sum is in fact *closer* to
the float64 reference than the in-order sum at large vocabulary sizes (the
README's accuracy table).

### 3. Phase 0 measured `exp()`, not only the kernel's work

`bench/profile_phase0.py` times `residual_distribution` as: `exp()` of the full
`(B, γ, V)` log-probability tensors, a gather at the rejection position, then
clamp, sum and normalise of a `(B, V)` slice. The kernel replaces only the last
three steps on one row. Most of the 92.5% figure is the `exp()` over every
draft position. It also excludes the model forward passes, which dominate a
real decoding step, and greedy decoding never computes the residual at all.

### 4. The public entry point re-ran CPUID on every call

Up to 0.1.2, `residual_dist()` called `cpu_supports_avx2()` on every call
(three `CPUID` instructions and an `XGETBV`). Under a hypervisor `CPUID` traps,
and the check cost more than the kernel at small vocabulary sizes (the README's
entry-point table times both). 0.1.3 caches the result.

## Decision

- Correct the README: the speedup over plain C comes from reordering the sum.
  Compare against the reordered-C baseline as well as the in-order one.
- Generate every benchmark number in the README from stored JSON
  (`bench/run_bench.py` → `scripts/render_bench.py`), with a staleness test.
- Keep ADR 0001 and ADR 0004 as written, marked as superseded in part by this
  ADR, so the history of the reasoning stays visible.
- Cache the dispatch decision; pass buffer addresses directly in the bindings.

## Consequences

- The project's claim becomes narrower and accurate: a correct, tested AVX2
  kernel that matches the best the compiler can do with reordering allowed, is
  more accurate than the in-order sum, and documents why.
- Future kernel work (more accumulators, AVX-512, accurate summation for large
  vocabularies) is measured against the reordered-C baseline, not the in-order
  one.
