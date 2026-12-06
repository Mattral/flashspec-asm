/*
 * FlashSpec-ASM — C shim (Phase 2 naive baseline + Phase 4 ABI boundary)
 *
 * Two roles:
 *   1. Phase 2: naive C implementation of residual_dist. Benchmarks build
 *      it -O3 -march=native (`make bench-native`); that is the baseline the
 *      ASM kernel must beat. The shipped library builds it for baseline
 *      x86-64 (`make`), because it is also the fallback on non-AVX2 CPUs.
 *   2. Phase 4: thin wrapper around the ASM kernel that handles stack
 *      alignment, CPUID dispatch, and the ABI versioning check.
 *
 * Build (see Makefile):
 *   shipped:   cc -O3 -march=x86-64 -mtune=generic -fPIC -c src/shim.c ...
 *   benchmark: cc -O3 -march=native -fPIC -c src/shim.c ...
 *
 * ABI: System V AMD64. This file is compiled by cc, not assembled by NASM,
 * so calling conventions are handled by the compiler.
 */

#include "flashspec_asm.h"
#include <stdint.h>
#include <math.h>

/* -------------------------------------------------------------------------
 * ABI version — bump when the C signature changes
 * flashspec checks this at import time and falls back on mismatch.
 * ------------------------------------------------------------------------- */
int abi_version(void) {
    return FLASHSPEC_ASM_ABI_VERSION;
}

/* -------------------------------------------------------------------------
 * Phase 2: naive C baseline
 *
 * Intentionally simple: let -O3 -march=native auto-vectorise.
 * This is the honest compiler-optimised baseline for the benchmark.
 * Do NOT hand-optimise this function — it defeats the comparison.
 *
 * This is ALSO the runtime fallback when the CPU lacks AVX2, so the shipped
 * build must compile it without -march=native: no AVX/AVX-512 instructions
 * may appear here. scripts/check_fallback_isa.py enforces that in CI.
 * ------------------------------------------------------------------------- */
void residual_dist_c(
    const float* restrict p,
    const float* restrict q,
    float*       restrict out,
    int64_t      V
) {
    /* Pass 1: diff = max(0, p - q); accumulate sum */
    float sum = 0.0f;
    for (int64_t v = 0; v < V; ++v) {
        float diff = p[v] - q[v];
        float clamped = diff > 0.0f ? diff : 0.0f;
        out[v] = clamped;
        sum   += clamped;
    }

    /* Denom guard — matches reference_op.py _DENOM_GUARD = 1e-9 */
    if (sum < 1e-9f) sum = 1e-9f;

    /* Pass 2: normalise */
    float inv_sum = 1.0f / sum;
    for (int64_t v = 0; v < V; ++v) {
        out[v] *= inv_sum;
    }
}

/* -------------------------------------------------------------------------
 * Phase 4: dispatch wrapper
 *
 * Calls the AVX2 kernel if supported, falls back to residual_dist_c.
 * Stack is guaranteed 16-byte aligned by the SysV ABI at the call site;
 * the shim does not need to realign before calling the ASM kernel.
 *
 * The CPU feature check runs once and is cached. Up to 0.1.2 it ran on
 * every call: three CPUID instructions and an XGETBV. Under a hypervisor
 * (WSL2, cloud VMs, CI runners) CPUID traps to the hypervisor, and the
 * check cost more than the kernel itself at small vocabulary sizes.
 * The result cannot change while the process runs, so caching is exact.
 * Relaxed atomics: concurrent first calls may each run the check once,
 * all store the same value, and no thread reads a torn or racy int.
 * ------------------------------------------------------------------------- */
static int avx2_dispatch = -1;   /* -1 unknown, 0 C fallback, 1 AVX2 */

static int use_avx2(void) {
    int state = __atomic_load_n(&avx2_dispatch, __ATOMIC_RELAXED);
    if (state < 0) {
        state = cpu_supports_avx2() ? 1 : 0;
        __atomic_store_n(&avx2_dispatch, state, __ATOMIC_RELAXED);
    }
    return state;
}

void residual_dist(
    const float* restrict p,
    const float* restrict q,
    float*       restrict out,
    int64_t      V
) {
    if (use_avx2()) {
        residual_dist_avx2(p, q, out, V);
    } else {
        residual_dist_c(p, q, out, V);
    }
}
