/*
 * FlashSpec-ASM benchmark driver (C, no Python in the timed path).
 *
 * Each implementation lives in its own shared object built from the
 * unmodified repository sources (see `make bench-build`):
 *
 *   build/bench/strict.so   src/shim.c at -O3 -march=native            -> residual_dist_c
 *   build/bench/reassoc.so  same source, plus -fassociative-math
 *                           -fno-signed-zeros -fno-trapping-math        -> residual_dist_c
 *   both                    src/kernel_avx2.asm                        -> residual_dist_avx2
 *   strict.so               src/shim.c dispatcher (public entry point) -> residual_dist
 *
 * The objects are loaded with RTLD_LOCAL so their identical symbol names
 * do not collide.
 *
 * Method: for every vocabulary size, the implementations are timed in
 * interleaved rounds (A B C A B C ...) so that clock-frequency drift hits
 * all of them alike. One sample is the mean time of a batch of calls; the
 * batch is sized so that one sample lasts at least ~200 us. Output is one
 * JSON object per (implementation, V) on stdout; bench/run_bench.py adds the
 * platform record and stores the file.
 *
 * Usage: bench_kernels <strict.so> <reassoc.so> <published.so | -> <rounds> <V> [<V> ...]
 *
 * <published.so> is an optional library from a released wheel; its public
 * dispatcher is timed as "dispatch_published" for before/after comparison.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef void (*kernel_fn)(const float *, const float *, float *, int64_t);

struct impl {
    const char *name;
    kernel_fn fn;
    double *samples;
};

static double now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e9 + (double)t.tv_nsec;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double quantile(const double *sorted, int n, double q) {
    double pos = q * (n - 1);
    int lo = (int)floor(pos), hi = (int)ceil(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

/* Inputs: softmax of standard normals (seeded xorshift + Box-Muller), the
 * same shape of distribution the earlier benchmark used. */
static uint64_t rng_state;
static double uniform01(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return ((rng_state >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}
static void softmax_normals(float *x, int64_t V) {
    double *z = malloc(sizeof(double) * (size_t)V), mx = -INFINITY, s = 0.0;
    for (int64_t i = 0; i < V; ++i) {
        z[i] = sqrt(-2.0 * log(uniform01())) * cos(6.283185307179586 * uniform01());
        if (z[i] > mx) mx = z[i];
    }
    for (int64_t i = 0; i < V; ++i) { z[i] = exp(z[i] - mx); s += z[i]; }
    for (int64_t i = 0; i < V; ++i) x[i] = (float)(z[i] / s);
    free(z);
}

static kernel_fn load(void *handle, const char *symbol) {
    kernel_fn fn = (kernel_fn)dlsym(handle, symbol);
    if (!fn) { fprintf(stderr, "missing symbol %s: %s\n", symbol, dlerror()); exit(2); }
    return fn;
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s strict.so reassoc.so published.so|- rounds V [V ...]\n", argv[0]);
        return 2;
    }
    void *strict = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    void *reassoc = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    if (!strict || !reassoc) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    void *published = NULL;
    if (strcmp(argv[3], "-") != 0) {
        published = dlopen(argv[3], RTLD_NOW | RTLD_LOCAL);
        if (!published) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    }
    int rounds = atoi(argv[4]);

    struct impl impls[] = {
        {"c_strict", load(strict, "residual_dist_c"), NULL},
        {"c_reassoc", load(reassoc, "residual_dist_c"), NULL},
        {"asm_avx2", load(strict, "residual_dist_avx2"), NULL},
        /* The public entry point: CPU feature dispatch, then the kernel. */
        {"dispatch", load(strict, "residual_dist"), NULL},
        {"dispatch_published", NULL, NULL},
    };
    int n_impl = (int)(sizeof impls / sizeof impls[0]);
    if (published) impls[n_impl - 1].fn = load(published, "residual_dist");
    else n_impl -= 1;

    for (int a = 5; a < argc; ++a) {
        int64_t V = atoll(argv[a]);
        size_t bytes = sizeof(float) * (size_t)V + 64;
        float *p = aligned_alloc(64, bytes), *q = aligned_alloc(64, bytes);
        float *out = aligned_alloc(64, bytes);
        rng_state = 0x9E3779B97F4A7C15ULL ^ (uint64_t)V;
        softmax_normals(p, V);
        softmax_normals(q, V);

        /* Double-precision reference for the accuracy columns. */
        double *ref = malloc(sizeof(double) * (size_t)V), denom = 0.0;
        for (int64_t i = 0; i < V; ++i) {
            double d = (double)p[i] - (double)q[i];
            ref[i] = d > 0.0 ? d : 0.0;
            denom += ref[i];
        }
        for (int64_t i = 0; i < V; ++i) ref[i] /= denom;

        /* Batch size: enough calls for one sample to last >= ~200 us. */
        impls[0].fn(p, q, out, V);
        double t0 = now_ns();
        for (int i = 0; i < 20; ++i) impls[0].fn(p, q, out, V);
        double per_call = (now_ns() - t0) / 20.0;
        int batch = (int)fmax(1.0, ceil(200000.0 / fmax(per_call, 1.0)));

        for (int k = 0; k < n_impl; ++k) {
            impls[k].samples = malloc(sizeof(double) * (size_t)rounds);
            for (int w = 0; w < 50; ++w) impls[k].fn(p, q, out, V); /* warm-up */
        }
        for (int r = 0; r < rounds; ++r) {
            for (int k = 0; k < n_impl; ++k) {
                double start = now_ns();
                for (int b = 0; b < batch; ++b) impls[k].fn(p, q, out, V);
                impls[k].samples[r] = (now_ns() - start) / batch;
            }
        }

        for (int k = 0; k < n_impl; ++k) {
            impls[k].fn(p, q, out, V);
            double max_abs = 0.0, total = 0.0;
            for (int64_t i = 0; i < V; ++i) {
                double e = fabs((double)out[i] - ref[i]);
                if (e > max_abs) max_abs = e;
                total += out[i];
            }
            qsort(impls[k].samples, (size_t)rounds, sizeof(double), cmp_double);
            printf("{\"impl\": \"%s\", \"V\": %lld, \"rounds\": %d, \"calls_per_sample\": %d, "
                   "\"median_ns\": %.3f, \"p10_ns\": %.3f, \"p90_ns\": %.3f, "
                   "\"max_abs_err_vs_f64\": %.6e, \"sum_minus_one\": %.6e}\n",
                   impls[k].name, (long long)V, rounds, batch,
                   quantile(impls[k].samples, rounds, 0.5),
                   quantile(impls[k].samples, rounds, 0.1),
                   quantile(impls[k].samples, rounds, 0.9), max_abs, total - 1.0);
            free(impls[k].samples);
        }
        free(ref); free(p); free(q); free(out);
    }
    return 0;
}
