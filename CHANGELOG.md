# Changelog

All notable changes to `flashspec-asm-kernel` are recorded here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [Semantic Versioning](https://semver.org/).

## [0.1.3] - 2026-12-06

Performance fixes in the entry point and the bindings, and a corrected
benchmark story. The C ABI (`FLASHSPEC_ASM_ABI_VERSION = 1`), the Python API
and the AVX2 kernel are unchanged.

### Fixed
- **`residual_dist()` re-ran the CPU feature check on every call.** Three
  `CPUID` instructions and an `XGETBV` per call; under a hypervisor `CPUID`
  traps, and at small vocabulary sizes the check cost more than the kernel.
  The decision is now made once and cached (relaxed atomics, so concurrent
  first calls are safe). The README's entry-point table times 0.1.2 against
  this release.
- **Python call overhead.** The bindings built three `ctypes.POINTER` objects
  per call; they now pass buffer addresses directly (`c_void_p`). Argument
  validation and its `ValueError` contract are unchanged.
- **The README credited the speedup over C to the wrong cause.** The C loop is
  slow because its float sum must be evaluated in order (8 dependent scalar
  `vaddss` per iteration); the kernel reorders the sum across lanes. The same C
  compiled with `-fassociative-math -fno-signed-zeros -fno-trapping-math` is
  about as fast as the kernel. ADR 0006 records the correction; ADR 0001 and
  ADR 0004 are marked as superseded in part.

### Added
- `bench/bench_kernels.c` and `bench/run_bench.py`: a C benchmark driver with
  interleaved rounds, a reordered-sum C baseline, the public entry point, an
  optional published release (`--published VERSION`), errors against a
  float64 reference, and stored JSON results with platform and commit.
- `scripts/render_bench.py`: generates the README's benchmark tables from a
  stored result; `tests/test_readme_bench.py` fails when they are stale or when
  the README's sentences about them no longer hold in the data.
- `tests/test_baseline_codegen.py`: checks the compiler code shapes the README
  describes, with GCC at `-march=x86-64-v3`.
- Tests for offset views into larger buffers and repeated dispatch calls.
- README: install and usage section, accuracy table, results from Python, and
  results from two machines (a WSL2 laptop and a GitHub-hosted runner), each
  generated from its stored file.

### Removed
- `bench/bench_harness.py`, which could not reproduce the table it was cited
  for. The old result files stay in `bench/results/` as history.

## [0.1.2] - 2026-10-15

Argument validation in the Python bindings. The C ABI
(`FLASHSPEC_ASM_ABI_VERSION = 1`), the library and the kernel are
unchanged; only `flashspec_asm_kernel/flashspec_asm.py` changed.

### Fixed
- **`out=` is never silently replaced by a copy.** `residual_dist` used to
  convert a non-float32 or non-contiguous `out` with `np.ascontiguousarray`,
  so the result went into a temporary copy and the caller's buffer was left
  untouched. It now raises `ValueError` unless `out` is a writeable,
  C-contiguous float32 `ndarray` of shape `(V,)`.
- **Out-of-bounds read and write in `residual_dist_c_baseline`.** It passed
  `len(p)` as the length without checking `q` or `out`. A shorter `q` was
  read past its end. A too-short `out` was written past its end, and an `out`
  of another dtype received raw float32 bit patterns. Both wrappers now share
  one validation step.
- `residual_dist` and `residual_dist_c_baseline` raise `ValueError` if `p` and
  `q` are not 1-D, differ in length, or differ in dtype. Matching non-float32
  inputs (e.g. both float64) are still accepted and converted, since they are
  only read.

### Changed
- Integration docs (`docs/integration/flashspec-sampling-rejection.patch`,
  ADR 0005, `docs/integration/pyproject-snippet.toml`) now carry the FlashSpec
  requirements: pin `flashspec-asm-kernel>=0.1.1` with a Linux x86-64
  environment marker, catch `(ImportError, OSError)`, and route only float32
  tensors to the kernel. The patch file's hunk headers were also corrected;
  the previous version was malformed and did not apply.

## [0.1.1] - 2026-10-15

0.1.0 on PyPI is a source distribution only. Installing it never built the
shared library, so the installed package could not run anything. 0.1.1 fixes
the packaging. The C ABI (`FLASHSPEC_ASM_ABI_VERSION = 1`), the function
signatures and the AVX2 kernel are unchanged.

### Fixed
- **Binary wheel.** Release wheels are built in the
  `quay.io/pypa/manylinux2014_x86_64` container (`scripts/build_wheel.sh`)
  and run through `auditwheel repair`, tagged
  `py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64`. The library is
  loaded with ctypes, not imported as a CPython extension, so one wheel
  serves every Python 3. This replaces `build_wheel.py`, which renamed the
  file to a `linux_x86_64` tag that PyPI rejects.
- **SIGILL in the non-AVX2 fallback.** The C files were compiled with
  `-march=native`. On an AVX/AVX-512 build host, that put AVX instructions
  into `residual_dist_c`, the fallback for CPUs *without* AVX2. `make` now
  builds the C code for baseline x86-64 (`-march=x86-64 -mtune=generic`).
  `make bench-native` keeps the `-march=native` build for benchmarking.
  `scripts/check_fallback_isa.py` disassembles the shipped library and
  fails CI if any non-kernel entry point contains VEX/EVEX instructions.
- **Missing library now fails at import.** If `libflashspec_asm.so` is
  missing or cannot be loaded, `import flashspec_asm_kernel` raises
  `ImportError`. In 0.1.0 the import succeeded and the first call raised
  `OSError`. Cause: the loader wrapped `ctypes.util.find_library()`'s `None`
  in `Path("")`, i.e. `Path(".")`, which always exists, and then tried to
  dlopen `.`. The library is now loaded eagerly at import.
- **XCR0 read in CPU feature detection** (`src/cpuid.c`). XGETBV is now read
  as EDX:EAX (`"=a"`, `"=d"`) and combined. On x86-64 the `"=A"` constraint
  does not mean the EDX:EAX pair; it captured only RAX, dropping XCR0's high
  half. Results on current CPUs are unchanged, because all tested bits are
  in the low half.
- `cpu_supports_avx2()` / `cpu_supports_avx512f()` check that CPUID leaf 7
  exists before reading it. `cpu_supports_avx512f()` also requires XCR0
  bit 7 (Hi16_ZMM state), as the Intel SDM specifies.
- Source builds (sdist, `pip install .`) run `make`, so they produce a
  working install or fail loudly, never a package without a library. The
  sdist ships the sources and never a prebuilt `.so`.

### Added
- `tests/test_asm_backend.py`: tests the compiled library (dispatcher, AVX2
  kernel, C baseline, CPUID detection compared with `/proc/cpuinfo`) against
  NumPy. Before this, the test suite exercised only the reference
  implementation.
- `tests/test_packaging.py`: an install without the library, or with an
  unloadable one, raises `ImportError` at import.
- CI on every pull request: build the wheel in the manylinux container, run
  `auditwheel show`, the ISA check, and install tests in clean venvs
  (Python 3.9/3.12/3.13, plus glibc 2.17). These tests assert that the
  package and library load from site-packages and that the ASM kernel is
  the dispatched backend.
- `.github/workflows/release.yml`: manual-only publish to PyPI via trusted
  publishing (OIDC), gated on the wheel tests.

### Changed
- `bindings/python/flashspec_asm.py` re-exports `flashspec_asm_kernel`
  instead of carrying a second copy of the loader.

## [0.1.0]

Initial release (source distribution only; see 0.1.1).
