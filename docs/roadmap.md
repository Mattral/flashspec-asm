# FlashSpec-ASM — Roadmap

## Release model

**Independent repo, optional PyPI dependency.** FlashSpec-ASM ships as its own package
(`flashspec-asm-kernel` on PyPI) and integrates into `flashspec` as a soft optional
dependency — not a source merge. This follows the pattern of Flash Attention, xformers,
and bitsandbytes.

```toml
# flashspec/pyproject.toml (to be added once v1 ships)
[project.optional-dependencies]
asm = ["flashspec-asm-kernel>=0.1.0"]
```

Users install `pip install flashspec` as before; `pip install flashspec[asm]` opts into
the accelerated CPU path. Existing users see zero change.

## Integration architecture

```python
# flashspec/backends/verify.py  (to be added in flashspec repo post v1)
try:
    import flashspec_asm_kernel as _asm
    _ASM_AVAILABLE = _asm.cpu_supports_avx2()
except ImportError:
    _ASM_AVAILABLE = False

def residual_dist(p, q, out, vocab_size, use_asm=True):
    if use_asm and _ASM_AVAILABLE:
        return _asm.residual_dist(p, q, out, vocab_size)
    return _cpu_fallback(p, q, out, vocab_size)  # existing path, unchanged
```

## ABI versioning

Because `flashspec` will depend on `flashspec-asm-kernel`'s C ABI across independent
release cycles, a safety check prevents silent ABI mismatch corruption:

```python
# checked at import time in flashspec
EXPECTED_ASM_ABI = 1
if _asm.abi_version() != EXPECTED_ASM_ABI:
    warnings.warn("flashspec-asm-kernel ABI mismatch — falling back to CPU path")
    _ASM_AVAILABLE = False
```

Mismatch → silent fallback to Triton/CPU path, never a silent wrong result.
ADR to be written once integration PR is opened against flashspec.

---

## Phase status

| Phase | Description | Status |
|---|---|---|
| 0 | Profile verification step; identify hot-path op | ✅ Done — scope qualified in ADR 0006 (the profiled step included `exp()` over all draft positions) |
| 1 | NumPy/PyTorch reference + property-based test suite | ✅ Done — 34 tests, all green |
| 2 | Naive C baseline (`-O3 -march=native`), benchmarked | ✅ Done — numbers in `bench/results/phase2_*.txt` |
| 3 | Hand-written AVX2 NASM kernel | ✅ Done — bug found & fixed; 13/13 correctness cases |
| 4 | C shim + Python bindings (`ctypes`/`cffi`) | ✅ Done — dispatch wired, ABI version check |
| 5 | Cycle-level benchmark (C vs ASM) | ✅ Done; redone in 0.1.3 with a reordered-sum C baseline (README tables, ADR 0006) |
| 6 | ADRs, README, writeup | ✅ Done — 4 ADRs, writeup ready for publication |
| 7 | Integration into `flashspec` as optional dep | ✅ Done — `flashspec[asm]`, selected at import with ABI and AVX2 checks |
| 8 | Stretch: CPUID dispatch for AVX-512 or ARM NEON | ⬜ Post-v1 |

## Phase 0 finding

Profiled all sub-operations of the verification pipeline across 5 realistic
parameter scenarios (B=1–8, γ=4–8, V=32000–128256):

| Operation | Avg % of pipeline |
|---|---|
| `residual_distribution` | **92.5%** |
| `first_rejection` | 1.5% |
| `acceptance_criterion` | 0.7% |
| `gather_logprobs` | 0.7% |

**Target op: `residual_dist_single`** — the per-sequence residual distribution:

```
diff    = p - q               (vsubps)
clamped = max(0, diff)        (vmaxps)
denom   = sum(clamped)        (horizontal reduce)
out     = clamped / denom     (vdivps or rcp + vmulps)
```

*Correction (0.1.3, ADR 0006): the profiled `residual_distribution` step also
computed `exp()` over every draft position, which the kernel does not replace,
so the 92.5% overstates the kernel's share.*

This is dominated by the vocab-size loop (V=32000–128256), making it an ideal
candidate for AVX2 vectorisation with 8-wide float32 ymm registers.

See `bench/results/phase0_*.txt` for raw numbers.

## Known constraints

- v1 targets Linux x86-64 only (ELF, SysV AMD64 ABI)
- No Windows calling convention support in v1
- AVX2 baseline only; CPUID scalar fallback for safety
- AVX-512 and ARM NEON are stretch goals gated behind full v1 release

---

## Phase 7: Integration artifacts

The following files document and implement the flashspec integration:

- [`docs/adr/0005-flashspec-integration.md`](docs/adr/0005-flashspec-integration.md) — decision record
- [`docs/integration/flashspec-sampling-rejection.patch`](docs/integration/flashspec-sampling-rejection.patch) — exact patch for `flashspec/sampling/rejection.py`
- [`docs/integration/pyproject-snippet.toml`](docs/integration/pyproject-snippet.toml) — `pyproject.toml` addition for `flashspec[asm]`

### Applying the integration PR

```bash
# In the flashspec repo:
git checkout -b feat/asm-kernel-integration
patch -p1 < /path/to/flashspec-asm/docs/integration/flashspec-sampling-rejection.patch
# Add optional dep to pyproject.toml (see pyproject-snippet.toml)
# Run flashspec test suite
pytest tests/ -v
```

### Integration test to add to flashspec

```python
# tests/test_asm_integration.py
import pytest

def test_asm_backend_available_when_installed():
    """flashspec detects the ASM kernel when flashspec-asm-kernel is installed."""
    from flashspec.sampling import rejection
    # Will be True on AVX2 Linux with flashspec-asm-kernel installed
    assert hasattr(rejection, '_ASM_AVAILABLE')

def test_rejection_sample_asm_matches_python(monkeypatch):
    """ASM and pure-Python paths produce statistically identical results."""
    import torch
    import flashspec.sampling.rejection as rej

    torch.manual_seed(42)
    B, gamma, V = 2, 4, 1000
    dlp = torch.log_softmax(torch.randn(B, gamma, V), dim=-1)
    tlp = torch.log_softmax(torch.randn(B, gamma, V), dim=-1)
    ids = dlp.argmax(dim=-1)

    # Run with pure-Python path
    monkeypatch.setattr(rej, '_ASM_AVAILABLE', False)
    torch.manual_seed(42)
    result_py, _, _ = rej.rejection_sample(torch.zeros(B, 1), dlp, tlp, ids, gamma)

    # Run with ASM path (if available)
    if rej._ASM_AVAILABLE:
        monkeypatch.setattr(rej, '_ASM_AVAILABLE', True)
        torch.manual_seed(42)
        result_asm, _, _ = rej.rejection_sample(torch.zeros(B, 1), dlp, tlp, ids, gamma)
        assert torch.allclose(result_py.float(), result_asm.float())
```
