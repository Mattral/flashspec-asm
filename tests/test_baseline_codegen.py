"""Check the README's explanation of the C baseline against the real compiler.

ADR 0006: at -O3 the compiler vectorises the clamp of pass 1 but must keep
the float sum in source order, so the vectorised loop adds its 8 lanes into
``sum`` with 8 dependent scalar ``vaddss``. With reassociation allowed it
uses a ``vaddps`` ymm accumulator instead, which is what the AVX2 kernel does
by hand. If a compiler ever changes this, these tests fail and the README's
explanation must be revisited.

The claim is about GCC (what CI and the release wheel use), so the tests call
``gcc`` explicitly and are skipped without it. ``-march=x86-64-v3`` (AVX2, no
AVX-512) keeps the output the same on every build host.
"""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REASSOC = ["-fassociative-math", "-fno-signed-zeros", "-fno-trapping-math"]

pytestmark = pytest.mark.skipif(
    shutil.which("gcc") is None or platform.machine() not in {"x86_64", "AMD64"},
    reason="needs gcc targeting x86-64",
)


def _function_asm(extra: list[str]) -> str:
    cmd = [
        "gcc", "-O3", "-march=x86-64-v3", "-fPIC", f"-I{ROOT / 'include'}",
        *extra, "-S", str(ROOT / "src" / "shim.c"), "-o", "-",
    ]
    text = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    match = re.search(r"^residual_dist_c:\n(.*?)^\s*\.size\s+residual_dist_c", text, re.S | re.M)
    assert match, "residual_dist_c not found in the compiler output"
    return match.group(1)


def _blocks(asm: str) -> dict[str, list[str]]:
    """Split a function into basic blocks keyed by their local label."""
    blocks: dict[str, list[str]] = {"entry": []}
    current = "entry"
    for line in asm.splitlines():
        label = re.match(r"^(\.L\w+):", line)
        if label:
            current = label.group(1)
            blocks[current] = []
        else:
            blocks[current].append(line.strip())
    return blocks


def _vector_loop_scalar_adds(asm: str) -> int:
    """Most scalar vaddss in one block that also does 8-wide ymm work."""
    best = 0
    for lines in _blocks(asm).values():
        if any("ymm" in line for line in lines):
            best = max(best, sum(line.startswith("vaddss") for line in lines))
    return best


def test_in_order_sum_adds_eight_lanes_one_by_one():
    asm = _function_asm([])
    assert _vector_loop_scalar_adds(asm) >= 8
    assert not re.search(r"vaddps\s.*ymm", asm), "the in-order build should not sum in ymm lanes"


def test_reordered_sum_uses_a_vector_accumulator():
    asm = _function_asm(REASSOC)
    assert re.search(r"vaddps\s.*ymm", asm), "reassociation should give a ymm accumulator"
    assert _vector_loop_scalar_adds(asm) < 8


@pytest.mark.parametrize("extra", [[], REASSOC], ids=["in-order", "reordered"])
def test_normalise_pass_is_one_reciprocal_then_vector_multiply(extra):
    # ADR 0004 blamed a per-element divide. Both builds compute the
    # reciprocal outside the vector loops (GCC versions differ in how many
    # copies of that scalar divide they emit on separate paths) and
    # normalise with a vmulps loop; there is no vector divide at all.
    asm = _function_asm(extra)
    assert re.search(r"vmulps\s.*ymm", asm)
    assert not re.search(r"vdivps", asm)
    for label, lines in _blocks(asm).items():
        if any("ymm" in line for line in lines):
            assert not any(line.startswith("vdivss") for line in lines), label
