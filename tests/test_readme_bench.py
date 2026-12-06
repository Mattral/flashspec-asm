"""The README's benchmark section must match the stored result files.

1. Every generated block equals what scripts/render_bench.py renders from its
   source file (no stale or hand-edited numbers).
2. Every qualitative sentence the README makes about those tables still holds
   in the data, so the prose cannot drift from the numbers either.

Needs only the standard library.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"

_spec = importlib.util.spec_from_file_location("render_bench", ROOT / "scripts" / "render_bench.py")
assert _spec and _spec.loader
render_bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(render_bench)


def _sources() -> list[str]:
    return sorted({m["source"] for m in render_bench.BLOCK.finditer(README.read_text())})


def _kernels(source: str) -> dict[int, dict[str, dict]]:
    return render_bench._kernels(json.loads((ROOT / source).read_text()))


def _callers(source: str) -> dict[int, dict[str, dict]]:
    return render_bench._callers(json.loads((ROOT / source).read_text()))


def test_readme_has_generated_blocks():
    assert _sources(), "README.md lost its bench blocks"


def test_readme_blocks_are_current():
    text = README.read_text()
    assert render_bench.render_text(text) == text, "run: python scripts/render_bench.py"


def test_render_rejects_unknown_tables():
    with pytest.raises(ValueError, match="unknown table"):
        render_bench.render_block(_sources()[0], ["nope"])


def test_rounding_keeps_three_significant_figures():
    assert render_bench.sig(0.18456) == "0.185"
    assert render_bench.sig(104227.0) == "1.04e+05"
    assert render_bench.micro(104227.0) == "104 µs"
    assert render_bench.micro(29824.0) == "29.8 µs"


def test_no_unrounded_numbers_in_generated_tables():
    for block in render_bench.BLOCK.finditer(README.read_text()):
        for line in block["body"].splitlines():
            if line.startswith("|"):
                assert not re.search(r"\d\.\d{4,}", line), line


@pytest.mark.parametrize("source", _sources())
def test_claim_assembly_beats_c_as_written_at_every_size(source):
    for V, row in _kernels(source).items():
        assert row["c_strict"]["median_ns"] / row["asm_avx2"]["median_ns"] >= 1.25, V


@pytest.mark.parametrize("source", _sources())
def test_claim_lead_over_c_as_written_is_largest_in_cache(source):
    rows = _kernels(source)
    lead = {V: r["c_strict"]["median_ns"] / r["asm_avx2"]["median_ns"] for V, r in rows.items()}
    assert max(lead, key=lead.get) < max(rows)


@pytest.mark.parametrize("source", _sources())
def test_claim_assembly_is_about_level_with_reordered_c(source):
    for V, row in _kernels(source).items():
        r = row["c_reassoc"]["median_ns"] / row["asm_avx2"]["median_ns"]
        assert 0.75 <= r <= 1.33, (V, r)


@pytest.mark.parametrize("source", _sources())
def test_claim_entry_point_now_costs_what_the_kernel_costs(source):
    rows = _kernels(source)
    for V, row in rows.items():
        r = row["dispatch"]["median_ns"] / row["asm_avx2"]["median_ns"]
        assert r <= 1.15, (V, r)
    smallest = rows[min(rows)]
    if "dispatch_published" in smallest:
        # "at small sizes the check cost more than the kernel"
        extra = smallest["dispatch_published"]["median_ns"] - smallest["asm_avx2"]["median_ns"]
        assert extra > smallest["asm_avx2"]["median_ns"]


@pytest.mark.parametrize("source", _sources())
def test_claim_kernel_sum_is_closer_to_one_at_large_sizes(source):
    for V, row in _kernels(source).items():
        if V >= 32000:
            assert abs(row["asm_avx2"]["sum_minus_one"]) < abs(row["c_strict"]["sum_minus_one"]), V


@pytest.mark.parametrize("source", _sources())
def test_claim_multithreaded_pytorch_wins_at_the_largest_size(source):
    rows = _callers(source)
    largest = rows[max(rows)]
    if "torch" not in largest:
        pytest.skip("no PyTorch numbers in this result")
    assert largest["torch"]["median_ns"] < largest["asm_via_ctypes"]["median_ns"]


@pytest.mark.parametrize("source", _sources())
def test_claim_python_call_overhead_is_a_few_microseconds(source):
    kernels, callers = _kernels(source), _callers(source)
    V = min(callers)
    overhead_us = (callers[V]["asm_via_ctypes"]["median_ns"] - kernels[V]["dispatch"]["median_ns"]) / 1000
    assert 0.2 <= overhead_us <= 20, overhead_us
