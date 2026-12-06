"""Render README benchmark blocks from stored result files.

A block in a Markdown file looks like::

    <!-- bench:begin source=bench/results/<file>.json tables=kernel,entry -->
    ...generated...
    <!-- bench:end -->

``source`` names the stored JSON written by ``bench/run_bench.py``;
``tables`` picks which tables to render, in order. Everything between the
markers is generated, so no number in those sections is typed by hand.
``tests/test_readme_bench.py`` fails when a block is stale.

Usage::

    python scripts/render_bench.py            # rewrite blocks in README.md
    python scripts/render_bench.py --check    # exit 1 if any block is stale
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
BLOCK = re.compile(
    r"(<!-- bench:begin source=(?P<source>\S+) tables=(?P<tables>[a-z_,]+) -->\n)"
    r"(?P<body>.*?)"
    r"(<!-- bench:end -->)",
    re.DOTALL,
)


def sig(value: float, digits: int = 3) -> str:
    """Round to ``digits`` significant figures for display."""
    text = f"{value:#.{digits}g}"
    if "e" in text:
        return text
    return text.rstrip(".")


def micro(ns: float) -> str:
    return f"{sig(ns / 1000.0)} µs"


def ratio(numerator: float, denominator: float) -> str:
    return f"{sig(numerator / denominator)}×"


def sci(value: float) -> str:
    """Two significant figures in scientific notation, e.g. 2.6e-06."""
    return f"{value:.1e}"


def _size_label(data: dict[str, Any], V: int) -> str:
    note = data.get("size_notes", {}).get(str(V))
    return f"{V:,} ({note})" if note else f"{V:,}"


def _kernels(data: dict[str, Any]) -> dict[int, dict[str, dict[str, Any]]]:
    rows: dict[int, dict[str, dict[str, Any]]] = {}
    for row in data["kernels"]:
        rows.setdefault(int(row["V"]), {})[row["impl"]] = row
    return rows


def _callers(data: dict[str, Any]) -> dict[int, dict[str, dict[str, Any]]]:
    rows: dict[int, dict[str, dict[str, Any]]] = {}
    for row in data["python_callers"]:
        rows.setdefault(int(row["V"]), {})[row["impl"]] = row
    return rows


def table_kernel(data: dict[str, Any]) -> list[str]:
    lines = [
        "| vocabulary size | C as written | C, reordered sum | AVX2 assembly "
        "| assembly vs C as written | assembly vs reordered C |",
        "|---|---|---|---|---|---|",
    ]
    for V, row in _kernels(data).items():
        strict = row["c_strict"]["median_ns"]
        reassoc = row["c_reassoc"]["median_ns"]
        asm = row["asm_avx2"]["median_ns"]
        lines.append(
            f"| {_size_label(data, V)} | {micro(strict)} | {micro(reassoc)} | {micro(asm)} "
            f"| {ratio(strict, asm)} | {ratio(reassoc, asm)} |"
        )
    return lines


def table_entry(data: dict[str, Any]) -> list[str]:
    version = data.get("published_version")
    if not version:
        raise ValueError("the entry table needs a result made with --published VERSION")
    lines = [
        f"| vocabulary size | kernel alone | entry point in {version} | entry point now |",
        "|---|---|---|---|",
    ]
    for V, row in _kernels(data).items():
        lines.append(
            f"| {_size_label(data, V)} | {micro(row['asm_avx2']['median_ns'])} "
            f"| {micro(row['dispatch_published']['median_ns'])} "
            f"| {micro(row['dispatch']['median_ns'])} |"
        )
    return lines


def table_python(data: dict[str, Any]) -> list[str]:
    threads = {
        r.get("torch_threads") for r in data["python_callers"] if r["impl"] == "torch"
    }
    torch_head = "PyTorch"
    if len(threads) == 1 and None not in threads:
        count = threads.pop()
        torch_head = f"PyTorch ({count} thread{'s' if count != 1 else ''})"
    lines = [
        f"| vocabulary size | NumPy | {torch_head} | this package (1 thread) |",
        "|---|---|---|---|",
    ]
    for V, row in _callers(data).items():
        torch_cell = micro(row["torch"]["median_ns"]) if "torch" in row else "not measured"
        lines.append(
            f"| {_size_label(data, V)} | {micro(row['numpy']['median_ns'])} | {torch_cell} "
            f"| {micro(row['asm_via_ctypes']['median_ns'])} |"
        )
    return lines


def table_accuracy(data: dict[str, Any]) -> list[str]:
    lines = [
        "| vocabulary size | C as written | C, reordered sum | AVX2 assembly |",
        "|---|---|---|---|",
    ]
    for V, row in _kernels(data).items():
        cells = [sci(abs(row[k]["sum_minus_one"])) for k in ("c_strict", "c_reassoc", "asm_avx2")]
        lines.append(f"| {_size_label(data, V)} | " + " | ".join(cells) + " |")
    return lines


TABLES: dict[str, Callable[[dict[str, Any]], list[str]]] = {
    "kernel": table_kernel,
    "entry": table_entry,
    "python": table_python,
    "accuracy": table_accuracy,
}


def provenance(data: dict[str, Any], source: str, tables: list[str]) -> str:
    plat = data["platform"]
    cpu = plat["cpu"]
    rounds = {int(r["rounds"]) for r in data["kernels"]}
    vm = " under a hypervisor" if cpu.get("hypervisor") else ""
    pin = (
        f", C driver pinned to logical CPU {plat['pinned_cpu']}"
        if plat.get("pinned_cpu") is not None
        else ""
    )
    commit = (plat.get("commit") or "unknown")[:7]
    rounds_text = "/".join(str(r) for r in sorted(rounds))
    method = []
    if any(t in tables for t in ("kernel", "entry")):
        method.append(f"Times are medians of {rounds_text} interleaved rounds.")
    if "python" in tables:
        method.append("Times are medians of single calls from Python.")
    method_text = " ".join(method) + " " if method else ""
    return (
        f"Measured {data['date']} on {cpu.get('model', 'an unknown CPU')}{vm} "
        f"({cpu.get('logical_cpus')} logical CPUs), {plat.get('cc')}, {plat.get('nasm')}, "
        f"commit `{commit}`{pin}. {method_text}"
        f"Source: [`{source}`](https://github.com/Mattral/flashspec-asm/blob/main/{source})."
    )


def render_block(source: str, tables: list[str]) -> str:
    data = json.loads((ROOT / source).read_text())
    parts: list[str] = []
    for name in tables:
        if name not in TABLES:
            raise ValueError(f"unknown table {name!r}; known: {sorted(TABLES)}")
        parts.append("\n".join(TABLES[name](data)))
    parts.append(provenance(data, source, tables))
    return "\n\n".join(parts) + "\n"


def render_text(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        body = render_block(match["source"], match["tables"].split(","))
        return f"{match.group(1)}{body}{match.group(5)}"

    return BLOCK.sub(replace, text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if a block is stale")
    parser.add_argument("path", nargs="?", type=Path, default=README)
    args = parser.parse_args(argv)
    text = args.path.read_text()
    if not BLOCK.search(text):
        print(f"no bench blocks in {args.path}", file=sys.stderr)
        return 1
    rendered = render_text(text)
    if args.check:
        if rendered != text:
            print(f"{args.path} has stale bench blocks; run scripts/render_bench.py", file=sys.stderr)
            return 1
        return 0
    args.path.write_text(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
