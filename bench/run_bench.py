"""Run the kernel benchmark and store one JSON result file.

The timed loops run in C (``bench/bench_kernels.c``), so no Python call
overhead is in the kernel numbers. This script:

1. runs the C driver, pinned to one logical CPU when ``taskset`` exists;
2. separately times NumPy and PyTorch from Python, the way a Python
   caller (such as FlashSpec's CPU path) would see them, including the
   ctypes call into the shipped kernel for comparison;
3. records the platform (CPU, kernel, compiler, assembler, flags, commit)
   and writes ``bench/results/<YYYY-MM-DD>-<label>.json``.

The README table is generated from a stored file by
``scripts/render_bench.py``; nothing is copied by hand.

Usage::

    make bench                          # builds, then runs with defaults
    python bench/run_bench.py --label ci-ubuntu --cpu 0 --rounds 101
    python bench/run_bench.py --published 0.1.2   # also time the 0.1.2 dispatcher
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "build" / "bench"
RESULTS = ROOT / "bench" / "results"
SIZES = (1024, 4096, 32000, 128256, 151936, 262144)
SIZE_NOTES = {
    32000: "Llama 2",
    128256: "Llama 3",
    151936: "Qwen 2.5",
    262144: "Gemma 3",
}
REASSOC_FLAGS = "-fassociative-math -fno-signed-zeros -fno-trapping-math"


def _run(cmd: list[str]) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def _first_line(cmd: list[str]) -> str | None:
    try:
        return _run(cmd).splitlines()[0].strip()
    except (OSError, subprocess.CalledProcessError, IndexError):
        return None


def _cpu_record() -> dict[str, Any]:
    info: dict[str, Any] = {"logical_cpus": os.cpu_count()}
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return info
    for line in text.splitlines():
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if key == "model name" and "model" not in info:
            info["model"] = value
        elif key == "flags" and "flags" not in info:
            flags = set(value.split())
            info["avx2"] = "avx2" in flags
            info["avx512f"] = "avx512f" in flags
            info["hypervisor"] = "hypervisor" in flags
            info["flags"] = True
    info.pop("flags", None)
    return info


def platform_record(cpu: int | None) -> dict[str, Any]:
    """Describe the machine and toolchain the numbers came from."""
    commit = _first_line(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    dirty = bool(_run(["git", "-C", str(ROOT), "status", "--porcelain"]).strip())
    return {
        "cpu": _cpu_record(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "cc": _first_line(["cc", "--version"]),
        "nasm": _first_line(["nasm", "-v"]),
        "c_strict_flags": "-O3 -march=native -mtune=native",
        "c_reassoc_flags": f"-O3 -march=native -mtune=native {REASSOC_FLAGS}",
        "pinned_cpu": cpu,
        "commit": commit,
        "worktree_dirty": dirty,
    }


def run_c_driver(rounds: int, cpu: int | None, published: Path | None) -> list[dict[str, Any]]:
    """Run bench_kernels and parse its JSON lines."""
    cmd = [
        str(BENCH_DIR / "bench_kernels"),
        str(BENCH_DIR / "strict.so"),
        str(BENCH_DIR / "reassoc.so"),
        str(published) if published else "-",
        str(rounds),
        *map(str, SIZES),
    ]
    if cpu is not None and shutil.which("taskset"):
        cmd = ["taskset", "-c", str(cpu), *cmd]
    return [json.loads(line) for line in _run(cmd).splitlines() if line.strip()]


def fetch_published(version: str) -> Path:
    """Download a released wheel from PyPI and return its shared library."""
    folder = BENCH_DIR / f"published-{version}"
    lib = folder / "flashspec_asm_kernel" / "libflashspec_asm.so"
    if lib.is_file():
        return lib
    folder.mkdir(parents=True, exist_ok=True)
    _run(
        [
            sys.executable, "-m", "pip", "download", f"flashspec-asm-kernel=={version}",
            "--no-deps", "--only-binary=:all:", "--dest", str(folder), "--quiet",
        ]
    )
    wheels = sorted(folder.glob("*.whl"))
    if len(wheels) != 1:
        raise SystemExit(f"expected one wheel for {version} in {folder}, found {wheels}")
    with zipfile.ZipFile(wheels[0]) as archive:
        archive.extract("flashspec_asm_kernel/libflashspec_asm.so", folder)
    return lib


def _median_ns(fn: Any, repeats: int) -> float:
    for _ in range(20):
        fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn()
        times.append(time.perf_counter_ns() - start)
    return float(statistics.median(times))


def run_python_callers(repeats: int) -> list[dict[str, Any]]:
    """Time NumPy, PyTorch and the shipped kernel as a Python caller sees them."""
    import numpy as np

    sys.path.insert(0, str(ROOT))
    from flashspec_asm_kernel import residual_dist

    try:
        import torch
    except ImportError:
        torch = None

    rows: list[dict[str, Any]] = []
    for V in SIZES:
        rng = np.random.default_rng(V)
        p = rng.standard_normal(V)
        q = rng.standard_normal(V)
        p = (np.exp(p - p.max()) / np.exp(p - p.max()).sum()).astype(np.float32)
        q = (np.exp(q - q.max()) / np.exp(q - q.max()).sum()).astype(np.float32)
        out = np.empty_like(p)

        def numpy_ref() -> None:
            r = np.maximum(p - q, np.float32(0.0))
            r / max(float(r.sum()), 1e-9)

        rows.append({"impl": "numpy", "V": V, "median_ns": _median_ns(numpy_ref, repeats)})
        rows.append(
            {
                "impl": "asm_via_ctypes",
                "V": V,
                "median_ns": _median_ns(lambda: residual_dist(p, q, out), repeats),
            }
        )
        if torch is not None:
            tp, tq = torch.from_numpy(p), torch.from_numpy(q)

            def torch_ref() -> None:
                r = torch.clamp(tp - tq, min=0.0)
                r / r.sum().clamp(min=1e-9)

            rows.append(
                {
                    "impl": "torch",
                    "V": V,
                    "median_ns": _median_ns(torch_ref, repeats),
                    "torch_threads": torch.get_num_threads(),
                    "torch_version": torch.__version__,
                }
            )
    return rows


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", default="local", help="file name label (never a hostname)")
    parser.add_argument("--cpu", type=int, default=0, help="logical CPU to pin the C driver to")
    parser.add_argument("--rounds", type=int, default=101, help="interleaved rounds per size")
    parser.add_argument("--python-repeats", type=int, default=501)
    parser.add_argument("--out", type=Path, default=None, help="explicit output path")
    parser.add_argument(
        "--published",
        default=None,
        metavar="VERSION",
        help="also time the dispatcher of this released wheel (downloaded from PyPI)",
    )
    args = parser.parse_args(argv)
    published_lib = fetch_published(args.published) if args.published else None

    record = {
        "schema": 1,
        "date": dt.date.today().isoformat(),
        "label": args.label,
        "sizes": list(SIZES),
        "size_notes": {str(k): v for k, v in SIZE_NOTES.items()},
        "platform": platform_record(args.cpu),
        "published_version": args.published,
        "kernels": run_c_driver(args.rounds, args.cpu, published_lib),
        "python_callers": run_python_callers(args.python_repeats),
    }
    out = args.out or RESULTS / f"{record['date']}-{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    return out


if __name__ == "__main__":
    main()
