#!/usr/bin/env python3
"""Build and run c1bench (standard library only).

    python bench/c1bench/run_c1bench.py            build + full set (about 2 minutes, processor only)
    python bench/c1bench/run_c1bench.py --quick    build + 3 short runs
    python bench/c1bench/run_c1bench.py --tag idle name the result file bench/c1bench-results-idle.json

Uses the Microsoft C compiler that is already on this laptop (Visual Studio 2019 Build Tools); nothing is
downloaded. Best run while nothing else is busy: other programs (a benchmark sweep, the engine) take
processor time and memory speed away and change the answer. The script records how busy the machine was.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
VCVARS = r"C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat"


def build(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    exe = out_dir / "c1bench.exe"
    bat = out_dir / "build.bat"
    bat.write_text('@echo off\r\ncall "%s" >nul 2>nul\r\ncd /d "%s"\r\n'
                   'cl /nologo /O2 /arch:AVX2 /openmp /fp:fast /W3 "%s" /Fe:c1bench.exe\r\n' % (VCVARS, out_dir, HERE / "c1bench.c"))
    r = subprocess.run(["cmd", "/c", str(bat)], capture_output=True, text=True)
    if r.returncode != 0 or not exe.exists():
        sys.exit("build failed:\n" + r.stdout + r.stderr)
    return exe


def cpu_load():
    try:
        ps = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
        r = subprocess.run([ps, "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).LoadPercentage"],
                           capture_output=True, text=True, timeout=30)
        return int(r.stdout.strip())
    except Exception:
        return None


def run(exe, threads, layers, k, skip, reps, incache, prefetch=1):
    r = subprocess.run([str(exe)] + [str(a) for a in (threads, layers, k, skip, reps, incache, 1, prefetch)], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("c1bench failed:\n" + r.stdout + r.stderr)
    rows = [json.loads(l[5:]) for l in r.stdout.splitlines() if l.startswith("JSON ")]
    print("\n".join(l for l in r.stdout.splitlines() if not l.startswith("JSON ")))
    return {"threads": threads, "layers": layers, "k": k, "skip": skip, "reps": reps, "incache": incache, "prefetch": prefetch, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--build-dir", default=os.path.join(tempfile.gettempdir(), "c1bench-build"))
    a = ap.parse_args()
    exe = build(Path(a.build_dir))
    load0 = cpu_load()
    print("processor load before the test: %s%%" % load0)
    plan = [(4, 2, 1, 0.48, 100, 0), (8, 2, 1, 0.48, 100, 0), (4, 1, 1, 0.48, 100, 1)]
    if not a.quick:
        plan += [(4, 2, 1, 0.48, 100, 0), (8, 2, 1, 0.48, 100, 0), (4, 1, 1, 0.48, 100, 1),      # repeats: shows the spread
                 (4, 2, 1, 0.30, 60, 0), (4, 2, 1, 0.70, 60, 0), (4, 1, 1, 0.30, 60, 1), (4, 1, 1, 0.70, 60, 1),
                 (8, 1, 1, 0.48, 60, 1),
                 (4, 2, 8, 0.48, 20, 0), (4, 1, 8, 0.48, 20, 1)]                                  # reading: 8 tokens per pass
    runs = []
    for p in plan:
        runs.append(run(exe, *p))
    out = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "cpu_load_before_pct": load0, "cpu_load_after_pct": cpu_load(),
           "note": "ms are per knowledge layer of Qwen3-8B size (84.9 MB at 4.5 bits per weight); x = stock time / variant time",
           "runs": runs}
    path = HERE.parent / ("c1bench-results%s.json" % ("-" + a.tag if a.tag else ""))
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("saved", path)


if __name__ == "__main__":
    main()
