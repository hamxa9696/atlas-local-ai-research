"""Pre-flight check for a benchmark run. Importable without side effects (nothing is started, written or deleted).

    from preflight import preflight                # bench/ is on sys.path in the harnesses
    problems = preflight(config.FEATURES)           # -> list of plain-language problems; [] = go
    python bench/preflight.py [feature,feature,...]  # prints them (exit code 1 when there are any)

Checks: free RAM against what the enabled features need (escalate needs the swap path: 8B file, enough RAM once the 4B and the
reflex are stopped), engine binary and model files present, engine ports free and no leftover engines, disk space for the cache,
and that the saved-reading folder can be written. The probes can be replaced (keyword arguments) for tests.
"""
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GB = 1e9
BASE_MARGIN_GB = 1.0           # the operating system, the browser, Python itself
CACHE_WORKING_GB = 0.3         # SQLite and the staging of one saved reading


def _size_gb(path) -> float:
    try:
        return Path(path).stat().st_size / GB
    except OSError:
        return 0.0


def _default_probes():
    from atlas import config, engine
    return {
        "free_ram": config.free_ram_gb,
        "port_busy": engine.port_busy,
        "disk_free": lambda p: shutil.disk_usage(str(p)).free / GB,
        "exists": lambda p: Path(p).exists(),
        "stale": engine.stale_engines,
    }


def preflight(features, env=None, **probes) -> list:
    """-> list of problems (strings). `features` = the set from ATLAS_FEATURES. Probe overrides: free_ram() -> GB or None,
    port_busy(port) -> bool, disk_free(path) -> GB, exists(path) -> bool, stale() -> list."""
    from atlas import config
    from atlas.swap import CPU_MARGIN_GB, cpu_share_gb
    env = dict(os.environ if env is None else env)
    p = {**_default_probes(), **probes}
    feats = set(features)
    problems = []

    # ---- files: engine binary and models
    if not p["exists"](config.SERVER):
        problems.append(f"engine binary missing: {config.SERVER}")
    brain, reflex = config.brain_model(None, env), config.REFLEX_MODEL
    for what, path in (("brain model", brain), ("reflex/draft model", reflex)):
        if not p["exists"](path):
            problems.append(f"{what} file missing: {path}")
    big = None
    if "escalate" in feats:
        try:
            big = config.big_model(env)
        except Exception as e:                       # e.g. Ollama's manifest for qwen3:8b is not there
            problems.append(f"escalate: the 8B model cannot be found ({type(e).__name__}: {str(e)[:100]})")
        if big is not None and not p["exists"](big):
            problems.append(f"escalate: 8B model file missing: {big}")

    # ---- RAM
    free = p["free_ram"]()
    need = BASE_MARGIN_GB + _size_gb(brain) + _size_gb(reflex)
    if "cache" in feats:
        need += CACHE_WORKING_GB
    if free is not None and free < need:
        problems.append(f"free RAM {free:.1f} GB is below the {need:.1f} GB the 4B + reflex need (close other programs)")
    if "escalate" in feats and big is not None:
        mode = config.BIG_MODE if env.get("ATLAS_BIG_MODE") is None else env["ATLAS_BIG_MODE"].strip().lower()
        if mode == "resident":
            want = _size_gb(big) + float(env.get("ATLAS_BIG_MIN_FREE_GB", "1.0"))
            if free is not None and free < want:
                problems.append(f"escalate (resident): {free:.1f} GB free, {want:.1f} GB needed next to the 4B: use the swap path "
                                "(ATLAS_BIG_MODE=swap, the default)")
        else:
            args = config.big_args(env, on_card=True)
            want = cpu_share_gb(_size_gb(big) * GB or 4.9e9, args) + CPU_MARGIN_GB
            if "-md" in args:
                want += _size_gb(reflex)
            after_stop = None if free is None else free + _size_gb(brain) + _size_gb(reflex)    # what is free once both are stopped
            if after_stop is not None and after_stop < want:
                problems.append(f"escalate (swap): about {after_stop:.1f} GB would be free after the 4B and reflex are stopped, the "
                                f"8B's processor share needs {want:.1f} GB")
            if not p["exists"](config.KV) and not p["exists"](config.KV.parent):
                problems.append(f"escalate (swap): the folder for the 4B's saved reading cannot be made: {config.KV}")

    # ---- ports and leftover engines
    for name, port in (("brain", config.BRAIN_PORT), ("reflex", config.REFLEX_PORT)) + ((("escalate", config.BIG_PORT),) if "escalate" in feats else ()):
        if p["port_busy"](port):
            problems.append(f"port {port} ({name}) is already in use")
    try:
        stale = p["stale"]()
    except Exception:
        stale = []
    if stale:
        problems.append("leftover llama-server processes are running: " + ", ".join(f"PID {s.get('pid')}" for s in stale))

    # ---- disk for the cache and the saved readings
    if "cache" in feats or config.KV_LIB:
        folder = config.CACHE_DIR if "cache" in feats else config.KV
        probe = folder if p["exists"](folder) else config.DATA if p["exists"](config.DATA) else ROOT
        room = p["disk_free"](probe)
        want = config.CACHE_MB / 1024 + 1.0
        if room < want:
            problems.append(f"disk: {room:.1f} GB free where the cache lives, {want:.1f} GB wanted (cache cap + 1 GB)")
    return problems


if __name__ == "__main__":
    from atlas import config
    feats = set(filter(None, sys.argv[1].split(","))) if len(sys.argv) > 1 else set(config.FEATURES)
    found = preflight(feats)
    for line in found:
        print("PROBLEM:", line)
    print("preflight: " + ("OK" if not found else f"{len(found)} problem(s)"))
    sys.exit(1 if found else 0)
