"""Run an UNMODIFIED upstream Ariadne script or module on the CPU.

    python -m ariadne_cpu.upstream_cpu.launch -m ariadne.joint.run convert --dataset cpu_grid2d
    python -m ariadne_cpu.upstream_cpu.launch scripts/joint/train_joint.py --device cpu --precision fp32 ...

What it does (and nothing else):
  * puts the upstream checkout (default: the upstream/ariadne submodule, or $ARIADNE_UPSTREAM) first on sys.path
    and in PYTHONPATH (for spawned worker processes);
  * sets JOINT_REGISTRY to Ariadne-CPU's small synthetic registry (registry_cpu.yaml) and JOINT_ROOT / JOINT_LOCAL to
    a local shard directory (default .cache/ariadne_cpu/joint), unless already set;
  * installs platform shims ONLY where the platform lacks what upstream assumes, each logged once when it is used:
      - multiprocessing "fork" context requested on a platform without fork (Windows) -> "spawn" context
        (upstream ariadne/joint/pou_cache.py builds its pool with get_context("fork"));
      - os.pread missing (Windows) -> a positioned read (lseek + read, offset restored) on the descriptor switched
        to binary mode first: upstream opens it with os.open(path, os.O_RDONLY), which on Windows is TEXT mode
        (CRLF translation, stop at 0x1A) and would corrupt the bytes (pou_cache._pread, content hashes);
      - os.uname missing (Windows) -> the same five fields from platform.uname() (hostnames in manifests);
      - no `resource` module (Windows) -> a stub whose getrusage(RUSAGE_SELF).ru_maxrss is the process's peak
        working set in KiB (Linux ru_maxrss units), read with GetProcessMemoryInfo (full_volume.py, vtu converter).
Opt-in (--fp32 as the FIRST argument, or ARIADNE_CPU_FORCE_FP32=1): force upstream's own FP32 path in
ariadne.model.mixed_precision (autocast -> no autocast, precision_mode bf16/bf16_plain -> fp32), for scripts that take
their precision from a bf16-trained checkpoint without a flag (e.g. finetune_dataset.py). This is the computation
upstream runs with --precision fp32; the script may still RECORD "bf16" in what it saves (it reads the value from the
checkpoint), which the launcher reports.
Relative script paths are resolved against the upstream checkout. The upstream files are never modified.
"""
from __future__ import annotations

import multiprocessing
import os
import runpy
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
REPO = PKG.parents[2]


def upstream_dir() -> Path:
    return Path(os.environ.get("ARIADNE_UPSTREAM", REPO / "upstream" / "ariadne")).resolve()


def configure_env(root=None):
    up = str(upstream_dir())
    if up not in sys.path:
        sys.path.insert(0, up)
    pp = os.environ.get("PYTHONPATH", "")
    if up not in pp.split(os.pathsep):
        os.environ["PYTHONPATH"] = up + (os.pathsep + pp if pp else "")
    os.environ.setdefault("JOINT_REGISTRY", str(PKG / "registry_cpu.yaml"))
    r = Path(root or os.environ.get("JOINT_ROOT") or (REPO / ".cache" / "ariadne_cpu" / "joint")).resolve()
    r.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("JOINT_ROOT", str(r))
    os.environ.setdefault("JOINT_LOCAL", os.environ["JOINT_ROOT"])
    return dict(upstream=up, registry=os.environ["JOINT_REGISTRY"], root=os.environ["JOINT_ROOT"])


_SHIMS_USED = set()


def install_shims():
    if "fork" not in multiprocessing.get_all_start_methods():
        orig = multiprocessing.get_context

        def get_context(method=None):
            if method == "fork":
                if "fork" not in _SHIMS_USED:
                    _SHIMS_USED.add("fork")
                    print("[ariadne-cpu] shim: multiprocessing 'fork' is unavailable on this platform; using 'spawn'",
                          file=sys.stderr, flush=True)
                method = "spawn"
            return orig(method)
        multiprocessing.get_context = get_context
    if not hasattr(os, "pread"):
        def pread(fd, n, offset):
            if "pread" not in _SHIMS_USED:
                _SHIMS_USED.add("pread")
                print("[ariadne-cpu] shim: os.pread is unavailable on this platform; using binary lseek + read",
                      file=sys.stderr, flush=True)
            if sys.platform == "win32":
                import msvcrt
                msvcrt.setmode(fd, os.O_BINARY)
            cur = os.lseek(fd, 0, os.SEEK_CUR)
            try:
                os.lseek(fd, offset, os.SEEK_SET)
                return os.read(fd, n)
            finally:
                os.lseek(fd, cur, os.SEEK_SET)
        os.pread = pread
    if not hasattr(os, "uname"):
        import collections
        import platform
        Uname = collections.namedtuple("uname_result", "sysname nodename release version machine")
        u = platform.uname()                    # computed BEFORE os.uname exists (platform.uname calls os.uname)
        fixed = Uname(u.system, u.node, u.release, u.version, u.machine)
        os.uname = lambda: fixed
    try:
        import resource  # noqa: F401
    except ImportError:
        sys.modules["resource"] = _resource_stub()


def _peak_working_set_kib() -> int:
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi")
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        raise OSError("GetProcessMemoryInfo failed")
    return int(c.PeakWorkingSetSize // 1024)


def _resource_stub():
    import types
    m = types.ModuleType("resource", "Ariadne-CPU stub of the POSIX resource module (getrusage peak memory only)")
    m.RUSAGE_SELF = 0
    Usage = __import__("collections").namedtuple("struct_rusage", "ru_maxrss")

    def getrusage(who):
        if who != m.RUSAGE_SELF:
            raise ValueError("stub supports RUSAGE_SELF only")
        if "resource" not in _SHIMS_USED:
            _SHIMS_USED.add("resource")
            print("[ariadne-cpu] shim: no 'resource' module; ru_maxrss = peak working set (KiB)", file=sys.stderr,
                  flush=True)
        return Usage(_peak_working_set_kib())
    m.getrusage = getrusage
    return m


def force_fp32():
    import ariadne.model.mixed_precision as mp
    orig_autocast, orig_mode = mp.autocast, mp.precision_mode

    def autocast(precision, device):
        if precision != "fp32":
            print(f"[ariadne-cpu] --fp32: autocast({precision!r}) -> fp32", file=sys.stderr, flush=True)
        return orig_autocast("fp32", device)

    def precision_mode(mode, device):
        return orig_mode("fp32", device)
    mp.autocast, mp.precision_mode = autocast, precision_mode


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    fp32 = os.environ.get("ARIADNE_CPU_FORCE_FP32") == "1"
    if argv and argv[0] == "--fp32":
        fp32, argv = True, argv[1:]
    if not argv:
        raise SystemExit(__doc__)
    info = configure_env()
    install_shims()
    if fp32:
        force_fp32()
        print("[ariadne-cpu] --fp32: upstream mixed precision forced to its fp32 path (saved configs may still say "
              "bf16)", file=sys.stderr, flush=True)
    print(f"[ariadne-cpu] upstream {info['upstream']}; registry {info['registry']}; root {info['root']}",
          file=sys.stderr, flush=True)
    if argv[0] == "-m":
        mod, rest = argv[1], argv[2:]
        sys.argv = [mod] + rest
        runpy.run_module(mod, run_name="__main__", alter_sys=True)
    else:
        script = Path(argv[0])
        if not script.is_absolute() and not script.exists():
            script = upstream_dir() / script
        sys.argv = [str(script)] + argv[1:]
        sys.path.insert(0, str(script.parent))
        runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
