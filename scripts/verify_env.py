"""Environment check: Python, torch/CUDA/sm_61, audio libs, disk space. Exit 1 on any failure."""

from __future__ import annotations

import importlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_PY = (3, 11)
REQUIRED_ARCH = "sm_61"  # GTX 1070 (Pascal)
MIN_FREE_GB = {"dataset": 40, "cache": 30}  # unzipped data / waveform cache + checkpoints


def check(name: str, ok: bool, detail: str, failures: list[str]) -> None:
    print(f"[{'OK' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        failures.append(name)


def main() -> int:
    failures: list[str] = []
    v = sys.version_info
    check("python", (v.major, v.minor) == REQUIRED_PY, sys.version.split()[0], failures)

    try:
        import torch

        check("torch", True, torch.__version__, failures)
        cuda = torch.cuda.is_available()
        check("cuda available", cuda, str(cuda), failures)
        archs = torch.cuda.get_arch_list() if cuda else []
        check(f"{REQUIRED_ARCH} in arch list", REQUIRED_ARCH in archs, " ".join(archs) or "-", failures)
        if cuda:
            name = torch.cuda.get_device_name(0)
            cap = torch.cuda.get_device_capability(0)
            mem = torch.cuda.get_device_properties(0).total_memory / 2**30
            check("gpu", True, f"{name} sm_{cap[0]}{cap[1]} {mem:.1f} GB", failures)
            try:
                a = torch.randn(512, 512, device="cuda")
                float((a @ a).sum())
                check("cuda matmul", True, "ran a kernel", failures)
            except RuntimeError as e:  # "no kernel image is available" when the arch is missing
                check("cuda matmul", False, str(e).splitlines()[0], failures)
    except ImportError as e:
        check("torch", False, f"not installed ({e})", failures)

    for mod in ("torchaudio", "soundfile", "numpy", "pandas", "scipy", "yaml", "matplotlib"):
        try:
            m = importlib.import_module(mod)
            extra = ""
            if mod == "soundfile":
                extra = f" (libsndfile {m.__libsndfile_version__})"
            check(mod, True, getattr(m, "__version__", "?") + extra, failures)
        except ImportError as e:
            check(mod, False, f"not installed ({e})", failures)

    for d, need in MIN_FREE_GB.items():
        p = ROOT / d
        target = p if p.exists() else ROOT
        free = shutil.disk_usage(target).free / 2**30
        check(f"free disk for {d}/", free >= need, f"{free:.0f} GB free (need {need})", failures)

    print("\nALL CHECKS PASSED" if not failures else f"\nFAILED: {', '.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
