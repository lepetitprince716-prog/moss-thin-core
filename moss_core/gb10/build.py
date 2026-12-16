"""Lazy NVCC builder and ctypes loader for the MOSS Blackwell CUDA micro-kernels."""
from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
TARGETS: dict[str, str] = {
    "m4": "kernels.cu",
    "rev1": "rev_norm.cu",
    "foundry": "foundry.cu",
}


def resolve_nvcc(nvcc: str | None = None) -> str:
    candidates = [
        nvcc,
        os.environ.get("MOSS_NVCC"),
        shutil.which("nvcc"),
        str(Path(os.environ["CUDA_HOME"]) / "bin" / "nvcc") if os.environ.get("CUDA_HOME") else None,
        "/usr/local/cuda/bin/nvcc",
    ]
    for cand in candidates:
        if cand and Path(cand).is_file():
            return cand
    raise FileNotFoundError(
        "nvcc not found. Install the CUDA toolkit or set MOSS_NVCC=/path/to/nvcc."
    )


def detect_arch(arch: str | None = None) -> str:
    if arch:
        return arch
    env_arch = os.environ.get("MOSS_GB10_ARCH")
    if env_arch:
        return env_arch
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            return f"sm_{major}{minor}"
    except Exception:
        pass
    return "sm_121"


def default_cache_dir(arch: str | None = None) -> Path:
    env_dir = os.environ.get("MOSS_GB10_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    resolved_arch = detect_arch(arch)
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "moss-thin-core" / "gb10" / resolved_arch


def compile_command(
    tag: str,
    dst: Path,
    *,
    arch: str,
    nvcc: str,
    src_dir: Path = SRC_DIR,
) -> list[str]:
    if tag not in TARGETS:
        raise ValueError(f"Unknown kernel target: {tag} (expected one of {sorted(TARGETS)})")
    src = src_dir / TARGETS[tag]
    cuda_lib = Path(nvcc).resolve().parent.parent / "lib64"
    cmd = [
        nvcc,
        "-O3",
        f"-arch={arch}",
        "--fmad=false",
        "--prec-div=true",
        "--prec-sqrt=true",
        "--ftz=false",
        "--shared",
        "-Xcompiler",
        "-fPIC",
        "--cudart",
        "shared",
        "-I",
        str(src_dir),
    ]
    if cuda_lib.is_dir():
        cmd.extend(["-Xlinker", "-rpath", "-Xlinker", str(cuda_lib)])
    cmd.extend(["-o", str(dst), str(src)])
    return cmd


def _needs_rebuild(src: Path, shared_header: Path, dst: Path) -> bool:
    if not dst.is_file():
        return True
    dst_mtime = dst.stat().st_mtime
    return src.stat().st_mtime > dst_mtime or shared_header.stat().st_mtime > dst_mtime


def build_cuda_libs(
    *,
    arch: str | None = None,
    cache_dir: Path | None = None,
    nvcc: str | None = None,
    targets: tuple[str, ...] = tuple(TARGETS),
    force: bool = False,
) -> dict[str, Path]:
    resolved_arch = detect_arch(arch)
    out_dir = Path(cache_dir).expanduser() if cache_dir is not None else default_cache_dir(resolved_arch)
    out_dir.mkdir(parents=True, exist_ok=True)
    shared_header = SRC_DIR / "kernels.cu"
    built: dict[str, Path] = {}
    nvcc_bin: str | None = None

    for tag in targets:
        if tag not in TARGETS:
            raise ValueError(f"Unknown kernel target: {tag}")
        src = SRC_DIR / TARGETS[tag]
        dst = out_dir / f"{tag}.so"
        if force or _needs_rebuild(src, shared_header, dst):
            if nvcc_bin is None:
                nvcc_bin = resolve_nvcc(nvcc)
            with tempfile.TemporaryDirectory(dir=out_dir, prefix=f".{tag}.") as tmp_dir:
                tmp = Path(tmp_dir) / f"{tag}.so"
                cmd = compile_command(tag, tmp, arch=resolved_arch, nvcc=nvcc_bin)
                subprocess.run(cmd, check=True)
                os.replace(tmp, dst)
        built[tag] = dst
    return built


@lru_cache(None)
def load_library(tag: str) -> ctypes.CDLL:
    local_prebuilt = SRC_DIR / "cache" / f"{tag}.so"
    if local_prebuilt.is_file() and not os.environ.get("MOSS_GB10_CACHE_DIR"):
        return ctypes.CDLL(str(local_prebuilt))
    path = build_cuda_libs(targets=(tag,))[tag]
    return ctypes.CDLL(str(path))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Pre-build MOSS Blackwell CUDA micro-kernels.")
    p.add_argument("--arch", default=None, help="Target SM architecture (default: auto-detect or sm_121)")
    p.add_argument("--cache_dir", default=None, help="Output directory for compiled .so libraries")
    p.add_argument("--nvcc", default=None, help="Explicit path to nvcc")
    p.add_argument("--force", action="store_true", help="Force rebuild even if up to date")
    args = p.parse_args(argv)
    built = build_cuda_libs(arch=args.arch, cache_dir=args.cache_dir, nvcc=args.nvcc, force=args.force)
    for tag, path in built.items():
        print(f"{tag}: {path}")


if __name__ == "__main__":
    main()
