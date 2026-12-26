"""Low-level CFFI binding to librsbint.so via include/librsbint.h."""

from __future__ import annotations

import os
import re
from pathlib import Path

from cffi import FFI

LIBRSBINT_OK = 0


class LibRsbIntError(RuntimeError):
    """Error raised when a librsbint C ABI call returns a non-zero status code."""

    def __init__(self, code: int, message: str) -> None:
        self.code = int(code)
        super().__init__(f"[librsbint error {self.code}] {message}")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _header_path() -> Path:
    env = os.environ.get("LIBRSBINT_HEADER")
    if env:
        return Path(env)
    pkg_hdr = Path(__file__).resolve().parent / "librsbint.h"
    if pkg_hdr.exists():
        return pkg_hdr
    return _repo_root() / "include" / "librsbint.h"


def _strip_preprocessor(header_text: str) -> str:
    """Extract clean C declarations from librsbint.h for cffi.cdef."""
    lines = []
    for line in header_text.splitlines():
        s = line.strip()
        if s.startswith("#"):
            # Preserve simple integer #define macros as cffi '...' or skip complex expressions
            continue
        if s in ('extern "C" {', "}"):
            continue
        lines.append(line)
    text = "\n".join(lines)
    # Remove C comments safely
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return text


def _find_library() -> Path:
    env = os.environ.get("LIBRSBINT_LIB")
    if env and Path(env).exists():
        return Path(env)

    root = _repo_root()
    candidates = [
        Path(__file__).resolve().parent / "librsbint.so",
        Path(__file__).resolve().parent / "librsbint.dylib",
        root / "build" / "librsbint.so",
        root / "build-release" / "librsbint.so",
        root / "build-repro" / "librsbint.so",
        root / "build-debug" / "librsbint.so",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError("Could not locate librsbint.so. Build with CMake or set LIBRSBINT_LIB.")


_FFI: FFI | None = None
_LIB = None
_INITIALIZED = False


def get_ffi_and_lib():
    global _FFI, _LIB, _INITIALIZED
    if _LIB is None:
        ffi = FFI()
        header = _header_path()
        ffi.cdef(_strip_preprocessor(header.read_text(encoding="utf-8")))
        lib_path = _find_library()
        lib = ffi.dlopen(str(lib_path))
        _FFI = ffi
        _LIB = lib
    if not _INITIALIZED:
        rc = _LIB.librsbint_init()
        if rc != LIBRSBINT_OK:
            raise LibRsbIntError(rc, "librsbint_init failed")
        _INITIALIZED = True
    return _FFI, _LIB


def check_status(rc: int) -> None:
    if rc == LIBRSBINT_OK:
        return
    ffi, lib = get_ffi_and_lib()
    code_out = ffi.new("int32_t *")
    buf = ffi.new("char[512]")
    lib.librsbint_last_error(code_out, buf, 512)
    msg = ffi.string(buf).decode("utf-8", errors="replace").strip()
    if not msg:
        msg = "Unknown librsbint error"
    raise LibRsbIntError(rc, msg)


def version() -> tuple[int, int, int]:
    ffi, lib = get_ffi_and_lib()
    maj = ffi.new("int32_t *")
    min_ = ffi.new("int32_t *")
    pat = ffi.new("int32_t *")
    check_status(lib.librsbint_version(maj, min_, pat))
    return int(maj[0]), int(min_[0]), int(pat[0])


def features() -> dict[str, bool]:
    ffi, lib = get_ffi_and_lib()
    mask = ffi.new("int32_t *")
    check_status(lib.librsbint_features(mask))
    m = int(mask[0])
    return {
        "openmp": bool(m & (1 << 0)),
        "mpi": bool(m & (1 << 1)),
        "hdf5": bool(m & (1 << 2)),
        "fmm3d": bool(m & (1 << 3)),
        "libxc": bool(m & (1 << 4)),
    }


def build_summary() -> str:
    ffi, lib = get_ffi_and_lib()
    buf = ffi.new("char[256]")
    check_status(lib.librsbint_build_summary(buf, 256))
    return ffi.string(buf).decode("utf-8", errors="replace")


def active_handles() -> int:
    ffi, lib = get_ffi_and_lib()
    cnt = ffi.new("int32_t *")
    check_status(lib.librsbint_active_handles(cnt))
    return int(cnt[0])


def mpi_rank_size() -> tuple[int, int]:
    """Return ``(rank, nprocs)`` for the initialized MPI communicator (``(0, 1)`` without MPI)."""
    ffi, lib = get_ffi_and_lib()
    rank = ffi.new("int32_t *")
    nprocs = ffi.new("int32_t *")
    check_status(lib.librsbint_mpi_rank_size(rank, nprocs))
    return int(rank[0]), int(nprocs[0])


def omp_max_threads() -> int:
    """Return the active OpenMP maximum thread count (``1`` when built without OpenMP)."""
    ffi, lib = get_ffi_and_lib()
    nt = ffi.new("int32_t *")
    check_status(lib.librsbint_omp_max_threads(nt))
    return int(nt[0])
